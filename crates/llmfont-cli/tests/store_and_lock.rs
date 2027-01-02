use llmfont_cli::{
    AstraAuditStatus, AstraPurpose, CliError, GlyphPath, GlyphStage, WorkspaceOverrides,
    WorkspaceSession,
};
use llmfont_core::TargetCharset;
use llmfont_kage::GlyphStandard;
use tempfile::tempdir;

fn sample_overrides(standard: GlyphStandard, max_astra_calls: u64) -> WorkspaceOverrides {
    WorkspaceOverrides {
        glyph_standard: Some(standard),
        include_cp936_euro: Some(false),
        common_rule_version: Some("v1".into()),
        algorithm_version: Some("alg-1".into()),
        max_astra_calls: Some(max_astra_calls),
        astra_model: Some("gpt-6.3-astra".into()),
        ..WorkspaceOverrides::default()
    }
}

#[test]
fn state_machine_enforces_sample_missing_and_hard_paths_and_rejects_fallback_symbols() {
    let dir = tempdir().unwrap();
    let charset = TargetCharset::standard().unwrap();
    let mut session =
        WorkspaceSession::open_writer(dir.path(), sample_overrides(GlyphStandard::Gb, 5)).unwrap();

    // Fallback Symbols must never enter the checkpoint DB.
    let err = session
        .init_glyph('A', GlyphPath::Missing, &charset, "in-a", "model-1")
        .unwrap_err();
    assert!(matches!(err, CliError::Input(_)));

    // Sample path: Pending -> SampleExtracted -> Accepted
    session
        .init_glyph('一', GlyphPath::Sample, &charset, "in-1", "model-1")
        .unwrap();
    session
        .transition_glyph('一', GlyphStage::SampleExtracted, None, Some(0.92), None, None)
        .unwrap();
    session
        .transition_glyph('一', GlyphStage::Accepted, Some("k-1"), Some(0.92), None, None)
        .unwrap();

    // Cannot jump backwards from terminal Accepted without explicit invalidation.
    let err = session
        .transition_glyph('一', GlyphStage::Hard, None, None, None, None)
        .unwrap_err();
    assert!(matches!(err, CliError::InvalidTransition { .. }));

    // Sample path fallback to Missing path: Pending -> SampleExtracted -> FallbackToMissing -> GeneratedAudited -> Hard -> Repaired(1..=3) -> Unresolved
    session
        .init_glyph('永', GlyphPath::Sample, &charset, "in-y", "model-1")
        .unwrap();
    session
        .transition_glyph('永', GlyphStage::SampleExtracted, None, None, None, None)
        .unwrap();
    session
        .transition_glyph(
            '永',
            GlyphStage::FallbackToMissing,
            None,
            None,
            None,
            Some("all sample sources unreadable"),
        )
        .unwrap();
    session
        .transition_glyph('永', GlyphStage::GeneratedAudited, None, None, None, None)
        .unwrap();
    session
        .transition_glyph('永', GlyphStage::Hard, None, None, None, None)
        .unwrap();
    // Skipping Repaired(1) straight to Repaired(2) is forbidden.
    let err = session
        .transition_glyph('永', GlyphStage::Repaired(2), None, None, None, None)
        .unwrap_err();
    assert!(matches!(err, CliError::InvalidTransition { .. }));
    session
        .transition_glyph('永', GlyphStage::Repaired(1), None, None, None, None)
        .unwrap();
    session
        .transition_glyph('永', GlyphStage::Repaired(2), None, None, None, None)
        .unwrap();
    session
        .transition_glyph('永', GlyphStage::Repaired(3), None, None, None, None)
        .unwrap();
    // Repaired(4) is out of range.
    let err = session
        .transition_glyph('永', GlyphStage::Repaired(4), None, None, None, None)
        .unwrap_err();
    assert!(matches!(err, CliError::InvalidTransition { .. }));
    session
        .transition_glyph(
            '永',
            GlyphStage::Unresolved,
            None,
            None,
            None,
            Some("kept best"),
        )
        .unwrap();

    let cp_y = session.get_glyph('永').unwrap().unwrap();
    assert_eq!(cp_y.path, GlyphPath::Missing);
    assert_eq!(cp_y.stage, GlyphStage::Unresolved);
    assert_eq!(cp_y.error_message.as_deref(), Some("kept best"));
}

#[test]
fn open_writer_recovers_in_progress_and_intermediate_without_refunding_astra_budget() {
    let dir = tempdir().unwrap();
    let charset = TargetCharset::standard().unwrap();
    let mut session =
        WorkspaceSession::open_writer(dir.path(), sample_overrides(GlyphStandard::Gb, 5)).unwrap();

    session
        .init_glyph('中', GlyphPath::Missing, &charset, "in-z", "model-1")
        .unwrap();
    session
        .transition_glyph('中', GlyphStage::GeneratedAudited, None, None, None, None)
        .unwrap();
    session
        .transition_glyph('中', GlyphStage::Hard, None, None, None, None)
        .unwrap();
    session.mark_in_progress('中', true).unwrap();

    let audit_id = session
        .reserve_astra_call(
            AstraPurpose::HardGlyph,
            &['中'],
            "gpt-6.3-astra",
            None,
            "diagnosis",
        )
        .unwrap();
    let budget = session.astra_budget().unwrap();
    assert_eq!(budget.max_calls, 5);
    assert_eq!(budget.reserved_calls, 1);

    // Re-opening simulates process restart after crash: WorkspaceSession runs recovery atomically.
    drop(session);
    let mut reopened =
        WorkspaceSession::open_writer(dir.path(), WorkspaceOverrides::default()).unwrap();
    assert_eq!(reopened.recovery_stats().in_progress_recovered, 1);
    assert_eq!(reopened.recovery_stats().intermediate_recovered, 1);

    let cp = reopened.get_glyph('中').unwrap().unwrap();
    assert_eq!(cp.stage, GlyphStage::Pending);
    assert!(!cp.in_progress);

    // Inherited config & Astra budget cap MUST be preserved, and consumed calls never refunded.
    let budget_after = reopened.astra_budget().unwrap();
    assert_eq!(budget_after.max_calls, 5);
    assert_eq!(budget_after.reserved_calls, 1);

    let audit = reopened.get_astra_audit(audit_id).unwrap().unwrap();
    assert_eq!(audit.status, AstraAuditStatus::Reserved);

    reopened
        .fail_astra_audit(audit_id, AstraAuditStatus::Timeout, "timed out")
        .unwrap();
    assert_eq!(reopened.astra_budget().unwrap().reserved_calls, 1);
}

#[test]
fn exclusive_write_lock_rejects_second_writer_while_allowing_concurrent_readonly_status() {
    let dir = tempdir().unwrap();
    let charset = TargetCharset::standard().unwrap();
    let mut session =
        WorkspaceSession::open_writer(dir.path(), sample_overrides(GlyphStandard::Gb, 5)).unwrap();
    session
        .init_glyph('田', GlyphPath::Missing, &charset, "in-t", "model-1")
        .unwrap();
    session
        .transition_glyph('田', GlyphStage::GeneratedAudited, None, None, None, None)
        .unwrap();
    session
        .transition_glyph('田', GlyphStage::Accepted, Some("k-t"), None, None, None)
        .unwrap();

    // Second writer session MUST fail immediately with WorkspaceLocked.
    let err = match WorkspaceSession::open_writer(dir.path(), WorkspaceOverrides::default()) {
        Ok(_) => panic!("expected WorkspaceLocked"),
        Err(e) => e,
    };
    assert!(matches!(err, CliError::WorkspaceLocked { .. }));

    // Concurrent read-only open MUST succeed while writer holds lock.
    let reader = WorkspaceSession::open_readonly(dir.path()).unwrap();
    let snap = reader.status_snapshot(&charset).unwrap();
    assert_eq!(snap.total_han, 21_003);
    assert_eq!(snap.stage_counts.accepted, 1);
    assert_eq!(snap.astra_budget.max_calls, 5);
    assert_eq!(snap.astra_budget.remaining_calls(), 5);
}

#[test]
fn finalize_stage1_samples_commits_atomically_merges_warnings_and_rolls_back_on_error() {
    use std::collections::BTreeMap;
    use llmfont_cli::{FailedSampleCommit, SampleOutcomeCommit};
    use llmfont_core::{CanonicalGlyph, CubicContour, CubicSegment, GlyphProvenance, Point};
    use llmfont_kage::{ExpansionLimits, GlyphWikiIndex};
    use llmfont_qa::QualityGateConfig;
    use llmfont_vec::{
        AcceptedSample, CleanupSummary, FailureStage, SampleAttemptFailure,
        SampleExtractionOutcome, VectorizeMetrics, VectorizeMode,
    };

    let sample_rect = |ch: char, sid: &str| {
        let segs = vec![
            CubicSegment::from_line(Point::new(150.0, 80.0), Point::new(150.0, 700.0)),
            CubicSegment::from_line(Point::new(150.0, 700.0), Point::new(850.0, 700.0)),
            CubicSegment::from_line(Point::new(850.0, 700.0), Point::new(850.0, 80.0)),
            CubicSegment::from_line(Point::new(850.0, 80.0), Point::new(150.0, 80.0)),
        ];
        CanonicalGlyph::try_new(
            ch,
            vec![CubicContour::new(segs)],
            1000.0,
            GlyphProvenance::SampleGlyph {
                source_id: sid.into(),
                rank: 0,
            },
        )
        .unwrap()
    };

    let dir = tempdir().unwrap();
    let charset = TargetCharset::standard().unwrap();
    let gw_dump = dir.path().join("gw.txt");
    let mut lines = String::new();
    for ch in ['一', '十', '口', '日', '木', '水'] {
        let cp = ch as u32;
        lines.push_str(&format!("u{cp:04x} | u{cp:04x} | 1:0:0:20:100:180:100\n"));
    }
    std::fs::write(&gw_dump, lines).unwrap();
    let gw_index = GlyphWikiIndex::compile_from_dumps(&gw_dump, None, &charset).unwrap();

    let mut session =
        WorkspaceSession::open_writer(dir.path(), sample_overrides(GlyphStandard::Gb, 5)).unwrap();

    // Seed reused accepted sample '一', plus pending checkpoints for '十' and '口'.
    let yi = sample_rect('一', "yi");
    session
        .init_glyph('一', GlyphPath::Sample, &charset, "in-yi", "stage1")
        .unwrap();
    session
        .transition_glyph('一', GlyphStage::SampleExtracted, None, None, None, None)
        .unwrap();
    session
        .record_accepted_glyph('一', &yi, "k-yi", Some(0.9))
        .unwrap();
    session
        .init_glyph('十', GlyphPath::Sample, &charset, "in-shi", "stage1")
        .unwrap();
    session
        .init_glyph('口', GlyphPath::Sample, &charset, "in-kou", "stage1")
        .unwrap();

    let mut existing = BTreeMap::new();
    existing.insert('一', yi);

    let failed = vec![FailedSampleCommit {
        ch: '日',
        input_hash: "in-ri".into(),
        reason: "blank image".into(),
        model_id: "stage1".into(),
    }];
    let shi = sample_rect('十', "shi");
    let outcomes = vec![
        SampleOutcomeCommit {
            ch: '十',
            sample_key: "k-shi".into(),
            outcome: SampleExtractionOutcome::Accepted(Box::new(AcceptedSample {
                glyph: shi,
                source_id: "shi".into(),
                rank: 0,
                mode: VectorizeMode::Geometric,
                metrics: VectorizeMetrics {
                    iou: 0.99,
                    center_shift_x_upm: 0.0,
                    contour_count: 1,
                    outer_contour_count: 1,
                    hole_contour_count: 0,
                    segment_count: 4,
                    self_intersections: 0,
                    missing_extrema: 0,
                    input_components: 1,
                    detached_components_preserved: true,
                    input_holes: 0,
                    counters_preserved: true,
                    raster_width: 64,
                    raster_height: 64,
                },
                cleanup: CleanupSummary {
                    rolled_back_refit: false,
                    input_contours: 1,
                    output_contours: 1,
                    input_segments: 4,
                    output_segments: 4,
                },
                prior_failures: Vec::new(),
            })),
            winning_score: Some(0.95),
            warnings: vec!["prior attempt failed".into()],
        },
        SampleOutcomeCommit {
            ch: '口',
            sample_key: "k-kou".into(),
            outcome: SampleExtractionOutcome::FallbackToMissing {
                codepoint: '口',
                failures: vec![SampleAttemptFailure {
                    source_id: "kou".into(),
                    rank: 0,
                    stage: FailureStage::Vectorization,
                    reason: "empty".into(),
                }],
            },
            winning_score: None,
            warnings: Vec::new(),
        },
    ];
    let mut extra_warnings = BTreeMap::new();
    extra_warnings.insert('一', vec!["duplicate primary on 一".into()]);
    extra_warnings.insert('十', vec!["duplicate primary on 十".into()]);

    let rep = session
        .finalize_stage1_samples(
            &charset,
            &existing,
            &failed,
            &outcomes,
            &extra_warnings,
            &gw_index,
            GlyphStandard::Gb,
            ExpansionLimits::default(),
            &QualityGateConfig::default(),
        )
        .unwrap();

    assert_eq!(rep.confirmed_sample_glyphs.len(), 2);
    assert_eq!(
        session.get_glyph('日').unwrap().unwrap().stage,
        GlyphStage::FallbackToMissing
    );
    assert_eq!(
        session.get_glyph('口').unwrap().unwrap().stage,
        GlyphStage::FallbackToMissing
    );
    let shi_warns = rep
        .sample_warnings
        .iter()
        .find(|(ch, _)| *ch == '十')
        .map(|(_, ws)| ws.clone())
        .unwrap();
    assert!(shi_warns.iter().any(|w| w == "prior attempt failed"));
    assert!(shi_warns.iter().any(|w| w == "duplicate primary on 十"));
    let yi_warns = rep
        .sample_warnings
        .iter()
        .find(|(ch, _)| *ch == '一')
        .map(|(_, ws)| ws.clone())
        .unwrap();
    assert_eq!(yi_warns, vec!["duplicate primary on 一".to_string()]);

    // Re-running reused warning merge MUST NOT duplicate existing entries.
    let rep2 = session
        .finalize_stage1_samples(
            &charset,
            &rep.confirmed_sample_glyphs,
            &[],
            &[],
            &extra_warnings,
            &gw_index,
            GlyphStandard::Gb,
            ExpansionLimits::default(),
            &QualityGateConfig::default(),
        )
        .unwrap();
    let yi_warns_2 = rep2
        .sample_warnings
        .iter()
        .find(|(ch, _)| *ch == '一')
        .map(|(_, ws)| ws.clone())
        .unwrap();
    assert_eq!(yi_warns_2, vec!["duplicate primary on 一".to_string()]);

    // Atomicity/rollback: uninitialized '水' MUST roll back valid '木' failed group too.
    let rollback_failed = vec![FailedSampleCommit {
        ch: '木',
        input_hash: "in-mu".into(),
        reason: "corrupt".into(),
        model_id: "stage1".into(),
    }];
    let bad_outcomes = vec![SampleOutcomeCommit {
        ch: '水',
        sample_key: "k-shui".into(),
        outcome: SampleExtractionOutcome::FallbackToMissing {
            codepoint: '水',
            failures: Vec::new(),
        },
        winning_score: None,
        warnings: Vec::new(),
    }];
    let err = session
        .finalize_stage1_samples(
            &charset,
            &rep2.confirmed_sample_glyphs,
            &rollback_failed,
            &bad_outcomes,
            &BTreeMap::new(),
            &gw_index,
            GlyphStandard::Gb,
            ExpansionLimits::default(),
            &QualityGateConfig::default(),
        )
        .unwrap_err();
    assert!(matches!(err, CliError::Input(_)));
    assert!(
        session.get_glyph('木').unwrap().is_none(),
        "rollback must revert failed group commit on batch failure"
    );
}
