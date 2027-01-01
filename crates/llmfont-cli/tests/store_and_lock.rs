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
