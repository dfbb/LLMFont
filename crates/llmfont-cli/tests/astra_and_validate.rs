use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

use llmfont_cli::{
    build_codex_args, run_validate_with_candidates, validate_astra_model, AstraAuditStatus,
    AstraPurpose, BudgetedAstraGate, CliError, CodexAstraConfig, CodexTransportOutput, GlyphPath,
    GlyphStage, MockCodexAdapter, SubprocessCodexAdapter, ValidateArgs, WorkspaceOverrides,
    WorkspaceSession, DEFAULT_ASTRA_MODEL,
};
use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, GlyphProvenance, Point, TargetCharset,
};
use llmfont_kage::GlyphStandard;
use llmfont_qa::{
    AstraPurpose as QaAstraPurpose, AstraReviewOutcome, AstraReviewRequest, AstraReviewer,
    AstraVerdict, ContactSheetEntry,
};
use tempfile::tempdir;

fn ws_overrides(max_calls: u64, model: &str) -> WorkspaceOverrides {
    WorkspaceOverrides {
        glyph_standard: Some(GlyphStandard::Gb),
        include_cp936_euro: Some(false),
        common_rule_version: Some("v1".into()),
        algorithm_version: Some("alg-1".into()),
        max_astra_calls: Some(max_calls),
        astra_model: Some(model.into()),
        ..WorkspaceOverrides::default()
    }
}

fn rect_glyph(ch: char, prov: GlyphProvenance) -> CanonicalGlyph {
    let segs = vec![
        CubicSegment::from_line(Point::new(100.0, 100.0), Point::new(100.0, 600.0)),
        CubicSegment::from_line(Point::new(100.0, 600.0), Point::new(600.0, 600.0)),
        CubicSegment::from_line(Point::new(600.0, 600.0), Point::new(600.0, 100.0)),
        CubicSegment::from_line(Point::new(600.0, 100.0), Point::new(100.0, 100.0)),
    ];
    CanonicalGlyph::try_new(ch, vec![CubicContour::new(segs)], 1000.0, prov).unwrap()
}

#[test]
fn rejects_bare_astra_model_and_emits_gpt_6_3_astra_argv_contract() {
    assert_eq!(DEFAULT_ASTRA_MODEL, "gpt-6.3-astra");
    assert!(validate_astra_model("astra").is_err());
    assert!(validate_astra_model(" ASTRA ").is_err());
    assert!(validate_astra_model("").is_err());
    assert_eq!(validate_astra_model("gpt-6.3-astra").unwrap(), "gpt-6.3-astra");
    assert_eq!(validate_astra_model("gpt-6.3-pro").unwrap(), "gpt-6.3-pro");

    // WorkspaceSession config sync must reject bare `astra`.
    let tmp = tempdir().unwrap();
    let err = match WorkspaceSession::open_writer(tmp.path(), ws_overrides(5, "astra")) {
        Ok(_) => panic!("expected bare astra rejection"),
        Err(e) => e,
    };
    assert!(matches!(err, CliError::Input(_)));

    // Default argv contract: contains `-m gpt-6.3-astra`, never `-m astra`.
    let cfg = CodexAstraConfig::default();
    let args = build_codex_args(
        &cfg,
        Path::new("/tmp/sheet.png"),
        Path::new("/tmp/schema.json"),
        Path::new("/tmp/out.json"),
    )
    .unwrap();
    assert_eq!(args[0], "exec");
    let m_idx = args.iter().position(|a| a == "-m").unwrap();
    assert_eq!(args[m_idx + 1], "gpt-6.3-astra");
    assert_ne!(args[m_idx + 1], "astra");
    assert!(args.contains(&"--output-schema".to_string()));
    assert!(args.contains(&"-i".to_string()));
    assert!(args.contains(&"-o".to_string()));
    assert!(args.contains(&"read-only".to_string()));
    assert!(args.contains(&"--ephemeral".to_string()));
    assert!(args.contains(&"--skip-git-repo-check".to_string()));
    assert_eq!(args.last().map(String::as_str), Some("-"));

    // CLI binary rejects `--astra-model astra`.
    let bin = env!("CARGO_BIN_EXE_llmfont");
    let out = Command::new(bin)
        .args([
            "validate",
            "--work-dir",
            tmp.path().to_str().unwrap(),
            "--astra-model",
            "astra",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(3));
}

#[test]
fn budgeted_gate_offline_memoization_and_non_refundable_budget_with_mock_transport() {
    let tmp = tempdir().unwrap();
    let mut session =
        WorkspaceSession::open_writer(tmp.path(), ws_overrides(4, DEFAULT_ASTRA_MODEL)).unwrap();
    let mut mock = MockCodexAdapter::new([
        CodexTransportOutput::ResponseJson(
            r#"{"verdict":"defect","items":[{"codepoint":"U+6C38","defect_type":"merged_strokes","region":"center","severity":"error","suggested_action":"common_rule"}]}"#.into(),
        ),
        CodexTransportOutput::ResponseJson(
            r#"{"verdict":"defect","items":[{"codepoint":"U+6C38","defect_type":"merged_strokes","region":"center","severity":"error","suggested_action":"common_rule"}]}"#.into(),
        ),
        CodexTransportOutput::ResponseJson(r#"{"verdict":"invalid"}"#.into()),
        CodexTransportOutput::Failed {
            status: AstraAuditStatus::Failed,
            message: "simulated transport failure".into(),
        },
        CodexTransportOutput::Failed {
            status: AstraAuditStatus::Timeout,
            message: "timed out".into(),
        },
    ]);

    // 0. Offline bypass never invokes transport and consumes zero budget.
    {
        let mut gate =
            BudgetedAstraGate::new(&mut session, &mut mock, DEFAULT_ASTRA_MODEL, true).unwrap();
        let outcome = gate
            .review(&AstraReviewRequest {
                purpose: QaAstraPurpose::HardGlyph,
                codepoints: vec!['永'],
                contact_sheet_png: b"png".to_vec(),
                context_note: None,
            })
            .unwrap();
        assert!(matches!(outcome, AstraReviewOutcome::OfflineBypass { .. }));
    }
    assert_eq!(mock.invoke_count(), 0);
    assert_eq!(session.astra_budget().unwrap().reserved_calls, 0);

    // 1. Success call consumes 1 and commits structured diagnosis.
    {
        let mut gate =
            BudgetedAstraGate::new(&mut session, &mut mock, DEFAULT_ASTRA_MODEL, false).unwrap();
        let outcome = gate
            .review(&AstraReviewRequest {
                purpose: QaAstraPurpose::HardGlyph,
                codepoints: vec!['永'],
                contact_sheet_png: b"png".to_vec(),
                context_note: Some("check center".into()),
            })
            .unwrap();
        match outcome {
            AstraReviewOutcome::Report(r) => {
                assert_eq!(r.verdict, AstraVerdict::Defect);
                assert_eq!(r.items.len(), 1);
            }
            other => panic!("expected Report, got {other:?}"),
        }
    }
    assert_eq!(session.astra_budget().unwrap().reserved_calls, 1);
    assert_eq!(mock.invoke_count(), 1);

    // 2. Identical (purpose, codepoints, contact_sheet_sha256) reuses committed diagnosis (0 transport calls).
    {
        let mut gate =
            BudgetedAstraGate::new(&mut session, &mut mock, DEFAULT_ASTRA_MODEL, false).unwrap();
        let outcome = gate
            .review(&AstraReviewRequest {
                purpose: QaAstraPurpose::HardGlyph,
                codepoints: vec!['永'],
                contact_sheet_png: b"png".to_vec(),
                context_note: None,
            })
            .unwrap();
        assert!(matches!(outcome, AstraReviewOutcome::Report(_)));
    }
    assert_eq!(session.astra_budget().unwrap().reserved_calls, 1);
    assert_eq!(mock.invoke_count(), 1);

    // 3. Changed contact sheet bytes MUST NOT reuse stale diagnosis.
    {
        let mut gate =
            BudgetedAstraGate::new(&mut session, &mut mock, DEFAULT_ASTRA_MODEL, false).unwrap();
        let outcome = gate
            .review(&AstraReviewRequest {
                purpose: QaAstraPurpose::HardGlyph,
                codepoints: vec!['永'],
                contact_sheet_png: b"png-after-rule-fix".to_vec(),
                context_note: None,
            })
            .unwrap();
        assert!(matches!(outcome, AstraReviewOutcome::Report(_)));
    }
    assert_eq!(session.astra_budget().unwrap().reserved_calls, 2);
    assert_eq!(mock.invoke_count(), 2);

    // Raise cap to 5 to cover invalid JSON, failed exit, timeout, and exhaustion.
    drop(session);
    let mut session =
        WorkspaceSession::open_writer(tmp.path(), ws_overrides(5, DEFAULT_ASTRA_MODEL)).unwrap();
    assert_eq!(session.astra_budget().unwrap().reserved_calls, 2);

    for (cp, expected_status) in [
        ('中', AstraAuditStatus::InvalidResponse),
        ('田', AstraAuditStatus::Failed),
        ('口', AstraAuditStatus::Timeout),
    ] {
        let mut gate =
            BudgetedAstraGate::new(&mut session, &mut mock, DEFAULT_ASTRA_MODEL, false).unwrap();
        let out = gate
            .review(&AstraReviewRequest {
                purpose: QaAstraPurpose::HardGlyph,
                codepoints: vec![cp],
                contact_sheet_png: b"png".to_vec(),
                context_note: None,
            })
            .unwrap();
        assert!(matches!(out, AstraReviewOutcome::OfflineBypass { .. }));
        assert_eq!(
            session.list_astra_audits().unwrap().last().unwrap().status,
            expected_status
        );
    }
    assert_eq!(session.astra_budget().unwrap().reserved_calls, 5);
    assert_eq!(mock.invoke_count(), 5);

    // 6. Budget exhausted (5/5): MUST NOT invoke transport.
    {
        let mut gate =
            BudgetedAstraGate::new(&mut session, &mut mock, DEFAULT_ASTRA_MODEL, false).unwrap();
        let out = gate
            .review(&AstraReviewRequest {
                purpose: QaAstraPurpose::HardGlyph,
                codepoints: vec!['日'],
                contact_sheet_png: b"png".to_vec(),
                context_note: None,
            })
            .unwrap();
        assert!(matches!(out, AstraReviewOutcome::OfflineBypass { .. }));
    }
    assert_eq!(mock.invoke_count(), 5);

    let audits = session.list_astra_audits().unwrap();
    assert_eq!(audits.len(), 5);
    assert_eq!(audits[0].purpose, AstraPurpose::HardGlyph);
    assert_eq!(audits[0].model_id, DEFAULT_ASTRA_MODEL);
    assert_eq!(audits[0].status, AstraAuditStatus::Committed);
    assert_ne!(
        audits[0].contact_sheet_sha256,
        audits[1].contact_sheet_sha256
    );
    assert!(mock
        .recorded_requests()
        .iter()
        .all(|r| r.model_id == DEFAULT_ASTRA_MODEL));
}

#[test]
fn validate_refuses_cleared_routine_and_sample_glyphs_via_gate_and_aggregates_common_rules() {
    let tmp = tempdir().unwrap();
    let charset = TargetCharset::standard().unwrap();
    let mut session =
        WorkspaceSession::open_writer(tmp.path(), ws_overrides(5, DEFAULT_ASTRA_MODEL)).unwrap();

    // Seed an Accepted Routine Glyph ('一') and a confirmed Sample Glyph ('永').
    session
        .init_glyph('一', GlyphPath::Missing, &charset, "in-1", "m")
        .unwrap();
    session
        .transition_glyph('一', GlyphStage::GeneratedAudited, None, None, None, None)
        .unwrap();
    let g_routine = rect_glyph(
        '一',
        GlyphProvenance::Generated {
            model: "flowvecfont-ref-xl".into(),
            refs: vec![],
            repair_round: 0,
        },
    );
    session
        .record_accepted_glyph('一', &g_routine, "k-1", None)
        .unwrap();

    session
        .init_glyph('永', GlyphPath::Sample, &charset, "in-y", "m")
        .unwrap();
    session
        .transition_glyph('永', GlyphStage::SampleExtracted, None, Some(0.95), None, None)
        .unwrap();
    let g_sample = rect_glyph(
        '永',
        GlyphProvenance::SampleGlyph {
            source_id: "s1".into(),
            rank: 0,
        },
    );
    session
        .record_accepted_glyph('永', &g_sample, "k-y", Some(0.95))
        .unwrap();

    let mut mock = MockCodexAdapter::new([CodexTransportOutput::ResponseJson(
        r#"{"verdict":"defect","items":[{"codepoint":"U+4E2D","defect_type":"stroke_weight_thin","severity":"warning","suggested_action":"common_rule"},{"codepoint":"U+7530","defect_type":"stroke_weight_thin","severity":"error","suggested_action":"common_rule"}]}"#.into(),
    )]);

    let make_entry = |ch: char| ContactSheetEntry {
        codepoint: ch,
        candidate: rect_glyph(
            ch,
            GlyphProvenance::Generated {
                model: "flowvecfont-ref-xl".into(),
                refs: vec![],
                repair_round: 0,
            },
        ),
        content_refs: vec![g_routine.clone(); 4],
        style_refs: vec![g_sample.clone(); 4],
        label: Some(format!("U+{:04X}", ch as u32)),
    };

    let args = ValidateArgs {
        work_dir: tmp.path().to_path_buf(),
        chars: None,
        sample_size: 8,
        offline: false,
        max_astra_calls: None,
        astra_model: DEFAULT_ASTRA_MODEL.into(),
        codex_bin: "codex".into(),
        timeout_secs: 30,
        report_out: Some(tmp.path().join("val-report.json")),
        sheet_out: Some(tmp.path().join("val-sheet.png")),
        kangxi_dir: None,
        flowvecfont_ckpt: None,
        extended_vae: None,
        #[cfg(feature = "fontdiffuser")]
        generator: llmfont_cli::GeneratorChoice::Flowvecfont,
        #[cfg(feature = "fontdiffuser")]
        fontdiffuser_dir: None,
    };

    // Cleared RoutineGlyph '一' MUST be rejected inside BudgetedAstraGate with 0 invocations.
    let err = run_validate_with_candidates(
        &mut session,
        &args,
        &[make_entry('一')],
        &mut mock,
        DEFAULT_ASTRA_MODEL,
        false,
    )
    .unwrap_err();
    assert!(matches!(err, CliError::Qa(_)));
    assert_eq!(mock.invoke_count(), 0);

    // Confirmed SampleGlyph '永' MUST be rejected inside BudgetedAstraGate with 0 invocations.
    let err = run_validate_with_candidates(
        &mut session,
        &args,
        &[make_entry('永')],
        &mut mock,
        DEFAULT_ASTRA_MODEL,
        false,
    )
    .unwrap_err();
    assert!(matches!(err, CliError::Qa(_)));
    assert_eq!(mock.invoke_count(), 0);

    // Pending candidates ('中', '田') run through validate, render Contact Sheet, aggregate common_rule fixes,
    // and DO NOT commit Routine Glyph clearance to SQLite.
    let report = run_validate_with_candidates(
        &mut session,
        &args,
        &[make_entry('中'), make_entry('田')],
        &mut mock,
        DEFAULT_ASTRA_MODEL,
        false,
    )
    .unwrap();
    assert_eq!(report.codepoints.len(), 2);
    assert_eq!(report.items.len(), 2);
    assert_eq!(report.items[0].defect_type, "stroke_weight_thin");
    assert_eq!(report.common_rule_counts.get("stroke_weight_thin"), Some(&2));
    assert!(!report.common_rule_hints.is_empty());
    assert!(tmp.path().join("val-report.json").is_file());
    assert!(tmp.path().join("val-sheet.png").is_file());
    assert_eq!(mock.invoke_count(), 1);
    assert!(session.get_glyph('中').unwrap().is_none());
    assert!(session.get_glyph('田').unwrap().is_none());

    // Prompt must document CAND / C1..C4 / S1..S4 columns and restrict defects to CAND.
    let prompt = &mock.recorded_requests()[0].prompt;
    assert!(prompt.contains("CAND"), "prompt missing CAND legend: {prompt}");
    assert!(prompt.contains("C1..C4"), "prompt missing C1..C4 legend: {prompt}");
    assert!(prompt.contains("S1..S4"), "prompt missing S1..S4 legend: {prompt}");

    // Online validate MUST fail with non-zero error on transport failure or invalid schema JSON,
    // instead of silently returning offline_bypass=true.
    let mut fail_mock = MockCodexAdapter::new([CodexTransportOutput::Failed {
        status: AstraAuditStatus::Failed,
        message: "codex exited 1".into(),
    }]);
    let err = run_validate_with_candidates(
        &mut session,
        &args,
        &[make_entry('中')],
        &mut fail_mock,
        DEFAULT_ASTRA_MODEL,
        false,
    )
    .unwrap_err();
    assert_eq!(err.exit_code(), llmfont_cli::ExitCode::RuntimeError);

    let mut invalid_mock = MockCodexAdapter::new([CodexTransportOutput::ResponseJson(
        r#"{"verdict":"broken"}"#.into(),
    )]);
    let err = run_validate_with_candidates(
        &mut session,
        &args,
        &[make_entry('田')],
        &mut invalid_mock,
        DEFAULT_ASTRA_MODEL,
        false,
    )
    .unwrap_err();
    assert_eq!(err.exit_code(), llmfont_cli::ExitCode::RuntimeError);

    // Offline mode still cleanly succeeds with explicit offline_bypass.
    let mut offline_mock = MockCodexAdapter::default();
    let off_rep = run_validate_with_candidates(
        &mut session,
        &args,
        &[make_entry('日')],
        &mut offline_mock,
        DEFAULT_ASTRA_MODEL,
        true,
    )
    .unwrap();
    assert!(off_rep.offline_bypass.is_some());
    assert!(off_rep.items.is_empty());
    assert_eq!(offline_mock.invoke_count(), 0);
}

#[test]
fn subprocess_adapter_handles_large_stderr_without_deadlock_and_rejects_foreign_codepoint() {
    let tmp = tempdir().unwrap();
    let fake_bin = tmp.path().join("fake-codex");
    fs::write(
        &fake_bin,
        r#"#!/usr/bin/env bash
set -euo pipefail
out=""
prev=""
for arg in "$@"; do
  if [ "$prev" = "-o" ]; then out="$arg"; fi
  prev="$arg"
done
cat >/dev/null
python3 -c 'import sys; sys.stderr.write("E" * 160000)'
printf '%s' '{"verdict":"defect","items":[{"codepoint":"U+6C34","defect_type":"bad","region":null,"severity":"error","suggested_action":"regenerate"}]}' > "$out"
"#,
    )
    .unwrap();
    let mut perms = fs::metadata(&fake_bin).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&fake_bin, perms).unwrap();

    let mut session =
        WorkspaceSession::open_writer(tmp.path(), ws_overrides(3, DEFAULT_ASTRA_MODEL)).unwrap();
    let mut transport = SubprocessCodexAdapter::new(CodexAstraConfig {
        codex_bin: fake_bin,
        timeout: Duration::from_secs(5),
        ..CodexAstraConfig::default()
    });
    let mut gate =
        BudgetedAstraGate::new(&mut session, &mut transport, DEFAULT_ASTRA_MODEL, false).unwrap();
    let out = gate
        .review(&AstraReviewRequest {
            purpose: QaAstraPurpose::HardGlyph,
            codepoints: vec!['永'],
            contact_sheet_png: b"sheet".to_vec(),
            context_note: None,
        })
        .unwrap();
    assert!(matches!(out, AstraReviewOutcome::OfflineBypass { .. }));
    let audits = session.list_astra_audits().unwrap();
    assert_eq!(audits.len(), 1);
    assert_eq!(audits[0].status, AstraAuditStatus::InvalidResponse);
}
