use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

use llmfont_cli::{
    build_codex_args, run_validate_with_candidates, validate_astra_model, AstraAuditStatus,
    AstraPurpose, CliError, CodexAstraAdapter, CodexAstraConfig, ContentAddressedCache, GlyphPath,
    GlyphStage, ValidateArgs, WorkspaceConfig, WorkspaceStore, DEFAULT_ASTRA_MODEL,
};
use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, GlyphProvenance, Point, TargetCharset,
};
use llmfont_kage::GlyphStandard;
use llmfont_qa::{
    review_validation_sheet, AstraPurpose as QaAstraPurpose, AstraReviewOutcome,
    AstraReviewRequest, AstraReviewer, AstraVerdict, ContactSheetEntry,
};
use tempfile::tempdir;

fn ws_cfg(max_calls: u64, model: &str) -> WorkspaceConfig {
    WorkspaceConfig {
        glyph_standard: GlyphStandard::Gb,
        include_cp936_euro: false,
        common_rule_version: "v1".into(),
        algorithm_version: "alg-1".into(),
        max_astra_calls: max_calls,
        astra_model: model.into(),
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

fn write_fake_codex(dir: &Path, script_body: &str) -> std::path::PathBuf {
    let path = dir.join("fake-codex");
    let full = format!("#!/usr/bin/env bash\nset -euo pipefail\n{script_body}\n");
    fs::write(&path, full).unwrap();
    let mut perms = fs::metadata(&path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&path, perms).unwrap();
    path
}

#[test]
fn rejects_bare_astra_model_and_emits_gpt_6_3_astra_argv_contract() {
    assert_eq!(DEFAULT_ASTRA_MODEL, "gpt-6.3-astra");
    assert!(validate_astra_model("astra").is_err());
    assert!(validate_astra_model(" ASTRA ").is_err());
    assert!(validate_astra_model("").is_err());
    assert_eq!(validate_astra_model("gpt-6.3-astra").unwrap(), "gpt-6.3-astra");
    assert_eq!(validate_astra_model("gpt-6.3-pro").unwrap(), "gpt-6.3-pro");

    // WorkspaceStore config sync must reject bare `astra`.
    let tmp = tempdir().unwrap();
    let err = match WorkspaceStore::open_writer(tmp.path(), &ws_cfg(5, "astra")) {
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

    // Explicit valid override works.
    let override_cfg = CodexAstraConfig {
        model_id: "gpt-6.3-custom".into(),
        ..cfg
    };
    let oargs = build_codex_args(
        &override_cfg,
        Path::new("/tmp/sheet.png"),
        Path::new("/tmp/schema.json"),
        Path::new("/tmp/out.json"),
    )
    .unwrap();
    let om_idx = oargs.iter().position(|a| a == "-m").unwrap();
    assert_eq!(oargs[om_idx + 1], "gpt-6.3-custom");

    // CLI binary rejects `--astra-model astra`.
    let bin = env!("CARGO_BIN_EXE_llmfont");
    let out = Command::new(bin)
        .args(["validate", "--work-dir", tmp.path().to_str().unwrap(), "--astra-model", "astra"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(3));
}

#[test]
fn offline_adapter_never_spawns_codex_and_consumes_zero_budget() {
    let tmp = tempdir().unwrap();
    let marker = tmp.path().join("spawned");
    let fake_bin = write_fake_codex(tmp.path(), &format!("touch '{}'\nexit 1", marker.display()));
    let mut store = WorkspaceStore::open_writer(tmp.path(), &ws_cfg(3, DEFAULT_ASTRA_MODEL)).unwrap();
    let mut adapter = CodexAstraAdapter::new(
        &mut store,
        CodexAstraConfig {
            codex_bin: fake_bin,
            offline: true,
            ..CodexAstraConfig::default()
        },
    );
    let req = AstraReviewRequest {
        purpose: QaAstraPurpose::HardGlyph,
        codepoints: vec!['永'],
        contact_sheet_png: b"png".to_vec(),
        context_note: None,
    };
    let outcome = adapter.review(&req).unwrap();
    assert!(matches!(outcome, AstraReviewOutcome::OfflineBypass { .. }));
    assert!(!marker.exists());
    assert_eq!(store.astra_budget().unwrap().reserved_calls, 0);
}

#[test]
fn adapter_reserves_non_refundable_budget_across_outcomes_and_reuses_committed_diagnosis() {
    let tmp = tempdir().unwrap();
    let mode_file = tmp.path().join("mode");
    let count_file = tmp.path().join("count");
    let argv_log = tmp.path().join("argv.log");

    let fake_bin = write_fake_codex(
        tmp.path(),
        &format!(
            r#"
mode="$(cat '{mode}')"
echo "$@" >> '{argv}'
c=0
if [ -f '{cnt}' ]; then c="$(cat '{cnt}')"; fi
echo $((c + 1)) > '{cnt}'
out=""
prev=""
for arg in "$@"; do
  if [ "$prev" = "-o" ]; then out="$arg"; fi
  prev="$arg"
done
cat >/dev/null
case "$mode" in
  ok)
    printf '%s' '{{"verdict":"defect","items":[{{"codepoint":"U+6C38","defect_type":"merged_strokes","region":"center","severity":"error","suggested_action":"common_rule"}}]}}' > "$out"
    ;;
  bad_json)
    printf '%s' '{{"verdict":"invalid"}}' > "$out"
    ;;
  fail)
    echo "simulated failure" >&2
    exit 1
    ;;
  timeout)
    sleep 5
    ;;
esac
"#,
            mode = mode_file.display(),
            argv = argv_log.display(),
            cnt = count_file.display(),
        ),
    );

    let mut store = WorkspaceStore::open_writer(tmp.path(), &ws_cfg(4, DEFAULT_ASTRA_MODEL)).unwrap();
    let cfg = CodexAstraConfig {
        codex_bin: fake_bin,
        timeout: Duration::from_millis(300),
        ..CodexAstraConfig::default()
    };

    // 1. Success call consumes 1 and commits structured diagnosis.
    fs::write(&mode_file, "ok").unwrap();
    {
        let mut adapter = CodexAstraAdapter::new(&mut store, cfg.clone());
        let outcome = adapter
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
    assert_eq!(store.astra_budget().unwrap().reserved_calls, 1);

    // 2. Resuming with identical committed (purpose, codepoints, contact_sheet_sha256) reuses diagnosis with ZERO spawn or extra budget.
    {
        let mut adapter = CodexAstraAdapter::new(&mut store, cfg.clone());
        let outcome = adapter
            .review(&AstraReviewRequest {
                purpose: QaAstraPurpose::HardGlyph,
                codepoints: vec!['永'],
                contact_sheet_png: b"png".to_vec(),
                context_note: None,
            })
            .unwrap();
        assert!(matches!(outcome, AstraReviewOutcome::Report(_)));
    }
    assert_eq!(store.astra_budget().unwrap().reserved_calls, 1);
    assert_eq!(fs::read_to_string(&count_file).unwrap().trim(), "1");

    // 2b. P-27: changed contact sheet bytes (after Common Rule Fix) MUST NOT reuse stale diagnosis.
    {
        let mut adapter = CodexAstraAdapter::new(&mut store, cfg.clone());
        let outcome = adapter
            .review(&AstraReviewRequest {
                purpose: QaAstraPurpose::HardGlyph,
                codepoints: vec!['永'],
                contact_sheet_png: b"png-after-rule-fix".to_vec(),
                context_note: None,
            })
            .unwrap();
        assert!(matches!(outcome, AstraReviewOutcome::Report(_)));
    }
    assert_eq!(store.astra_budget().unwrap().reserved_calls, 2);
    assert_eq!(fs::read_to_string(&count_file).unwrap().trim(), "2");

    // Reset budget to 5 via direct reopen so remaining invalid/fail/timeout sub-checks fit cleanly.
    drop(store);
    let mut store = WorkspaceStore::open_writer(tmp.path(), &ws_cfg(5, DEFAULT_ASTRA_MODEL)).unwrap();

    // 3. Invalid JSON consumes 1 non-refundably and degrades to OfflineBypass.
    fs::write(&mode_file, "bad_json").unwrap();
    {
        let mut adapter = CodexAstraAdapter::new(&mut store, cfg.clone());
        let out = adapter
            .review(&AstraReviewRequest {
                purpose: QaAstraPurpose::HardGlyph,
                codepoints: vec!['中'],
                contact_sheet_png: b"png".to_vec(),
                context_note: None,
            })
            .unwrap();
        assert!(matches!(out, AstraReviewOutcome::OfflineBypass { .. }));
    }
    assert_eq!(store.astra_budget().unwrap().reserved_calls, 3);

    // 4. Non-zero exit consumes 1 non-refundably and degrades to OfflineBypass.
    fs::write(&mode_file, "fail").unwrap();
    {
        let mut adapter = CodexAstraAdapter::new(&mut store, cfg.clone());
        let out = adapter
            .review(&AstraReviewRequest {
                purpose: QaAstraPurpose::HardGlyph,
                codepoints: vec!['田'],
                contact_sheet_png: b"png".to_vec(),
                context_note: None,
            })
            .unwrap();
        assert!(matches!(out, AstraReviewOutcome::OfflineBypass { .. }));
    }
    assert_eq!(store.astra_budget().unwrap().reserved_calls, 4);

    // 5. Timeout consumes the 5th and final slot non-refundably.
    fs::write(&mode_file, "timeout").unwrap();
    {
        let mut adapter = CodexAstraAdapter::new(&mut store, cfg.clone());
        let out = adapter
            .review(&AstraReviewRequest {
                purpose: QaAstraPurpose::HardGlyph,
                codepoints: vec!['口'],
                contact_sheet_png: b"png".to_vec(),
                context_note: None,
            })
            .unwrap();
        assert!(matches!(out, AstraReviewOutcome::OfflineBypass { .. }));
    }
    assert_eq!(store.astra_budget().unwrap().reserved_calls, 5);

    // 6. Budget exhausted (5/5): 6th call MUST NOT spawn codex.
    fs::write(&mode_file, "ok").unwrap();
    {
        let mut adapter = CodexAstraAdapter::new(&mut store, cfg);
        let out = adapter
            .review(&AstraReviewRequest {
                purpose: QaAstraPurpose::HardGlyph,
                codepoints: vec!['日'],
                contact_sheet_png: b"png".to_vec(),
                context_note: None,
            })
            .unwrap();
        assert!(matches!(out, AstraReviewOutcome::OfflineBypass { .. }));
    }
    assert_eq!(fs::read_to_string(&count_file).unwrap().trim(), "5");

    // Verify SQLite audit records hold purpose, model_id, verdict, sheet hash, and status.
    let audits = store.list_astra_audits().unwrap();
    assert_eq!(audits.len(), 5);
    assert_eq!(audits[0].purpose, AstraPurpose::HardGlyph);
    assert_eq!(audits[0].model_id, "gpt-6.3-astra");
    assert_eq!(audits[0].status, AstraAuditStatus::Committed);
    assert_eq!(audits[0].verdict.as_deref(), Some("defect"));
    assert!(audits[0].contact_sheet_sha256.is_some());
    assert_ne!(audits[0].contact_sheet_sha256, audits[1].contact_sheet_sha256);
    assert_eq!(audits[2].status, AstraAuditStatus::InvalidResponse);
    assert_eq!(audits[3].status, AstraAuditStatus::Failed);
    assert_eq!(audits[4].status, AstraAuditStatus::Timeout);

    // Reopening workspace preserves consumed budget (never resets!).
    drop(store);
    let reopened = WorkspaceStore::open_writer(tmp.path(), &ws_cfg(5, DEFAULT_ASTRA_MODEL)).unwrap();
    assert_eq!(reopened.astra_budget().unwrap().reserved_calls, 5);

    // Verify recorded argv never passed bare `-m astra`.
    let logged = fs::read_to_string(&argv_log).unwrap();
    assert!(logged.contains("-m gpt-6.3-astra"));
    assert!(!logged.contains("-m astra "));
}

#[test]
fn validate_refuses_cleared_routine_and_sample_glyphs_and_aggregates_common_rules() {
    let tmp = tempdir().unwrap();
    let charset = TargetCharset::standard().unwrap();
    let cache = ContentAddressedCache::new(tmp.path().join("cache"));
    let mut store = WorkspaceStore::open_writer(tmp.path(), &ws_cfg(5, DEFAULT_ASTRA_MODEL)).unwrap();

    // Seed an Accepted Routine Glyph ('一') and a confirmed Sample Glyph ('永').
    store.init_glyph('一', GlyphPath::Missing, &charset, "in-1", "m").unwrap();
    store.transition_glyph('一', GlyphStage::GeneratedAudited, None, None, None, None).unwrap();
    let g_routine = rect_glyph(
        '一',
        GlyphProvenance::Generated {
            model: "flowvecfont-ref-xl".into(),
            refs: vec![],
            repair_round: 0,
        },
    );
    store.record_accepted_glyph(&cache, '一', &g_routine, "k-1", None).unwrap();

    store.init_glyph('永', GlyphPath::Sample, &charset, "in-y", "m").unwrap();
    store.transition_glyph('永', GlyphStage::SampleExtracted, None, Some(0.95), None, None).unwrap();
    let g_sample = rect_glyph(
        '永',
        GlyphProvenance::SampleGlyph {
            source_id: "s1".into(),
            rank: 0,
        },
    );
    store.record_accepted_glyph(&cache, '永', &g_sample, "k-y", Some(0.95)).unwrap();

    let count_file = tmp.path().join("spawns");
    let fake_bin = write_fake_codex(
        tmp.path(),
        &format!(
            r#"
c=0
if [ -f '{cnt}' ]; then c="$(cat '{cnt}')"; fi
echo $((c + 1)) > '{cnt}'
out=""
prev=""
for arg in "$@"; do
  if [ "$prev" = "-o" ]; then out="$arg"; fi
  prev="$arg"
done
cat >/dev/null
printf '%s' '{{"verdict":"defect","items":[{{"codepoint":"U+4E2D","defect_type":"stroke_weight_thin","severity":"warning","suggested_action":"common_rule"}},{{"codepoint":"U+7530","defect_type":"stroke_weight_thin","severity":"error","suggested_action":"common_rule"}}]}}' > "$out"
"#,
            cnt = count_file.display()
        ),
    );
    let codex_cfg = CodexAstraConfig {
        codex_bin: fake_bin,
        ..CodexAstraConfig::default()
    };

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
        codex_bin: codex_cfg.codex_bin.clone(),
        timeout_secs: 30,
        report_out: Some(tmp.path().join("val-report.json")),
        sheet_out: Some(tmp.path().join("val-sheet.png")),
        kangxi_dir: None,
        flowvecfont_ckpt: None,
        #[cfg(feature = "fontdiffuser")]
        generator: llmfont_cli::GeneratorChoice::Flowvecfont,
        #[cfg(feature = "fontdiffuser")]
        fontdiffuser_dir: None,
    };

    // Routing cleared RoutineGlyph '一' MUST fail with ZERO codex spawns.
    let err = run_validate_with_candidates(&mut store, &args, &[make_entry('一')], &codex_cfg).unwrap_err();
    assert!(matches!(err, CliError::Qa(_)));
    assert!(!count_file.exists());

    // Routing confirmed SampleGlyph '永' MUST fail with ZERO codex spawns.
    let err = run_validate_with_candidates(&mut store, &args, &[make_entry('永')], &codex_cfg).unwrap_err();
    assert!(matches!(err, CliError::Qa(_)));
    assert!(!count_file.exists());

    // Direct qa gate also agrees.
    let mut adapter = CodexAstraAdapter::new(&mut store, codex_cfg.clone());
    assert!(review_validation_sheet(&mut adapter, &['一'], &['一'], &['永'], b"png".to_vec(), None).is_err());

    // Pending candidates ('中', '田') run through validate, render Contact Sheet, aggregate common_rule fixes,
    // and DO NOT commit Routine Glyph clearance to SQLite.
    let report = run_validate_with_candidates(
        &mut store,
        &args,
        &[make_entry('中'), make_entry('田')],
        &codex_cfg,
    )
    .unwrap();
    assert_eq!(report.codepoints.len(), 2);
    assert_eq!(report.common_rule_counts.get("stroke_weight_thin"), Some(&2));
    assert!(!report.common_rule_hints.is_empty());
    assert!(tmp.path().join("val-report.json").is_file());
    assert!(tmp.path().join("val-sheet.png").is_file());
    assert_eq!(fs::read_to_string(&count_file).unwrap().trim(), "1");
    assert!(store.get_glyph('中').unwrap().is_none());
    assert!(store.get_glyph('田').unwrap().is_none());
}

#[test]
fn codex_large_stderr_never_deadlocks_and_foreign_codepoint_is_rejected() {
    let tmp = tempdir().unwrap();
    // S-08: write >128 KB to stderr AND return a foreign codepoint U+6C34 for request U+6C38 (P-28).
    let fake_bin = write_fake_codex(
        tmp.path(),
        r#"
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
    );
    let mut store = WorkspaceStore::open_writer(tmp.path(), &ws_cfg(3, DEFAULT_ASTRA_MODEL)).unwrap();
    let mut adapter = CodexAstraAdapter::new(
        &mut store,
        CodexAstraConfig {
            codex_bin: fake_bin,
            timeout: Duration::from_secs(5),
            ..CodexAstraConfig::default()
        },
    );
    let out = adapter
        .review(&AstraReviewRequest {
            purpose: QaAstraPurpose::HardGlyph,
            codepoints: vec!['永'],
            contact_sheet_png: b"sheet".to_vec(),
            context_note: None,
        })
        .unwrap();
    assert!(matches!(out, AstraReviewOutcome::OfflineBypass { .. }));
    let audits = store.list_astra_audits().unwrap();
    assert_eq!(audits.len(), 1);
    assert_eq!(audits[0].status, AstraAuditStatus::InvalidResponse);
}
