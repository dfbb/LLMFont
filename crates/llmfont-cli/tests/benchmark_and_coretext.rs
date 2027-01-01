use std::collections::BTreeSet;
use std::path::Path;

use llmfont_cli::{
    assert_no_leakage, build_style_split, compute_ssim, discover_five_style_splits,
    run_benchmark_suite, verify_coretext_smoke, BenchmarkEvalInput, BenchmarkEvalOutput,
    BenchmarkEvaluator, BenchmarkThresholds, CalligraphyStyle, CliError,
};
use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, GlyphProvenance, GrayBitmap, Point,
};
use tempfile::tempdir;

fn rect_glyph(ch: char, x0: f64, x1: f64) -> CanonicalGlyph {
    let segs = vec![
        CubicSegment::from_line(Point::new(x0, 100.0), Point::new(x0, 700.0)),
        CubicSegment::from_line(Point::new(x0, 700.0), Point::new(x1, 700.0)),
        CubicSegment::from_line(Point::new(x1, 700.0), Point::new(x1, 100.0)),
        CubicSegment::from_line(Point::new(x1, 100.0), Point::new(x0, 100.0)),
    ];
    CanonicalGlyph::try_new(
        ch,
        vec![CubicContour::new(segs)],
        1000.0,
        GlyphProvenance::Generated {
            model: "test".into(),
            refs: vec![],
            repair_round: 0,
        },
    )
    .unwrap()
}

#[test]
fn versioned_thresholds_validate_and_reject_invalid_values() {
    let def = BenchmarkThresholds::default();
    assert!((def.hybrid_escalation_min_iou - 0.78).abs() < 1e-6);
    def.validate().unwrap();
    let json = serde_json::to_string(&def).unwrap();
    let parsed: BenchmarkThresholds = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed, def);

    let mut bad_iou = def.clone();
    bad_iou.per_style_min_iou = 1.5;
    assert!(matches!(bad_iou.validate(), Err(CliError::Input(_))));

    let mut bad_ver = def;
    bad_ver.schema_version = String::new();
    assert!(matches!(bad_ver.validate(), Err(CliError::Input(_))));
}

#[test]
fn five_style_splits_enforce_strict_zero_leakage_on_real_tests_datasets() {
    let tests_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests");
    if !tests_root.is_dir() {
        return;
    }
    let splits_a = discover_five_style_splits(&tests_root, 42, 8, 8).unwrap();
    let splits_b = discover_five_style_splits(&tests_root, 42, 8, 8).unwrap();
    assert_eq!(splits_a.len(), 5);
    assert_eq!(splits_a, splits_b);

    let expected_styles = [
        CalligraphyStyle::Songti,
        CalligraphyStyle::Kaishu,
        CalligraphyStyle::Xingshu,
        CalligraphyStyle::Lishu,
        CalligraphyStyle::Weibei,
    ];
    let gbk = llmfont_core::TargetCharset::standard().unwrap();
    for style in expected_styles {
        let s = splits_a.iter().find(|sp| sp.style == style).unwrap();
        assert_eq!(s.style_chars.len(), 8);
        assert_eq!(s.eval_chars.len(), 8);
        for &ch in s.style_chars.iter().chain(&s.eval_chars) {
            assert!(
                gbk.is_han(ch),
                "Bug #8: non-GBK {} char U+{:04X} must be excluded",
                style.as_str(),
                ch as u32
            );
        }
        assert_no_leakage(
            &s.style_chars,
            &s.eval_chars,
            &s.style_chars,
            &s.excluded_content_refs,
            style == CalligraphyStyle::Songti,
        )
        .unwrap();
        if style == CalligraphyStyle::Songti {
            assert_eq!(s.excluded_content_refs, s.eval_chars);
        }
    }

    // Leakage detector MUST reject overlap between eval and style/train/content-ref sets.
    let s_chars = vec!['一', '十', '口', '日'];
    let leak_err = assert_no_leakage(&s_chars, &['日', '中'], &[], &[], false).unwrap_err();
    assert!(matches!(leak_err, CliError::Input(_)));

    let songti_leak = assert_no_leakage(&['一'], &['中'], &[], &[], true).unwrap_err();
    assert!(matches!(songti_leak, CliError::Input(_)));

    let small_err = build_style_split(CalligraphyStyle::Kaishu, &['一', '十'], 1, 2, 2).unwrap_err();
    assert!(matches!(small_err, CliError::Input(_)));
}

struct FakeBenchEval {
    fail_style: CalligraphyStyle,
}

impl BenchmarkEvaluator for FakeBenchEval {
    fn evaluate_char(&mut self, input: &BenchmarkEvalInput) -> Result<BenchmarkEvalOutput, CliError> {
        let good = rect_glyph(input.codepoint, 200.0, 800.0);
        if input.style == self.fail_style {
            // Deliberately shifted/failing candidate ONLY on one style to ensure global mean never masks it.
            let bad = rect_glyph(input.codepoint, 50.0, 220.0);
            Ok(BenchmarkEvalOutput {
                reference: good,
                candidate: Some(bad),
                kage_passed: false,
                expected_defect: true,
                flagged_defect: false, // false negative
                token_len: 600,
                compressed_token_len: Some(400),
            })
        } else {
            Ok(BenchmarkEvalOutput {
                reference: good.clone(),
                candidate: Some(good),
                kage_passed: true,
                expected_defect: false,
                flagged_defect: false,
                token_len: 180,
                compressed_token_len: Some(180),
            })
        }
    }
}

#[test]
fn benchmark_suite_reports_per_style_metrics_individually_without_global_masking() {
    let tmp = tempdir().unwrap();
    let chars: Vec<char> = "一十口日中木水永田明好国风龙福繁".chars().collect();
    let splits: Vec<_> = CalligraphyStyle::ALL
        .into_iter()
        .map(|st| build_style_split(st, &chars, 7, 4, 4).unwrap())
        .collect();
    let thresholds = BenchmarkThresholds::default();
    let mut eval = FakeBenchEval {
        fail_style: CalligraphyStyle::Lishu,
    };
    let report_path = tmp.path().join("benchmark.json");
    let report = run_benchmark_suite(
        &splits,
        &thresholds,
        7,
        None,
        &mut eval,
        Some(&report_path),
    )
    .unwrap();

    // Global average would look ~0.8, but Lishu failed so overall suite MUST fail.
    assert!(!report.passed);
    assert_eq!(report.styles.len(), 5);
    assert!(report_path.is_file());

    let lishu = report
        .styles
        .iter()
        .find(|s| s.style == CalligraphyStyle::Lishu)
        .unwrap();
    assert!(!lishu.passed);
    assert_eq!(lishu.false_negative_rate, 1.0);
    assert_eq!(lishu.kage_pass_rate, 0.0);

    let kaishu = report
        .styles
        .iter()
        .find(|s| s.style == CalligraphyStyle::Kaishu)
        .unwrap();
    assert!(kaishu.passed);
    assert!((kaishu.mean_iou - 1.0).abs() < 1e-6);
    assert!((kaishu.mean_ssim - 1.0).abs() < 1e-6);

    // Stage 1 overflow buckets track Lishu's 600-token glyphs in (513..=1024).
    assert_eq!(report.overflow.raw_le_256, 16);
    assert_eq!(report.overflow.raw_513_to_1024, 4);

    // Sanity check SSIM identity.
    let mut bm = GrayBitmap::new(16, 16).unwrap();
    bm.set(4, 4, 255);
    assert!((compute_ssim(&bm, &bm) - 1.0).abs() < 1e-6);

    let _unused: BTreeSet<char> = BTreeSet::new();
}

#[test]
fn coretext_smoke_handles_platform_boundary_cleanly() {
    let res = verify_coretext_smoke(b"not-a-font", &['一', 'A']);
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        assert!(matches!(res, Err(CliError::Input(_))));
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        assert!(res.is_err());
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn coretext_smoke_renders_real_ttf_without_system_fallback_on_macos_arm64() {
    use llmfont_core::{GlyphProvenance, TargetCharset};
    use llmfont_ttf::{compile_ttf_subset, CompileOptions};

    let charset = TargetCharset::standard().unwrap();
    let plane2 = charset.plane2_han_chars()[0];
    let sample_chars = ['一', '永', plane2, 'A', ' ', '。', 'あ'];
    let glyphs: Vec<CanonicalGlyph> = sample_chars
        .iter()
        .map(|&ch| {
            let adv = if ch.is_ascii() { 500.0 } else { 1000.0 };
            if charset.is_space(ch) {
                CanonicalGlyph::try_new_for_charset(
                    ch,
                    Vec::new(),
                    adv,
                    GlyphProvenance::NotoFallback,
                    &charset,
                )
                .unwrap()
            } else {
                let segs = vec![
                    CubicSegment::from_line(Point::new(100.0, 80.0), Point::new(100.0, 720.0)),
                    CubicSegment::from_line(Point::new(100.0, 720.0), Point::new(700.0, 720.0)),
                    CubicSegment::from_line(Point::new(700.0, 720.0), Point::new(700.0, 80.0)),
                    CubicSegment::from_line(Point::new(700.0, 80.0), Point::new(100.0, 80.0)),
                ];
                let prov = if charset.is_han(ch) {
                    GlyphProvenance::SampleGlyph {
                        source_id: "ct-smoke".into(),
                        rank: 0,
                    }
                } else {
                    GlyphProvenance::NotoFallback
                };
                CanonicalGlyph::try_new_for_charset(ch, vec![CubicContour::new(segs)], adv, prov, &charset)
                    .unwrap()
            }
        })
        .collect();
    let opts = CompileOptions {
        include_legacy_pua_aliases: false,
        verify_readback: true,
        ..CompileOptions::default()
    };
    let compiled = compile_ttf_subset(&glyphs, &charset, &opts).unwrap();
    let report = verify_coretext_smoke(&compiled.bytes, &sample_chars).unwrap();
    assert_eq!(report.verified_codepoints.len(), sample_chars.len());
    assert!(report.ink_pixels_total > 0);
}
