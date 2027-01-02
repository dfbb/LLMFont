#![allow(clippy::result_large_err)]

mod common;

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use common::create_staged_noto_dir;
use llmfont_cli::{
    prepare_glyphwiki_index, prepare_noto_bundle, run_build_with_synthesizer, AssetFetcher,
    BuildArgs, BuildStage, CliError, ExitCode, GlyphPath, GlyphStage, MockCodexAdapter,
    VectorizerChoice, WorkspaceOverrides, WorkspaceSession, DEFAULT_ASTRA_MODEL,
};
use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, GlyphProvenance, Point, ReadOnlyFont,
    RepairDirective, TargetCharset,
};
use llmfont_gen::{
    can_fit_glyph_in_budget, CodecConfig, CompressionConfig, ConditioningSession, GenError,
    GenResult, MissingGlyphSynthesizer, ResolvedConditioning, SynthesisOutcome, SynthesisParams,
};
use llmfont_img::{RawManifestEntry, SampleManifest};
use llmfont_kage::{GlyphStandard, GlyphWikiIndex};
use llmfont_ttf::StylePairing;
use llmfont_vec::{
    HybridPolicyConfig, SampleGlyphExtractor, StarVectorProvider, VectorizeConfig, VectorizeMode,
};
use tempfile::tempdir;

struct NoNet;
impl AssetFetcher for NoNet {
    fn fetch_to_file(&self, url: &str, _dest: &Path) -> Result<(), CliError> {
        panic!("unexpected network fetch: {url}");
    }
}

fn rect_glyph(
    ch: char,
    charset: &TargetCharset,
    prov: GlyphProvenance,
    adv: f64,
) -> CanonicalGlyph {
    common::rect_glyph_bounds(ch, charset, prov, adv, 150.0, 80.0, 850.0, 700.0)
}

fn tiny_degenerate_glyph(ch: char, prov: GlyphProvenance) -> CanonicalGlyph {
    // Valid non-empty off-center narrow bar (bbox 50x600 >= 40, centroid offset 375 > 240)
    // so it fails local Quality Gate as HardGlyph and retains valid best as Unresolved.
    let segs = vec![
        CubicSegment::from_line(Point::new(100.0, 100.0), Point::new(100.0, 700.0)),
        CubicSegment::from_line(Point::new(100.0, 700.0), Point::new(150.0, 700.0)),
        CubicSegment::from_line(Point::new(150.0, 700.0), Point::new(150.0, 100.0)),
        CubicSegment::from_line(Point::new(150.0, 100.0), Point::new(100.0, 100.0)),
    ];
    CanonicalGlyph::try_new(ch, vec![CubicContour::new(segs)], 1000.0, prov).unwrap()
}

fn write_sample_bmp(path: &Path, filled: bool, variant: u8) {
    let w = 64u32;
    let h = 64u32;
    let row_bytes = w * 3;
    let pixel_size = row_bytes * h;
    let file_size = 54 + pixel_size;
    let mut bmp = Vec::with_capacity(file_size as usize);
    bmp.extend_from_slice(b"BM");
    bmp.extend_from_slice(&file_size.to_le_bytes());
    bmp.extend_from_slice(&0u32.to_le_bytes());
    bmp.extend_from_slice(&54u32.to_le_bytes());
    bmp.extend_from_slice(&40u32.to_le_bytes());
    bmp.extend_from_slice(&w.to_le_bytes());
    bmp.extend_from_slice(&h.to_le_bytes());
    bmp.extend_from_slice(&1u16.to_le_bytes());
    bmp.extend_from_slice(&24u16.to_le_bytes());
    bmp.extend_from_slice(&0u32.to_le_bytes());
    bmp.extend_from_slice(&pixel_size.to_le_bytes());
    bmp.extend_from_slice(&[0u8; 16]);
    let pad = 12 + u32::from(variant);
    for y in 0..h {
        for x in 0..w {
            let ink = filled && x >= pad && x < w - pad && y >= pad && y < h - pad;
            let v = if ink { 0u8 } else { 255u8 };
            bmp.extend_from_slice(&[v, v, v]);
        }
    }
    fs::write(path, bmp).unwrap();
}

fn stage_noto_and_gw(tmp: &Path, work: &Path, charset: &TargetCharset) {
    let noto_dir = tmp.join("noto");
    let _ = create_staged_noto_dir(&noto_dir, charset, None, false);

    let gw_dump = tmp.join("dump_newest_only.txt");
    let mut lines = String::with_capacity(charset.han_chars().len() * 44);
    for &ch in charset.han_chars() {
        let cp = ch as u32;
        if cp == 0x6C38 {
            lines.push_str(&format!("u{cp:04x}-j | u{cp:04x}-j | 1:0:0:20:100:180:100\n"));
        } else {
            lines.push_str(&format!("u{cp:04x} | u{cp:04x} | 1:0:0:20:100:180:100\n"));
        }
    }
    fs::write(&gw_dump, lines).unwrap();

    let mut session = WorkspaceSession::open_writer(
        work,
        WorkspaceOverrides {
            glyph_standard: Some(GlyphStandard::Gb),
            include_cp936_euro: Some(false),
            max_astra_calls: Some(5),
            astra_model: Some(DEFAULT_ASTRA_MODEL.into()),
            ..WorkspaceOverrides::default()
        },
    )
    .unwrap();
    prepare_noto_bundle(
        &mut session,
        Some(&noto_dir),
        None,
        true,
        StylePairing::Serif,
        charset,
        &NoNet,
    )
    .unwrap();
    prepare_glyphwiki_index(&mut session, &gw_dump, None, charset).unwrap();
}

struct FakeSynth {
    calls: Arc<AtomicUsize>,
    hard_chars: BTreeSet<char>,
    charset: TargetCharset,
}

impl MissingGlyphSynthesizer for FakeSynth {
    fn model_name(&self) -> &'static str {
        "flowvecfont-ref-xl"
    }

    fn active_max_len(&self) -> usize {
        256
    }

    fn synthesize(
        &mut self,
        cond: &ResolvedConditioning,
        _session: &ConditioningSession<'_>,
        _params: &SynthesisParams,
    ) -> GenResult<SynthesisOutcome> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let prov = GlyphProvenance::Generated {
            model: "flowvecfont-ref-xl".into(),
            refs: vec![],
            repair_round: 0,
        };
        let glyph = if self.hard_chars.contains(&cond.codepoint) {
            tiny_degenerate_glyph(cond.codepoint, prov)
        } else {
            rect_glyph(cond.codepoint, &self.charset, prov, 1000.0)
        };
        Ok(SynthesisOutcome {
            glyph,
            used_stage3_fallback: false,
            used_japan_fallback: cond.used_japan_fallback,
            style_refs: cond.style_refs.clone(),
            content_refs: cond.content_refs.clone(),
        })
    }

    fn execute_repair(
        &mut self,
        cond: &ResolvedConditioning,
        _session: &ConditioningSession<'_>,
        _params: &SynthesisParams,
        directive: &RepairDirective,
    ) -> GenResult<CanonicalGlyph> {
        if matches!(directive, RepairDirective::Resample { .. }) {
            self.calls.fetch_add(1, Ordering::SeqCst);
        }
        Ok(tiny_degenerate_glyph(
            cond.codepoint,
            GlyphProvenance::BrushFallback,
        ))
    }
}

fn write_samples_manifest(dir: &Path, yi_variant: u8) -> std::path::PathBuf {
    fs::create_dir_all(dir).unwrap();
    write_sample_bmp(&dir.join("yi.bmp"), true, yi_variant);
    write_sample_bmp(&dir.join("shi.bmp"), true, 0);
    write_sample_bmp(&dir.join("kou.bmp"), true, 0);
    write_sample_bmp(&dir.join("ri.bmp"), true, 0);
    write_sample_bmp(&dir.join("mu_blank.bmp"), false, 0); // unusable -> FallbackToMissing

    let manifest = SampleManifest {
        samples: vec![
            RawManifestEntry {
                source_id: Some("yi".into()),
                path: "yi.bmp".into(),
                character: Some("一".into()),
                primary: true,
            },
            RawManifestEntry {
                source_id: Some("shi".into()),
                path: "shi.bmp".into(),
                character: Some("十".into()),
                primary: true,
            },
            RawManifestEntry {
                source_id: Some("kou".into()),
                path: "kou.bmp".into(),
                character: Some("口".into()),
                primary: true,
            },
            RawManifestEntry {
                source_id: Some("ri".into()),
                path: "ri.bmp".into(),
                character: Some("日".into()),
                primary: true,
            },
            RawManifestEntry {
                source_id: Some("mu".into()),
                path: "mu_blank.bmp".into(),
                character: Some("木".into()),
                primary: true,
            },
        ],
    };
    let path = dir.join("samples.json");
    fs::write(&path, serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
    path
}

fn base_build_args(work: &Path, output: &Path, manifest: &Path, report_dir: Option<&Path>) -> BuildArgs {
    BuildArgs {
        work_dir: work.to_path_buf(),
        output: output.to_path_buf(),
        samples_manifest: Some(manifest.to_path_buf()),
        samples_dir: None,
        kangxi_dir: None,
        glyph_standard: Some(llmfont_cli::GlyphStandardArg::Gb),
        offline: true,
        max_astra_calls: Some(5),
        astra_model: DEFAULT_ASTRA_MODEL.into(),
        codex_bin: "/nonexistent/codex-must-not-run".into(),
        vectorizer: VectorizerChoice::Hybrid,
        assets_dir: None,
        seed: 42,
        chars: Some("一,十,口,日,木,中,永".into()),
        from_stage: None,
        allow_subset: true,
        family_en: "BuildTest".into(),
        family_zh: Some("构建测试".into()),
        style_en: "Regular".into(),
        style_zh: Some("常规体".into()),
        version: "1.000".into(),
        noto_pairing: Some(llmfont_cli::StylePairingArg::Serif),
        include_cp936_euro: false,
        common_rule_version: Some("v1".into()),
        algorithm_version: Some("v1".into()),
        report_dir: report_dir.map(Path::to_path_buf),
        extended_vae: None,
        #[cfg(feature = "fontdiffuser")]
        generator: llmfont_cli::GeneratorChoice::Flowvecfont,
        #[cfg(feature = "fontdiffuser")]
        fontdiffuser_dir: None,
    }
}

#[test]
fn build_hybrid_zero_starvector_load_resume_and_selective_invalidation_work_end_to_end() {
    let tmp = tempdir().unwrap();
    let charset = TargetCharset::standard().unwrap();
    let work = tmp.path().join("work");
    let samples_dir = tmp.path().join("samples");
    let out_ttf = tmp.path().join("font.ttf");
    let report_dir = tmp.path().join("reports");

    stage_noto_and_gw(tmp.path(), &work, &charset);
    let manifest_path = write_samples_manifest(&samples_dir, 0);
    let args = base_build_args(&work, &out_ttf, &manifest_path, Some(&report_dir));

    let sv_loads = Arc::new(AtomicUsize::new(0));
    let sv_loads_cb = sv_loads.clone();
    let mut extractor = SampleGlyphExtractor::new(
        VectorizeConfig {
            mode: VectorizeMode::Hybrid,
            ..VectorizeConfig::default()
        },
        HybridPolicyConfig::default(),
        StarVectorProvider::LazyFactory(Box::new(move || {
            sv_loads_cb.fetch_add(1, Ordering::SeqCst);
            Err(llmfont_vec::VecError::BackendUnavailable {
                mode: VectorizeMode::StarVector,
                detail: "should never load when Path B clears".into(),
            })
        })),
    )
    .unwrap();

    let gen_calls = Arc::new(AtomicUsize::new(0));
    let mut hard = BTreeSet::new();
    hard.insert('永');
    let mut transport = MockCodexAdapter::default();

    // Run 1: offline build with Hybrid extractor -> zero StarVector loads when Path B clears!
    let calls_1 = gen_calls.clone();
    let hard_1 = hard.clone();
    let cs_1 = charset.clone();
    let (report, exit_code) = run_build_with_synthesizer(
        &args,
        &mut extractor,
        &mut transport,
        "flowvecfont-ref-xl",
        "model-hash-1",
        || {
            Ok(Box::new(FakeSynth {
                calls: calls_1,
                hard_chars: hard_1,
                charset: cs_1,
            }) as Box<dyn MissingGlyphSynthesizer>)
        },
    )
    .unwrap();
    assert_eq!(sv_loads.load(Ordering::SeqCst), 0);
    assert_eq!(extractor.starvector_load_count(), 0);
    assert_eq!(transport.invoke_count(), 0);
    assert_eq!(exit_code, ExitCode::Unresolved, "report={report:#?}");
    assert_eq!(report.sample_count, 4);
    assert_eq!(report.fallback_to_missing_count, 1); // '木'
    assert_eq!(report.fallback_sources_count, 963);
    assert_eq!(report.unresolved_count, 1); // '永'
    assert!(report.japan_fallbacks.iter().any(|c| c == "U+6C38"));
    assert_eq!(report.astra_budget.reserved_calls, 0);
    assert!(report.excluded_models.iter().any(|m| m.contains("fontdiffuser")));
    assert!(report.excluded_models.iter().any(|m| m.contains("flowvecfont-str-xl")));
    // '木'(1) + '中'(1) + '永'(1 initial + 2 Tier 2 retries + Tier 3 Round 1 Resample + Round 3 Resample = 5) == 7
    assert_eq!(gen_calls.load(Ordering::SeqCst), 7);
    assert!(report_dir.join("delivery_report.json").is_file());
    assert!(report_dir.join("qa_review_report.json").is_file());

    let ro = ReadOnlyFont::from_path(&out_ttf).unwrap();
    for ch in ['一', '十', '口', '日', '木', '中', '永', 'A', '。'] {
        assert!(ro.has_char(ch), "missing char {ch} in compiled TTF");
    }

    // Run 2: simulate interrupted in-progress marker + resume -> 0 regenerations and synth loader never called!
    {
        let mut session =
            WorkspaceSession::open_writer(&work, WorkspaceOverrides::default()).unwrap();
        session.mark_in_progress('中', true).unwrap();
    }
    let before = gen_calls.load(Ordering::SeqCst);
    let (_, code2) = run_build_with_synthesizer(
        &args,
        &mut extractor,
        &mut transport,
        "flowvecfont-ref-xl",
        "model-hash-1",
        || {
            panic!("synthesizer loader must not run on full cache hit");
        },
    )
    .unwrap();
    assert_eq!(code2, ExitCode::Unresolved);
    assert_eq!(gen_calls.load(Ordering::SeqCst), before);

    // Run 3: replace single Sample Image '一' -> ONLY '一' and dependents regenerate.
    write_samples_manifest(&samples_dir, 4);
    let before_replace = gen_calls.load(Ordering::SeqCst);
    let calls_3 = gen_calls.clone();
    let hard_3 = hard.clone();
    let cs_3 = charset.clone();
    let (_, code3) = run_build_with_synthesizer(
        &args,
        &mut extractor,
        &mut transport,
        "flowvecfont-ref-xl",
        "model-hash-1",
        || {
            Ok(Box::new(FakeSynth {
                calls: calls_3,
                hard_chars: hard_3,
                charset: cs_3,
            }) as Box<dyn MissingGlyphSynthesizer>)
        },
    )
    .unwrap();
    assert_eq!(code3, ExitCode::Unresolved);
    assert!(gen_calls.load(Ordering::SeqCst) > before_replace);

    // Partial `--chars 中` rerun MUST keep existing workspace Style References (found 4).
    let partial_args = BuildArgs {
        chars: Some("中".into()),
        ..args.clone()
    };
    let (_, code_partial) = run_build_with_synthesizer(
        &partial_args,
        &mut extractor,
        &mut transport,
        "flowvecfont-ref-xl",
        "model-hash-1",
        || {
            panic!("already up to date under same model hash");
        },
    )
    .unwrap();
    assert_eq!(code_partial, ExitCode::Unresolved);

    // Invalid manifest diagnostic MUST fail cleanly instead of being silently dropped.
    let bad_manifest = samples_dir.join("bad.json");
    fs::write(
        &bad_manifest,
        r#"{"samples":[{"source_id":"bad","path":"missing.bmp","character":"A","primary":true}]}"#,
    )
    .unwrap();
    let bad_args = BuildArgs {
        samples_manifest: Some(bad_manifest),
        ..args
    };
    assert!(matches!(
        run_build_with_synthesizer(
            &bad_args,
            &mut extractor,
            &mut transport,
            "flowvecfont-ref-xl",
            "model-hash-1",
            || {
                panic!("must fail before synth load");
            },
        ),
        Err(CliError::Input(_))
    ));

    // Verify intermediate checkpoint recovery & Missing -> Sample path reset via WorkspaceSession.
    {
        let mut session =
            WorkspaceSession::open_writer(&work, WorkspaceOverrides::default()).unwrap();
        session
            .init_glyph('水', GlyphPath::Missing, &charset, "in-w", "m")
            .unwrap();
        session
            .transition_glyph('水', GlyphStage::GeneratedAudited, None, None, None, None)
            .unwrap();
        session
            .transition_glyph('水', GlyphStage::Hard, None, None, None, None)
            .unwrap();
    }
    let mut reopened =
        WorkspaceSession::open_writer(&work, WorkspaceOverrides::default()).unwrap();
    assert_eq!(reopened.recovery_stats().intermediate_recovered, 1);
    assert_eq!(
        reopened.get_glyph('水').unwrap().unwrap().stage,
        GlyphStage::Pending
    );
    reopened
        .invalidate_glyph_and_dependents_with_path('水', Some(GlyphPath::Sample), "sample added")
        .unwrap();
    assert_eq!(
        reopened.get_glyph('水').unwrap().unwrap().path,
        GlyphPath::Sample
    );
    reopened
        .transition_glyph('水', GlyphStage::SampleExtracted, None, None, None, None)
        .unwrap();

    let _gw = GlyphWikiIndex::load_from_path(&work.join("assets/glyphwiki/gbk-closure.kidx")).unwrap();
    let _ = BuildStage::Generate;
}

#[test]
fn sequence_overflow_routes_through_quality_gate_and_records_stage3_fallback() {
    struct OverflowSynth;
    impl MissingGlyphSynthesizer for OverflowSynth {
        fn model_name(&self) -> &'static str {
            "flowvecfont-ref-xl"
        }

        fn active_max_len(&self) -> usize {
            256
        }

        fn synthesize(
            &mut self,
            _cond: &ResolvedConditioning,
            _session: &ConditioningSession<'_>,
            _params: &SynthesisParams,
        ) -> GenResult<SynthesisOutcome> {
            Err(GenError::SequenceOverflow {
                role: "target",
                raw_len: 512,
                max_len: 256,
            })
        }

        fn execute_repair(
            &mut self,
            cond: &ResolvedConditioning,
            _session: &ConditioningSession<'_>,
            _params: &SynthesisParams,
            _directive: &RepairDirective,
        ) -> GenResult<CanonicalGlyph> {
            Ok(tiny_degenerate_glyph(
                cond.codepoint,
                GlyphProvenance::BrushFallback,
            ))
        }
    }

    let tmp = tempdir().unwrap();
    let charset = TargetCharset::standard().unwrap();
    let work = tmp.path().join("work");
    let samples_dir = tmp.path().join("samples");
    stage_noto_and_gw(tmp.path(), &work, &charset);
    let manifest_path = write_samples_manifest(&samples_dir, 0);
    let mut args = base_build_args(&work, &tmp.path().join("overflow.ttf"), &manifest_path, None);
    args.vectorizer = VectorizerChoice::Geometric;
    args.seed = 7;
    args.chars = Some("一,十,口,日,中".into());

    let mut extractor = SampleGlyphExtractor::new(
        VectorizeConfig {
            mode: VectorizeMode::Geometric,
            ..VectorizeConfig::default()
        },
        HybridPolicyConfig::default(),
        StarVectorProvider::Disabled,
    )
    .unwrap();
    let mut transport = MockCodexAdapter::default();

    let (rep, _code) = run_build_with_synthesizer(
        &args,
        &mut extractor,
        &mut transport,
        "flowvecfont-ref-xl",
        "m-hash",
        || Ok(Box::new(OverflowSynth) as Box<dyn MissingGlyphSynthesizer>),
    )
    .unwrap();
    assert_eq!(rep.compiled_han, 5);
    assert_eq!(rep.brush_fallback_count, 1);
    assert!(rep.stage3_fallback_codepoints.iter().any(|c| c == "U+4E2D"));
}

#[test]
fn cli_build_requires_glyph_standard_and_finetune_validates_target_max_len() {
    let tmp = tempdir().unwrap();
    let bin = env!("CARGO_BIN_EXE_llmfont");
    let out = Command::new(bin)
        .args([
            "build",
            "--work-dir",
            tmp.path().join("fresh").to_str().unwrap(),
            "--output",
            tmp.path().join("out.ttf").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(3));

    let ft = Command::new(bin)
        .args([
            "finetune-vae",
            "--work-dir",
            tmp.path().join("ft").to_str().unwrap(),
            "--target-max-len",
            "300",
        ])
        .output()
        .unwrap();
    assert_eq!(ft.status.code(), Some(3));
}

#[test]
fn build_empty_samples_dir_errors_subset_supplements_style_pool_and_style_zh_defaults() {
    use clap::Parser;
    use llmfont_cli::{Cli, Commands};

    // Bug #12: BuildArgs::style_zh defaults to "常规体" matching CompileArgs.
    let parsed = Cli::try_parse_from(["llmfont", "build", "--output", "out.ttf"]).unwrap();
    match parsed.command {
        Commands::Build(b) => assert_eq!(b.style_zh.as_deref(), Some("常规体")),
        other => panic!("expected Build, got {other:?}"),
    }

    let tmp = tempdir().unwrap();
    let charset = TargetCharset::standard().unwrap();
    let work = tmp.path().join("work-dir-test");
    stage_noto_and_gw(tmp.path(), &work, &charset);

    // Bug #10a: explicit --samples-dir discovering 0 valid Han samples MUST fail immediately.
    let empty_dir = tmp.path().join("empty-samples");
    fs::create_dir_all(&empty_dir).unwrap();
    let mut extractor = SampleGlyphExtractor::new(
        VectorizeConfig {
            mode: VectorizeMode::Geometric,
            ..VectorizeConfig::default()
        },
        HybridPolicyConfig::default(),
        StarVectorProvider::Disabled,
    )
    .unwrap();
    let mut transport = MockCodexAdapter::default();
    let empty_args = BuildArgs {
        samples_manifest: None,
        samples_dir: Some(empty_dir),
        vectorizer: VectorizerChoice::Geometric,
        chars: Some("中".into()),
        ..base_build_args(&work, &tmp.path().join("empty.ttf"), Path::new("unused"), None)
    };
    assert!(matches!(
        run_build_with_synthesizer(
            &empty_args,
            &mut extractor,
            &mut transport,
            "flowvecfont-ref-xl",
            "m-hash",
            || panic!("must fail on empty samples-dir before synth load"),
        ),
        Err(CliError::Input(_))
    ));

    // Bug #10b: --chars targeting missing chars only ('中','永') with a 2-level single-calligrapher
    // directory containing 6 unrelated samples MUST deterministically supplement style_pool (>=4)
    // and succeed cleanly.
    let single_style_dir = tmp.path().join("kai-single");
    for (idx, ch) in ['一', '十', '口', '日', '木', '水'].iter().enumerate() {
        let ch_dir = single_style_dir.join(ch.to_string());
        fs::create_dir_all(&ch_dir).unwrap();
        write_sample_bmp(&ch_dir.join(format!("{idx}.bmp")), true, 0);
    }
    let subset_args = BuildArgs {
        samples_manifest: None,
        samples_dir: Some(single_style_dir),
        vectorizer: VectorizerChoice::Geometric,
        chars: Some("中,永".into()),
        ..base_build_args(&work, &tmp.path().join("subset.ttf"), Path::new("unused"), None)
    };
    let (rep, _code) = run_build_with_synthesizer(
        &subset_args,
        &mut extractor,
        &mut transport,
        "flowvecfont-ref-xl",
        "m-hash",
        || {
            Ok(Box::new(FakeSynth {
                calls: Arc::new(AtomicUsize::new(0)),
                hard_chars: BTreeSet::new(),
                charset: charset.clone(),
            }) as Box<dyn MissingGlyphSynthesizer>)
        },
    )
    .unwrap();
    assert!(rep.compiled_han >= 6, "compiled_han={}", rep.compiled_han);
    assert_eq!(rep.generated_count, 2);

    // Bug #11: production `build --vectorizer star-vector` without STARVECTOR_ASSET_ID MUST error.
    let sv_err = Command::new(env!("CARGO_BIN_EXE_llmfont"))
        .args([
            "build",
            "--work-dir",
            work.to_str().unwrap(),
            "--output",
            tmp.path().join("sv-missing.ttf").to_str().unwrap(),
            "--vectorizer",
            "star-vector",
            "--offline",
            "--allow-subset",
        ])
        .output()
        .unwrap();
    assert_eq!(sv_err.status.code(), Some(3));
}

fn multi_contour_rect_glyph(ch: char, rows: usize, cols: usize, source_id: &str) -> CanonicalGlyph {
    let mut contours = Vec::with_capacity(rows * cols);
    let x_step = 840.0 / cols as f64;
    let y_step = 840.0 / rows as f64;
    let w = x_step * 0.45;
    let h = y_step * 0.45;
    for row in 0..rows {
        for col in 0..cols {
            let x0 = 80.0 + col as f64 * x_step;
            let y0 = 60.0 + row as f64 * y_step;
            let x1 = x0 + w;
            let y1 = y0 + h;
            let segs = vec![
                CubicSegment::from_line(Point::new(x0, y0), Point::new(x0, y1)),
                CubicSegment::from_line(Point::new(x0, y1), Point::new(x1, y1)),
                CubicSegment::from_line(Point::new(x1, y1), Point::new(x1, y0)),
                CubicSegment::from_line(Point::new(x1, y0), Point::new(x0, y0)),
            ];
            contours.push(CubicContour::new(segs));
        }
    }
    CanonicalGlyph::try_new(
        ch,
        contours,
        1000.0,
        GlyphProvenance::SampleGlyph {
            source_id: source_id.into(),
            rank: 0,
        },
    )
    .unwrap()
}

fn overlong_multi_contour_glyph(ch: char) -> CanonicalGlyph {
    multi_contour_rect_glyph(ch, 8, 9, "overlong")
}

#[test]
fn overlong_sample_preserves_probe_eq_eff_key_and_zero_synth_load_on_cache_hit() {
    let tmp = tempdir().unwrap();
    let charset = TargetCharset::standard().unwrap();
    let work = tmp.path().join("work-overlong");
    let samples_dir = tmp.path().join("samples-overlong");
    stage_noto_and_gw(tmp.path(), &work, &charset);
    let manifest_path = write_samples_manifest(&samples_dir, 0);

    let overlong = overlong_multi_contour_glyph('繁');
    assert!(
        !can_fit_glyph_in_budget(
            &overlong,
            &CodecConfig::default(),
            &CompressionConfig::default()
        ),
        "test fixture must exceed 256-token budget even after compression"
    );

    {
        let mut session =
            WorkspaceSession::open_writer(&work, WorkspaceOverrides::default()).unwrap();
        session
            .init_glyph('繁', GlyphPath::Sample, &charset, "in-overlong", "stage1")
            .unwrap();
        session
            .transition_glyph('繁', GlyphStage::SampleExtracted, None, None, None, None)
            .unwrap();
        session
            .record_accepted_glyph('繁', &overlong, "k-overlong", Some(0.99))
            .unwrap();
    }

    let mut args = base_build_args(&work, &tmp.path().join("overlong.ttf"), &manifest_path, None);
    args.vectorizer = VectorizerChoice::Geometric;
    args.chars = Some("一,十,口,日,中".into());

    let mut extractor = SampleGlyphExtractor::new(
        VectorizeConfig {
            mode: VectorizeMode::Geometric,
            ..VectorizeConfig::default()
        },
        HybridPolicyConfig::default(),
        StarVectorProvider::Disabled,
    )
    .unwrap();
    let mut transport = MockCodexAdapter::default();

    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cb = calls.clone();
    let cs = charset.clone();
    let (rep1, _) = run_build_with_synthesizer(
        &args,
        &mut extractor,
        &mut transport,
        "flowvecfont-ref-xl",
        "m-overlong",
        || {
            Ok(Box::new(FakeSynth {
                calls: calls_cb,
                hard_chars: BTreeSet::new(),
                charset: cs,
            }) as Box<dyn MissingGlyphSynthesizer>)
        },
    )
    .unwrap();
    assert_eq!(rep1.generated_count, 1);
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // Run 2 with the exact same overlong sample in workspace: probe_key MUST equal eff_key
    // so the synthesizer factory is NEVER invoked.
    let (rep2, _) = run_build_with_synthesizer(
        &args,
        &mut extractor,
        &mut transport,
        "flowvecfont-ref-xl",
        "m-overlong",
        || panic!("probe_key drifted from eff_key with overlong sample in workspace"),
    )
    .unwrap();
    assert_eq!(rep2.generated_count, 1);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn duplicate_primary_manifest_warns_non_fatally_and_preserves_first_primary() {
    let tmp = tempdir().unwrap();
    let charset = TargetCharset::standard().unwrap();
    let work = tmp.path().join("work-dup");
    let samples_dir = tmp.path().join("samples-dup");
    let report_dir = tmp.path().join("reports-dup");
    stage_noto_and_gw(tmp.path(), &work, &charset);

    fs::create_dir_all(&samples_dir).unwrap();
    write_sample_bmp(&samples_dir.join("yi1.bmp"), true, 0);
    write_sample_bmp(&samples_dir.join("yi2.bmp"), true, 2);
    write_sample_bmp(&samples_dir.join("shi.bmp"), true, 0);
    write_sample_bmp(&samples_dir.join("kou.bmp"), true, 0);
    write_sample_bmp(&samples_dir.join("ri.bmp"), true, 0);

    let manifest = SampleManifest {
        samples: vec![
            RawManifestEntry {
                source_id: Some("yi-first".into()),
                path: "yi1.bmp".into(),
                character: Some("一".into()),
                primary: true,
            },
            RawManifestEntry {
                source_id: Some("yi-second".into()),
                path: "yi2.bmp".into(),
                character: Some("一".into()),
                primary: true,
            },
            RawManifestEntry {
                source_id: Some("shi".into()),
                path: "shi.bmp".into(),
                character: Some("十".into()),
                primary: true,
            },
            RawManifestEntry {
                source_id: Some("kou".into()),
                path: "kou.bmp".into(),
                character: Some("口".into()),
                primary: true,
            },
            RawManifestEntry {
                source_id: Some("ri".into()),
                path: "ri.bmp".into(),
                character: Some("日".into()),
                primary: true,
            },
        ],
    };
    let manifest_path = samples_dir.join("dup.json");
    fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();

    let mut args = base_build_args(
        &work,
        &tmp.path().join("dup.ttf"),
        &manifest_path,
        Some(&report_dir),
    );
    args.vectorizer = VectorizerChoice::Geometric;
    args.chars = Some("一,十,口,日,中".into());

    let mut extractor = SampleGlyphExtractor::new(
        VectorizeConfig {
            mode: VectorizeMode::Geometric,
            ..VectorizeConfig::default()
        },
        HybridPolicyConfig::default(),
        StarVectorProvider::Disabled,
    )
    .unwrap();
    let mut transport = MockCodexAdapter::default();

    let (rep, code) = run_build_with_synthesizer(
        &args,
        &mut extractor,
        &mut transport,
        "flowvecfont-ref-xl",
        "m-dup",
        || {
            Ok(Box::new(FakeSynth {
                calls: Arc::new(AtomicUsize::new(0)),
                hard_chars: BTreeSet::new(),
                charset: charset.clone(),
            }) as Box<dyn MissingGlyphSynthesizer>)
        },
    )
    .unwrap();
    assert_eq!(code, ExitCode::Success);
    assert_eq!(rep.sample_count, 4);
    let yi_warnings = rep
        .sample_warnings
        .iter()
        .find(|w| w.codepoint == "U+4E00")
        .expect("DuplicatePrimary warning must be surfaced for U+4E00");
    assert!(
        yi_warnings
            .warnings
            .iter()
            .any(|m| m.to_ascii_lowercase().contains("primary")),
        "unexpected warnings: {:?}",
        yi_warnings.warnings
    );

    let session = WorkspaceSession::open_readonly(&work).unwrap();
    let yi_glyph = session.load_cached_glyph('一').unwrap().unwrap();
    match yi_glyph.provenance() {
        GlyphProvenance::SampleGlyph { source_id, .. } => assert_eq!(source_id, "yi-first"),
        other => panic!("expected SampleGlyph yi-first, got {other:?}"),
    }
}

#[test]
fn auto_discovered_promoted_512_vae_screens_preflight_at_512_and_avoids_reload_on_cache_hit() {
    use std::collections::BTreeMap;
    use llmfont_cli::{AssetRecord, EXTENDED_VAE_ASSET_PREFIX};
    use llmfont_gen::{PROMOTION_PROMOTED, PROMOTION_STATUS_KEY};
    use llmfont_mlx::{write_safetensors_atomic, DType, SafetensorsTensorWrite};

    struct FakeSynth512 {
        calls: Arc<AtomicUsize>,
        charset: TargetCharset,
    }
    impl MissingGlyphSynthesizer for FakeSynth512 {
        fn model_name(&self) -> &'static str {
            "flowvecfont-ref-xl"
        }
        fn active_max_len(&self) -> usize {
            512
        }
        fn synthesize(
            &mut self,
            cond: &ResolvedConditioning,
            _session: &ConditioningSession<'_>,
            _params: &SynthesisParams,
        ) -> GenResult<SynthesisOutcome> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let prov = GlyphProvenance::Generated {
                model: "flowvecfont-ref-xl".into(),
                refs: vec![],
                repair_round: 0,
            };
            Ok(SynthesisOutcome {
                glyph: rect_glyph(cond.codepoint, &self.charset, prov, 1000.0),
                used_stage3_fallback: false,
                used_japan_fallback: cond.used_japan_fallback,
                style_refs: cond.style_refs.clone(),
                content_refs: cond.content_refs.clone(),
            })
        }
        fn execute_repair(
            &mut self,
            cond: &ResolvedConditioning,
            _session: &ConditioningSession<'_>,
            _params: &SynthesisParams,
            _directive: &RepairDirective,
        ) -> GenResult<CanonicalGlyph> {
            Ok(tiny_degenerate_glyph(
                cond.codepoint,
                GlyphProvenance::BrushFallback,
            ))
        }
    }

    let tmp = tempdir().unwrap();
    let charset = TargetCharset::standard().unwrap();
    let work = tmp.path().join("work-ext-512");
    stage_noto_and_gw(tmp.path(), &work, &charset);

    // 7x8 = 56 disjoint rects -> >256 tokens (rejected at 256) and <=512 tokens (accepted at 512).
    let med_long = multi_contour_rect_glyph('日', 7, 8, "med-long-512");
    let codec_256 = CodecConfig::default();
    let codec_512 = CodecConfig {
        max_len: 512,
        ..CodecConfig::default()
    };
    let comp = CompressionConfig::default();
    assert!(
        !can_fit_glyph_in_budget(&med_long, &codec_256, &comp),
        "fixture must exceed 256-token budget"
    );
    assert!(
        can_fit_glyph_in_budget(&med_long, &codec_512, &comp),
        "fixture must fit within 512-token budget"
    );

    // Register a promoted 512 extended VAE in workspace SQLite (simulating `finetune-vae --promote`).
    let vae_path = tmp.path().join("vae-ext-512.safetensors");
    let weight_bytes: Vec<u8> = [1.0f32].iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut meta = BTreeMap::new();
    meta.insert("max_len".into(), "512".into());
    meta.insert(PROMOTION_STATUS_KEY.into(), PROMOTION_PROMOTED.into());
    write_safetensors_atomic(
        &vae_path,
        &[SafetensorsTensorWrite {
            name: "w",
            dtype: DType::Float32,
            shape: &[1],
            bytes: &weight_bytes,
        }],
        &meta,
    )
    .unwrap();

    {
        let mut session =
            WorkspaceSession::open_writer(&work, WorkspaceOverrides::default()).unwrap();
        session
            .record_asset(&AssetRecord {
                asset_id: format!("{EXTENDED_VAE_ASSET_PREFIX}512"),
                kind: "model_fvf_vae_ext_promoted".into(),
                path: vae_path.to_string_lossy().into_owned(),
                sha256: "f".repeat(64),
                version: Some("max_len=512".into()),
                license: Some("MIT/Apache-2.0".into()),
                metadata_json: None,
            })
            .unwrap();

        // Exactly 3 short samples + 1 sample in (256..=512]: screening at 256 leaves only 3
        // usable refs (<4) and fails preflight prematurely; screening at 512 yields all 4.
        for ch in ['一', '十', '口'] {
            let g = rect_glyph(
                ch,
                &charset,
                GlyphProvenance::SampleGlyph {
                    source_id: format!("s-{:04X}", ch as u32),
                    rank: 0,
                },
                1000.0,
            );
            session
                .init_glyph(ch, GlyphPath::Sample, &charset, "in-s", "stage1")
                .unwrap();
            session
                .transition_glyph(ch, GlyphStage::SampleExtracted, None, None, None, None)
                .unwrap();
            session
                .record_accepted_glyph(ch, &g, &format!("k-{:04X}", ch as u32), Some(0.95))
                .unwrap();
        }
        session
            .init_glyph('日', GlyphPath::Sample, &charset, "in-ri-512", "stage1")
            .unwrap();
        session
            .transition_glyph('日', GlyphStage::SampleExtracted, None, None, None, None)
            .unwrap();
        session
            .record_accepted_glyph('日', &med_long, "k-ri-512", Some(0.95))
            .unwrap();
    }

    let args = BuildArgs {
        samples_manifest: None,
        samples_dir: None,
        vectorizer: VectorizerChoice::Geometric,
        from_stage: Some(BuildStage::Generate),
        chars: Some("中".into()),
        extended_vae: None, // MUST auto-discover promoted 512 VAE from SQLite
        ..base_build_args(&work, &tmp.path().join("ext512.ttf"), Path::new("unused"), None)
    };
    let mut extractor = SampleGlyphExtractor::new(
        VectorizeConfig {
            mode: VectorizeMode::Geometric,
            ..VectorizeConfig::default()
        },
        HybridPolicyConfig::default(),
        StarVectorProvider::Disabled,
    )
    .unwrap();
    let mut transport = MockCodexAdapter::default();

    // Run 1: must NOT fail preflight with InsufficientStyleReferences { available: 3, required: 4 }.
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cb = calls.clone();
    let cs = charset.clone();
    let (rep1, code1) = run_build_with_synthesizer(
        &args,
        &mut extractor,
        &mut transport,
        "flowvecfont-ref-xl",
        "m-ext-512",
        || {
            Ok(Box::new(FakeSynth512 {
                calls: calls_cb,
                charset: cs,
            }) as Box<dyn MissingGlyphSynthesizer>)
        },
    )
    .unwrap();
    assert_eq!(code1, ExitCode::Success);
    assert_eq!(rep1.generated_count, 1);
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // Run 2: 100% cache hit with promoted 512 VAE auto-discovered -> probe_key == eff_key, 0 loads.
    let (rep2, code2) = run_build_with_synthesizer(
        &args,
        &mut extractor,
        &mut transport,
        "flowvecfont-ref-xl",
        "m-ext-512",
        || panic!("probe_key drifted from eff_key with auto-discovered promoted 512 VAE"),
    )
    .unwrap();
    assert_eq!(code2, ExitCode::Success);
    assert_eq!(rep2.generated_count, 1);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}
