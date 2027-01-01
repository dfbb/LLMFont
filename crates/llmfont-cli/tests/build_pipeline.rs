#![allow(clippy::result_large_err)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use llmfont_cli::{
    prepare_glyphwiki_index, prepare_noto_bundle, run_build_with_synthesizer, AssetFetcher,
    BuildArgs, BuildStage, CliError, ExitCode, GlyphPath, GlyphStage, MockCodexAdapter,
    NotoPinManifest, NotoPinPackage, VectorizerChoice, WorkspaceOverrides, WorkspaceSession,
    DEFAULT_ASTRA_MODEL,
};
use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, GlyphProvenance, Point, ReadOnlyFont,
    RepairDirective, TargetCharset,
};
use llmfont_gen::{
    assemble_content_references, retrieve_style_references, ContentReferenceSet, GenError,
    GenResult, MissingGlyphSynthesizer, SelectedStyleReference, StyleReferenceCandidate,
    SynthesisOutcome, SynthesizerConditioning, NUM_REFERENCES,
};
use llmfont_img::{RawManifestEntry, SampleManifest};
use llmfont_kage::{extract_skeleton, ExpansionLimits, GlyphStandard, GlyphWikiIndex};
use llmfont_ttf::{compile_ttf_subset, CompileOptions, NotoFontSlot, StylePairing};
use llmfont_vec::{
    HybridPolicyConfig, SampleGlyphExtractor, StarVectorProvider, VectorizeConfig, VectorizeMode,
};
use sha2::{Digest, Sha256};
use tempfile::tempdir;

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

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
    if charset.is_space(ch) {
        return CanonicalGlyph::try_new_for_charset(ch, Vec::new(), adv, prov, charset).unwrap();
    }
    let segs = vec![
        CubicSegment::from_line(Point::new(150.0, 80.0), Point::new(150.0, 700.0)),
        CubicSegment::from_line(Point::new(150.0, 700.0), Point::new(850.0, 700.0)),
        CubicSegment::from_line(Point::new(850.0, 700.0), Point::new(850.0, 80.0)),
        CubicSegment::from_line(Point::new(850.0, 80.0), Point::new(150.0, 80.0)),
    ];
    CanonicalGlyph::try_new_for_charset(ch, vec![CubicContour::new(segs)], adv, prov, charset)
        .unwrap()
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

fn build_synthetic_ttf(chars: &[char], charset: &TargetCharset) -> Vec<u8> {
    let glyphs: Vec<CanonicalGlyph> = chars
        .iter()
        .map(|&ch| {
            let adv = if ch.is_ascii() { 500.0 } else { 1000.0 };
            rect_glyph(ch, charset, GlyphProvenance::NotoFallback, adv)
        })
        .collect();
    let opts = CompileOptions {
        include_legacy_pua_aliases: false,
        verify_readback: false,
        ..CompileOptions::default()
    };
    compile_ttf_subset(&glyphs, charset, &opts).unwrap().bytes
}

fn stage_noto_and_gw(tmp: &Path, work: &Path, charset: &TargetCharset) {
    let noto_dir = tmp.join("noto");
    fs::create_dir_all(&noto_dir).unwrap();
    let (mut cjk, mut latin, mut symbols) = (Vec::new(), Vec::new(), Vec::new());
    for &ch in charset.fallback_chars() {
        let cp = ch as u32;
        if cp <= 0x04FF || ch == ' ' {
            latin.push(ch);
        } else if (0x2460..=0x25FF).contains(&cp) || ch == '\u{20AC}' {
            symbols.push(ch);
        } else {
            cjk.push(ch);
        }
    }
    let specs = [
        (NotoFontSlot::SerifSc, "NotoSerifSC-Regular.ttf", &cjk),
        (NotoFontSlot::SansSc, "NotoSansSC-Regular.ttf", &cjk),
        (NotoFontSlot::Serif, "NotoSerif-Regular.ttf", &latin),
        (NotoFontSlot::Sans, "NotoSans-Regular.ttf", &latin),
        (NotoFontSlot::Symbols, "NotoSansSymbols-Regular.ttf", &symbols),
    ];
    fs::write(noto_dir.join("OFL.txt"), b"SIL Open Font License 1.1\n").unwrap();
    let mut packages = BTreeMap::new();
    for (slot, filename, chars) in specs {
        let bytes = build_synthetic_ttf(chars, charset);
        fs::write(noto_dir.join(filename), &bytes).unwrap();
        packages.insert(
            slot.manifest_key().to_string(),
            NotoPinPackage {
                version: "2.004".into(),
                license: "OFL-1.1".into(),
                sha256: sha256_hex(&bytes),
                url: None,
                ofl_notice: Some("OFL.txt".into()),
            },
        );
    }
    let manifest = NotoPinManifest {
        slots: llmfont_ttf::NotoPinManifest {
            serif_sc: Some("NotoSerifSC-Regular.ttf".into()),
            sans_sc: Some("NotoSansSC-Regular.ttf".into()),
            serif: Some("NotoSerif-Regular.ttf".into()),
            sans: Some("NotoSans-Regular.ttf".into()),
            symbols: Some("NotoSansSymbols-Regular.ttf".into()),
            math: None,
        },
        packages,
    };
    fs::write(
        noto_dir.join("noto-manifest.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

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

fn synth_refs(
    req: &SynthesizerConditioning<'_>,
) -> ([SelectedStyleReference; NUM_REFERENCES], ContentReferenceSet) {
    let style_cands: Vec<StyleReferenceCandidate> = req
        .style_pool
        .iter()
        .filter_map(|g| {
            extract_skeleton(
                req.glyphwiki_index,
                g.codepoint(),
                req.glyph_standard,
                ExpansionLimits::default(),
            )
            .ok()
            .map(|skeleton| StyleReferenceCandidate {
                codepoint: g.codepoint(),
                glyph: g.clone(),
                skeleton,
            })
        })
        .collect();
    let style_refs = match req.skeleton {
        Some(sk) if style_cands.len() >= NUM_REFERENCES => {
            retrieve_style_references(sk, req.codepoint, &style_cands).unwrap()
        }
        _ => std::array::from_fn(|i| SelectedStyleReference {
            codepoint: req.style_pool[i].codepoint(),
            glyph: req.style_pool[i].clone(),
            score: 0.0,
            rank: i,
        }),
    };
    let content_refs = assemble_content_references(req.codepoint, req.providers).unwrap();
    (style_refs, content_refs)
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

    fn synthesize(&mut self, req: &SynthesizerConditioning<'_>) -> GenResult<SynthesisOutcome> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let (style_refs, content_refs) = synth_refs(req);
        let prov = GlyphProvenance::Generated {
            model: "flowvecfont-ref-xl".into(),
            refs: vec![],
            repair_round: 0,
        };
        let glyph = if self.hard_chars.contains(&req.codepoint) {
            tiny_degenerate_glyph(req.codepoint, prov)
        } else {
            rect_glyph(req.codepoint, &self.charset, prov, 1000.0)
        };
        Ok(SynthesisOutcome {
            glyph,
            used_stage3_fallback: false,
            used_japan_fallback: false,
            style_refs,
            content_refs,
        })
    }

    fn execute_repair(
        &mut self,
        req: &SynthesizerConditioning<'_>,
        directive: &RepairDirective,
        _prior_style_refs: &[SelectedStyleReference; NUM_REFERENCES],
        _prior_content_refs: &ContentReferenceSet,
    ) -> GenResult<CanonicalGlyph> {
        if matches!(directive, RepairDirective::Resample { .. }) {
            self.calls.fetch_add(1, Ordering::SeqCst);
        }
        Ok(tiny_degenerate_glyph(
            req.codepoint,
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
            _req: &SynthesizerConditioning<'_>,
        ) -> GenResult<SynthesisOutcome> {
            Err(GenError::SequenceOverflow {
                role: "target",
                raw_len: 512,
                max_len: 256,
            })
        }

        fn execute_repair(
            &mut self,
            req: &SynthesizerConditioning<'_>,
            _directive: &RepairDirective,
            _prior_style_refs: &[SelectedStyleReference; NUM_REFERENCES],
            _prior_content_refs: &ContentReferenceSet,
        ) -> GenResult<CanonicalGlyph> {
            Ok(tiny_degenerate_glyph(
                req.codepoint,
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
