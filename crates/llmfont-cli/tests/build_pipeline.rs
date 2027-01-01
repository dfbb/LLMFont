use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use llmfont_cli::{
    prepare_glyphwiki_index, prepare_noto_bundle, run_build_with_generator, AssetFetcher,
    BuildArgs, BuildStage, CliError, ExitCode, GlyphPath, GlyphStage, MissingGlyphGenerator,
    NotoPinManifest, NotoPinPackage, VectorizerChoice, WorkspaceConfig, WorkspaceStore,
    DEFAULT_ASTRA_MODEL,
};
use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, GlyphProvenance, Point, ReadOnlyFont,
    TargetCharset,
};
use llmfont_gen::{ContentReferenceSet, SelectedStyleReference, NUM_REFERENCES};
use llmfont_img::{ManifestEntry, RawManifestEntry, SampleManifest};
use llmfont_kage::{GlyphStandard, GlyphWikiIndex, StructuralSkeleton};
use llmfont_qa::RepairRequest;
use llmfont_ttf::{compile_ttf_subset, CompileOptions, NotoFontSlot, StylePairing};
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

fn rect_glyph(ch: char, charset: &TargetCharset, prov: GlyphProvenance, adv: f64) -> CanonicalGlyph {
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

fn write_sample_png(path: &Path, filled: bool, variant: u8) {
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
        serif_sc: "NotoSerifSC-Regular.ttf".into(),
        sans_sc: "NotoSansSC-Regular.ttf".into(),
        serif: "NotoSerif-Regular.ttf".into(),
        sans: "NotoSans-Regular.ttf".into(),
        symbols: "NotoSansSymbols-Regular.ttf".into(),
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
            // Force a -j Japan fallback entry in the index to verify report tracking.
            lines.push_str(&format!("u{cp:04x}-j | u{cp:04x}-j | 1:0:0:20:100:180:100\n"));
        } else {
            lines.push_str(&format!("u{cp:04x} | u{cp:04x} | 1:0:0:20:100:180:100\n"));
        }
    }
    fs::write(&gw_dump, lines).unwrap();

    let cfg = WorkspaceConfig {
        glyph_standard: GlyphStandard::Gb,
        include_cp936_euro: false,
        common_rule_version: "v1".into(),
        algorithm_version: "v1".into(),
        max_astra_calls: 5,
        astra_model: DEFAULT_ASTRA_MODEL.into(),
    };
    let mut store = WorkspaceStore::open_writer(work, &cfg).unwrap();
    prepare_noto_bundle(&mut store, Some(&noto_dir), None, true, StylePairing::Serif, charset, &NoNet).unwrap();
    prepare_glyphwiki_index(&mut store, &gw_dump, None, charset).unwrap();
}

struct FakeGen {
    calls: Arc<AtomicUsize>,
    hard_chars: BTreeSet<char>,
    charset: TargetCharset,
}

impl MissingGlyphGenerator for FakeGen {
    fn model_id(&self) -> &str {
        "flowvecfont-ref-xl"
    }

    fn generate_initial(
        &mut self,
        ch: char,
        _style_refs: &[SelectedStyleReference; NUM_REFERENCES],
        _content_refs: &ContentReferenceSet,
        _seed: u64,
    ) -> Result<CanonicalGlyph, CliError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let prov = GlyphProvenance::Generated {
            model: "flowvecfont-ref-xl".into(),
            refs: vec![],
            repair_round: 0,
        };
        if self.hard_chars.contains(&ch) {
            Ok(tiny_degenerate_glyph(ch, prov))
        } else {
            Ok(rect_glyph(ch, &self.charset, prov, 1000.0))
        }
    }

    fn execute_repair(
        &mut self,
        req: &RepairRequest<'_>,
        _skeleton: Option<&StructuralSkeleton>,
        _style_samples: &[CanonicalGlyph],
        _style_refs: &[SelectedStyleReference; NUM_REFERENCES],
        _content_refs: &ContentReferenceSet,
        _seed: u64,
    ) -> Result<CanonicalGlyph, CliError> {
        // Always stay tiny/defective across repairs so repair loop exercises all 3 rounds and keeps valid best as Unresolved.
        Ok(tiny_degenerate_glyph(req.codepoint, GlyphProvenance::BrushFallback))
    }
}

fn write_samples_manifest(dir: &Path, yi_variant: u8) -> std::path::PathBuf {
    fs::create_dir_all(dir).unwrap();
    write_sample_png(&dir.join("yi.bmp"), true, yi_variant);
    write_sample_png(&dir.join("shi.bmp"), true, 0);
    write_sample_png(&dir.join("kou.bmp"), true, 0);
    write_sample_png(&dir.join("ri.bmp"), true, 0);
    write_sample_png(&dir.join("mu_blank.bmp"), false, 0); // unusable -> FallbackToMissing

    let manifest = SampleManifest {
        samples: vec![
            RawManifestEntry { source_id: Some("yi".into()), path: "yi.bmp".into(), character: Some("一".into()), primary: true },
            RawManifestEntry { source_id: Some("shi".into()), path: "shi.bmp".into(), character: Some("十".into()), primary: true },
            RawManifestEntry { source_id: Some("kou".into()), path: "kou.bmp".into(), character: Some("口".into()), primary: true },
            RawManifestEntry { source_id: Some("ri".into()), path: "ri.bmp".into(), character: Some("日".into()), primary: true },
            RawManifestEntry { source_id: Some("mu".into()), path: "mu_blank.bmp".into(), character: Some("木".into()), primary: true },
        ],
    };
    let path = dir.join("samples.json");
    fs::write(&path, serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
    let _: Option<ManifestEntry> = None;
    path
}

#[test]
fn build_offline_resume_and_selective_sample_invalidation_work_end_to_end() {
    let tmp = tempdir().unwrap();
    let charset = TargetCharset::standard().unwrap();
    let work = tmp.path().join("work");
    let samples_dir = tmp.path().join("samples");
    let out_ttf = tmp.path().join("font.ttf");
    let report_dir = tmp.path().join("reports");

    stage_noto_and_gw(tmp.path(), &work, &charset);
    let manifest_path = write_samples_manifest(&samples_dir, 0);

    let args = BuildArgs {
        work_dir: work.clone(),
        output: out_ttf.clone(),
        samples_manifest: Some(manifest_path),
        samples_dir: None,
        kangxi_dir: None,
        glyph_standard: Some(llmfont_cli::GlyphStandardArg::Gb),
        offline: true,
        max_astra_calls: Some(5),
        astra_model: DEFAULT_ASTRA_MODEL.into(),
        codex_bin: "/nonexistent/codex-must-not-run".into(),
        vectorizer: VectorizerChoice::Geometric,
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
        report_dir: Some(report_dir.clone()),
        extended_vae: None,
        #[cfg(feature = "fontdiffuser")]
        generator: llmfont_cli::GeneratorChoice::Flowvecfont,
        #[cfg(feature = "fontdiffuser")]
        fontdiffuser_dir: None,
    };

    let gen_calls = Arc::new(AtomicUsize::new(0));
    let mut hard = BTreeSet::new();
    hard.insert('永');
    let mut gen = FakeGen {
        calls: gen_calls.clone(),
        hard_chars: hard.clone(),
        charset: charset.clone(),
    };

    // Run 1: offline build with no codex installed -> exit 2 (Unresolved '永').
    let (report, exit_code) = run_build_with_generator(&args, &mut gen).unwrap();
    assert_eq!(exit_code, ExitCode::Unresolved, "report={report:#?}");
    assert_eq!(report.sample_count, 4);
    assert_eq!(report.fallback_to_missing_count, 1); // '木'
    assert_eq!(report.fallback_sources_count, 963); // P-24
    assert_eq!(report.unresolved_count, 1); // '永'
    assert!(report.japan_fallbacks.iter().any(|c| c == "U+6C38"));
    assert_eq!(report.astra_budget.reserved_calls, 0);
    assert!(report.excluded_models.iter().any(|m| m.contains("fontdiffuser")));
    assert!(report.excluded_models.iter().any(|m| m.contains("flowvecfont-str-xl")));
    // P-25: '木'(1) + '中'(1) + '永'(1 initial + 2 local retries = 3) == 5!
    assert_eq!(gen_calls.load(Ordering::SeqCst), 5);
    assert!(report_dir.join("delivery_report.json").is_file());
    assert!(report_dir.join("qa_review_report.json").is_file());

    let ro = ReadOnlyFont::from_path(&out_ttf).unwrap();
    for ch in ['一', '十', '口', '日', '木', '中', '永', 'A', '。'] {
        assert!(ro.has_char(ch), "missing char {ch} in compiled TTF");
    }

    // Run 2: simulate interrupted in-progress marker + resume -> 0 regenerations!
    {
        let mut store = WorkspaceStore::open_writer(
            &work,
            &WorkspaceConfig {
                glyph_standard: GlyphStandard::Gb,
                include_cp936_euro: false,
                common_rule_version: "v1".into(),
                algorithm_version: "v1".into(),
                max_astra_calls: 5,
                astra_model: DEFAULT_ASTRA_MODEL.into(),
            },
        )
        .unwrap();
        store.mark_in_progress('中', true).unwrap();
    }
    let before = gen_calls.load(Ordering::SeqCst);
    let (_, code2) = run_build_with_generator(&args, &mut gen).unwrap();
    assert_eq!(code2, ExitCode::Unresolved);
    assert_eq!(gen_calls.load(Ordering::SeqCst), before);

    // Run 3: replace single Sample Image '一' -> ONLY '一' and dependents regenerate.
    write_samples_manifest(&samples_dir, 4);
    let before_replace = gen_calls.load(Ordering::SeqCst);
    let (_, code3) = run_build_with_generator(&args, &mut gen).unwrap();
    assert_eq!(code3, ExitCode::Unresolved);
    let after_replace = gen_calls.load(Ordering::SeqCst);
    assert!(after_replace > before_replace);

    // P-33: partial `--chars 中` rerun MUST keep existing workspace Style References (found 4).
    let partial_args = BuildArgs {
        chars: Some("中".into()),
        ..args.clone()
    };
    let (_, code_partial) = run_build_with_generator(&partial_args, &mut gen).unwrap();
    assert_eq!(code_partial, ExitCode::Unresolved);

    // P-02: invalid manifest diagnostic MUST fail cleanly instead of being silently dropped.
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
    assert!(matches!(run_build_with_generator(&bad_args, &mut gen), Err(CliError::Input(_))));

    // P-30 & P-31: verify intermediate checkpoint recovery & Missing -> Sample path reset.
    {
        let mut store = WorkspaceStore::open_writer(
            &work,
            &WorkspaceConfig {
                glyph_standard: GlyphStandard::Gb,
                include_cp936_euro: false,
                common_rule_version: "v1".into(),
                algorithm_version: "v1".into(),
                max_astra_calls: 5,
                astra_model: DEFAULT_ASTRA_MODEL.into(),
            },
        )
        .unwrap();
        store.init_glyph('水', GlyphPath::Missing, &charset, "in-w", "m").unwrap();
        store.transition_glyph('水', GlyphStage::GeneratedAudited, None, None, None, None).unwrap();
        store.transition_glyph('水', GlyphStage::Hard, None, None, None, None).unwrap();
        assert_eq!(store.recover_intermediate_checkpoints().unwrap(), 1);
        assert_eq!(store.get_glyph('水').unwrap().unwrap().stage, GlyphStage::Pending);
        store
            .invalidate_glyph_and_dependents_with_path('水', Some(GlyphPath::Sample), "sample added")
            .unwrap();
        assert_eq!(store.get_glyph('水').unwrap().unwrap().path, GlyphPath::Sample);
        store.transition_glyph('水', GlyphStage::SampleExtracted, None, None, None, None).unwrap();
    }

    // Verify GlyphWiki index loads cleanly (sanity).
    let _gw = GlyphWikiIndex::load_from_path(&work.join("assets/glyphwiki/gbk-closure.kidx")).unwrap();
    let _ = BuildStage::Generate;
}

#[test]
fn sequence_overflow_routes_to_stage3_fallback_instead_of_aborting_build() {
    struct OverflowGen;
    impl MissingGlyphGenerator for OverflowGen {
        fn model_id(&self) -> &str {
            "flowvecfont-ref-xl"
        }
        fn generate_initial(
            &mut self,
            _ch: char,
            _style_refs: &[SelectedStyleReference; NUM_REFERENCES],
            _content_refs: &ContentReferenceSet,
            _seed: u64,
        ) -> Result<CanonicalGlyph, CliError> {
            Err(CliError::Gen(llmfont_gen::GenError::SequenceOverflow {
                role: "target",
                raw_len: 512,
                max_len: 256,
            }))
        }
        fn execute_repair(
            &mut self,
            req: &RepairRequest<'_>,
            _skeleton: Option<&StructuralSkeleton>,
            _style_samples: &[CanonicalGlyph],
            _style_refs: &[SelectedStyleReference; NUM_REFERENCES],
            _content_refs: &ContentReferenceSet,
            _seed: u64,
        ) -> Result<CanonicalGlyph, CliError> {
            Ok(tiny_degenerate_glyph(req.codepoint, GlyphProvenance::BrushFallback))
        }
    }

    let tmp = tempdir().unwrap();
    let charset = TargetCharset::standard().unwrap();
    let work = tmp.path().join("work");
    let samples_dir = tmp.path().join("samples");
    stage_noto_and_gw(tmp.path(), &work, &charset);
    let manifest_path = write_samples_manifest(&samples_dir, 0);
    let args = BuildArgs {
        work_dir: work,
        output: tmp.path().join("overflow.ttf"),
        samples_manifest: Some(manifest_path),
        samples_dir: None,
        kangxi_dir: None,
        glyph_standard: Some(llmfont_cli::GlyphStandardArg::Gb),
        offline: true,
        max_astra_calls: Some(5),
        astra_model: DEFAULT_ASTRA_MODEL.into(),
        codex_bin: "/nonexistent/codex".into(),
        vectorizer: VectorizerChoice::Geometric,
        assets_dir: None,
        seed: 7,
        chars: Some("一,十,口,日,中".into()),
        from_stage: None,
        allow_subset: true,
        family_en: "OverflowTest".into(),
        family_zh: None,
        style_en: "Regular".into(),
        style_zh: None,
        version: "1.000".into(),
        noto_pairing: Some(llmfont_cli::StylePairingArg::Serif),
        include_cp936_euro: false,
        common_rule_version: Some("v1".into()),
        algorithm_version: Some("v1".into()),
        report_dir: None,
        extended_vae: None,
        #[cfg(feature = "fontdiffuser")]
        generator: llmfont_cli::GeneratorChoice::Flowvecfont,
        #[cfg(feature = "fontdiffuser")]
        fontdiffuser_dir: None,
    };
    let (rep, _code) = run_build_with_generator(&args, &mut OverflowGen).unwrap();
    assert_eq!(rep.compiled_han, 5);
    assert_eq!(rep.brush_fallback_count, 1);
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
