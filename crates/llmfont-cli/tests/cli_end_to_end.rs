use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::Command;

use llmfont_cli::{
    run_compile, run_prepare, AssetRecord, CompileArgs, GlyphPath, GlyphStage, GlyphStandardArg,
    NotoPinManifest, NotoPinPackage, PrepareArgs, StylePairingArg, WorkspaceOverrides,
    WorkspaceSession, EXTENDED_VAE_ASSET_PREFIX,
};
use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, GlyphProvenance, Point, ReadOnlyFont,
    TargetCharset,
};
use llmfont_gen::{PROMOTION_CANDIDATE, PROMOTION_PROMOTED, PROMOTION_STATUS_KEY};
use llmfont_kage::GlyphStandard;
use llmfont_mlx::{write_safetensors_atomic, DType, SafetensorsTensorWrite};
use llmfont_ttf::{compile_ttf_subset, CompileOptions, NotoFontSlot};
use sha2::{Digest, Sha256};
use tempfile::tempdir;

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_llmfont")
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
        CubicSegment::from_line(Point::new(100.0, 50.0), Point::new(100.0, 650.0)),
        CubicSegment::from_line(Point::new(100.0, 650.0), Point::new(400.0, 650.0)),
        CubicSegment::from_line(Point::new(400.0, 650.0), Point::new(400.0, 50.0)),
        CubicSegment::from_line(Point::new(400.0, 50.0), Point::new(100.0, 50.0)),
    ];
    CanonicalGlyph::try_new_for_charset(ch, vec![CubicContour::new(segs)], adv, prov, charset)
        .unwrap()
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

fn stage_noto_dir(dir: &Path, charset: &TargetCharset) {
    fs::create_dir_all(dir).unwrap();
    let mut cjk = Vec::new();
    let mut latin = Vec::new();
    let mut symbols = Vec::new();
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
    fs::write(dir.join("OFL.txt"), b"SIL Open Font License 1.1\n").unwrap();
    let mut packages = BTreeMap::new();
    for (slot, filename, chars) in specs {
        let bytes = build_synthetic_ttf(chars, charset);
        fs::write(dir.join(filename), &bytes).unwrap();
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
        dir.join("noto-manifest.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();
}

fn build_gw_dump(path: &Path, charset: &TargetCharset) {
    let mut lines = String::with_capacity(charset.han_chars().len() * 40);
    for &ch in charset.han_chars() {
        let cp = ch as u32;
        lines.push_str(&format!("u{cp:04x} | u{cp:04x} | 1:0:0:20:100:180:100\n"));
    }
    fs::write(path, lines).unwrap();
}

fn build_sharded_sv(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    let t: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let meta = BTreeMap::new();
    write_safetensors_atomic(
        dir.join("model-00001-of-00001.safetensors"),
        &[SafetensorsTensorWrite {
            name: "w",
            dtype: DType::Float32,
            shape: &[2],
            bytes: &t,
        }],
        &meta,
    )
    .unwrap();
    let idx = serde_json::json!({
        "metadata": {},
        "weight_map": { "w": "model-00001-of-00001.safetensors" }
    });
    fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&idx).unwrap(),
    )
    .unwrap();
}

#[test]
fn cli_prepare_compile_and_status_end_to_end_offline() {
    let tmp = tempdir().unwrap();
    let charset = TargetCharset::standard().unwrap();
    let work = tmp.path().join("work");
    let noto_dir = tmp.path().join("noto");
    let gw_dump = tmp.path().join("dump_newest_only.txt");
    let sv_dir = tmp.path().join("starvector");
    let out_ttf = tmp.path().join("out.ttf");

    stage_noto_dir(&noto_dir, &charset);
    build_gw_dump(&gw_dump, &charset);
    build_sharded_sv(&sv_dir);

    // 1. llmfont prepare --offline --assets-dir ... with explicit budget 3
    let prep = Command::new(bin_path())
        .args([
            "prepare",
            "--work-dir",
            work.to_str().unwrap(),
            "--assets-dir",
            noto_dir.to_str().unwrap(),
            "--glyphwiki-dump",
            gw_dump.to_str().unwrap(),
            "--starvector-dir",
            sv_dir.to_str().unwrap(),
            "--glyph-standard",
            "gb",
            "--max-astra-calls",
            "3",
            "--offline",
        ])
        .output()
        .unwrap();
    assert!(
        prep.status.success(),
        "prepare failed: {}",
        String::from_utf8_lossy(&prep.stderr)
    );

    // Re-running prepare WITHOUT --max-astra-calls MUST preserve cap 3 (not raise to 20).
    let prep2 = Command::new(bin_path())
        .args([
            "prepare",
            "--work-dir",
            work.to_str().unwrap(),
            "--assets-dir",
            noto_dir.to_str().unwrap(),
            "--glyphwiki-dump",
            gw_dump.to_str().unwrap(),
            "--starvector-dir",
            sv_dir.to_str().unwrap(),
            "--offline",
        ])
        .output()
        .unwrap();
    assert!(prep2.status.success());
    let ro_budget = WorkspaceSession::open_readonly(&work)
        .unwrap()
        .astra_budget()
        .unwrap();
    assert_eq!(ro_budget.max_calls, 3);

    // 2. Seed two Han CanonicalGlyphs into the cache (one Accepted, one Unresolved).
    {
        let mut session = WorkspaceSession::open_writer(
            &work,
            WorkspaceOverrides {
                glyph_standard: Some(GlyphStandard::Gb),
                max_astra_calls: Some(10),
                astra_model: Some("gpt-6.3-astra".into()),
                ..WorkspaceOverrides::default()
            },
        )
        .unwrap();
        let g1 = rect_glyph(
            '一',
            &charset,
            GlyphProvenance::SampleGlyph {
                source_id: "s1".into(),
                rank: 0,
            },
            1000.0,
        );
        session
            .init_glyph('一', GlyphPath::Sample, &charset, "in-1", "m")
            .unwrap();
        session
            .transition_glyph('一', GlyphStage::SampleExtracted, None, Some(0.95), None, None)
            .unwrap();
        session
            .record_accepted_glyph('一', &g1, "k-1", Some(0.95))
            .unwrap();

        let g2 = rect_glyph('永', &charset, GlyphProvenance::BrushFallback, 1000.0);
        session
            .init_glyph('永', GlyphPath::Missing, &charset, "in-2", "m")
            .unwrap();
        session
            .transition_glyph('永', GlyphStage::GeneratedAudited, None, None, None, None)
            .unwrap();
        session
            .transition_glyph('永', GlyphStage::Hard, None, None, None, None)
            .unwrap();
        session
            .record_terminal_glyph(
                '永',
                &g2,
                GlyphStage::Unresolved,
                "k-2",
                None,
                Some("kept best"),
            )
            .unwrap();
    }

    // 3. Full compile without --allow-subset MUST reject incomplete Han set (exit 3).
    let fail_full = Command::new(bin_path())
        .args([
            "compile",
            "--work-dir",
            work.to_str().unwrap(),
            "--output",
            out_ttf.to_str().unwrap(),
            "--offline",
        ])
        .output()
        .unwrap();
    assert_eq!(fail_full.status.code(), Some(3));
    assert!(!out_ttf.exists());

    // 4. Subset compile delivers via deliver_ttf_to_file (963 Noto Fallbacks + 2 Han), exits 2.
    let comp = Command::new(bin_path())
        .args([
            "compile",
            "--work-dir",
            work.to_str().unwrap(),
            "--output",
            out_ttf.to_str().unwrap(),
            "--family-en",
            "TestSong",
            "--family-zh",
            "测试宋体",
            "--version",
            "1.000",
            "--allow-subset",
            "--offline",
        ])
        .output()
        .unwrap();
    assert_eq!(
        comp.status.code(),
        Some(2),
        "compile stdout={} stderr={}",
        String::from_utf8_lossy(&comp.stdout),
        String::from_utf8_lossy(&comp.stderr)
    );
    let ro = ReadOnlyFont::from_path(&out_ttf).unwrap();
    assert!(ro.has_char('一'));
    assert!(ro.has_char('永'));
    assert!(ro.has_char('A'));
    assert!(ro.has_char('。'));
    assert_eq!(ro.info().unwrap().glyph_count, 963 + 2 + 1); // + .notdef

    // 5. Concurrent read-only `status --json` MUST succeed while a writer session holds the lock.
    let _held = WorkspaceSession::open_writer(&work, WorkspaceOverrides::default()).unwrap();
    let st_json = Command::new(bin_path())
        .args(["status", "--work-dir", work.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(
        st_json.status.success(),
        "status --json failed: {}",
        String::from_utf8_lossy(&st_json.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&st_json.stdout).unwrap();
    assert_eq!(parsed["total_han"], 21_003);
    assert_eq!(parsed["stage_counts"]["accepted"], 1);
    assert_eq!(parsed["stage_counts"]["unresolved"], 1);
    assert_eq!(parsed["astra_budget"]["max_calls"], 10);

    // 6. Human-readable `status` succeeds too.
    let st_txt = Command::new(bin_path())
        .args(["status", "--work-dir", work.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(st_txt.status.success());
    let stdout = String::from_utf8_lossy(&st_txt.stdout);
    assert!(stdout.contains("21003") || stdout.contains("21,003"));
    assert!(stdout.contains("Accepted: 1") || stdout.contains("accepted: 1"));
    assert!(stdout.contains("Astra budget:"));

    // 7. `validate --help` and `benchmark --help` expose `--extended-vae`.
    for cmd in ["validate", "benchmark"] {
        let out = Command::new(bin_path()).args([cmd, "--help"]).output().unwrap();
        assert!(out.status.success(), "{cmd} --help failed");
        assert!(
            String::from_utf8_lossy(&out.stdout).contains("--extended-vae"),
            "{cmd} --help missing --extended-vae"
        );
    }
}

#[test]
fn prepare_preserves_include_cp936_euro_and_compile_enforces_han_provenance() {
    let tmp = tempdir().unwrap();
    let charset_euro = TargetCharset::with_cp936_euro(true).unwrap();
    let work = tmp.path().join("work-euro");
    let noto_dir = tmp.path().join("noto-euro");
    let gw_dump = tmp.path().join("dump_newest_only.txt");
    stage_noto_dir(&noto_dir, &charset_euro);
    build_gw_dump(&gw_dump, &charset_euro);

    let make_prep = |include_euro: bool| PrepareArgs {
        work_dir: work.clone(),
        assets_dir: Some(noto_dir.clone()),
        noto_pins: None,
        glyphwiki_dump: Some(gw_dump.clone()),
        glyphwiki_all_versions: None,
        flowvecfont_ckpt: None,
        starvector_dir: None,
        glyph_standard: Some(GlyphStandardArg::Gb),
        noto_pairing: StylePairingArg::Serif,
        include_cp936_euro: include_euro,
        common_rule_version: "v1".into(),
        algorithm_version: "v1".into(),
        max_astra_calls: Some(5),
        astra_model: "gpt-6.3-astra".into(),
        offline: true,
        #[cfg(feature = "fontdiffuser")]
        use_fontdiffuser: false,
        #[cfg(feature = "fontdiffuser")]
        fontdiffuser_dir: None,
    };

    let s1 = run_prepare(&make_prep(true)).unwrap();
    assert_eq!(s1.noto.fallback_coverage_count, 964);

    // Re-running prepare omitting --include-cp936-euro MUST inherit persisted true (964).
    let s2 = run_prepare(&make_prep(false)).unwrap();
    assert_eq!(s2.noto.fallback_coverage_count, 964);
    assert!(
        WorkspaceSession::open_readonly(&work)
            .unwrap()
            .config()
            .include_cp936_euro
    );

    // Seed a forbidden NotoFallback Han glyph: run_compile MUST reject it via deliver_ttf_to_file!
    {
        let mut session =
            WorkspaceSession::open_writer(&work, WorkspaceOverrides::default()).unwrap();
        let bad_han = rect_glyph('一', &charset_euro, GlyphProvenance::NotoFallback, 1000.0);
        session
            .init_glyph('一', GlyphPath::Missing, &charset_euro, "in-1", "m")
            .unwrap();
        session
            .transition_glyph('一', GlyphStage::GeneratedAudited, None, None, None, None)
            .unwrap();
        session
            .record_accepted_glyph('一', &bad_han, "k-bad", None)
            .unwrap();
    }
    let err = run_compile(&CompileArgs {
        work_dir: work,
        output: tmp.path().join("bad.ttf"),
        family_en: "Bad".into(),
        family_zh: None,
        style_en: "Regular".into(),
        style_zh: None,
        version: "1.000".into(),
        noto_pairing: None,
        allow_subset: true,
        offline: true,
    })
    .unwrap_err();
    assert!(err.to_string().contains("Noto") || matches!(err, llmfont_cli::CliError::Ttf(_)));
}

#[test]
fn resolve_promoted_extended_vae_prefers_highest_promoted_and_ignores_candidates() {
    let tmp = tempdir().unwrap();
    let work = tmp.path().join("work-vae");
    let mut session = WorkspaceSession::open_writer(&work, WorkspaceOverrides::default()).unwrap();

    let t: Vec<u8> = [1.0f32].iter().flat_map(|v| v.to_le_bytes()).collect();
    let write_vae = |name: &str, max_len: &str, status: &str| {
        let p = tmp.path().join(name);
        let mut meta = BTreeMap::new();
        meta.insert("max_len".into(), max_len.into());
        meta.insert(PROMOTION_STATUS_KEY.into(), status.into());
        write_safetensors_atomic(
            &p,
            &[SafetensorsTensorWrite {
                name: "w",
                dtype: DType::Float32,
                shape: &[1],
                bytes: &t,
            }],
            &meta,
        )
        .unwrap();
        p
    };

    let p512 = write_vae("vae-512.safetensors", "512", PROMOTION_PROMOTED);
    let p1024_cand = write_vae("vae-1024-cand.safetensors", "1024", PROMOTION_CANDIDATE);
    for (suffix, path) in [("512", &p512), ("1024", &p1024_cand)] {
        session
            .record_asset(&AssetRecord {
                asset_id: format!("{EXTENDED_VAE_ASSET_PREFIX}{suffix}"),
                kind: "model_fvf_vae_ext_promoted".into(),
                path: path.to_string_lossy().into_owned(),
                sha256: "0".repeat(64),
                version: None,
                license: None,
                metadata_json: None,
            })
            .unwrap();
    }

    // Unpromoted 1024 candidate MUST be ignored; promoted 512 is selected.
    assert_eq!(
        session.resolve_promoted_extended_vae_path(None).unwrap(),
        Some(p512)
    );
    // Explicit override always wins.
    let explicit = tmp.path().join("explicit.safetensors");
    assert_eq!(
        session
            .resolve_promoted_extended_vae_path(Some(&explicit))
            .unwrap(),
        Some(explicit)
    );
}
