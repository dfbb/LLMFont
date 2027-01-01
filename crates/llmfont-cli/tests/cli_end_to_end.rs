use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::Command;

use llmfont_cli::{
    ContentAddressedCache, GlyphPath, GlyphStage, NotoPinManifest, NotoPinPackage, WorkspaceConfig,
    WorkspaceLock, WorkspaceStore,
};
use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, GlyphProvenance, Point, ReadOnlyFont,
    TargetCharset,
};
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

fn rect_glyph(ch: char, charset: &TargetCharset, prov: GlyphProvenance, adv: f64) -> CanonicalGlyph {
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
        serif_sc: "NotoSerifSC-Regular.ttf".into(),
        sans_sc: "NotoSansSC-Regular.ttf".into(),
        serif: "NotoSerif-Regular.ttf".into(),
        sans: "NotoSans-Regular.ttf".into(),
        symbols: "NotoSansSymbols-Regular.ttf".into(),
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
    fs::write(dir.join("model.safetensors.index.json"), serde_json::to_vec(&idx).unwrap()).unwrap();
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

    // P-29: re-running prepare WITHOUT --max-astra-calls MUST preserve cap 3 (not raise to 20).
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
    let ro_budget = WorkspaceStore::open_readonly(&work).unwrap().astra_budget().unwrap();
    assert_eq!(ro_budget.max_calls, 3);

    // 2. Seed two Han CanonicalGlyphs into the cache (one Accepted, one Unresolved).
    {
        let cache = ContentAddressedCache::new(work.join("cache"));
        let mut store = WorkspaceStore::open_writer(
            &work,
            &WorkspaceConfig {
                glyph_standard: GlyphStandard::Gb,
                include_cp936_euro: false,
                common_rule_version: "v1".into(),
                algorithm_version: "v1".into(),
                max_astra_calls: 10,
                astra_model: "gpt-6.3-astra".into(),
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
        store.init_glyph('一', GlyphPath::Sample, &charset, "in-1", "m").unwrap();
        store
            .transition_glyph('一', GlyphStage::SampleExtracted, None, Some(0.95), None, None)
            .unwrap();
        store.record_accepted_glyph(&cache, '一', &g1, "k-1", Some(0.95)).unwrap();

        let g2 = rect_glyph(
            '永',
            &charset,
            GlyphProvenance::BrushFallback,
            1000.0,
        );
        store.init_glyph('永', GlyphPath::Missing, &charset, "in-2", "m").unwrap();
        store
            .transition_glyph('永', GlyphStage::GeneratedAudited, None, None, None, None)
            .unwrap();
        store.transition_glyph('永', GlyphStage::Hard, None, None, None, None).unwrap();
        store
            .record_terminal_glyph(&cache, '永', &g2, GlyphStage::Unresolved, "k-2", None, Some("kept best"))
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

    // 4. Subset compile materializes all 963 Noto Fallback Symbols + 2 cached Han glyphs,
    //    writes out.ttf, verifies binary read-back, and exits 2 because 1 glyph is Unresolved.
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

    // 5. Concurrent read-only `status --json` MUST succeed while writer lock is held.
    let _held = WorkspaceLock::try_acquire(&work).unwrap();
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

    // 7. All 7 CLI commands are registered (verify `benchmark --help` succeeds).
    let out = Command::new(bin_path()).args(["benchmark", "--help"]).output().unwrap();
    assert!(out.status.success(), "benchmark --help failed");
}
