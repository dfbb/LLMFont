use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use llmfont_cli::{
    prepare_glyphwiki_index, prepare_model_assets, prepare_noto_bundle,
    verify_offline_preflight_for_mode, AssetFetcher, CliError, ModelPaths, NotoPinManifest,
    NotoPinPackage, WorkspaceOverrides, WorkspaceSession,
};
use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, GlyphProvenance, Point, TargetCharset,
};
use llmfont_kage::GlyphStandard;
use llmfont_mlx::{write_safetensors_atomic, DType, SafetensorsTensorWrite};
use llmfont_ttf::{compile_ttf_subset, CompileOptions, NotoFontSlot, StylePairing};
use sha2::{Digest, Sha256};
use tempfile::tempdir;

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn rect_glyph_for_charset(ch: char, charset: &TargetCharset, adv: f64) -> CanonicalGlyph {
    if charset.is_space(ch) {
        return CanonicalGlyph::try_new_for_charset(
            ch,
            Vec::new(),
            adv,
            GlyphProvenance::NotoFallback,
            charset,
        )
        .unwrap();
    }
    let segs = vec![
        CubicSegment::from_line(Point::new(100.0, 50.0), Point::new(100.0, 650.0)),
        CubicSegment::from_line(Point::new(100.0, 650.0), Point::new(400.0, 650.0)),
        CubicSegment::from_line(Point::new(400.0, 650.0), Point::new(400.0, 50.0)),
        CubicSegment::from_line(Point::new(400.0, 50.0), Point::new(100.0, 50.0)),
    ];
    CanonicalGlyph::try_new_for_charset(
        ch,
        vec![CubicContour::new(segs)],
        adv,
        GlyphProvenance::NotoFallback,
        charset,
    )
    .unwrap()
}

fn build_synthetic_ttf(chars: &[char], charset: &TargetCharset) -> Vec<u8> {
    let glyphs: Vec<CanonicalGlyph> = chars
        .iter()
        .map(|&ch| {
            let adv = if ch.is_ascii() { 500.0 } else { 1000.0 };
            rect_glyph_for_charset(ch, charset, adv)
        })
        .collect();
    let opts = CompileOptions {
        include_legacy_pua_aliases: false,
        verify_readback: false,
        ..CompileOptions::default()
    };
    compile_ttf_subset(&glyphs, charset, &opts).unwrap().bytes
}

fn create_staged_noto_dir(dir: &Path, charset: &TargetCharset, drop_symbol: Option<char>) -> NotoPinManifest {
    fs::create_dir_all(dir).unwrap();
    let mut cjk = Vec::new();
    let mut latin = Vec::new();
    let mut symbols = Vec::new();
    for &ch in charset.fallback_chars() {
        if drop_symbol == Some(ch) {
            continue;
        }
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

    let ofl_text = b"SIL Open Font License 1.1 (OFL-1.1)\n";
    fs::write(dir.join("OFL.txt"), ofl_text).unwrap();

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
                url: Some(format!("https://example.invalid/fonts/{filename}")),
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
    manifest
}

fn proto2(body: &[u8]) -> Vec<u8> {
    let mut out = vec![0x80, 0x02];
    out.extend_from_slice(body);
    out.push(b'.');
    out
}

fn binunicode(s: &str) -> Vec<u8> {
    let mut out = vec![b'X'];
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    out
}

fn global(module: &str, name: &str) -> Vec<u8> {
    format!("c{module}\n{name}\n").into_bytes()
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut cd = Vec::new();
    for &(name, data) in entries {
        let offset = out.len() as u32;
        let crc = crc32(data);
        let name_b = name.as_bytes();
        let len = data.len() as u32;

        // Local file header
        out.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // stored
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name_b);
        out.extend_from_slice(data);

        // Central directory header
        cd.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&crc.to_le_bytes());
        cd.extend_from_slice(&len.to_le_bytes());
        cd.extend_from_slice(&len.to_le_bytes());
        cd.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&offset.to_le_bytes());
        cd.extend_from_slice(name_b);
    }
    let cd_offset = out.len() as u32;
    let cd_size = cd.len() as u32;
    out.extend_from_slice(&cd);
    // EOCD
    out.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

fn build_tiny_ckpt(path: &Path) {
    let mut b = Vec::new();
    b.extend_from_slice(&global("collections", "OrderedDict"));
    b.push(b')');
    b.push(b'R');
    b.push(b'(');
    b.extend_from_slice(&binunicode("w"));
    b.extend_from_slice(&global("torch._utils", "_rebuild_tensor_v2"));
    b.push(b'(');
    b.push(b'(');
    b.extend_from_slice(&binunicode("storage"));
    b.extend_from_slice(&global("torch", "FloatStorage"));
    b.extend_from_slice(&binunicode("0"));
    b.extend_from_slice(&binunicode("cpu"));
    b.extend_from_slice(&[b'K', 4]);
    b.push(b't');
    b.push(b'Q');
    b.extend_from_slice(&[b'K', 0]);
    b.extend_from_slice(&[b'(', b'K', 2, b'K', 2, b't']);
    b.extend_from_slice(&[b'(', b'K', 2, b'K', 1, b't']);
    b.push(0x89);
    b.extend_from_slice(&global("collections", "OrderedDict"));
    b.push(b')');
    b.push(b'R');
    b.push(b't');
    b.push(b'R');
    b.push(b'u');
    let pkl = proto2(&b);

    let mut raw_f32 = Vec::with_capacity(16);
    for v in [1.0f32, 2.0, 3.0, 4.0] {
        raw_f32.extend_from_slice(&v.to_le_bytes());
    }
    let zip_bytes = build_stored_zip(&[
        ("archive/data.pkl", &pkl),
        ("archive/data/0", &raw_f32),
    ]);
    fs::write(path, zip_bytes).unwrap();
}

fn build_tiny_sharded_safetensors(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    let t1_bytes: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let t2_bytes: Vec<u8> = [3.0f32, 4.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let meta = BTreeMap::new();
    write_safetensors_atomic(
        dir.join("model-00001-of-00002.safetensors"),
        &[SafetensorsTensorWrite {
            name: "a.weight",
            dtype: DType::Float32,
            shape: &[2],
            bytes: &t1_bytes,
        }],
        &meta,
    )
    .unwrap();
    write_safetensors_atomic(
        dir.join("model-00002-of-00002.safetensors"),
        &[SafetensorsTensorWrite {
            name: "b.weight",
            dtype: DType::Float32,
            shape: &[2],
            bytes: &t2_bytes,
        }],
        &meta,
    )
    .unwrap();
    let index = serde_json::json!({
        "metadata": {},
        "weight_map": {
            "a.weight": "model-00001-of-00002.safetensors",
            "b.weight": "model-00002-of-00002.safetensors"
        }
    });
    fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&index).unwrap(),
    )
    .unwrap();
}

fn build_full_han_glyphwiki_dumps(dir: &Path, charset: &TargetCharset, drop_one: bool) -> (PathBuf, PathBuf) {
    fs::create_dir_all(dir).unwrap();
    let newest = dir.join("dump_newest_only.txt");
    let all_ver = dir.join("dump_all_versions.txt");

    let mut lines = String::with_capacity(charset.han_chars().len() * 44);
    for (idx, &ch) in charset.han_chars().iter().enumerate() {
        if drop_one && idx == 0 {
            continue;
        }
        let cp = ch as u32;
        if cp == 0x6C38 {
            // Include a pinned @2 component reference to verify dump_all_versions lookup.
            lines.push_str(&format!(
                "u{cp:04x} | u{cp:04x} | 99:0:0:0:0:200:200:u4e00@2:0:0:0\n"
            ));
        } else {
            lines.push_str(&format!(
                "u{cp:04x} | u{cp:04x} | 1:0:0:20:100:180:100\n"
            ));
        }
    }
    fs::write(&newest, lines).unwrap();
    fs::write(&all_ver, "u4e00@2 | u4e00@2 | 1:0:0:20:100:180:100\n").unwrap();
    (newest, all_ver)
}

fn ws_overrides() -> WorkspaceOverrides {
    WorkspaceOverrides {
        glyph_standard: Some(GlyphStandard::Gb),
        include_cp936_euro: Some(false),
        common_rule_version: Some("v1".into()),
        algorithm_version: Some("alg-1".into()),
        max_astra_calls: Some(5),
        astra_model: Some("gpt-6.3-astra".into()),
        ..WorkspaceOverrides::default()
    }
}

struct ForbidNetworkFetcher;

impl AssetFetcher for ForbidNetworkFetcher {
    fn fetch_to_file(&self, url: &str, _dest: &Path) -> CliResult<()> {
        panic!("unexpected network fetch to {url}");
    }
}

type CliResult<T> = Result<T, CliError>;

#[test]
fn prepare_offline_stages_verified_noto_and_rejects_tamper_license_or_missing_coverage() {
    let tmp = tempdir().unwrap();
    let charset = TargetCharset::standard().unwrap();
    let work = tmp.path().join("work");
    let staged = tmp.path().join("staged-noto");
    create_staged_noto_dir(&staged, &charset, None);

    let mut store = WorkspaceSession::open_writer(&work, ws_overrides()).unwrap();
    let report = prepare_noto_bundle(
        &mut store,
        Some(&staged),
        None,
        true,
        StylePairing::Serif,
        &charset,
        &ForbidNetworkFetcher,
    )
    .unwrap();
    assert_eq!(report.fallback_coverage_count, 963);
    assert!(work.join("assets/noto/noto-manifest.json").is_file());
    assert!(work.join("assets/noto/OFL.txt").is_file());

    // Tampered font file MUST fail SHA-256 verification.
    let bad_dir = tmp.path().join("tampered");
    create_staged_noto_dir(&bad_dir, &charset, None);
    let mut bytes = fs::read(bad_dir.join("NotoSansSymbols-Regular.ttf")).unwrap();
    bytes[0] ^= 0xFF;
    fs::write(bad_dir.join("NotoSansSymbols-Regular.ttf"), bytes).unwrap();
    let err = prepare_noto_bundle(
        &mut store,
        Some(&bad_dir),
        None,
        true,
        StylePairing::Serif,
        &charset,
        &ForbidNetworkFetcher,
    )
    .unwrap_err();
    assert!(matches!(err, CliError::AssetVerification { .. }));

    // Non-OFL-1.1 license MUST be rejected.
    let bad_lic_dir = tmp.path().join("bad-lic");
    let mut lic_manifest = create_staged_noto_dir(&bad_lic_dir, &charset, None);
    lic_manifest.packages.get_mut("symbols").unwrap().license = "CC-BY-NC-4.0".into();
    fs::write(
        bad_lic_dir.join("noto-manifest.json"),
        serde_json::to_vec(&lic_manifest).unwrap(),
    )
    .unwrap();
    let err = prepare_noto_bundle(
        &mut store,
        Some(&bad_lic_dir),
        None,
        true,
        StylePairing::Serif,
        &charset,
        &ForbidNetworkFetcher,
    )
    .unwrap_err();
    assert!(matches!(err, CliError::AssetVerification { .. }));

    // Missing Fallback Symbol cmap coverage MUST fail before compute begins.
    let missing_sym_dir = tmp.path().join("missing-sym");
    create_staged_noto_dir(&missing_sym_dir, &charset, Some('A'));
    let err = prepare_noto_bundle(
        &mut store,
        Some(&missing_sym_dir),
        None,
        true,
        StylePairing::Serif,
        &charset,
        &ForbidNetworkFetcher,
    )
    .unwrap_err();
    assert!(matches!(err, CliError::AssetVerification { .. }));

    // Online fetch without --assets-dir MUST fail under --offline.
    let err = prepare_noto_bundle(
        &mut store,
        None,
        Some(Path::new("pins.json")),
        true,
        StylePairing::Serif,
        &charset,
        &ForbidNetworkFetcher,
    )
    .unwrap_err();
    assert!(matches!(err, CliError::OfflineViolation(_)));
}

#[test]
fn prepare_glyphwiki_models_exclude_fontdiffuser_and_offline_preflight_checks_all() {
    let tmp = tempdir().unwrap();
    let charset = TargetCharset::standard().unwrap();
    let work = tmp.path().join("work");
    let staged_noto = tmp.path().join("staged-noto");
    create_staged_noto_dir(&staged_noto, &charset, None);
    let (gw_newest, gw_all) = build_full_han_glyphwiki_dumps(&tmp.path().join("gw"), &charset, false);
    let ckpt_path = tmp.path().join("models/flowvecfont/model.ckpt");
    fs::create_dir_all(ckpt_path.parent().unwrap()).unwrap();
    build_tiny_ckpt(&ckpt_path);
    let sv_dir = tmp.path().join("models/starvector/starvector-8b-im2svg");
    build_tiny_sharded_safetensors(&sv_dir);

    // Plant a non-commercial FontDiffuser .pth file that default build MUST completely ignore.
    let fd_path = tmp.path().join("models/fontdiffuser/ckpt/unet.pth");
    fs::create_dir_all(fd_path.parent().unwrap()).unwrap();
    fs::write(&fd_path, b"not-for-default-build").unwrap();

    let mut store = WorkspaceSession::open_writer(&work, ws_overrides()).unwrap();
    prepare_noto_bundle(
        &mut store,
        Some(&staged_noto),
        None,
        true,
        StylePairing::Serif,
        &charset,
        &ForbidNetworkFetcher,
    )
    .unwrap();
    let gw_report = prepare_glyphwiki_index(&mut store, &gw_newest, Some(&gw_all), &charset).unwrap();
    assert_eq!(gw_report.han_covered, 21_003);
    assert_eq!(gw_report.pinned_versions_found, 1);

    let model_report = prepare_model_assets(
        &mut store,
        &ModelPaths {
            flowvecfont_ckpt: Some(ckpt_path.clone()),
            starvector_dir: Some(sv_dir.clone()),
            #[cfg(feature = "fontdiffuser")]
            fontdiffuser_dir: None,
        },
    )
    .unwrap();
    assert!(!model_report.flowvecfont_cache_hit);
    assert_eq!(model_report.starvector_shard_count, 2);

    // Second run hits the converted safetensors cache.
    let model_report_2 = prepare_model_assets(
        &mut store,
        &ModelPaths {
            flowvecfont_ckpt: Some(ckpt_path),
            starvector_dir: Some(sv_dir),
            #[cfg(feature = "fontdiffuser")]
            fontdiffuser_dir: None,
        },
    )
    .unwrap();
    assert!(model_report_2.flowvecfont_cache_hit);

    // Default build MUST have zero FontDiffuser records.
    let snap = store.status_snapshot(&charset).unwrap();
    assert!(snap.assets.iter().all(|a| !a.asset_id.contains("fontdiffuser")));

    // Offline pre-flight passes when intact.
    verify_offline_preflight_for_mode(&store, StylePairing::Serif, &charset, true).unwrap();

    // Tampering cached safetensors bytes MUST fail via SafetensorsCache::verify_cached.
    let fvf_cached = model_report.flowvecfont_cached_path.unwrap();
    let orig_fvf = fs::read(&fvf_cached).unwrap();
    let mut bad_fvf = orig_fvf.clone();
    bad_fvf[0] ^= 0xFF;
    fs::write(&fvf_cached, &bad_fvf).unwrap();
    let err = verify_offline_preflight_for_mode(&store, StylePairing::Serif, &charset, true).unwrap_err();
    assert!(matches!(err, CliError::AssetVerification { .. }));
    fs::write(&fvf_cached, &orig_fvf).unwrap();

    // Missing Han char in GlyphWiki dump MUST fail immediately.
    let (gw_bad, _) = build_full_han_glyphwiki_dumps(&tmp.path().join("gw-bad"), &charset, true);
    let err = prepare_glyphwiki_index(&mut store, &gw_bad, None, &charset).unwrap_err();
    assert!(matches!(err, CliError::AssetVerification { .. }));

    // Tampering with staged Noto file MUST fail offline pre-flight.
    let cached_noto = work.join("assets/noto/NotoSerifSC-Regular.ttf");
    let mut bytes = fs::read(&cached_noto).unwrap();
    bytes[10] ^= 0xAA;
    fs::write(&cached_noto, bytes).unwrap();
    let err = verify_offline_preflight_for_mode(&store, StylePairing::Serif, &charset, true).unwrap_err();
    assert!(matches!(err, CliError::AssetVerification { .. }));
}

#[test]
fn prepare_supports_optional_sixth_math_slot_and_records_fingerprints() {
    let tmp = tempdir().unwrap();
    let charset = TargetCharset::standard().unwrap();
    let work = tmp.path().join("work-math");
    let staged = tmp.path().join("staged-math");
    fs::create_dir_all(&staged).unwrap();

    // Move U+2252 ('≒') strictly into the optional 6th Math slot (`NotoSansMath-Regular.ttf`).
    let (mut cjk, mut latin, mut symbols, mut math) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &ch in charset.fallback_chars() {
        let cp = ch as u32;
        if ch == '\u{2252}' {
            math.push(ch);
        } else if cp <= 0x04FF || ch == ' ' {
            latin.push(ch);
        } else if (0x2460..=0x25FF).contains(&cp) || ch == '\u{20AC}' {
            symbols.push(ch);
        } else {
            cjk.push(ch);
        }
    }
    fs::write(staged.join("OFL.txt"), b"SIL Open Font License 1.1\n").unwrap();
    let mut packages = BTreeMap::new();
    for (slot, filename, chars) in [
        (NotoFontSlot::SerifSc, "NotoSerifSC-Regular.ttf", &cjk),
        (NotoFontSlot::SansSc, "NotoSansSC-Regular.ttf", &cjk),
        (NotoFontSlot::Serif, "NotoSerif-Regular.ttf", &latin),
        (NotoFontSlot::Sans, "NotoSans-Regular.ttf", &latin),
        (NotoFontSlot::Symbols, "NotoSansSymbols-Regular.ttf", &symbols),
        (NotoFontSlot::Math, "NotoSansMath-Regular.ttf", &math),
    ] {
        let bytes = build_synthetic_ttf(chars, &charset);
        fs::write(staged.join(filename), &bytes).unwrap();
        packages.insert(
            slot.manifest_key().to_string(),
            NotoPinPackage {
                version: "2.539".into(),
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
            math: Some("NotoSansMath-Regular.ttf".into()),
        },
        packages,
    };
    fs::write(
        staged.join("noto-manifest.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let (gw_newest, gw_all) = build_full_han_glyphwiki_dumps(&tmp.path().join("gw-math"), &charset, false);
    let ckpt_path = tmp.path().join("models/flowvecfont/model.ckpt");
    fs::create_dir_all(ckpt_path.parent().unwrap()).unwrap();
    build_tiny_ckpt(&ckpt_path);
    let sv_dir = tmp.path().join("sv-math");
    build_tiny_sharded_safetensors(&sv_dir);

    let mut store = WorkspaceSession::open_writer(&work, ws_overrides()).unwrap();
    let noto_rep = prepare_noto_bundle(
        &mut store,
        Some(&staged),
        None,
        true,
        StylePairing::Serif,
        &charset,
        &ForbidNetworkFetcher,
    )
    .unwrap();
    assert_eq!(noto_rep.fallback_coverage_count, 963);
    prepare_glyphwiki_index(&mut store, &gw_newest, Some(&gw_all), &charset).unwrap();
    // Missing FLOWVECFONT_ASSET_ID MUST fail preflight loudly (never silently Ok(())).
    assert!(matches!(
        verify_offline_preflight_for_mode(&store, StylePairing::Serif, &charset, false),
        Err(CliError::AssetVerification { .. })
    ));

    let model_rep = prepare_model_assets(
        &mut store,
        &ModelPaths {
            flowvecfont_ckpt: Some(ckpt_path.clone()),
            starvector_dir: Some(sv_dir.clone()),
            #[cfg(feature = "fontdiffuser")]
            fontdiffuser_dir: None,
        },
    )
    .unwrap();

    // Every asset record must store a fast fingerprint in metadata_json.
    for aid in [
        llmfont_cli::NOTO_ASSET_ID,
        llmfont_cli::GLYPHWIKI_ASSET_ID,
        llmfont_cli::FLOWVECFONT_ASSET_ID,
        llmfont_cli::STARVECTOR_ASSET_ID,
    ] {
        let meta_raw = store
            .get_asset(aid)
            .unwrap()
            .unwrap()
            .metadata_json
            .unwrap();
        let meta_val: serde_json::Value = serde_json::from_str(&meta_raw).unwrap();
        assert!(meta_val.get("fingerprint").is_some(), "{aid} missing fingerprint");
    }
    let gw_meta: serde_json::Value = serde_json::from_str(
        &store
            .get_asset(llmfont_cli::GLYPHWIKI_ASSET_ID)
            .unwrap()
            .unwrap()
            .metadata_json
            .unwrap(),
    )
    .unwrap();
    assert!(gw_meta.get("source_dump_fingerprint").is_some());
    assert!(gw_meta.get("all_versions_fingerprint").is_some());

    // Warm prepare_glyphwiki_index with unchanged dump skips recompilation (mtime untouched).
    let kidx_path = work.join("assets/glyphwiki/gbk-closure.kidx");
    let kidx_mtime_before = fs::metadata(&kidx_path).unwrap().modified().unwrap();
    prepare_glyphwiki_index(&mut store, &gw_newest, Some(&gw_all), &charset).unwrap();
    let kidx_mtime_after = fs::metadata(&kidx_path).unwrap().modified().unwrap();
    assert_eq!(kidx_mtime_before, kidx_mtime_after, "unchanged GlyphWiki dump should reuse cached .kidx");

    // Preflight fast-path passes on intact assets.
    verify_offline_preflight_for_mode(&store, StylePairing::Serif, &charset, true).unwrap();

    // Corrupting `{sha256}.meta.json` MUST fail even when `.safetensors` fingerprint is unchanged.
    let fvf_key = model_rep.flowvecfont_cache_key.unwrap();
    let meta_path = work
        .join("cache/safetensors")
        .join(format!("{fvf_key}.meta.json"));
    let orig_meta = fs::read(&meta_path).unwrap();
    fs::write(&meta_path, b"{not valid json").unwrap();
    assert!(matches!(
        verify_offline_preflight_for_mode(&store, StylePairing::Serif, &charset, false),
        Err(CliError::AssetVerification { .. })
    ));
    fs::write(&meta_path, orig_meta).unwrap();

    // Removing StarVector shard: geometric preflight (require_starvector=false) still passes,
    // while full preflight (require_starvector=true) fails.
    fs::remove_file(sv_dir.join("model-00001-of-00002.safetensors")).unwrap();
    verify_offline_preflight_for_mode(&store, StylePairing::Serif, &charset, false).unwrap();
    assert!(verify_offline_preflight_for_mode(&store, StylePairing::Serif, &charset, true).is_err());

    // Non-OFL-1.1 license on the optional math slot MUST be rejected.
    let mut bad_math = manifest;
    bad_math.packages.get_mut("math").unwrap().license = "Proprietary".into();
    fs::write(
        staged.join("noto-manifest.json"),
        serde_json::to_vec_pretty(&bad_math).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        prepare_noto_bundle(
            &mut store,
            Some(&staged),
            None,
            true,
            StylePairing::Serif,
            &charset,
            &ForbidNetworkFetcher,
        ),
        Err(CliError::AssetVerification { .. })
    ));
}
