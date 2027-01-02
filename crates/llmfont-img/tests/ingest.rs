use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use image::{ImageFormat as CrateImageFormat, Rgba, RgbaImage};
use llmfont_core::TargetCharset;
use llmfont_img::{
    ingest_ranked_samples, ImgError, ManifestDiagnosticKind, PreprocessConfig,
    SampleIngestionRequest, SampleSource, DEFAULT_MIN_STYLE_POOL_TARGET,
};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "llmfont-img-ingest-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn fill_rect(img: &mut RgbaImage, x0: u32, y0: u32, x1: u32, y1: u32, color: Rgba<u8>) {
    let (w, h) = img.dimensions();
    for y in y0.min(h)..y1.min(h) {
        for x in x0.min(w)..x1.min(w) {
            img.put_pixel(x, y, color);
        }
    }
}

fn clean_centered_kou() -> RgbaImage {
    let mut img = RgbaImage::from_pixel(160, 160, Rgba([255, 255, 255, 255]));
    let black = Rgba([10, 10, 10, 255]);
    fill_rect(&mut img, 40, 40, 120, 52, black);
    fill_rect(&mut img, 40, 108, 120, 120, black);
    fill_rect(&mut img, 40, 40, 52, 120, black);
    fill_rect(&mut img, 108, 40, 120, 120, black);
    img
}

fn blurry_noisy_clipped_kou() -> RgbaImage {
    let img = clean_centered_kou();
    let mut shifted = RgbaImage::from_pixel(160, 160, Rgba([230, 230, 230, 255]));
    for y in 0..160u32 {
        for x in 0..160u32 {
            let sx = x + 44;
            if sx < 160 {
                shifted.put_pixel(x, y, *img.get_pixel(sx, y));
            }
        }
    }
    for _ in 0..3 {
        let src = shifted.clone();
        for y in 1..159u32 {
            for x in 1..159u32 {
                let mut sum = 0u32;
                for ny in y - 1..=y + 1 {
                    for nx in x - 1..=x + 1 {
                        sum += src.get_pixel(nx, ny)[0] as u32;
                    }
                }
                let v = (sum / 9) as u8;
                shifted.put_pixel(x, y, Rgba([v, v, v, 255]));
            }
        }
    }
    let mut state = 0x1234_5678u32;
    for y in 0..160u32 {
        for x in 0..160u32 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let jitter = ((state >> 26) as i32) - 32;
            let p = shifted.get_pixel(x, y)[0] as i32;
            let v = (p + jitter).clamp(0, 255) as u8;
            shifted.put_pixel(x, y, Rgba([v, v, v, 255]));
        }
    }
    shifted
}

fn save_png(path: &Path, img: &RgbaImage) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    img.save_with_format(path, CrateImageFormat::Png).unwrap();
}

#[test]
fn directory_ingestion_retains_and_ranks_all_han_candidates() {
    let dir = TempDir::new("dir-rank");
    let good = clean_centered_kou();
    let bad = blurry_noisy_clipped_kou();

    // Put bad first alphabetically to verify ranking isn't filename order.
    save_png(&dir.path().join("口/01_bad.png"), &bad);
    save_png(&dir.path().join("口/02_good.png"), &good);
    // Non-Han directory should be filtered out.
    save_png(&dir.path().join("A/01.png"), &good);

    let charset = TargetCharset::standard_cached();
    let req = SampleIngestionRequest::new(
        SampleSource::Directory {
            root: dir.path().to_path_buf(),
            style: None,
        },
        charset,
    );
    let out = ingest_ranked_samples(&req).expect("directory ingestion");

    assert!(out.warnings.is_empty());
    assert!(out.failed_by_char.is_empty());
    assert_eq!(out.ranked_by_char.len(), 1);
    assert!(!out.ranked_by_char.contains_key(&'A'));
    assert!(out.selected_chars.contains(&'口'));
    assert_eq!(out.selected_chars.len(), 1);

    let ranked = &out.ranked_by_char[&'口'];
    assert_eq!(ranked.len(), 2, "must retain all candidates per character");
    assert_eq!(ranked[0].rank, 0);
    assert!(ranked[0].source_id.ends_with("02_good"));
    assert_eq!(ranked[1].rank, 1);
    assert!(ranked[1].source_id.ends_with("01_bad"));
    assert!(ranked[0].score.composite > ranked[1].score.composite);
}

#[test]
fn manifest_duplicate_primary_warns_non_fatally_and_keeps_first_pinned_primary() {
    let dir = TempDir::new("manifest-dup-primary");
    let good = clean_centered_kou();
    let bad = blurry_noisy_clipped_kou();

    save_png(&dir.path().join("bad.png"), &bad);
    save_png(&dir.path().join("good.png"), &good);
    save_png(&dir.path().join("alt.png"), &good);

    let manifest_path = dir.path().join("manifest.json");
    fs::write(
        &manifest_path,
        r#"{
            "samples": [
                { "source_id": "first-bad-primary", "path": "bad.png", "character": "口", "primary": true },
                { "source_id": "second-good-primary", "path": "good.png", "character": "口", "primary": true },
                { "source_id": "alt-good", "path": "alt.png", "character": "口" }
            ]
        }"#,
    )
    .unwrap();

    let charset = TargetCharset::standard_cached();
    let req = SampleIngestionRequest::new(SampleSource::Manifest(manifest_path), charset);
    let out = ingest_ranked_samples(&req).expect("DuplicatePrimary must not abort ingestion");

    assert_eq!(out.warnings.len(), 1);
    assert_eq!(out.warnings[0].kind, ManifestDiagnosticKind::DuplicatePrimary);
    assert_eq!(out.warnings[0].character, Some('口'));
    assert!(out.failed_by_char.is_empty());

    let ranked = &out.ranked_by_char[&'口'];
    assert_eq!(ranked.len(), 3);
    assert_eq!(ranked[0].source_id, "first-bad-primary");
    assert!(ranked[0].pinned_primary);
    assert_eq!(ranked[0].rank, 0);
    // Second entry had its duplicate primary flag demoted; equal-quality tie breaks by source_id.
    assert_eq!(ranked[1].source_id, "alt-good");
    assert!(!ranked[1].pinned_primary);
    assert_eq!(ranked[1].rank, 1);
    assert_eq!(ranked[2].source_id, "second-good-primary");
    assert!(!ranked[2].pinned_primary);
    assert_eq!(ranked[2].rank, 2);
    assert!(ranked[0].score.composite < ranked[1].score.composite);
}

#[test]
fn fatal_errors_fail_loudly_for_missing_corrupt_empty_and_invalid_sources() {
    let dir = TempDir::new("fatal-errors");
    let charset = TargetCharset::standard_cached();
    let good = clean_centered_kou();

    // 1. Missing manifest file.
    let missing_manifest = dir.path().join("does_not_exist.json");
    let req = SampleIngestionRequest::new(SampleSource::Manifest(missing_manifest), charset);
    assert!(matches!(ingest_ranked_samples(&req), Err(ImgError::Io(_))));

    // 2. Corrupt JSON manifest.
    let corrupt_json = dir.path().join("corrupt.json");
    fs::write(&corrupt_json, "{ not valid json").unwrap();
    let req = SampleIngestionRequest::new(SampleSource::Manifest(corrupt_json), charset);
    assert!(matches!(ingest_ranked_samples(&req), Err(ImgError::Json(_))));

    // 3. Raw CSV text passed as manifest.
    let raw_csv = dir.path().join("samples.csv");
    fs::write(&raw_csv, "source_id,path,character\nfoo,a.png,永\n").unwrap();
    let req = SampleIngestionRequest::new(SampleSource::Manifest(raw_csv), charset);
    assert!(matches!(ingest_ranked_samples(&req), Err(ImgError::Json(_))));

    // 4. Empty manifest.
    let empty_manifest = dir.path().join("empty.json");
    fs::write(&empty_manifest, r#"{ "samples": [] }"#).unwrap();
    let req = SampleIngestionRequest::new(SampleSource::Manifest(empty_manifest), charset);
    assert!(matches!(
        ingest_ranked_samples(&req),
        Err(ImgError::InvalidManifest(_))
    ));

    // 5. DuplicatePrimary does NOT mask a fatal diagnostic (NonHanCharacter / UnreadableFile).
    save_png(&dir.path().join("kou1.png"), &good);
    save_png(&dir.path().join("kou2.png"), &good);
    let mixed_manifest = dir.path().join("mixed.json");
    fs::write(
        &mixed_manifest,
        r#"{
            "samples": [
                { "source_id": "k1", "path": "kou1.png", "character": "口", "primary": true },
                { "source_id": "k2", "path": "kou2.png", "character": "口", "primary": true },
                { "source_id": "bad-non-han", "path": "kou1.png", "character": "A" }
            ]
        }"#,
    )
    .unwrap();
    let req = SampleIngestionRequest::new(SampleSource::Manifest(mixed_manifest), charset);
    let err = ingest_ranked_samples(&req).unwrap_err();
    match err {
        ImgError::InvalidManifest(msg) => {
            assert!(msg.contains("NonHanCharacter"), "unexpected msg: {msg}");
            assert!(!msg.contains("DuplicatePrimary"), "warning leaked as fatal: {msg}");
        }
        other => panic!("expected InvalidManifest, got {other:?}"),
    }

    // 6. Empty directory and directory containing only non-Han images.
    let empty_dir = TempDir::new("empty-dir");
    let req = SampleIngestionRequest::new(
        SampleSource::Directory {
            root: empty_dir.path().to_path_buf(),
            style: None,
        },
        charset,
    );
    assert!(matches!(
        ingest_ranked_samples(&req),
        Err(ImgError::InvalidConfig(_))
    ));

    let non_han_dir = TempDir::new("non-han-dir");
    save_png(&non_han_dir.path().join("A.png"), &good);
    let req = SampleIngestionRequest::new(
        SampleSource::Directory {
            root: non_han_dir.path().to_path_buf(),
            style: None,
        },
        charset,
    );
    assert!(matches!(
        ingest_ranked_samples(&req),
        Err(ImgError::InvalidConfig(_))
    ));

    // 7. Ambiguous multi-style directory without explicit style.
    let multi_dir = TempDir::new("multi-style");
    save_png(&multi_dir.path().join("style-a/永/01.png"), &good);
    save_png(&multi_dir.path().join("style-b/中/01.png"), &good);
    let req = SampleIngestionRequest::new(
        SampleSource::Directory {
            root: multi_dir.path().to_path_buf(),
            style: None,
        },
        charset,
    );
    assert!(matches!(
        ingest_ranked_samples(&req),
        Err(ImgError::InvalidConfig(_))
    ));

    // 8. Invalid PreprocessConfig fails fast instead of recording per-image errors.
    let valid_dir = TempDir::new("invalid-cfg");
    save_png(&valid_dir.path().join("永.png"), &good);
    let mut req = SampleIngestionRequest::new(
        SampleSource::Directory {
            root: valid_dir.path().to_path_buf(),
            style: None,
        },
        charset,
    );
    req.preprocess = PreprocessConfig {
        output_size: 4,
        ..PreprocessConfig::default()
    };
    assert!(matches!(
        ingest_ranked_samples(&req),
        Err(ImgError::InvalidConfig(_))
    ));
}

#[test]
fn target_chars_subset_supplements_style_pool_deterministically_and_skips_unselected_files() {
    let dir = TempDir::new("subset-pool");
    let good = clean_centered_kou();
    let charset = TargetCharset::standard_cached();

    for ch in ['永', '一', '七', '三', '中', '二', '五', '八', '六'] {
        save_png(&dir.path().join(format!("{ch}.png")), &good);
    }
    // Truncated corrupt PNG on an unselected character ('四', U+56DB).
    fs::write(dir.path().join("四.png"), b"\x89PNG\r\n\x1a\nCORRUPT").unwrap();

    // (a) Supplement from source to reach min_style_pool_target = 5 (target '永' + 4 lowest Han chars).
    let mut req = SampleIngestionRequest::new(
        SampleSource::Directory {
            root: dir.path().to_path_buf(),
            style: None,
        },
        charset,
    );
    req.target_chars = Some(BTreeSet::from(['永']));
    req.min_style_pool_target = 5;
    let out = ingest_ranked_samples(&req).expect("subset ingestion");

    let expected_5 = BTreeSet::from(['一', '七', '三', '中', '永']);
    assert_eq!(out.selected_chars, expected_5);
    let ranked_keys: BTreeSet<char> = out.ranked_by_char.keys().copied().collect();
    assert_eq!(ranked_keys, expected_5);
    assert!(
        out.failed_by_char.is_empty(),
        "unselected corrupt file '四.png' must not be preprocessed: {:?}",
        out.failed_by_char
    );

    // (b) Existing confirmed style chars satisfy pool budget -> no extras pulled.
    let mut req_satisfied = req.clone();
    req_satisfied.existing_style_chars = BTreeSet::from(['甲', '乙', '丙', '丁']);
    let out_satisfied = ingest_ranked_samples(&req_satisfied).expect("satisfied pool");
    assert_eq!(out_satisfied.selected_chars, BTreeSet::from(['永']));
    assert_eq!(out_satisfied.ranked_by_char.len(), 1);
    assert!(out_satisfied.ranked_by_char.contains_key(&'永'));

    // (c) Default min_style_pool_target is 8.
    let mut req_default = SampleIngestionRequest::new(
        SampleSource::Directory {
            root: dir.path().to_path_buf(),
            style: None,
        },
        charset,
    );
    assert_eq!(req_default.min_style_pool_target, DEFAULT_MIN_STYLE_POOL_TARGET);
    assert_eq!(DEFAULT_MIN_STYLE_POOL_TARGET, 8);
    req_default.target_chars = Some(BTreeSet::from(['永']));
    let out_default = ingest_ranked_samples(&req_default).expect("default pool target");
    assert_eq!(
        out_default.selected_chars,
        BTreeSet::from(['一', '七', '三', '中', '二', '五', '八', '永'])
    );
    assert!(out_default.failed_by_char.is_empty());

    // (d) Target char absent from source with min_style_pool_target = 0 yields empty ranked map.
    let mut req_missing = req;
    req_missing.target_chars = Some(BTreeSet::from(['未']));
    req_missing.min_style_pool_target = 0;
    let out_missing = ingest_ranked_samples(&req_missing).expect("absent target subset");
    assert_eq!(out_missing.selected_chars, BTreeSet::from(['未']));
    assert!(out_missing.ranked_by_char.is_empty());
    assert!(out_missing.failed_by_char.is_empty());
}

#[test]
fn explicit_three_level_style_and_partial_preprocess_failures_stay_deterministic() {
    let dir = TempDir::new("three-level-partial-fail");
    let good = clean_centered_kou();
    let bad = blurry_noisy_clipped_kou();
    let charset = TargetCharset::standard_cached();

    // Two styles present; explicit style picks only style-a and retains all its candidates.
    save_png(&dir.path().join("style-a/口/01_bad.png"), &bad);
    save_png(&dir.path().join("style-a/口/02_good.png"), &good);
    fs::create_dir_all(dir.path().join("style-a/中")).unwrap();
    fs::write(
        dir.path().join("style-a/中/01_corrupt.png"),
        b"\x89PNG\r\n\x1a\nCORRUPT",
    )
    .unwrap();
    fs::write(
        dir.path().join("style-a/中/02_corrupt.png"),
        b"\x89PNG\r\n\x1a\nCORRUPT",
    )
    .unwrap();
    save_png(&dir.path().join("style-b/永/01.png"), &good);

    let req = SampleIngestionRequest::new(
        SampleSource::Directory {
            root: dir.path().to_path_buf(),
            style: Some("style-a".into()),
        },
        charset,
    );
    let out = ingest_ranked_samples(&req).expect("explicit 3-level style ingestion");

    assert_eq!(out.selected_chars, BTreeSet::from(['中', '口']));
    assert!(!out.ranked_by_char.contains_key(&'永'));
    assert_eq!(out.ranked_by_char[&'口'].len(), 2);
    assert!(out.ranked_by_char[&'口'][0].source_id.ends_with("02_good"));
    assert!(out.ranked_by_char[&'口'][1].source_id.ends_with("01_bad"));

    let mid_failures = &out.failed_by_char[&'中'];
    assert_eq!(mid_failures.len(), 2);
    assert!(mid_failures[0].starts_with("style-a/中/01_corrupt:"));
    assert!(mid_failures[1].starts_with("style-a/中/02_corrupt:"));
}
