use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use image::{ImageFormat as CrateImageFormat, Rgba, RgbaImage};
use llmfont_core::TargetCharset;
use llmfont_img::{
    decode_sample_image, discover_calligraphy_dataset, discover_kangxi_png_dataset, load_manifest,
    parse_manifest_json, ImageFormat, ImgError, ManifestDiagnosticKind,
};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "llmfont-img-loader-{label}-{}-{id}",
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

fn synthetic_glyph_rgba() -> RgbaImage {
    let mut img = RgbaImage::from_pixel(32, 32, Rgba([255, 255, 255, 255]));
    for x in 6..26 {
        for y in 14..18 {
            img.put_pixel(x, y, Rgba([10, 10, 10, 255]));
        }
    }
    img
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[test]
fn decodes_all_five_required_formats_and_rejects_unsupported() {
    let dir = TempDir::new("formats");
    let src = synthetic_glyph_rgba();

    let cases = [
        ("sample.png", CrateImageFormat::Png, ImageFormat::Png),
        ("sample.jpg", CrateImageFormat::Jpeg, ImageFormat::Jpg),
        ("sample.gif", CrateImageFormat::Gif, ImageFormat::Gif),
        ("sample.tiff", CrateImageFormat::Tiff, ImageFormat::Tiff),
        ("sample.bmp", CrateImageFormat::Bmp, ImageFormat::Bmp),
    ];

    for (name, crate_fmt, expected_fmt) in cases {
        let path = dir.path().join(name);
        if crate_fmt == CrateImageFormat::Jpeg {
            image::DynamicImage::ImageRgba8(src.clone())
                .to_rgb8()
                .save_with_format(&path, crate_fmt)
                .unwrap();
        } else {
            src.save_with_format(&path, crate_fmt).unwrap();
        }
        let loaded = decode_sample_image(&path).expect(name);
        assert_eq!(loaded.format, expected_fmt);
        assert_eq!((loaded.width, loaded.height), (32, 32));
        let center = loaded.rgba.get_pixel(16, 16);
        assert!(center[0] < 60, "expected dark stroke in {name}, got {center:?}");
    }

    let unsupported = dir.path().join("sample.webp");
    fs::write(&unsupported, b"RIFF\x00\x00\x00\x00WEBP").unwrap();
    assert!(decode_sample_image(&unsupported).is_err());

    let corrupt = dir.path().join("broken.png");
    fs::write(&corrupt, b"not a valid png").unwrap();
    assert!(decode_sample_image(&corrupt).is_err());
}

#[test]
fn manifest_validates_entries_rejects_non_han_and_never_infers_from_filename() {
    let dir = TempDir::new("manifest");
    let img = synthetic_glyph_rgba();
    for name in ["永.png", "A.png", "missing_map_永.png", "pua.png", "plane2.png", "bad.txt", "dup.png"] {
        if name.ends_with(".txt") {
            fs::write(dir.path().join(name), b"not an image").unwrap();
        } else {
            img.save_with_format(dir.path().join(name), CrateImageFormat::Png)
                .unwrap();
        }
    }

    let json = r#"{
        "samples": [
            { "source_id": "yong-1", "path": "永.png", "character": "永", "primary": true },
            { "source_id": "yong-2", "path": "dup.png", "character": "永", "primary": true },
            { "source_id": "plane2-ok", "path": "plane2.png", "character": "\uD840\uDC87" },
            { "source_id": "no-char", "path": "missing_map_永.png" },
            { "source_id": "multi-char", "path": "永.png", "character": "永一" },
            { "source_id": "fallback-ascii", "path": "A.png", "character": "A" },
            { "source_id": "fallback-punct", "path": "A.png", "character": "。" },
            { "source_id": "pua-out", "path": "pua.png", "character": "\uE000" },
            { "source_id": "missing-file", "path": "does_not_exist.png", "character": "一" },
            { "source_id": "bad-ext", "path": "bad.txt", "character": "中" },
            { "source_id": "   ", "path": "永.png", "character": "中" }
        ]
    }"#;

    let charset = TargetCharset::standard_cached();
    let ingested = parse_manifest_json(json, dir.path(), charset).unwrap();

    // Valid entries: yong-1 (primary), yong-2 (duplicate primary demoted to false), plane2-ok (U+20087)
    assert_eq!(ingested.entries.len(), 3);
    assert_eq!(ingested.entries[0].source_id, "yong-1");
    assert_eq!(ingested.entries[0].character, '永');
    assert!(ingested.entries[0].primary);
    assert_eq!(ingested.entries[1].source_id, "yong-2");
    assert!(!ingested.entries[1].primary);
    assert_eq!(ingested.entries[2].character, '\u{20087}');

    let kinds: Vec<ManifestDiagnosticKind> = ingested.diagnostics.iter().map(|d| d.kind).collect();
    assert!(kinds.contains(&ManifestDiagnosticKind::DuplicatePrimary));
    assert!(kinds.contains(&ManifestDiagnosticKind::MissingCharacterMapping));
    assert!(kinds.contains(&ManifestDiagnosticKind::InvalidCharacterMapping));
    assert!(kinds.contains(&ManifestDiagnosticKind::NonHanCharacter));
    assert_eq!(
        kinds
            .iter()
            .filter(|&&k| k == ManifestDiagnosticKind::NonHanCharacter)
            .count(),
        2
    );
    assert!(kinds.contains(&ManifestDiagnosticKind::OutOfTargetCharset));
    assert!(kinds.contains(&ManifestDiagnosticKind::UnreadableFile));
    assert!(kinds.contains(&ManifestDiagnosticKind::UnsupportedFormat));
    assert!(kinds.contains(&ManifestDiagnosticKind::EmptySourceId));

    // Confirm load_manifest resolves paths relative to the manifest file directory.
    let manifest_path = dir.path().join("manifest.json");
    fs::write(
        &manifest_path,
        r#"{ "samples": [{ "path": "永.png", "character": "永" }] }"#,
    )
    .unwrap();
    let from_file = load_manifest(&manifest_path, charset).unwrap();
    assert_eq!(from_file.entries.len(), 1);
    assert!(from_file.entries[0].path.ends_with("永.png"));
    assert!(from_file.diagnostics.is_empty());
}

#[test]
fn discovers_real_calligraphy_and_kangxi_datasets_excluding_headers_and_duplicates() {
    let root = repo_root();
    let calli_root = root.join("tests/chinese-calligraphy-dataset-with-calligrapher");
    let calli = discover_calligraphy_dataset(&calli_root, Some("楷-多宝塔")).unwrap();
    assert!(calli.len() > 1000, "expected >1000 calligraphy GIFs, got {}", calli.len());
    assert!(calli.iter().any(|s| s.character == '永' && s.path.extension().and_then(|e| e.to_str()) == Some("gif")));
    assert!(calli.iter().all(|s| s.style.as_deref() == Some("楷-多宝塔")));

    let kangxi_root = root.join("tests/kangxi-1716/sources/png");
    let kangxi = discover_kangxi_png_dataset(&kangxi_root).unwrap();
    assert!(kangxi.len() > 10000, "expected >10000 kangxi PNGs, got {}", kangxi.len());
    assert!(kangxi.iter().any(|s| s.character == '永'));
    assert!(kangxi.iter().all(|s| {
        let p = s.path.to_string_lossy();
        !p.contains("部首标题") && !p.contains("重复字头")
    }));
}

#[test]
fn adaptive_discovery_supports_flat_single_style_and_rejects_ambiguous_multi_style() {
    let img = synthetic_glyph_rgba();

    // (1) Flat layout: <dir>/<char|U+XXXX>.<ext>
    let flat = TempDir::new("adaptive-flat");
    img.save_with_format(flat.path().join("永.png"), CrateImageFormat::Png)
        .unwrap();
    img.save_with_format(flat.path().join("U+4E00.png"), CrateImageFormat::Png)
        .unwrap();
    img.save_with_format(flat.path().join("u+20087.bmp"), CrateImageFormat::Bmp)
        .unwrap();
    fs::write(flat.path().join("README.txt"), b"ignored").unwrap();
    let flat_samples = discover_calligraphy_dataset(flat.path(), None).expect("flat discovery");
    assert_eq!(flat_samples.len(), 3);
    let flat_chars: Vec<char> = flat_samples.iter().map(|s| s.character).collect();
    assert_eq!(flat_chars, vec!['一', '永', '\u{20087}']);

    // (2) Two-level single calligrapher layout: <dir>/<char>/*.<ext>
    let single = TempDir::new("adaptive-single");
    fs::create_dir_all(single.path().join("永")).unwrap();
    fs::create_dir_all(single.path().join("中")).unwrap();
    img.save_with_format(single.path().join("永/01.gif"), CrateImageFormat::Gif)
        .unwrap();
    img.save_with_format(single.path().join("中/02.png"), CrateImageFormat::Png)
        .unwrap();
    // Non-image helper file at root should not break classification.
    fs::write(single.path().join("meta.json"), b"{}").unwrap();
    let single_samples =
        discover_calligraphy_dataset(single.path(), None).expect("single-style discovery");
    assert_eq!(single_samples.len(), 2);
    assert_eq!(single_samples[0].character, '中');
    assert_eq!(single_samples[1].character, '永');

    // Also verify real single-calligrapher directory matches explicit style query.
    let calli_root = repo_root().join("tests/chinese-calligraphy-dataset-with-calligrapher");
    let duobaota_dir = calli_root.join("楷-多宝塔");
    if duobaota_dir.is_dir() {
        let by_explicit =
            discover_calligraphy_dataset(&calli_root, Some("楷-多宝塔")).expect("explicit style");
        let by_direct =
            discover_calligraphy_dataset(&duobaota_dir, None).expect("direct single-style dir");
        assert_eq!(by_direct.len(), by_explicit.len());
        assert!(by_direct.iter().all(|s| s.style.as_deref() == Some("楷-多宝塔")));
    }

    // (3a) Three-level multi-style root with style=None must fail loudly and list style names.
    let multi = TempDir::new("adaptive-multi");
    fs::create_dir_all(multi.path().join("style-a/永")).unwrap();
    fs::create_dir_all(multi.path().join("style-b/中")).unwrap();
    img.save_with_format(multi.path().join("style-a/永/01.gif"), CrateImageFormat::Gif)
        .unwrap();
    img.save_with_format(multi.path().join("style-b/中/01.gif"), CrateImageFormat::Gif)
        .unwrap();
    let err = discover_calligraphy_dataset(multi.path(), None).unwrap_err();
    match err {
        ImgError::InvalidConfig(msg) => {
            assert!(msg.contains("style-a"), "missing style-a in error: {msg}");
            assert!(msg.contains("style-b"), "missing style-b in error: {msg}");
        }
        other => panic!("expected ImgError::InvalidConfig, got {other:?}"),
    }

    // (3b) Real multi-style root with style=None also refuses to mix calligraphers.
    if calli_root.is_dir() {
        let err = discover_calligraphy_dataset(&calli_root, None).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("楷-多宝塔"), "expected 楷-多宝塔 listed in: {msg}");
    }

    // (3c) Three-level root with only one style subdir succeeds unambiguously.
    let one_style = TempDir::new("adaptive-one-style");
    fs::create_dir_all(one_style.path().join("only-style/永")).unwrap();
    img.save_with_format(
        one_style.path().join("only-style/永/01.gif"),
        CrateImageFormat::Gif,
    )
    .unwrap();
    let one_samples =
        discover_calligraphy_dataset(one_style.path(), None).expect("one-style 3-level");
    assert_eq!(one_samples.len(), 1);
    assert_eq!(one_samples[0].style.as_deref(), Some("only-style"));
}
