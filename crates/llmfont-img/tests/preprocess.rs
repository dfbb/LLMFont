use std::path::PathBuf;

use image::{Rgba, RgbaImage};
use llmfont_img::{preprocess_file, preprocess_sample, ImgError, PreprocessConfig};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn fill_rect(img: &mut RgbaImage, x0: u32, y0: u32, x1: u32, y1: u32, color: Rgba<u8>) {
    let (w, h) = img.dimensions();
    for y in y0.min(h)..y1.min(h) {
        for x in x0.min(w)..x1.min(w) {
            img.put_pixel(x, y, color);
        }
    }
}

fn draw_kou(img: &mut RgbaImage, x0: u32, y0: u32, size: u32, stroke: u32, color: Rgba<u8>) {
    fill_rect(img, x0, y0, x0 + size, y0 + stroke, color);
    fill_rect(
        img,
        x0,
        y0 + size - stroke,
        x0 + size,
        y0 + size,
        color,
    );
    fill_rect(img, x0, y0, x0 + stroke, y0 + size, color);
    fill_rect(
        img,
        x0 + size - stroke,
        y0,
        x0 + size,
        y0 + size,
        color,
    );
}

#[test]
fn removes_vermilion_red_seal_without_erasing_black_strokes_or_aged_paper() {
    let mut img = RgbaImage::from_pixel(160, 160, Rgba([232, 214, 172, 255]));
    let ink = Rgba([25, 22, 20, 255]);
    // Centered 十
    fill_rect(&mut img, 36, 74, 124, 88, ink);
    fill_rect(&mut img, 73, 30, 87, 130, ink);
    // Vermilion red seal in bottom-right corner
    let seal = Rgba([205, 38, 28, 255]);
    fill_rect(&mut img, 118, 116, 150, 148, seal);

    let out = preprocess_sample(&img, &PreprocessConfig::default()).unwrap();
    assert!(out.diagnostics.red_seal_pixels_removed > 500);
    // Seal corner in normalized mask must be clean background.
    let mut br_ink = 0usize;
    for y in 200..256 {
        for x in 200..256 {
            if out.mask.get(x, y) >= 128 {
                br_ink += 1;
            }
        }
    }
    assert_eq!(br_ink, 0, "expected red seal corner to be removed");
    assert!(out.mask.get(128, 128) >= 128, "expected center stroke intact");
}

#[test]
fn inverts_white_on_black_rubbing_polarity_and_preserves_hole() {
    let mut img = RgbaImage::from_pixel(160, 160, Rgba([24, 24, 28, 255]));
    draw_kou(&mut img, 40, 40, 80, 12, Rgba([236, 236, 232, 255]));

    let out = preprocess_sample(&img, &PreprocessConfig::default()).unwrap();
    assert!(out.diagnostics.polarity_inverted);
    assert_eq!(out.mask.get(4, 4), 0, "corner must be background");
    assert_eq!(out.mask.get(128, 128), 0, "interior hole of 口 must stay empty");
    assert!(out.ink_count() > 3000);
}

#[test]
fn flattens_uneven_aged_paper_illumination_and_denoises_speckles() {
    let (w, h) = (180u32, 180u32);
    let mut img = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let t = x as f32 / (w - 1) as f32;
            let r = (242.0 - 118.0 * t) as u8;
            let g = (228.0 - 112.0 * t) as u8;
            let b = (200.0 - 102.0 * t) as u8;
            img.put_pixel(x, y, Rgba([r, g, b, 255]));
        }
    }
    // Draw 口 with proportional darkening (albedo ~ 0.12 of local paper).
    for y in 45..135 {
        for x in 45..135 {
            let on_ring = !(58..122).contains(&x) || !(58..122).contains(&y);
            if on_ring {
                let p = img.get_pixel(x, y);
                img.put_pixel(
                    x,
                    y,
                    Rgba([
                        (p[0] as f32 * 0.12) as u8,
                        (p[1] as f32 * 0.12) as u8,
                        (p[2] as f32 * 0.12) as u8,
                        255,
                    ]),
                );
            }
        }
    }
    // Isolated 1-px speckles in bright paper corners.
    for (sx, sy) in [(10, 10), (20, 160), (160, 20), (168, 168), (150, 12)] {
        img.put_pixel(sx, sy, Rgba([0, 0, 0, 255]));
    }

    let out = preprocess_sample(&img, &PreprocessConfig::default()).unwrap();
    assert!(!out.diagnostics.polarity_inverted);
    assert_eq!(out.mask.get(250, 128), 0, "shaded right paper must stay empty");
    assert_eq!(out.mask.get(128, 128), 0, "interior of 口 must stay empty");
    assert!(out.diagnostics.ink_ratio > 0.10 && out.diagnostics.ink_ratio < 0.45);
}

#[test]
fn removes_gridlines_and_borders_while_preserving_crossing_strokes_and_wide_yi() {
    // Case A: 160x160 frame border + 田字格 cross gridlines over 十.
    let mut img = RgbaImage::from_pixel(160, 160, Rgba([255, 255, 255, 255]));
    let black = Rgba([10, 10, 10, 255]);
    // Outer 3px border frame.
    fill_rect(&mut img, 0, 0, 160, 3, black);
    fill_rect(&mut img, 0, 157, 160, 160, black);
    fill_rect(&mut img, 0, 0, 3, 160, black);
    fill_rect(&mut img, 157, 0, 160, 160, black);
    // Internal 2px horizontal and vertical gridlines crossing off-center strokes.
    fill_rect(&mut img, 0, 80, 160, 82, black);
    fill_rect(&mut img, 80, 0, 82, 160, black);
    // Centered 十 (thicker strokes crossing both gridlines).
    fill_rect(&mut img, 34, 48, 126, 62, black);
    fill_rect(&mut img, 50, 28, 64, 132, black);

    let out = preprocess_sample(&img, &PreprocessConfig::default()).unwrap();
    assert!(out.diagnostics.gridline_pixels_removed > 800);
    // Vertical stroke at x=57 must remain unbroken across y=80..82.
    let mut min_y = 256u32;
    let mut max_y = 0u32;
    for y in 0..256 {
        for x in 0..256 {
            if out.mask.get(x, y) >= 128 {
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }
    assert!(max_y - min_y > 160, "expected full cropped 十 height, got {}", max_y - min_y);
    // Area right of vertical stroke along the old horizontal gridline must be blank.
    let mut right_mid_ink = 0usize;
    for x in 190..235 {
        for y in 140..170 {
            if out.mask.get(x, y) >= 128 {
                right_mid_ink += 1;
            }
        }
    }
    assert_eq!(right_mid_ink, 0, "expected horizontal gridline removed outside stroke");

    // Case B: tightly cropped wide single stroke 一 must NOT be mistaken for a gridline.
    let mut yi = RgbaImage::from_pixel(180, 54, Rgba([255, 255, 255, 255]));
    fill_rect(&mut yi, 10, 18, 170, 36, black);
    let yi_out = preprocess_sample(&yi, &PreprocessConfig::default()).unwrap();
    assert_eq!(yi_out.diagnostics.gridline_pixels_removed, 0);
    // 160x18 stroke scaled by 204.8/160 = 1.28 -> ~205x23 = ~4,718 px (aspect-ratio preserved).
    assert!(
        (4400..=5100).contains(&yi_out.ink_count()),
        "expected ~4718 px for aspect-preserved 一, got {}",
        yi_out.ink_count()
    );
}

#[test]
fn removes_clear_neighbor_ink_protects_detached_dots_and_flags_ambiguous_ink() {
    let black = Rgba([15, 15, 15, 255]);

    // Case A: detached dot kept + clear border neighbor bleed removed.
    let mut img = RgbaImage::from_pixel(180, 180, Rgba([255, 255, 255, 255]));
    draw_kou(&mut img, 54, 60, 72, 12, black);
    // Detached top calligraphic dot (inside image, not touching border).
    fill_rect(&mut img, 84, 34, 96, 46, black);
    // Clear neighbor residual fragment touching left border with >38 px gap.
    fill_rect(&mut img, 0, 70, 14, 120, black);

    let out = preprocess_sample(&img, &PreprocessConfig::default()).unwrap();
    assert_eq!(out.diagnostics.neighbor_components_removed, 1);
    assert!(out.diagnostics.detached_components_preserved >= 1);
    assert!(!out.diagnostics.low_confidence);
    // Left edge near y=128 in normalized canvas must be completely clean (neighbor stripped).
    let mut left_ink = 0usize;
    for y in 0..256 {
        for x in 0..30 {
            if out.mask.get(x, y) >= 128 {
                left_ink += 1;
            }
        }
    }
    assert_eq!(left_ink, 0, "expected neighbor ink removed before crop");
    // Top detached dot must survive above 口.
    let mut top_dot = 0usize;
    for y in 20..70 {
        for x in 90..170 {
            if out.mask.get(x, y) >= 128 {
                top_dot += 1;
            }
        }
    }
    assert!(top_dot > 100, "expected detached dot preserved, got {top_dot}");

    // Case B: ambiguous sliver close to core touching left border -> retain & flag low_confidence.
    let mut amb = RgbaImage::from_pixel(180, 180, Rgba([255, 255, 255, 255]));
    draw_kou(&mut amb, 40, 40, 100, 12, black);
    // Gap = 40 - 28 = 12 px (< 18 px clear threshold, >= 7.2 px ambiguous threshold).
    fill_rect(&mut amb, 0, 70, 28, 105, black);

    let amb_out = preprocess_sample(&amb, &PreprocessConfig::default()).unwrap();
    assert_eq!(amb_out.diagnostics.neighbor_components_removed, 0);
    assert!(amb_out.diagnostics.ambiguous_components_retained >= 1);
    assert!(amb_out.diagnostics.low_confidence);
}

#[test]
fn deskews_tilted_glyph_normalizes_square_padding_and_rejects_blank() {
    let mut img = RgbaImage::from_pixel(240, 180, Rgba([255, 255, 255, 255]));
    let angle = 7.0f64.to_radians();
    let (cos_a, sin_a) = (angle.cos(), angle.sin());
    // Draw a tilted 田 off-center at (105, 92).
    let cx = 105.0f64;
    let cy = 92.0f64;
    for y in 0..180u32 {
        for x in 0..240u32 {
            let dx = x as f64 - cx;
            let dy = y as f64 - cy;
            let lx = dx * cos_a + dy * sin_a;
            let ly = -dx * sin_a + dy * cos_a;
            let in_box = lx.abs() <= 40.0 && ly.abs() <= 40.0;
            let on_stroke = lx.abs() >= 31.0
                || ly.abs() >= 31.0
                || lx.abs() <= 4.5
                || ly.abs() <= 4.5;
            if in_box && on_stroke {
                img.put_pixel(x, y, Rgba([10, 10, 10, 255]));
            }
        }
    }

    let cfg = PreprocessConfig::default();
    let out = preprocess_sample(&img, &cfg).unwrap();
    assert_eq!((out.width, out.height), (256, 256));
    assert!(
        (out.diagnostics.deskew_angle_deg - 7.0).abs() <= 2.0,
        "expected deskew near +7°, got {}",
        out.diagnostics.deskew_angle_deg
    );
    // Padding ratio 0.10 => outer ~22 px margin must stay ink-free.
    for y in 0..256 {
        for x in 0..256 {
            if !(20..236).contains(&x) || !(20..236).contains(&y) {
                assert_eq!(out.mask.get(x, y), 0, "ink leaked into padding at ({x},{y})");
            }
        }
    }

    // Blank image fails cleanly.
    let blank = RgbaImage::from_pixel(100, 100, Rgba([245, 245, 245, 255]));
    assert!(matches!(
        preprocess_sample(&blank, &cfg),
        Err(ImgError::EmptyForeground)
    ));
}

#[test]
fn preprocesses_real_calligraphy_gif_and_kangxi_png_samples() {
    let root = repo_root();
    let cfg = PreprocessConfig::default();
    let samples = [
        ("tests/chinese-calligraphy-dataset-with-calligrapher/楷-多宝塔/永/161453.gif", false),
        ("tests/chinese-calligraphy-dataset-with-calligrapher/楷-多宝塔/一/158697.gif", true),
        ("tests/chinese-calligraphy-dataset-with-calligrapher/行-米芾/永/98186.gif", false),
        ("tests/kangxi-1716/sources/png/字头PNG/永.png", false),
        ("tests/kangxi-1716/sources/png/字头PNG/一.png", true),
        ("tests/kangxi-1716/sources/png/字头PNG/中.png", false),
    ];

    for (rel, is_yi) in samples {
        let path = root.join(rel);
        let out = preprocess_file(&path, &cfg).expect(rel);
        assert_eq!((out.width, out.height), (256, 256), "{rel}");
        assert!(!out.diagnostics.polarity_inverted, "{rel}");
        assert!(
            out.diagnostics.ink_ratio >= 0.04 && out.diagnostics.ink_ratio <= 0.65,
            "{rel} unexpected ink_ratio {}",
            out.diagnostics.ink_ratio
        );
        if is_yi {
            assert_eq!(out.diagnostics.gridline_pixels_removed, 0, "{rel}");
        }
    }
}
