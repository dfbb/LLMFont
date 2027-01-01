#![cfg(all(feature = "fontdiffuser", target_os = "macos", target_arch = "aarch64"))]

use std::path::Path;

use llmfont_core::{rasterize_outline, CubicContour, CubicSegment, FillRule, GrayBitmap, Point, RasterOptions, HAN_ADVANCE_WIDTH, RawOutline};
use llmfont_gen::fontdiffuser::{
    FontDiffuser, FontDiffuserSamplingConfig, FONTDIFFUSER_MODEL_ID,
};
use llmfont_pathops::CleanupConfig;
use llmfont_vec::GeometricConfig;

const CKPT_DIR: &str = "/Users/dfbb/Sites/apps/LLMFont/models/fontdiffuser/ckpt";

fn render_white_bg_glyph(ch: char) -> GrayBitmap {
    let rect = |x0: f64, y0: f64, x1: f64, y1: f64, cw: bool| -> CubicContour {
        let pts = if cw {
            [Point::new(x0, y0), Point::new(x0, y1), Point::new(x1, y1), Point::new(x1, y0)]
        } else {
            [Point::new(x0, y0), Point::new(x1, y0), Point::new(x1, y1), Point::new(x0, y1)]
        };
        CubicContour::new(vec![
            CubicSegment::from_line(pts[0], pts[1]),
            CubicSegment::from_line(pts[1], pts[2]),
            CubicSegment::from_line(pts[2], pts[3]),
            CubicSegment::from_line(pts[3], pts[0]),
        ])
    };
    let raw = RawOutline::new(
        Some(ch),
        vec![
            rect(200.0, 120.0, 800.0, 680.0, true),
            rect(320.0, 240.0, 680.0, 560.0, false),
        ],
        FillRule::NonZero,
        Some(HAN_ADVANCE_WIDTH),
    );
    let opts = RasterOptions::new(96, 96);
    let ink = rasterize_outline(&raw, &opts).unwrap();
    // Convert ink-strength (255 = ink) to white-background FontDiffuser convention (0 = ink, 255 = bg).
    GrayBitmap {
        width: 96,
        height: 96,
        pixels: ink.pixels.into_iter().map(|v| 255 - v).collect(),
    }
}

#[test]
fn fontdiffuser_loads_real_pth_and_generates_valid_canonical_glyph_on_m5_max() {
    let model = FontDiffuser::from_checkpoint_dir(Path::new(CKPT_DIR))
        .expect("load real FontDiffuser .pth checkpoints");
    let content = render_white_bg_glyph('口');
    let style = render_white_bg_glyph('口');
    let sampling = FontDiffuserSamplingConfig {
        num_inference_steps: 15,
        guidance_scale: 7.5,
        order: 2,
        seed: 42,
    };
    let glyph = model
        .generate_glyph(
            '口',
            &content,
            &style,
            &sampling,
            0,
            &GeometricConfig::default(),
            &CleanupConfig::default(),
            None,
        )
        .expect("generate valid CanonicalGlyph via FontDiffuser");
    glyph.validate().expect("valid canonical glyph");
    assert_eq!(glyph.codepoint(), '口');
    assert_eq!(glyph.advance_width(), HAN_ADVANCE_WIDTH);
    assert!(matches!(
        glyph.provenance(),
        llmfont_core::GlyphProvenance::Generated { model, refs, .. }
            if model == FONTDIFFUSER_MODEL_ID && refs.iter().any(|r| r.contains("non-commercial"))
    ));
    println!(
        "FontDiffuser generated 口: contours={} segs={}",
        glyph.contour_count(),
        glyph.segment_count()
    );
}
