use std::path::PathBuf;

use llmfont_core::{
    parse_svg, rasterize_contours, rasterize_glyph, rasterize_outline, BBox, CanonicalGlyph,
    CubicContour, CubicSegment, FillRule, GlyphProvenance, KangxiSvgIndex, Point, RasterOptions,
    RawOutline, HAN_ADVANCE_WIDTH,
};

fn rect_cw(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> CubicContour {
    let seg = |x0, y0, x1, y1| CubicSegment::from_line(Point::new(x0, y0), Point::new(x1, y1));
    CubicContour::new(vec![
        seg(min_x, min_y, min_x, max_y),
        seg(min_x, max_y, max_x, max_y),
        seg(max_x, max_y, max_x, min_y),
        seg(max_x, min_y, min_x, min_y),
    ])
}

fn rect_ccw(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> CubicContour {
    let seg = |x0, y0, x1, y1| CubicSegment::from_line(Point::new(x0, y0), Point::new(x1, y1));
    CubicContour::new(vec![
        seg(min_x, min_y, max_x, min_y),
        seg(max_x, min_y, max_x, max_y),
        seg(max_x, max_y, min_x, max_y),
        seg(min_x, max_y, min_x, min_y),
    ])
}

#[test]
fn rasterizer_preserves_em_box_y_up_orientation_and_area() {
    let opts = RasterOptions::new(100, 100);
    // Top bar: y_upm in [680, 880] -> top 20% of image (rows 0..20).
    let top_bar = RawOutline::new(
        None,
        vec![rect_cw(0.0, 680.0, 1000.0, 880.0)],
        FillRule::NonZero,
        None,
    );
    let bmp_top = rasterize_outline(&top_bar, &opts).expect("rasterize top bar");
    assert_eq!(bmp_top.get(50, 10), 255);
    assert_eq!(bmp_top.get(50, 90), 0);
    assert_eq!(bmp_top.ink_count(128), 2_000);

    // Bottom bar: y_upm in [-120, 80] -> bottom 20% of image (rows 80..100).
    let bot_bar = RawOutline::new(
        None,
        vec![rect_cw(0.0, -120.0, 1000.0, 80.0)],
        FillRule::NonZero,
        None,
    );
    let bmp_bot = rasterize_outline(&bot_bar, &opts).expect("rasterize bottom bar");
    assert_eq!(bmp_bot.get(50, 10), 0);
    assert_eq!(bmp_bot.get(50, 90), 255);
    assert_eq!(bmp_bot.ink_count(128), 2_000);

    // Empty outline yields zero ink.
    let empty = RawOutline::new(Some(' '), vec![], FillRule::NonZero, Some(280.0));
    let bmp_empty = rasterize_outline(&empty, &opts).expect("rasterize empty");
    assert_eq!(bmp_empty.ink_count(1), 0);
}

#[test]
fn rasterizer_distinguishes_nonzero_and_evenodd_for_same_winding_nested_contours() {
    let outer = rect_cw(100.0, -20.0, 900.0, 780.0);
    let inner_same_cw = rect_cw(300.0, 180.0, 700.0, 580.0);
    let opts = RasterOptions::new(100, 100);

    let nz = rasterize_contours(&[outer.clone(), inner_same_cw.clone()], FillRule::NonZero, &opts)
        .expect("nonzero raster");
    let eo = rasterize_contours(&[outer, inner_same_cw], FillRule::EvenOdd, &opts)
        .expect("evenodd raster");

    // Border region is filled in both.
    assert_eq!(nz.get(20, 50), 255);
    assert_eq!(eo.get(20, 50), 255);
    // Center is filled under NonZero (winding=2) and hollow under EvenOdd (winding=2 % 2 == 0).
    assert_eq!(nz.get(50, 50), 255);
    assert_eq!(eo.get(50, 50), 0);
    assert!(nz.iou(&eo, 128).unwrap() < 0.8);
}

#[test]
fn rasterizer_is_deterministic_and_iou_matches_canonical_round_trip() {
    let glyph = CanonicalGlyph::try_new(
        '口',
        vec![
            rect_cw(150.0, 30.0, 850.0, 730.0),
            rect_ccw(300.0, 180.0, 700.0, 580.0),
        ],
        HAN_ADVANCE_WIDTH,
        GlyphProvenance::SampleGlyph {
            source_id: "fixture".into(),
            rank: 0,
        },
    )
    .expect("canonical donut");
    let json = serde_json::to_string(&glyph).unwrap();
    let restored: CanonicalGlyph = serde_json::from_str(&json).unwrap();

    let mut opts = RasterOptions::new(128, 128);
    opts.supersample = 4;

    let bmp1 = rasterize_glyph(&glyph, &opts).expect("first render");
    let bmp2 = rasterize_glyph(&restored, &opts).expect("second render");
    assert_eq!(bmp1.pixels, bmp2.pixels);
    assert_eq!(bmp1.iou(&bmp2, 128).unwrap(), 1.0);
    // Center counter hole must remain clear.
    assert_eq!(bmp1.get(64, 64), 0);

    // Real SVG with holes (u02E9D.svg) if present locally.
    let dataset_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/kangxi-1716");
    if dataset_root.join("font-config.json").exists() {
        let index = KangxiSvgIndex::from_dataset_root(&dataset_root).unwrap();
        let outline = index.load_svg('\u{2E9D}').unwrap();
        let a = rasterize_outline(&outline, &opts).unwrap();
        let b = rasterize_outline(&outline, &opts).unwrap();
        assert_eq!(a.pixels, b.pixels);
        assert!(a.ink_count(128) > 1_000);
        // Upper-right counter hole inside ⺝ (around SVG x=550, y=280 -> ~px 70, py 36).
        assert_eq!(a.get(70, 36), 0);
    }

    // SVG compound EvenOdd path vs NonZero donut matches IoU == 1.0.
    let svg = r#"<svg viewBox="0 0 1000 1000" fill-rule="evenodd"><path d="M150 150 L850 150 L850 850 L150 850 Z M300 300 L700 300 L700 700 L300 700 Z"/></svg>"#;
    let from_svg = parse_svg(svg, Some('口')).unwrap();
    let svg_bmp = rasterize_outline(&from_svg, &opts).unwrap();
    assert_eq!(bmp1.iou(&svg_bmp, 128).unwrap(), 1.0);
}

#[test]
fn rasterizer_rejects_invalid_options_and_mismatched_iou_dimensions() {
    let empty = RawOutline::new(None, vec![], FillRule::NonZero, None);
    let mut bad = RasterOptions::new(0, 64);
    assert!(rasterize_outline(&empty, &bad).is_err());

    bad = RasterOptions::new(64, 64);
    bad.supersample = 0;
    assert!(rasterize_outline(&empty, &bad).is_err());

    bad = RasterOptions::new(64, 64);
    bad.view_box = BBox::new(0.0, 0.0, 0.0, 100.0);
    assert!(rasterize_outline(&empty, &bad).is_err());

    let a = rasterize_outline(&empty, &RasterOptions::new(16, 16)).unwrap();
    let b = rasterize_outline(&empty, &RasterOptions::new(32, 32)).unwrap();
    assert!(a.iou(&b, 128).is_err());
}
