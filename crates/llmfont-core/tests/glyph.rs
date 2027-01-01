use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, FillRule, GlyphProvenance, Point, RawOutline,
    CANONICAL_ASCENDER, CANONICAL_DESCENDER, CANONICAL_UPEM, HAN_ADVANCE_WIDTH,
};

fn line_seg(x0: f64, y0: f64, x1: f64, y1: f64) -> CubicSegment {
    CubicSegment::from_line(Point::new(x0, y0), Point::new(x1, y1))
}

fn rect_cw(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> CubicContour {
    // Y-up clockwise: bottom-left -> top-left -> top-right -> bottom-right -> bottom-left.
    CubicContour::new(vec![
        line_seg(min_x, min_y, min_x, max_y),
        line_seg(min_x, max_y, max_x, max_y),
        line_seg(max_x, max_y, max_x, min_y),
        line_seg(max_x, min_y, min_x, min_y),
    ])
}

fn rect_ccw(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> CubicContour {
    // Y-up counter-clockwise: bottom-left -> bottom-right -> top-right -> top-left -> bottom-left.
    CubicContour::new(vec![
        line_seg(min_x, min_y, max_x, min_y),
        line_seg(max_x, min_y, max_x, max_y),
        line_seg(max_x, max_y, min_x, max_y),
        line_seg(min_x, max_y, min_x, min_y),
    ])
}

#[test]
fn canonical_glyph_enforces_cw_outer_ccw_inner_and_nested_island_winding() {
    let outer = rect_cw(100.0, 0.0, 900.0, 800.0);
    let hole = rect_ccw(250.0, 150.0, 750.0, 650.0);
    let island = rect_cw(400.0, 300.0, 600.0, 500.0);

    assert_eq!(outer.signed_area(), -640_000.0);
    assert_eq!(hole.signed_area(), 250_000.0);
    assert_eq!(island.signed_area(), -40_000.0);

    let g = CanonicalGlyph::try_new(
        '回',
        vec![outer.clone(), hole.clone(), island.clone()],
        HAN_ADVANCE_WIDTH,
        GlyphProvenance::SampleGlyph {
            source_id: "kangxi-001".into(),
            rank: 0,
        },
    )
    .expect("valid CW outer + CCW hole + CW island");
    assert_eq!(g.metrics().upem, CANONICAL_UPEM);
    assert_eq!(g.metrics().ascender, CANONICAL_ASCENDER);
    assert_eq!(g.metrics().descender, CANONICAL_DESCENDER);
    assert_eq!(g.fill_rule(), FillRule::NonZero);
    assert_eq!(g.contour_count(), 3);
    assert_eq!(g.segment_count(), 12);

    // Reversed outer (CCW) fails.
    assert!(CanonicalGlyph::try_new(
        '回',
        vec![rect_ccw(100.0, 0.0, 900.0, 800.0)],
        HAN_ADVANCE_WIDTH,
        GlyphProvenance::BrushFallback,
    )
    .is_err());

    // Inner hole with CW winding fails.
    assert!(CanonicalGlyph::try_new(
        '回',
        vec![outer.clone(), rect_cw(250.0, 150.0, 750.0, 650.0)],
        HAN_ADVANCE_WIDTH,
        GlyphProvenance::BrushFallback,
    )
    .is_err());

    // Both reversed (CCW outer + CW hole) fails.
    assert!(CanonicalGlyph::try_new(
        '回',
        vec![
            rect_ccw(100.0, 0.0, 900.0, 800.0),
            rect_cw(250.0, 150.0, 750.0, 650.0),
        ],
        HAN_ADVANCE_WIDTH,
        GlyphProvenance::BrushFallback,
    )
    .is_err());

    // Nested island with CCW winding fails.
    assert!(CanonicalGlyph::try_new(
        '回',
        vec![outer, hole, rect_ccw(400.0, 300.0, 600.0, 500.0)],
        HAN_ADVANCE_WIDTH,
        GlyphProvenance::BrushFallback,
    )
    .is_err());
}

#[test]
fn canonical_glyph_enforces_closure_finiteness_and_non_degeneracy() {
    // Open contour.
    let open = CubicContour::new(vec![
        line_seg(0.0, 0.0, 0.0, 500.0),
        line_seg(0.0, 500.0, 500.0, 500.0),
    ]);
    assert!(!open.is_closed(1e-3));
    assert!(CanonicalGlyph::try_new(
        '永',
        vec![open.clone()],
        HAN_ADVANCE_WIDTH,
        GlyphProvenance::BrushFallback,
    )
    .is_err());

    // RawOutline accepts pre-cleanup open / CCW contours without failing.
    let raw = RawOutline::new(Some('永'), vec![open, rect_ccw(0.0, 0.0, 100.0, 100.0)], FillRule::EvenOdd, None);
    assert_eq!(raw.contours.len(), 2);
    assert!(raw.is_finite());

    // Non-finite coordinate rejected.
    let nan_contour = CubicContour::new(vec![
        line_seg(0.0, 0.0, 0.0, f64::NAN),
        line_seg(0.0, f64::NAN, 100.0, 0.0),
        line_seg(100.0, 0.0, 0.0, 0.0),
    ]);
    assert!(CanonicalGlyph::try_new(
        '永',
        vec![nan_contour],
        HAN_ADVANCE_WIDTH,
        GlyphProvenance::BrushFallback,
    )
    .is_err());

    // Infinite coordinate rejected.
    let inf_contour = rect_cw(0.0, 0.0, f64::INFINITY, 100.0);
    assert!(CanonicalGlyph::try_new(
        '永',
        vec![inf_contour],
        HAN_ADVANCE_WIDTH,
        GlyphProvenance::BrushFallback,
    )
    .is_err());

    // Degenerate zero-area contour rejected.
    let line_back_forth = CubicContour::new(vec![
        line_seg(100.0, 100.0, 500.0, 100.0),
        line_seg(500.0, 100.0, 100.0, 100.0),
    ]);
    assert!(CanonicalGlyph::try_new(
        '永',
        vec![line_back_forth],
        HAN_ADVANCE_WIDTH,
        GlyphProvenance::BrushFallback,
    )
    .is_err());
}

#[test]
fn canonical_glyph_enforces_han_rules_and_space_fallback_rules() {
    // Han requires advance_width == 1000 and non-empty contours.
    assert!(CanonicalGlyph::try_new(
        '永',
        vec![rect_cw(100.0, 0.0, 900.0, 800.0)],
        600.0,
        GlyphProvenance::BrushFallback,
    )
    .is_err());
    assert!(CanonicalGlyph::try_new(
        '永',
        vec![],
        HAN_ADVANCE_WIDTH,
        GlyphProvenance::BrushFallback,
    )
    .is_err());

    // Space Fallback Symbols permit empty contours with positive advance width.
    let ascii_space = CanonicalGlyph::try_new(
        ' ',
        vec![],
        280.0,
        GlyphProvenance::NotoFallback,
    )
    .expect("ASCII space allowed empty");
    assert_eq!(ascii_space.advance_width(), 280.0);
    assert!(ascii_space.contours().is_empty());

    let cjk_space = CanonicalGlyph::try_new(
        '\u{3000}',
        vec![],
        1000.0,
        GlyphProvenance::NotoFallback,
    )
    .expect("ideographic space allowed empty");
    assert_eq!(cjk_space.advance_width(), 1000.0);

    // Zero or negative advance width rejected.
    assert!(CanonicalGlyph::try_new(' ', vec![], 0.0, GlyphProvenance::NotoFallback).is_err());
    assert!(CanonicalGlyph::try_new(' ', vec![], -10.0, GlyphProvenance::NotoFallback).is_err());

    // Non-space Fallback Symbol cannot be empty.
    assert!(CanonicalGlyph::try_new('A', vec![], 600.0, GlyphProvenance::NotoFallback).is_err());

    // Non-space Fallback Symbol with valid outline and custom Noto advance width succeeds.
    let letter_a = CanonicalGlyph::try_new(
        'A',
        vec![rect_cw(50.0, 0.0, 550.0, 720.0)],
        600.0,
        GlyphProvenance::NotoFallback,
    )
    .expect("valid Fallback Symbol");
    assert_eq!(letter_a.advance_width(), 600.0);
}

#[test]
fn canonical_glyph_serde_round_trips_all_five_provenance_variants() {
    let variants = vec![
        GlyphProvenance::SampleGlyph {
            source_id: "src-042".into(),
            rank: 1,
        },
        GlyphProvenance::Generated {
            model: "FlowVecFont-REF/XL".into(),
            refs: vec!["永".into(), "东".into(), "水".into(), "木".into()],
            repair_round: 2,
        },
        GlyphProvenance::ComponentAssembled {
            parts: vec!["u6728-g".into(), "u6728-g".into()],
        },
        GlyphProvenance::BrushFallback,
        GlyphProvenance::NotoFallback,
    ];

    for prov in variants {
        let codepoint = match &prov {
            GlyphProvenance::NotoFallback => 'A',
            _ => '林',
        };
        let adv = if codepoint == 'A' { 620.5 } else { HAN_ADVANCE_WIDTH };
        let glyph = CanonicalGlyph::try_new(
            codepoint,
            vec![CubicContour::new(vec![
                CubicSegment::new(
                    Point::new(120.25, -40.5),
                    Point::new(110.125, 220.0),
                    Point::new(115.75, 510.25),
                    Point::new(140.0, 780.75),
                ),
                line_seg(140.0, 780.75, 860.0, 780.75),
                line_seg(860.0, 780.75, 860.0, -40.5),
                line_seg(860.0, -40.5, 120.25, -40.5),
            ])],
            adv,
            prov,
        )
        .expect("construct glyph");

        let json = serde_json::to_string(&glyph).expect("serialize");
        let restored: CanonicalGlyph = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored, glyph);
    }

    // Tampered JSON violating Han advance_width must fail deserialization.
    let valid = CanonicalGlyph::try_new(
        '林',
        vec![rect_cw(100.0, 0.0, 900.0, 800.0)],
        HAN_ADVANCE_WIDTH,
        GlyphProvenance::BrushFallback,
    )
    .unwrap();
    let bad_json = serde_json::to_string(&valid)
        .unwrap()
        .replace("1000.0", "500.0");
    assert!(serde_json::from_str::<CanonicalGlyph>(&bad_json).is_err());
}

#[test]
fn cubic_contour_bbox_and_bez_path_round_trip() {
    let contour = rect_cw(100.0, -20.0, 850.0, 760.0);
    let bbox = contour.bbox().expect("non-empty bbox");
    assert_eq!(bbox.min_x, 100.0);
    assert_eq!(bbox.min_y, -20.0);
    assert_eq!(bbox.max_x, 850.0);
    assert_eq!(bbox.max_y, 760.0);

    let bez = contour.to_bez_path();
    let roundtrip = CubicContour::from_bez_path(&bez).expect("from_bez_path");
    assert_eq!(roundtrip.len(), 1);
    assert_eq!(roundtrip[0].signed_area(), contour.signed_area());
}
