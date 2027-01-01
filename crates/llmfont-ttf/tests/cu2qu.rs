use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, GlyphProvenance, Point, CANONICAL_UPEM,
};
use llmfont_ttf::{
    convert_glyph_to_quad, cubic_to_quad_contour, decode_quad_contour_to_cubic, Cu2QuConfig,
    TtfError,
};

fn quarter_circle_contour() -> CubicContour {
    let k = 0.552_284_749_8_f64;
    let r = 400.0;
    let cx = 500.0;
    let cy = 400.0;
    let p0 = Point::new(cx, cy + r);
    let p1 = Point::new(cx + r, cy);
    let p2 = Point::new(cx, cy - r);
    let p3 = Point::new(cx - r, cy);
    CubicContour::new(vec![
        CubicSegment::new(
            p0,
            Point::new(cx + r * k, cy + r),
            Point::new(cx + r, cy + r * k),
            p1,
        ),
        CubicSegment::new(
            p1,
            Point::new(cx + r, cy - r * k),
            Point::new(cx + r * k, cy - r),
            p2,
        ),
        CubicSegment::new(
            p2,
            Point::new(cx - r * k, cy - r),
            Point::new(cx - r, cy - r * k),
            p3,
        ),
        CubicSegment::new(
            p3,
            Point::new(cx - r, cy + r * k),
            Point::new(cx - r * k, cy + r),
            p0,
        ),
    ])
}

#[test]
fn cubic_to_quad_converts_circle_with_implied_midpoints_and_bounded_error() {
    let circle = quarter_circle_contour();
    let (quad, max_err) = cubic_to_quad_contour(&circle, 1.0).expect("convert circle");

    assert!(
        max_err <= 1.0 + 0.75,
        "max error exceeded cu2qu + int16 bound: {max_err}"
    );
    // Adjacent off-curve points must appear (implied on-curve midpoints!).
    let has_implied_midpoint = quad
        .points
        .windows(2)
        .any(|w| !w[0].on_curve && !w[1].on_curve);
    assert!(
        has_implied_midpoint,
        "expected implied on-curve midpoints (consecutive off-curve points), got {:?}",
        quad.points
    );

    // Every point fits in i16 and decoding round-trips within geometric bound.
    let decoded = decode_quad_contour_to_cubic(&quad.points).expect("decode quad");
    assert_eq!(decoded.len(), 1);
    assert!(decoded[0].is_closed(1e-6));
    assert!(
        (decoded[0].signed_area() - circle.signed_area()).abs() / circle.signed_area().abs() < 0.01,
        "area drift too large: orig={}, decoded={}",
        circle.signed_area(),
        decoded[0].signed_area()
    );
}

#[test]
fn cubic_to_quad_preserves_sharp_corners_and_straight_lines() {
    let square = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(100.0, 0.0), Point::new(100.0, 600.0)),
        CubicSegment::from_line(Point::new(100.0, 600.0), Point::new(700.0, 600.0)),
        CubicSegment::from_line(Point::new(700.0, 600.0), Point::new(700.0, 0.0)),
        CubicSegment::from_line(Point::new(700.0, 0.0), Point::new(100.0, 0.0)),
    ]);

    let (quad, max_err) = cubic_to_quad_contour(&square, 0.5).expect("convert square");
    assert_eq!(max_err, 0.0);
    assert_eq!(quad.points.len(), 4);
    assert!(quad.points.iter().all(|p| p.on_curve));
}

#[test]
fn cubic_to_quad_handles_tight_tolerance_and_s_curve_inflection() {
    let s_curve = CubicContour::new(vec![
        CubicSegment::new(
            Point::new(100.0, 100.0),
            Point::new(100.0, 700.0),
            Point::new(700.0, 100.0),
            Point::new(700.0, 700.0),
        ),
        CubicSegment::from_line(Point::new(700.0, 700.0), Point::new(700.0, 0.0)),
        CubicSegment::from_line(Point::new(700.0, 0.0), Point::new(100.0, 0.0)),
        CubicSegment::from_line(Point::new(100.0, 0.0), Point::new(100.0, 100.0)),
    ]);

    let (quad, max_err) = cubic_to_quad_contour(&s_curve, 0.25).expect("convert s-curve");
    assert!(
        max_err <= 1.0,
        "S-curve error after i16 rounding too large: {max_err}"
    );
    let decoded = decode_quad_contour_to_cubic(&quad.points).expect("decode s-curve");
    assert_eq!(decoded.len(), 1);
    assert!(decoded[0].is_closed(1e-6));
}

#[test]
fn convert_glyph_to_quad_rejects_out_of_range_i16_coordinates() {
    let big = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(0.0, 0.0), Point::new(0.0, 40_000.0)),
        CubicSegment::from_line(Point::new(0.0, 40_000.0), Point::new(500.0, 40_000.0)),
        CubicSegment::from_line(Point::new(500.0, 40_000.0), Point::new(500.0, 0.0)),
        CubicSegment::from_line(Point::new(500.0, 0.0), Point::new(0.0, 0.0)),
    ]);
    let glyph = CanonicalGlyph::try_new(
        '一',
        vec![big],
        CANONICAL_UPEM,
        GlyphProvenance::BrushFallback,
    )
    .expect("canonical glyph allows finite coords");

    let err = convert_glyph_to_quad(&glyph, Cu2QuConfig::default().max_error).unwrap_err();
    assert!(
        matches!(err, TtfError::CoordinateOutOfRange { .. }),
        "expected CoordinateOutOfRange, got {err:?}"
    );
}

#[test]
fn convert_glyph_to_quad_filters_collapsed_sub_4_sliver_and_rejects_large_or_sole_collapse() {
    let outer = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(100.0, 0.0), Point::new(100.0, 600.0)),
        CubicSegment::from_line(Point::new(100.0, 600.0), Point::new(700.0, 600.0)),
        CubicSegment::from_line(Point::new(700.0, 600.0), Point::new(700.0, 0.0)),
        CubicSegment::from_line(Point::new(700.0, 0.0), Point::new(100.0, 0.0)),
    ]);
    // Sub-grid CCW sliver (< 4.0 UPM^2) collapsing on i16 rounding is safely filtered when primary exists.
    let micro_hole = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(400.0, 300.0), Point::new(400.4, 300.0)),
        CubicSegment::from_line(Point::new(400.4, 300.0), Point::new(400.4, 300.4)),
        CubicSegment::from_line(Point::new(400.4, 300.4), Point::new(400.0, 300.4)),
        CubicSegment::from_line(Point::new(400.0, 300.4), Point::new(400.0, 300.0)),
    ]);
    let glyph = CanonicalGlyph::try_new(
        '口',
        vec![outer.clone(), micro_hole.clone()],
        CANONICAL_UPEM,
        GlyphProvenance::BrushFallback,
    )
    .expect("valid glyph with micro-hole");
    let qg = convert_glyph_to_quad(&glyph, 1.0).expect("sub-4 sliver filtered cleanly");
    assert_eq!(qg.contours.len(), 1);

    // Sole collapsed contour (empty primary) must still error.
    let mut sole_cw = micro_hole;
    sole_cw.reverse();
    let sole_sliver = CanonicalGlyph::try_new(
        '丶',
        vec![sole_cw],
        CANONICAL_UPEM,
        GlyphProvenance::BrushFallback,
    )
    .unwrap();
    assert!(matches!(
        convert_glyph_to_quad(&sole_sliver, 1.0).unwrap_err(),
        TtfError::Cu2Qu(_)
    ));

    // A >= 1.0 UPM bbox CCW counter (diagonal strip of thickness ~0.4 UPM, bbox 10.4 x 10.4,
    // area 8.0 >= 4.0) that collapses to collinear i16 points MUST still return Cu2Qu error.
    let large_diag_counter = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(300.0, 100.0), Point::new(300.4, 99.6)),
        CubicSegment::from_line(Point::new(300.4, 99.6), Point::new(310.4, 109.6)),
        CubicSegment::from_line(Point::new(310.4, 109.6), Point::new(310.0, 110.0)),
        CubicSegment::from_line(Point::new(310.0, 110.0), Point::new(300.0, 100.0)),
    ]);
    assert!(large_diag_counter.signed_area() >= 4.0);
    let large_bb = large_diag_counter.bbox().unwrap();
    assert!(large_bb.width() >= 1.0 && large_bb.height() >= 1.0);
    let large_collapse = CanonicalGlyph::try_new(
        '三',
        vec![outer, large_diag_counter],
        CANONICAL_UPEM,
        GlyphProvenance::BrushFallback,
    )
    .unwrap();
    assert!(matches!(
        convert_glyph_to_quad(&large_collapse, 1.0).unwrap_err(),
        TtfError::Cu2Qu(_)
    ));
}

#[test]
fn convert_glyph_to_quad_resolves_quantization_micro_self_intersection() {
    use llmfont_pathops::try_find_self_intersections;

    // Strictly non-intersecting in f64 (0.19 UPM gap at t=0.5), yet rounds to a crossing in i16:
    // bottom edge y=100.51 rounds to y=101, while rounded quad bows to y=100.5.
    let pinched = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(100.0, 100.51), Point::new(100.0, 140.0)),
        CubicSegment::new(
            Point::new(100.0, 140.0),
            Point::new(166.67, 87.6),
            Point::new(233.33, 87.6),
            Point::new(300.0, 140.0),
        ),
        CubicSegment::from_line(Point::new(300.0, 140.0), Point::new(300.0, 100.51)),
        CubicSegment::from_line(Point::new(300.0, 100.51), Point::new(100.0, 100.51)),
    ]);
    assert!(
        try_find_self_intersections(std::slice::from_ref(&pinched))
            .unwrap()
            .is_empty(),
        "input f64 contour must be intersection-free"
    );

    let glyph = CanonicalGlyph::try_new(
        '上',
        vec![pinched],
        CANONICAL_UPEM,
        GlyphProvenance::BrushFallback,
    )
    .unwrap();
    let qg = convert_glyph_to_quad(&glyph, 1.0).expect("quantized micro-intersection repaired");
    let mut decoded = Vec::new();
    for qc in &qg.contours {
        decoded.extend(decode_quad_contour_to_cubic(&qc.points).unwrap());
    }
    assert!(!decoded.is_empty());
    let hits = try_find_self_intersections(&decoded).unwrap();
    assert!(
        hits.is_empty(),
        "output QuadGlyph must have zero self-intersections, got {hits:?}"
    );
}

#[test]
fn cubic_to_quad_treats_sub_quarter_upm_bow_as_line() {
    let almost_line = CubicContour::new(vec![
        CubicSegment::new(
            Point::new(100.0, 0.0),
            Point::new(100.15, 200.0),
            Point::new(100.15, 400.0),
            Point::new(100.0, 600.0),
        ),
        CubicSegment::from_line(Point::new(100.0, 600.0), Point::new(500.0, 600.0)),
        CubicSegment::from_line(Point::new(500.0, 600.0), Point::new(500.0, 0.0)),
        CubicSegment::from_line(Point::new(500.0, 0.0), Point::new(100.0, 0.0)),
    ]);
    let (quad, _err) = cubic_to_quad_contour(&almost_line, 1.0).expect("converts");
    assert_eq!(quad.points.len(), 4, "sub-0.25 UPM bow should become straight line: {quad:?}");
    assert!(quad.points.iter().all(|p| p.on_curve));
}

#[test]
fn cu2qu_repair_preserves_curved_contours_and_bounds_error_on_pinched_multi_contour_glyph() {
    use llmfont_pathops::try_find_self_intersections;

    // Combine a smooth curved contour (must NOT be flattened to a polyline during repair)
    // with a pinched contour whose i16 rounding induces a micro-self-intersection (U+56CA pattern).
    let smooth_circle = quarter_circle_contour();
    let pinched = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(100.0, 100.51), Point::new(100.0, 140.0)),
        CubicSegment::new(
            Point::new(100.0, 140.0),
            Point::new(166.67, 87.6),
            Point::new(233.33, 87.6),
            Point::new(300.0, 140.0),
        ),
        CubicSegment::from_line(Point::new(300.0, 140.0), Point::new(300.0, 100.51)),
        CubicSegment::from_line(Point::new(300.0, 100.51), Point::new(100.0, 100.51)),
    ]);
    // Shift circle right so it is strictly disjoint from `pinched`.
    let shifted_circle = CubicContour::new(
        smooth_circle
            .segments
            .iter()
            .map(|s| {
                let d = Point::new(300.0, 0.0);
                CubicSegment::new(
                    Point::new(s.p0.x + d.x, s.p0.y + d.y),
                    Point::new(s.p1.x + d.x, s.p1.y + d.y),
                    Point::new(s.p2.x + d.x, s.p2.y + d.y),
                    Point::new(s.p3.x + d.x, s.p3.y + d.y),
                )
            })
            .collect(),
    );
    // Shift circle bbox is [400..1200, 0..800]; pinched is [100..300, 100.51..140].
    let mut cw_circle = shifted_circle;
    if cw_circle.signed_area() > 0.0 {
        cw_circle.reverse();
    }

    let glyph = CanonicalGlyph::try_new(
        '囊',
        vec![cw_circle, pinched],
        CANONICAL_UPEM,
        GlyphProvenance::BrushFallback,
    )
    .unwrap();
    let qg = convert_glyph_to_quad(&glyph, 1.0).expect("U+56CA-like glyph repairs cleanly");

    // The unrelated curved contour must retain off-curve quadratic control points.
    assert!(
        qg.contours.iter().any(|c| c.points.iter().any(|p| !p.on_curve)),
        "repair must not flatten the entire glyph into straight polylines"
    );
    assert!(
        qg.max_error <= 2.5,
        "repair error {} must stay within readback bound 2.5",
        qg.max_error
    );

    let mut decoded = Vec::new();
    for qc in &qg.contours {
        decoded.extend(decode_quad_contour_to_cubic(&qc.points).unwrap());
    }
    assert!(try_find_self_intersections(&decoded).unwrap().is_empty());
}

#[test]
fn greedy_multi_point_nudge_resolves_concurrent_quantization_self_intersections() {
    use llmfont_pathops::try_find_self_intersections;

    let make_pinched = |dx: f64| {
        CubicContour::new(vec![
            CubicSegment::from_line(Point::new(100.0 + dx, 100.51), Point::new(100.0 + dx, 140.0)),
            CubicSegment::new(
                Point::new(100.0 + dx, 140.0),
                Point::new(166.67 + dx, 87.6),
                Point::new(233.33 + dx, 87.6),
                Point::new(300.0 + dx, 140.0),
            ),
            CubicSegment::from_line(Point::new(300.0 + dx, 140.0), Point::new(300.0 + dx, 100.51)),
            CubicSegment::from_line(Point::new(300.0 + dx, 100.51), Point::new(100.0 + dx, 100.51)),
        ])
    };
    let c0 = make_pinched(0.0);
    let c1 = make_pinched(400.0);
    assert!(try_find_self_intersections(&[c0.clone(), c1.clone()]).unwrap().is_empty());

    // Two disjoint pinched contours produce 4 simultaneous i16 quantization crossings;
    // greedy iterative nudging resolves both sites while keeping both contours intact.
    let glyph = CanonicalGlyph::try_new(
        '呼',
        vec![c0, c1],
        CANONICAL_UPEM,
        GlyphProvenance::BrushFallback,
    )
    .unwrap();
    let qg = convert_glyph_to_quad(&glyph, 1.0).expect("multi-site crossings repaired");
    assert_eq!(qg.contours.len(), 2, "must preserve both contours without splitting");
    assert!(qg.max_error <= 2.5, "error {} exceeded readback bound", qg.max_error);
    let mut decoded = Vec::new();
    for qc in &qg.contours {
        decoded.extend(decode_quad_contour_to_cubic(&qc.points).unwrap());
    }
    assert!(try_find_self_intersections(&decoded).unwrap().is_empty());
}

#[test]
fn cubic_to_quad_reports_provable_error_bound_and_fails_when_unachievable() {
    use kurbo::ParamCurve;

    let steep = CubicContour::new(vec![
        CubicSegment::new(
            Point::new(0.0, 0.0),
            Point::new(0.0, 800.0),
            Point::new(10.0, -800.0),
            Point::new(10.0, 0.0),
        ),
        CubicSegment::from_line(Point::new(10.0, 0.0), Point::new(10.0, -100.0)),
        CubicSegment::from_line(Point::new(10.0, -100.0), Point::new(0.0, -100.0)),
        CubicSegment::from_line(Point::new(0.0, -100.0), Point::new(0.0, 0.0)),
    ]);

    let (quad, reported_err) = cubic_to_quad_contour(&steep, 1.0).expect("steep converts");
    let decoded = decode_quad_contour_to_cubic(&quad.points).expect("decode steep");
    let orig_curves: Vec<_> = steep.segments.iter().map(|s| s.to_kurbo()).collect();
    let dec_curves: Vec<_> = decoded[0].segments.iter().map(|s| s.to_kurbo()).collect();
    let mut dense_err = 0.0_f64;
    for c in &orig_curves {
        for s in 0..=256 {
            let p = c.eval(s as f64 / 256.0);
            let mut best = f64::INFINITY;
            for d in &dec_curves {
                for k in 0..=128 {
                    best = best.min(d.eval(k as f64 / 128.0).distance(p));
                }
            }
            dense_err = dense_err.max(best);
        }
    }
    assert!(
        reported_err + 1e-6 >= dense_err,
        "reported cu2qu error {reported_err:.4} underestimated dense error {dense_err:.4}"
    );

    // Impossibly tight tolerance with extreme control span cannot be satisfied at MAX_SPLIT_DEPTH.
    let err = cubic_to_quad_contour(&steep, 1e-12).unwrap_err();
    assert!(
        matches!(err, TtfError::Cu2Qu(_)),
        "unachievable max_error must fail explicitly, got {err:?}"
    );
}
