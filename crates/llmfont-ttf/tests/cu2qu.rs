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
fn convert_glyph_to_quad_rejects_collapsed_micro_hole_instead_of_dropping_it() {
    let outer = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(100.0, 0.0), Point::new(100.0, 600.0)),
        CubicSegment::from_line(Point::new(100.0, 600.0), Point::new(700.0, 600.0)),
        CubicSegment::from_line(Point::new(700.0, 600.0), Point::new(700.0, 0.0)),
        CubicSegment::from_line(Point::new(700.0, 0.0), Point::new(100.0, 0.0)),
    ]);
    // Valid CCW inner counter (< 1 sq UPM) that collapses to a single i16 point on rounding.
    let micro_hole = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(400.0, 300.0), Point::new(400.4, 300.0)),
        CubicSegment::from_line(Point::new(400.4, 300.0), Point::new(400.4, 300.4)),
        CubicSegment::from_line(Point::new(400.4, 300.4), Point::new(400.0, 300.4)),
        CubicSegment::from_line(Point::new(400.0, 300.4), Point::new(400.0, 300.0)),
    ]);
    let glyph = CanonicalGlyph::try_new(
        '口',
        vec![outer, micro_hole],
        CANONICAL_UPEM,
        GlyphProvenance::BrushFallback,
    )
    .expect("valid glyph with micro-hole");

    let err = convert_glyph_to_quad(&glyph, 1.0).unwrap_err();
    assert!(
        matches!(err, TtfError::Cu2Qu(_)),
        "collapsed micro-hole must return Cu2Qu error, got {err:?}"
    );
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
