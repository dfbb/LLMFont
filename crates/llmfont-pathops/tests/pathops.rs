use llmfont_core::{
    CubicContour, CubicSegment, FillRule, GlyphProvenance, Point, RawOutline, Winding,
};
use llmfont_pathops::{
    audit_contour_geometry, boolean_union, cleanup_outline, cleanup_outline_with_report,
    find_self_intersections, insert_extrema, missing_extrema_count, normalize_winding,
    refit_contours, CleanupConfig, ContourGeometryReport, MetricsPolicy, PathOpsError,
};

fn rect_cw(x0: f64, y0: f64, x1: f64, y1: f64) -> CubicContour {
    CubicContour::new(vec![
        CubicSegment::from_line(Point::new(x0, y0), Point::new(x0, y1)),
        CubicSegment::from_line(Point::new(x0, y1), Point::new(x1, y1)),
        CubicSegment::from_line(Point::new(x1, y1), Point::new(x1, y0)),
        CubicSegment::from_line(Point::new(x1, y0), Point::new(x0, y0)),
    ])
}

fn circle_ccw(cx: f64, cy: f64, r: f64) -> CubicContour {
    let k = 0.552_284_749_830_793_6 * r;
    CubicContour::new(vec![
        CubicSegment::new(
            Point::new(cx + r, cy),
            Point::new(cx + r, cy + k),
            Point::new(cx + k, cy + r),
            Point::new(cx, cy + r),
        ),
        CubicSegment::new(
            Point::new(cx, cy + r),
            Point::new(cx - k, cy + r),
            Point::new(cx - r, cy + k),
            Point::new(cx - r, cy),
        ),
        CubicSegment::new(
            Point::new(cx - r, cy),
            Point::new(cx - r, cy - k),
            Point::new(cx - k, cy - r),
            Point::new(cx, cy - r),
        ),
        CubicSegment::new(
            Point::new(cx, cy - r),
            Point::new(cx + k, cy - r),
            Point::new(cx + r, cy - k),
            Point::new(cx + r, cy),
        ),
    ])
}

fn rotated_ellipse_ccw(cx: f64, cy: f64, rx: f64, ry: f64, angle: f64) -> CubicContour {
    let (s, c) = angle.sin_cos();
    let rot = |p: Point| {
        let dx = (p.x - cx) * (rx / ry);
        let dy = p.y - cy;
        Point::new(cx + dx * c - dy * s, cy + dx * s + dy * c)
    };
    let base = circle_ccw(cx, cy, ry);
    CubicContour::new(
        base.segments
            .into_iter()
            .map(|seg| CubicSegment::new(rot(seg.p0), rot(seg.p1), rot(seg.p2), rot(seg.p3)))
            .collect(),
    )
}

fn han_provenance() -> GlyphProvenance {
    GlyphProvenance::BrushFallback
}

#[test]
fn rejects_invalid_inputs_with_structured_errors() {
    let cfg = CleanupConfig::default();

    // Non-finite coordinate.
    let mut bad_coord = rect_cw(0.0, 0.0, 100.0, 100.0);
    bad_coord.segments[0].p1.x = f64::NAN;
    let raw = RawOutline::new(Some('一'), vec![bad_coord], FillRule::NonZero, Some(1000.0));
    assert!(matches!(
        cleanup_outline(&raw, han_provenance(), MetricsPolicy::HanCentered1000, &cfg),
        Err(PathOpsError::NonFinite {
            contour_index: 0,
            ..
        })
    ));

    // Missing codepoint.
    let raw = RawOutline::new(
        None,
        vec![rect_cw(0.0, 0.0, 100.0, 100.0)],
        FillRule::NonZero,
        Some(1000.0),
    );
    assert!(matches!(
        cleanup_outline(&raw, han_provenance(), MetricsPolicy::HanCentered1000, &cfg),
        Err(PathOpsError::MissingCodepoint)
    ));

    // Empty outline.
    let raw = RawOutline::new(Some('一'), vec![], FillRule::NonZero, Some(1000.0));
    assert!(matches!(
        cleanup_outline(&raw, han_provenance(), MetricsPolicy::HanCentered1000, &cfg),
        Err(PathOpsError::EmptyOutline)
    ));

    // Invalid MetricsPolicy.
    let raw = RawOutline::new(
        Some('一'),
        vec![rect_cw(0.0, 0.0, 100.0, 100.0)],
        FillRule::NonZero,
        Some(1000.0),
    );
    assert!(matches!(
        cleanup_outline(
            &raw,
            han_provenance(),
            MetricsPolicy::PreserveMetrics {
                advance_width: -5.0
            },
            &cfg
        ),
        Err(PathOpsError::InvalidMetrics(_))
    ));
    assert!(matches!(
        cleanup_outline(
            &raw,
            han_provenance(),
            MetricsPolicy::PreserveMetrics {
                advance_width: f64::NAN
            },
            &cfg
        ),
        Err(PathOpsError::InvalidMetrics(_))
    ));

    // Invalid CleanupConfig.
    let bad_cfg = CleanupConfig {
        refit_tolerance: -1.0,
        ..cfg
    };
    assert!(matches!(
        cleanup_outline(
            &raw,
            han_provenance(),
            MetricsPolicy::HanCentered1000,
            &bad_cfg
        ),
        Err(PathOpsError::InvalidConfig(_))
    ));
}

#[test]
fn extrema_winding_and_metrics_policies_work_on_simple_curve() {
    let ellipse = rotated_ellipse_ccw(220.0, 310.0, 140.0, 80.0, 0.7);
    assert!(missing_extrema_count(std::slice::from_ref(&ellipse), 1e-4) >= 4);

    let split = insert_extrema(std::slice::from_ref(&ellipse));
    assert_eq!(missing_extrema_count(&split, 1e-4), 0);

    let wound = normalize_winding(&split).unwrap();
    assert_eq!(wound[0].winding(), Some(Winding::Clockwise));

    let cfg = CleanupConfig {
        enable_refit: false,
        ..CleanupConfig::default()
    };
    let orig_bbox = ellipse.bbox().unwrap();

    // HanCentered1000 centers X on 500.0 while preserving Y and setting advance_width = 1000.0.
    let raw_han = RawOutline::new(Some('口'), vec![ellipse.clone()], FillRule::NonZero, None);
    let glyph = cleanup_outline(
        &raw_han,
        han_provenance(),
        MetricsPolicy::HanCentered1000,
        &cfg,
    )
    .unwrap();
    assert_eq!(glyph.advance_width(), 1000.0);
    assert_eq!(glyph.contours()[0].winding(), Some(Winding::Clockwise));
    assert_eq!(missing_extrema_count(glyph.contours(), 1e-4), 0);
    let han_bbox = glyph.bbox().unwrap();
    assert!(((han_bbox.min_x + han_bbox.max_x) * 0.5 - 500.0).abs() < 1e-2);
    assert!((han_bbox.min_y - orig_bbox.min_y).abs() < 1e-2);
    assert!((han_bbox.max_y - orig_bbox.max_y).abs() < 1e-2);

    // PreserveMetrics keeps coordinates untouched (e.g. KAGE 200x200 subcomponent / Fallback Symbol).
    let raw_sub = RawOutline::new(Some('A'), vec![ellipse], FillRule::NonZero, Some(200.0));
    let sub = cleanup_outline(
        &raw_sub,
        GlyphProvenance::NotoFallback,
        MetricsPolicy::PreserveMetrics {
            advance_width: 200.0,
        },
        &cfg,
    )
    .unwrap();
    assert_eq!(sub.advance_width(), 200.0);
    let sub_bbox = sub.bbox().unwrap();
    assert!((sub_bbox.min_x - orig_bbox.min_x).abs() < 1e-2);
    assert!((sub_bbox.max_x - orig_bbox.max_x).abs() < 1e-2);
    assert!((sub_bbox.min_y - orig_bbox.min_y).abs() < 1e-2);
    assert!((sub_bbox.max_y - orig_bbox.max_y).abs() < 1e-2);
}

#[test]
fn boolean_union_merges_overlapping_squares_and_respects_fill_rule() {
    // Two overlapping CW squares: [100,400]x[100,400] (area 90000) and [250,550]x[250,550] (area 90000).
    // Overlap: [250,400]x[250,400] (area 22500). Union area = 157500.
    let s1 = rect_cw(100.0, 100.0, 400.0, 400.0);
    let s2 = rect_cw(250.0, 250.0, 550.0, 550.0);
    let union = boolean_union(&[s1.clone(), s2.clone()], FillRule::NonZero).unwrap();
    assert_eq!(union.len(), 1);
    assert_eq!(union[0].winding(), Some(Winding::Clockwise));
    assert!((union[0].signed_area() + 157_500.0).abs() < 1e-2);
    assert!(find_self_intersections(&union).is_empty());

    // Two concentric CW squares: [100,600] (area 250000) and [200,500] (area 90000).
    let outer = rect_cw(100.0, 100.0, 600.0, 600.0);
    let inner_cw = rect_cw(200.0, 200.0, 500.0, 500.0);

    // NonZero: inner has winding -2 != 0 -> filled -> single outer square (area -250000).
    let nz = boolean_union(&[outer.clone(), inner_cw.clone()], FillRule::NonZero).unwrap();
    assert_eq!(nz.len(), 1);
    assert!((nz[0].signed_area() + 250_000.0).abs() < 1e-2);

    // EvenOdd: inner has parity 0 -> hole -> CW outer + CCW inner (net area -160000).
    let eo = boolean_union(&[outer.clone(), inner_cw], FillRule::EvenOdd).unwrap();
    assert_eq!(eo.len(), 2);
    let net_eo: f64 = eo.iter().map(CubicContour::signed_area).sum();
    assert!((net_eo + 160_000.0).abs() < 1e-2);
    assert!(eo.iter().any(|c| c.winding() == Some(Winding::Clockwise)));
    assert!(eo
        .iter()
        .any(|c| c.winding() == Some(Winding::CounterClockwise)));

    // Outer CW + hole CCW + island CW: net area = -(250000 - 90000 + 10000) = -170000.
    let mut hole = rect_cw(200.0, 200.0, 500.0, 500.0);
    hole.reverse();
    let island = rect_cw(300.0, 300.0, 400.0, 400.0);
    let three = boolean_union(&[outer, hole, island], FillRule::NonZero).unwrap();
    assert_eq!(three.len(), 3);
    let net_three: f64 = three.iter().map(CubicContour::signed_area).sum();
    assert!((net_three + 170_000.0).abs() < 1e-2);
    assert!(find_self_intersections(&three).is_empty());
}

fn rotate_contour(c: &CubicContour, cx: f64, cy: f64, angle: f64) -> CubicContour {
    let (s, cs) = angle.sin_cos();
    let rot = |p: Point| {
        let dx = p.x - cx;
        let dy = p.y - cy;
        Point::new(cx + dx * cs - dy * s, cy + dx * s + dy * cs)
    };
    CubicContour::new(
        c.segments
            .iter()
            .map(|seg| CubicSegment::new(rot(seg.p0), rot(seg.p1), rot(seg.p2), rot(seg.p3)))
            .collect(),
    )
}

#[test]
fn resolves_self_intersecting_bowtie_and_curved_figure_eight() {
    // Bowtie polygon: two triangles of area 0.5*200*100 = 10000 each -> total area 20000.
    let bowtie = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(100.0, 100.0), Point::new(100.0, 300.0)),
        CubicSegment::from_line(Point::new(100.0, 300.0), Point::new(300.0, 100.0)),
        CubicSegment::from_line(Point::new(300.0, 100.0), Point::new(300.0, 300.0)),
        CubicSegment::from_line(Point::new(300.0, 300.0), Point::new(100.0, 100.0)),
    ]);
    let cfg = CleanupConfig {
        enable_refit: false,
        ..CleanupConfig::default()
    };
    let raw = RawOutline::new(Some('口'), vec![bowtie], FillRule::NonZero, None);
    let glyph = cleanup_outline(
        &raw,
        han_provenance(),
        MetricsPolicy::HanCentered1000,
        &cfg,
    )
    .unwrap();
    assert_eq!(glyph.contour_count(), 2);
    assert!(glyph
        .contours()
        .iter()
        .all(|c| c.winding() == Some(Winding::Clockwise)));
    let area: f64 = glyph.contours().iter().map(CubicContour::signed_area).sum();
    assert!((area + 20_000.0).abs() < 1e-1, "got area {area}");
    assert!(find_self_intersections(glyph.contours()).is_empty());

    // Self-crossing curved figure-8 made of two cubic loops crossing at (500, 500).
    let fig8 = CubicContour::new(vec![
        CubicSegment::new(
            Point::new(500.0, 500.0),
            Point::new(250.0, 750.0),
            Point::new(250.0, 250.0),
            Point::new(500.0, 500.0),
        ),
        CubicSegment::new(
            Point::new(500.0, 500.0),
            Point::new(750.0, 250.0),
            Point::new(750.0, 750.0),
            Point::new(500.0, 500.0),
        ),
    ]);
    let raw8 = RawOutline::new(Some('口'), vec![fig8], FillRule::NonZero, None);
    let g8 = cleanup_outline(
        &raw8,
        han_provenance(),
        MetricsPolicy::HanCentered1000,
        &cfg,
    )
    .unwrap();
    assert_eq!(g8.contour_count(), 2);
    assert!(g8
        .contours()
        .iter()
        .all(|c| c.winding() == Some(Winding::Clockwise)));
    assert!(find_self_intersections(g8.contours()).is_empty());
    assert_eq!(missing_extrema_count(g8.contours(), 1e-4), 0);
}

#[test]
fn handles_collinear_overlaps_reversed_edges_and_slits() {
    // Two adjacent squares sharing full seam edge x=300 in opposite directions -> merged rectangle 400x200.
    let left = rect_cw(100.0, 100.0, 300.0, 300.0);
    let right = rect_cw(300.0, 100.0, 500.0, 300.0);
    let merged = boolean_union(&[left, right], FillRule::NonZero).unwrap();
    assert_eq!(merged.len(), 1);
    assert!((merged[0].signed_area() + 80_000.0).abs() < 1e-2);
    assert!(find_self_intersections(&merged).is_empty());

    // Partial collinear overlap along x=300: [100,300]x[100,400] and [300,500]x[200,500].
    let a = rect_cw(100.0, 100.0, 300.0, 400.0); // 60000
    let b = rect_cw(300.0, 200.0, 500.0, 500.0); // 60000
    let part = boolean_union(&[a, b], FillRule::NonZero).unwrap();
    assert_eq!(part.len(), 1);
    assert!((part[0].signed_area() + 120_000.0).abs() < 1e-2);
    assert!(find_self_intersections(&part).is_empty());

    // Same-direction duplicate overlapping square: NonZero keeps 1, EvenOdd cancels to empty.
    let sq = rect_cw(100.0, 100.0, 300.0, 300.0);
    let dup_nz = boolean_union(&[sq.clone(), sq.clone()], FillRule::NonZero).unwrap();
    assert_eq!(dup_nz.len(), 1);
    assert!((dup_nz[0].signed_area() + 40_000.0).abs() < 1e-2);
    assert!(matches!(
        boolean_union(&[sq.clone(), sq.clone()], FillRule::EvenOdd),
        Err(PathOpsError::EmptyOutline)
    ));

    // Opposite-direction duplicate squares cancel completely.
    let mut sq_rev = sq.clone();
    sq_rev.reverse();
    assert!(matches!(
        boolean_union(&[sq, sq_rev], FillRule::NonZero),
        Err(PathOpsError::EmptyOutline)
    ));

    // Outer square connected to inner square by a zero-width slit (reversed coincident bridge).
    let slit = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(100.0, 100.0), Point::new(100.0, 500.0)),
        CubicSegment::from_line(Point::new(100.0, 500.0), Point::new(500.0, 500.0)),
        CubicSegment::from_line(Point::new(500.0, 500.0), Point::new(500.0, 100.0)),
        CubicSegment::from_line(Point::new(500.0, 100.0), Point::new(300.0, 100.0)),
        // Slit up into inner hole
        CubicSegment::from_line(Point::new(300.0, 100.0), Point::new(300.0, 200.0)),
        // Inner CCW hole
        CubicSegment::from_line(Point::new(300.0, 200.0), Point::new(400.0, 200.0)),
        CubicSegment::from_line(Point::new(400.0, 200.0), Point::new(400.0, 400.0)),
        CubicSegment::from_line(Point::new(400.0, 400.0), Point::new(200.0, 400.0)),
        CubicSegment::from_line(Point::new(200.0, 400.0), Point::new(200.0, 200.0)),
        CubicSegment::from_line(Point::new(200.0, 200.0), Point::new(300.0, 200.0)),
        // Slit back down
        CubicSegment::from_line(Point::new(300.0, 200.0), Point::new(300.0, 100.0)),
        CubicSegment::from_line(Point::new(300.0, 100.0), Point::new(100.0, 100.0)),
    ]);
    let slit_out = boolean_union(&[slit], FillRule::NonZero).unwrap();
    assert_eq!(slit_out.len(), 2);
    let net: f64 = slit_out.iter().map(CubicContour::signed_area).sum();
    assert!((net + (160_000.0 - 40_000.0)).abs() < 1e-2);
    assert!(find_self_intersections(&slit_out).is_empty());
}

#[test]
fn handles_tangent_touches_multi_edge_crossings_and_zero_length_edges() {
    // Two externally tangent circles kissing at (400, 300).
    let c1 = circle_ccw(300.0, 300.0, 100.0);
    let c2 = circle_ccw(500.0, 300.0, 100.0);
    let tc = boolean_union(&[c1, c2], FillRule::NonZero).unwrap();
    assert_eq!(
        tc.len(),
        2,
        "got {} contours: {:?}",
        tc.len(),
        tc.iter()
            .map(|c| (
                c.segments.len(),
                c.signed_area(),
                c.segments
                    .iter()
                    .map(|s| ((s.p0.x * 100.0).round() / 100.0, (s.p0.y * 100.0).round() / 100.0))
                    .collect::<Vec<_>>()
            ))
            .collect::<Vec<_>>()
    );
    let area_tc: f64 = tc.iter().map(CubicContour::signed_area).sum();
    let expected = 2.0 * std::f64::consts::PI * 100.0 * 100.0;
    assert!((area_tc + expected).abs() < 50.0, "got {area_tc}");
    assert!(find_self_intersections(&tc).is_empty());

    // Circle tangent to the left inner edge of a square at (100, 300).
    let box_cw = rect_cw(100.0, 100.0, 500.0, 500.0);
    let mut hole_circle = circle_ccw(200.0, 300.0, 100.0);
    // Keep circle CCW so it carves a hole tangent to box edge at (100, 300).
    let tang_hole = boolean_union(&[box_cw, hole_circle.clone()], FillRule::NonZero).unwrap();
    assert_eq!(tang_hole.len(), 2);
    let area_th: f64 = tang_hole.iter().map(CubicContour::signed_area).sum();
    let expected_th = 160_000.0 - std::f64::consts::PI * 100.0 * 100.0;
    assert!((area_th + expected_th).abs() < 50.0, "got {area_th}");
    assert!(find_self_intersections(&tang_hole).is_empty());

    // Four bars crossing at a single center point (500, 500).
    let base_bar = rect_cw(250.0, 460.0, 750.0, 540.0);
    let bars: Vec<CubicContour> = [0.0, 1.0, 2.0, 3.0]
        .into_iter()
        .map(|k| rotate_contour(&base_bar, 500.0, 500.0, k * std::f64::consts::FRAC_PI_4))
        .collect();
    let star = boolean_union(&bars, FillRule::NonZero).unwrap();
    assert_eq!(star.len(), 1);
    assert_eq!(star[0].winding(), Some(Winding::Clockwise));
    assert!(find_self_intersections(&star).is_empty());

    // Zero-length degenerate edges injected into a square.
    hole_circle.segments.clear();
    let mut with_zero = rect_cw(100.0, 100.0, 400.0, 400.0);
    let p = with_zero.segments[0].p3;
    with_zero
        .segments
        .insert(1, CubicSegment::new(p, p, p, p));
    with_zero
        .segments
        .insert(2, CubicSegment::from_line(p, Point::new(p.x + 1e-7, p.y)));
    let cleaned = boolean_union(&[with_zero], FillRule::NonZero).unwrap();
    assert_eq!(cleaned.len(), 1);
    assert!((cleaned[0].signed_area() + 90_000.0).abs() < 1e-2);
    assert!(find_self_intersections(&cleaned).is_empty());
}

#[test]
fn preserves_deeply_nested_counters_and_micro_counter() {
    // 4-level nesting: CW -> CCW -> CW -> CCW.
    let l0 = rect_cw(100.0, 100.0, 900.0, 900.0);
    let mut l1 = rect_cw(200.0, 200.0, 800.0, 800.0);
    l1.reverse();
    let l2 = rect_cw(300.0, 300.0, 700.0, 700.0);
    let mut l3 = rect_cw(400.0, 400.0, 600.0, 600.0);
    l3.reverse();
    let nested = boolean_union(&[l0, l1, l2, l3], FillRule::NonZero).unwrap();
    assert_eq!(nested.len(), 4);
    let net: f64 = nested.iter().map(CubicContour::signed_area).sum();
    let expected = 800.0 * 800.0 - 600.0 * 600.0 + 400.0 * 400.0 - 200.0 * 200.0;
    assert!((net + expected).abs() < 1e-1, "got {net}");
    assert!(find_self_intersections(&nested).is_empty());

    // Micro-counter: 0.2 x 0.2 UPM hole inside 800 x 800 square.
    let outer = rect_cw(100.0, 0.0, 900.0, 800.0);
    let mut micro = rect_cw(500.0, 400.0, 500.2, 400.2);
    micro.reverse();
    let raw = RawOutline::new(Some('回'), vec![outer, micro], FillRule::NonZero, None);
    let micro_cfg = CleanupConfig {
        min_contour_area: llmfont_core::MIN_CONTOUR_AREA,
        ..CleanupConfig::default()
    };
    let glyph = cleanup_outline(
        &raw,
        han_provenance(),
        MetricsPolicy::HanCentered1000,
        &micro_cfg,
    )
    .unwrap();
    assert_eq!(glyph.contour_count(), 2);
    let has_hole = glyph
        .contours()
        .iter()
        .any(|c| c.winding() == Some(Winding::CounterClockwise) && (c.signed_area() - 0.04).abs() < 1e-3);
    assert!(has_hole, "micro-counter was lost or altered");
    assert!(find_self_intersections(glyph.contours()).is_empty());
}

#[test]
fn refit_simplifies_oversampled_curve_within_bound_and_preserves_corners() {
    use kurbo::{ParamCurve, ParamCurveNearest};

    // Build a D-like shape: sharp 90-degree vertical straight edge (subdivided into 8 collinear
    // pieces) + semicircular arc subdivided into 16 smooth cubic pieces.
    let mut segs = Vec::new();
    let y0 = 100.0;
    let y1 = 500.0;
    let x0 = 200.0;
    for i in 0..8 {
        let a = y0 + (y1 - y0) * (i as f64 / 8.0);
        let b = y0 + (y1 - y0) * ((i + 1) as f64 / 8.0);
        segs.push(CubicSegment::from_line(Point::new(x0, a), Point::new(x0, b)));
    }
    let full_arc = circle_ccw(200.0, 300.0, 200.0);
    // Right semicircle in CW order: top (200,500) -> right (400,300) -> bottom (200,100).
    let q_top = full_arc.segments[0].reversed().to_kurbo();
    let q_bot = full_arc.segments[3].reversed().to_kurbo();
    let mut orig_arc_curves = Vec::new();
    for q in [q_top, q_bot] {
        for i in 0..8 {
            let sub = q.subsegment((i as f64 / 8.0)..((i + 1) as f64 / 8.0));
            orig_arc_curves.push(sub);
            segs.push(CubicSegment::new(
                Point::from(sub.p0),
                Point::from(sub.p1),
                Point::from(sub.p2),
                Point::from(sub.p3),
            ));
        }
    }
    let orig = CubicContour::new(segs);
    let orig_count = orig.segments.len(); // 24
    assert_eq!(orig_count, 24);

    let cfg = CleanupConfig {
        refit_tolerance: 0.25,
        corner_angle_rad: 0.35,
        enable_refit: true,
        ..CleanupConfig::default()
    };
    let raw = RawOutline::new(Some('口'), vec![orig.clone()], FillRule::NonZero, None);
    let (glyph, report) = cleanup_outline_with_report(
        &raw,
        han_provenance(),
        MetricsPolicy::PreserveMetrics {
            advance_width: 1000.0,
        },
        &cfg,
    )
    .unwrap();
    assert!(!report.rolled_back_refit);
    assert!(
        glyph.segment_count() <= 6,
        "expected <= 6 segments after refit, got {}",
        glyph.segment_count()
    );
    assert_eq!(missing_extrema_count(glyph.contours(), 1e-4), 0);
    assert!(find_self_intersections(glyph.contours()).is_empty());

    // Corners (200, 100) and (200, 500) must be preserved exactly as on-curve vertices.
    let vertices: Vec<Point> = glyph.contours()[0].segments.iter().map(|s| s.p0).collect();
    assert!(vertices.iter().any(|p| p.distance(Point::new(200.0, 100.0)) < 1e-4));
    assert!(vertices.iter().any(|p| p.distance(Point::new(200.0, 500.0)) < 1e-4));

    // Verify deviation from original arc stays within refit_tolerance.
    let refit_curves: Vec<_> = glyph.contours()[0]
        .segments
        .iter()
        .map(|s| s.to_kurbo())
        .collect();
    for oc in &orig_arc_curves {
        for k in 0..=4 {
            let pt = oc.eval(k as f64 / 4.0);
            let min_d = refit_curves
                .iter()
                .map(|rc| rc.nearest(pt, 1e-6).distance_sq.sqrt())
                .fold(f64::INFINITY, f64::min);
            assert!(
                min_d <= cfg.refit_tolerance + 1e-3,
                "deviation {min_d} exceeded {}",
                cfg.refit_tolerance
            );
        }
    }
}

#[test]
fn refit_rolls_back_automatically_when_refit_introduces_violation() {
    // Left wall: smooth 12-segment arc bowing left from x=201.5 at y=100/500 to x=200.0 at y=300
    // (sagitta = 1.5 < refit_tolerance = 2.0).
    // Right wall: vertical edge at x=202.5 with a sharp pinned tooth reaching left to x=200.3 at y=300
    // (clearance = 0.3 UPM before refit).
    // Aggressive refit flattens the left arc rightward to x=201.5, stabbing straight through the tooth.
    let mut segs = Vec::new();
    let n = 12usize;
    let y_bot = 100.0;
    let y_top = 500.0;
    let step_y = (y_top - y_bot) / n as f64;
    let lx = |i: usize| {
        let phase = (i as f64 / n as f64) * std::f64::consts::PI;
        201.5 - 1.5 * phase.sin()
    };
    for i in 0..n {
        let p0 = Point::new(lx(i), y_bot + (i as f64) * step_y);
        let p3 = Point::new(lx(i + 1), y_bot + ((i + 1) as f64) * step_y);
        segs.push(CubicSegment::from_line(p0, p3));
    }
    segs.push(CubicSegment::from_line(
        Point::new(201.5, y_top),
        Point::new(202.5, y_top),
    ));
    // Right wall with sharp tooth at y=300 pointing left to (200.3, 300).
    segs.push(CubicSegment::from_line(
        Point::new(202.5, y_top),
        Point::new(202.5, 302.0),
    ));
    segs.push(CubicSegment::from_line(
        Point::new(202.5, 302.0),
        Point::new(200.3, 300.0),
    ));
    segs.push(CubicSegment::from_line(
        Point::new(200.3, 300.0),
        Point::new(202.5, 298.0),
    ));
    segs.push(CubicSegment::from_line(
        Point::new(202.5, 298.0),
        Point::new(202.5, y_bot),
    ));
    segs.push(CubicSegment::from_line(
        Point::new(202.5, y_bot),
        Point::new(201.5, y_bot),
    ));

    let narrow = CubicContour::new(segs);
    let cfg = CleanupConfig {
        refit_tolerance: 20.0,
        corner_angle_rad: 0.35,
        enable_refit: true,
        ..CleanupConfig::default()
    };
    // Raw refit alone crosses the narrow gap (self-intersects).
    let raw_refit = refit_contours(std::slice::from_ref(&narrow), &cfg);
    assert!(
        !find_self_intersections(&raw_refit).is_empty()
            || raw_refit[0].signed_area().abs() <= 1e-6,
        "test fixture should induce a refit violation before rollback"
    );

    // cleanup_outline_with_report must detect the violation and roll back safely.
    let raw = RawOutline::new(Some('丨'), vec![narrow], FillRule::NonZero, None);
    let (glyph, report) = cleanup_outline_with_report(
        &raw,
        han_provenance(),
        MetricsPolicy::HanCentered1000,
        &cfg,
    )
    .unwrap();
    assert!(report.rolled_back_refit);
    assert!(find_self_intersections(glyph.contours()).is_empty());
    assert_eq!(missing_extrema_count(glyph.contours(), 1e-4), 0);
}

#[test]
fn kangxi_1716_complex_outlines_clean_without_intersections_or_lost_counters() {
    use llmfont_core::{parse_svg, rasterize_glyph, rasterize_outline, RasterOptions};
    use llmfont_pathops::validate_contours;
    use std::path::Path;

    let svg_dir = Path::new("/Users/dfbb/Sites/apps/LLMFont/tests/kangxi-1716/sources/svg");
    let cases: &[(char, &str)] = &[
        ('\u{4E00}', "u04E00.svg"),
        ('\u{2E9D}', "u02E9D.svg"),
        ('\u{6C38}', "u06C38.svg"),
        ('\u{24709}', "u24709.svg"),
        ('\u{28768}', "u28768.svg"),
        ('\u{68DB}', "u068DB.svg"),
        ('\u{25CD5}', "u25CD5.svg"),
        ('\u{29B13}', "u29B13.svg"),
        ('\u{3E5B}', "u03E5B.svg"),
        ('\u{6834}', "u06834.svg"),
        ('\u{29F18}', "u29F18.svg"),
        ('\u{26314}', "u26314.svg"),
        ('\u{650D}', "u0650D.svg"),
    ];
    let cfg = CleanupConfig::default();
    let opts = RasterOptions::new(256, 256);

    for &(cp, filename) in cases {
        let svg_text = std::fs::read_to_string(svg_dir.join(filename))
            .unwrap_or_else(|e| panic!("failed to read {filename}: {e}"));
        let raw = parse_svg(&svg_text, Some(cp))
            .unwrap_or_else(|e| panic!("failed to parse {filename}: {e}"));

        // Preserve metrics to compare raster IoU against original SVG directly.
        let (glyph, report) = cleanup_outline_with_report(
            &raw,
            GlyphProvenance::SampleGlyph {
                source_id: filename.into(),
                rank: 0,
            },
            MetricsPolicy::PreserveMetrics {
                advance_width: 1000.0,
            },
            &cfg,
        )
        .unwrap_or_else(|e| panic!("cleanup failed on {filename}: {e}"));

        validate_contours(glyph.contours(), cfg.min_contour_area)
            .unwrap_or_else(|e| panic!("post-cleanup validation failed on {filename}: {e}"));
        assert!(
            find_self_intersections(glyph.contours()).is_empty(),
            "{filename} still has self-intersections"
        );
        assert_eq!(
            missing_extrema_count(glyph.contours(), 1e-4),
            0,
            "{filename} missing extrema"
        );

        let before = rasterize_outline(&raw, &opts).unwrap();
        let after = rasterize_glyph(&glyph, &opts).unwrap();
        let iou = before.iou(&after, 128).unwrap();
        assert!(
            iou >= 0.99,
            "{filename} IoU dropped to {iou:.4} (contours {} -> {}, segs {} -> {}, rollback={})",
            report.input_contours,
            report.output_contours,
            report.input_segments,
            report.output_segments,
            report.rolled_back_refit
        );
        assert!(glyph.contour_count() >= 1);

        // Also confirm HanCentered1000 succeeds cleanly with advance_width = 1000.
        let centered = cleanup_outline(
            &raw,
            GlyphProvenance::SampleGlyph {
                source_id: filename.into(),
                rank: 0,
            },
            MetricsPolicy::HanCentered1000,
            &cfg,
        )
        .unwrap_or_else(|e| panic!("HanCentered1000 failed on {filename}: {e}"));
        assert_eq!(centered.advance_width(), 1000.0);
    }
}

#[test]
fn non_uniform_collinear_cubic_splits_and_intersects_at_true_position() {
    // CW square whose bottom edge x(t) = 100 * (1 - t)^3 has control points [100, 0, 0, 0].
    let non_uniform = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(0.0, 0.0), Point::new(0.0, 100.0)),
        CubicSegment::from_line(Point::new(0.0, 100.0), Point::new(100.0, 100.0)),
        CubicSegment::from_line(Point::new(100.0, 100.0), Point::new(100.0, 0.0)),
        CubicSegment::new(
            Point::new(100.0, 0.0),
            Point::new(0.0, 0.0),
            Point::new(0.0, 0.0),
            Point::new(0.0, 0.0),
        ),
    ]);
    let crossing = rect_cw(50.0, -20.0, 120.0, 40.0);

    let hits = find_self_intersections(&[non_uniform.clone(), crossing.clone()]);
    assert!(
        hits.iter().any(|h| (h.point.x - 50.0).abs() < 1e-3 && h.point.y.abs() < 1e-3),
        "expected intersection at (50, 0), got {hits:?}"
    );

    let merged = boolean_union(&[non_uniform, crossing], FillRule::NonZero).expect("union");
    let area: f64 = merged.iter().map(|c| c.signed_area().abs()).sum();
    // 100*100 + 50*20 (below y=0, x in [50,100]) + 20*60 (x in [100,120], y in [-20,40]) = 12200
    assert!(
        (area - 12200.0).abs() < 1.0,
        "expected exact union area 12200, got {area}"
    );
}

#[test]
fn non_adjacent_shared_vertex_distinguishes_crossing_from_touch() {
    use llmfont_pathops::try_find_self_intersections;

    // Crossing figure-8 meeting at explicit vertex (50, 50) on non-adjacent segments.
    let crossing = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(0.0, 0.0), Point::new(50.0, 50.0)),
        CubicSegment::from_line(Point::new(50.0, 50.0), Point::new(100.0, 100.0)),
        CubicSegment::from_line(Point::new(100.0, 100.0), Point::new(100.0, 0.0)),
        CubicSegment::from_line(Point::new(100.0, 0.0), Point::new(50.0, 50.0)),
        CubicSegment::from_line(Point::new(50.0, 50.0), Point::new(0.0, 100.0)),
        CubicSegment::from_line(Point::new(0.0, 100.0), Point::new(0.0, 0.0)),
    ]);
    let hits = try_find_self_intersections(&[crossing]).expect("no degeneracy");
    assert!(
        !hits.is_empty(),
        "true crossing at non-adjacent shared vertex must be reported"
    );

    // Kissing pinch touching at (50, 50) without crossing (cyclic order A, A, B, B).
    let touch = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(0.0, 0.0), Point::new(50.0, 50.0)),
        CubicSegment::from_line(Point::new(50.0, 50.0), Point::new(100.0, 0.0)),
        CubicSegment::from_line(Point::new(100.0, 0.0), Point::new(100.0, 100.0)),
        CubicSegment::from_line(Point::new(100.0, 100.0), Point::new(50.0, 50.0)),
        CubicSegment::from_line(Point::new(50.0, 50.0), Point::new(0.0, 100.0)),
        CubicSegment::from_line(Point::new(0.0, 100.0), Point::new(0.0, 0.0)),
    ]);
    let touch_hits = try_find_self_intersections(&[touch]).expect("no degeneracy");
    assert!(
        touch_hits.is_empty(),
        "non-crossing vertex touch must not be reported as crossing, got {touch_hits:?}"
    );
}

#[test]
fn cubic_subdivision_budget_exhaustion_returns_degeneracy_error() {
    use llmfont_pathops::{try_find_self_intersections, PathOpsError};

    // Two smooth cubics agreeing through 2nd derivative at t=0.5 (diff ~ eps*(t-0.5)^3)
    // so check_cubic_overlap rejects them (endpoints differ by > 1e-6), while a wide
    // interior band stays within bbox pad 1e-8 and exhausts subdivision budget.
    let c1 = CubicSegment::new(
        Point::new(0.0, 0.0),
        Point::new(300.0, 400.0),
        Point::new(700.0, 500.0),
        Point::new(1000.0, 900.0),
    );
    let d = 1e-4_f64;
    let c2 = CubicSegment::new(
        Point::new(0.0, -d),
        Point::new(300.0, 400.0 + d),
        Point::new(700.0, 500.0 - d),
        Point::new(1000.0, 900.0 + d),
    );
    let a = CubicContour::new(vec![
        c1,
        CubicSegment::from_line(Point::new(1000.0, 900.0), Point::new(1000.0, 0.0)),
        CubicSegment::from_line(Point::new(1000.0, 0.0), Point::new(0.0, 0.0)),
    ]);
    let b = CubicContour::new(vec![
        c2,
        CubicSegment::from_line(Point::new(1000.0, 900.0 + d), Point::new(1000.0, 1100.0)),
        CubicSegment::from_line(Point::new(1000.0, 1100.0), Point::new(0.0, 1100.0)),
        CubicSegment::from_line(Point::new(0.0, 1100.0), Point::new(0.0, -d)),
    ]);

    let err = try_find_self_intersections(&[a.clone(), b.clone()]).unwrap_err();
    assert!(
        matches!(err, PathOpsError::Degeneracy { .. }),
        "expected Degeneracy on budget exhaustion, got {err:?}"
    );
    let union_err = boolean_union(&[a, b], FillRule::NonZero).unwrap_err();
    assert!(
        matches!(union_err, PathOpsError::Degeneracy { .. }),
        "expected Degeneracy from boolean_union on budget exhaustion, got {union_err:?}"
    );
}

#[test]
fn default_cleanup_config_filters_sub_4_upm2_slivers_and_sets_grid_tolerances() {
    let cfg = CleanupConfig::default();
    assert!(
        (cfg.min_contour_area - 4.0).abs() < 1e-12,
        "expected default min_contour_area=4.0, got {}",
        cfg.min_contour_area
    );
    assert!(
        (cfg.min_segment_len - 0.05).abs() < 1e-12,
        "expected default min_segment_len=0.05, got {}",
        cfg.min_segment_len
    );

    // Primary contour plus a 0.5 x 0.5 (area 0.25 UPM^2) boolean-union sliver like real U+4E09/U+6708.
    let outer = rect_cw(100.0, 0.0, 900.0, 800.0);
    let sliver = rect_cw(950.0, 10.0, 950.5, 10.5);
    let raw = RawOutline::new(Some('三'), vec![outer, sliver], FillRule::NonZero, None);
    let glyph = cleanup_outline(
        &raw,
        han_provenance(),
        MetricsPolicy::HanCentered1000,
        &cfg,
    )
    .expect("cleanup filters sub-4 UPM^2 sliver");
    assert_eq!(glyph.contour_count(), 1);
    assert!(glyph.contours()[0].signed_area().abs() > 600_000.0);
}

#[test]
fn boolean_union_survives_near_tangent_and_vertex_near_endpoint_strokes() {
    use llmfont_pathops::try_find_self_intersections;

    // 1) CW rect A overlapping CW quad B whose vertex lies ~3e-5 from A's corner
    //    (t = 1 - 6e-8 <= MONOTONE_T_TOL=1e-7 in split_edges_at_vertices).
    let a = rect_cw(100.0, 200.0, 600.0, 300.0);
    let b = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(599.99997, 200.0), Point::new(600.0, 400.0)),
        CubicSegment::from_line(Point::new(600.0, 400.0), Point::new(700.0, 400.0)),
        CubicSegment::from_line(Point::new(700.0, 400.0), Point::new(700.0, 200.0)),
        CubicSegment::from_line(Point::new(700.0, 200.0), Point::new(599.99997, 200.0)),
    ]);
    let res1 = boolean_union(&[a, b], FillRule::NonZero)
        .expect("vertex near edge endpoint must not trigger inconsistent planar winding");
    assert_eq!(
        res1.len(),
        1,
        "expected 1 contour, got {:?}",
        res1.iter().map(|c| (c.signed_area(), c.bbox())).collect::<Vec<_>>()
    );
    assert!(try_find_self_intersections(&res1).unwrap().is_empty());
    let area1: f64 = res1.iter().map(|c| c.signed_area()).sum();
    // Union of 500x100 (50_000) and 100x200 (20_000) = 70_000 CW (-70_000).
    assert!((area1 + 70_000.0).abs() < 10.0, "unexpected area1={area1}");

    // 2) Exact repro of `inconsistent planar winding on face 0: 1 vs -1` (oscillating near-coincident
    //    cubic edges separated by 4e-6..6e-6, within VERTEX_SNAP_TOL=1e-5 at endpoints).
    let c = CubicContour::new(vec![
        CubicSegment::new(
            Point::new(100.0, 100.0),
            Point::new(300.0, 100.0),
            Point::new(500.0, 100.0),
            Point::new(700.0, 100.0),
        ),
        CubicSegment::from_line(Point::new(700.0, 100.0), Point::new(700.0, 300.0)),
        CubicSegment::from_line(Point::new(700.0, 300.0), Point::new(100.0, 300.0)),
        CubicSegment::from_line(Point::new(100.0, 300.0), Point::new(100.0, 100.0)),
    ]);
    let d = CubicContour::new(vec![
        CubicSegment::new(
            Point::new(100.0, 100.0 + 6e-6),
            Point::new(300.0, 100.0 - 4e-6),
            Point::new(500.0, 100.0 + 4e-6),
            Point::new(700.0, 100.0 - 6e-6),
        ),
        CubicSegment::from_line(Point::new(700.0, 100.0 - 6e-6), Point::new(700.0, -80.0)),
        CubicSegment::from_line(Point::new(700.0, -80.0), Point::new(100.0, -80.0)),
        CubicSegment::from_line(Point::new(100.0, -80.0), Point::new(100.0, 100.0 + 6e-6)),
    ]);
    let res2 = boolean_union(&[c, d], FillRule::NonZero)
        .expect("near-tangent overlapping cubic edges must not trigger winding_bfs error");
    assert_eq!(res2.len(), 2);
    assert!(try_find_self_intersections(&res2).unwrap().is_empty());

    // 2b) Same oscillating near-coincident boundary with both contours CW (matching glyph strokes)
    //     plus an interior CCW counter that must be preserved.
    let c_cw = rect_cw(100.0, 100.0, 700.0, 300.0);
    let d_cw = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(100.0, -80.0), Point::new(100.0, 100.0 + 6e-6)),
        CubicSegment::new(
            Point::new(100.0, 100.0 + 6e-6),
            Point::new(300.0, 100.0 - 4e-6),
            Point::new(500.0, 100.0 + 4e-6),
            Point::new(700.0, 100.0 - 6e-6),
        ),
        CubicSegment::from_line(Point::new(700.0, 100.0 - 6e-6), Point::new(700.0, -80.0)),
        CubicSegment::from_line(Point::new(700.0, -80.0), Point::new(100.0, -80.0)),
    ]);
    let mut hole = rect_cw(250.0, 160.0, 550.0, 240.0);
    hole.reverse();
    let res2b = boolean_union(&[c_cw, d_cw, hole], FillRule::NonZero)
        .expect("CW+CW oscillating tangent union with hole must succeed");
    let areas2b: Vec<f64> = res2b.iter().map(|c| c.signed_area()).collect();
    assert!(
        res2b.iter().any(|c| (c.signed_area() + 228_000.0).abs() < 20.0),
        "missing merged outer -228000 in {areas2b:?}"
    );
    assert!(
        res2b.iter().any(|c| (c.signed_area() - 24_000.0).abs() < 20.0),
        "missing preserved counter +24000 in {areas2b:?}"
    );
    assert!(
        res2b.iter().all(|c| c.signed_area().abs() < 1.0 || (c.signed_area() + 228_000.0).abs() < 20.0 || (c.signed_area() - 24_000.0).abs() < 20.0),
        "unexpected non-sliver contour in {areas2b:?}"
    );
    assert!(try_find_self_intersections(&res2b).unwrap().is_empty());
    let total_area: f64 = areas2b.iter().sum();
    // 600x380 outer (228_000) - 300x80 hole (24_000) = 204_000 CW (-204_000).
    assert!((total_area + 204_000.0).abs() < 20.0, "unexpected total_area={total_area}");

    // 3) Sweep 48 near-tangent overlapping CW curved strokes spanning 1e-4..0.5 vertical offsets
    //    (distinct curvature mirroring adjacent calligraphy strokes rather than identical-curve overlap).
    for i in 0..48 {
        let eps = 1e-4 * (1.20_f64).powi(i);
        let p = CubicContour::new(vec![
            CubicSegment::from_line(Point::new(120.0, 480.0), Point::new(760.0, 480.0)),
            CubicSegment::from_line(Point::new(760.0, 480.0), Point::new(760.0, 120.0)),
            CubicSegment::new(
                Point::new(760.0, 120.0),
                Point::new(520.0, 340.0),
                Point::new(280.0, 320.0),
                Point::new(120.0, 100.0),
            ),
            CubicSegment::from_line(Point::new(120.0, 100.0), Point::new(120.0, 480.0)),
        ]);
        let q = CubicContour::new(vec![
            CubicSegment::from_line(Point::new(120.0, 50.0), Point::new(120.0, 110.0)),
            CubicSegment::new(
                Point::new(120.0, 110.0),
                Point::new(300.0, 290.0 + eps),
                Point::new(500.0, 290.0 - eps),
                Point::new(760.0, 110.0),
            ),
            CubicSegment::from_line(Point::new(760.0, 110.0), Point::new(760.0, 50.0)),
            CubicSegment::from_line(Point::new(760.0, 50.0), Point::new(120.0, 50.0)),
        ]);
        let res = boolean_union(&[p, q], FillRule::NonZero)
            .unwrap_or_else(|e| panic!("failed at i={i} eps={eps:.3e}: {e}"));
        assert!(
            res.iter().any(|c| c.signed_area() < -200_000.0),
            "missing merged outer at i={i} eps={eps:.3e}"
        );
        assert!(
            try_find_self_intersections(&res).unwrap().is_empty(),
            "self-intersection after union at i={i} eps={eps:.3e}"
        );
    }

    // 4) Multi-stroke 五-like layout with strokes sharing T-junctions within 3e-5 of corners.
    let wu = vec![
        rect_cw(220.0, 620.0, 760.0, 680.0),                         // top bar
        rect_cw(460.0, 180.0, 520.0, 620.00003),                     // center vertical touching top
        rect_cw(290.0, 390.0, 660.0, 450.0),                         // middle horizontal
        rect_cw(600.0, 180.0, 660.00002, 450.0 - 0.00002),           // right vertical near corner
        rect_cw(140.0, 120.0, 860.0, 180.0 + 0.00004),               // bottom bar near corners
    ];
    let wu_res = boolean_union(&wu, FillRule::NonZero)
        .expect("five-stroke 五-like union with corner T-junctions must succeed");
    assert_eq!(wu_res.len(), 2, "五-like union must yield 1 outer + 1 preserved counter");
    assert!(wu_res.iter().any(|c| c.signed_area() < -100_000.0));
    assert!(
        wu_res.iter().any(|c| (c.signed_area() - 16_800.0).abs() < 20.0),
        "expected preserved inner counter +16800 (80x210), got {:?}",
        wu_res.iter().map(|c| c.signed_area()).collect::<Vec<_>>()
    );
    assert!(try_find_self_intersections(&wu_res).unwrap().is_empty());
}

#[test]
fn audit_contour_geometry_reports_topology_winding_and_structural_defects() {
    // 1) Empty outline.
    let empty: ContourGeometryReport = audit_contour_geometry(&[], 4.0, 1e-4);
    assert!(empty.is_empty);
    assert!(!empty.is_valid());
    assert!(empty.has_invalid_geometry());
    assert_eq!(empty.outer_contour_count, 0);
    assert_eq!(empty.hole_contour_count, 0);

    // 2) Valid concave C-shape with island in open bay (outer #2) and true hole inside spine.
    let c_shape = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(100.0, 100.0), Point::new(100.0, 700.0)),
        CubicSegment::from_line(Point::new(100.0, 700.0), Point::new(800.0, 700.0)),
        CubicSegment::from_line(Point::new(800.0, 700.0), Point::new(800.0, 540.0)),
        CubicSegment::from_line(Point::new(800.0, 540.0), Point::new(300.0, 540.0)),
        CubicSegment::from_line(Point::new(300.0, 540.0), Point::new(300.0, 260.0)),
        CubicSegment::from_line(Point::new(300.0, 260.0), Point::new(800.0, 260.0)),
        CubicSegment::from_line(Point::new(800.0, 260.0), Point::new(800.0, 100.0)),
        CubicSegment::from_line(Point::new(800.0, 100.0), Point::new(100.0, 100.0)),
    ]);
    let bay_island = rect_cw(420.0, 330.0, 680.0, 470.0);
    let mut spine_hole = rect_cw(150.0, 300.0, 250.0, 500.0);
    spine_hole.reverse();
    let ok_rep = audit_contour_geometry(&[c_shape, bay_island, spine_hole], 4.0, 1e-4);
    assert!(ok_rep.is_valid(), "expected valid report, got {ok_rep:?}");
    assert!(!ok_rep.has_invalid_geometry());
    assert_eq!(ok_rep.outer_contour_count, 2);
    assert_eq!(ok_rep.hole_contour_count, 1);
    assert_eq!(ok_rep.winding_error, None);
    assert_eq!(ok_rep.self_intersection_count, 0);
    assert_eq!(ok_rep.missing_extrema_count, 0);

    // 3) Reversed inner hole (CW inside CW outer) is classified as 1 outer + 1 hole and flagged.
    let outer = rect_cw(100.0, 0.0, 900.0, 800.0);
    let reversed_hole = rect_cw(250.0, 150.0, 750.0, 650.0);
    let rev_rep = audit_contour_geometry(&[outer, reversed_hole], 4.0, 1e-4);
    assert!(!rev_rep.is_valid());
    assert!(rev_rep.has_invalid_geometry());
    assert_eq!(rev_rep.outer_contour_count, 1);
    assert_eq!(rev_rep.hole_contour_count, 1);
    assert!((rev_rep.total_outer_area - 640_000.0).abs() < 1e-2);
    assert!(
        rev_rep
            .winding_error
            .as_deref()
            .is_some_and(|e| e.contains("contour 1") && e.contains("depth 1")),
        "unexpected winding_error: {:?}",
        rev_rep.winding_error
    );

    // 4) Mixed empty, non-finite, unclosed, and degenerate contours.
    let empty_c = CubicContour::new(vec![]);
    let nan_c = CubicContour::new(vec![CubicSegment::from_line(
        Point::new(0.0, 0.0),
        Point::new(f64::NAN, 10.0),
    )]);
    let open_c = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(0.0, 0.0), Point::new(0.0, 200.0)),
        CubicSegment::from_line(Point::new(0.0, 200.0), Point::new(200.0, 200.0)),
    ]);
    let tiny_c = rect_cw(500.0, 500.0, 501.0, 501.0); // area = 1.0 <= 4.0
    let bad_rep = audit_contour_geometry(&[empty_c, nan_c, open_c, tiny_c], 4.0, 1e-4);
    assert_eq!(bad_rep.empty_contours, vec![0]);
    assert_eq!(bad_rep.non_finite_contours, vec![1]);
    assert_eq!(bad_rep.unclosed_contours, vec![2]);
    assert_eq!(bad_rep.degenerate_contours.len(), 1);
    assert_eq!(bad_rep.degenerate_contours[0].0, 3);
    assert!(bad_rep.has_invalid_geometry());

    // 5) Missing extrema alone fails is_valid() without marking has_invalid_geometry().
    let mut ellipse = rotated_ellipse_ccw(500.0, 400.0, 200.0, 120.0, 0.7);
    ellipse.reverse(); // make CW so winding is valid
    let ext_rep = audit_contour_geometry(&[ellipse], 4.0, 1e-4);
    assert!(!ext_rep.has_invalid_geometry());
    assert!(!ext_rep.is_valid());
    assert!(ext_rep.missing_extrema_count >= 4);

    // 6) Bowtie self-intersection is caught alongside degeneracy.
    let bowtie = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(150.0, 100.0), Point::new(850.0, 700.0)),
        CubicSegment::from_line(Point::new(850.0, 700.0), Point::new(850.0, 100.0)),
        CubicSegment::from_line(Point::new(850.0, 100.0), Point::new(150.0, 700.0)),
        CubicSegment::from_line(Point::new(150.0, 700.0), Point::new(150.0, 100.0)),
    ]);
    let bow_rep = audit_contour_geometry(&[bowtie], llmfont_core::MIN_CONTOUR_AREA, 1e-3);
    assert!(bow_rep.has_invalid_geometry());
    assert!(bow_rep.self_intersection_count >= 1);
    assert_eq!(bow_rep.degenerate_contours.len(), 1);
    assert_eq!(bow_rep.winding_error, None);
}
