use llmfont_core::{
    contour_nesting_depths, contour_sample_point, nesting_winding_ok, normalize_contour_winding,
    normalize_contours_for_fill_rule, CubicContour, CubicSegment, FillRule, Point, Winding,
};

fn line_seg(x0: f64, y0: f64, x1: f64, y1: f64) -> CubicSegment {
    CubicSegment::from_line(Point::new(x0, y0), Point::new(x1, y1))
}

fn rect_cw(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> CubicContour {
    CubicContour::new(vec![
        line_seg(min_x, min_y, min_x, max_y),
        line_seg(min_x, max_y, max_x, max_y),
        line_seg(max_x, max_y, max_x, min_y),
        line_seg(max_x, min_y, min_x, min_y),
    ])
}

fn rect_ccw(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> CubicContour {
    let mut c = rect_cw(min_x, min_y, max_x, max_y);
    c.reverse();
    c
}

/// Concave C-shape opening to the right, wound CW in Y-up:
/// outer bbox [100, 100]..[800, 700], interior bay [300, 260]..[800, 540],
/// solid top/left/bottom thickness = 160..200 UPM.
fn c_shape_cw() -> CubicContour {
    CubicContour::new(vec![
        line_seg(100.0, 100.0, 100.0, 700.0),
        line_seg(100.0, 700.0, 800.0, 700.0),
        line_seg(800.0, 700.0, 800.0, 540.0),
        line_seg(800.0, 540.0, 300.0, 540.0),
        line_seg(300.0, 540.0, 300.0, 260.0),
        line_seg(300.0, 260.0, 800.0, 260.0),
        line_seg(800.0, 260.0, 800.0, 100.0),
        line_seg(800.0, 100.0, 100.0, 100.0),
    ])
}

#[test]
fn concentric_four_level_nesting_depth_validation_and_normalization() {
    let l0 = rect_cw(100.0, 100.0, 900.0, 900.0);
    let l1 = rect_ccw(200.0, 200.0, 800.0, 800.0);
    let l2 = rect_cw(300.0, 300.0, 700.0, 700.0);
    let l3 = rect_ccw(400.0, 400.0, 600.0, 600.0);

    let valid = vec![l0.clone(), l1.clone(), l2.clone(), l3.clone()];
    assert_eq!(
        contour_nesting_depths(&valid),
        vec![Some(0), Some(1), Some(2), Some(3)]
    );
    assert!(nesting_winding_ok(&valid).is_ok());

    // Reversed level-1 hole (CW instead of CCW) must be rejected.
    let bad_hole = vec![l0.clone(), rect_cw(200.0, 200.0, 800.0, 800.0), l2.clone(), l3.clone()];
    let err = nesting_winding_ok(&bad_hole).expect_err("reversed hole must fail");
    assert!(err.contains("contour 1"), "unexpected error: {err}");
    assert!(err.contains("depth 1"), "unexpected error: {err}");

    // Reversed level-3 inner hole must also fail.
    let bad_deep = vec![l0.clone(), l1.clone(), l2.clone(), rect_cw(400.0, 400.0, 600.0, 600.0)];
    assert!(nesting_winding_ok(&bad_deep).is_err());

    // All-CCW scrambled stack normalizes deterministically to CW/CCW/CW/CCW.
    let all_ccw = vec![
        rect_ccw(400.0, 400.0, 600.0, 600.0),
        rect_ccw(100.0, 100.0, 900.0, 900.0),
        rect_ccw(300.0, 300.0, 700.0, 700.0),
        rect_ccw(200.0, 200.0, 800.0, 800.0),
    ];
    let normalized = normalize_contour_winding(&all_ccw);
    assert_eq!(
        contour_nesting_depths(&normalized),
        vec![Some(3), Some(0), Some(2), Some(1)]
    );
    assert_eq!(normalized[0].winding(), Some(Winding::CounterClockwise));
    assert_eq!(normalized[1].winding(), Some(Winding::Clockwise));
    assert_eq!(normalized[2].winding(), Some(Winding::Clockwise));
    assert_eq!(normalized[3].winding(), Some(Winding::CounterClockwise));
    assert!(nesting_winding_ok(&normalized).is_ok());
}

#[test]
fn concave_c_shape_does_not_nest_island_in_its_open_bay() {
    let c = c_shape_cw();
    // Completely inside the C-shape bbox [100..800, 100..700], yet in the open bay (depth 0!).
    let in_bay = rect_cw(420.0, 330.0, 680.0, 470.0);
    // Actually inside the C-shape's solid left spine (depth 1 -> hole!).
    let true_hole = rect_ccw(150.0, 300.0, 250.0, 500.0);

    let contours = vec![c.clone(), in_bay.clone(), true_hole.clone()];
    assert_eq!(
        contour_nesting_depths(&contours),
        vec![Some(0), Some(0), Some(1)]
    );
    assert!(nesting_winding_ok(&contours).is_ok());

    // Making the bay island CCW (as if mistakenly treated as a hole) must fail.
    let wrong_bay = vec![c.clone(), rect_ccw(420.0, 330.0, 680.0, 470.0), true_hole];
    assert!(nesting_winding_ok(&wrong_bay).is_err());

    // Normalizing turns the bay island CW and preserves the true hole CCW.
    let fixed = normalize_contour_winding(&[
        c,
        rect_ccw(420.0, 330.0, 680.0, 470.0),
        rect_cw(150.0, 300.0, 250.0, 500.0),
    ]);
    assert_eq!(fixed[0].winding(), Some(Winding::Clockwise));
    assert_eq!(fixed[1].winding(), Some(Winding::Clockwise));
    assert_eq!(fixed[2].winding(), Some(Winding::CounterClockwise));
    assert!(nesting_winding_ok(&fixed).is_ok());
}

#[test]
fn sample_point_handles_closed_single_cubic_and_skips_degenerate_contours() {
    // Teardrop closed single-cubic loop where p0 == p3, plus empty and zero-length contours.
    let single_loop = CubicContour::new(vec![CubicSegment::new(
        Point::new(100.0, 100.0),
        Point::new(100.0, 400.0),
        Point::new(400.0, 400.0),
        Point::new(100.0, 100.0),
    )]);
    let pt = contour_sample_point(&single_loop).expect("single closed cubic must sample");
    assert!(pt.is_finite());
    assert!(pt.distance(Point::new(100.0, 100.0)) > 50.0);

    let zero_len = CubicContour::new(vec![line_seg(10.0, 10.0, 10.0, 10.0)]);
    assert_eq!(contour_sample_point(&zero_len), None);
    assert_eq!(contour_sample_point(&CubicContour::new(vec![])), None);

    let nan_contour = CubicContour::new(vec![line_seg(0.0, 0.0, f64::NAN, 10.0)]);
    assert_eq!(contour_sample_point(&nan_contour), None);

    // Non-finite or zero-area contours yield None depth and do not poison valid neighbors.
    let mixed = vec![
        CubicContour::new(vec![]),
        nan_contour,
        rect_cw(100.0, 100.0, 500.0, 500.0),
        rect_ccw(200.0, 200.0, 400.0, 400.0),
    ];
    assert_eq!(
        contour_nesting_depths(&mixed),
        vec![None, None, Some(0), Some(1)]
    );
}

#[test]
fn normalize_contours_for_fill_rule_handles_evenodd_and_nonzero_cross() {
    // EvenOdd: all-CW concentric rings flip middle ring to CCW.
    let eo = normalize_contours_for_fill_rule(
        vec![
            rect_cw(100.0, 100.0, 900.0, 900.0),
            rect_cw(250.0, 250.0, 750.0, 750.0),
            rect_cw(380.0, 380.0, 620.0, 620.0),
        ],
        FillRule::EvenOdd,
    );
    assert_eq!(eo.len(), 3);
    assert_eq!(eo[0].winding(), Some(Winding::Clockwise));
    assert_eq!(eo[1].winding(), Some(Winding::CounterClockwise));
    assert_eq!(eo[2].winding(), Some(Winding::Clockwise));

    // NonZero: same-direction nested contours remain CW (additive union), while opposite-winding
    // inner contour remains CCW (subtractive hole).
    let nz_additive = normalize_contours_for_fill_rule(
        vec![
            rect_cw(100.0, 100.0, 900.0, 900.0),
            rect_cw(250.0, 250.0, 750.0, 750.0),
        ],
        FillRule::NonZero,
    );
    assert_eq!(nz_additive[0].winding(), Some(Winding::Clockwise));
    assert_eq!(nz_additive[1].winding(), Some(Winding::Clockwise));

    let nz_hole = normalize_contours_for_fill_rule(
        vec![
            rect_ccw(100.0, 100.0, 900.0, 900.0),
            rect_cw(250.0, 250.0, 750.0, 750.0),
        ],
        FillRule::NonZero,
    );
    assert_eq!(nz_hole[0].winding(), Some(Winding::Clockwise));
    assert_eq!(nz_hole[1].winding(), Some(Winding::CounterClockwise));

    // NonZero equal-bbox overlapping perpendicular cross: neither flips to a hole.
    let horiz = rect_cw(100.0, 400.0, 900.0, 500.0);
    let vert = rect_ccw(450.0, 50.0, 550.0, 850.0);
    let cross = normalize_contours_for_fill_rule(vec![horiz, vert], FillRule::NonZero);
    assert_eq!(cross[0].winding(), Some(Winding::Clockwise));
    assert_eq!(cross[1].winding(), Some(Winding::Clockwise));

    // Zero-area micro-sliver is dropped during fill-rule normalization.
    let sliver = rect_cw(10.0, 10.0, 10.0, 20.0);
    let filtered = normalize_contours_for_fill_rule(
        vec![sliver, rect_ccw(100.0, 100.0, 300.0, 300.0)],
        FillRule::EvenOdd,
    );
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].winding(), Some(Winding::Clockwise));
}
