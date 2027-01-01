use kurbo::Shape;
use llmfont_core::{
    BBox, CubicContour, FillRule, Point, Winding, CONTOUR_CLOSURE_TOL, HAN_ADVANCE_WIDTH,
    MIN_CONTOUR_AREA,
};

use crate::{
    missing_extrema_count, try_find_self_intersections, CleanupDiagnostics, MetricsPolicy,
    PathOpsError, PathOpsResult,
};

fn nesting_winding_ok(contours: &[CubicContour]) -> Result<(), String> {
    let paths: Vec<_> = contours.iter().map(CubicContour::to_bez_path).collect();
    let bboxes: Vec<Option<BBox>> = contours.iter().map(CubicContour::bbox).collect();
    for i in 0..contours.len() {
        let Some(first) = contours[i].segments.first() else {
            return Err(format!("contour {i} is empty"));
        };
        let sample = contours[i]
            .segments
            .iter()
            .max_by(|a, b| a.p0.distance(a.p3).total_cmp(&b.p0.distance(b.p3)))
            .map(|s| s.eval(0.5))
            .unwrap_or(first.p0);
        let mut depth = 0usize;
        for j in 0..contours.len() {
            if i == j {
                continue;
            }
            if let Some(bb) = bboxes[j] {
                if sample.x < bb.min_x
                    || sample.x > bb.max_x
                    || sample.y < bb.min_y
                    || sample.y > bb.max_y
                {
                    continue;
                }
            }
            if paths[j].winding(sample.to_kurbo()) != 0 {
                depth += 1;
            }
        }
        let expected = if depth.is_multiple_of(2) {
            Winding::Clockwise
        } else {
            Winding::CounterClockwise
        };
        let actual = contours[i].winding();
        if actual != Some(expected) {
            return Err(format!(
                "contour {i} winding mismatch at depth {depth}: expected {expected:?}, got {actual:?}"
            ));
        }
    }
    Ok(())
}

/// Validate closed, finite, non-degenerate, non-self-intersecting, CW/CCW-wound contours with extrema.
pub fn validate_contours(contours: &[CubicContour], min_area: f64) -> PathOpsResult<()> {
    let diagnostics = |stage: &str| CleanupDiagnostics {
        codepoint: None,
        input_contours: contours.len(),
        input_segments: contours.iter().map(|c| c.segments.len()).sum(),
        input_fill_rule: FillRule::NonZero,
        input_bbox: contours
            .iter()
            .filter_map(CubicContour::bbox)
            .reduce(BBox::union),
        stage: stage.to_string(),
    };

    if contours.is_empty() {
        return Err(PathOpsError::EmptyOutline);
    }
    let threshold = min_area.max(MIN_CONTOUR_AREA);
    for (ci, contour) in contours.iter().enumerate() {
        if contour.is_empty() {
            return Err(PathOpsError::ValidationFailed {
                reason: format!("contour {ci} is empty"),
                diagnostics: diagnostics("validate_contours"),
            });
        }
        if !contour.is_finite() {
            return Err(PathOpsError::NonFinite {
                contour_index: ci,
                detail: "non-finite coordinate".into(),
            });
        }
        if !contour.is_closed(CONTOUR_CLOSURE_TOL) {
            return Err(PathOpsError::ValidationFailed {
                reason: format!("contour {ci} is not closed within {CONTOUR_CLOSURE_TOL} UPM"),
                diagnostics: diagnostics("validate_contours"),
            });
        }
        let area = contour.signed_area();
        if !area.is_finite() || area.abs() <= threshold {
            return Err(PathOpsError::ValidationFailed {
                reason: format!("contour {ci} is degenerate (area={area})"),
                diagnostics: diagnostics("validate_contours"),
            });
        }
    }
    if let Err(reason) = nesting_winding_ok(contours) {
        return Err(PathOpsError::ValidationFailed {
            reason,
            diagnostics: diagnostics("validate_winding"),
        });
    }
    let hits = try_find_self_intersections(contours)?;
    if !hits.is_empty() {
        return Err(PathOpsError::ValidationFailed {
            reason: format!("detected {} self-intersections/overlaps", hits.len()),
            diagnostics: diagnostics("validate_intersections"),
        });
    }
    let missing = missing_extrema_count(contours, 1e-4);
    if missing > 0 {
        return Err(PathOpsError::ValidationFailed {
            reason: format!("missing {missing} horizontal/vertical extrema"),
            diagnostics: diagnostics("validate_extrema"),
        });
    }
    Ok(())
}

/// Re-verify candidate refitted contours against pre-refit contours; returns true iff valid.
pub(crate) fn post_refit_valid(
    pre: &[CubicContour],
    candidate: &[CubicContour],
    min_area: f64,
) -> bool {
    if candidate.len() != pre.len() {
        return false;
    }
    for (p, c) in pre.iter().zip(candidate.iter()) {
        let pa = p.signed_area();
        let ca = c.signed_area();
        if !ca.is_finite() || pa.signum() != ca.signum() {
            return false;
        }
        // Guard micro-counters and thin strokes against excessive collapse.
        if pa.abs() < 25.0 && ca.abs() < pa.abs() * 0.5 {
            return false;
        }
    }
    validate_contours(candidate, min_area).is_ok()
}

/// Normalize closed non-overlapping contours to TrueType CW-outer / CCW-inner winding.
pub fn normalize_winding(contours: &[CubicContour]) -> PathOpsResult<Vec<CubicContour>> {
    let mut out = contours.to_vec();
    let paths: Vec<_> = out.iter().map(CubicContour::to_bez_path).collect();
    let bboxes: Vec<Option<BBox>> = out.iter().map(CubicContour::bbox).collect();

    for i in 0..out.len() {
        let Some(first) = out[i].segments.first() else {
            continue;
        };
        let area = out[i].signed_area();
        if !area.is_finite() || area.abs() <= MIN_CONTOUR_AREA {
            continue;
        }
        // Pick midpoint of the longest segment to avoid touching another contour's vertex.
        let sample = out[i]
            .segments
            .iter()
            .max_by(|a, b| a.p0.distance(a.p3).total_cmp(&b.p0.distance(b.p3)))
            .map(|s| s.eval(0.5))
            .unwrap_or(first.p0);

        let mut depth = 0usize;
        for j in 0..out.len() {
            if i == j {
                continue;
            }
            if let Some(bb) = bboxes[j] {
                if sample.x < bb.min_x
                    || sample.x > bb.max_x
                    || sample.y < bb.min_y
                    || sample.y > bb.max_y
                {
                    continue;
                }
            }
            if paths[j].winding(sample.to_kurbo()) != 0 {
                depth += 1;
            }
        }
        let expected = if depth.is_multiple_of(2) {
            Winding::Clockwise
        } else {
            Winding::CounterClockwise
        };
        if out[i].winding() != Some(expected) {
            out[i].reverse();
        }
    }
    Ok(out)
}

/// Apply the caller-selected `MetricsPolicy` and return `(shifted_contours, advance_width)`.
pub(crate) fn apply_metrics_policy(
    contours: &[CubicContour],
    policy: MetricsPolicy,
) -> PathOpsResult<(Vec<CubicContour>, f64)> {
    match policy {
        MetricsPolicy::PreserveMetrics { advance_width } => {
            Ok((contours.to_vec(), advance_width))
        }
        MetricsPolicy::HanCentered1000 => {
            let bbox = contours
                .iter()
                .filter_map(CubicContour::bbox)
                .reduce(BBox::union)
                .ok_or(PathOpsError::EmptyOutline)?;
            let dx = 0.5 * HAN_ADVANCE_WIDTH - 0.5 * (bbox.min_x + bbox.max_x);
            let shifted = contours
                .iter()
                .map(|c| {
                    CubicContour::new(
                        c.segments
                            .iter()
                            .map(|s| {
                                llmfont_core::CubicSegment::new(
                                    Point::new(s.p0.x + dx, s.p0.y),
                                    Point::new(s.p1.x + dx, s.p1.y),
                                    Point::new(s.p2.x + dx, s.p2.y),
                                    Point::new(s.p3.x + dx, s.p3.y),
                                )
                            })
                            .collect(),
                    )
                })
                .collect();
            Ok((shifted, HAN_ADVANCE_WIDTH))
        }
    }
}
