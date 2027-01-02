use llmfont_core::{
    contour_nesting_depths, nesting_winding_ok, normalize_contour_winding, BBox, CubicContour,
    FillRule, Point, CONTOUR_CLOSURE_TOL, HAN_ADVANCE_WIDTH, MIN_CONTOUR_AREA,
};

use crate::{
    missing_extrema_count, try_find_self_intersections, CleanupDiagnostics, MetricsPolicy,
    PathOpsError, PathOpsResult,
};

const VALIDATE_EXTREMA_T_TOL: f64 = 1e-4;

/// Structured geometric and topological audit summary for a slice of contours.
///
/// Combines per-contour validity checks, shared `llmfont_core` nesting/winding analysis,
/// sweep-line self-intersection detection, and extrema inspection behind a single pass.
#[derive(Debug, Clone, PartialEq)]
pub struct ContourGeometryReport {
    pub is_empty: bool,
    pub empty_contours: Vec<usize>,
    pub non_finite_contours: Vec<usize>,
    pub unclosed_contours: Vec<usize>,
    pub degenerate_contours: Vec<(usize, f64)>,
    pub outer_contour_count: usize,
    pub hole_contour_count: usize,
    pub total_outer_area: f64,
    pub bbox: Option<BBox>,
    pub winding_error: Option<String>,
    pub intersection_error: Option<String>,
    pub self_intersection_count: usize,
    pub missing_extrema_count: usize,
}

impl ContourGeometryReport {
    /// True if any structural, topological, winding, or intersection defect was detected.
    /// Excludes missing extrema so callers can treat extrema as warning or error independently.
    pub fn has_invalid_geometry(&self) -> bool {
        self.is_empty
            || !self.empty_contours.is_empty()
            || !self.non_finite_contours.is_empty()
            || !self.unclosed_contours.is_empty()
            || !self.degenerate_contours.is_empty()
            || self.winding_error.is_some()
            || self.intersection_error.is_some()
            || self.self_intersection_count > 0
    }

    /// True strictly when geometry, winding, self-intersections, and extrema all pass.
    pub fn is_valid(&self) -> bool {
        !self.has_invalid_geometry() && self.missing_extrema_count == 0
    }
}

/// Inspect closed, finite, non-degenerate, CW/CCW-wound, non-self-intersecting contours
/// and return a structured `ContourGeometryReport`.
pub fn audit_contour_geometry(
    contours: &[CubicContour],
    min_area: f64,
    extrema_t_tol: f64,
) -> ContourGeometryReport {
    let mut empty_contours = Vec::new();
    let mut non_finite_contours = Vec::new();
    let mut unclosed_contours = Vec::new();
    let mut degenerate_contours = Vec::new();
    let threshold = min_area.max(MIN_CONTOUR_AREA);
    let mut valid_areas = vec![None; contours.len()];

    for (ci, contour) in contours.iter().enumerate() {
        if contour.is_empty() {
            empty_contours.push(ci);
            continue;
        }
        if !contour.is_finite() {
            non_finite_contours.push(ci);
            continue;
        }
        if !contour.is_closed(CONTOUR_CLOSURE_TOL) {
            unclosed_contours.push(ci);
        }
        let area = contour.signed_area();
        if !area.is_finite() || area.abs() <= threshold {
            degenerate_contours.push((ci, area));
        } else {
            valid_areas[ci] = Some(area);
        }
    }

    let bbox = contours
        .iter()
        .filter_map(CubicContour::bbox)
        .reduce(BBox::union);

    let mut outer_contour_count = 0usize;
    let mut hole_contour_count = 0usize;
    let mut total_outer_area = 0.0f64;
    let mut winding_error = None;
    let mut intersection_error = None;
    let mut self_intersection_count = 0usize;
    let mut missing_extrema = 0usize;

    if !contours.is_empty() && non_finite_contours.is_empty() {
        let depths = contour_nesting_depths(contours);
        for (ci, depth_opt) in depths.into_iter().enumerate() {
            if let (Some(area), Some(depth)) = (valid_areas[ci], depth_opt) {
                if depth.is_multiple_of(2) {
                    outer_contour_count += 1;
                    total_outer_area += area.abs();
                } else {
                    hole_contour_count += 1;
                }
            }
        }
        if empty_contours.is_empty() && degenerate_contours.is_empty() {
            winding_error = nesting_winding_ok(contours).err();
        }
        match try_find_self_intersections(contours) {
            Ok(hits) => self_intersection_count = hits.len(),
            Err(err) => intersection_error = Some(err.to_string()),
        }
        missing_extrema = missing_extrema_count(contours, extrema_t_tol);
    }

    ContourGeometryReport {
        is_empty: contours.is_empty(),
        empty_contours,
        non_finite_contours,
        unclosed_contours,
        degenerate_contours,
        outer_contour_count,
        hole_contour_count,
        total_outer_area,
        bbox,
        winding_error,
        intersection_error,
        self_intersection_count,
        missing_extrema_count: missing_extrema,
    }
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

    let report = audit_contour_geometry(contours, min_area, VALIDATE_EXTREMA_T_TOL);
    if report.is_empty {
        return Err(PathOpsError::EmptyOutline);
    }
    if let Some(&ci) = report.empty_contours.first() {
        return Err(PathOpsError::ValidationFailed {
            reason: format!("contour {ci} is empty"),
            diagnostics: diagnostics("validate_contours"),
        });
    }
    if let Some(&ci) = report.non_finite_contours.first() {
        return Err(PathOpsError::NonFinite {
            contour_index: ci,
            detail: "non-finite coordinate".into(),
        });
    }
    if let Some(&ci) = report.unclosed_contours.first() {
        return Err(PathOpsError::ValidationFailed {
            reason: format!("contour {ci} is not closed within {CONTOUR_CLOSURE_TOL} UPM"),
            diagnostics: diagnostics("validate_contours"),
        });
    }
    if let Some(&(ci, area)) = report.degenerate_contours.first() {
        return Err(PathOpsError::ValidationFailed {
            reason: format!("contour {ci} is degenerate (area={area})"),
            diagnostics: diagnostics("validate_contours"),
        });
    }
    if let Some(reason) = report.winding_error {
        return Err(PathOpsError::ValidationFailed {
            reason,
            diagnostics: diagnostics("validate_winding"),
        });
    }
    if let Some(reason) = report.intersection_error {
        return Err(PathOpsError::Degeneracy {
            reason,
            diagnostics: diagnostics("validate_intersections"),
        });
    }
    if report.self_intersection_count > 0 {
        return Err(PathOpsError::ValidationFailed {
            reason: format!(
                "detected {} self-intersections/overlaps",
                report.self_intersection_count
            ),
            diagnostics: diagnostics("validate_intersections"),
        });
    }
    if report.missing_extrema_count > 0 {
        return Err(PathOpsError::ValidationFailed {
            reason: format!(
                "missing {} horizontal/vertical extrema",
                report.missing_extrema_count
            ),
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
    Ok(normalize_contour_winding(contours))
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
