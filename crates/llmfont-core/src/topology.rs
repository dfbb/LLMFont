//! Shared closed cubic contour topology: robust sampling, nesting depth,
//! CW-outer / CCW-inner winding validation, and winding normalization over
//! `kurbo::BezPath::winding`.

use kurbo::{BezPath, Point as KPoint, Shape};

use crate::glyph::{BBox, CubicContour, FillRule, Point, Winding, MIN_CONTOUR_AREA};

const BBOX_PAD: f64 = 1e-9;

struct ContourGeom {
    area: f64,
    bez: BezPath,
    bbox: Option<BBox>,
    bbox_area: f64,
    sample: Option<KPoint>,
    valid_container: bool,
}

impl ContourGeom {
    fn from_contour(contour: &CubicContour) -> Self {
        let is_finite = contour.is_finite();
        let area = if is_finite {
            contour.signed_area()
        } else {
            f64::NAN
        };
        let bez = if is_finite && !contour.is_empty() {
            contour.to_bez_path()
        } else {
            BezPath::new()
        };
        let bbox = if is_finite && !contour.is_empty() {
            contour.bbox()
        } else {
            None
        };
        let bbox_area = bbox
            .map(|b| b.width().max(0.0) * b.height().max(0.0))
            .unwrap_or(0.0);
        let sample = contour_sample_point(contour).map(Point::to_kurbo);
        let valid_container = is_finite && area.is_finite() && area.abs() > MIN_CONTOUR_AREA && bbox.is_some();
        Self {
            area,
            bez,
            bbox,
            bbox_area,
            sample,
            valid_container,
        }
    }
}

fn point_in_bbox(p: KPoint, bb: BBox) -> bool {
    p.x >= bb.min_x - BBOX_PAD
        && p.x <= bb.max_x + BBOX_PAD
        && p.y >= bb.min_y - BBOX_PAD
        && p.y <= bb.max_y + BBOX_PAD
}

fn expected_winding(depth: usize) -> Winding {
    if depth.is_multiple_of(2) {
        Winding::Clockwise
    } else {
        Winding::CounterClockwise
    }
}

/// Pick the midpoint of a contour's longest segment (by control-polygon length).
///
/// Using control-polygon length avoids collapsing to zero on single-segment closed cubic loops
/// while remaining exact for degree-elevated line segments. Returns `None` for empty, non-finite,
/// or fully degenerate contours.
pub fn contour_sample_point(contour: &CubicContour) -> Option<Point> {
    if contour.is_empty() || !contour.is_finite() {
        return None;
    }
    let mut best_seg = None;
    let mut best_len = 0.0f64;
    for seg in &contour.segments {
        let len = seg.p0.distance(seg.p1) + seg.p1.distance(seg.p2) + seg.p2.distance(seg.p3);
        if len.is_finite() && len > best_len {
            best_len = len;
            best_seg = Some(*seg);
        }
    }
    best_seg.map(|seg| seg.eval(0.5))
}

/// Compute exact nesting depth for each closed cubic contour using `kurbo::BezPath::winding`
/// with bounding-box prefiltering.
///
/// Empty, non-finite, degenerate (`|area| <= MIN_CONTOUR_AREA`), or unsampleable contours return
/// `None` and are ignored as potential containers so they cannot poison valid neighbors.
pub fn contour_nesting_depths(contours: &[CubicContour]) -> Vec<Option<usize>> {
    let geoms: Vec<ContourGeom> = contours.iter().map(ContourGeom::from_contour).collect();
    let mut depths = Vec::with_capacity(geoms.len());

    for (i, info) in geoms.iter().enumerate() {
        let (true, Some(sample)) = (info.valid_container, info.sample) else {
            depths.push(None);
            continue;
        };
        let mut depth = 0usize;
        for (j, other) in geoms.iter().enumerate() {
            if i == j || !other.valid_container {
                continue;
            }
            if let Some(bb) = other.bbox {
                if !point_in_bbox(sample, bb) {
                    continue;
                }
            }
            if other.bez.winding(sample) != 0 {
                depth += 1;
            }
        }
        depths.push(Some(depth));
    }

    depths
}

/// Verify canonical CW-outer (even nesting depth, `signed_area < 0`) and CCW-inner
/// (odd nesting depth, `signed_area > 0`) winding across all closed cubic contours.
pub fn nesting_winding_ok(contours: &[CubicContour]) -> Result<(), String> {
    let depths = contour_nesting_depths(contours);
    for (i, (contour, depth_opt)) in contours.iter().zip(depths).enumerate() {
        if contour.is_empty() {
            return Err(format!("contour {i} is empty"));
        }
        if !contour.is_finite() {
            return Err(format!("contour {i} contains non-finite coordinates"));
        }
        let area = contour.signed_area();
        let actual = contour.winding();
        if actual.is_none() {
            return Err(format!(
                "contour {i} has zero or degenerate winding (area={area})"
            ));
        }
        let Some(depth) = depth_opt else {
            return Err(format!("contour {i} has no sampleable segment"));
        };
        let expected = expected_winding(depth);
        if actual != Some(expected) {
            return Err(format!(
                "contour {i} has wrong winding at nesting depth {depth}: expected {expected:?}, got {actual:?} (area={area:.4})"
            ));
        }
    }
    Ok(())
}

/// Normalize closed non-overlapping contours to canonical CW-outer / CCW-inner winding.
///
/// Degenerate, empty, or non-finite contours are preserved unchanged.
pub fn normalize_contour_winding(contours: &[CubicContour]) -> Vec<CubicContour> {
    let depths = contour_nesting_depths(contours);
    let mut out = contours.to_vec();
    for (contour, depth_opt) in out.iter_mut().zip(depths) {
        let Some(depth) = depth_opt else {
            continue;
        };
        let expected = expected_winding(depth);
        if let Some(actual) = contour.winding() {
            if actual != expected {
                contour.reverse();
            }
        }
    }
    out
}

/// Normalize SVG path subcontours declared under `fill_rule` (`EvenOdd` or `NonZero`) into
/// CW-outer / CCW-hole orientation for `NonZero` downstream consumption, dropping degenerate
/// fragments (`|area| <= MIN_CONTOUR_AREA`, non-finite, or unsampleable).
///
/// Skips equal-or-smaller bounding-box peers so overlapping equal-size perpendicular strokes
/// inside a single `<path>` under `NonZero` do not mutually flip into holes.
pub fn normalize_contours_for_fill_rule(
    contours: Vec<CubicContour>,
    fill_rule: FillRule,
) -> Vec<CubicContour> {
    let entries: Vec<(CubicContour, ContourGeom)> = contours
        .into_iter()
        .filter_map(|contour| {
            let geom = ContourGeom::from_contour(&contour);
            (geom.valid_container && geom.sample.is_some()).then_some((contour, geom))
        })
        .collect();

    let mut out = Vec::with_capacity(entries.len());
    for (i, (contour, info)) in entries.iter().enumerate() {
        let sample = info.sample.expect("filtered to Some");
        let mut even_odd_depth = 0usize;
        let mut other_winding = 0i32;

        for (j, (_, other)) in entries.iter().enumerate() {
            if i == j || other.bbox_area <= info.bbox_area {
                continue;
            }
            if let Some(bb) = other.bbox {
                if !point_in_bbox(sample, bb) {
                    continue;
                }
            }
            let w = other.bez.winding(sample);
            match fill_rule {
                FillRule::EvenOdd => {
                    if (w & 1) != 0 {
                        even_odd_depth += 1;
                    }
                }
                FillRule::NonZero => {
                    other_winding += w;
                }
            }
        }

        let is_hole = match fill_rule {
            FillRule::EvenOdd => (even_odd_depth % 2) == 1,
            FillRule::NonZero => {
                other_winding != 0
                    && ((info.area > 0.0 && other_winding < 0)
                        || (info.area < 0.0 && other_winding > 0))
            }
        };
        let mut c = contour.clone();
        if (is_hole && info.area < 0.0) || (!is_hole && info.area > 0.0) {
            c.reverse();
        }
        out.push(c);
    }
    out
}
