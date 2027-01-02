use kurbo::{CubicBez, ParamCurve, ParamCurveNearest};
use llmfont_core::{nesting_winding_ok, CubicContour, CubicSegment, Point};
use llmfont_pathops::{try_find_self_intersections, DEFAULT_MIN_CONTOUR_AREA};
use serde::{Deserialize, Serialize};

use crate::error::{TtfError, TtfResult};

const ERROR_SUBDIV_MAX_DEPTH: u32 = 14;

/// Quantization slack added on top of `cu2qu_max_error` when verifying `i16`-rounded `.ttf` outlines.
pub const READBACK_CU2QU_SLACK: f64 = 1.5;

/// Integer-quantized TrueType `glyf` contour point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuadPoint {
    pub x: i16,
    pub y: i16,
    pub on_curve: bool,
}

/// Closed TrueType quadratic contour (consecutive off-curve points imply an on-curve midpoint).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuadContour {
    pub points: Vec<QuadPoint>,
}

/// Converted integer-quantized TrueType glyph outline and observed conversion error.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuadGlyph {
    pub contours: Vec<QuadContour>,
    pub max_error: f64,
}

/// Decode a closed TrueType quadratic contour (including implied on-curve midpoints
/// and all-off-curve contours) into exact degree-elevated `CubicContour` geometry.
pub fn decode_quad_contour_to_cubic(points: &[QuadPoint]) -> TtfResult<Vec<CubicContour>> {
    if points.is_empty() {
        return Ok(Vec::new());
    }
    if points.len() < 2 {
        return Err(TtfError::Cu2Qu(format!(
            "quadratic contour has only {} point(s)",
            points.len()
        )));
    }

    let n = points.len();
    let kp = |p: QuadPoint| Point::new(f64::from(p.x), f64::from(p.y));
    let mid = |a: Point, b: Point| Point::new((a.x + b.x) * 0.5, (a.y + b.y) * 0.5);

    let (start_pt, first_idx) = if points[0].on_curve {
        (kp(points[0]), 1)
    } else if points[n - 1].on_curve {
        (kp(points[n - 1]), 0)
    } else {
        (mid(kp(points[n - 1]), kp(points[0])), 0)
    };

    let end_limit = if points[0].on_curve {
        n
    } else if points[n - 1].on_curve {
        n - 1
    } else {
        n
    };

    let mut segments = Vec::new();
    let mut cursor = start_pt;
    let mut i = first_idx;
    while i < end_limit {
        let p = points[i];
        let p_f = kp(p);
        if p.on_curve {
            if cursor.distance(p_f) > 1e-9 {
                segments.push(CubicSegment::from_line(cursor, p_f));
            }
            cursor = p_f;
            i += 1;
        } else {
            let next = if i + 1 < end_limit {
                points[i + 1]
            } else {
                // Wrap to start_pt (explicit or implied).
                let end = start_pt;
                segments.push(CubicSegment::from_quad(cursor, p_f, end));
                cursor = end;
                break;
            };
            let next_f = kp(next);
            if next.on_curve {
                segments.push(CubicSegment::from_quad(cursor, p_f, next_f));
                cursor = next_f;
                i += 2;
            } else {
                let implied = mid(p_f, next_f);
                segments.push(CubicSegment::from_quad(cursor, p_f, implied));
                cursor = implied;
                i += 1;
            }
        }
    }

    if cursor.distance(start_pt) > 1e-9 {
        segments.push(CubicSegment::from_line(cursor, start_pt));
    }

    if segments.is_empty() {
        Ok(Vec::new())
    } else {
        Ok(vec![CubicContour::new(segments)])
    }
}

/// Shared single-source-of-truth invariants for `i16`-quantized TrueType outlines,
/// enforced identically by `cu2qu` during compilation and by `verify` on external `.ttf` read-back.
pub struct QuantizedOutlinePolicy;

impl QuantizedOutlinePolicy {
    pub const READBACK_CU2QU_SLACK: f64 = READBACK_CU2QU_SLACK;

    /// A contour whose minor bounding-box dimension is `< 1.0 UPM` cannot reliably
    /// enclose positive area on the integer `i16` TrueType grid without collapsing.
    pub fn is_sub_pixel_slit(contour: &CubicContour) -> bool {
        contour
            .bbox()
            .is_some_and(|bb| bb.width() < 1.0 || bb.height() < 1.0)
    }

    /// Rotation-invariant check for ultra-thin CW outer needles (`2 * |area| / chord_perimeter < 1.0 UPM`,
    /// e.g. tilted ~11 deg 2-segment slivers like `U+7F62 c[4]`). Never matches CCW inner counters.
    pub fn is_sub_pixel_outer_needle(contour: &CubicContour) -> bool {
        let signed_area = contour.signed_area();
        if signed_area >= 0.0 {
            return false;
        }
        let chord_perimeter: f64 = contour
            .segments
            .iter()
            .map(|s| s.p0.distance(s.p3))
            .sum();
        chord_perimeter > 1e-6 && (2.0 * signed_area.abs() / chord_perimeter) < 1.0
    }

    pub fn is_thin_outer_sliver(contour: &CubicContour) -> bool {
        contour.signed_area() < 0.0
            && (contour
                .bbox()
                .is_some_and(|bb| bb.width() <= 2.0 || bb.height() <= 2.0)
                || Self::is_sub_pixel_outer_needle(contour))
    }

    pub fn is_significant_contour(contour: &CubicContour) -> bool {
        contour.signed_area().abs() >= DEFAULT_MIN_CONTOUR_AREA
            && !Self::is_sub_pixel_slit(contour)
            && !Self::is_sub_pixel_outer_needle(contour)
    }

    pub fn significant_contours(contours: &[CubicContour]) -> Vec<CubicContour> {
        contours
            .iter()
            .filter(|c| Self::is_significant_contour(c))
            .cloned()
            .collect()
    }

    pub fn verify_counter_and_outer_retention(
        orig: &[CubicContour],
        decoded: &[CubicContour],
        ch: char,
    ) -> TtfResult<()> {
        let orig_has_sig = orig.iter().any(Self::is_significant_contour);
        let min_area = if orig_has_sig {
            DEFAULT_MIN_CONTOUR_AREA
        } else {
            1e-6
        };
        let is_retained_counter = |c: &CubicContour| {
            c.signed_area() >= min_area && (!orig_has_sig || !Self::is_sub_pixel_slit(c))
        };
        let orig_counters = orig.iter().filter(|c| is_retained_counter(c)).count();
        let decoded_counters = decoded.iter().filter(|c| is_retained_counter(c)).count();
        if decoded_counters < orig_counters {
            return Err(TtfError::Verification(format!(
                "counter contour loss for U+{:04X}: ttf={decoded_counters}, orig={orig_counters} (decoded_total={}, orig_total={})",
                ch as u32,
                decoded.len(),
                orig.len()
            )));
        }
        let orig_outers = orig.iter().filter(|c| c.signed_area() <= -min_area).count();
        let decoded_outers = decoded
            .iter()
            .filter(|c| c.signed_area() <= -min_area)
            .count();
        if orig_outers > 0 && decoded_outers == 0 {
            return Err(TtfError::Verification(format!(
                "outer contour loss for U+{:04X}: ttf=0, orig={orig_outers}",
                ch as u32
            )));
        }
        Ok(())
    }

    pub fn verify_winding_and_intersections(contours: &[CubicContour], ch: char) -> TtfResult<()> {
        let hits = try_find_self_intersections(contours)?;
        if !hits.is_empty() {
            return Err(TtfError::Verification(format!(
                "glyph U+{:04X} has {} self-intersection(s) after cu2qu/int16 quantization",
                ch as u32,
                hits.len()
            )));
        }
        // Verify outer CW (< 0) / inner CCW (> 0) nesting parity via shared `llmfont_core` topology.
        for (i, ci) in contours.iter().enumerate() {
            let area = ci.signed_area();
            if area.abs() <= 1e-6 {
                return Err(TtfError::Verification(format!(
                    "glyph U+{:04X} contour {i} collapsed to zero area after int16 quantization",
                    ch as u32
                )));
            }
        }
        nesting_winding_ok(contours).map_err(|msg| {
            TtfError::Verification(format!(
                "glyph U+{:04X} failed winding check: {msg}",
                ch as u32
            ))
        })
    }

    pub fn contour_set_max_error(
        orig: &[CubicContour],
        decoded: &[CubicContour],
        tol: f64,
    ) -> f64 {
        let orig_curves: Vec<CubicBez> = orig
            .iter()
            .flat_map(|c| c.segments.iter().map(|s| s.to_kurbo()))
            .collect();
        let dec_curves: Vec<CubicBez> = decoded
            .iter()
            .flat_map(|c| c.segments.iter().map(|s| s.to_kurbo()))
            .collect();
        if orig_curves.is_empty() || dec_curves.is_empty() {
            return 0.0;
        }
        let directed = |from: &[CubicBez], to: &[CubicBez]| -> f64 {
            let mut worst = 0.0_f64;
            for &seg in from {
                let ub = segment_to_set_upper_bound(seg, to, tol);
                worst = worst.max(ub);
                if worst > tol {
                    return worst;
                }
            }
            worst
        };
        directed(&dec_curves, &orig_curves).max(directed(&orig_curves, &dec_curves))
    }
}

fn segment_to_set_upper_bound(seg: CubicBez, targets: &[CubicBez], tol: f64) -> f64 {
    let mut stack = vec![(seg, 0u32)];
    let mut worst = 0.0_f64;
    while let Some((cur, depth)) = stack.pop() {
        // 1. Check if `cur` is bounded within `tol` by a single target subsegment via convex hull.
        let mut best_hull = f64::INFINITY;
        for &target in targets {
            let u0 = target.nearest(cur.p0, 1e-7).t.clamp(0.0, 1.0);
            let u1 = target.nearest(cur.p3, 1e-7).t.clamp(0.0, 1.0);
            let sub_t = if u0 <= u1 {
                target.subsegment(u0..u1)
            } else {
                let r = target.subsegment(u1..u0);
                CubicBez::new(r.p3, r.p2, r.p1, r.p0)
            };
            let h = cur
                .p0
                .distance(sub_t.p0)
                .max(cur.p1.distance(sub_t.p1))
                .max(cur.p2.distance(sub_t.p2))
                .max(cur.p3.distance(sub_t.p3));
            best_hull = best_hull.min(h);
            if best_hull <= tol {
                break;
            }
        }
        if best_hull <= tol {
            worst = worst.max(best_hull);
            continue;
        }

        // 2. Triangle-inequality hull bound around midpoint: sup <= dist(mid, targets) + max_i ||p_i - mid||.
        let mid = cur.eval(0.5);
        let d_mid = min_dist_to_set_exact(mid, targets);
        let radius = cur
            .p0
            .distance(mid)
            .max(cur.p1.distance(mid))
            .max(cur.p2.distance(mid))
            .max(cur.p3.distance(mid));
        let tri_ub = d_mid + radius;
        if tri_ub <= tol {
            worst = worst.max(tri_ub);
            continue;
        }
        if d_mid > tol {
            return d_mid;
        }
        if depth >= ERROR_SUBDIV_MAX_DEPTH {
            return best_hull.min(tri_ub);
        }
        let (left, right) = cur.subdivide();
        stack.push((left, depth + 1));
        stack.push((right, depth + 1));
    }
    worst
}

fn min_dist_to_set_exact(pt: kurbo::Point, targets: &[CubicBez]) -> f64 {
    let mut best = f64::INFINITY;
    for target in targets {
        if best.is_finite() {
            let min_x = target.p0.x.min(target.p1.x).min(target.p2.x).min(target.p3.x) - best;
            let max_x = target.p0.x.max(target.p1.x).max(target.p2.x).max(target.p3.x) + best;
            let min_y = target.p0.y.min(target.p1.y).min(target.p2.y).min(target.p3.y) - best;
            let max_y = target.p0.y.max(target.p1.y).max(target.p2.y).max(target.p3.y) + best;
            if pt.x < min_x || pt.x > max_x || pt.y < min_y || pt.y > max_y {
                continue;
            }
        }
        let d = target.nearest(pt, 1e-9).distance_sq.sqrt();
        if d < best {
            best = d;
        }
    }
    best
}
