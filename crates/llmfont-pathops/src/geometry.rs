use kurbo::{CubicBez, ParamCurve, ParamCurveExtrema};
use llmfont_core::{CubicContour, CubicSegment, Point};

/// Convert a `kurbo::CubicBez` into `llmfont_core::CubicSegment`.
#[inline]
pub(crate) fn from_kurbo_cubic(c: CubicBez) -> CubicSegment {
    CubicSegment::new(
        Point::from(c.p0),
        Point::from(c.p1),
        Point::from(c.p2),
        Point::from(c.p3),
    )
}

/// Return true if a cubic segment is completely collapsed to a point within `tol`.
#[inline]
pub(crate) fn is_point_degenerate(c: CubicBez, tol: f64) -> bool {
    c.p0.distance(c.p1) <= tol && c.p0.distance(c.p2) <= tol && c.p0.distance(c.p3) <= tol
}

/// Return true if control points `p1`/`p2` lie within `tol` of the chord `p0..p3`
/// without overshooting past either endpoint.
pub(crate) fn is_straight(c: CubicBez, tol: f64) -> bool {
    let dx = c.p3.x - c.p0.x;
    let dy = c.p3.y - c.p0.y;
    let len_sq = dx * dx + dy * dy;
    if len_sq <= tol * tol {
        return is_point_degenerate(c, tol);
    }
    let len = len_sq.sqrt();
    let p_tol = tol / len;
    let mut projs = [0.0f64; 2];
    for (idx, p) in [c.p1, c.p2].into_iter().enumerate() {
        let vx = p.x - c.p0.x;
        let vy = p.y - c.p0.y;
        let perp = (vx * dy - vy * dx).abs() / len;
        if perp > tol {
            return false;
        }
        let proj = (vx * dx + vy * dy) / len_sq;
        if proj < -p_tol || proj > 1.0 + p_tol {
            return false;
        }
        projs[idx] = proj;
    }
    // Reject collinear cubics whose control points backtrack along the chord.
    projs[0] <= projs[1] + p_tol
}

/// Split a single cubic segment into `(x, y)`-monotone subsegments using `kurbo` extrema.
pub(crate) fn split_cubic_monotone(c: CubicBez, t_tol: f64) -> Vec<CubicBez> {
    let mut ts: Vec<f64> = c
        .extrema()
        .into_iter()
        .filter(|t| *t > t_tol && *t < 1.0 - t_tol)
        .collect();
    if ts.is_empty() {
        return vec![c];
    }
    ts.sort_by(f64::total_cmp);
    let mut out = Vec::with_capacity(ts.len() + 1);
    let mut prev = 0.0;
    for t in ts {
        if t - prev > t_tol {
            out.push(c.subsegment(prev..t));
            prev = t;
        }
    }
    if 1.0 - prev > t_tol {
        out.push(c.subsegment(prev..1.0));
    }
    if out.is_empty() {
        vec![c]
    } else {
        out
    }
}

/// Insert explicit horizontal and vertical extrema points into every contour.
pub fn insert_extrema(contours: &[CubicContour]) -> Vec<CubicContour> {
    const T_TOL: f64 = 1e-6;
    contours
        .iter()
        .map(|contour| {
            let mut segs = Vec::with_capacity(contour.segments.len());
            for seg in &contour.segments {
                let c = seg.to_kurbo();
                let parts = split_cubic_monotone(c, T_TOL);
                for (i, part) in parts.iter().enumerate() {
                    let mut s = from_kurbo_cubic(*part);
                    if i == 0 {
                        s.p0 = seg.p0;
                    }
                    if i + 1 == parts.len() {
                        s.p3 = seg.p3;
                    }
                    segs.push(s);
                }
            }
            for i in 1..segs.len() {
                segs[i].p0 = segs[i - 1].p3;
            }
            CubicContour::new(segs)
        })
        .collect()
}

/// Count interior horizontal/vertical extrema missing from `contours` (ignoring roots within
/// `t_tol` of segment endpoints and collinear straight segments).
pub fn missing_extrema_count(contours: &[CubicContour], t_tol: f64) -> usize {
    let mut missing = 0usize;
    for contour in contours {
        for seg in &contour.segments {
            let c = seg.to_kurbo();
            if is_straight(c, 1e-7) {
                continue;
            }
            let min_x = c.p0.x.min(c.p3.x);
            let max_x = c.p0.x.max(c.p3.x);
            let min_y = c.p0.y.min(c.p3.y);
            let max_y = c.p0.y.max(c.p3.y);
            for t in c.extrema() {
                if t > t_tol && t < 1.0 - t_tol {
                    let p = c.eval(t);
                    let outside_x = p.x < min_x - 1e-5 || p.x > max_x + 1e-5;
                    let outside_y = p.y < min_y - 1e-5 || p.y > max_y + 1e-5;
                    if outside_x || outside_y {
                        missing += 1;
                    }
                }
            }
        }
    }
    missing
}
