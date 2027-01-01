use std::ops::Range;

use kurbo::{
    fit_to_bezpath_opt, CubicBez, CurveFitSample, ParamCurve, ParamCurveDeriv, ParamCurveFit,
    ParamCurveNearest, PathEl, Point as KPoint, Vec2,
};
use llmfont_core::{CubicContour, CubicSegment, Point};

use crate::geometry::from_kurbo_cubic;
use crate::CleanupConfig;

fn unit_tangent_start(c: CubicBez) -> Vec2 {
    for d in [c.p1 - c.p0, c.p2 - c.p0, c.p3 - c.p0] {
        let len = d.hypot();
        if len > 1e-12 {
            return d / len;
        }
    }
    Vec2::new(1.0, 0.0)
}

fn unit_tangent_end(c: CubicBez) -> Vec2 {
    for d in [c.p3 - c.p2, c.p3 - c.p1, c.p3 - c.p0] {
        let len = d.hypot();
        if len > 1e-12 {
            return d / len;
        }
    }
    Vec2::new(1.0, 0.0)
}

/// Piecewise cubic chain adapter implementing `kurbo::ParamCurveFit`.
struct CubicChain {
    segs: Vec<CubicBez>,
}

impl CubicChain {
    fn map_t(&self, t: f64) -> (usize, f64) {
        let n = self.segs.len();
        let scaled = (t.clamp(0.0, 1.0)) * (n as f64);
        if scaled >= n as f64 {
            (n - 1, 1.0)
        } else {
            let idx = scaled.floor() as usize;
            (idx, scaled - idx as f64)
        }
    }
}

impl ParamCurveFit for CubicChain {
    fn sample_pt_tangent(&self, t: f64, sign: f64) -> CurveFitSample {
        let n = self.segs.len();
        let scaled = t.clamp(0.0, 1.0) * (n as f64);
        let (idx, local_t) = if sign < 0.0 && scaled > 0.0 && (scaled - scaled.round()).abs() < 1e-12
        {
            let i = (scaled.round() as usize).saturating_sub(1);
            (i, 1.0)
        } else if sign > 0.0 && scaled < n as f64 && (scaled - scaled.round()).abs() < 1e-12 {
            (scaled.round() as usize, 0.0)
        } else {
            self.map_t(t)
        };
        let seg = self.segs[idx.min(n - 1)];
        let p = seg.eval(local_t);
        let tangent = if local_t <= 1e-9 {
            unit_tangent_start(seg)
        } else if local_t >= 1.0 - 1e-9 {
            unit_tangent_end(seg)
        } else {
            let d = seg.deriv().eval(local_t).to_vec2();
            let len = d.hypot();
            if len > 1e-12 {
                d / len
            } else {
                unit_tangent_start(seg)
            }
        };
        CurveFitSample { p, tangent }
    }

    fn sample_pt_deriv(&self, t: f64) -> (KPoint, Vec2) {
        let (idx, local_t) = self.map_t(t);
        let seg = self.segs[idx];
        let n = self.segs.len() as f64;
        (seg.eval(local_t), seg.deriv().eval(local_t).to_vec2() * n)
    }

    fn break_cusp(&self, _range: Range<f64>) -> Option<f64> {
        None
    }
}

fn is_collinear_run(run: &[CubicBez], tol: f64) -> bool {
    let start = run[0].p0;
    let end = run[run.len() - 1].p3;
    let d = end - start;
    let len_sq = d.hypot2();
    if len_sq <= tol * tol {
        return false;
    }
    let len = len_sq.sqrt();
    for c in run {
        for p in [c.p0, c.p1, c.p2, c.p3] {
            let v = p - start;
            let perp = v.cross(d).abs() / len;
            if perp > tol {
                return false;
            }
            let proj = v.dot(d) / len_sq;
            if proj < -tol / len || proj > 1.0 + tol / len {
                return false;
            }
        }
    }
    true
}

fn within_deviation_bound(orig: &[CubicBez], fitted: &[CubicBez], tol: f64) -> bool {
    let tol_sq = (tol + 1e-6) * (tol + 1e-6);
    for c in orig {
        for k in 0..=4 {
            let pt = c.eval(k as f64 / 4.0);
            let min_sq = fitted
                .iter()
                .map(|fc| fc.nearest(pt, 1e-6).distance_sq)
                .fold(f64::INFINITY, f64::min);
            if !min_sq.is_finite() || min_sq > tol_sq {
                return false;
            }
        }
    }
    for fc in fitted {
        for k in 0..=4 {
            let pt = fc.eval(k as f64 / 4.0);
            let min_sq = orig
                .iter()
                .map(|oc| oc.nearest(pt, 1e-6).distance_sq)
                .fold(f64::INFINITY, f64::min);
            if !min_sq.is_finite() || min_sq > tol_sq {
                return false;
            }
        }
    }
    true
}

fn refit_run(run: Vec<CubicBez>, tol: f64) -> Vec<CubicSegment> {
    if run.len() <= 1 {
        return run.into_iter().map(from_kurbo_cubic).collect();
    }
    let start = run[0].p0;
    let end = run[run.len() - 1].p3;

    // Fast path: collapse collinear runs into a single exact line segment.
    if is_collinear_run(&run, (tol * 0.1).max(1e-6)) {
        return vec![CubicSegment::from_line(Point::from(start), Point::from(end))];
    }

    if tol <= 0.0 {
        return run.into_iter().map(from_kurbo_cubic).collect();
    }

    let chain = CubicChain { segs: run.clone() };
    let fitted_path = fit_to_bezpath_opt(&chain, tol);
    let mut fitted_kurbo = Vec::new();
    let mut cursor = start;
    for el in fitted_path.elements() {
        match *el {
            PathEl::MoveTo(p) => cursor = p,
            PathEl::LineTo(p) => {
                let seg = CubicSegment::from_line(Point::from(cursor), Point::from(p));
                fitted_kurbo.push(seg.to_kurbo());
                cursor = p;
            }
            PathEl::QuadTo(c, p) => {
                let seg = CubicSegment::from_quad(Point::from(cursor), Point::from(c), Point::from(p));
                fitted_kurbo.push(seg.to_kurbo());
                cursor = p;
            }
            PathEl::CurveTo(c1, c2, p) => {
                fitted_kurbo.push(CubicBez::new(cursor, c1, c2, p));
                cursor = p;
            }
            PathEl::ClosePath => {}
        }
    }

    if fitted_kurbo.is_empty()
        || fitted_kurbo.len() >= run.len()
        || fitted_kurbo
            .iter()
            .any(|c| !c.p0.x.is_finite() || !c.p0.y.is_finite() || !c.p1.x.is_finite() || !c.p1.y.is_finite() || !c.p2.x.is_finite() || !c.p2.y.is_finite() || !c.p3.x.is_finite() || !c.p3.y.is_finite())
    {
        return run.into_iter().map(from_kurbo_cubic).collect();
    }

    // Snap exact endpoints to preserve contour closure and corners.
    fitted_kurbo[0].p0 = start;
    if let Some(last) = fitted_kurbo.last_mut() {
        last.p3 = end;
    }

    if !within_deviation_bound(&run, &fitted_kurbo, tol) {
        return run.into_iter().map(from_kurbo_cubic).collect();
    }

    fitted_kurbo.into_iter().map(from_kurbo_cubic).collect()
}

/// Constrained cubic Bézier refitting preserving sharp corners (does NOT perform rollback).
pub fn refit_contours(contours: &[CubicContour], config: &CleanupConfig) -> Vec<CubicContour> {
    let cos_thresh = config.corner_angle_rad.cos();
    contours
        .iter()
        .map(|contour| {
            let n = contour.segments.len();
            if n <= 1 {
                return contour.clone();
            }
            let kurbo_segs: Vec<CubicBez> =
                contour.segments.iter().map(|s| s.to_kurbo()).collect();

            let mut anchors = Vec::new();
            for i in 0..n {
                let prev = kurbo_segs[(i + n - 1) % n];
                let cur = kurbo_segs[i];
                let t_in = unit_tangent_end(prev);
                let t_out = unit_tangent_start(cur);
                if t_in.dot(t_out) <= cos_thresh {
                    anchors.push(i);
                }
            }
            if anchors.is_empty() {
                anchors.push(0);
            }

            let mut out_segs = Vec::with_capacity(n);
            for a_idx in 0..anchors.len() {
                let start_i = anchors[a_idx];
                let end_i = anchors[(a_idx + 1) % anchors.len()];
                let mut run = Vec::new();
                let mut idx = start_i;
                loop {
                    run.push(kurbo_segs[idx]);
                    idx = (idx + 1) % n;
                    if idx == end_i {
                        break;
                    }
                }
                out_segs.extend(refit_run(run, config.refit_tolerance));
            }
            for i in 1..out_segs.len() {
                out_segs[i].p0 = out_segs[i - 1].p3;
            }
            if let (Some(first), Some(last)) = (out_segs.first().copied(), out_segs.last_mut()) {
                last.p3 = first.p0;
            }
            CubicContour::new(out_segs)
        })
        .collect()
}
