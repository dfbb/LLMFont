use std::collections::{HashMap, VecDeque};

use kurbo::{
    CubicBez, Line, ParamCurve, ParamCurveDeriv, ParamCurveNearest, PathSeg, Point as KPoint, Shape,
};
use llmfont_core::{CubicContour, CubicSegment, FillRule, Point, MIN_CONTOUR_AREA};

use crate::geometry::{from_kurbo_cubic, is_point_degenerate, is_straight, split_cubic_monotone};
use crate::{CleanupDiagnostics, PathOpsError, PathOpsResult, SelfIntersection};

const VERTEX_SNAP_TOL: f64 = 1e-5;
const COINCIDENT_TOL: f64 = 1e-6;
const INTERSECT_DIST_TOL: f64 = 1e-6;
const BBOX_PAD: f64 = 2e-5;
const COLLINEAR_TOL: f64 = 1e-6;
const ZERO_LEN_TOL: f64 = 1e-6;
const MONOTONE_T_TOL: f64 = 1e-7;

#[derive(Clone, Copy)]
struct MonoSeg {
    contour_idx: usize,
    seg_idx: usize,
    curve: CubicBez,
    straight: bool,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

impl MonoSeg {
    fn new(contour_idx: usize, seg_idx: usize, curve: CubicBez) -> Self {
        let straight = is_straight(curve, 1e-6);
        // Reparameterize confirmed monotone collinear cubics to uniform linear speed
        // so chord-length intersection parameters match Bézier `subsegment` / `eval` parameters.
        let curve = if straight {
            CubicBez::new(
                curve.p0,
                curve.p0.lerp(curve.p3, 1.0 / 3.0),
                curve.p0.lerp(curve.p3, 2.0 / 3.0),
                curve.p3,
            )
        } else {
            curve
        };
        let min_x = curve.p0.x.min(curve.p3.x).min(curve.p1.x).min(curve.p2.x);
        let max_x = curve.p0.x.max(curve.p3.x).max(curve.p1.x).max(curve.p2.x);
        let min_y = curve.p0.y.min(curve.p3.y).min(curve.p1.y).min(curve.p2.y);
        let max_y = curve.p0.y.max(curve.p3.y).max(curve.p1.y).max(curve.p2.y);
        Self {
            contour_idx,
            seg_idx,
            curve,
            straight,
            min_x,
            max_x,
            min_y,
            max_y,
        }
    }

    #[inline]
    fn overlaps_bbox(&self, other: &Self, pad: f64) -> bool {
        self.min_x <= other.max_x + pad
            && self.max_x >= other.min_x - pad
            && self.min_y <= other.max_y + pad
            && self.max_y >= other.min_y - pad
    }
}

/// Union-find spatial vertex table snapping points within `tol`.
struct VertexTable {
    tol: f64,
    inv_tol: f64,
    points: Vec<KPoint>,
    buckets: HashMap<(i64, i64), Vec<usize>>,
}

impl VertexTable {
    fn new(tol: f64) -> Self {
        Self {
            tol,
            inv_tol: 1.0 / tol,
            points: Vec::new(),
            buckets: HashMap::new(),
        }
    }

    fn key(&self, p: KPoint) -> (i64, i64) {
        (
            (p.x * self.inv_tol).floor() as i64,
            (p.y * self.inv_tol).floor() as i64,
        )
    }

    fn intern(&mut self, p: KPoint) -> usize {
        let (gx, gy) = self.key(p);
        let mut best: Option<(usize, f64)> = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(list) = self.buckets.get(&(gx + dx, gy + dy)) {
                    for &vid in list {
                        let d = self.points[vid].distance(p);
                        if d <= self.tol && best.is_none_or(|(_, bd)| d < bd) {
                            best = Some((vid, d));
                        }
                    }
                }
            }
        }
        if let Some((vid, _)) = best {
            return vid;
        }
        let vid = self.points.len();
        self.points.push(p);
        self.buckets.entry((gx, gy)).or_default().push(vid);
        vid
    }
}

/// Re-anchor a cubic curve to new endpoints `(new_p0, new_p3)` keeping tangent shape steady
/// and preserving linearity when endpoints shift on short snapped edges.
fn reanchor_cubic(c: CubicBez, new_p0: KPoint, new_p3: KPoint) -> CubicBez {
    let dp0 = new_p0 - c.p0;
    let dp3 = new_p3 - c.p3;
    CubicBez::new(
        new_p0,
        c.p1 + dp0 * (2.0 / 3.0) + dp3 * (1.0 / 3.0),
        c.p2 + dp0 * (1.0 / 3.0) + dp3 * (2.0 / 3.0),
        new_p3,
    )
}

#[derive(Clone, Copy)]
struct IntersectionPair {
    t_a: f64,
    t_b: f64,
    is_overlap: bool,
}

fn line_bbox_overlap(
    a0: KPoint,
    a1: KPoint,
    b0: KPoint,
    b1: KPoint,
    pad: f64,
) -> bool {
    a0.x.min(a1.x) <= b0.x.max(b1.x) + pad
        && a0.x.max(a1.x) >= b0.x.min(b1.x) - pad
        && a0.y.min(a1.y) <= b0.y.max(b1.y) + pad
        && a0.y.max(a1.y) >= b0.y.min(b1.y) - pad
}

fn curve_bbox_overlap(a: CubicBez, b: CubicBez, pad: f64) -> bool {
    let amin_x = a.p0.x.min(a.p1.x).min(a.p2.x).min(a.p3.x);
    let amax_x = a.p0.x.max(a.p1.x).max(a.p2.x).max(a.p3.x);
    let amin_y = a.p0.y.min(a.p1.y).min(a.p2.y).min(a.p3.y);
    let amax_y = a.p0.y.max(a.p1.y).max(a.p2.y).max(a.p3.y);
    let bmin_x = b.p0.x.min(b.p1.x).min(b.p2.x).min(b.p3.x);
    let bmax_x = b.p0.x.max(b.p1.x).max(b.p2.x).max(b.p3.x);
    let bmin_y = b.p0.y.min(b.p1.y).min(b.p2.y).min(b.p3.y);
    let bmax_y = b.p0.y.max(b.p1.y).max(b.p2.y).max(b.p3.y);
    amin_x <= bmax_x + pad && amax_x >= bmin_x - pad && amin_y <= bmax_y + pad && amax_y >= bmin_y - pad
}

fn curve_extent(c: CubicBez) -> f64 {
    let min_x = c.p0.x.min(c.p1.x).min(c.p2.x).min(c.p3.x);
    let max_x = c.p0.x.max(c.p1.x).max(c.p2.x).max(c.p3.x);
    let min_y = c.p0.y.min(c.p1.y).min(c.p2.y).min(c.p3.y);
    let max_y = c.p0.y.max(c.p1.y).max(c.p2.y).max(c.p3.y);
    (max_x - min_x).max(max_y - min_y)
}

fn intersect_lines(a0: KPoint, a1: KPoint, b0: KPoint, b1: KPoint) -> Vec<IntersectionPair> {
    if !line_bbox_overlap(a0, a1, b0, b1, BBOX_PAD) {
        return Vec::new();
    }
    let da = a1 - a0;
    let db = b1 - b0;
    let len_a = da.hypot();
    let len_b = db.hypot();
    if len_a <= ZERO_LEN_TOL || len_b <= ZERO_LEN_TOL {
        return Vec::new();
    }

    // Check collinearity by distance of endpoints to the longer line.
    let (base, dir, base_len) = if len_a >= len_b {
        (a0, da / len_a, len_a)
    } else {
        (b0, db / len_b, len_b)
    };
    let perp = |p: KPoint| ((p - base).cross(dir)).abs();
    if perp(a0) <= COLLINEAR_TOL
        && perp(a1) <= COLLINEAR_TOL
        && perp(b0) <= COLLINEAR_TOL
        && perp(b1) <= COLLINEAR_TOL
    {
        let mut out = Vec::new();
        let proj = |p: KPoint| (p - base).dot(dir) / base_len;
        let (pa0, pa1) = (proj(a0), proj(a1));
        let (pb0, pb1) = (proj(b0), proj(b1));
        let (alo, ahi) = (pa0.min(pa1), pa0.max(pa1));
        let (blo, bhi) = (pb0.min(pb1), pb0.max(pb1));
        let olo = alo.max(blo);
        let ohi = ahi.min(bhi);
        if ohi < olo - (INTERSECT_DIST_TOL / base_len) {
            return Vec::new();
        }
        let is_overlap = (ohi - olo) * base_len > INTERSECT_DIST_TOL;
        let map_t = |p_val: f64, p0: f64, p1: f64| {
            let denom = p1 - p0;
            if denom.abs() < 1e-15 {
                0.0
            } else {
                ((p_val - p0) / denom).clamp(0.0, 1.0)
            }
        };
        out.push(IntersectionPair {
            t_a: map_t(olo, pa0, pa1),
            t_b: map_t(olo, pb0, pb1),
            is_overlap,
        });
        if is_overlap {
            out.push(IntersectionPair {
                t_a: map_t(ohi, pa0, pa1),
                t_b: map_t(ohi, pb0, pb1),
                is_overlap: true,
            });
        }
        return out;
    }

    let denom = da.cross(db);
    if denom.abs() <= 1e-12 * len_a * len_b {
        return Vec::new();
    }
    let ab = b0 - a0;
    let t_a = ab.cross(db) / denom;
    let t_b = ab.cross(da) / denom;
    let eps_a = INTERSECT_DIST_TOL / len_a;
    let eps_b = INTERSECT_DIST_TOL / len_b;
    if t_a >= -eps_a && t_a <= 1.0 + eps_a && t_b >= -eps_b && t_b <= 1.0 + eps_b {
        let ca = t_a.clamp(0.0, 1.0);
        let cb = t_b.clamp(0.0, 1.0);
        if a0.lerp(a1, ca).distance(b0.lerp(b1, cb)) <= INTERSECT_DIST_TOL {
            return vec![IntersectionPair {
                t_a: ca,
                t_b: cb,
                is_overlap: false,
            }];
        }
    }
    Vec::new()
}

fn intersect_cubic_line(c: CubicBez, l0: KPoint, l1: KPoint) -> Vec<IntersectionPair> {
    let dl = l1 - l0;
    let len = dl.hypot();
    if len <= ZERO_LEN_TOL {
        return Vec::new();
    }
    let line = Line::new(l0, l1);
    let mut hits = Vec::new();
    for hit in PathSeg::Cubic(c).intersect_line(line) {
        if (-1e-6..=1.0 + 1e-6).contains(&hit.segment_t)
            && (-INTERSECT_DIST_TOL / len..=1.0 + INTERSECT_DIST_TOL / len).contains(&hit.line_t)
        {
            hits.push((hit.segment_t.clamp(0.0, 1.0), hit.line_t.clamp(0.0, 1.0)));
        }
    }
    // Check tangent/near-endpoint misses using derivative orthogonal to line normal.
    let n = kurbo::Vec2::new(-dl.y / len, dl.x / len);
    let d1 = 3.0 * (c.p1 - c.p0).dot(n);
    let d2 = 3.0 * (c.p2 - c.p1).dot(n);
    let d3 = 3.0 * (c.p3 - c.p2).dot(n);
    let qa = d1 - 2.0 * d2 + d3;
    let qb = 2.0 * (d2 - d1);
    let qc = d1;
    let mut crit = vec![0.0, 1.0];
    if qa.abs() > 1e-12 {
        let disc = qb * qb - 4.0 * qa * qc;
        if disc >= 0.0 {
            let s = disc.sqrt();
            crit.push((-qb - s) / (2.0 * qa));
            crit.push((-qb + s) / (2.0 * qa));
        }
    } else if qb.abs() > 1e-12 {
        crit.push(-qc / qb);
    }
    for t in crit {
        if (0.0..=1.0).contains(&t) {
            let pt = c.eval(t);
            let lt = (pt - l0).dot(dl) / (len * len);
            if lt >= -INTERSECT_DIST_TOL / len && lt <= 1.0 + INTERSECT_DIST_TOL / len {
                let ltc = lt.clamp(0.0, 1.0);
                if pt.distance(l0.lerp(l1, ltc)) <= INTERSECT_DIST_TOL {
                    hits.push((t, ltc));
                }
            }
        }
    }
    // Also check line endpoints projected onto the cubic.
    for (lt, ep) in [(0.0, l0), (1.0, l1)] {
        let nr = c.nearest(ep, 1e-6);
        if nr.distance_sq <= INTERSECT_DIST_TOL * INTERSECT_DIST_TOL {
            hits.push((nr.t.clamp(0.0, 1.0), lt));
        }
    }

    cluster_pairs(c, CubicBez::new(l0, l0.lerp(l1, 1.0 / 3.0), l0.lerp(l1, 2.0 / 3.0), l1), hits)
}

fn check_cubic_overlap(a: CubicBez, b: CubicBez) -> Option<Vec<IntersectionPair>> {
    // Check if at least two endpoints fall onto the other curve and the shared span coincides.
    let mut anchors: Vec<(f64, f64)> = Vec::new();
    for ta in [0.0, 1.0] {
        let nr = b.nearest(a.eval(ta), 1e-6);
        if nr.distance_sq <= COINCIDENT_TOL * COINCIDENT_TOL {
            anchors.push((ta, nr.t.clamp(0.0, 1.0)));
        }
    }
    for tb in [0.0, 1.0] {
        let nr = a.nearest(b.eval(tb), 1e-6);
        if nr.distance_sq <= COINCIDENT_TOL * COINCIDENT_TOL {
            anchors.push((nr.t.clamp(0.0, 1.0), tb));
        }
    }
    if anchors.len() < 2 {
        return None;
    }
    let mut min_ta = 1.0f64;
    let mut max_ta = 0.0f64;
    let mut min_tb = 1.0f64;
    let mut max_tb = 0.0f64;
    let mut start_pair = anchors[0];
    let mut end_pair = anchors[0];
    for &(ta, tb) in &anchors {
        if ta < min_ta {
            min_ta = ta;
            start_pair = (ta, tb);
        }
        if ta > max_ta {
            max_ta = ta;
            end_pair = (ta, tb);
        }
        min_tb = min_tb.min(tb);
        max_tb = max_tb.max(tb);
    }
    if a.eval(min_ta).distance(a.eval(max_ta)) <= INTERSECT_DIST_TOL {
        return None;
    }
    // Verify interior points along the putative overlap match tightly.
    let sub_a = a.subsegment(min_ta..max_ta);
    for frac in [0.25, 0.5, 0.75] {
        let pt = sub_a.eval(frac);
        if b.nearest(pt, 1e-6).distance_sq > COINCIDENT_TOL * COINCIDENT_TOL {
            return None;
        }
    }
    let _ = (min_tb, max_tb);
    Some(vec![
        IntersectionPair {
            t_a: start_pair.0,
            t_b: start_pair.1,
            is_overlap: true,
        },
        IntersectionPair {
            t_a: end_pair.0,
            t_b: end_pair.1,
            is_overlap: true,
        },
    ])
}

fn refine_pair(a: CubicBez, b: CubicBez, mut ta: f64, mut tb: f64) -> (f64, f64, f64) {
    let da_curve = a.deriv();
    let db_curve = b.deriv();
    let mut best_ta = ta;
    let mut best_tb = tb;
    let mut best_d = a.eval(ta).distance(b.eval(tb));

    // Quadratic-convergence 2D Newton-Raphson on F(ta, tb) = a(ta) - b(tb) = 0.
    // Handles shallow calligraphy crossings where alternating nearest-point stalls.
    for _ in 0..16 {
        if best_d < 1e-12 {
            break;
        }
        let pa = a.eval(ta);
        let pb = b.eval(tb);
        let fx = pa.x - pb.x;
        let fy = pa.y - pb.y;
        let da = da_curve.eval(ta);
        let db = db_curve.eval(tb);
        // J = [[da.x, -db.x], [da.y, -db.y]]
        let det = -da.x * db.y + da.y * db.x;
        if det.abs() > 1e-12 {
            let dta = (fx * db.y - fy * db.x) / det;
            let dtb = (da.y * fx - da.x * fy) / det;
            let cur_d = fx.hypot(fy);
            let mut alpha = 1.0f64;
            let mut improved = false;
            while alpha >= 1.0 / 16.0 {
                let nta = (ta + alpha * dta).clamp(0.0, 1.0);
                let ntb = (tb + alpha * dtb).clamp(0.0, 1.0);
                let nd = a.eval(nta).distance(b.eval(ntb));
                if nd < cur_d {
                    ta = nta;
                    tb = ntb;
                    if nd < best_d {
                        best_d = nd;
                        best_ta = ta;
                        best_tb = tb;
                    }
                    improved = true;
                    break;
                }
                alpha *= 0.5;
            }
            if improved {
                continue;
            }
        }
        // Fallback: alternating orthogonal projection (handles exact tangency where det -> 0).
        let nb = b.nearest(a.eval(ta), 1e-10);
        let d1 = nb.distance_sq.sqrt();
        if d1 < best_d {
            best_d = d1;
            tb = nb.t.clamp(0.0, 1.0);
            best_ta = ta;
            best_tb = tb;
        }
        let na = a.nearest(b.eval(tb), 1e-10);
        let d2 = na.distance_sq.sqrt();
        if d2 < best_d {
            best_d = d2;
            ta = na.t.clamp(0.0, 1.0);
            best_ta = ta;
            best_tb = tb;
        } else if d1 >= best_d {
            break;
        }
    }
    (best_ta, best_tb, best_d)
}

fn cluster_pairs(a: CubicBez, b: CubicBez, raw: Vec<(f64, f64)>) -> Vec<IntersectionPair> {
    let mut refined: Vec<(f64, f64, f64)> = Vec::new();
    // Seed exact shared endpoints first so tangent touches collapse onto the true endpoint
    // instead of leaving a microscopic sliver next to it.
    for (ta, pt) in [(0.0, a.p0), (1.0, a.p3)] {
        let nr = b.nearest(pt, 1e-10);
        if nr.distance_sq <= INTERSECT_DIST_TOL * INTERSECT_DIST_TOL {
            refined.push((ta, nr.t.clamp(0.0, 1.0), 0.0));
        }
    }
    for (tb, pt) in [(0.0, b.p0), (1.0, b.p3)] {
        let nr = a.nearest(pt, 1e-10);
        if nr.distance_sq <= INTERSECT_DIST_TOL * INTERSECT_DIST_TOL {
            refined.push((nr.t.clamp(0.0, 1.0), tb, 0.0));
        }
    }
    for (ta, tb) in raw {
        let cand = refine_pair(a, b, ta, tb);
        if cand.2 <= INTERSECT_DIST_TOL {
            refined.push(cand);
        }
    }
    if refined.is_empty() {
        return Vec::new();
    }
    refined.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut out: Vec<(f64, f64, f64)> = Vec::new();
    for cand in refined {
        if let Some(last) = out.last_mut() {
            let pa = a.eval(last.0).distance(a.eval(cand.0));
            let pb = b.eval(last.1).distance(b.eval(cand.1));
            if pa <= 2e-2 && pb <= 2e-2 {
                // Keep closer / exact-endpoint point unless a real gap separates two close crossings.
                let mid_ta = 0.5 * (last.0 + cand.0);
                let mid_tb = 0.5 * (last.1 + cand.1);
                let mid_d = a.eval(mid_ta).distance(b.eval(mid_tb));
                if mid_d <= 2e-4 || mid_d <= last.2.max(cand.2) * 1.5 {
                    let cand_is_end = cand.0 == 0.0 || cand.0 == 1.0 || cand.1 == 0.0 || cand.1 == 1.0;
                    let last_is_end = last.0 == 0.0 || last.0 == 1.0 || last.1 == 0.0 || last.1 == 1.0;
                    if (cand_is_end && !last_is_end) || (cand_is_end == last_is_end && cand.2 < last.2) {
                        *last = cand;
                    }
                    continue;
                }
            }
        }
        out.push(cand);
    }
    out.into_iter()
        .map(|(t_a, t_b, _)| IntersectionPair {
            t_a,
            t_b,
            is_overlap: false,
        })
        .collect()
}

fn intersect_mono_segs(a: &MonoSeg, b: &MonoSeg) -> Result<Vec<IntersectionPair>, String> {
    if !a.overlaps_bbox(b, BBOX_PAD) {
        return Ok(Vec::new());
    }
    match (a.straight, b.straight) {
        (true, true) => Ok(intersect_lines(a.curve.p0, a.curve.p3, b.curve.p0, b.curve.p3)),
        (false, true) => Ok(intersect_cubic_line(a.curve, b.curve.p0, b.curve.p3)),
        (true, false) => Ok(intersect_cubic_line(b.curve, a.curve.p0, a.curve.p3)
            .into_iter()
            .map(|p| IntersectionPair {
                t_a: p.t_b,
                t_b: p.t_a,
                is_overlap: p.is_overlap,
            })
            .collect()),
        (false, false) => {
            if let Some(overlap) = check_cubic_overlap(a.curve, b.curve) {
                return Ok(overlap);
            }
            let mut stack = vec![(0.0f64, 1.0f64, 0.0f64, 1.0f64, 0u8)];
            let mut raw = Vec::new();
            let mut iters = 0usize;
            while let Some((ta0, ta1, tb0, tb1, depth)) = stack.pop() {
                iters += 1;
                if iters > 8000 {
                    return Err(
                        "cubic intersection subdivision budget exhausted (8000 iterations)".into(),
                    );
                }
                let sa = a.curve.subsegment(ta0..ta1);
                let sb = b.curve.subsegment(tb0..tb1);
                if !curve_bbox_overlap(sa, sb, 1e-8) {
                    continue;
                }
                let ea = curve_extent(sa);
                let eb = curve_extent(sb);
                if depth >= 30 || (ea <= 1e-6 && eb <= 1e-6) {
                    let ta = 0.5 * (ta0 + ta1);
                    let tb = 0.5 * (tb0 + tb1);
                    // Skip near-duplicate raw hits from the same tangent cluster.
                    if !raw.iter().any(|&(ra, rb): &(f64, f64)| {
                        (ra - ta).abs() < 1e-4 && (rb - tb).abs() < 1e-4
                    }) {
                        raw.push((ta, tb));
                    }
                    continue;
                }
                if ea >= eb {
                    let mid = 0.5 * (ta0 + ta1);
                    stack.push((ta0, mid, tb0, tb1, depth + 1));
                    stack.push((mid, ta1, tb0, tb1, depth + 1));
                } else {
                    let mid = 0.5 * (tb0 + tb1);
                    stack.push((ta0, ta1, tb0, mid, depth + 1));
                    stack.push((ta0, ta1, mid, tb1, depth + 1));
                }
            }
            Ok(cluster_pairs(a.curve, b.curve, raw))
        }
    }
}

/// Convert input contours into a flat list of `(x, y)`-monotone non-degenerate subsegments.
fn build_monotone_segs(contours: &[CubicContour]) -> Vec<MonoSeg> {
    let mut out = Vec::new();
    for (ci, contour) in contours.iter().enumerate() {
        let Some(first) = contour.segments.first() else {
            continue;
        };
        let n = contour.segments.len();
        for (si, seg) in contour.segments.iter().enumerate() {
            let c = seg.to_kurbo();
            if is_point_degenerate(c, ZERO_LEN_TOL) {
                continue;
            }
            for part in split_cubic_monotone(c, MONOTONE_T_TOL) {
                if !is_point_degenerate(part, ZERO_LEN_TOL) {
                    out.push(MonoSeg::new(ci, si, part));
                }
            }
        }
        // Implicit closing edge if contour has a small unclosed gap.
        let last = contour.segments[n - 1].p3;
        if last.distance(first.p0) > ZERO_LEN_TOL {
            let close = CubicSegment::from_line(last, first.p0).to_kurbo();
            out.push(MonoSeg::new(ci, n, close));
        }
    }
    out
}

#[derive(Clone, Copy)]
struct OutgoingRay {
    angle: f64,
    curvature: f64,
}

fn outgoing_ray(seg: &CubicSegment, from_start: bool) -> Option<OutgoingRay> {
    let (p0, p1, p2, p3) = if from_start {
        (seg.p0.to_kurbo(), seg.p1.to_kurbo(), seg.p2.to_kurbo(), seg.p3.to_kurbo())
    } else {
        (seg.p3.to_kurbo(), seg.p2.to_kurbo(), seg.p1.to_kurbo(), seg.p0.to_kurbo())
    };
    let d1 = [p1 - p0, p2 - p0, p3 - p0]
        .into_iter()
        .find(|v| v.hypot() > 1e-12)?;
    let v1 = 3.0 * (p1 - p0);
    let v2 = 6.0 * ((p2 - p1) - (p1 - p0));
    let v1_len = v1.hypot();
    let curvature = if v1_len > 1e-12 {
        v1.cross(v2) / (v1_len * v1_len * v1_len)
    } else {
        0.0
    };
    Some(OutgoingRay {
        angle: d1.y.atan2(d1.x),
        curvature,
    })
}

fn ray_order_from(base: OutgoingRay, r: OutgoingRay) -> Option<(u8, f64)> {
    let d = (r.angle - base.angle).rem_euclid(std::f64::consts::TAU);
    if d <= 1e-9 || d >= std::f64::consts::TAU - 1e-9 {
        let dk = r.curvature - base.curvature;
        if dk.abs() <= 1e-12 {
            None
        } else if dk > 0.0 {
            Some((0, r.curvature))
        } else {
            Some((2, r.curvature))
        }
    } else {
        Some((1, d))
    }
}

fn rays_interleave(a_in: OutgoingRay, a_out: OutgoingRay, b_in: OutgoingRay, b_out: OutgoingRay) -> bool {
    let (Some(ao), Some(bi), Some(bo)) = (
        ray_order_from(a_in, a_out),
        ray_order_from(a_in, b_in),
        ray_order_from(a_in, b_out),
    ) else {
        return false;
    };
    let cmp_key = |x: (u8, f64), y: (u8, f64)| x.0.cmp(&y.0).then_with(|| x.1.total_cmp(&y.1));
    if cmp_key(bi, ao).is_eq() || cmp_key(bo, ao).is_eq() {
        return false;
    }
    let bi_inside = cmp_key(bi, ao).is_lt();
    let bo_inside = cmp_key(bo, ao).is_lt();
    bi_inside != bo_inside
}

fn contour_vertex_at(
    contour: &CubicContour,
    seg_idx: usize,
    pt: KPoint,
) -> Option<(usize, OutgoingRay, OutgoingRay)> {
    let n = contour.segments.len();
    if n == 0 || seg_idx >= n {
        return None;
    }
    let seg = &contour.segments[seg_idx];
    let (vert_idx, prev_idx, next_idx) = if pt.distance(seg.p0.to_kurbo()) <= VERTEX_SNAP_TOL {
        (seg_idx, (seg_idx + n - 1) % n, seg_idx)
    } else if pt.distance(seg.p3.to_kurbo()) <= VERTEX_SNAP_TOL {
        ((seg_idx + 1) % n, seg_idx, (seg_idx + 1) % n)
    } else {
        return None;
    };
    let r_in = outgoing_ray(&contour.segments[prev_idx], false)?;
    let r_out = outgoing_ray(&contour.segments[next_idx], true)?;
    Some((vert_idx, r_in, r_out))
}

/// Detect proper crossings, interior tangent touches, and overlapping intervals across contours.
/// Fails closed with a sentinel intersection if cubic subdivision exhausts its budget; prefer
/// [`try_find_self_intersections`] when callers handle `PathOpsResult`.
pub fn find_self_intersections(contours: &[CubicContour]) -> Vec<SelfIntersection> {
    match try_find_self_intersections(contours) {
        Ok(hits) => hits,
        Err(_) => vec![SelfIntersection {
            contour_a: 0,
            seg_a: 0,
            contour_b: 0,
            seg_b: 0,
            point: Point::new(0.0, 0.0),
            is_overlap: true,
        }],
    }
}

/// Fallible variant of [`find_self_intersections`] that surfaces numerical degeneracy errors
/// instead of returning partial intersection sets.
pub fn try_find_self_intersections(contours: &[CubicContour]) -> PathOpsResult<Vec<SelfIntersection>> {
    let segs = build_monotone_segs(contours);
    let mut order: Vec<usize> = (0..segs.len()).collect();
    order.sort_by(|&i, &j| segs[i].min_x.total_cmp(&segs[j].min_x));

    let mut active: Vec<usize> = Vec::new();
    let mut hits = Vec::new();

    for &idx in &order {
        let cur = &segs[idx];
        active.retain(|&aid| segs[aid].max_x + BBOX_PAD >= cur.min_x);
        for &aid in &active {
            let other = &segs[aid];
            let pairs = intersect_mono_segs(other, cur).map_err(|reason| PathOpsError::Degeneracy {
                reason,
                diagnostics: diagnostics(contours, FillRule::NonZero, "find_self_intersections"),
            })?;
            if pairs.is_empty() {
                continue;
            }
            let same_contour = other.contour_idx == cur.contour_idx;
            let same_seg = same_contour && other.seg_idx == cur.seg_idx;
            let any_overlap = pairs.iter().any(|p| p.is_overlap);

            for p in pairs {
                let pt_a = other.curve.eval(p.t_a);
                let pt_b = cur.curve.eval(p.t_b);
                let mid = Point::new(0.5 * (pt_a.x + pt_b.x), 0.5 * (pt_a.y + pt_b.y));
                let a_end = pt_a.distance(other.curve.p0) <= VERTEX_SNAP_TOL
                    || pt_a.distance(other.curve.p3) <= VERTEX_SNAP_TOL;
                let b_end = pt_b.distance(cur.curve.p0) <= VERTEX_SNAP_TOL
                    || pt_b.distance(cur.curve.p3) <= VERTEX_SNAP_TOL;
                // Check shared endpoints: only skip exact legitimate splits/adjacent vertices
                // and non-crossing pinches; report true crossings via cyclic ray order.
                if !any_overlap && a_end && b_end {
                    if same_seg {
                        continue;
                    }
                    let va = contour_vertex_at(&contours[other.contour_idx], other.seg_idx, pt_a);
                    let vb = contour_vertex_at(&contours[cur.contour_idx], cur.seg_idx, pt_b);
                    if let (Some((ia, a_in, a_out)), Some((ib, b_in, b_out))) = (va, vb) {
                        if same_contour && ia == ib {
                            continue;
                        }
                        if !rays_interleave(a_in, a_out, b_in, b_out) {
                            continue;
                        }
                    } else if !same_contour {
                        continue;
                    }
                }
                // Check if two monotone sub-pieces of the same original cubic share only their split point.
                if !any_overlap && same_seg && (p.t_a <= 1e-4 || p.t_a >= 1.0 - 1e-4) && (p.t_b <= 1e-4 || p.t_b >= 1.0 - 1e-4) {
                    continue;
                }
                hits.push(SelfIntersection {
                    contour_a: other.contour_idx,
                    seg_a: other.seg_idx,
                    contour_b: cur.contour_idx,
                    seg_b: cur.seg_idx,
                    point: mid,
                    is_overlap: p.is_overlap,
                });
            }
        }
        active.push(idx);
    }
    Ok(hits)
}

/// Canonical undirected edge between `u <= v`, curve always oriented `u -> v`.
struct CanonicalEdge {
    u: usize,
    v: usize,
    curve: CubicBez,
    /// Net multiplicity along `u -> v` (positive means input traversed `u -> v`).
    delta: i32,
}

#[derive(Clone, Copy)]
struct HalfEdge {
    origin: usize,
    target: usize,
    curve: CubicBez,
    /// Winding jump `w(left) - w(right)` when crossing this half-edge from right to left.
    delta: i32,
    twin: usize,
    face: usize,
}

fn curves_coincident(a: CubicBez, b: CubicBez, tol: f64) -> bool {
    for t in [0.25, 0.5, 0.75] {
        if a.eval(t).distance(b.eval(t)) > tol {
            return false;
        }
    }
    true
}

fn reverse_cubic(c: CubicBez) -> CubicBez {
    CubicBez::new(c.p3, c.p2, c.p1, c.p0)
}

fn departure_tangent(c: CubicBez) -> kurbo::Vec2 {
    for candidate in [c.p1 - c.p0, c.p2 - c.p0, c.p3 - c.p0] {
        let len = candidate.hypot();
        if len > 1e-12 {
            return candidate / len;
        }
    }
    kurbo::Vec2::new(1.0, 0.0)
}

fn point_at_radius(c: CubicBez, origin: KPoint, r: f64) -> KPoint {
    let mut lo = 0.0f64;
    let mut hi = 1.0f64;
    if c.p3.distance(origin) <= r {
        return c.p3;
    }
    for _ in 0..32 {
        let mid = 0.5 * (lo + hi);
        if c.eval(mid).distance(origin) < r {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    c.eval(0.5 * (lo + hi))
}

/// Compare two outgoing half-edges from the same origin in CCW order `[0, 2π)`.
fn cmp_outgoing(a: &HalfEdge, b: &HalfEdge) -> std::cmp::Ordering {
    let ta = departure_tangent(a.curve);
    let tb = departure_tangent(b.curve);
    let angle = |v: kurbo::Vec2| {
        let mut ang = v.y.atan2(v.x);
        if ang < 0.0 {
            ang += std::f64::consts::TAU;
        }
        ang
    };
    let aa = angle(ta);
    let ab = angle(tb);
    let diff = (aa - ab).abs();
    if diff > 1e-6 && (std::f64::consts::TAU - diff) > 1e-6 {
        return aa.total_cmp(&ab);
    }
    // Tangent tie-breaker: walk outward along small radii and compare angular offset.
    let origin = a.curve.p0;
    let max_r = a.curve.p3.distance(origin).min(b.curve.p3.distance(origin));
    if max_r <= 1e-10 {
        return std::cmp::Ordering::Equal;
    }
    for frac in [1e-4, 1e-3, 5e-3, 2e-2, 0.08, 0.25, 0.5, 0.85] {
        let r = (max_r * frac).max(1e-8).min(max_r);
        let pa = point_at_radius(a.curve, origin, r) - origin;
        let pb = point_at_radius(b.curve, origin, r) - origin;
        let cross = pa.cross(pb);
        if cross.abs() > 1e-12 * pa.hypot() * pb.hypot() {
            // If angles straddle the +x branch cut (one ~0, one ~2π), cross < 0 means a is near 0 < b near 2π.
            if aa < 1e-3 && ab > std::f64::consts::TAU - 1e-3 {
                return std::cmp::Ordering::Less;
            }
            if ab < 1e-3 && aa > std::f64::consts::TAU - 1e-3 {
                return std::cmp::Ordering::Greater;
            }
            return if cross > 0.0 {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            };
        }
    }
    aa.total_cmp(&ab)
}

/// Exact winding contribution of a single `(x, y)`-monotone cubic for a ray cast left from `p`.
fn monotone_cubic_winding(c: CubicBez, p: KPoint) -> i32 {
    let start = c.p0;
    let end = c.p3;
    let sign = if end.y > start.y {
        if p.y < start.y || p.y >= end.y {
            return 0;
        }
        -1
    } else if end.y < start.y {
        if p.y < end.y || p.y >= start.y {
            return 0;
        }
        1
    } else {
        return 0;
    };
    let min_x = c.p0.x.min(c.p1.x).min(c.p2.x).min(c.p3.x);
    let max_x = c.p0.x.max(c.p1.x).max(c.p2.x).max(c.p3.x);
    if p.x < min_x {
        return 0;
    }
    if p.x >= max_x {
        return sign;
    }
    let mut lo = 0.0f64;
    let mut hi = 1.0f64;
    let ascending = end.y > start.y;
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        let ym = c.eval(mid).y;
        if (ascending && ym < p.y) || (!ascending && ym > p.y) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let x = c.eval(0.5 * (lo + hi)).x;
    if p.x >= x {
        sign
    } else {
        0
    }
}

/// Disjoint-set union for connected components.
struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb] = ra;
        }
    }
}

fn diagnostics(contours: &[CubicContour], fill_rule: FillRule, stage: &str) -> CleanupDiagnostics {
    CleanupDiagnostics {
        codepoint: None,
        input_contours: contours.len(),
        input_segments: contours.iter().map(|c| c.segments.len()).sum(),
        input_fill_rule: fill_rule,
        input_bbox: contours
            .iter()
            .filter_map(CubicContour::bbox)
            .reduce(llmfont_core::BBox::union),
        stage: stage.to_string(),
    }
}

fn build_split_segments(
    segs: &[MonoSeg],
    contours: &[CubicContour],
    fill_rule: FillRule,
) -> PathOpsResult<Vec<CubicBez>> {
    let mut splits: Vec<Vec<f64>> = vec![vec![0.0, 1.0]; segs.len()];
    let mut order: Vec<usize> = (0..segs.len()).collect();
    order.sort_by(|&i, &j| segs[i].min_x.total_cmp(&segs[j].min_x));
    let mut active: Vec<usize> = Vec::new();

    for &idx in &order {
        let cur = &segs[idx];
        active.retain(|&aid| segs[aid].max_x + BBOX_PAD >= cur.min_x);
        for &aid in &active {
            let pairs =
                intersect_mono_segs(&segs[aid], cur).map_err(|reason| PathOpsError::Degeneracy {
                    reason,
                    diagnostics: diagnostics(contours, fill_rule, "build_split_segments"),
                })?;
            for pair in pairs {
                let ca = segs[aid].curve;
                if pair.t_a > 0.0
                    && pair.t_a < 1.0
                    && ca.eval(pair.t_a).distance(ca.p0) > VERTEX_SNAP_TOL * 0.25
                    && ca.eval(pair.t_a).distance(ca.p3) > VERTEX_SNAP_TOL * 0.25
                {
                    splits[aid].push(pair.t_a);
                }
                let cb = cur.curve;
                if pair.t_b > 0.0
                    && pair.t_b < 1.0
                    && cb.eval(pair.t_b).distance(cb.p0) > VERTEX_SNAP_TOL * 0.25
                    && cb.eval(pair.t_b).distance(cb.p3) > VERTEX_SNAP_TOL * 0.25
                {
                    splits[idx].push(pair.t_b);
                }
            }
        }
        active.push(idx);
    }

    let mut pieces = Vec::new();
    for (seg, mut ts) in segs.iter().zip(splits) {
        ts.sort_by(f64::total_cmp);
        let mut kept: Vec<f64> = Vec::with_capacity(ts.len());
        for t in ts {
            if let Some(&prev) = kept.last() {
                if t == prev {
                    continue;
                }
                if t < 1.0
                    && seg.curve.eval(t).distance(seg.curve.eval(prev)) <= VERTEX_SNAP_TOL * 0.25
                {
                    continue;
                }
            }
            kept.push(t);
        }
        if kept.last().is_none_or(|&t| t < 1.0) {
            kept.push(1.0);
        }
        for w in kept.windows(2) {
            let sub = seg.curve.subsegment(w[0]..w[1]);
            if !is_point_degenerate(sub, ZERO_LEN_TOL) {
                pieces.push(sub);
            }
        }
    }
    Ok(pieces)
}

/// Split any edge whose interior passes within `VERTEX_SNAP_TOL` of an existing snapped vertex.
fn split_edges_at_vertices(pieces: Vec<CubicBez>, vtable: &mut VertexTable) -> Vec<CubicBez> {
    let mut out = Vec::with_capacity(pieces.len());
    for c in pieces {
        let min_x = c.p0.x.min(c.p1.x).min(c.p2.x).min(c.p3.x) - VERTEX_SNAP_TOL;
        let max_x = c.p0.x.max(c.p1.x).max(c.p2.x).max(c.p3.x) + VERTEX_SNAP_TOL;
        let min_y = c.p0.y.min(c.p1.y).min(c.p2.y).min(c.p3.y) - VERTEX_SNAP_TOL;
        let max_y = c.p0.y.max(c.p1.y).max(c.p2.y).max(c.p3.y) + VERTEX_SNAP_TOL;

        let gx0 = (min_x * vtable.inv_tol).floor() as i64;
        let gx1 = (max_x * vtable.inv_tol).floor() as i64;
        let gy0 = (min_y * vtable.inv_tol).floor() as i64;
        let gy1 = (max_y * vtable.inv_tol).floor() as i64;
        // Avoid pathological bucket sweeps on huge curves with small tolerance.
        let cells = (gx1 - gx0 + 1).saturating_mul(gy1 - gy0 + 1);
        let mut ts = Vec::new();
        if cells <= 4096 {
            for gx in gx0..=gx1 {
                for gy in gy0..=gy1 {
                    if let Some(list) = vtable.buckets.get(&(gx, gy)) {
                        for &vid in list {
                            let pt = vtable.points[vid];
                            if pt.x < min_x || pt.x > max_x || pt.y < min_y || pt.y > max_y {
                                continue;
                            }
                            if pt.distance(c.p0) <= VERTEX_SNAP_TOL
                                || pt.distance(c.p3) <= VERTEX_SNAP_TOL
                            {
                                continue;
                            }
                            let nr = c.nearest(pt, 1e-6);
                            if nr.distance_sq <= VERTEX_SNAP_TOL * VERTEX_SNAP_TOL
                                && nr.t > 0.0
                                && nr.t < 1.0
                            {
                                ts.push(nr.t);
                            }
                        }
                    }
                }
            }
        } else {
            for &pt in &vtable.points {
                if pt.x < min_x || pt.x > max_x || pt.y < min_y || pt.y > max_y {
                    continue;
                }
                if pt.distance(c.p0) <= VERTEX_SNAP_TOL || pt.distance(c.p3) <= VERTEX_SNAP_TOL {
                    continue;
                }
                let nr = c.nearest(pt, 1e-6);
                if nr.distance_sq <= VERTEX_SNAP_TOL * VERTEX_SNAP_TOL
                    && nr.t > 0.0
                    && nr.t < 1.0
                {
                    ts.push(nr.t);
                }
            }
        }
        if ts.is_empty() {
            out.push(c);
            continue;
        }
        ts.sort_by(f64::total_cmp);
        let mut kept = vec![0.0];
        for t in ts {
            if t <= 0.0 || t >= 1.0 {
                continue;
            }
            let pt = c.eval(t);
            if pt.distance(c.p0) <= VERTEX_SNAP_TOL * 0.25
                || pt.distance(c.p3) <= VERTEX_SNAP_TOL * 0.25
            {
                continue;
            }
            if let Some(&prev) = kept.last() {
                if pt.distance(c.eval(prev)) <= VERTEX_SNAP_TOL * 0.25 {
                    continue;
                }
            }
            kept.push(t);
        }
        kept.push(1.0);
        for w in kept.windows(2) {
            let sub = c.subsegment(w[0]..w[1]);
            if !is_point_degenerate(sub, ZERO_LEN_TOL) {
                out.push(sub);
            }
        }
    }
    out
}

/// Run sweep-line planarization and Non-Zero / EvenOdd union, returning CW-outer / CCW-inner contours.
pub fn boolean_union(
    contours: &[CubicContour],
    fill_rule: FillRule,
) -> PathOpsResult<Vec<CubicContour>> {
    for (ci, contour) in contours.iter().enumerate() {
        for (si, seg) in contour.segments.iter().enumerate() {
            if !seg.is_finite() {
                return Err(PathOpsError::NonFinite {
                    contour_index: ci,
                    detail: format!("segment {si} contains NaN or Inf"),
                });
            }
        }
    }
    if contours.is_empty() {
        return Err(PathOpsError::EmptyOutline);
    }

    let first_err = match boolean_union_core(contours, fill_rule) {
        Ok(res) => return Ok(res),
        Err(err) => err,
    };

    // Never mask subdivision-budget exhaustion on pathological cubic inputs.
    if !matches!(
        &first_err,
        PathOpsError::Degeneracy { diagnostics, .. }
            if matches!(
                diagnostics.stage.as_str(),
                "winding_bfs" | "planar_faces" | "boundary_trace"
            )
    ) {
        return Err(first_err);
    }

    // Deterministic sub-0.005-UPM rigid per-contour micro-shift breaks near-tangent
    // inter-contour degeneracies while preserving intra-contour shape (<< 1/200 of i16 unit).
    for eps in [1e-4, 5e-4, 1.5e-3, 4e-3] {
        let perturbed = perturb_contours_deterministic(contours, eps);
        if let Ok(res) = boolean_union_core(&perturbed, fill_rule) {
            if is_clean_union_result(&res) {
                return Ok(res);
            }
        }
    }

    Err(first_err)
}

fn perturb_contours_deterministic(contours: &[CubicContour], eps: f64) -> Vec<CubicContour> {
    contours
        .iter()
        .enumerate()
        .map(|(ci, contour)| {
            // Skip contour 0 so single-contour outlines stay completely unshifted.
            if ci == 0 {
                return contour.clone();
            }
            let angle = (ci as f64) * 2.399_963_229_728_653; // golden angle radians
            let dx = eps * angle.cos();
            let dy = eps * angle.sin();
            let shift = |p: Point| Point::new(p.x + dx, p.y + dy);
            let segs = contour
                .segments
                .iter()
                .map(|s| CubicSegment::new(shift(s.p0), shift(s.p1), shift(s.p2), shift(s.p3)))
                .collect();
            CubicContour::new(segs)
        })
        .collect()
}

fn is_clean_union_result(contours: &[CubicContour]) -> bool {
    if contours.is_empty() || !contours.iter().all(|c| c.is_finite() && !c.is_empty()) {
        return false;
    }
    matches!(try_find_self_intersections(contours), Ok(hits) if hits.is_empty())
}

fn boolean_union_core(
    contours: &[CubicContour],
    fill_rule: FillRule,
) -> PathOpsResult<Vec<CubicContour>> {
    let mono_segs = build_monotone_segs(contours);
    if mono_segs.is_empty() {
        return Err(PathOpsError::EmptyOutline);
    }

    // Step 1: Split monotone cubics at all sweep-line intersections.
    let split_pieces = build_split_segments(&mono_segs, contours, fill_rule)?;

    // Step 2: Snap endpoints into a spatial vertex table and split any T-junction interiors.
    let mut vtable = VertexTable::new(VERTEX_SNAP_TOL);
    for c in &split_pieces {
        vtable.intern(c.p0);
        vtable.intern(c.p3);
    }
    let snapped_pieces = split_edges_at_vertices(split_pieces, &mut vtable);

    // Step 3: Canonicalize & merge coincident edges summing signed winding delta `dw`.
    let mut edge_map: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    let mut edges: Vec<CanonicalEdge> = Vec::new();
    for c in snapped_pieces {
        let u_raw = vtable.intern(c.p0);
        let v_raw = vtable.intern(c.p3);
        let anchored = reanchor_cubic(c, vtable.points[u_raw], vtable.points[v_raw]);
        if u_raw == v_raw {
            // Drop collapsed self-loops inside VERTEX_SNAP_TOL.
            let max_d = [anchored.p1, anchored.p2]
                .into_iter()
                .map(|p| p.distance(vtable.points[u_raw]))
                .fold(0.0f64, f64::max);
            if max_d <= VERTEX_SNAP_TOL * 2.0 {
                continue;
            }
        }
        let (u, v, canon_curve, dir) = if u_raw <= v_raw {
            (u_raw, v_raw, anchored, 1i32)
        } else {
            (v_raw, u_raw, reverse_cubic(anchored), -1i32)
        };
        let bucket = edge_map.entry((u, v)).or_default();
        if let Some(&eid) = bucket
            .iter()
            .find(|&&eid| curves_coincident(edges[eid].curve, canon_curve, COINCIDENT_TOL))
        {
            edges[eid].delta += dir;
        } else {
            let eid = edges.len();
            edges.push(CanonicalEdge {
                u,
                v,
                curve: canon_curve,
                delta: dir,
            });
            bucket.push(eid);
        }
    }

    // Retain only edges with non-zero net winding jump (delta == 0 edges never separate differing fills).
    let active_edges: Vec<CanonicalEdge> = edges.into_iter().filter(|e| e.delta != 0).collect();
    if active_edges.is_empty() {
        return Err(PathOpsError::EmptyOutline);
    }

    // Step 4: Build DCEL half-edges & sort outgoing half-edges CCW around every vertex.
    let mut half_edges: Vec<HalfEdge> = Vec::with_capacity(active_edges.len() * 2);
    let mut outgoing: Vec<Vec<usize>> = vec![Vec::new(); vtable.points.len()];
    let mut uf = UnionFind::new(vtable.points.len());

    for e in &active_edges {
        let h_fwd = half_edges.len();
        let h_rev = h_fwd + 1;
        half_edges.push(HalfEdge {
            origin: e.u,
            target: e.v,
            curve: e.curve,
            delta: e.delta,
            twin: h_rev,
            face: usize::MAX,
        });
        half_edges.push(HalfEdge {
            origin: e.v,
            target: e.u,
            curve: reverse_cubic(e.curve),
            delta: -e.delta,
            twin: h_fwd,
            face: usize::MAX,
        });
        outgoing[e.u].push(h_fwd);
        outgoing[e.v].push(h_rev);
        uf.union(e.u, e.v);
    }

    for list in &mut outgoing {
        list.sort_by(|&a, &b| cmp_outgoing(&half_edges[a], &half_edges[b]));
    }

    // Map each half-edge to its position in its origin's sorted outgoing ring.
    let mut out_pos = vec![0usize; half_edges.len()];
    for list in &outgoing {
        for (pos, &hid) in list.iter().enumerate() {
            out_pos[hid] = pos;
        }
    }

    // Step 5: Trace planar faces (walking with face on the LEFT: next(h) = prev_outgoing(target(h), twin(h))).
    let mut faces: Vec<Vec<usize>> = Vec::new();
    let mut face_areas: Vec<f64> = Vec::new();
    let mut face_comp: Vec<usize> = Vec::new();

    for start in 0..half_edges.len() {
        if half_edges[start].face != usize::MAX {
            continue;
        }
        let fid = faces.len();
        let mut cycle = Vec::new();
        let mut cur = start;
        let mut area = 0.0f64;
        let max_steps = half_edges.len() + 1;
        for _ in 0..max_steps {
            half_edges[cur].face = fid;
            cycle.push(cur);
            area += kurbo::BezPath::from_iter([
                kurbo::PathEl::MoveTo(half_edges[cur].curve.p0),
                kurbo::PathEl::CurveTo(
                    half_edges[cur].curve.p1,
                    half_edges[cur].curve.p2,
                    half_edges[cur].curve.p3,
                ),
            ])
            .area();
            let twin = half_edges[cur].twin;
            let ring = &outgoing[half_edges[cur].target];
            let pos = out_pos[twin];
            let prev = if pos == 0 { ring.len() - 1 } else { pos - 1 };
            cur = ring[prev];
            if cur == start {
                break;
            }
        }
        if cur != start {
            return Err(PathOpsError::Degeneracy {
                reason: "non-closing planar face cycle".into(),
                diagnostics: diagnostics(contours, fill_rule, "planar_faces"),
            });
        }
        face_comp.push(uf.find(half_edges[start].origin));
        faces.push(cycle);
        face_areas.push(area);
    }

    // Step 6: Group edges & faces by connected component; find each component's outer face.
    let mut comp_outer: HashMap<usize, (usize, f64)> = HashMap::new();
    for (fid, &area) in face_areas.iter().enumerate() {
        let comp = face_comp[fid];
        match comp_outer.get(&comp) {
            Some(&(_, best_area)) if area >= best_area => {}
            _ => {
                comp_outer.insert(comp, (fid, area));
            }
        }
    }
    let mut comp_edges: HashMap<usize, Vec<usize>> = HashMap::new();
    for (ei, e) in active_edges.iter().enumerate() {
        comp_edges.entry(uf.find(e.u)).or_default().push(ei);
    }

    // Compute exact integer winding of every face via external raycast + intra-component BFS.
    let mut face_winding: Vec<Option<i32>> = vec![None; faces.len()];
    let mut comp_list: Vec<usize> = comp_outer.keys().copied().collect();
    comp_list.sort_unstable();

    let mut used_analytical_winding = false;
    let mut bfs_conflict: Option<String> = None;
    'comp_loop: for &comp in &comp_list {
        let (outer_fid, _) = comp_outer[&comp];
        let sample_pt = outer_probe_point(&faces[outer_fid], &half_edges, &comp_edges, comp, &active_edges);
        let mut ext_w = 0i32;
        for (&other_comp, edge_ids) in &comp_edges {
            if other_comp == comp {
                continue;
            }
            for &ei in edge_ids {
                let e = &active_edges[ei];
                ext_w += e.delta * monotone_cubic_winding(e.curve, sample_pt);
            }
        }

        let mut queue = VecDeque::new();
        face_winding[outer_fid] = Some(ext_w);
        queue.push_back(outer_fid);
        while let Some(fid) = queue.pop_front() {
            let wf = face_winding[fid].unwrap();
            for &hid in &faces[fid] {
                let h = half_edges[hid];
                let nbr = half_edges[h.twin].face;
                // w(left = fid) - w(right = nbr) = h.delta => w(nbr) = w(fid) - h.delta.
                let expected = wf - h.delta;
                if let Some(existing) = face_winding[nbr] {
                    if existing != expected {
                        bfs_conflict = Some(format!(
                            "inconsistent planar winding on face {nbr}: {existing} vs {expected}"
                        ));
                        break 'comp_loop;
                    }
                } else {
                    face_winding[nbr] = Some(expected);
                    queue.push_back(nbr);
                }
            }
        }
    }

    if let Some(reason) = bfs_conflict {
        // Fallback: evaluate exact topological winding of each face directly against the
        // original closed monotone input contours at interior left-normal sample points.
        match compute_faces_winding_analytical(&faces, &half_edges, &mono_segs) {
            Some(recovered) => {
                face_winding = recovered.into_iter().map(Some).collect();
                used_analytical_winding = true;
            }
            None => {
                return Err(PathOpsError::Degeneracy {
                    reason,
                    diagnostics: diagnostics(contours, fill_rule, "winding_bfs"),
                });
            }
        }
    }

    let is_filled = |fid: usize| -> bool {
        let w = face_winding[fid].unwrap_or(0);
        match fill_rule {
            FillRule::NonZero => w != 0,
            FillRule::EvenOdd => w.abs() % 2 == 1,
        }
    };

    // Step 7: Keep boundary half-edges oriented with empty on LEFT and filled on RIGHT
    // (produces TrueType CW outer / CCW inner directly).
    let mut kept_flag = vec![false; half_edges.len()];
    for (hid, h) in half_edges.iter().enumerate() {
        let f_left = h.face;
        let f_right = half_edges[h.twin].face;
        if f_left != f_right && !is_filled(f_left) && is_filled(f_right) {
            kept_flag[hid] = true;
        }
    }

    // Step 8: Trace simple closed contours turning toward the filled side at pinch vertices.
    let mut used = vec![false; half_edges.len()];
    let mut result = Vec::new();
    for start in 0..half_edges.len() {
        if !kept_flag[start] || used[start] {
            continue;
        }
        let mut loop_hes = Vec::new();
        let mut cur = start;
        let mut closed = false;
        for _ in 0..=half_edges.len() {
            if used[cur] {
                break;
            }
            used[cur] = true;
            loop_hes.push(cur);
            let target = half_edges[cur].target;
            let twin = half_edges[cur].twin;
            let ring = &outgoing[target];
            let pos = out_pos[twin];
            let mut chosen = None;
            // Advance CCW from twin to hug the filled region on the right.
            for step in 1..=ring.len() {
                let cand = ring[(pos + step) % ring.len()];
                if kept_flag[cand] && !used[cand] {
                    chosen = Some(cand);
                    break;
                }
            }
            if let Some(next_h) = chosen {
                if next_h == start {
                    closed = true;
                    break;
                }
                cur = next_h;
            } else {
                if half_edges[cur].target == half_edges[start].origin {
                    closed = true;
                }
                break;
            }
        }
        if !closed || loop_hes.is_empty() {
            return Err(PathOpsError::Degeneracy {
                reason: "boundary loop failed to close".into(),
                diagnostics: diagnostics(contours, fill_rule, "boundary_trace"),
            });
        }
        // Split any loop that visits an intermediate vertex twice (e.g. touching holes).
        for sub_loop in split_pinched_loop(loop_hes, &half_edges) {
            let segs: Vec<CubicSegment> = sub_loop
                .into_iter()
                .map(|hid| from_kurbo_cubic(half_edges[hid].curve))
                .collect();
            let contour = CubicContour::new(segs);
            let area = contour.signed_area();
            if area.is_finite() && area.abs() > MIN_CONTOUR_AREA {
                result.push(contour);
            }
        }
    }

    if result.is_empty() {
        return Err(PathOpsError::EmptyOutline);
    }
    if used_analytical_winding && !is_clean_union_result(&result) {
        return Err(PathOpsError::Degeneracy {
            reason: "analytical winding recovery yielded self-intersecting outline".into(),
            diagnostics: diagnostics(contours, fill_rule, "winding_bfs"),
        });
    }
    Ok(result)
}

fn outer_probe_point(
    cycle: &[usize],
    half_edges: &[HalfEdge],
    comp_edges: &HashMap<usize, Vec<usize>>,
    own_comp: usize,
    active_edges: &[CanonicalEdge],
) -> KPoint {
    // Pick the leftmost midpoint on `outer_fid`, nudged slightly along its left (outward) normal
    // so the external raycast avoids lying right on a crossing or tangent edge of another component.
    let mut best = half_edges[cycle[0]].curve;
    for &hid in cycle {
        let c = half_edges[hid].curve;
        if c.eval(0.5).x < best.eval(0.5).x {
            best = c;
        }
    }
    let mid = best.eval(0.5);
    let tan = best.deriv().eval(0.5);
    let len = tan.x.hypot(tan.y);
    if len <= 1e-9 {
        return mid;
    }
    let n = kurbo::Vec2::new(-tan.y / len, tan.x / len);
    let mut min_dist = f64::INFINITY;
    for (&other_comp, eids) in comp_edges {
        if other_comp == own_comp {
            continue;
        }
        for &ei in eids {
            let d = active_edges[ei].curve.nearest(mid, 1e-6).distance_sq.sqrt();
            if d > 1e-8 {
                min_dist = min_dist.min(d);
            }
        }
    }
    let step = if min_dist.is_finite() {
        (min_dist * 0.25).clamp(1e-5, 0.5)
    } else {
        0.5
    };
    mid + n * step
}

fn compute_faces_winding_analytical(
    faces: &[Vec<usize>],
    half_edges: &[HalfEdge],
    mono_segs: &[MonoSeg],
) -> Option<Vec<i32>> {
    let mut out = Vec::with_capacity(faces.len());
    for cycle in faces {
        // Pick up to 4 longest boundary half-edges to maximize clearance from degenerate corners.
        let mut ranked: Vec<(f64, usize)> = cycle
            .iter()
            .copied()
            .map(|hid| {
                let c = half_edges[hid].curve;
                let approx_len = c.p0.distance(c.p3)
                    + c.p0.distance(c.p1)
                    + c.p1.distance(c.p2)
                    + c.p2.distance(c.p3);
                (approx_len, hid)
            })
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut chosen: Option<i32> = None;
        for &(len_score, hid) in ranked.iter().take(4) {
            if len_score <= 1e-6 {
                continue;
            }
            let c = half_edges[hid].curve;
            let mid = c.eval(0.5);
            let tan = c.deriv().eval(0.5);
            let tan_len = tan.x.hypot(tan.y);
            if tan_len <= 1e-9 {
                continue;
            }
            // In Y-up space, face lies strictly to the LEFT of the directed half-edge.
            let n = kurbo::Vec2::new(-tan.y / tan_len, tan.x / tan_len);

            // Compute distance to the nearest non-coincident segment along the normal vicinity
            // so the probe point sits strictly inside the face even inside thin slits.
            let mut min_other_dist = f64::INFINITY;
            for seg in mono_segs {
                if seg.curve.nearest(mid, 1e-6).distance_sq <= 1e-8 {
                    continue;
                }
                let d_sq = seg.curve.nearest(mid, 1e-5).distance_sq;
                if d_sq > 1e-8 {
                    min_other_dist = min_other_dist.min(d_sq.sqrt());
                }
            }
            let step = if min_other_dist.is_finite() {
                (min_other_dist * 0.25).clamp(1e-5, 1.0)
            } else {
                0.5
            };
            let probe = mid + n * step;
            let min_probe_d = mono_segs
                .iter()
                .map(|seg| seg.curve.nearest(probe, 1e-6).distance_sq)
                .fold(f64::INFINITY, f64::min)
                .sqrt();
            if min_probe_d <= 1e-6 {
                continue;
            }
            let w: i32 = mono_segs
                .iter()
                .map(|seg| monotone_cubic_winding(seg.curve, probe))
                .sum();
            chosen = Some(w);
            break;
        }
        out.push(chosen?);
    }
    Some(out)
}

fn split_pinched_loop(loop_hes: Vec<usize>, half_edges: &[HalfEdge]) -> Vec<Vec<usize>> {
    let mut stack: Vec<usize> = Vec::new();
    let mut seen: HashMap<usize, usize> = HashMap::new();
    let mut out = Vec::new();
    for hid in loop_hes {
        let v = half_edges[hid].origin;
        if let Some(&start_idx) = seen.get(&v) {
            let sub: Vec<usize> = stack.drain(start_idx..).collect();
            for &sh in &sub {
                seen.remove(&half_edges[sh].origin);
            }
            if !sub.is_empty() {
                out.push(sub);
            }
        }
        seen.insert(v, stack.len());
        stack.push(hid);
    }
    if !stack.is_empty() {
        out.push(stack);
    }
    out
}
