use std::collections::HashMap;

use kurbo::{Point as KPoint, Vec2};
use llmfont_core::{
    CubicContour, CubicSegment, FillRule, GrayBitmap, Point, RawOutline, CANONICAL_ASCENDER,
    CANONICAL_UPEM, HAN_ADVANCE_WIDTH, MIN_CONTOUR_AREA,
};
use llmfont_img::NormalizedSampleImage;
use serde::{Deserialize, Serialize};

use crate::error::{VecError, VecResult};
use crate::pipeline::{VectorizeMode, VectorizerBackend};

const ISO_LEVEL: f64 = 127.5;
const MAX_FIT_DEPTH: usize = 16;
const MAX_REPARAM_ITERS: usize = 4;

/// Tuning parameters for native pure-Rust geometric contour tracing and cubic fitting.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GeometricConfig {
    /// Maximum allowed fitting deviation (input sample pixels) during Schneider cubic fitting.
    pub fit_tolerance_px: f64,
    /// Multi-scale turning angle threshold (radians) above which a vertex is anchored as a corner.
    pub corner_angle_rad: f64,
    /// Arc-length neighborhood (pixels) used for corner detection and tangent estimation.
    pub corner_window_px: f64,
    /// Use `sample.gray` inside mask-constrained bounds for sub-pixel edge interpolation.
    pub use_gray_subpixel: bool,
    /// Minimum absolute contour area (square pixels); smaller degenerate loops are dropped.
    pub min_contour_area_px: f64,
}

impl Default for GeometricConfig {
    fn default() -> Self {
        Self {
            fit_tolerance_px: 0.75,
            corner_angle_rad: 0.75,
            corner_window_px: 4.5,
            use_gray_subpixel: true,
            min_contour_area_px: 0.25,
        }
    }
}

impl GeometricConfig {
    pub fn validate(&self) -> VecResult<()> {
        if !self.fit_tolerance_px.is_finite() || self.fit_tolerance_px <= 0.0 {
            return Err(VecError::InvalidConfig(format!(
                "fit_tolerance_px must be finite and > 0, got {}",
                self.fit_tolerance_px
            )));
        }
        if !self.corner_angle_rad.is_finite()
            || !(0.0..=std::f64::consts::PI).contains(&self.corner_angle_rad)
        {
            return Err(VecError::InvalidConfig(format!(
                "corner_angle_rad must be in [0, PI], got {}",
                self.corner_angle_rad
            )));
        }
        if !self.corner_window_px.is_finite() || self.corner_window_px < 1.0 {
            return Err(VecError::InvalidConfig(format!(
                "corner_window_px must be finite and >= 1.0, got {}",
                self.corner_window_px
            )));
        }
        if !self.min_contour_area_px.is_finite() || self.min_contour_area_px < 0.0 {
            return Err(VecError::InvalidConfig(format!(
                "min_contour_area_px must be finite and >= 0, got {}",
                self.min_contour_area_px
            )));
        }
        Ok(())
    }
}

/// Path B native pure-Rust geometric vectorizer (marching squares + corner detection + Schneider cubics).
#[derive(Debug, Clone, Default)]
pub struct GeometricVectorizer {
    config: GeometricConfig,
}

impl GeometricVectorizer {
    pub fn new(config: GeometricConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &GeometricConfig {
        &self.config
    }

    /// Trace a grayscale bitmap directly to a `RawOutline` without fabricating preprocessing diagnostics.
    pub fn vectorize_gray_bitmap(
        &self,
        bitmap: &GrayBitmap,
        codepoint: char,
    ) -> VecResult<RawOutline> {
        self.trace_bitmaps_to_raw_outline(
            bitmap.width,
            bitmap.height,
            bitmap,
            bitmap,
            codepoint,
            "",
            0,
        )
    }

    pub(crate) fn trace_to_raw_outline(
        &self,
        sample: &NormalizedSampleImage,
        codepoint: char,
        source_id: &str,
        rank: u32,
    ) -> VecResult<RawOutline> {
        self.trace_bitmaps_to_raw_outline(
            sample.width,
            sample.height,
            &sample.mask,
            &sample.gray,
            codepoint,
            source_id,
            rank,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn trace_bitmaps_to_raw_outline(
        &self,
        width: u32,
        height: u32,
        mask: &GrayBitmap,
        gray: &GrayBitmap,
        codepoint: char,
        source_id: &str,
        rank: u32,
    ) -> VecResult<RawOutline> {
        self.config.validate()?;
        if width == 0 || height == 0 {
            return Err(VecError::SourceUnusable {
                source_id: source_id.to_string(),
                rank,
                reason: "sample dimensions must be non-zero".into(),
            });
        }
        let expected_len = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| VecError::SourceUnusable {
                source_id: source_id.to_string(),
                rank,
                reason: "sample dimensions overflow".into(),
            })?;
        if mask.width != width || mask.height != height || mask.pixels.len() != expected_len {
            return Err(VecError::SourceUnusable {
                source_id: source_id.to_string(),
                rank,
                reason: "sample mask dimensions or buffer length mismatch".into(),
            });
        }
        if mask.ink_count(128) == 0 {
            return Err(VecError::SourceUnusable {
                source_id: source_id.to_string(),
                rank,
                reason: "sample foreground mask is empty".into(),
            });
        }

        let field = build_scalar_field(width, height, mask, gray, self.config.use_gray_subpixel);
        let loops = trace_marching_squares(&field, width as usize + 2, height as usize + 2);

        let min_area_upm = {
            let sx = CANONICAL_UPEM / f64::from(width);
            let sy = CANONICAL_UPEM / f64::from(height);
            (self.config.min_contour_area_px * sx * sy).max(MIN_CONTOUR_AREA)
        };

        let mut contours = Vec::new();
        for raw_loop in loops {
            let pts = clean_closed_polyline(&raw_loop);
            if pts.len() < 3 {
                continue;
            }
            if polygon_area_abs(&pts) < self.config.min_contour_area_px {
                continue;
            }
            let segs_px = fit_closed_contour(&pts, &self.config);
            if segs_px.is_empty() {
                continue;
            }
            let contour = to_canonical_contour(&segs_px, width, height);
            if !contour.is_empty() && contour.signed_area().abs() > min_area_upm {
                contours.push(contour);
            }
        }

        if contours.is_empty() {
            return Err(VecError::VectorizationFailed {
                source_id: source_id.to_string(),
                rank,
                reason: "contour tracing produced no valid closed contours".into(),
            });
        }

        Ok(RawOutline::new(
            Some(codepoint),
            contours,
            FillRule::NonZero,
            Some(HAN_ADVANCE_WIDTH),
        ))
    }
}

impl VectorizerBackend for GeometricVectorizer {
    fn mode(&self) -> VectorizeMode {
        VectorizeMode::Geometric
    }

    fn vectorize_raw(
        &self,
        sample: &NormalizedSampleImage,
        codepoint: char,
    ) -> VecResult<RawOutline> {
        self.trace_to_raw_outline(sample, codepoint, "", 0)
    }
}

fn build_scalar_field(
    width: u32,
    height: u32,
    mask: &GrayBitmap,
    gray: &GrayBitmap,
    use_gray_subpixel: bool,
) -> Vec<f64> {
    let w = width as usize;
    let h = height as usize;
    let gw = w + 2;
    let gh = h + 2;

    let gray_usable = use_gray_subpixel
        && gray.width == width
        && gray.height == height
        && gray.pixels.len() == w * h
        && mask
            .pixels
            .iter()
            .zip(gray.pixels.iter())
            .any(|(&m, &g)| m >= 128 && g >= 200);

    let mut field = vec![0.0f64; gw * gh];
    for y in 0..h {
        let row_dst = (y + 1) * gw;
        let row_src = y * w;
        for x in 0..w {
            let m = mask.pixels[row_src + x];
            let v = if gray_usable {
                let g = f64::from(gray.pixels[row_src + x]);
                if m >= 128 {
                    g.max(128.0)
                } else {
                    g.min(127.0)
                }
            } else if m >= 128 {
                255.0
            } else {
                0.0
            };
            field[row_dst + x + 1] = v;
        }
    }
    field
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum EdgeId {
    H(usize, usize),
    V(usize, usize),
}

fn interp(v0: f64, v1: f64) -> f64 {
    let denom = v1 - v0;
    if denom.abs() < 1e-12 {
        0.5
    } else {
        ((ISO_LEVEL - v0) / denom).clamp(0.0, 1.0)
    }
}

fn edge_point(edge: EdgeId, field: &[f64], gw: usize) -> KPoint {
    match edge {
        EdgeId::H(x, y) => {
            let t = interp(field[y * gw + x], field[y * gw + x + 1]);
            KPoint::new(x as f64 - 0.5 + t, y as f64 - 0.5)
        }
        EdgeId::V(x, y) => {
            let t = interp(field[y * gw + x], field[(y + 1) * gw + x]);
            KPoint::new(x as f64 - 0.5, y as f64 - 0.5 + t)
        }
    }
}

/// Extract closed Y-down polylines keeping ink (`> ISO_LEVEL`) on the LEFT
/// (which maps to Y-up CW outer contours and CCW holes).
fn trace_marching_squares(field: &[f64], gw: usize, gh: usize) -> Vec<Vec<KPoint>> {
    let mut next_edge: HashMap<EdgeId, EdgeId> = HashMap::new();
    let mut order: Vec<EdgeId> = Vec::new();

    let mut push = |from: EdgeId, to: EdgeId| {
        next_edge.insert(from, to);
        order.push(from);
    };

    for gy in 0..gh - 1 {
        let r0 = gy * gw;
        let r1 = (gy + 1) * gw;
        for gx in 0..gw - 1 {
            let tl = field[r0 + gx];
            let tr = field[r0 + gx + 1];
            let br = field[r1 + gx + 1];
            let bl = field[r1 + gx];

            let case = ((tl > ISO_LEVEL) as u8) << 3
                | ((tr > ISO_LEVEL) as u8) << 2
                | ((br > ISO_LEVEL) as u8) << 1
                | ((bl > ISO_LEVEL) as u8);

            if case == 0 || case == 15 {
                continue;
            }

            let top = EdgeId::H(gx, gy);
            let right = EdgeId::V(gx + 1, gy);
            let bottom = EdgeId::H(gx, gy + 1);
            let left = EdgeId::V(gx, gy);

            match case {
                1 => push(bottom, left),
                2 => push(right, bottom),
                3 => push(right, left),
                4 => push(top, right),
                5 => {
                    let center = 0.25 * (tl + tr + br + bl);
                    if center > ISO_LEVEL {
                        push(top, left);
                        push(bottom, right);
                    } else {
                        push(top, right);
                        push(bottom, left);
                    }
                }
                6 => push(top, bottom),
                7 => push(top, left),
                8 => push(left, top),
                9 => push(bottom, top),
                10 => {
                    let center = 0.25 * (tl + tr + br + bl);
                    if center > ISO_LEVEL {
                        push(right, top);
                        push(left, bottom);
                    } else {
                        push(left, top);
                        push(right, bottom);
                    }
                }
                11 => push(right, top),
                12 => push(left, right),
                13 => push(bottom, right),
                14 => push(left, bottom),
                _ => unreachable!(),
            }
        }
    }

    let mut visited: HashMap<EdgeId, bool> = HashMap::with_capacity(order.len());
    let mut loops = Vec::new();
    for start in order {
        if visited.contains_key(&start) {
            continue;
        }
        let mut pts = Vec::new();
        let mut cur = start;
        while visited.insert(cur, true).is_none() {
            pts.push(edge_point(cur, field, gw));
            let Some(&nxt) = next_edge.get(&cur) else {
                pts.clear();
                break;
            };
            cur = nxt;
            if cur == start {
                break;
            }
        }
        if pts.len() >= 3 {
            loops.push(pts);
        }
    }
    loops
}

fn clean_closed_polyline(raw: &[KPoint]) -> Vec<KPoint> {
    let mut dedup: Vec<KPoint> = Vec::with_capacity(raw.len());
    for &p in raw {
        if dedup
            .last()
            .is_none_or(|prev| prev.distance(p) > 1e-9)
        {
            dedup.push(p);
        }
    }
    while dedup.len() > 1 && dedup[0].distance(*dedup.last().unwrap()) <= 1e-9 {
        dedup.pop();
    }
    if dedup.len() < 3 {
        return dedup;
    }

    // Remove strictly collinear intermediate points.
    let n = dedup.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let prev = dedup[(i + n - 1) % n];
        let cur = dedup[i];
        let next = dedup[(i + 1) % n];
        let v1 = cur - prev;
        let v2 = next - cur;
        let l1 = v1.hypot();
        let l2 = v2.hypot();
        if l1 <= 1e-9 || l2 <= 1e-9 {
            continue;
        }
        let cross = v1.cross(v2).abs() / (l1 * l2);
        let dot = v1.dot(v2);
        if cross <= 1e-9 && dot > 0.0 {
            continue;
        }
        out.push(cur);
    }
    out
}

fn polygon_area_abs(pts: &[KPoint]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        sum += a.x * b.y - b.x * a.y;
    }
    0.5 * sum.abs()
}

fn cumulative_arc_lengths(pts: &[KPoint]) -> Vec<f64> {
    let n = pts.len();
    let mut cum = Vec::with_capacity(n + 1);
    cum.push(0.0);
    let mut acc = 0.0;
    for i in 0..n {
        acc += pts[i].distance(pts[(i + 1) % n]);
        cum.push(acc);
    }
    cum
}

fn sample_closed_at(pts: &[KPoint], cum: &[f64], s: f64) -> KPoint {
    let n = pts.len();
    let total = cum[n];
    if total <= 1e-12 {
        return pts[0];
    }
    let target = s.rem_euclid(total);
    let idx = match cum.binary_search_by(|v| v.total_cmp(&target)) {
        Ok(i) => i.min(n - 1),
        Err(i) => i.saturating_sub(1).min(n - 1),
    };
    let s0 = cum[idx];
    let s1 = cum[idx + 1];
    let seg_len = s1 - s0;
    if seg_len <= 1e-12 {
        pts[idx]
    } else {
        let t = ((target - s0) / seg_len).clamp(0.0, 1.0);
        pts[idx].lerp(pts[(idx + 1) % n], t)
    }
}

fn detect_corners(pts: &[KPoint], cum: &[f64], cfg: &GeometricConfig) -> Vec<usize> {
    let n = pts.len();
    let total = cum[n];
    if n < 4 || total <= 1e-6 {
        return Vec::new();
    }
    let win = (total / 10.0).clamp(1.2, cfg.corner_window_px);
    let mut angles = vec![0.0f64; n];

    for i in 0..n {
        let s = cum[i];
        let p_prev = sample_closed_at(pts, cum, s - win);
        let p_next = sample_closed_at(pts, cum, s + win);
        let v_in = pts[i] - p_prev;
        let v_out = p_next - pts[i];
        if v_in.hypot() <= 1e-9 || v_out.hypot() <= 1e-9 {
            continue;
        }
        angles[i] = v_in.cross(v_out).abs().atan2(v_in.dot(v_out));
    }

    let mut corners = Vec::new();
    for i in 0..n {
        let a = angles[i];
        if a < cfg.corner_angle_rad {
            continue;
        }
        let mut is_max = true;
        for j in 0..n {
            if i == j {
                continue;
            }
            let d_raw = (cum[i] - cum[j]).abs();
            let d = d_raw.min(total - d_raw);
            if d <= win && (angles[j] > a || (angles[j] == a && j < i)) {
                is_max = false;
                break;
            }
        }
        if is_max {
            corners.push(i);
        }
    }
    corners
}

fn fit_closed_contour(pts: &[KPoint], cfg: &GeometricConfig) -> Vec<CubicSegment> {
    let n = pts.len();
    let cum = cumulative_arc_lengths(pts);
    let corners = detect_corners(pts, &cum, cfg);

    let mut out = Vec::new();
    if corners.is_empty() {
        // Closed smooth contour: pick the top-leftmost vertex for determinism and keep C1 seam tangent.
        let seam = (0..n)
            .min_by(|&a, &b| {
                pts[a]
                    .x
                    .total_cmp(&pts[b].x)
                    .then_with(|| pts[a].y.total_cmp(&pts[b].y))
            })
            .unwrap_or(0);
        let mut span = Vec::with_capacity(n + 1);
        for k in 0..=n {
            span.push(pts[(seam + k) % n]);
        }
        let win = (cum[n] * 0.25).min(2.5);
        let p_prev = sample_closed_at(pts, &cum, cum[seam] - win);
        let p_next = sample_closed_at(pts, &cum, cum[seam] + win);
        let t_seam = normalize_or_default(p_next - p_prev, span[1] - span[0]);
        out.extend(fit_span(&span, t_seam, -t_seam, cfg.fit_tolerance_px));
    } else {
        for c_idx in 0..corners.len() {
            let start = corners[c_idx];
            let end = corners[(c_idx + 1) % corners.len()];
            let mut span = Vec::new();
            let mut idx = start;
            loop {
                span.push(pts[idx]);
                if idx == end && span.len() > 1 {
                    break;
                }
                idx = (idx + 1) % n;
            }
            if span.len() < 2 {
                continue;
            }
            let t_start = span_start_tangent(&span);
            let t_end = span_end_tangent(&span);
            out.extend(fit_span(&span, t_start, t_end, cfg.fit_tolerance_px));
        }
    }

    for i in 1..out.len() {
        out[i].p0 = out[i - 1].p3;
    }
    if let (Some(first), Some(last)) = (out.first().copied(), out.last_mut()) {
        last.p3 = first.p0;
    }
    out
}

fn normalize_or_default(v: Vec2, fallback: Vec2) -> Vec2 {
    let l = v.hypot();
    if l > 1e-12 {
        v / l
    } else {
        let fl = fallback.hypot();
        if fl > 1e-12 {
            fallback / fl
        } else {
            Vec2::new(1.0, 0.0)
        }
    }
}

fn span_start_tangent(span: &[KPoint]) -> Vec2 {
    let p0 = span[0];
    let mut acc = 0.0;
    let mut target = span[1];
    for w in span.windows(2) {
        acc += w[0].distance(w[1]);
        target = w[1];
        if acc >= 2.5 {
            break;
        }
    }
    normalize_or_default(target - p0, span[1] - p0)
}

fn span_end_tangent(span: &[KPoint]) -> Vec2 {
    let last = span.len() - 1;
    let pm = span[last];
    let mut acc = 0.0;
    let mut target = span[last - 1];
    for w in span.windows(2).rev() {
        acc += w[0].distance(w[1]);
        target = w[0];
        if acc >= 2.5 {
            break;
        }
    }
    normalize_or_default(target - pm, span[last - 1] - pm)
}

fn is_collinear_span(pts: &[KPoint], tol: f64) -> bool {
    let start = pts[0];
    let end = pts[pts.len() - 1];
    let d = end - start;
    let len_sq = d.hypot2();
    if len_sq <= 1e-12 {
        return false;
    }
    let len = len_sq.sqrt();
    let proj_slack = tol / len;
    for &p in &pts[1..pts.len() - 1] {
        let v = p - start;
        let perp = v.cross(d).abs() / len;
        if perp > tol {
            return false;
        }
        let proj = v.dot(d) / len_sq;
        if proj < -proj_slack || proj > 1.0 + proj_slack {
            return false;
        }
    }
    true
}

fn fit_span(pts: &[KPoint], t_hat1: Vec2, t_hat2: Vec2, fit_tol: f64) -> Vec<CubicSegment> {
    if pts.len() < 2 {
        return Vec::new();
    }
    let line_tol = (fit_tol * 0.6).min(0.45);
    if pts.len() == 2 || is_collinear_span(pts, line_tol) {
        return vec![CubicSegment::from_line(
            Point::from(pts[0]),
            Point::from(pts[pts.len() - 1]),
        )];
    }
    let mut out = Vec::new();
    let err_sq = fit_tol * fit_tol;
    fit_cubic_recursive(pts, t_hat1, t_hat2, err_sq, 0, &mut out);
    out
}

/// Philip J. Schneider's error-bounded least-squares cubic Bézier fitter (*Graphics Gems*, 1990).
fn fit_cubic_recursive(
    pts: &[KPoint],
    t_hat1: Vec2,
    t_hat2: Vec2,
    err_sq: f64,
    depth: usize,
    out: &mut Vec<CubicSegment>,
) {
    let n = pts.len();
    if n <= 2 || depth >= MAX_FIT_DEPTH {
        for w in pts.windows(2) {
            if w[0].distance(w[1]) > 1e-9 {
                out.push(CubicSegment::from_line(Point::from(w[0]), Point::from(w[1])));
            }
        }
        return;
    }

    if is_collinear_span(pts, err_sq.sqrt() * 0.6) {
        out.push(CubicSegment::from_line(
            Point::from(pts[0]),
            Point::from(pts[n - 1]),
        ));
        return;
    }

    let mut u = chord_length_parameterize(pts);
    let mut bez = generate_bezier(pts, &u, t_hat1, t_hat2);
    let (mut max_err, mut split) = compute_max_error(pts, &bez, &u);

    if max_err <= err_sq {
        out.push(to_cubic_segment(bez));
        return;
    }

    let iter_err_sq = err_sq * 4.0;
    if max_err <= iter_err_sq {
        for _ in 0..MAX_REPARAM_ITERS {
            let u_prime = reparameterize(pts, &u, &bez);
            let candidate = generate_bezier(pts, &u_prime, t_hat1, t_hat2);
            let (cand_err, cand_split) = compute_max_error(pts, &candidate, &u_prime);
            if cand_err < max_err {
                bez = candidate;
                u = u_prime;
                max_err = cand_err;
                split = cand_split;
            } else {
                break;
            }
            if max_err <= err_sq {
                out.push(to_cubic_segment(bez));
                return;
            }
        }
    }

    let split = split.clamp(1, n - 2);
    let t_center = normalize_or_default(
        pts[split - 1] - pts[split + 1],
        pts[split - 1] - pts[split],
    );
    fit_cubic_recursive(&pts[..=split], t_hat1, t_center, err_sq, depth + 1, out);
    fit_cubic_recursive(&pts[split..], -t_center, t_hat2, err_sq, depth + 1, out);
}

#[inline]
fn b0(u: f64) -> f64 {
    let t = 1.0 - u;
    t * t * t
}
#[inline]
fn b1(u: f64) -> f64 {
    let t = 1.0 - u;
    3.0 * u * t * t
}
#[inline]
fn b2(u: f64) -> f64 {
    3.0 * u * u * (1.0 - u)
}
#[inline]
fn b3(u: f64) -> f64 {
    u * u * u
}

fn eval_cubic(c: &[KPoint; 4], t: f64) -> KPoint {
    let x = b0(t) * c[0].x + b1(t) * c[1].x + b2(t) * c[2].x + b3(t) * c[3].x;
    let y = b0(t) * c[0].y + b1(t) * c[1].y + b2(t) * c[2].y + b3(t) * c[3].y;
    KPoint::new(x, y)
}

fn eval_cubic_d1(c: &[KPoint; 4], t: f64) -> Vec2 {
    let mt = 1.0 - t;
    let k0 = 3.0 * mt * mt;
    let k1 = 6.0 * mt * t;
    let k2 = 3.0 * t * t;
    (c[1] - c[0]) * k0 + (c[2] - c[1]) * k1 + (c[3] - c[2]) * k2
}

fn eval_cubic_d2(c: &[KPoint; 4], t: f64) -> Vec2 {
    let mt = 1.0 - t;
    let a = c[2] - c[1] - (c[1] - c[0]);
    let b = c[3] - c[2] - (c[2] - c[1]);
    a * (6.0 * mt) + b * (6.0 * t)
}

fn chord_length_parameterize(pts: &[KPoint]) -> Vec<f64> {
    let mut u = Vec::with_capacity(pts.len());
    u.push(0.0);
    for i in 1..pts.len() {
        u.push(u[i - 1] + pts[i].distance(pts[i - 1]));
    }
    let total = *u.last().unwrap_or(&0.0);
    if total > 1e-12 {
        for v in &mut u {
            *v /= total;
        }
    }
    u
}

fn generate_bezier(pts: &[KPoint], u: &[f64], t_hat1: Vec2, t_hat2: Vec2) -> [KPoint; 4] {
    let first = pts[0];
    let last = pts[pts.len() - 1];
    let mut c00 = 0.0;
    let mut c01 = 0.0;
    let mut c11 = 0.0;
    let mut x0 = 0.0;
    let mut x1 = 0.0;

    for (&p, &ui) in pts.iter().zip(u.iter()) {
        let a0 = t_hat1 * b1(ui);
        let a1 = t_hat2 * b2(ui);
        c00 += a0.dot(a0);
        c01 += a0.dot(a1);
        c11 += a1.dot(a1);
        let baseline = KPoint::new(
            first.x * (b0(ui) + b1(ui)) + last.x * (b2(ui) + b3(ui)),
            first.y * (b0(ui) + b1(ui)) + last.y * (b2(ui) + b3(ui)),
        );
        let tmp = p - baseline;
        x0 += a0.dot(tmp);
        x1 += a1.dot(tmp);
    }

    let det = c00 * c11 - c01 * c01;
    let seg_len = first.distance(last);
    let fallback = seg_len / 3.0;
    let (mut alpha_l, mut alpha_r) = if det.abs() > 1e-12 {
        let det_c0_x = c00 * x1 - c01 * x0;
        let det_x_c1 = x0 * c11 - x1 * c01;
        (det_x_c1 / det, det_c0_x / det)
    } else {
        (fallback, fallback)
    };

    let min_alpha = seg_len * 1e-6;
    let max_alpha = seg_len * 1.2;
    if !alpha_l.is_finite()
        || !alpha_r.is_finite()
        || alpha_l < min_alpha
        || alpha_r < min_alpha
        || alpha_l > max_alpha
        || alpha_r > max_alpha
    {
        alpha_l = fallback;
        alpha_r = fallback;
    }

    [first, first + t_hat1 * alpha_l, last + t_hat2 * alpha_r, last]
}

fn reparameterize(pts: &[KPoint], u: &[f64], bez: &[KPoint; 4]) -> Vec<f64> {
    pts.iter()
        .zip(u.iter())
        .map(|(&p, &ui)| {
            let d = eval_cubic(bez, ui) - p;
            let d1 = eval_cubic_d1(bez, ui);
            let d2 = eval_cubic_d2(bez, ui);
            let denom = d1.dot(d1) + d.dot(d2);
            if denom.abs() > 1e-12 {
                (ui - d.dot(d1) / denom).clamp(0.0, 1.0)
            } else {
                ui
            }
        })
        .collect()
}

fn compute_max_error(pts: &[KPoint], bez: &[KPoint; 4], u: &[f64]) -> (f64, usize) {
    let mut max_dist_sq = 0.0;
    let mut split = pts.len() / 2;
    for i in 1..pts.len() - 1 {
        let p = eval_cubic(bez, u[i]);
        let d_sq = (p - pts[i]).hypot2();
        if d_sq > max_dist_sq {
            max_dist_sq = d_sq;
            split = i;
        }
    }
    (max_dist_sq, split)
}

fn to_cubic_segment(bez: [KPoint; 4]) -> CubicSegment {
    CubicSegment::new(
        Point::from(bez[0]),
        Point::from(bez[1]),
        Point::from(bez[2]),
        Point::from(bez[3]),
    )
}

fn to_canonical_contour(segs_px: &[CubicSegment], width: u32, height: u32) -> CubicContour {
    let sx = CANONICAL_UPEM / f64::from(width);
    let sy = CANONICAL_UPEM / f64::from(height);
    let map = |p: Point| Point::new(p.x * sx, CANONICAL_ASCENDER - p.y * sy);
    let mut segs: Vec<CubicSegment> = segs_px
        .iter()
        .map(|s| CubicSegment::new(map(s.p0), map(s.p1), map(s.p2), map(s.p3)))
        .collect();
    for i in 1..segs.len() {
        segs[i].p0 = segs[i - 1].p3;
    }
    if let (Some(first), Some(last)) = (segs.first().copied(), segs.last_mut()) {
        last.p3 = first.p0;
    }
    CubicContour::new(segs)
}
