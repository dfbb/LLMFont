use kurbo::{CubicBez, ParamCurve, Point as KPoint, QuadBez};
use llmfont_core::{CanonicalGlyph, CubicContour, CubicSegment, Point};
use serde::{Deserialize, Serialize};

use crate::error::{TtfError, TtfResult};

const SQRT_3_OVER_36: f64 = 0.048_112_522_432_468_816;
const MAX_SPLINE_SEGS: usize = 8;
const MAX_SPLIT_DEPTH: u32 = 8;
const LINE_TOL: f64 = 1e-3;
const BOUND_SUBDIV_DEPTH: u32 = 6;

/// Configuration for pure-Rust cubic-to-quadratic (`cu2qu`) conversion.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Cu2QuConfig {
    /// Maximum allowed floating-point geometric error in font units (default `1.0` at `1000 UPM`).
    pub max_error: f64,
}

impl Default for Cu2QuConfig {
    fn default() -> Self {
        Self { max_error: 1.0 }
    }
}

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

/// Convert a `CanonicalGlyph` into TrueType integer-quantized quadratic contours.
pub fn convert_glyph_to_quad(glyph: &CanonicalGlyph, max_error: f64) -> TtfResult<QuadGlyph> {
    validate_max_error(max_error)?;
    let mut contours = Vec::with_capacity(glyph.contours().len());
    let mut worst = 0.0_f64;
    for contour in glyph.contours() {
        let (q_contour, err) = cubic_to_quad_contour_inner(contour, max_error, Some(glyph.codepoint()))?;
        let orig_area = contour.signed_area();
        if q_contour.points.len() < 2 {
            return Err(TtfError::Cu2Qu(format!(
                "contour collapsed to {} point(s) during i16 quantization for U+{:04X} (orig_area={orig_area:.6}, orig_segs={})",
                q_contour.points.len(),
                glyph.codepoint() as u32,
                contour.segments.len()
            )));
        }
        let decoded = decode_quad_contour_to_cubic(&q_contour.points)?;
        let decoded_area: f64 = decoded.iter().map(|c| c.signed_area().abs()).sum();
        if decoded_area <= 1e-6 {
            return Err(TtfError::Cu2Qu(format!(
                "contour collapsed to zero area ({decoded_area:.6}) during i16 quantization for U+{:04X} (orig_area={orig_area:.6}, orig_segs={}, q_pts={:?})",
                glyph.codepoint() as u32,
                contour.segments.len(),
                q_contour.points
            )));
        }
        worst = worst.max(err);
        contours.push(q_contour);
    }
    Ok(QuadGlyph {
        contours,
        max_error: worst,
    })
}

/// Convert a single closed cubic Bézier contour into a TrueType quadratic contour
/// with implied on-curve midpoints and `i16`-quantized coordinates.
/// Returns `(contour, max_deviation_after_quantization)`.
pub fn cubic_to_quad_contour(
    contour: &CubicContour,
    max_error: f64,
) -> TtfResult<(QuadContour, f64)> {
    validate_max_error(max_error)?;
    cubic_to_quad_contour_inner(contour, max_error, None)
}

fn validate_max_error(max_error: f64) -> TtfResult<()> {
    if !max_error.is_finite() || max_error <= 0.0 {
        return Err(TtfError::Cu2Qu(format!(
            "max_error must be finite and > 0, got {max_error}"
        )));
    }
    Ok(())
}

fn cubic_to_quad_contour_inner(
    contour: &CubicContour,
    max_error: f64,
    codepoint: Option<char>,
) -> TtfResult<(QuadContour, f64)> {
    if contour.segments.is_empty() {
        return Err(TtfError::Cu2Qu("cannot convert empty contour".into()));
    }

    let mut points = Vec::with_capacity(contour.segments.len() * 3);
    let mut max_err = 0.0_f64;

    let first_start = round_point_i16(contour.segments[0].p0, codepoint)?;
    points.push(QuadPoint {
        x: first_start.0,
        y: first_start.1,
        on_curve: true,
    });

    for (idx, seg) in contour.segments.iter().enumerate() {
        let start_idx = points.len() - 1;
        let cubic = seg.to_kurbo();
        let end_i16 = round_point_i16(seg.p3, codepoint)?;
        let is_last = idx + 1 == contour.segments.len();

        if is_effectively_line(&cubic, max_error.min(LINE_TOL)) {
            if !is_last {
                points.push(QuadPoint {
                    x: end_i16.0,
                    y: end_i16.1,
                    on_curve: true,
                });
            }
            let p0 = KPoint::new(f64::from(points[start_idx].x), f64::from(points[start_idx].y));
            let p3 = if is_last {
                KPoint::new(f64::from(points[0].x), f64::from(points[0].y))
            } else {
                KPoint::new(f64::from(end_i16.0), f64::from(end_i16.1))
            };
            max_err = max_err.max(cubic_vs_line_max_error(&cubic, p0, p3));
            continue;
        }

        let mut emitted = Vec::new();
        convert_cubic_recursive(&cubic, max_error, 0, &mut emitted)?;
        let mut cursor = points[start_idx];
        let piece_count = emitted.len();
        for (p_idx, (sub_cubic, off_pts, on_end)) in emitted.into_iter().enumerate() {
            let mut q_offs = Vec::with_capacity(off_pts.len());
            for off in off_pts {
                let (x, y) = round_point_i16(Point::new(off.x, off.y), codepoint)?;
                let qp = QuadPoint {
                    x,
                    y,
                    on_curve: false,
                };
                q_offs.push(qp);
                points.push(qp);
            }
            let piece_end = if let Some(on) = on_end {
                let (x, y) = round_point_i16(Point::new(on.x, on.y), codepoint)?;
                let qp = QuadPoint {
                    x,
                    y,
                    on_curve: true,
                };
                points.push(qp);
                qp
            } else {
                let qp = QuadPoint {
                    x: end_i16.0,
                    y: end_i16.1,
                    on_curve: true,
                };
                if p_idx + 1 == piece_count && !is_last {
                    points.push(qp);
                }
                if is_last && p_idx + 1 == piece_count {
                    points[0]
                } else {
                    qp
                }
            };
            let start_k = KPoint::new(f64::from(cursor.x), f64::from(cursor.y));
            let end_k = KPoint::new(f64::from(piece_end.x), f64::from(piece_end.y));
            if q_offs.is_empty() {
                max_err = max_err.max(cubic_vs_line_max_error(&sub_cubic, start_k, end_k));
            } else {
                let sub_cubics = split_uniform_cubics(&sub_cubic, q_offs.len());
                let mut q_start = start_k;
                for (i, qo) in q_offs.iter().enumerate() {
                    let qo_k = KPoint::new(f64::from(qo.x), f64::from(qo.y));
                    let q_end = if i + 1 == q_offs.len() {
                        end_k
                    } else {
                        let next_k = KPoint::new(f64::from(q_offs[i + 1].x), f64::from(q_offs[i + 1].y));
                        qo_k.midpoint(next_k)
                    };
                    let quad = QuadBez::new(q_start, qo_k, q_end);
                    max_err = max_err.max(cubic_vs_quad_upper_bound(
                        &sub_cubics[i],
                        &quad,
                        max_error + 0.75,
                        0,
                    ));
                    q_start = q_end;
                }
            }
            cursor = piece_end;
        }
        if piece_count == 0 {
            let end_pt = if is_last {
                points[0]
            } else {
                let qp = QuadPoint {
                    x: end_i16.0,
                    y: end_i16.1,
                    on_curve: true,
                };
                points.push(qp);
                qp
            };
            let p0 = KPoint::new(f64::from(points[start_idx].x), f64::from(points[start_idx].y));
            let p3 = KPoint::new(f64::from(end_pt.x), f64::from(end_pt.y));
            max_err = max_err.max(cubic_vs_line_max_error(&cubic, p0, p3));
        }
    }

    // Remove consecutive duplicate on-curve points (preserving contour closure and sharp corners).
    let deduped = collapse_duplicate_on_curves(points);
    Ok((QuadContour { points: deduped }, max_err))
}

/// Convert a single cubic Bézier into one or more G1 quadratic splines.
/// Each entry holds `(source_subcubic, off_curve_points, optional_trailing_on_curve_split_point)`.
/// The final entry always has `None` for the trailing point because the caller supplies `p3`.
fn convert_cubic_recursive(
    cubic: &CubicBez,
    max_error: f64,
    depth: u32,
    out: &mut Vec<(CubicBez, Vec<KPoint>, Option<KPoint>)>,
) -> TtfResult<()> {
    if is_effectively_line(cubic, max_error) {
        out.push((*cubic, Vec::new(), None));
        return Ok(());
    }

    for n in 1..=MAX_SPLINE_SEGS {
        if let Some(offs) = approximate_cubic_with_spline(cubic, n) {
            if spline_max_error(cubic, &offs, max_error) <= max_error {
                out.push((*cubic, offs, None));
                return Ok(());
            }
        }
    }

    if depth >= MAX_SPLIT_DEPTH {
        let offs = approximate_cubic_with_spline(cubic, MAX_SPLINE_SEGS)
            .unwrap_or_else(|| vec![single_quad_control(cubic)]);
        let err = spline_max_error(cubic, &offs, max_error);
        if err > max_error {
            return Err(TtfError::Cu2Qu(format!(
                "failed to satisfy max_error {max_error} after {MAX_SPLIT_DEPTH} splits (upper bound {err:.4})"
            )));
        }
        out.push((*cubic, offs, None));
        return Ok(());
    }

    let (left, right) = cubic.subdivide();
    let mut left_out = Vec::new();
    convert_cubic_recursive(&left, max_error, depth + 1, &mut left_out)?;
    if let Some((_, _, trailing)) = left_out.last_mut() {
        *trailing = Some(left.p3);
    } else {
        left_out.push((left, Vec::new(), Some(left.p3)));
    }
    out.extend(left_out);
    convert_cubic_recursive(&right, max_error, depth + 1, out)
}

fn single_quad_control(c: &CubicBez) -> KPoint {
    KPoint::new(
        (3.0 * (c.p1.x + c.p2.x) - (c.p0.x + c.p3.x)) * 0.25,
        (3.0 * (c.p1.y + c.p2.y) - (c.p0.y + c.p3.y)) * 0.25,
    )
}

fn single_quad_error_bound(c: &CubicBez) -> f64 {
    let dx = c.p0.x - 3.0 * c.p1.x + 3.0 * c.p2.x - c.p3.x;
    let dy = c.p0.y - 3.0 * c.p1.y + 3.0 * c.p2.y - c.p3.y;
    SQRT_3_OVER_36 * dx.hypot(dy)
}

fn is_effectively_line(c: &CubicBez, tol: f64) -> bool {
    let vx = c.p3.x - c.p0.x;
    let vy = c.p3.y - c.p0.y;
    let len_sq = vx * vx + vy * vy;
    if len_sq <= 1e-12 {
        return c.p1.distance(c.p0) <= tol && c.p2.distance(c.p0) <= tol;
    }
    for p in [c.p1, c.p2] {
        let wx = p.x - c.p0.x;
        let wy = p.y - c.p0.y;
        let proj = (wx * vx + wy * vy) / len_sq;
        if !(-1e-6..=1.0 + 1e-6).contains(&proj) {
            return false;
        }
        let cross = (wx * vy - wy * vx).abs() / len_sq.sqrt();
        if cross > tol {
            return false;
        }
    }
    true
}

/// Build an `n`-segment uniform quadratic B-spline with implied on-curve midpoints
/// matching `c(0)`, `c(1)`, and the endpoint tangents `c'(0)`, `c'(1)`.
fn approximate_cubic_with_spline(c: &CubicBez, n: usize) -> Option<Vec<KPoint>> {
    if n == 1 {
        let q = single_quad_control(c);
        return (q.x.is_finite() && q.y.is_finite()).then(|| vec![q]);
    }

    let sub_cubics = split_uniform_cubics(c, n);
    let q0 = KPoint::new(
        sub_cubics[0].p0.x + 1.5 * (sub_cubics[0].p1.x - sub_cubics[0].p0.x),
        sub_cubics[0].p0.y + 1.5 * (sub_cubics[0].p1.y - sub_cubics[0].p0.y),
    );
    let q_last = KPoint::new(
        sub_cubics[n - 1].p3.x + 1.5 * (sub_cubics[n - 1].p2.x - sub_cubics[n - 1].p3.x),
        sub_cubics[n - 1].p3.y + 1.5 * (sub_cubics[n - 1].p2.y - sub_cubics[n - 1].p3.y),
    );

    let mut offs = vec![KPoint::ZERO; n];
    offs[0] = q0;
    offs[n - 1] = q_last;

    if n >= 3 {
        // Minimize sum_{i=0}^{n-2} ||Q_i + Q_{i+1} - 2 * D_i||^2 with Q_0 and Q_{n-1} fixed.
        // Normal equations yield a symmetric positive definite tridiagonal matrix (2 diag, 1 off).
        let m = n - 2;
        let d: Vec<KPoint> = (0..n - 1).map(|i| sub_cubics[i].p3).collect();
        let mut rhs_x = vec![0.0; m];
        let mut rhs_y = vec![0.0; m];
        for k in 0..m {
            rhs_x[k] = 2.0 * (d[k].x + d[k + 1].x);
            rhs_y[k] = 2.0 * (d[k].y + d[k + 1].y);
        }
        rhs_x[0] -= q0.x;
        rhs_y[0] -= q0.y;
        rhs_x[m - 1] -= q_last.x;
        rhs_y[m - 1] -= q_last.y;

        let sol_x = solve_tridiagonal_2_1(&rhs_x);
        let sol_y = solve_tridiagonal_2_1(&rhs_y);
        for k in 0..m {
            offs[k + 1] = KPoint::new(sol_x[k], sol_y[k]);
        }
    }

    if offs.iter().all(|p| p.x.is_finite() && p.y.is_finite()) {
        Some(offs)
    } else {
        None
    }
}

fn split_uniform_cubics(c: &CubicBez, n: usize) -> Vec<CubicBez> {
    let mut out = Vec::with_capacity(n);
    let mut rem = *c;
    for i in 0..n - 1 {
        let frac = 1.0 / (n - i) as f64;
        let (left, right) = split_cubic_at(&rem, frac);
        out.push(left);
        rem = right;
    }
    out.push(rem);
    out
}

fn split_cubic_at(c: &CubicBez, t: f64) -> (CubicBez, CubicBez) {
    let p01 = c.p0.lerp(c.p1, t);
    let p12 = c.p1.lerp(c.p2, t);
    let p23 = c.p2.lerp(c.p3, t);
    let p012 = p01.lerp(p12, t);
    let p123 = p12.lerp(p23, t);
    let p0123 = p012.lerp(p123, t);
    (
        CubicBez::new(c.p0, p01, p012, p0123),
        CubicBez::new(p0123, p123, p23, c.p3),
    )
}

/// Solve the SPD tridiagonal system with main diagonal `2` and off-diagonals `1`.
fn solve_tridiagonal_2_1(rhs: &[f64]) -> Vec<f64> {
    let m = rhs.len();
    let mut c_prime = vec![0.0; m];
    let mut d_prime = vec![0.0; m];

    c_prime[0] = 0.5;
    d_prime[0] = rhs[0] * 0.5;
    for i in 1..m {
        let denom = 2.0 - c_prime[i - 1];
        c_prime[i] = if i + 1 < m { 1.0 / denom } else { 0.0 };
        d_prime[i] = (rhs[i] - d_prime[i - 1]) / denom;
    }

    let mut x = vec![0.0; m];
    x[m - 1] = d_prime[m - 1];
    for i in (0..m - 1).rev() {
        x[i] = d_prime[i] - c_prime[i] * x[i + 1];
    }
    x
}

fn spline_max_error(cubic: &CubicBez, offs: &[KPoint], target_tol: f64) -> f64 {
    if offs.len() == 1 {
        return single_quad_error_bound(cubic);
    }
    let sub_cubics = split_uniform_cubics(cubic, offs.len());
    let mut worst = 0.0_f64;
    let mut start = cubic.p0;
    for (i, off) in offs.iter().enumerate() {
        let end = if i + 1 == offs.len() {
            cubic.p3
        } else {
            off.midpoint(offs[i + 1])
        };
        let quad = QuadBez::new(start, *off, end);
        worst = worst.max(cubic_vs_quad_upper_bound(&sub_cubics[i], &quad, target_tol, 0));
        start = end;
    }
    worst
}

fn quad_hull_max(c: &CubicBez, q: &QuadBez) -> f64 {
    let e1 = KPoint::new((q.p0.x + 2.0 * q.p1.x) / 3.0, (q.p0.y + 2.0 * q.p1.y) / 3.0);
    let e2 = KPoint::new((2.0 * q.p1.x + q.p2.x) / 3.0, (2.0 * q.p1.y + q.p2.y) / 3.0);
    c.p0.distance(q.p0)
        .max(c.p1.distance(e1))
        .max(c.p2.distance(e2))
        .max(c.p3.distance(q.p2))
}

/// Provable Bernstein convex-hull upper bound on `sup_{t in [0,1]} ||c(t) - q(t)||`.
/// Subdivides when the initial hull bound exceeds `target_tol` and the midpoint lower bound
/// does not already reject the candidate.
fn cubic_vs_quad_upper_bound(c: &CubicBez, q: &QuadBez, target_tol: f64, depth: u32) -> f64 {
    let hull = quad_hull_max(c, q);
    if hull <= target_tol || depth >= BOUND_SUBDIV_DEPTH {
        return hull;
    }
    if c.eval(0.5).distance(q.eval(0.5)) > target_tol {
        return hull;
    }
    let (cl, cr) = c.subdivide();
    let (ql, qr) = q.subdivide();
    cubic_vs_quad_upper_bound(&cl, &ql, target_tol, depth + 1)
        .max(cubic_vs_quad_upper_bound(&cr, &qr, target_tol, depth + 1))
}

/// Provable convex-hull upper bound on `sup_{t in [0,1]} dist(c(t), segment(p0, p3))`.
fn cubic_vs_line_max_error(c: &CubicBez, p0: KPoint, p3: KPoint) -> f64 {
    let vx = p3.x - p0.x;
    let vy = p3.y - p0.y;
    let len_sq = vx * vx + vy * vy;
    [c.p0, c.p1, c.p2, c.p3]
        .into_iter()
        .map(|pc| {
            if len_sq <= 1e-12 {
                pc.distance(p0)
            } else {
                let proj = (((pc.x - p0.x) * vx + (pc.y - p0.y) * vy) / len_sq).clamp(0.0, 1.0);
                pc.distance(KPoint::new(p0.x + proj * vx, p0.y + proj * vy))
            }
        })
        .fold(0.0_f64, f64::max)
}

fn collapse_duplicate_on_curves(points: Vec<QuadPoint>) -> Vec<QuadPoint> {
    let mut out: Vec<QuadPoint> = Vec::with_capacity(points.len());
    for pt in points {
        if let Some(last) = out.last() {
            if last.on_curve && pt.on_curve && last.x == pt.x && last.y == pt.y {
                continue;
            }
        }
        out.push(pt);
    }
    while out.len() > 1 {
        let first = out[0];
        let last = *out.last().unwrap();
        if first.on_curve && last.on_curve && first.x == last.x && first.y == last.y {
            out.pop();
        } else {
            break;
        }
    }
    out
}

fn round_point_i16(pt: Point, codepoint: Option<char>) -> TtfResult<(i16, i16)> {
    let x = round_coord_i16(pt.x, codepoint)?;
    let y = round_coord_i16(pt.y, codepoint)?;
    Ok((x, y))
}

fn round_coord_i16(v: f64, codepoint: Option<char>) -> TtfResult<i16> {
    if !v.is_finite() {
        return Err(TtfError::CoordinateOutOfRange {
            codepoint,
            value: v,
        });
    }
    let rounded = v.round();
    if rounded < f64::from(i16::MIN) || rounded > f64::from(i16::MAX) {
        return Err(TtfError::CoordinateOutOfRange {
            codepoint,
            value: v,
        });
    }
    Ok(rounded as i16)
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
