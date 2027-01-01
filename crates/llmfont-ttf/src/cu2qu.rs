use kurbo::{CubicBez, ParamCurve, Point as KPoint, QuadBez};
use llmfont_core::{CanonicalGlyph, CubicContour, CubicSegment, FillRule, Point};
use llmfont_pathops::{
    cleanup_contours, try_find_self_intersections, CleanupConfig, DEFAULT_MIN_CONTOUR_AREA,
    DEFAULT_MIN_SEGMENT_LEN,
};
use serde::{Deserialize, Serialize};

use crate::error::{TtfError, TtfResult};
use crate::verify::{
    contour_set_max_error, is_sub_pixel_slit, is_thin_outer_sliver, significant_contours,
    verify_counter_and_outer_retention, verify_winding_and_intersections, READBACK_CU2QU_SLACK,
};

const SQRT_3_OVER_36: f64 = 0.048_112_522_432_468_816;
const MAX_SPLINE_SEGS: usize = 8;
const MAX_SPLIT_DEPTH: u32 = 8;
const LINE_TOL: f64 = 0.25;
const BOUND_SUBDIV_DEPTH: u32 = 6;
const MAX_FLATTEN_DEPTH: u32 = 10;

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
///
/// Sub-grid slivers (`|orig_area| < DEFAULT_MIN_CONTOUR_AREA`) that collapse during
/// `i16` quantization are filtered when a non-empty primary outline remains. Any
/// post-quantization micro self-intersections are resolved via bounded cleanup and
/// local chord flattening so emitted outlines remain intersection-free.
pub fn convert_glyph_to_quad(glyph: &CanonicalGlyph, max_error: f64) -> TtfResult<QuadGlyph> {
    validate_max_error(max_error)?;
    if glyph.contours().is_empty() {
        return Ok(QuadGlyph {
            contours: Vec::new(),
            max_error: 0.0,
        });
    }

    let cp = glyph.codepoint();
    let orig_sig = significant_contours(glyph.contours());
    let (encode_src, compare_orig) = if orig_sig.is_empty() {
        (glyph.contours(), glyph.contours())
    } else {
        (orig_sig.as_slice(), orig_sig.as_slice())
    };
    let readback_bound = max_error + READBACK_CU2QU_SLACK;

    let (mut contours, mut decoded, mut worst) = match encode_glyph_contours(
        encode_src,
        max_error,
        cp,
        false,
        false,
    ) {
        Ok(res) => res,
        Err(orig_err) => {
            // Only allow dropping a collapsed ultra-thin CW outer sliver (e.g. U+6886) when
            // all >= 4.0 UPM^2, >= 1.0 UPM inner counters survive and Hausdorff deviation stays within bound.
            let Ok((q, d, err)) =
                encode_glyph_contours(encode_src, max_error, cp, false, true)
            else {
                return Err(orig_err);
            };
            if let Some(verified_err) = validate_candidate(compare_orig, &d, cp, readback_bound) {
                return Ok(QuadGlyph {
                    contours: q,
                    max_error: err.max(verified_err),
                });
            }
            if !try_find_self_intersections(&d)?.is_empty() {
                (q, d, err)
            } else {
                return Err(orig_err);
            }
        }
    };

    let hits = try_find_self_intersections(&decoded)?;
    let initial_topology_ok = verify_counter_and_outer_retention(compare_orig, &decoded, cp).is_ok()
        && verify_winding_and_intersections(&decoded, cp).is_ok();
    if !hits.is_empty() || !initial_topology_ok {
        let (repaired_q, repaired_d, repaired_err) = repair_quantized_intersections(
            encode_src,
            compare_orig,
            contours,
            decoded,
            hits,
            max_error,
            readback_bound,
            cp,
        )?;
        contours = repaired_q;
        decoded = repaired_d;
        worst = repaired_err;
    } else if contours.len() != encode_src.len() {
        let verified_err = contour_set_max_error(compare_orig, &decoded, readback_bound);
        if verified_err > readback_bound {
            return Err(TtfError::Cu2Qu(format!(
                "dropping collapsed contour exceeded error bound ({verified_err:.3} > {readback_bound:.3}) for U+{:04X}",
                cp as u32
            )));
        }
        worst = worst.max(verified_err);
    }

    verify_counter_and_outer_retention(compare_orig, &decoded, cp)?;
    verify_winding_and_intersections(&decoded, cp)?;

    Ok(QuadGlyph {
        contours,
        max_error: worst,
    })
}

fn validate_candidate(
    compare_orig: &[CubicContour],
    decoded: &[CubicContour],
    codepoint: char,
    bound: f64,
) -> Option<f64> {
    verify_counter_and_outer_retention(compare_orig, decoded, codepoint).ok()?;
    verify_winding_and_intersections(decoded, codepoint).ok()?;
    let err = contour_set_max_error(compare_orig, decoded, bound);
    (err <= bound).then_some(err)
}

fn encode_glyph_contours(
    src_contours: &[CubicContour],
    max_error: f64,
    codepoint: char,
    flatten_to_lines: bool,
    drop_collapsed_thin_outer_slivers: bool,
) -> TtfResult<(Vec<QuadContour>, Vec<CubicContour>, f64)> {
    let mut contours = Vec::with_capacity(src_contours.len());
    let mut decoded_all = Vec::with_capacity(src_contours.len());
    let mut worst = 0.0_f64;
    let mut skipped_slivers = 0usize;

    for contour in src_contours {
        let (q_contour, err) = if flatten_to_lines {
            cubic_to_polyline_quad_contour(contour, max_error, Some(codepoint))?
        } else {
            cubic_to_quad_contour_inner(contour, max_error, Some(codepoint))?
        };
        let signed_area = contour.signed_area();
        let orig_area = signed_area.abs();
        // Never silently drop a >= 4.0 UPM^2, >= 1.0 UPM CCW inner counter; only sub-4.0
        // fragments, physically unrepresentable sub-pixel slits (min(w,h) < 1.0 UPM), or thin
        // CW outer slivers/needles (rotation-invariant 2*|area|/perim < 1.0 UPM) may be skipped,
        // and caller must still pass Hausdorff error check.
        let is_exempt_artifact = drop_collapsed_thin_outer_slivers
            && (is_sub_pixel_slit(contour) || is_thin_outer_sliver(contour));
        if q_contour.points.len() < 2 {
            if orig_area < DEFAULT_MIN_CONTOUR_AREA || is_exempt_artifact {
                skipped_slivers += 1;
                continue;
            }
            return Err(TtfError::Cu2Qu(format!(
                "contour collapsed to {} point(s) during i16 quantization for U+{:04X} (orig_area={orig_area:.6}, orig_segs={})",
                q_contour.points.len(),
                codepoint as u32,
                contour.segments.len()
            )));
        }
        let decoded = decode_quad_contour_to_cubic(&q_contour.points)?;
        let decoded_area: f64 = decoded.iter().map(|c| c.signed_area().abs()).sum();
        if decoded_area <= 1e-6 {
            if orig_area < DEFAULT_MIN_CONTOUR_AREA || is_exempt_artifact {
                skipped_slivers += 1;
                continue;
            }
            return Err(TtfError::Cu2Qu(format!(
                "contour collapsed to zero area ({decoded_area:.6}) during i16 quantization for U+{:04X} (orig_area={orig_area:.6}, orig_segs={}, q_pts={:?})",
                codepoint as u32,
                contour.segments.len(),
                q_contour.points
            )));
        }
        worst = worst.max(err);
        contours.push(q_contour);
        decoded_all.extend(decoded);
    }

    if contours.is_empty() {
        return Err(TtfError::Cu2Qu(format!(
            "all {} contour(s) collapsed during i16 quantization for U+{:04X} (skipped_slivers={skipped_slivers})",
            src_contours.len(),
            codepoint as u32
        )));
    }

    Ok((contours, decoded_all, worst))
}

#[allow(clippy::too_many_arguments)]
fn repair_quantized_intersections(
    orig_contours: &[CubicContour],
    compare_orig: &[CubicContour],
    initial_quads: Vec<QuadContour>,
    initial_decoded: Vec<CubicContour>,
    initial_hits: Vec<llmfont_pathops::SelfIntersection>,
    max_error: f64,
    readback_bound: f64,
    codepoint: char,
) -> TtfResult<(Vec<QuadContour>, Vec<CubicContour>, f64)> {
    let repair_cfg = CleanupConfig {
        enable_refit: false,
        min_contour_area: DEFAULT_MIN_CONTOUR_AREA,
        min_segment_len: DEFAULT_MIN_SEGMENT_LEN,
        ..CleanupConfig::default()
    };
    let fine_tol = max_error.min(0.5);

    // Run strict `max_error` sweep first, then allow up to `readback_bound` (`max_error + 1.5`).
    let bounds: &[f64] = if (readback_bound - max_error).abs() <= 1e-9 {
        &[max_error]
    } else {
        &[max_error, readback_bound]
    };

    for &bound in bounds {
        let try_encode = |src: &[CubicContour],
                          tol: f64,
                          flatten: bool,
                          drop_thin_outer: bool|
         -> Option<(Vec<QuadContour>, Vec<CubicContour>, f64)> {
            let (q, d, _) =
                encode_glyph_contours(src, tol, codepoint, flatten, drop_thin_outer).ok()?;
            let err = validate_candidate(compare_orig, &d, codepoint, bound)?;
            Some((q, d, err))
        };

        let try_cleanup_and_encode = |src: &[CubicContour],
                                      tol: f64,
                                      flatten: bool,
                                      drop_thin_outer: bool|
         -> Option<(Vec<QuadContour>, Vec<CubicContour>, f64)> {
            let cleaned = cleanup_contours(src, FillRule::NonZero, &repair_cfg).ok()?;
            try_encode(&cleaned, tol, flatten, drop_thin_outer)
        };

        // Pass 0: retry cubic-to-quad with tighter tolerances to remove spline overshoot.
        for tight_tol in [max_error * 0.5, max_error * 0.25, 0.25] {
            if tight_tol <= 0.0 || tight_tol >= max_error {
                continue;
            }
            if let Some(ok) = try_encode(orig_contours, tight_tol, false, false) {
                return Ok(ok);
            }
        }

        // Pass 1: bounded (<= 2 UPM) greedy multi-point i16 nudge preserving winding sign & error bound.
        let (seed_decoded, seed_hits) = match try_nudge_colliding_points(
            compare_orig,
            &initial_quads,
            &initial_decoded,
            &initial_hits,
            codepoint,
            bound,
        ) {
            NudgeOutcome::Solved(solved) => return Ok(solved),
            NudgeOutcome::Partial(mut q, mut d, mut h) => {
                // Pass 1b: if a long Bézier crosses mid-span with no nearby vertex (e.g. U+7238),
                // locally De Casteljau-split the colliding segment near the hit and re-nudge.
                for _ in 0..2 {
                    let Some((split_q, split_d, split_h)) =
                        split_colliding_quad_near_hits(&q, &d, &h, codepoint)
                    else {
                        break;
                    };
                    if split_h.is_empty() {
                        if let Some(err) =
                            validate_candidate(compare_orig, &split_d, codepoint, bound)
                        {
                            return Ok((split_q, split_d, err));
                        }
                        break;
                    }
                    match try_nudge_colliding_points(
                        compare_orig,
                        &split_q,
                        &split_d,
                        &split_h,
                        codepoint,
                        bound,
                    ) {
                        NudgeOutcome::Solved(solved) => return Ok(solved),
                        NudgeOutcome::Partial(nq, nd, nh) => {
                            if nh.len() < h.len() {
                                q = nq;
                                d = nd;
                                h = nh;
                            } else {
                                break;
                            }
                        }
                    }
                }
                (d, h)
            }
        };
        let seed_subdivided = subdivide_colliding_segments(&seed_decoded, &seed_hits, fine_tol);

        // Pass 2: clean up decoded quantized curves directly (keeping quadratic encoding).
        if let Some(ok) = try_cleanup_and_encode(&seed_decoded, max_error, false, false) {
            return Ok(ok);
        }

        // Pass 3: locally subdivide colliding segments while keeping quadratic encoding
        // across all other contours (never flattening the whole glyph to polylines here).
        if let Some(ok) = try_encode(&seed_subdivided, fine_tol, false, false) {
            return Ok(ok);
        }
        if let Some(ok) = try_cleanup_and_encode(&seed_subdivided, max_error, false, false) {
            return Ok(ok);
        }

        // Pass 4: permit dropping collapsed thin CW outer repair loops (still strictly gated
        // by validate_candidate: zero self-intersections, winding, retained counters, <= bound).
        if let Some(ok) = try_cleanup_and_encode(&seed_decoded, max_error, false, true) {
            return Ok(ok);
        }
        if let Some(ok) = try_cleanup_and_encode(&seed_subdivided, max_error, false, true) {
            return Ok(ok);
        }

        // Pass 5: integer polyline escalation with bounded iterative cleanup (last resort).
        for tol in [fine_tol, max_error, 1.0] {
            if let Some(ok) = try_cleanup_and_encode(&seed_subdivided, tol, true, true) {
                return Ok(ok);
            }
        }

        let mut cur = seed_subdivided;
        for _ in 0..3 {
            let Ok(cleaned) = cleanup_contours(&cur, FillRule::NonZero, &repair_cfg) else {
                break;
            };
            if let Some(ok) = try_encode(&cleaned, fine_tol, false, true) {
                return Ok(ok);
            }
            if let Some(ok) = try_encode(&cleaned, fine_tol, true, true) {
                return Ok(ok);
            }
            let Ok((_, d, _)) = encode_glyph_contours(&cleaned, fine_tol, codepoint, true, true)
            else {
                break;
            };
            let Ok(next_hits) = try_find_self_intersections(&d) else {
                break;
            };
            if next_hits.is_empty() {
                break;
            }
            cur = subdivide_colliding_segments(&d, &next_hits, fine_tol);
        }
    }

    Err(TtfError::Cu2Qu(format!(
        "failed to repair post-quantization topology within error bound {readback_bound:.3} for U+{:04X}",
        codepoint as u32
    )))
}

const MAX_NUDGE_ITERS: usize = 16;
const MAX_CUMULATIVE_NUDGE: i16 = 2;

fn collect_nudge_candidates(
    quads: &[QuadContour],
    decoded: &[CubicContour],
    hits: &[llmfont_pathops::SelfIntersection],
) -> Vec<(usize, usize)> {
    let mut candidates: Vec<(usize, usize)> = Vec::new();
    let mut push_unique = |ci: usize, pi: usize| {
        if !candidates.contains(&(ci, pi)) {
            candidates.push((ci, pi));
        }
    };
    for hit in hits {
        for (ci, si) in [(hit.contour_a, hit.seg_a), (hit.contour_b, hit.seg_b)] {
            let Some(qc) = quads.get(ci) else { continue };
            // First target the exact QuadPoints whose coordinates lie near the colliding segment
            // endpoints / control points (covers long Bézier curves crossing at t=0.5).
            if let Some(seg) = decoded.get(ci).and_then(|c| c.segments.get(si)) {
                for anchor in [seg.p0, seg.p1, seg.p2, seg.p3] {
                    if let Some((pi, _)) = qc
                        .points
                        .iter()
                        .enumerate()
                        .min_by(|(_, a), (_, b)| {
                            let da = (f64::from(a.x) - anchor.x).powi(2)
                                + (f64::from(a.y) - anchor.y).powi(2);
                            let db = (f64::from(b.x) - anchor.x).powi(2)
                                + (f64::from(b.y) - anchor.y).powi(2);
                            da.total_cmp(&db)
                        })
                    {
                        push_unique(ci, pi);
                    }
                }
            }
            let mut ranked: Vec<(f64, usize)> = qc
                .points
                .iter()
                .enumerate()
                .map(|(pi, pt)| {
                    let dx = f64::from(pt.x) - hit.point.x;
                    let dy = f64::from(pt.y) - hit.point.y;
                    (dx * dx + dy * dy, pi)
                })
                .collect();
            ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (_, pi) in ranked.into_iter().take(4) {
                push_unique(ci, pi);
            }
        }
    }
    candidates
}

struct NudgeStep {
    hits_len: usize,
    err: f64,
    quads: Vec<QuadContour>,
    decoded: Vec<CubicContour>,
    hits: Vec<llmfont_pathops::SelfIntersection>,
}

enum NudgeOutcome {
    Solved((Vec<QuadContour>, Vec<CubicContour>, f64)),
    Partial(
        Vec<QuadContour>,
        Vec<CubicContour>,
        Vec<llmfont_pathops::SelfIntersection>,
    ),
}

fn try_nudge_colliding_points(
    compare_orig: &[CubicContour],
    quads: &[QuadContour],
    initial_decoded: &[CubicContour],
    initial_hits: &[llmfont_pathops::SelfIntersection],
    codepoint: char,
    bound: f64,
) -> NudgeOutcome {
    let orig_signs: Vec<f64> = initial_decoded
        .iter()
        .map(|c| c.signed_area().signum())
        .collect();
    let mut cur_quads = quads.to_vec();
    let mut cur_decoded = initial_decoded.to_vec();
    let mut cur_hits = initial_hits.to_vec();

    for _ in 0..MAX_NUDGE_ITERS {
        if cur_hits.is_empty() {
            if let Some(err) = validate_candidate(compare_orig, &cur_decoded, codepoint, bound) {
                return NudgeOutcome::Solved((cur_quads, cur_decoded, err));
            }
            break;
        }

        let candidates = collect_nudge_candidates(&cur_quads, &cur_decoded, &cur_hits);
        let mut best_step: Option<NudgeStep> = None;

        for delta in [1_i16, 2_i16] {
            let dirs = [
                (0_i16, delta),
                (0, -delta),
                (delta, 0),
                (-delta, 0),
                (delta, delta),
                (delta, -delta),
                (-delta, delta),
                (-delta, -delta),
            ];
            for &(ci, pi) in &candidates {
                let base_pt = quads[ci].points[pi];
                for (dx, dy) in dirs {
                    let mut trial = cur_quads.clone();
                    let pt = &mut trial[ci].points[pi];
                    let (Some(nx), Some(ny)) = (pt.x.checked_add(dx), pt.y.checked_add(dy)) else {
                        continue;
                    };
                    if nx.abs_diff(base_pt.x) > MAX_CUMULATIVE_NUDGE as u16
                        || ny.abs_diff(base_pt.y) > MAX_CUMULATIVE_NUDGE as u16
                    {
                        continue;
                    }
                    pt.x = nx;
                    pt.y = ny;

                    let mut decoded = Vec::with_capacity(trial.len());
                    let mut valid = true;
                    for (q_idx, qc) in trial.iter().enumerate() {
                        let Ok(d) = decode_quad_contour_to_cubic(&qc.points) else {
                            valid = false;
                            break;
                        };
                        let area = d.first().map(|c| c.signed_area()).unwrap_or(0.0);
                        if d.len() != 1
                            || area.abs() <= 1e-6
                            || area.signum() != orig_signs[q_idx]
                        {
                            valid = false;
                            break;
                        }
                        decoded.extend(d);
                    }
                    if !valid || decoded.len() != quads.len() {
                        continue;
                    }
                    let Ok(next_hits) = try_find_self_intersections(&decoded) else {
                        continue;
                    };
                    if next_hits.is_empty() {
                        if let Some(err) =
                            validate_candidate(compare_orig, &decoded, codepoint, bound)
                        {
                            return NudgeOutcome::Solved((trial, decoded, err));
                        }
                        continue;
                    }
                    if next_hits.len() < cur_hits.len() {
                        let err = contour_set_max_error(compare_orig, &decoded, bound);
                        if err <= bound {
                            let is_better = best_step.as_ref().is_none_or(|best| {
                                next_hits.len() < best.hits_len
                                    || (next_hits.len() == best.hits_len && err < best.err)
                            });
                            if is_better {
                                best_step = Some(NudgeStep {
                                    hits_len: next_hits.len(),
                                    err,
                                    quads: trial,
                                    decoded,
                                    hits: next_hits,
                                });
                            }
                        }
                    }
                }
            }
            if best_step.is_some() {
                break;
            }
        }

        let Some(step) = best_step else {
            break;
        };
        cur_quads = step.quads;
        cur_decoded = step.decoded;
        cur_hits = step.hits;
    }

    NudgeOutcome::Partial(cur_quads, cur_decoded, cur_hits)
}

fn split_colliding_quad_near_hits(
    _quads: &[QuadContour],
    decoded: &[CubicContour],
    hits: &[llmfont_pathops::SelfIntersection],
    codepoint: char,
) -> Option<(
    Vec<QuadContour>,
    Vec<CubicContour>,
    Vec<llmfont_pathops::SelfIntersection>,
)> {
    use kurbo::ParamCurveNearest;
    let mut split_map: std::collections::BTreeMap<(usize, usize), f64> =
        std::collections::BTreeMap::new();
    for hit in hits {
        let hp = KPoint::new(hit.point.x, hit.point.y);
        for (ci, si) in [(hit.contour_a, hit.seg_a), (hit.contour_b, hit.seg_b)] {
            if let Some(seg) = decoded.get(ci).and_then(|c| c.segments.get(si)) {
                if seg.p0.distance(seg.p3) < 4.0 {
                    continue;
                }
                let t = seg.to_kurbo().nearest(hp, 1e-6).t.clamp(0.05, 0.95);
                split_map.entry((ci, si)).or_insert(t);
            }
        }
    }
    if split_map.is_empty() {
        return None;
    }

    let mut out_quads = Vec::with_capacity(decoded.len());
    let mut out_decoded = Vec::with_capacity(decoded.len());
    for (ci, contour) in decoded.iter().enumerate() {
        let mut pts = Vec::with_capacity(contour.segments.len() * 2 + split_map.len() * 2);
        let first_p = round_point_i16(contour.segments[0].p0, Some(codepoint)).ok()?;
        pts.push(QuadPoint {
            x: first_p.0,
            y: first_p.1,
            on_curve: true,
        });
        for (si, seg) in contour.segments.iter().enumerate() {
            let push_seg = |pts: &mut Vec<QuadPoint>, s: &CubicSegment| -> Option<()> {
                let end_i16 = round_point_i16(s.p3, Some(codepoint)).ok()?;
                let q = KPoint::new(
                    (3.0 * (s.p1.x + s.p2.x) - (s.p0.x + s.p3.x)) * 0.25,
                    (3.0 * (s.p1.y + s.p2.y) - (s.p0.y + s.p3.y)) * 0.25,
                );
                let qb = QuadBez::new(s.p0.to_kurbo(), q, s.p3.to_kurbo());
                if qb.p0.distance(qb.p2) > 1e-6
                    && !is_effectively_line(&s.to_kurbo(), 0.25)
                {
                    let (qx, qy) = round_point_i16(Point::new(q.x, q.y), Some(codepoint)).ok()?;
                    pts.push(QuadPoint {
                        x: qx,
                        y: qy,
                        on_curve: false,
                    });
                }
                pts.push(QuadPoint {
                    x: end_i16.0,
                    y: end_i16.1,
                    on_curve: true,
                });
                Some(())
            };

            if let Some(&t) = split_map.get(&(ci, si)) {
                let (l, r) = split_cubic_at(&seg.to_kurbo(), t);
                let l_seg = CubicSegment::new(
                    Point::new(l.p0.x, l.p0.y),
                    Point::new(l.p1.x, l.p1.y),
                    Point::new(l.p2.x, l.p2.y),
                    Point::new(l.p3.x, l.p3.y),
                );
                let r_seg = CubicSegment::new(
                    Point::new(r.p0.x, r.p0.y),
                    Point::new(r.p1.x, r.p1.y),
                    Point::new(r.p2.x, r.p2.y),
                    Point::new(r.p3.x, r.p3.y),
                );
                push_seg(&mut pts, &l_seg)?;
                push_seg(&mut pts, &r_seg)?;
            } else {
                push_seg(&mut pts, seg)?;
            }
        }
        let cleaned_pts = prune_degenerate_off_curves(collapse_duplicate_on_curves(pts));
        let d = decode_quad_contour_to_cubic(&cleaned_pts).ok()?;
        if d.len() != 1 || d[0].signed_area().abs() <= 1e-6 {
            return None;
        }
        out_quads.push(QuadContour {
            points: cleaned_pts,
        });
        out_decoded.extend(d);
    }

    let next_hits = try_find_self_intersections(&out_decoded).ok()?;
    Some((out_quads, out_decoded, next_hits))
}

fn subdivide_colliding_segments(
    contours: &[CubicContour],
    hits: &[llmfont_pathops::SelfIntersection],
    tol: f64,
) -> Vec<CubicContour> {
    let mut hit_segs = std::collections::HashSet::new();
    for hit in hits {
        hit_segs.insert((hit.contour_a, hit.seg_a));
        hit_segs.insert((hit.contour_b, hit.seg_b));
    }
    let flat_tol = tol.max(0.25);
    contours
        .iter()
        .enumerate()
        .map(|(ci, contour)| {
            let mut segs = Vec::with_capacity(contour.segments.len());
            for (si, seg) in contour.segments.iter().enumerate() {
                if hit_segs.contains(&(ci, si)) {
                    let mut pieces = Vec::new();
                    flatten_cubic_bounded(&seg.to_kurbo(), flat_tol, 0, &mut pieces);
                    for piece in pieces {
                        segs.push(CubicSegment::from_line(
                            Point::new(piece.p0.x, piece.p0.y),
                            Point::new(piece.p3.x, piece.p3.y),
                        ));
                    }
                } else {
                    segs.push(*seg);
                }
            }
            CubicContour::new(segs)
        })
        .collect()
}

fn cubic_to_polyline_quad_contour(
    contour: &CubicContour,
    max_error: f64,
    codepoint: Option<char>,
) -> TtfResult<(QuadContour, f64)> {
    if contour.segments.is_empty() {
        return Err(TtfError::Cu2Qu("cannot convert empty contour".into()));
    }
    let flat_tol = max_error.max(0.25);
    let mut points = Vec::with_capacity(contour.segments.len() * 2);
    let mut max_err = 0.0_f64;

    let first = round_point_i16(contour.segments[0].p0, codepoint)?;
    points.push(QuadPoint {
        x: first.0,
        y: first.1,
        on_curve: true,
    });

    for seg in &contour.segments {
        let cubic = seg.to_kurbo();
        let mut pieces = Vec::new();
        flatten_cubic_bounded(&cubic, flat_tol, 0, &mut pieces);
        for piece in pieces {
            let start = *points.last().unwrap();
            let end_i16 = round_point_i16(Point::new(piece.p3.x, piece.p3.y), codepoint)?;
            let start_k = KPoint::new(f64::from(start.x), f64::from(start.y));
            let end_k = KPoint::new(f64::from(end_i16.0), f64::from(end_i16.1));
            max_err = max_err.max(cubic_vs_line_max_error(&piece, start_k, end_k));
            points.push(QuadPoint {
                x: end_i16.0,
                y: end_i16.1,
                on_curve: true,
            });
        }
    }

    let cleaned = collapse_duplicate_on_curves(points);
    Ok((QuadContour { points: cleaned }, max_err))
}

fn flatten_cubic_bounded(c: &CubicBez, tol: f64, depth: u32, out: &mut Vec<CubicBez>) {
    if depth >= MAX_FLATTEN_DEPTH || is_effectively_line(c, tol) {
        out.push(*c);
        return;
    }
    let (l, r) = c.subdivide();
    flatten_cubic_bounded(&l, tol, depth + 1, out);
    flatten_cubic_bounded(&r, tol, depth + 1, out);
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

    // Remove degenerate/collinear off-curve control points and duplicate on-curve vertices.
    let deduped = prune_degenerate_off_curves(collapse_duplicate_on_curves(points));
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

fn prune_degenerate_off_curves(mut points: Vec<QuadPoint>) -> Vec<QuadPoint> {
    let max_passes = points.len().saturating_add(1);
    for _ in 0..max_passes {
        points = collapse_duplicate_on_curves(points);
        let len = points.len();
        if len <= 2 {
            break;
        }
        let mut removed = false;
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let curr = points[i];
            if removed || curr.on_curve {
                out.push(curr);
                continue;
            }
            let prev = points[(i + len - 1) % len];
            let next = points[(i + 1) % len];
            let dup_prev = curr.x == prev.x && curr.y == prev.y;
            let dup_next = curr.x == next.x && curr.y == next.y;
            let degenerate_explicit = prev.on_curve
                && next.on_curve
                && ((prev.x == next.x && prev.y == next.y)
                    || is_collinear_on_segment(prev, curr, next));
            let degenerate_on_off = (prev.on_curve && dup_prev) || (next.on_curve && dup_next);
            let degenerate_dup_off = !prev.on_curve && dup_prev;
            if degenerate_explicit || degenerate_on_off || degenerate_dup_off {
                removed = true;
                continue;
            }
            out.push(curr);
        }
        points = out;
        if !removed {
            break;
        }
    }
    collapse_duplicate_on_curves(points)
}

fn is_collinear_on_segment(a: QuadPoint, b: QuadPoint, c: QuadPoint) -> bool {
    let dx1 = i128::from(b.x) - i128::from(a.x);
    let dy1 = i128::from(b.y) - i128::from(a.y);
    let dx2 = i128::from(c.x) - i128::from(a.x);
    let dy2 = i128::from(c.y) - i128::from(a.y);
    let cross = dx1 * dy2 - dy1 * dx2;
    if cross != 0 {
        return false;
    }
    let dot = dx1 * dx2 + dy1 * dy2;
    let len_sq = dx2 * dx2 + dy2 * dy2;
    dot >= 0 && dot <= len_sq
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
