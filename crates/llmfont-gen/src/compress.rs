//! Stage 1 topology-preserving cubic Bézier compression.
//!
//! Merges adjacent curve segments within a strict maximum geometric error bound relative to the
//! original unmerged outline while preserving closed contours, interior counters, winding,
//! connected components, and sharp brush corners. Never silently truncates.

use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, Point, RawOutline, MIN_CONTOUR_AREA,
};
use llmfont_pathops::find_self_intersections;
use serde::{Deserialize, Serialize};

use crate::codec::{encode_outline, is_effectively_line, CodecConfig};
use crate::error::{GenError, GenResult};

/// Parameters controlling topology-preserving cubic compression.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CompressionConfig {
    pub max_token_len: usize,
    /// Maximum allowed deviation (in glyph units, e.g. `1000 UPM`) against the original outline.
    pub max_geometric_error: f64,
    /// Sharp-corner threshold in radians; pairs joined by a larger tangent turn are never merged.
    pub corner_angle_rad: f64,
    pub min_contour_area: f64,
    pub sample_points_per_segment: usize,
}

impl Default for CompressionConfig {
    fn default() -> Self {
        Self {
            max_token_len: 256,
            max_geometric_error: 2.0,
            corner_angle_rad: 0.45,
            min_contour_area: MIN_CONTOUR_AREA,
            sample_points_per_segment: 9,
        }
    }
}

/// Result of attempting to fit an outline inside `max_token_len` without silent truncation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CompressionOutcome {
    /// Outline fits within `max_token_len` (either originally or after error-bounded merging).
    Compressed {
        outline: RawOutline,
        raw_tokens: usize,
        compressed_tokens: usize,
        max_error: f64,
        merged_segments: usize,
    },
    /// Cannot fit within `max_token_len` without violating error/corner/topology constraints;
    /// caller must route to Stage 2 extended VAE or Stage 3 component/brush fallback.
    NeedsExtendedVaeOrFallback {
        reason: String,
        raw_tokens: usize,
        best_tokens: usize,
        max_error: f64,
    },
}

#[derive(Clone)]
struct Span {
    seg: CubicSegment,
    /// Original unmerged samples covered by this span (prevents cumulative drift).
    samples: Vec<Point>,
    /// True if the original corner at the end of this span exceeded `corner_angle_rad`.
    corner_after: bool,
    /// Current max deviation against `self.samples`.
    error: f64,
}

/// Attempt topology-preserving compression on a `CanonicalGlyph`.
pub fn compress_glyph_for_vae(
    glyph: &CanonicalGlyph,
    codec_cfg: &CodecConfig,
    comp_cfg: &CompressionConfig,
) -> GenResult<CompressionOutcome> {
    compress_outline_for_vae(&glyph.to_raw_outline(), codec_cfg, comp_cfg)
}

/// Attempt topology-preserving compression on a `RawOutline` without silent truncation.
pub fn compress_outline_for_vae(
    outline: &RawOutline,
    codec_cfg: &CodecConfig,
    comp_cfg: &CompressionConfig,
) -> GenResult<CompressionOutcome> {
    if !comp_cfg.max_geometric_error.is_finite() || comp_cfg.max_geometric_error < 0.0 {
        return Err(GenError::InvalidConfig(format!(
            "max_geometric_error must be finite and >= 0, got {}",
            comp_cfg.max_geometric_error
        )));
    }
    if !comp_cfg.corner_angle_rad.is_finite() || comp_cfg.corner_angle_rad <= 0.0 {
        return Err(GenError::InvalidConfig(format!(
            "corner_angle_rad must be finite and > 0, got {}",
            comp_cfg.corner_angle_rad
        )));
    }
    if comp_cfg.max_token_len == 0 || comp_cfg.sample_points_per_segment < 3 {
        return Err(GenError::InvalidConfig(
            "max_token_len must be > 0 and sample_points_per_segment >= 3".to_string(),
        ));
    }

    let raw_encoded = encode_outline(outline, codec_cfg)?;
    let raw_tokens = raw_encoded.raw_token_len;
    if raw_tokens <= comp_cfg.max_token_len {
        return Ok(CompressionOutcome::Compressed {
            outline: outline.clone(),
            raw_tokens,
            compressed_tokens: raw_tokens,
            max_error: 0.0,
            merged_segments: 0,
        });
    }

    let orig_areas: Vec<f64> = outline.contours.iter().map(|c| c.signed_area()).collect();
    let orig_topo = compute_contour_topology(&outline.contours);
    let mut contour_spans: Vec<Vec<Span>> = outline
        .contours
        .iter()
        .map(|c| build_spans(c, comp_cfg))
        .collect();

    let mut current_tokens = raw_tokens;
    let mut merged_segments = 0usize;
    let mut max_error = 0.0f64;

    while current_tokens > comp_cfg.max_token_len {
        let mut candidates: Vec<(f64, usize, usize, CubicSegment, Vec<Point>)> = Vec::new();

        for (ci, spans) in contour_spans.iter().enumerate() {
            // Keep at least 2 segments per closed contour to avoid collapsing loops.
            if spans.len() <= 2 {
                continue;
            }
            for si in 0..(spans.len() - 1) {
                let left = &spans[si];
                if left.corner_after {
                    continue;
                }
                let right = &spans[si + 1];
                let mut combined = left.samples.clone();
                combined.extend_from_slice(&right.samples[1..]);
                let Some((fitted, err)) = fit_cubic_to_samples(&combined) else {
                    continue;
                };
                if err > comp_cfg.max_geometric_error {
                    continue;
                }
                // Fast single-contour check before full multi-contour intersection/nesting verification.
                if !preserves_contour_topology(spans, si, fitted, orig_areas[ci], comp_cfg) {
                    continue;
                }
                candidates.push((err, ci, si, fitted, combined));
            }
        }

        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));

        let chosen = candidates.into_iter().find(|(_, ci, si, fitted, _)| {
            let candidate_outline =
                rebuild_outline_with_merge(outline, &contour_spans, *ci, *si, *fitted);
            preserves_full_topology_exact(
                outline,
                &candidate_outline,
                &orig_topo,
                comp_cfg.min_contour_area,
            )
        });

        let Some((err, ci, si, fitted, combined)) = chosen else {
            return Ok(CompressionOutcome::NeedsExtendedVaeOrFallback {
                reason: format!(
                    "could not compress below max_token_len={} within max_geometric_error={} while preserving corners and topology",
                    comp_cfg.max_token_len, comp_cfg.max_geometric_error
                ),
                raw_tokens,
                best_tokens: current_tokens,
                max_error,
            });
        };

        let spans = &mut contour_spans[ci];
        let corner_after = spans[si + 1].corner_after;
        spans[si] = Span {
            seg: fitted,
            samples: combined,
            corner_after,
            error: err,
        };
        spans.remove(si + 1);
        merged_segments += 1;
        max_error = max_error.max(err);
        current_tokens = current_tokens.saturating_sub(1);

        // Refresh exact encoded token count once our quick decrement reaches the target.
        if current_tokens <= comp_cfg.max_token_len {
            let candidate = rebuild_outline(outline, &contour_spans);
            current_tokens = encode_outline(&candidate, codec_cfg)?.raw_token_len;
        }
    }

    let final_outline = rebuild_outline(outline, &contour_spans);
    let final_encoded = encode_outline(&final_outline, codec_cfg)?;
    let final_max_error = contour_spans
        .iter()
        .flatten()
        .map(|s| s.error)
        .fold(0.0f64, f64::max);

    if final_encoded.raw_token_len > comp_cfg.max_token_len {
        return Ok(CompressionOutcome::NeedsExtendedVaeOrFallback {
            reason: format!(
                "encoded length {} still exceeds max_token_len={}",
                final_encoded.raw_token_len, comp_cfg.max_token_len
            ),
            raw_tokens,
            best_tokens: final_encoded.raw_token_len,
            max_error: final_max_error,
        });
    }

    if final_max_error > comp_cfg.max_geometric_error
        || !preserves_full_topology_exact(
            outline,
            &final_outline,
            &orig_topo,
            comp_cfg.min_contour_area,
        )
    {
        return Ok(CompressionOutcome::NeedsExtendedVaeOrFallback {
            reason: "compressed outline failed full multi-contour topology/intersection check"
                .to_string(),
            raw_tokens,
            best_tokens: final_encoded.raw_token_len,
            max_error: final_max_error,
        });
    }

    Ok(CompressionOutcome::Compressed {
        outline: final_outline,
        raw_tokens,
        compressed_tokens: final_encoded.raw_token_len,
        max_error: final_max_error,
        merged_segments,
    })
}

fn build_spans(contour: &CubicContour, cfg: &CompressionConfig) -> Vec<Span> {
    let n = contour.segments.len();
    let mut spans = Vec::with_capacity(n);
    let k = cfg.sample_points_per_segment;
    for i in 0..n {
        let seg = contour.segments[i];
        let next = contour.segments[(i + 1) % n];
        let mut samples = Vec::with_capacity(k);
        for j in 0..k {
            let t = j as f64 / (k - 1) as f64;
            samples.push(seg.eval(t));
        }
        let turn = tangent_turn_angle(seg, next);
        spans.push(Span {
            seg,
            samples,
            corner_after: turn > cfg.corner_angle_rad,
            error: 0.0,
        });
    }
    spans
}

fn tangent_turn_angle(prev: CubicSegment, next: CubicSegment) -> f64 {
    let (vx0, vy0) = end_tangent(prev);
    let (vx1, vy1) = start_tangent(next);
    let l0 = vx0.hypot(vy0);
    let l1 = vx1.hypot(vy1);
    if l0 <= 1e-12 || l1 <= 1e-12 {
        return std::f64::consts::PI;
    }
    let cos_theta = ((vx0 * vx1 + vy0 * vy1) / (l0 * l1)).clamp(-1.0, 1.0);
    cos_theta.acos()
}

fn start_tangent(s: CubicSegment) -> (f64, f64) {
    let d1 = (s.p1.x - s.p0.x, s.p1.y - s.p0.y);
    if d1.0.hypot(d1.1) > 1e-9 {
        return d1;
    }
    let d2 = (s.p2.x - s.p0.x, s.p2.y - s.p0.y);
    if d2.0.hypot(d2.1) > 1e-9 {
        return d2;
    }
    (s.p3.x - s.p0.x, s.p3.y - s.p0.y)
}

fn end_tangent(s: CubicSegment) -> (f64, f64) {
    let d1 = (s.p3.x - s.p2.x, s.p3.y - s.p2.y);
    if d1.0.hypot(d1.1) > 1e-9 {
        return d1;
    }
    let d2 = (s.p3.x - s.p1.x, s.p3.y - s.p1.y);
    if d2.0.hypot(d2.1) > 1e-9 {
        return d2;
    }
    (s.p3.x - s.p0.x, s.p3.y - s.p0.y)
}

fn fit_cubic_to_samples(samples: &[Point]) -> Option<(CubicSegment, f64)> {
    let m = samples.len();
    if m < 3 {
        return None;
    }
    let p0 = samples[0];
    let p3 = samples[m - 1];

    // Check straight-line fit first so collinear segments simplify cleanly.
    let line = CubicSegment::from_line(p0, p3);
    let mut ts = vec![0.0f64; m];
    for i in 1..m {
        ts[i] = ts[i - 1] + samples[i].distance(samples[i - 1]);
    }
    let total_len = ts[m - 1];
    if total_len <= 1e-9 {
        return None;
    }
    for t in &mut ts {
        *t /= total_len;
    }
    if is_effectively_line(&line, 1e-4) {
        let line_err = max_sample_error(line, samples, &ts);
        if line_err <= 1e-4 {
            return Some((line, line_err));
        }
    }

    // Least-squares cubic Bézier fit with fixed endpoints p0, p3.
    let (mut a00, mut a01, mut a11) = (0.0f64, 0.0f64, 0.0f64);
    let (mut c0x, mut c0y, mut c1x, mut c1y) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&pt, &t) in samples.iter().zip(&ts) {
        let omt = 1.0 - t;
        let b0 = omt * omt * omt;
        let b1 = 3.0 * omt * omt * t;
        let b2 = 3.0 * omt * t * t;
        let b3 = t * t * t;
        let rx = pt.x - b0 * p0.x - b3 * p3.x;
        let ry = pt.y - b0 * p0.y - b3 * p3.y;
        a00 += b1 * b1;
        a01 += b1 * b2;
        a11 += b2 * b2;
        c0x += b1 * rx;
        c0y += b1 * ry;
        c1x += b2 * rx;
        c1y += b2 * ry;
    }

    let det = a00 * a11 - a01 * a01;
    if det.abs() <= 1e-12 {
        return Some((line, max_sample_error(line, samples, &ts)));
    }
    let inv_det = 1.0 / det;
    let p1 = Point::new(
        (c0x * a11 - c1x * a01) * inv_det,
        (c0y * a11 - c1y * a01) * inv_det,
    );
    let p2 = Point::new(
        (a00 * c1x - a01 * c0x) * inv_det,
        (a00 * c1y - a01 * c0y) * inv_det,
    );
    let seg = CubicSegment::new(p0, p1, p2, p3);
    if !seg.is_finite() {
        return None;
    }
    let err = max_sample_error(seg, samples, &ts);
    Some((seg, err))
}

fn max_sample_error(seg: CubicSegment, samples: &[Point], ts: &[f64]) -> f64 {
    samples
        .iter()
        .zip(ts)
        .map(|(&pt, &t)| seg.eval(t).distance(pt))
        .fold(0.0f64, f64::max)
}

fn preserves_contour_topology(
    spans: &[Span],
    merge_idx: usize,
    fitted: CubicSegment,
    orig_area: f64,
    cfg: &CompressionConfig,
) -> bool {
    let mut segs = Vec::with_capacity(spans.len() - 1);
    for (i, sp) in spans.iter().enumerate() {
        if i == merge_idx {
            segs.push(fitted);
        } else if i == merge_idx + 1 {
            continue;
        } else {
            segs.push(sp.seg);
        }
    }
    let candidate = CubicContour::new(segs);
    if !candidate.is_closed(1e-3) {
        return false;
    }
    let area = candidate.signed_area();
    if !area.is_finite() || area.abs() < cfg.min_contour_area {
        return false;
    }
    // Preserve winding sign (outer vs interior counter).
    if orig_area.abs() >= cfg.min_contour_area && area.signum() != orig_area.signum() {
        return false;
    }
    true
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ContourTopoEntry {
    depth: usize,
    parent: Option<usize>,
    sign: f64,
}

fn contour_sample_point(contour: &CubicContour) -> Option<Point> {
    let first = contour.segments.first()?;
    let sample = contour
        .segments
        .iter()
        .max_by(|a, b| a.p0.distance(a.p3).total_cmp(&b.p0.distance(b.p3)))
        .map(|s| s.eval(0.5))
        .unwrap_or(first.p0);
    Some(sample)
}

fn point_winding_number(contour: &CubicContour, pt: Point) -> i32 {
    let mut wn = 0i32;
    let is_left = |a: Point, b: Point, p: Point| -> f64 {
        (b.x - a.x) * (p.y - a.y) - (p.x - a.x) * (b.y - a.y)
    };
    for seg in &contour.segments {
        let subdiv = if is_effectively_line(seg, 1e-4) { 1 } else { 24 };
        let mut a = seg.p0;
        for step in 1..=subdiv {
            let b = seg.eval(step as f64 / subdiv as f64);
            if a.y <= pt.y {
                if b.y > pt.y && is_left(a, b, pt) > 0.0 {
                    wn += 1;
                }
            } else if b.y <= pt.y && is_left(a, b, pt) < 0.0 {
                wn -= 1;
            }
            a = b;
        }
    }
    wn
}

fn compute_contour_topology(contours: &[CubicContour]) -> Vec<ContourTopoEntry> {
    let areas: Vec<f64> = contours.iter().map(CubicContour::signed_area).collect();
    let bboxes: Vec<_> = contours.iter().map(CubicContour::bbox).collect();
    let mut entries = Vec::with_capacity(contours.len());
    for (i, contour) in contours.iter().enumerate() {
        let Some(sample) = contour_sample_point(contour) else {
            entries.push(ContourTopoEntry {
                depth: 0,
                parent: None,
                sign: 0.0,
            });
            continue;
        };
        let mut enclosing = Vec::new();
        for (j, other) in contours.iter().enumerate() {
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
            if point_winding_number(other, sample) != 0 {
                enclosing.push(j);
            }
        }
        let depth = enclosing.len();
        let parent = enclosing
            .into_iter()
            .min_by(|&a, &b| areas[a].abs().total_cmp(&areas[b].abs()));
        entries.push(ContourTopoEntry {
            depth,
            parent,
            sign: areas[i].signum(),
        });
    }
    entries
}

fn preserves_full_topology_exact(
    orig: &RawOutline,
    candidate: &RawOutline,
    orig_topo: &[ContourTopoEntry],
    min_area: f64,
) -> bool {
    if candidate.contours.len() != orig.contours.len()
        || candidate.contours.len() != orig_topo.len()
    {
        return false;
    }
    let threshold = min_area.max(MIN_CONTOUR_AREA);
    for (i, contour) in candidate.contours.iter().enumerate() {
        if !contour.is_finite() || !contour.is_closed(1e-3) {
            return false;
        }
        let area = contour.signed_area();
        if !area.is_finite() || area.abs() < threshold {
            return false;
        }
        if area.signum() != orig_topo[i].sign {
            return false;
        }
    }
    if !find_self_intersections(&candidate.contours).is_empty() {
        return false;
    }
    compute_contour_topology(&candidate.contours) == orig_topo
}

/// Order-independent check verifying that `dec` preserves `src`'s contour count,
/// outer/hole counts, connected-component nesting tree, winding orientation, closure,
/// and freedom from self-intersections.
pub fn outlines_preserve_topology(src: &RawOutline, dec: &RawOutline) -> bool {
    if src.contours.is_empty() || dec.contours.len() != src.contours.len() {
        return false;
    }
    for contour in &dec.contours {
        if !contour.is_finite() || !contour.is_closed(1e-3) {
            return false;
        }
        let area = contour.signed_area();
        if !area.is_finite() || area.abs() < MIN_CONTOUR_AREA {
            return false;
        }
    }
    if !find_self_intersections(&dec.contours).is_empty() {
        return false;
    }
    let src_topo = compute_contour_topology(&src.contours);
    let dec_topo = compute_contour_topology(&dec.contours);
    for entry in &dec_topo {
        let expected_sign = if entry.depth.is_multiple_of(2) {
            -1.0
        } else {
            1.0
        };
        if entry.sign != expected_sign {
            return false;
        }
    }
    let signature = |topo: &[ContourTopoEntry]| -> Vec<(usize, bool, usize)> {
        let mut children = vec![0usize; topo.len()];
        for e in topo {
            if let Some(p) = e.parent {
                children[p] += 1;
            }
        }
        let mut sig: Vec<(usize, bool, usize)> = topo
            .iter()
            .enumerate()
            .map(|(i, e)| (e.depth, e.sign < 0.0, children[i]))
            .collect();
        sig.sort_unstable();
        sig
    };
    signature(&src_topo) == signature(&dec_topo)
}

fn rebuild_outline_with_merge(
    orig: &RawOutline,
    contour_spans: &[Vec<Span>],
    merge_ci: usize,
    merge_si: usize,
    fitted: CubicSegment,
) -> RawOutline {
    let contours = contour_spans
        .iter()
        .enumerate()
        .map(|(ci, spans)| {
            if ci != merge_ci {
                return CubicContour::new(spans.iter().map(|s| s.seg).collect());
            }
            let mut segs = Vec::with_capacity(spans.len() - 1);
            for (si, sp) in spans.iter().enumerate() {
                if si == merge_si {
                    segs.push(fitted);
                } else if si == merge_si + 1 {
                    continue;
                } else {
                    segs.push(sp.seg);
                }
            }
            CubicContour::new(segs)
        })
        .collect();
    RawOutline::new(orig.codepoint, contours, orig.fill_rule, orig.advance_width)
}

fn rebuild_outline(orig: &RawOutline, contour_spans: &[Vec<Span>]) -> RawOutline {
    let contours = contour_spans
        .iter()
        .map(|spans| CubicContour::new(spans.iter().map(|s| s.seg).collect()))
        .collect();
    RawOutline::new(orig.codepoint, contours, orig.fill_rule, orig.advance_width)
}
