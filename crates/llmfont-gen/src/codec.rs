//! Bidirectional `CanonicalGlyph` / `RawOutline` <-> `FVF-VAE` codec aligned with `torchfont 0.13.13`,
//! plus Stage 1 pre-truncation overflow telemetry.

use std::collections::BTreeMap;

use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, FillRule, Point, RawOutline, Winding,
    CANONICAL_UPEM, HAN_ADVANCE_WIDTH,
};
use serde::{Deserialize, Serialize};

use crate::error::{GenError, GenResult};

/// Exact `torchfont 0.13.13` `ElementType` ordinals verified against zero-norm
/// `vae.encoder.embed.type_embedding.weight[0]` (`padding_idx = 0`) in `flowvecfont-ref-xl/model.ckpt`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ElementType {
    Pad = 0,
    MoveTo = 1,
    LineTo = 2,
    QuadTo = 3,
    CurveTo = 4,
    Close = 5,
    End = 6,
}

impl ElementType {
    pub const COUNT: usize = 7;

    pub fn from_id(id: i32) -> Option<Self> {
        match id {
            0 => Some(Self::Pad),
            1 => Some(Self::MoveTo),
            2 => Some(Self::LineTo),
            3 => Some(Self::QuadTo),
            4 => Some(Self::CurveTo),
            5 => Some(Self::Close),
            6 => Some(Self::End),
            _ => None,
        }
    }
}

/// Winding orientation convention for `NormalizeWinding`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WindingConvention {
    /// TrueType / `llmfont-core` convention: outer contours CW (negative area in Y-up), holes CCW.
    CwOuter,
    /// PostScript/CFF convention: outer contours CCW (positive area in Y-up), holes CW.
    CcwOuter,
}

/// Configuration for the `CanonicalGlyph <-> FVF-VAE` codec.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CodecConfig {
    pub upem: f64,
    pub max_len: usize,
    pub winding: WindingConvention,
    pub merge_collinear_lines: bool,
}

impl Default for CodecConfig {
    fn default() -> Self {
        Self {
            upem: CANONICAL_UPEM,
            max_len: 256,
            winding: WindingConvention::CwOuter,
            merge_collinear_lines: true,
        }
    }
}

/// Encoded `FVF-VAE` sequence preserving exact pre-truncation `raw_token_len`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EncodedOutline {
    pub types: Vec<i32>,
    /// Row-major `[raw_token_len, 6]` coordinates in em units (`[cx0, cy0, cx1, cy1, x, y]`).
    pub coords: Vec<f32>,
    /// Exact token count including commands and terminating `END`, prior to any truncation or padding.
    pub raw_token_len: usize,
    pub max_len: usize,
    pub overflowed: bool,
}

impl EncodedOutline {
    /// Return `(types, coords)` padded with `ElementType::Pad` to `self.max_len`.
    /// Never silently truncates an overflowing sequence.
    pub fn padded(&self, role: &'static str) -> GenResult<(Vec<i32>, Vec<f32>)> {
        if self.overflowed || self.raw_token_len > self.max_len {
            return Err(GenError::SequenceOverflow {
                role,
                raw_len: self.raw_token_len,
                max_len: self.max_len,
            });
        }
        let mut types = vec![ElementType::Pad as i32; self.max_len];
        let mut coords = vec![0.0f32; self.max_len * 6];
        types[..self.raw_token_len].copy_from_slice(&self.types);
        coords[..self.raw_token_len * 6].copy_from_slice(&self.coords);
        Ok((types, coords))
    }
}

/// Immediate generation failure categories flagged in Stage 1 telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum GenerationFailureKind {
    MissingEnd,
    UnclosedSubpath,
    IllegalCommand,
    NonFiniteCoord,
    EmptyOutline,
}

/// Structured failure returned when decoding a generated `FVF-VAE` token sequence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerationFailure {
    pub kind: GenerationFailureKind,
    pub detail: String,
}

impl GenerationFailure {
    fn new(kind: GenerationFailureKind, detail: impl Into<String>) -> Self {
        Self {
            kind,
            detail: detail.into(),
        }
    }
}

/// Pre-truncation token-length overflow bucket for one population (raw input, compressed, refs).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverflowBucket {
    pub max_token_len: usize,
    pub total: usize,
    pub overflowed: usize,
    pub lengths: Vec<usize>,
}

impl Default for OverflowBucket {
    fn default() -> Self {
        Self::new(256)
    }
}

impl OverflowBucket {
    pub fn new(max_token_len: usize) -> Self {
        Self {
            max_token_len,
            total: 0,
            overflowed: 0,
            lengths: Vec::new(),
        }
    }

    pub fn record(&mut self, token_len: usize) {
        self.total += 1;
        if token_len > self.max_token_len {
            self.overflowed += 1;
        }
        self.lengths.push(token_len);
    }

    pub fn overflow_rate(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.overflowed as f64 / self.total as f64
        }
    }
}

/// Stage 1 telemetry strictly separating raw input overflows, reference overflows, and generation failures.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stage1Telemetry {
    pub raw_input: OverflowBucket,
    pub compressed_input: OverflowBucket,
    pub style_refs: OverflowBucket,
    pub content_refs: OverflowBucket,
    pub generated_total: usize,
    pub generation_failures: BTreeMap<GenerationFailureKind, usize>,
}

impl Default for Stage1Telemetry {
    fn default() -> Self {
        Self::new(256)
    }
}

impl Stage1Telemetry {
    pub fn new(max_token_len: usize) -> Self {
        Self {
            raw_input: OverflowBucket::new(max_token_len),
            compressed_input: OverflowBucket::new(max_token_len),
            style_refs: OverflowBucket::new(max_token_len),
            content_refs: OverflowBucket::new(max_token_len),
            generated_total: 0,
            generation_failures: BTreeMap::new(),
        }
    }

    pub fn record_raw_input(&mut self, token_len: usize) {
        self.raw_input.record(token_len);
    }

    pub fn record_compressed_input(&mut self, token_len: usize) {
        self.compressed_input.record(token_len);
    }

    pub fn record_style_ref(&mut self, token_len: usize) {
        self.style_refs.record(token_len);
    }

    pub fn record_content_ref(&mut self, token_len: usize) {
        self.content_refs.record(token_len);
    }

    pub fn record_generation_ok(&mut self) {
        self.generated_total += 1;
    }

    pub fn record_generation_failure(&mut self, kind: GenerationFailureKind) {
        self.generated_total += 1;
        *self.generation_failures.entry(kind).or_insert(0) += 1;
    }

    pub fn generation_failure_count(&self) -> usize {
        self.generation_failures.values().sum()
    }

    pub fn generation_failure_rate(&self) -> f64 {
        if self.generated_total == 0 {
            0.0
        } else {
            self.generation_failure_count() as f64 / self.generated_total as f64
        }
    }
}

/// Encode a `CanonicalGlyph` into `torchfont 0.13.13`-aligned `FVF-VAE` tokens without truncation.
pub fn encode_glyph(glyph: &CanonicalGlyph, cfg: &CodecConfig) -> GenResult<EncodedOutline> {
    encode_outline(&glyph.to_raw_outline(), cfg)
}

/// Encode a `RawOutline` into `torchfont 0.13.13`-aligned `FVF-VAE` tokens without truncation.
///
/// Pipeline matches `flowvecfont/vae/data.py`:
/// `QuadToCubic(merge_curves=True) -> NormalizeWinding -> NormalizeSubpathStartPoints -> NormalizeSubpathOrder`.
pub fn encode_outline(outline: &RawOutline, cfg: &CodecConfig) -> GenResult<EncodedOutline> {
    if !cfg.upem.is_finite() || cfg.upem <= 0.0 {
        return Err(GenError::InvalidConfig(format!(
            "codec upem must be finite and positive, got {}",
            cfg.upem
        )));
    }
    if cfg.max_len == 0 {
        return Err(GenError::InvalidConfig(
            "codec max_len must be > 0".to_string(),
        ));
    }
    if !outline.is_finite() {
        return Err(GenError::InvalidOutline(
            "outline contains non-finite coordinates".to_string(),
        ));
    }

    let mut contours: Vec<CubicContour> = outline
        .contours
        .iter()
        .filter(|c| !c.is_empty())
        .map(|c| normalize_contour_segments(c, cfg.merge_collinear_lines))
        .filter(|c| !c.is_empty())
        .collect();

    normalize_winding(&mut contours, cfg.winding);
    for contour in &mut contours {
        normalize_subpath_start_point(contour);
    }
    normalize_subpath_order(&mut contours);

    let inv_upem = 1.0 / cfg.upem;
    let mut types = Vec::new();
    let mut coords = Vec::new();

    for contour in &contours {
        let Some(first) = contour.segments.first() else {
            continue;
        };
        let start = first.p0;
        types.push(ElementType::MoveTo as i32);
        coords.extend_from_slice(&[
            0.0,
            0.0,
            0.0,
            0.0,
            (start.x * inv_upem) as f32,
            (start.y * inv_upem) as f32,
        ]);

        let last_idx = contour.segments.len() - 1;
        for (i, seg) in contour.segments.iter().enumerate() {
            let is_line = is_effectively_line(seg, 1e-4);
            let closes_to_start = seg.p3.distance(start) <= 1e-3;
            // In torchfont/OpenType semantics, CLOSE implicitly draws the final straight segment to start.
            if i == last_idx && is_line && closes_to_start {
                continue;
            }
            if is_line {
                types.push(ElementType::LineTo as i32);
                coords.extend_from_slice(&[
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    (seg.p3.x * inv_upem) as f32,
                    (seg.p3.y * inv_upem) as f32,
                ]);
            } else {
                types.push(ElementType::CurveTo as i32);
                coords.extend_from_slice(&[
                    (seg.p1.x * inv_upem) as f32,
                    (seg.p1.y * inv_upem) as f32,
                    (seg.p2.x * inv_upem) as f32,
                    (seg.p2.y * inv_upem) as f32,
                    (seg.p3.x * inv_upem) as f32,
                    (seg.p3.y * inv_upem) as f32,
                ]);
            }
        }

        types.push(ElementType::Close as i32);
        coords.extend_from_slice(&[0.0; 6]);
    }

    types.push(ElementType::End as i32);
    coords.extend_from_slice(&[0.0; 6]);

    let raw_token_len = types.len();
    let overflowed = raw_token_len > cfg.max_len;
    Ok(EncodedOutline {
        types,
        coords,
        raw_token_len,
        max_len: cfg.max_len,
        overflowed,
    })
}

/// Strictly decode an `FVF-VAE` token sequence back into a `1000 UPM` Y-up `RawOutline`.
/// Rejects missing `END`, unclosed subpaths, illegal commands, `PAD` before `END`,
/// non-finite active coordinates, and empty outlines as immediate `GenerationFailure`s.
pub fn decode_fvf_tokens(
    types: &[i32],
    coords: &[f32],
    upem: f64,
    codepoint: Option<char>,
) -> Result<RawOutline, GenerationFailure> {
    if !upem.is_finite() || upem <= 0.0 {
        return Err(GenerationFailure::new(
            GenerationFailureKind::IllegalCommand,
            format!("invalid decode upem {upem}"),
        ));
    }
    if types.len() * 6 != coords.len() {
        return Err(GenerationFailure::new(
            GenerationFailureKind::IllegalCommand,
            format!(
                "coords length {} does not match types length {} * 6",
                coords.len(),
                types.len()
            ),
        ));
    }

    let mut contours = Vec::new();
    let mut current_segments: Vec<CubicSegment> = Vec::new();
    let mut current: Option<Point> = None;
    let mut subpath_start: Option<Point> = None;
    let mut saw_end = false;

    for (idx, &raw_kind) in types.iter().enumerate() {
        let Some(kind) = ElementType::from_id(raw_kind) else {
            return Err(GenerationFailure::new(
                GenerationFailureKind::IllegalCommand,
                format!("unknown ElementType id {raw_kind} at index {idx}"),
            ));
        };
        let row = &coords[idx * 6..(idx + 1) * 6];
        match kind {
            ElementType::End => {
                if subpath_start.is_some() {
                    return Err(GenerationFailure::new(
                        GenerationFailureKind::UnclosedSubpath,
                        format!("subpath still open at END (index {idx})"),
                    ));
                }
                saw_end = true;
                break;
            }
            ElementType::Pad => {
                return Err(GenerationFailure::new(
                    GenerationFailureKind::IllegalCommand,
                    format!("unexpected PAD before END at index {idx}"),
                ));
            }
            ElementType::MoveTo => {
                if subpath_start.is_some() {
                    return Err(GenerationFailure::new(
                        GenerationFailureKind::UnclosedSubpath,
                        format!("new MOVE_TO before closing previous subpath at index {idx}"),
                    ));
                }
                let p = checked_point(row[4], row[5], upem, idx)?;
                subpath_start = Some(p);
                current = Some(p);
                current_segments.clear();
            }
            ElementType::LineTo => {
                let Some(cur) = current else {
                    return Err(GenerationFailure::new(
                        GenerationFailureKind::IllegalCommand,
                        format!("LINE_TO without active subpath at index {idx}"),
                    ));
                };
                let p = checked_point(row[4], row[5], upem, idx)?;
                if cur.distance(p) > 1e-6 {
                    current_segments.push(CubicSegment::from_line(cur, p));
                }
                current = Some(p);
            }
            ElementType::QuadTo => {
                let Some(cur) = current else {
                    return Err(GenerationFailure::new(
                        GenerationFailureKind::IllegalCommand,
                        format!("QUAD_TO without active subpath at index {idx}"),
                    ));
                };
                let c = checked_point(row[0], row[1], upem, idx)?;
                let p = checked_point(row[4], row[5], upem, idx)?;
                current_segments.push(CubicSegment::from_quad(cur, c, p));
                current = Some(p);
            }
            ElementType::CurveTo => {
                let Some(cur) = current else {
                    return Err(GenerationFailure::new(
                        GenerationFailureKind::IllegalCommand,
                        format!("CURVE_TO without active subpath at index {idx}"),
                    ));
                };
                let c1 = checked_point(row[0], row[1], upem, idx)?;
                let c2 = checked_point(row[2], row[3], upem, idx)?;
                let p = checked_point(row[4], row[5], upem, idx)?;
                current_segments.push(CubicSegment::new(cur, c1, c2, p));
                current = Some(p);
            }
            ElementType::Close => {
                let (Some(cur), Some(start)) = (current, subpath_start) else {
                    return Err(GenerationFailure::new(
                        GenerationFailureKind::IllegalCommand,
                        format!("CLOSE without active subpath at index {idx}"),
                    ));
                };
                let gap = cur.distance(start);
                if gap > 1e-4 {
                    current_segments.push(CubicSegment::from_line(cur, start));
                } else if let Some(last) = current_segments.last_mut() {
                    last.p3 = start;
                }
                if !current_segments.is_empty() {
                    contours.push(CubicContour::new(std::mem::take(&mut current_segments)));
                }
                current = None;
                subpath_start = None;
            }
        }
    }

    if !saw_end {
        return Err(GenerationFailure::new(
            GenerationFailureKind::MissingEnd,
            format!("no END token found within {} tokens", types.len()),
        ));
    }
    if contours.is_empty() {
        return Err(GenerationFailure::new(
            GenerationFailureKind::EmptyOutline,
            "decoded outline contains zero contours",
        ));
    }

    Ok(RawOutline::new(
        codepoint,
        contours,
        FillRule::NonZero,
        Some(HAN_ADVANCE_WIDTH),
    ))
}

fn checked_point(x: f32, y: f32, upem: f64, idx: usize) -> Result<Point, GenerationFailure> {
    if !x.is_finite() || !y.is_finite() {
        return Err(GenerationFailure::new(
            GenerationFailureKind::NonFiniteCoord,
            format!("non-finite coordinate ({x}, {y}) at index {idx}"),
        ));
    }
    let p = Point::new(f64::from(x) * upem, f64::from(y) * upem);
    if !p.is_finite() {
        return Err(GenerationFailure::new(
            GenerationFailureKind::NonFiniteCoord,
            format!("scaled coordinate overflow at index {idx}"),
        ));
    }
    Ok(p)
}

pub(crate) fn is_effectively_line(seg: &CubicSegment, tol: f64) -> bool {
    let dx = seg.p3.x - seg.p0.x;
    let dy = seg.p3.y - seg.p0.y;
    let len = dx.hypot(dy);
    if len <= 1e-9 {
        return seg.p1.distance(seg.p0) <= tol && seg.p2.distance(seg.p0) <= tol;
    }
    let d1 = point_to_segment_dist(seg.p1, seg.p0, seg.p3);
    let d2 = point_to_segment_dist(seg.p2, seg.p0, seg.p3);
    d1 <= tol && d2 <= tol
}

fn point_to_segment_dist(p: Point, a: Point, b: Point) -> f64 {
    let abx = b.x - a.x;
    let aby = b.y - a.y;
    let len2 = abx * abx + aby * aby;
    if len2 <= 1e-18 {
        return p.distance(a);
    }
    let t = (((p.x - a.x) * abx + (p.y - a.y) * aby) / len2).clamp(0.0, 1.0);
    let proj = Point::new(a.x + t * abx, a.y + t * aby);
    p.distance(proj)
}

fn normalize_contour_segments(contour: &CubicContour, merge_collinear: bool) -> CubicContour {
    let mut segs: Vec<CubicSegment> = contour
        .segments
        .iter()
        .copied()
        .filter(|s| {
            let chord = s.p0.distance(s.p3);
            chord > 1e-6 || s.p1.distance(s.p0) > 1e-6 || s.p2.distance(s.p0) > 1e-6
        })
        .collect();
    if !merge_collinear || segs.len() < 2 {
        return CubicContour::new(segs);
    }

    let mut merged: Vec<CubicSegment> = Vec::with_capacity(segs.len());
    for seg in segs.drain(..) {
        if let Some(prev) = merged.last_mut() {
            if is_effectively_line(prev, 1e-4)
                && is_effectively_line(&seg, 1e-4)
                && are_collinear_forward(prev.p0, prev.p3, seg.p3, 1e-3)
            {
                *prev = CubicSegment::from_line(prev.p0, seg.p3);
                continue;
            }
        }
        merged.push(seg);
    }
    if merged.len() >= 2 {
        let first = merged[0];
        let last = merged[merged.len() - 1];
        if is_effectively_line(&last, 1e-4)
            && is_effectively_line(&first, 1e-4)
            && are_collinear_forward(last.p0, last.p3, first.p3, 1e-3)
        {
            merged[0] = CubicSegment::from_line(last.p0, first.p3);
            merged.pop();
        }
    }
    CubicContour::new(merged)
}

fn are_collinear_forward(a: Point, b: Point, c: Point, tol: f64) -> bool {
    let abx = b.x - a.x;
    let aby = b.y - a.y;
    let bcx = c.x - b.x;
    let bcy = c.y - b.y;
    let lab = abx.hypot(aby);
    let lbc = bcx.hypot(bcy);
    if lab <= 1e-9 || lbc <= 1e-9 {
        return true;
    }
    let dot = (abx * bcx + aby * bcy) / (lab * lbc);
    dot > 0.9999 && point_to_segment_dist(b, a, c) <= tol
}

fn normalize_winding(contours: &mut [CubicContour], convention: WindingConvention) {
    let n = contours.len();
    let mut depths = vec![0usize; n];
    for (i, ci) in contours.iter().enumerate() {
        let Some(probe) = ci.segments.first().map(|s| s.eval(0.5)) else {
            continue;
        };
        let mut depth = 0usize;
        for (j, cj) in contours.iter().enumerate() {
            if i == j {
                continue;
            }
            if point_in_contour(probe, cj) {
                depth += 1;
            }
        }
        depths[i] = depth;
    }

    for (contour, depth) in contours.iter_mut().zip(depths) {
        let is_outer = depth.is_multiple_of(2);
        let desired = match (convention, is_outer) {
            (WindingConvention::CwOuter, true) | (WindingConvention::CcwOuter, false) => {
                Winding::Clockwise
            }
            (WindingConvention::CwOuter, false) | (WindingConvention::CcwOuter, true) => {
                Winding::CounterClockwise
            }
        };
        if let Some(current) = contour.winding() {
            if current != desired {
                contour.reverse();
            }
        }
    }
}

fn point_in_contour(pt: Point, contour: &CubicContour) -> bool {
    let Some(bbox) = contour.bbox() else {
        return false;
    };
    if pt.x < bbox.min_x || pt.x > bbox.max_x || pt.y < bbox.min_y || pt.y > bbox.max_y {
        return false;
    }
    // Even-odd horizontal ray casting over densely sampled cubic polylines.
    const SAMPLES: usize = 8;
    let mut inside = false;
    for seg in &contour.segments {
        let mut prev = seg.p0;
        for k in 1..=SAMPLES {
            let curr = if k == SAMPLES {
                seg.p3
            } else {
                seg.eval(k as f64 / SAMPLES as f64)
            };
            let crosses = (prev.y > pt.y) != (curr.y > pt.y);
            if crosses {
                let x_hit = prev.x + (pt.y - prev.y) * (curr.x - prev.x) / (curr.y - prev.y);
                if pt.x < x_hit {
                    inside = !inside;
                }
            }
            prev = curr;
        }
    }
    inside
}

fn normalize_subpath_start_point(contour: &mut CubicContour) {
    if contour.segments.len() <= 1 {
        return;
    }
    let mut best_idx = 0usize;
    let mut best_pt = contour.segments[0].p0;
    for (idx, seg) in contour.segments.iter().enumerate().skip(1) {
        let p = seg.p0;
        let better_y = p.y < best_pt.y - 1e-6;
        let tie_y = (p.y - best_pt.y).abs() <= 1e-6 && p.x < best_pt.x - 1e-6;
        if better_y || tie_y {
            best_idx = idx;
            best_pt = p;
        }
    }
    if best_idx > 0 {
        contour.segments.rotate_left(best_idx);
    }
}

fn normalize_subpath_order(contours: &mut [CubicContour]) {
    contours.sort_by(|a, b| {
        let pa = a.segments.first().map(|s| s.p0).unwrap_or(Point::new(0.0, 0.0));
        let pb = b.segments.first().map(|s| s.p0).unwrap_or(Point::new(0.0, 0.0));
        pa.y.total_cmp(&pb.y).then_with(|| pa.x.total_cmp(&pb.x))
    });
}
