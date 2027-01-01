use std::collections::{BTreeMap, VecDeque};

use llmfont_core::{
    rasterize_glyph, BBox, CanonicalGlyph, GlyphProvenance, GrayBitmap, RasterOptions, RawOutline,
    Winding, CANONICAL_ASCENDER, CANONICAL_DESCENDER, CANONICAL_UPEM,
};
use llmfont_img::{NormalizedSampleImage, RankedSample};
use llmfont_pathops::{
    cleanup_outline_with_report, find_self_intersections, missing_extrema_count, CleanupConfig,
    CleanupReport, MetricsPolicy,
};
use serde::{Deserialize, Serialize};

use crate::error::{VecError, VecResult};
use crate::extractor::{SampleGlyphExtractor, StarVectorProvider};
use crate::geometric::{GeometricConfig, GeometricVectorizer};
use crate::hybrid::HybridPolicyConfig;

/// Vectorization backend selection (`starvector` and `hybrid` arrive in Ticket 10).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VectorizeMode {
    #[default]
    Geometric,
    StarVector,
    Hybrid,
}

/// Pluggable raw-outline vectorization backend (Path B geometric, Path A StarVector-8B in Ticket 10).
pub trait VectorizerBackend {
    fn mode(&self) -> VectorizeMode;
    fn vectorize_raw(
        &self,
        sample: &NormalizedSampleImage,
        codepoint: char,
    ) -> VecResult<RawOutline>;
}

/// End-to-end vectorization, cleanup, and quality-gate configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorizeConfig {
    pub mode: VectorizeMode,
    pub geometric: GeometricConfig,
    pub cleanup: CleanupConfig,
    pub min_iou: f64,
    pub metrics_threshold: u8,
}

impl Default for VectorizeConfig {
    fn default() -> Self {
        Self {
            mode: VectorizeMode::Geometric,
            geometric: GeometricConfig::default(),
            cleanup: CleanupConfig::default(),
            min_iou: 0.70,
            metrics_threshold: 128,
        }
    }
}

/// Serializable summary of `llmfont_pathops::CleanupReport`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CleanupSummary {
    pub rolled_back_refit: bool,
    pub input_contours: usize,
    pub output_contours: usize,
    pub input_segments: usize,
    pub output_segments: usize,
}

impl From<CleanupReport> for CleanupSummary {
    fn from(r: CleanupReport) -> Self {
        Self {
            rolled_back_refit: r.rolled_back_refit,
            input_contours: r.input_contours,
            output_contours: r.output_contours,
            input_segments: r.input_segments,
            output_segments: r.output_segments,
        }
    }
}

/// Back-rendered fidelity and topological integrity metrics for a vectorized glyph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorizeMetrics {
    pub iou: f64,
    pub center_shift_x_upm: f64,
    pub contour_count: usize,
    pub outer_contour_count: usize,
    pub hole_contour_count: usize,
    pub segment_count: usize,
    pub self_intersections: usize,
    pub missing_extrema: usize,
    pub input_components: usize,
    pub detached_components_preserved: bool,
    pub input_holes: usize,
    pub counters_preserved: bool,
    pub raster_width: u32,
    pub raster_height: u32,
}

/// Validated `CanonicalGlyph` paired with back-rendered metrics and cleanup report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorizeResult {
    pub glyph: CanonicalGlyph,
    pub mode: VectorizeMode,
    pub metrics: VectorizeMetrics,
    pub cleanup: CleanupSummary,
}

/// Stage at which an individual unconfirmed Sample Image attempt failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureStage {
    SourceUnusable,
    Vectorization,
    CandidateCleanup,
    QualityCheck,
}

/// Recorded cause for a single failed Sample Image candidate during multi-sample fallback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SampleAttemptFailure {
    pub source_id: String,
    pub rank: u32,
    pub stage: FailureStage,
    pub reason: String,
}

/// Validated Sample Glyph selected from a character's ranked candidate pool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcceptedSample {
    pub glyph: CanonicalGlyph,
    pub source_id: String,
    pub rank: u32,
    pub mode: VectorizeMode,
    pub metrics: VectorizeMetrics,
    pub cleanup: CleanupSummary,
    pub prior_failures: Vec<SampleAttemptFailure>,
}

/// Outcome of Sample Glyph extraction across all ranked candidates for one character.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SampleExtractionOutcome {
    Accepted(Box<AcceptedSample>),
    FallbackToMissing {
        codepoint: char,
        failures: Vec<SampleAttemptFailure>,
    },
}

/// Extract a single character's Sample Glyph across ranked candidates using `config.mode`.
pub fn extract_sample_glyph(
    codepoint: char,
    candidates: &[RankedSample],
    config: &VectorizeConfig,
) -> VecResult<SampleExtractionOutcome> {
    validate_config(config)?;
    match config.mode {
        VectorizeMode::Geometric => SampleGlyphExtractor::new(
            config.clone(),
            HybridPolicyConfig::default(),
            StarVectorProvider::Disabled,
        )?
        .extract(codepoint, candidates),
        mode => Err(VecError::BackendUnavailable {
            mode,
            detail: "StarVector-8B backend is not configured in this build".into(),
        }),
    }
}

/// Extract a Sample Glyph across ranked candidates through a pluggable backend.
///
/// Respects `pinned_primary` first, then ascending `rank`. Falls through only on unusable
/// source samples, vectorization failures, candidate cleanup rejections, or low-IoU quality
/// failures; backend/config/downstream errors propagate immediately.
pub fn extract_sample_glyph_with_backend(
    codepoint: char,
    candidates: &[RankedSample],
    backend: &dyn VectorizerBackend,
    config: &VectorizeConfig,
) -> VecResult<SampleExtractionOutcome> {
    extract_sample_glyph_with_runner(codepoint, candidates, config, |sample, ch, sid, rank| {
        vectorize_with_backend(sample, ch, sid, rank, backend, config)
    })
}

/// Single shared ranked-candidate fallback loop used by `pipeline`, `hybrid`, and [`SampleGlyphExtractor`].
pub(crate) fn extract_sample_glyph_with_runner(
    codepoint: char,
    candidates: &[RankedSample],
    config: &VectorizeConfig,
    mut run_candidate: impl FnMut(
        &NormalizedSampleImage,
        char,
        &str,
        u32,
    ) -> VecResult<VectorizeResult>,
) -> VecResult<SampleExtractionOutcome> {
    validate_config(config)?;
    for cand in candidates {
        if cand.character != codepoint {
            return Err(VecError::InvalidConfig(format!(
                "candidate '{}' belongs to U+{:04X}, expected U+{:04X}",
                cand.source_id, cand.character as u32, codepoint as u32
            )));
        }
    }

    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by_key(|&i| (!candidates[i].pinned_primary, candidates[i].rank));

    let mut failures = Vec::new();
    for idx in order {
        let cand = &candidates[idx];
        let rank = u32::try_from(cand.rank).map_err(|_| {
            VecError::InvalidConfig(format!(
                "rank {} for '{}' exceeds u32::MAX",
                cand.rank, cand.source_id
            ))
        })?;
        match run_candidate(&cand.normalized, codepoint, &cand.source_id, rank) {
            Ok(res) => {
                if res.metrics.iou < config.min_iou {
                    failures.push(SampleAttemptFailure {
                        source_id: cand.source_id.clone(),
                        rank,
                        stage: FailureStage::QualityCheck,
                        reason: format!(
                            "back-rendered ({:?}) IoU {:.4} below threshold {:.4}",
                            res.mode, res.metrics.iou, config.min_iou
                        ),
                    });
                    continue;
                }
                if res.metrics.self_intersections > 0 {
                    failures.push(SampleAttemptFailure {
                        source_id: cand.source_id.clone(),
                        rank,
                        stage: FailureStage::QualityCheck,
                        reason: format!(
                            "glyph retained {} self-intersections",
                            res.metrics.self_intersections
                        ),
                    });
                    continue;
                }
                return Ok(SampleExtractionOutcome::Accepted(Box::new(AcceptedSample {
                    glyph: res.glyph,
                    source_id: cand.source_id.clone(),
                    rank,
                    mode: res.mode,
                    metrics: res.metrics,
                    cleanup: res.cleanup,
                    prior_failures: failures,
                })));
            }
            Err(VecError::SourceUnusable { reason, .. }) => {
                failures.push(SampleAttemptFailure {
                    source_id: cand.source_id.clone(),
                    rank,
                    stage: FailureStage::SourceUnusable,
                    reason,
                });
            }
            Err(VecError::VectorizationFailed { reason, .. }) => {
                failures.push(SampleAttemptFailure {
                    source_id: cand.source_id.clone(),
                    rank,
                    stage: FailureStage::Vectorization,
                    reason,
                });
            }
            Err(VecError::PathOps(e)) => {
                failures.push(SampleAttemptFailure {
                    source_id: cand.source_id.clone(),
                    rank,
                    stage: FailureStage::CandidateCleanup,
                    reason: e.to_string(),
                });
            }
            Err(VecError::Core(e)) => {
                failures.push(SampleAttemptFailure {
                    source_id: cand.source_id.clone(),
                    rank,
                    stage: FailureStage::CandidateCleanup,
                    reason: e.to_string(),
                });
            }
            Err(err) => return Err(err),
        }
    }

    Ok(SampleExtractionOutcome::FallbackToMissing {
        codepoint,
        failures,
    })
}

/// Extract Sample Glyphs for every character in a deterministically ranked map.
pub fn extract_sample_glyphs(
    by_char: &BTreeMap<char, Vec<RankedSample>>,
    config: &VectorizeConfig,
) -> VecResult<BTreeMap<char, SampleExtractionOutcome>> {
    let mut out = BTreeMap::new();
    for (&ch, candidates) in by_char {
        out.insert(ch, extract_sample_glyph(ch, candidates, config)?);
    }
    Ok(out)
}

/// Re-run downstream cleanup/validation on an already-confirmed Sample Glyph.
///
/// Errors are always surfaced as `VecError::DownstreamCleanupError` with original
/// `source_id`/`rank` preserved — never downgraded to `MissingGlyph` or silently replaced.
pub fn revalidate_confirmed_sample_glyph(
    glyph: &CanonicalGlyph,
    policy: MetricsPolicy,
    cleanup_config: &CleanupConfig,
) -> VecResult<(CanonicalGlyph, CleanupSummary)> {
    let (source_id, rank) = match glyph.provenance() {
        GlyphProvenance::SampleGlyph { source_id, rank } => (source_id.clone(), *rank),
        other => {
            return Err(VecError::InvalidConfig(format!(
                "expected GlyphProvenance::SampleGlyph, got {other:?}"
            )));
        }
    };
    let raw = glyph.to_raw_outline();
    match cleanup_outline_with_report(&raw, glyph.provenance().clone(), policy, cleanup_config) {
        Ok((cleaned, report)) => Ok((cleaned, report.into())),
        Err(err) => Err(VecError::DownstreamCleanupError {
            codepoint: glyph.codepoint(),
            source_id,
            rank,
            reason: err.to_string(),
        }),
    }
}

/// Vectorize a single preprocessed `NormalizedSampleImage` using the configured mode.
pub fn vectorize_sample(
    sample: &NormalizedSampleImage,
    codepoint: char,
    source_id: impl Into<String>,
    rank: u32,
    config: &VectorizeConfig,
) -> VecResult<VectorizeResult> {
    match config.mode {
        VectorizeMode::Geometric => {
            let backend = GeometricVectorizer::new(config.geometric);
            vectorize_with_backend(sample, codepoint, source_id, rank, &backend, config)
        }
        mode => Err(VecError::BackendUnavailable {
            mode,
            detail: "StarVector-8B backend is not configured in this build".into(),
        }),
    }
}

/// Vectorize a single `NormalizedSampleImage` through a caller-supplied backend and `llmfont-pathops`.
pub fn vectorize_with_backend(
    sample: &NormalizedSampleImage,
    codepoint: char,
    source_id: impl Into<String>,
    rank: u32,
    backend: &dyn VectorizerBackend,
    config: &VectorizeConfig,
) -> VecResult<VectorizeResult> {
    validate_config(config)?;
    let source_id = source_id.into();
    if source_id.is_empty() {
        return Err(VecError::InvalidConfig(
            "source_id must not be empty".into(),
        ));
    }
    if sample.width == 0 || sample.height == 0 || !sample.is_usable() {
        return Err(VecError::SourceUnusable {
            source_id,
            rank,
            reason: "sample image is empty or has zero dimensions".into(),
        });
    }

    let raw = match backend.vectorize_raw(sample, codepoint) {
        Ok(outline) => outline,
        Err(VecError::VectorizationFailed { reason, .. }) => {
            return Err(VecError::VectorizationFailed {
                source_id,
                rank,
                reason,
            });
        }
        Err(VecError::SourceUnusable { reason, .. }) => {
            return Err(VecError::SourceUnusable {
                source_id,
                rank,
                reason,
            });
        }
        Err(other) => return Err(other),
    };

    let raw_bbox = raw.bbox();
    let provenance = GlyphProvenance::SampleGlyph {
        source_id: source_id.clone(),
        rank,
    };
    let (glyph, report) =
        cleanup_outline_with_report(&raw, provenance, MetricsPolicy::HanCentered1000, &config.cleanup)?;
    let center_shift_x_upm = match (raw_bbox, glyph.bbox()) {
        (Some(rb), Some(gb)) => 0.5 * (gb.min_x + gb.max_x) - 0.5 * (rb.min_x + rb.max_x),
        _ => 0.0,
    };
    let metrics =
        compute_vectorize_metrics(&glyph, sample, center_shift_x_upm, config.metrics_threshold)?;

    Ok(VectorizeResult {
        glyph,
        mode: backend.mode(),
        metrics,
        cleanup: report.into(),
    })
}

/// Compute back-rendered IoU and topological integrity metrics comparing a `CanonicalGlyph`
/// against its originating preprocessed `NormalizedSampleImage`.
pub fn compute_vectorize_metrics(
    glyph: &CanonicalGlyph,
    sample: &NormalizedSampleImage,
    center_shift_x_upm: f64,
    threshold: u8,
) -> VecResult<VectorizeMetrics> {
    if !center_shift_x_upm.is_finite() {
        return Err(VecError::InvalidConfig(
            "center_shift_x_upm must be finite".into(),
        ));
    }
    let opts = RasterOptions {
        width: sample.width,
        height: sample.height,
        view_box: BBox::new(
            center_shift_x_upm,
            CANONICAL_DESCENDER,
            CANONICAL_UPEM + center_shift_x_upm,
            CANONICAL_ASCENDER,
        ),
        supersample: 4,
    };
    let rendered = rasterize_glyph(glyph, &opts)?;
    let iou = rendered.iou(&sample.mask, threshold)?;

    let mut outer_contour_count = 0usize;
    let mut hole_contour_count = 0usize;
    for contour in glyph.contours() {
        match contour.winding() {
            Some(Winding::Clockwise) => outer_contour_count += 1,
            Some(Winding::CounterClockwise) => hole_contour_count += 1,
            None => {}
        }
    }
    let self_intersections = find_self_intersections(glyph.contours()).len();
    let missing_extrema = missing_extrema_count(glyph.contours(), 1e-4);
    let input_components = count_8_connected_components(&sample.mask, threshold);
    let input_holes = count_input_holes(&sample.mask, threshold);

    Ok(VectorizeMetrics {
        iou,
        center_shift_x_upm,
        contour_count: glyph.contour_count(),
        outer_contour_count,
        hole_contour_count,
        segment_count: glyph.segment_count(),
        self_intersections,
        missing_extrema,
        input_components,
        detached_components_preserved: outer_contour_count >= input_components,
        input_holes,
        counters_preserved: hole_contour_count >= input_holes,
        raster_width: sample.width,
        raster_height: sample.height,
    })
}

pub(crate) fn validate_config(config: &VectorizeConfig) -> VecResult<()> {
    config.geometric.validate()?;
    if !config.min_iou.is_finite() || !(0.0..=1.0).contains(&config.min_iou) {
        return Err(VecError::InvalidConfig(format!(
            "min_iou must be in [0.0, 1.0], got {}",
            config.min_iou
        )));
    }
    Ok(())
}

fn count_8_connected_components(mask: &GrayBitmap, threshold: u8) -> usize {
    let w = mask.width as usize;
    let h = mask.height as usize;
    let mut visited = vec![false; w * h];
    let mut queue = VecDeque::new();
    let mut count = 0usize;

    for y in 0..h {
        for x in 0..w {
            let start = y * w + x;
            if visited[start] || mask.pixels[start] < threshold {
                continue;
            }
            count += 1;
            visited[start] = true;
            queue.push_back((x, y));
            while let Some((cx, cy)) = queue.pop_front() {
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = cx as isize + dx;
                        let ny = cy as isize + dy;
                        if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                            continue;
                        }
                        let ni = (ny as usize) * w + (nx as usize);
                        if !visited[ni] && mask.pixels[ni] >= threshold {
                            visited[ni] = true;
                            queue.push_back((nx as usize, ny as usize));
                        }
                    }
                }
            }
        }
    }
    count
}

/// Count interior background holes (4-connected background components not touching the border).
pub fn count_input_holes(mask: &GrayBitmap, threshold: u8) -> usize {
    let w = mask.width as usize;
    let h = mask.height as usize;
    if w == 0 || h == 0 {
        return 0;
    }
    let mut visited = vec![false; w * h];
    let mut queue = VecDeque::new();

    let enqueue_bg = |x: usize, y: usize, visited: &mut [bool], queue: &mut VecDeque<(usize, usize)>| {
        let i = y * w + x;
        if !visited[i] && mask.pixels[i] < threshold {
            visited[i] = true;
            queue.push_back((x, y));
        }
    };

    for x in 0..w {
        enqueue_bg(x, 0, &mut visited, &mut queue);
        enqueue_bg(x, h - 1, &mut visited, &mut queue);
    }
    for y in 0..h {
        enqueue_bg(0, y, &mut visited, &mut queue);
        enqueue_bg(w - 1, y, &mut visited, &mut queue);
    }
    let flood = |visited: &mut [bool], queue: &mut VecDeque<(usize, usize)>| {
        while let Some((cx, cy)) = queue.pop_front() {
            for (nx, ny) in [
                (cx.checked_sub(1), Some(cy)),
                (Some(cx + 1).filter(|&v| v < w), Some(cy)),
                (Some(cx), cy.checked_sub(1)),
                (Some(cx), Some(cy + 1).filter(|&v| v < h)),
            ] {
                if let (Some(x), Some(y)) = (nx, ny) {
                    let ni = y * w + x;
                    if !visited[ni] && mask.pixels[ni] < threshold {
                        visited[ni] = true;
                        queue.push_back((x, y));
                    }
                }
            }
        }
    };
    flood(&mut visited, &mut queue);

    let mut holes = 0usize;
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if !visited[i] && mask.pixels[i] < threshold {
                holes += 1;
                visited[i] = true;
                queue.push_back((x, y));
                flood(&mut visited, &mut queue);
            }
        }
    }
    holes
}
