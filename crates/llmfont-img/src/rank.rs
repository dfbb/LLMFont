use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::preprocess::NormalizedSampleImage;

/// Weights for the five deterministic quality sub-scores (all higher-is-better in `[0, 1]`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct QualityWeights {
    pub sharpness: f64,
    pub completeness: f64,
    pub centering: f64,
    pub stroke_clarity: f64,
    pub noise_level: f64,
}

impl Default for QualityWeights {
    fn default() -> Self {
        Self {
            sharpness: 0.25,
            completeness: 0.25,
            centering: 0.15,
            stroke_clarity: 0.20,
            noise_level: 0.15,
        }
    }
}

/// Composite and per-metric quality scores for workspace persistence.
/// Every metric is normalized to `[0.0, 1.0]` where higher is better
/// (`noise_level = 1.0` means clean/noise-free; `0.0` means heavily noisy).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct QualityScore {
    pub sharpness: f64,
    pub completeness: f64,
    pub centering: f64,
    pub stroke_clarity: f64,
    pub noise_level: f64,
    pub border_clipping_penalty: f64,
    pub ink_ratio: f64,
    pub composite: f64,
}

/// Preprocessed Sample Image ready to be scored and ranked against siblings for a character.
#[derive(Debug, Clone)]
pub struct SampleCandidate {
    pub source_id: String,
    pub character: char,
    pub path: Option<PathBuf>,
    pub pinned_primary: bool,
    pub normalized: NormalizedSampleImage,
}

/// Deterministically ranked Sample Image with persisted quality breakdown.
#[derive(Debug, Clone)]
pub struct RankedSample {
    pub source_id: String,
    pub character: char,
    pub path: Option<PathBuf>,
    pub rank: usize,
    pub pinned_primary: bool,
    pub score: QualityScore,
    pub normalized: NormalizedSampleImage,
}

/// Score a single preprocessed Sample Image deterministically across all five quality dimensions.
pub fn score_sample(normalized: &NormalizedSampleImage, weights: &QualityWeights) -> QualityScore {
    let d = &normalized.diagnostics;
    let sharpness = d.source_sharpness.clamp(0.0, 1.0);
    let ink_ratio = d.ink_ratio.clamp(0.0, 1.0);
    let ink_sanity = if ink_ratio < 0.06 {
        (ink_ratio / 0.06).clamp(0.0, 1.0)
    } else if ink_ratio <= 0.45 {
        1.0
    } else {
        ((0.85 - ink_ratio) / 0.40).clamp(0.0, 1.0)
    };
    let border_clipping_penalty = (d.border_clipping_fraction * 6.0).clamp(0.0, 1.0);
    let confidence_bonus = if d.low_confidence { 0.0 } else { 0.10 };
    let completeness =
        ((1.0 - border_clipping_penalty) * 0.65 + ink_sanity * 0.25 + confidence_bonus)
            .clamp(0.0, 1.0);
    let centering = d.source_centering.clamp(0.0, 1.0);

    let fg_total = normalized.mask.ink_count(128);
    let solid_frac = if fg_total == 0 {
        0.0
    } else {
        let solid = normalized
            .mask
            .pixels
            .iter()
            .zip(normalized.gray.pixels.iter())
            .filter(|(&m, &g)| m >= 128 && g >= 200)
            .count();
        solid as f64 / fg_total as f64
    };
    let stroke_clarity = (d.source_contrast.clamp(0.0, 1.0) * 0.65 + solid_frac * 0.35).clamp(0.0, 1.0);

    let low_conf_penalty = if d.low_confidence { 0.10 } else { 0.0 };
    let noise_level = (1.0 - d.source_noise.clamp(0.0, 1.0) - low_conf_penalty).clamp(0.0, 1.0);

    let w_sum = weights.sharpness
        + weights.completeness
        + weights.centering
        + weights.stroke_clarity
        + weights.noise_level;
    let composite = if w_sum > 0.0 && w_sum.is_finite() {
        ((weights.sharpness * sharpness
            + weights.completeness * completeness
            + weights.centering * centering
            + weights.stroke_clarity * stroke_clarity
            + weights.noise_level * noise_level)
            / w_sum)
            .clamp(0.0, 1.0)
    } else {
        0.0
    };

    QualityScore {
        sharpness,
        completeness,
        centering,
        stroke_clarity,
        noise_level,
        border_clipping_penalty,
        ink_ratio,
        composite,
    }
}

/// Rank candidates for one character. Any `pinned_primary` entry always ranks first,
/// followed deterministically by composite score, completeness, sharpness, and `source_id`.
pub fn rank_samples(
    candidates: Vec<SampleCandidate>,
    weights: &QualityWeights,
) -> Vec<RankedSample> {
    let mut scored: Vec<RankedSample> = candidates
        .into_iter()
        .map(|c| {
            let score = score_sample(&c.normalized, weights);
            RankedSample {
                source_id: c.source_id,
                character: c.character,
                path: c.path,
                rank: 0,
                pinned_primary: c.pinned_primary,
                score,
                normalized: c.normalized,
            }
        })
        .collect();

    scored.sort_by(|a, b| {
        b.pinned_primary
            .cmp(&a.pinned_primary)
            .then_with(|| b.score.composite.total_cmp(&a.score.composite))
            .then_with(|| b.score.completeness.total_cmp(&a.score.completeness))
            .then_with(|| b.score.sharpness.total_cmp(&a.score.sharpness))
            .then_with(|| a.source_id.cmp(&b.source_id))
    });

    for (rank, item) in scored.iter_mut().enumerate() {
        item.rank = rank;
    }
    scored
}

/// Group candidates by character and rank each group deterministically.
pub fn rank_samples_by_char(
    candidates: Vec<SampleCandidate>,
    weights: &QualityWeights,
) -> BTreeMap<char, Vec<RankedSample>> {
    let mut grouped: BTreeMap<char, Vec<SampleCandidate>> = BTreeMap::new();
    for c in candidates {
        grouped.entry(c.character).or_default().push(c);
    }
    grouped
        .into_iter()
        .map(|(ch, list)| (ch, rank_samples(list, weights)))
        .collect()
}
