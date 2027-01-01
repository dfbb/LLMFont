use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use llmfont_core::{
    parse_svg, rasterize_glyph, rasterize_outline, BBox, GrayBitmap, KangxiSvgIndex, RasterOptions,
};
use llmfont_img::{discover_kangxi_png_dataset, preprocess_file, PreprocessConfig};
use serde::{Deserialize, Serialize};

use crate::error::{VecError, VecResult};
use crate::hybrid::{vectorize_hybrid, HybridPolicyConfig};
use crate::pipeline::{
    validate_config, vectorize_with_backend, VectorizeConfig, VectorizeMode, VectorizeResult,
    VectorizerBackend,
};

pub const KANGXI_SVG_RESIDUAL_NOTE: &str = "kangxi-1716 reference SVGs originate from bitmap tracing and disclose residual tracing errors and scratches; compare alongside preprocessed PNG metrics.";

/// Configuration for unified `kangxi-1716` dual-path vectorization benchmarking.
#[derive(Debug, Clone)]
pub struct BenchmarkConfig {
    /// Optional explicit character subset; when `None`, uses all valid pairs (optionally capped).
    pub sample_chars: Option<Vec<char>>,
    pub max_samples: Option<usize>,
    pub raster_size: u32,
    pub preprocess: PreprocessConfig,
    pub vectorize: VectorizeConfig,
    pub hybrid_policy: HybridPolicyConfig,
}

impl Default for BenchmarkConfig {
    fn default() -> Self {
        Self {
            sample_chars: None,
            max_samples: None,
            raster_size: 128,
            preprocess: PreprocessConfig::default(),
            vectorize: VectorizeConfig::default(),
            hybrid_policy: HybridPolicyConfig::default(),
        }
    }
}

/// Verified PNG + alias-resolved SVG benchmark pair from `kangxi-1716`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchmarkPair {
    pub codepoint: char,
    pub source_id: String,
    pub png_path: PathBuf,
    pub svg_path: PathBuf,
    pub resolved_svg_codepoint: char,
}

/// Pair discovery result including explicit exclusion counts for radical headers and duplicates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KangxiDiscovery {
    pub pairs: Vec<BenchmarkPair>,
    pub excluded_radical_headers: usize,
    pub excluded_duplicates: usize,
}

/// Per-sample, per-mode benchmark record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModeBenchmarkEntry {
    pub mode: VectorizeMode,
    pub codepoint: char,
    pub source_id: String,
    pub succeeded: bool,
    pub failure_reason: Option<String>,
    pub escalated: bool,
    pub png_iou: Option<f64>,
    pub svg_aligned_iou: Option<f64>,
    pub svg_chamfer_upm: Option<f64>,
    pub segment_count: Option<usize>,
    pub contour_count: Option<usize>,
    pub hole_count: Option<usize>,
    pub self_intersections: Option<usize>,
    pub missing_extrema: Option<usize>,
    pub latency_ms: f64,
}

/// Aggregate summary for one mode across the identical benchmark split.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModeBenchmarkSummary {
    pub mode: VectorizeMode,
    pub total_samples: usize,
    pub succeeded: usize,
    pub failed: usize,
    pub failure_rate: f64,
    pub mean_png_iou: f64,
    pub mean_svg_aligned_iou: f64,
    pub mean_svg_chamfer_upm: f64,
    pub mean_segment_count: f64,
    pub self_intersection_rate: f64,
    pub mean_latency_ms: f64,
    pub total_latency_ms: f64,
    pub escalation_rate: f64,
}

/// Complete unified benchmark report across `geometric`, `starvector`, and `hybrid`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkReport {
    pub dataset_root: PathBuf,
    pub svg_note: String,
    pub excluded_radical_headers: usize,
    pub excluded_duplicates: usize,
    pub evaluated_pairs: usize,
    pub raster_size: u32,
    pub summaries: Vec<ModeBenchmarkSummary>,
    pub entries: Vec<ModeBenchmarkEntry>,
}

fn count_png_files(dir: &Path) -> usize {
    let Ok(rd) = fs::read_dir(dir) else {
        return 0;
    };
    rd.filter_map(Result::ok)
        .filter(|e| {
            let p = e.path();
            p.is_file()
                && p.extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
        })
        .count()
}

/// Discover `kangxi-1716` PNG/SVG pairs, honoring `font-config.json` aliases and excluding
/// `部首标题` and `重复字头`.
pub fn discover_kangxi_benchmark_pairs(
    kangxi_root: &Path,
    config: &BenchmarkConfig,
) -> VecResult<KangxiDiscovery> {
    let svg_index = KangxiSvgIndex::from_dataset_root(kangxi_root)?;
    let png_base = kangxi_root.join("sources/png");
    let headword_dir = png_base.join("字头PNG");
    let excluded_radical_headers = count_png_files(&png_base.join("部首标题"));
    let excluded_duplicates = count_png_files(&png_base.join("重复字头"));

    let mut pairs = Vec::new();
    if let Some(chars) = &config.sample_chars {
        for &ch in chars {
            let resolved = svg_index.resolve_codepoint(ch);
            let direct_png = headword_dir.join(format!("{ch}.png"));
            let png_path = if direct_png.is_file() {
                direct_png
            } else {
                headword_dir.join(format!("{resolved}.png"))
            };
            let svg_path = svg_index.svg_path(ch);
            if png_path.is_file() && svg_path.is_file() {
                pairs.push(BenchmarkPair {
                    codepoint: ch,
                    source_id: format!("kangxi/{ch}"),
                    png_path,
                    svg_path,
                    resolved_svg_codepoint: resolved,
                });
            }
        }
    } else {
        let discovered = discover_kangxi_png_dataset(&png_base)
            .map_err(|e| VecError::InvalidConfig(format!("failed discovering kangxi PNGs: {e}")))?;
        for sample in discovered {
            let ch = sample.character;
            let resolved = svg_index.resolve_codepoint(ch);
            let svg_path = svg_index.svg_path(ch);
            if svg_path.is_file() {
                pairs.push(BenchmarkPair {
                    codepoint: ch,
                    source_id: sample.source_id,
                    png_path: sample.path,
                    svg_path,
                    resolved_svg_codepoint: resolved,
                });
            }
        }
    }
    pairs.sort_by_key(|p| p.codepoint);
    if let Some(cap) = config.max_samples {
        pairs.truncate(cap);
    }

    Ok(KangxiDiscovery {
        pairs,
        excluded_radical_headers,
        excluded_duplicates,
    })
}

fn boundary_points(bmp: &GrayBitmap, threshold: u8) -> Vec<(i32, i32)> {
    let w = bmp.width as i32;
    let h = bmp.height as i32;
    let mut pts = Vec::new();
    for y in 0..h {
        for x in 0..w {
            if bmp.get(x as u32, y as u32) < threshold {
                continue;
            }
            let is_boundary = x == 0
                || y == 0
                || x + 1 == w
                || y + 1 == h
                || bmp.get((x - 1) as u32, y as u32) < threshold
                || bmp.get((x + 1) as u32, y as u32) < threshold
                || bmp.get(x as u32, (y - 1) as u32) < threshold
                || bmp.get(x as u32, (y + 1) as u32) < threshold;
            if is_boundary {
                pts.push((x, y));
            }
        }
    }
    pts
}

fn mean_nn_dist_px(from: &[(i32, i32)], to: &[(i32, i32)]) -> f64 {
    let mut sum = 0.0f64;
    for &(ax, ay) in from {
        let mut best_sq = i64::MAX;
        for &(bx, by) in to {
            let dx = (ax - bx) as i64;
            let dy = (ay - by) as i64;
            let d2 = dx * dx + dy * dy;
            if d2 < best_sq {
                best_sq = d2;
                if d2 == 0 {
                    break;
                }
            }
        }
        sum += (best_sq as f64).sqrt();
    }
    sum / from.len() as f64
}

/// Symmetric boundary-pixel Euclidean Chamfer distance scaled into canonical UPM units.
pub fn compute_chamfer_distance_upm(
    a: &GrayBitmap,
    b: &GrayBitmap,
    view_box_side_upm: f64,
    threshold: u8,
) -> f64 {
    let pa = boundary_points(a, threshold);
    let pb = boundary_points(b, threshold);
    if pa.is_empty() && pb.is_empty() {
        return 0.0;
    }
    if pa.is_empty() || pb.is_empty() {
        return view_box_side_upm;
    }
    let scale = view_box_side_upm / f64::from(a.width.max(1));
    let d_ab = mean_nn_dist_px(&pa, &pb);
    let d_ba = mean_nn_dist_px(&pb, &pa);
    0.5 * (d_ab + d_ba) * scale
}

fn aligned_bbox_view(bbox: BBox, margin_frac: f64) -> (BBox, f64) {
    let side = bbox.width().max(bbox.height()).max(1.0);
    let total = side * (1.0 + 2.0 * margin_frac);
    let cx = 0.5 * (bbox.min_x + bbox.max_x);
    let cy = 0.5 * (bbox.min_y + bbox.max_y);
    (
        BBox::new(
            cx - 0.5 * total,
            cy - 0.5 * total,
            cx + 0.5 * total,
            cy + 0.5 * total,
        ),
        total,
    )
}

#[derive(Clone, Copy)]
struct RefSvg<'a> {
    bmp: &'a GrayBitmap,
    side_upm: f64,
    raster_size: u32,
    threshold: u8,
}

fn evaluate_entry(
    mode: VectorizeMode,
    pair: &BenchmarkPair,
    ref_svg: RefSvg<'_>,
    outcome: Result<(VectorizeResult, bool), String>,
    latency_ms: f64,
) -> ModeBenchmarkEntry {
    match outcome {
        Ok((res, escalated)) => {
            let (svg_aligned_iou, svg_chamfer_upm) = match res.glyph.bbox() {
                Some(gb) => {
                    let (vb, _) = aligned_bbox_view(gb, 0.08);
                    let opts = RasterOptions {
                        width: ref_svg.raster_size,
                        height: ref_svg.raster_size,
                        view_box: vb,
                        supersample: 4,
                    };
                    match rasterize_glyph(&res.glyph, &opts) {
                        Ok(g_bmp) => (
                            g_bmp.iou(ref_svg.bmp, ref_svg.threshold).ok(),
                            Some(compute_chamfer_distance_upm(
                                &g_bmp,
                                ref_svg.bmp,
                                ref_svg.side_upm,
                                ref_svg.threshold,
                            )),
                        ),
                        Err(_) => (None, None),
                    }
                }
                None => (None, None),
            };
            ModeBenchmarkEntry {
                mode,
                codepoint: pair.codepoint,
                source_id: pair.source_id.clone(),
                succeeded: true,
                failure_reason: None,
                escalated,
                png_iou: Some(res.metrics.iou),
                svg_aligned_iou,
                svg_chamfer_upm,
                segment_count: Some(res.metrics.segment_count),
                contour_count: Some(res.metrics.contour_count),
                hole_count: Some(res.metrics.hole_contour_count),
                self_intersections: Some(res.metrics.self_intersections),
                missing_extrema: Some(res.metrics.missing_extrema),
                latency_ms,
            }
        }
        Err(reason) => ModeBenchmarkEntry {
            mode,
            codepoint: pair.codepoint,
            source_id: pair.source_id.clone(),
            succeeded: false,
            failure_reason: Some(reason),
            escalated: false,
            png_iou: None,
            svg_aligned_iou: None,
            svg_chamfer_upm: None,
            segment_count: None,
            contour_count: None,
            hole_count: None,
            self_intersections: None,
            missing_extrema: None,
            latency_ms,
        },
    }
}

fn summarize_mode(mode: VectorizeMode, entries: &[ModeBenchmarkEntry]) -> ModeBenchmarkSummary {
    let subset: Vec<&ModeBenchmarkEntry> = entries.iter().filter(|e| e.mode == mode).collect();
    let total_samples = subset.len();
    let succeeded = subset.iter().filter(|e| e.succeeded).count();
    let failed = total_samples - succeeded;
    let total_latency_ms: f64 = subset.iter().map(|e| e.latency_ms).sum();
    let mean_opt = |f: fn(&ModeBenchmarkEntry) -> Option<f64>| -> f64 {
        let vals: Vec<f64> = subset.iter().filter_map(|e| f(e)).collect();
        if vals.is_empty() {
            0.0
        } else {
            vals.iter().sum::<f64>() / vals.len() as f64
        }
    };
    let si_hits = subset
        .iter()
        .filter(|e| e.self_intersections.is_some_and(|n| n > 0))
        .count();
    let escalated_count = subset.iter().filter(|e| e.escalated).count();
    let denom = total_samples.max(1) as f64;
    let ok_denom = succeeded.max(1) as f64;

    ModeBenchmarkSummary {
        mode,
        total_samples,
        succeeded,
        failed,
        failure_rate: failed as f64 / denom,
        mean_png_iou: mean_opt(|e| e.png_iou),
        mean_svg_aligned_iou: mean_opt(|e| e.svg_aligned_iou),
        mean_svg_chamfer_upm: mean_opt(|e| e.svg_chamfer_upm),
        mean_segment_count: mean_opt(|e| e.segment_count.map(|n| n as f64)),
        self_intersection_rate: si_hits as f64 / ok_denom,
        mean_latency_ms: total_latency_ms / denom,
        total_latency_ms,
        escalation_rate: escalated_count as f64 / denom,
    }
}

fn map_sample_err(err: VecError) -> VecResult<String> {
    match err {
        VecError::SourceUnusable { reason, .. }
        | VecError::VectorizationFailed { reason, .. } => Ok(reason),
        VecError::PathOps(e) => Ok(e.to_string()),
        VecError::Core(e) => Ok(e.to_string()),
        other => Err(other),
    }
}

/// Run `geometric`, optional `starvector`, and optional `hybrid` over the exact same
/// `kangxi-1716` split, registration, resolution, and failure accounting.
pub fn benchmark_vectorizers(
    kangxi_root: &Path,
    geometric_backend: &dyn VectorizerBackend,
    starvector_backend: Option<&dyn VectorizerBackend>,
    config: &BenchmarkConfig,
) -> VecResult<BenchmarkReport> {
    validate_config(&config.vectorize)?;
    config.hybrid_policy.validate()?;
    if config.raster_size == 0 {
        return Err(VecError::InvalidConfig(
            "benchmark raster_size must be > 0".into(),
        ));
    }

    let discovery = discover_kangxi_benchmark_pairs(kangxi_root, config)?;
    let mut entries = Vec::new();
    let threshold = config.vectorize.metrics_threshold;

    for pair in &discovery.pairs {
        let sample = preprocess_file(&pair.png_path, &config.preprocess).map_err(|e| {
            VecError::SourceUnusable {
                source_id: pair.source_id.clone(),
                rank: 0,
                reason: e.to_string(),
            }
        })?;
        let svg_text = fs::read_to_string(&pair.svg_path)?;
        let svg_outline = parse_svg(&svg_text, Some(pair.codepoint))?;
        let sb = svg_outline.bbox().ok_or_else(|| {
            VecError::InvalidConfig(format!("reference SVG {} has empty bbox", pair.svg_path.display()))
        })?;
        let (svg_vb, svg_side_upm) = aligned_bbox_view(sb, 0.08);
        let svg_bmp = rasterize_outline(
            &svg_outline,
            &RasterOptions {
                width: config.raster_size,
                height: config.raster_size,
                view_box: svg_vb,
                supersample: 4,
            },
        )?;

        let ref_svg = RefSvg {
            bmp: &svg_bmp,
            side_upm: svg_side_upm,
            raster_size: config.raster_size,
            threshold,
        };

        // Path B: Geometric
        let t0 = Instant::now();
        let geo_out = match vectorize_with_backend(
            &sample,
            pair.codepoint,
            &pair.source_id,
            0,
            geometric_backend,
            &config.vectorize,
        ) {
            Ok(res) => Ok((res, false)),
            Err(e) => Err(map_sample_err(e)?),
        };
        entries.push(evaluate_entry(
            VectorizeMode::Geometric,
            pair,
            ref_svg,
            geo_out,
            t0.elapsed().as_secs_f64() * 1000.0,
        ));

        if let Some(sv_backend) = starvector_backend {
            // Path A: StarVector-8B
            let t1 = Instant::now();
            let sv_out = match vectorize_with_backend(
                &sample,
                pair.codepoint,
                &pair.source_id,
                0,
                sv_backend,
                &config.vectorize,
            ) {
                Ok(res) => Ok((res, false)),
                Err(e) => Err(map_sample_err(e)?),
            };
            entries.push(evaluate_entry(
                VectorizeMode::StarVector,
                pair,
                ref_svg,
                sv_out,
                t1.elapsed().as_secs_f64() * 1000.0,
            ));

            // Default hybrid escalation policy
            let t2 = Instant::now();
            let hy_out = match vectorize_hybrid(
                &sample,
                pair.codepoint,
                &pair.source_id,
                0,
                geometric_backend,
                sv_backend,
                &config.vectorize,
                &config.hybrid_policy,
            ) {
                Ok((res, dec)) => Ok((res, dec.escalated)),
                Err(e) => Err(map_sample_err(e)?),
            };
            entries.push(evaluate_entry(
                VectorizeMode::Hybrid,
                pair,
                ref_svg,
                hy_out,
                t2.elapsed().as_secs_f64() * 1000.0,
            ));
        }
    }

    let mut summaries = vec![summarize_mode(VectorizeMode::Geometric, &entries)];
    if starvector_backend.is_some() {
        summaries.push(summarize_mode(VectorizeMode::StarVector, &entries));
        summaries.push(summarize_mode(VectorizeMode::Hybrid, &entries));
    }

    Ok(BenchmarkReport {
        dataset_root: kangxi_root.to_path_buf(),
        svg_note: KANGXI_SVG_RESIDUAL_NOTE.into(),
        excluded_radical_headers: discovery.excluded_radical_headers,
        excluded_duplicates: discovery.excluded_duplicates,
        evaluated_pairs: discovery.pairs.len(),
        raster_size: config.raster_size,
        summaries,
        entries,
    })
}
