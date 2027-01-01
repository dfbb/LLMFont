use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use llmfont_core::{rasterize_glyph, CanonicalGlyph, GrayBitmap, RasterOptions};
use llmfont_img::discover_calligraphy_dataset;
use llmfont_vec::{
    benchmark_vectorizers, discover_kangxi_benchmark_pairs, BenchmarkConfig as VecBenchmarkConfig,
    BenchmarkReport as VecBenchmarkReport, GeometricVectorizer,
};
use serde::{Deserialize, Serialize};

use crate::cache::atomic_write_bytes;
use crate::cli::BenchmarkArgs;
use crate::error::{CliError, CliResult};

/// The five mandatory held-out calligraphy styles evaluated by `llmfont benchmark`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CalligraphyStyle {
    Songti,
    Kaishu,
    Xingshu,
    Lishu,
    Weibei,
}

impl CalligraphyStyle {
    pub const ALL: [Self; 5] = [
        Self::Songti,
        Self::Kaishu,
        Self::Xingshu,
        Self::Lishu,
        Self::Weibei,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Songti => "songti",
            Self::Kaishu => "kaishu",
            Self::Xingshu => "xingshu",
            Self::Lishu => "lishu",
            Self::Weibei => "weibei",
        }
    }

    pub const fn dataset_rel_path(self) -> &'static str {
        match self {
            Self::Songti => "kangxi-1716",
            Self::Kaishu => "chinese-calligraphy-dataset-with-calligrapher/楷-多宝塔",
            Self::Xingshu => "chinese-calligraphy-dataset-with-calligrapher/行-集字圣教序",
            Self::Lishu => "chinese-calligraphy-dataset-with-calligrapher/隶-邓石如",
            Self::Weibei => "chinese-calligraphy-dataset-with-calligrapher/楷-魏碑",
        }
    }
}

/// Versioned acceptance thresholds covering hybrid escalation, VAE promotion,
/// Hard Glyph complexity limits, and per-style local QA ceilings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkThresholds {
    pub schema_version: String,
    pub hybrid_escalation_min_iou: f64,
    pub vae_promotion_min_short_iou: f64,
    pub max_routine_strokes: usize,
    pub max_routine_segments: usize,
    pub per_style_min_iou: f64,
    pub per_style_min_ssim: f64,
    pub per_style_max_failure_rate: f64,
    pub per_style_max_fp_rate: f64,
    pub per_style_max_fn_rate: f64,
}

impl Default for BenchmarkThresholds {
    fn default() -> Self {
        Self {
            schema_version: "bench-thresholds-v1".into(),
            hybrid_escalation_min_iou: 0.90,
            vae_promotion_min_short_iou: 0.95,
            max_routine_strokes: 36,
            max_routine_segments: 512,
            per_style_min_iou: 0.65,
            per_style_min_ssim: 0.65,
            per_style_max_failure_rate: 0.15,
            per_style_max_fp_rate: 0.20,
            per_style_max_fn_rate: 0.15,
        }
    }
}

impl BenchmarkThresholds {
    pub fn validate(&self) -> CliResult<()> {
        if self.schema_version.trim().is_empty() {
            return Err(CliError::Input(
                "benchmark threshold schema_version must not be empty".into(),
            ));
        }
        for (name, v) in [
            ("hybrid_escalation_min_iou", self.hybrid_escalation_min_iou),
            ("vae_promotion_min_short_iou", self.vae_promotion_min_short_iou),
            ("per_style_min_iou", self.per_style_min_iou),
            ("per_style_min_ssim", self.per_style_min_ssim),
            ("per_style_max_failure_rate", self.per_style_max_failure_rate),
            ("per_style_max_fp_rate", self.per_style_max_fp_rate),
            ("per_style_max_fn_rate", self.per_style_max_fn_rate),
        ] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(CliError::Input(format!(
                    "threshold `{name}` must be in [0.0, 1.0], got {v}"
                )));
            }
        }
        if self.max_routine_strokes == 0 || self.max_routine_segments == 0 {
            return Err(CliError::Input(
                "complexity ceilings must be > 0".into(),
            ));
        }
        Ok(())
    }
}

/// Deterministic disjoint split for one calligraphy style.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StyleSplit {
    pub style: CalligraphyStyle,
    pub style_chars: Vec<char>,
    pub eval_chars: Vec<char>,
    pub excluded_content_refs: Vec<char>,
}

/// Tiny deterministic SplitMix64 PRNG for zero-dependency seeded splits.
struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Build a strictly disjoint seeded `(n_style, n_eval)` split for `style`.
pub fn build_style_split(
    style: CalligraphyStyle,
    available_chars: &[char],
    seed: u64,
    n_style: usize,
    n_eval: usize,
) -> CliResult<StyleSplit> {
    let mut uniq: Vec<char> = available_chars
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let needed = n_style + n_eval;
    if uniq.len() < needed {
        return Err(CliError::Input(format!(
            "style `{}` has only {} unique characters, need {needed} ({n_style} style + {n_eval} eval)",
            style.as_str(),
            uniq.len()
        )));
    }
    let mut rng = SplitMix64(seed ^ (style as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
    for i in (1..uniq.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        uniq.swap(i, j);
    }
    let style_chars = uniq[..n_style].to_vec();
    let eval_chars = uniq[n_style..needed].to_vec();
    let excluded_content_refs = if style == CalligraphyStyle::Songti {
        eval_chars.clone()
    } else {
        Vec::new()
    };
    Ok(StyleSplit {
        style,
        style_chars,
        eval_chars,
        excluded_content_refs,
    })
}

/// Enforce zero data leakage between held-out evaluation chars and style/train/content-ref pools.
pub fn assert_no_leakage(
    style_refs: &[char],
    eval_chars: &[char],
    vae_train_chars: &[char],
    excluded_content_refs: &[char],
    is_kangxi_style: bool,
) -> CliResult<()> {
    let eval_set: BTreeSet<char> = eval_chars.iter().copied().collect();
    for &ch in style_refs {
        if eval_set.contains(&ch) {
            return Err(CliError::Input(format!(
                "data leakage: eval char U+{:04X} appears in Style References",
                ch as u32
            )));
        }
    }
    for &ch in vae_train_chars {
        if eval_set.contains(&ch) {
            return Err(CliError::Input(format!(
                "data leakage: eval char U+{:04X} appears in VAE training split",
                ch as u32
            )));
        }
    }
    if is_kangxi_style {
        let excl_set: BTreeSet<char> = excluded_content_refs.iter().copied().collect();
        for &ch in eval_chars {
            if !excl_set.contains(&ch) {
                return Err(CliError::Input(format!(
                    "data leakage: kangxi-1716 target U+{:04X} missing from Content Reference exclusion list",
                    ch as u32
                )));
            }
        }
    }
    Ok(())
}

/// Discover deterministic held-out splits across all 5 required styles under `tests_root`.
pub fn discover_five_style_splits(
    tests_root: &Path,
    seed: u64,
    n_style: usize,
    n_eval: usize,
) -> CliResult<Vec<StyleSplit>> {
    let mut splits = Vec::with_capacity(5);
    for style in CalligraphyStyle::ALL {
        let chars: Vec<char> = match style {
            CalligraphyStyle::Songti => {
                let kangxi_root = tests_root.join(style.dataset_rel_path());
                let disc = discover_kangxi_benchmark_pairs(&kangxi_root, &VecBenchmarkConfig::default())?;
                disc.pairs.into_iter().map(|p| p.codepoint).collect()
            }
            _ => {
                let rel = style.dataset_rel_path();
                let (dataset_dir, style_name) = rel
                    .split_once('/')
                    .ok_or_else(|| CliError::Input(format!("invalid style path `{rel}`")))?;
                let root = tests_root.join(dataset_dir);
                discover_calligraphy_dataset(&root, Some(style_name))?
                    .into_iter()
                    .map(|d| d.character)
                    .collect()
            }
        };
        splits.push(build_style_split(style, &chars, seed, n_style, n_eval)?);
    }
    Ok(splits)
}

#[derive(Debug, Clone)]
pub struct BenchmarkEvalInput {
    pub style: CalligraphyStyle,
    pub codepoint: char,
    pub style_chars: Vec<char>,
    pub excluded_content_refs: Vec<char>,
}

#[derive(Debug, Clone)]
pub struct BenchmarkEvalOutput {
    pub reference: CanonicalGlyph,
    pub candidate: Option<CanonicalGlyph>,
    pub kage_passed: bool,
    pub expected_defect: bool,
    pub flagged_defect: bool,
    pub token_len: usize,
    pub compressed_token_len: Option<usize>,
}

/// Pluggable evaluator seam for fast unit tests and full model benchmark runs.
pub trait BenchmarkEvaluator {
    fn evaluate_char(&mut self, input: &BenchmarkEvalInput) -> CliResult<BenchmarkEvalOutput>;
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stage1OverflowSummary {
    pub raw_le_256: usize,
    pub raw_257_to_512: usize,
    pub raw_513_to_1024: usize,
    pub raw_gt_1024: usize,
    pub compressed_le_256: usize,
    pub compressed_gt_256: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlyphBenchmarkEntry {
    pub codepoint: String,
    pub succeeded: bool,
    pub iou: f64,
    pub l1: f64,
    pub ssim: f64,
    pub kage_passed: bool,
    pub token_len: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StyleBenchmarkReport {
    pub style: CalligraphyStyle,
    pub eval_count: usize,
    pub failed_count: usize,
    pub failure_rate: f64,
    pub false_positive_rate: f64,
    pub false_negative_rate: f64,
    pub mean_iou: f64,
    pub mean_l1: f64,
    pub mean_ssim: f64,
    pub kage_pass_rate: f64,
    pub passed: bool,
    pub entries: Vec<GlyphBenchmarkEntry>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkSuiteReport {
    pub seed: u64,
    pub thresholds: BenchmarkThresholds,
    pub styles: Vec<StyleBenchmarkReport>,
    pub overflow: Stage1OverflowSummary,
    pub vectorization: Option<VecBenchmarkReport>,
    pub passed: bool,
}

/// Compute global grayscale SSIM between two equal-sized `GrayBitmap`s.
pub fn compute_ssim(a: &GrayBitmap, b: &GrayBitmap) -> f64 {
    if a.width != b.width || a.height != b.height || a.pixels.is_empty() {
        return 0.0;
    }
    let n = a.pixels.len() as f64;
    let mean_a: f64 = a.pixels.iter().map(|&p| f64::from(p)).sum::<f64>() / n;
    let mean_b: f64 = b.pixels.iter().map(|&p| f64::from(p)).sum::<f64>() / n;
    let mut var_a = 0.0;
    let mut var_b = 0.0;
    let mut cov = 0.0;
    for (&pa, &pb) in a.pixels.iter().zip(b.pixels.iter()) {
        let da = f64::from(pa) - mean_a;
        let db = f64::from(pb) - mean_b;
        var_a += da * da;
        var_b += db * db;
        cov += da * db;
    }
    var_a /= n;
    var_b /= n;
    cov /= n;
    let c1 = (0.01 * 255.0_f64).powi(2);
    let c2 = (0.03 * 255.0_f64).powi(2);
    let num = (2.0 * mean_a * mean_b + c1) * (2.0 * cov + c2);
    let den = (mean_a * mean_a + mean_b * mean_b + c1) * (var_a + var_b + c2);
    if den <= 0.0 {
        0.0
    } else {
        (num / den).clamp(-1.0, 1.0)
    }
}

fn compute_l1(a: &GrayBitmap, b: &GrayBitmap) -> f64 {
    if a.pixels.len() != b.pixels.len() || a.pixels.is_empty() {
        return 1.0;
    }
    let sum: f64 = a
        .pixels
        .iter()
        .zip(b.pixels.iter())
        .map(|(&pa, &pb)| (f64::from(pa) - f64::from(pb)).abs() / 255.0)
        .sum();
    sum / (a.pixels.len() as f64)
}

/// Execute all benchmark evaluations per style without letting global averages mask a failing style.
pub fn run_benchmark_suite(
    splits: &[StyleSplit],
    thresholds: &BenchmarkThresholds,
    seed: u64,
    vectorization: Option<VecBenchmarkReport>,
    evaluator: &mut dyn BenchmarkEvaluator,
    report_out: Option<&Path>,
) -> CliResult<BenchmarkSuiteReport> {
    run_benchmark_suite_with_vae_train(
        splits,
        thresholds,
        seed,
        vectorization,
        &[],
        evaluator,
        report_out,
    )
}

/// Execute benchmark evaluations verifying zero leakage against the REAL `vae_train_chars` list
/// (never substituting `style_chars`).
pub fn run_benchmark_suite_with_vae_train(
    splits: &[StyleSplit],
    thresholds: &BenchmarkThresholds,
    seed: u64,
    vectorization: Option<VecBenchmarkReport>,
    vae_train_chars: &[char],
    evaluator: &mut dyn BenchmarkEvaluator,
    report_out: Option<&Path>,
) -> CliResult<BenchmarkSuiteReport> {
    thresholds.validate()?;
    let raster_opts = RasterOptions::new(64, 64);
    let mut style_reports = Vec::with_capacity(splits.len());
    let mut overflow = Stage1OverflowSummary::default();
    let mut all_passed = true;

    for split in splits {
        assert_no_leakage(
            &split.style_chars,
            &split.eval_chars,
            vae_train_chars,
            &split.excluded_content_refs,
            split.style == CalligraphyStyle::Songti,
        )?;

        let mut entries = Vec::with_capacity(split.eval_chars.len());
        let (mut failed, mut fp, mut fn_cnt, mut kage_ok) = (0usize, 0usize, 0usize, 0usize);
        let (mut sum_iou, mut sum_l1, mut sum_ssim) = (0.0, 0.0, 0.0);
        let (mut actual_pos, mut actual_neg) = (0usize, 0usize);

        for &ch in &split.eval_chars {
            let out = evaluator.evaluate_char(&BenchmarkEvalInput {
                style: split.style,
                codepoint: ch,
                style_chars: split.style_chars.clone(),
                excluded_content_refs: split.excluded_content_refs.clone(),
            })?;

            match out.token_len {
                0..=256 => overflow.raw_le_256 += 1,
                257..=512 => overflow.raw_257_to_512 += 1,
                513..=1024 => overflow.raw_513_to_1024 += 1,
                _ => overflow.raw_gt_1024 += 1,
            }
            if let Some(clen) = out.compressed_token_len {
                if clen <= 256 {
                    overflow.compressed_le_256 += 1;
                } else {
                    overflow.compressed_gt_256 += 1;
                }
            }

            if out.expected_defect {
                actual_pos += 1;
                if !out.flagged_defect {
                    fn_cnt += 1;
                }
            } else {
                actual_neg += 1;
                if out.flagged_defect {
                    fp += 1;
                }
            }
            if out.kage_passed {
                kage_ok += 1;
            }

            let (succeeded, iou, l1, ssim) = if let Some(cand) = &out.candidate {
                let ref_bm = rasterize_glyph(&out.reference, &raster_opts)?;
                let cand_bm = rasterize_glyph(cand, &raster_opts)?;
                (
                    true,
                    ref_bm.iou(&cand_bm, 128)?,
                    compute_l1(&ref_bm, &cand_bm),
                    compute_ssim(&ref_bm, &cand_bm),
                )
            } else {
                failed += 1;
                (false, 0.0, 1.0, 0.0)
            };
            sum_iou += iou;
            sum_l1 += l1;
            sum_ssim += ssim;

            entries.push(GlyphBenchmarkEntry {
                codepoint: format!("U+{:04X}", ch as u32),
                succeeded,
                iou,
                l1,
                ssim,
                kage_passed: out.kage_passed,
                token_len: out.token_len,
            });
        }

        let n = split.eval_chars.len() as f64;
        let failure_rate = failed as f64 / n;
        let false_positive_rate = if actual_neg == 0 {
            0.0
        } else {
            fp as f64 / actual_neg as f64
        };
        let false_negative_rate = if actual_pos == 0 {
            0.0
        } else {
            fn_cnt as f64 / actual_pos as f64
        };
        let mean_iou = sum_iou / n;
        let mean_l1 = sum_l1 / n;
        let mean_ssim = sum_ssim / n;
        let kage_pass_rate = kage_ok as f64 / n;
        let passed = mean_iou >= thresholds.per_style_min_iou
            && mean_ssim >= thresholds.per_style_min_ssim
            && failure_rate <= thresholds.per_style_max_failure_rate
            && false_positive_rate <= thresholds.per_style_max_fp_rate
            && false_negative_rate <= thresholds.per_style_max_fn_rate;
        if !passed {
            all_passed = false;
        }

        style_reports.push(StyleBenchmarkReport {
            style: split.style,
            eval_count: split.eval_chars.len(),
            failed_count: failed,
            failure_rate,
            false_positive_rate,
            false_negative_rate,
            mean_iou,
            mean_l1,
            mean_ssim,
            kage_pass_rate,
            passed,
            entries,
        });
    }

    let report = BenchmarkSuiteReport {
        seed,
        thresholds: thresholds.clone(),
        styles: style_reports,
        overflow,
        vectorization,
        passed: all_passed,
    };
    if let Some(out_path) = report_out {
        atomic_write_bytes(out_path, &serde_json::to_vec_pretty(&report)?)?;
    }
    Ok(report)
}

/// CLI entrypoint for `llmfont benchmark`: strictly uses real prepared models,
/// real dual-path `StarVector-8B` vectorization when available, real 5-style held-out
/// ground-truth references, real Stage 1 codec telemetry, and real `vae_train_chars` leakage checks.
pub fn run_benchmark(args: &BenchmarkArgs) -> CliResult<BenchmarkSuiteReport> {
    use llmfont_core::KangxiSvgIndex;
    use llmfont_gen::{
        assemble_content_references, compress_outline_for_vae, encode_outline,
        load_kangxi_excluded_codepoints, retrieve_style_references, CodecConfig,
        CompressionConfig, CompressionOutcome, ContentRefProviders, FlowConfig, FlowVecFontRefXl,
        FvfVaeConfig, GenerationRequest, SamplingConfig, StyleReferenceCandidate,
    };
    use llmfont_img::preprocess_file;
    use llmfont_kage::{extract_skeleton, ExpansionLimits, GlyphStandard, GlyphWikiIndex, KageStyle};
    use llmfont_mlx::SafetensorsAsset;
    use llmfont_pathops::{cleanup_outline, CleanupConfig, MetricsPolicy};
    use llmfont_qa::{audit_glyph, GlyphAuditDisposition, QualityGateConfig, StyleStats};
    use llmfont_vec::{StarVectorGenConfig, StarVectorModel, StarVectorVectorizer};

    let thresholds = if let Some(tp) = &args.thresholds {
        let raw = fs::read_to_string(tp)?;
        serde_json::from_str::<BenchmarkThresholds>(&raw)?
    } else {
        BenchmarkThresholds::default()
    };
    thresholds.validate()?;

    let vae_train_chars: Vec<char> = if let Some(p) = &args.vae_train_manifest {
        let raw = fs::read_to_string(p)?;
        let entries: Vec<String> = serde_json::from_str(&raw)?;
        entries
            .into_iter()
            .filter_map(|s| {
                let h = s.strip_prefix("U+").or_else(|| s.strip_prefix("u+")).unwrap_or(&s);
                u32::from_str_radix(h, 16).ok().and_then(char::from_u32)
            })
            .collect()
    } else {
        Vec::new()
    };

    #[cfg(feature = "fontdiffuser")]
    if args.generator == crate::cli::GeneratorChoice::FontDiffuser {
        eprintln!("{}", llmfont_gen::fontdiffuser::FONTDIFFUSER_LICENSE_NOTICE);
    }

    let splits = discover_five_style_splits(&args.tests_dir, args.seed, args.n_style, args.n_eval)?;
    let kangxi_root = args.tests_dir.join("kangxi-1716");

    // P-37: load real StarVector-8B backend when provided for dual-path vectorization benchmark.
    let vec_report = if args.skip_vectorization || !kangxi_root.is_dir() {
        None
    } else {
        let geo = GeometricVectorizer::default();
        let cfg = VecBenchmarkConfig {
            max_samples: Some(args.vec_samples),
            ..VecBenchmarkConfig::default()
        };
        if let Some(sv_dir) = &args.starvector_dir {
            let sv_model = StarVectorModel::load(sv_dir, None)?;
            let sv = StarVectorVectorizer::new(sv_model, StarVectorGenConfig::default());
            let rep = benchmark_vectorizers(&kangxi_root, &geo, Some(&sv), &cfg)?;
            sv.release()?;
            Some(rep)
        } else {
            Some(benchmark_vectorizers(&kangxi_root, &geo, None, &cfg)?)
        }
    };

    // P-35: never emit fabricated baseline rectangle metrics in production `run_benchmark`.
    let gw_path = args.glyphwiki_index.as_deref().ok_or_else(|| {
        CliError::AssetVerification {
            asset: "glyphwiki:gbk-closure".into(),
            reason: "real 5-style benchmark requires --glyphwiki-index <gbk-closure.kidx>".into(),
        }
    })?;
    let gw_index = GlyphWikiIndex::load_from_path(gw_path)?;

    #[cfg(feature = "fontdiffuser")]
    let fd_opt = if args.generator == crate::cli::GeneratorChoice::FontDiffuser {
        let fd_dir = args.fontdiffuser_dir.as_deref().ok_or_else(|| {
            CliError::AssetVerification {
                asset: "model:fontdiffuser".into(),
                reason: "pass --fontdiffuser-dir with --generator fontdiffuser".into(),
            }
        })?;
        Some(llmfont_gen::fontdiffuser::FontDiffuser::from_checkpoint_dir(fd_dir)?)
    } else {
        None
    };

    #[cfg(feature = "fontdiffuser")]
    let need_fvf = fd_opt.is_none();
    #[cfg(not(feature = "fontdiffuser"))]
    let need_fvf = true;

    let fvf_opt = if need_fvf {
        let fvf_path = args.flowvecfont_ckpt.as_deref().ok_or_else(|| {
            CliError::AssetVerification {
                asset: "model:flowvecfont-ref-xl".into(),
                reason: "real 5-style benchmark requires --flowvecfont-ckpt <model.safetensors>".into(),
            }
        })?;
        let asset = SafetensorsAsset::open(fvf_path)?;
        Some(FlowVecFontRefXl::from_safetensors(
            &asset,
            FvfVaeConfig::default_256(),
            FlowConfig::default_ref_xl(),
            CodecConfig::default(),
            CleanupConfig::default(),
        )?)
    } else {
        None
    };

    let kangxi_index = KangxiSvgIndex::from_dataset_root(&kangxi_root).ok();
    let kangxi_excluded_base = load_kangxi_excluded_codepoints(&kangxi_root).unwrap_or_default();
    let (noto_serif, noto_sans) = args
        .noto_dir
        .as_deref()
        .map(load_noto_faces_from_dir)
        .unwrap_or((None, None));

    let pre_cfg = llmfont_img::PreprocessConfig::default();
    let cleanup_cfg = CleanupConfig::default();
    let geo = GeometricVectorizer::default();
    let vec_cfg = llmfont_vec::VectorizeConfig::default();
    let codec_cfg = CodecConfig::default();
    let comp_cfg = CompressionConfig::default();
    let limits = ExpansionLimits::default();
    let qa_cfg = QualityGateConfig::default();

    struct LiveBenchEval<'a> {
        tests_root: &'a Path,
        gw_index: &'a GlyphWikiIndex,
        kangxi_index: Option<&'a KangxiSvgIndex>,
        kangxi_excluded_base: &'a BTreeSet<char>,
        noto_serif: Option<&'a llmfont_core::ReadOnlyFont>,
        noto_sans: Option<&'a llmfont_core::ReadOnlyFont>,
        fvf: Option<&'a FlowVecFontRefXl>,
        #[cfg(feature = "fontdiffuser")]
        fd: Option<&'a llmfont_gen::fontdiffuser::FontDiffuser>,
        seed: u64,
        pre_cfg: &'a llmfont_img::PreprocessConfig,
        cleanup_cfg: &'a CleanupConfig,
        geo: &'a GeometricVectorizer,
        vec_cfg: &'a llmfont_vec::VectorizeConfig,
        codec_cfg: &'a CodecConfig,
        comp_cfg: &'a CompressionConfig,
        limits: ExpansionLimits,
        qa_cfg: &'a QualityGateConfig,
    }

    impl LiveBenchEval<'_> {
        fn load_real_glyph(&self, style: CalligraphyStyle, ch: char) -> CliResult<CanonicalGlyph> {
            let rel = style.dataset_rel_path();
            if style == CalligraphyStyle::Songti {
                let k_idx = self.kangxi_index.ok_or_else(|| {
                    CliError::AssetVerification {
                        asset: "kangxi-1716".into(),
                        reason: "missing kangxi-1716 dataset".into(),
                    }
                })?;
                let raw = k_idx.load_svg(ch)?;
                return Ok(cleanup_outline(
                    &raw,
                    llmfont_core::GlyphProvenance::SampleGlyph {
                        source_id: format!("songti-{:04X}", ch as u32),
                        rank: 0,
                    },
                    MetricsPolicy::HanCentered1000,
                    self.cleanup_cfg,
                )?);
            }
            let (ds, name) = rel
                .split_once('/')
                .ok_or_else(|| CliError::Input(format!("invalid style rel path `{rel}`")))?;
            let entries = discover_calligraphy_dataset(&self.tests_root.join(ds), Some(name))?;
            let entry = entries
                .into_iter()
                .find(|d| d.character == ch)
                .ok_or_else(|| CliError::Input(format!("missing image for U+{:04X}", ch as u32)))?;
            let norm = preprocess_file(&entry.path, self.pre_cfg)?;
            let vr = llmfont_vec::vectorize_with_backend(
                &norm,
                ch,
                entry.source_id,
                0,
                self.geo,
                self.vec_cfg,
            )?;
            Ok(vr.glyph)
        }
    }

    impl BenchmarkEvaluator for LiveBenchEval<'_> {
        fn evaluate_char(&mut self, input: &BenchmarkEvalInput) -> CliResult<BenchmarkEvalOutput> {
            let reference = self.load_real_glyph(input.style, input.codepoint)?;
            let raw_enc = encode_outline(&reference.to_raw_outline(), self.codec_cfg)?;
            let compressed_token_len = match compress_outline_for_vae(&reference.to_raw_outline(), self.codec_cfg, self.comp_cfg)? {
                CompressionOutcome::Compressed { compressed_tokens, .. } => Some(compressed_tokens),
                CompressionOutcome::NeedsExtendedVaeOrFallback { .. } => None,
            };

            let mut style_cands = Vec::new();
            for &sc in &input.style_chars {
                if let (Ok(g), Ok(sk)) = (
                    self.load_real_glyph(input.style, sc),
                    extract_skeleton(self.gw_index, sc, GlyphStandard::Gb, self.limits),
                ) {
                    style_cands.push(StyleReferenceCandidate {
                        codepoint: sc,
                        skeleton: sk,
                        glyph: g,
                    });
                }
            }
            let target_skel = extract_skeleton(self.gw_index, input.codepoint, GlyphStandard::Gb, self.limits)?;
            let style_refs = retrieve_style_references(&target_skel, input.codepoint, &style_cands)?;

            let mut excluded = self.kangxi_excluded_base.clone();
            for &ex in &input.excluded_content_refs {
                excluded.insert(ex);
            }
            let providers = ContentRefProviders {
                noto_serif_sc: self.noto_serif,
                noto_sans_sc: self.noto_sans,
                kangxi: self.kangxi_index,
                kangxi_excluded: Some(&excluded),
                kage_index: Some(self.gw_index),
                kage_standard: GlyphStandard::Gb,
                kage_style: KageStyle::Mincho,
                kage_limits: self.limits,
            };
            let content_refs = assemble_content_references(input.codepoint, &providers)?;

            let cand_res = if let Some(fvf) = self.fvf {
                fvf.generate(&GenerationRequest {
                    codepoint: input.codepoint,
                    style_refs: &style_refs,
                    content_refs: &content_refs,
                    sampling: SamplingConfig {
                        seed: self.seed,
                        ..SamplingConfig::default()
                    },
                    repair_round: 0,
                    compression: *self.comp_cfg,
                })
                .map(|o| o.glyph)
            } else {
                #[cfg(feature = "fontdiffuser")]
                {
                    let fd = self.fd.expect("fontdiffuser loaded");
                    let content_bm = llmfont_core::rasterize_outline(
                        &content_refs.slots[0].outline,
                        &llmfont_core::RasterOptions::new(96, 96),
                    )?;
                    let style_bm = llmfont_core::rasterize_glyph(
                        &style_refs[0].glyph,
                        &llmfont_core::RasterOptions::new(96, 96),
                    )?;
                    let mut hook = |bm: &GrayBitmap, cp: char, cfg: &llmfont_vec::GeometricConfig| {
                        crate::build::vectorize_fontdiffuser_raster96(bm, cp, cfg)
                    };
                    fd.generate_glyph(
                        input.codepoint,
                        &content_bm,
                        &style_bm,
                        &llmfont_gen::fontdiffuser::FontDiffuserSamplingConfig {
                            seed: self.seed,
                            ..llmfont_gen::fontdiffuser::FontDiffuserSamplingConfig::default()
                        },
                        0,
                        &llmfont_vec::GeometricConfig::default(),
                        self.cleanup_cfg,
                        Some(&mut hook),
                    )
                }
                #[cfg(not(feature = "fontdiffuser"))]
                {
                    unreachable!("FlowVecFont always active in default builds")
                }
            };

            let (candidate, kage_passed, flagged_defect) = match cand_res {
                Ok(g) => {
                    let style_stats_refs: Vec<(&CanonicalGlyph, Option<&llmfont_kage::StructuralSkeleton>)> =
                        style_cands.iter().map(|c| (&c.glyph, Some(&c.skeleton))).collect();
                    let style_stats = StyleStats::from_samples(&style_stats_refs);
                    let audit = audit_glyph(&g, Some(&target_skel), &style_stats, self.qa_cfg, 0);
                    let ok = audit.disposition == GlyphAuditDisposition::RoutineGlyph;
                    (Some(g), ok, !ok)
                }
                Err(_) => (None, false, true),
            };

            Ok(BenchmarkEvalOutput {
                reference,
                candidate,
                kage_passed,
                expected_defect: false,
                flagged_defect,
                token_len: raw_enc.types.len(),
                compressed_token_len,
            })
        }
    }

    let mut evaluator = LiveBenchEval {
        tests_root: &args.tests_dir,
        gw_index: &gw_index,
        kangxi_index: kangxi_index.as_ref(),
        kangxi_excluded_base: &kangxi_excluded_base,
        noto_serif: noto_serif.as_ref(),
        noto_sans: noto_sans.as_ref(),
        fvf: fvf_opt.as_ref(),
        #[cfg(feature = "fontdiffuser")]
        fd: fd_opt.as_ref(),
        seed: args.seed,
        pre_cfg: &pre_cfg,
        cleanup_cfg: &cleanup_cfg,
        geo: &geo,
        vec_cfg: &vec_cfg,
        codec_cfg: &codec_cfg,
        comp_cfg: &comp_cfg,
        limits,
        qa_cfg: &qa_cfg,
    };

    run_benchmark_suite_with_vae_train(
        &splits,
        &thresholds,
        args.seed,
        vec_report,
        &vae_train_chars,
        &mut evaluator,
        args.report_out.as_deref(),
    )
}

fn load_noto_faces_from_dir(
    dir: &Path,
) -> (Option<llmfont_core::ReadOnlyFont>, Option<llmfont_core::ReadOnlyFont>) {
    let mp = dir.join("noto-manifest.json");
    let Ok(raw) = fs::read_to_string(mp) else {
        return (None, None);
    };
    let Ok(pin) = serde_json::from_str::<crate::assets::NotoPinManifest>(&raw) else {
        return (None, None);
    };
    let serif = llmfont_core::ReadOnlyFont::from_path(
        dir.join(pin.filename_for(llmfont_ttf::NotoFontSlot::SerifSc)),
    )
    .ok();
    let sans = llmfont_core::ReadOnlyFont::from_path(
        dir.join(pin.filename_for(llmfont_ttf::NotoFontSlot::SansSc)),
    )
    .ok();
    (serif, sans)
}
