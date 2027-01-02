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
use crate::session::WorkspaceSession;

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
            hybrid_escalation_min_iou: 0.78,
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
            return Err(CliError::Input("complexity ceilings must be > 0".into()));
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
    let gbk = llmfont_core::TargetCharset::standard_cached();
    let mut splits = Vec::with_capacity(5);
    for style in CalligraphyStyle::ALL {
        let chars: Vec<char> = match style {
            CalligraphyStyle::Songti => {
                let kangxi_root = tests_root.join(style.dataset_rel_path());
                let disc =
                    discover_kangxi_benchmark_pairs(&kangxi_root, &VecBenchmarkConfig::default())?;
                disc.pairs
                    .into_iter()
                    .map(|p| p.codepoint)
                    .filter(|ch| gbk.is_han(*ch))
                    .collect()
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
                    .filter(|ch| gbk.is_han(*ch))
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

/// CLI entrypoint for `llmfont benchmark`: uses unified `MissingGlyphSynthesizer` (via
/// `synth_launch` with promoted `512`/`1024` extended VAE & cached `FontDiffuser` parts),
/// `ConditioningSession`, `NotoBundle`, `ingest_ranked_samples`, real 5-style held-out
/// ground-truth references, Stage 1 codec telemetry, and leakage checks.
pub fn run_benchmark(args: &BenchmarkArgs) -> CliResult<BenchmarkSuiteReport> {
    use std::collections::BTreeMap;

    use llmfont_core::{KangxiSvgIndex, TargetCharset};
    use llmfont_gen::{
        compress_outline_for_vae, encode_outline, load_kangxi_excluded_codepoints, CodecConfig,
        CompressionConfig, CompressionOutcome, ConditioningConfig, ConditioningSession,
        MissingGlyphSynthesizer, SynthesisParams,
    };
    use llmfont_img::{ingest_ranked_samples, RankedSample, SampleIngestionRequest, SampleSource};
    use llmfont_kage::{ExpansionLimits, GlyphStandard, GlyphWikiIndex, KageStyle};
    use llmfont_pathops::{cleanup_outline, CleanupConfig, MetricsPolicy};
    use llmfont_qa::{audit_glyph, GlyphAuditDisposition, QualityGateConfig, StyleStats};
    use llmfont_ttf::{NotoBundle, StylePairing};
    use llmfont_vec::{
        HybridPolicyConfig, SampleExtractionOutcome, SampleGlyphExtractor, StarVectorGenConfig,
        StarVectorModel, StarVectorProvider, StarVectorVectorizer, VectorizeConfig, VectorizeMode,
    };

    use crate::assets::verify_and_load_noto_bundle;
    use crate::synth_launch::{
        load_synthesizer, resolve_synthesizer_target, SynthesizerLaunchRequest,
    };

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
                let h = s
                    .strip_prefix("U+")
                    .or_else(|| s.strip_prefix("u+"))
                    .unwrap_or(&s);
                u32::from_str_radix(h, 16).ok().and_then(char::from_u32)
            })
            .collect()
    } else {
        Vec::new()
    };

    let ws_session = match args.work_dir.as_deref() {
        Some(dir) if dir.join(crate::store::DB_FILENAME).is_file() => {
            Some(WorkspaceSession::open_readonly(dir)?)
        }
        Some(_) => None,
        None => {
            let default_ws = Path::new(".llmfont-work");
            if default_ws.join(crate::store::DB_FILENAME).is_file() {
                Some(WorkspaceSession::open_readonly(default_ws)?)
            } else {
                None
            }
        }
    };
    let glyph_standard = ws_session
        .as_ref()
        .map_or(GlyphStandard::Gb, |s| s.config().glyph_standard);
    let pairing = ws_session
        .as_ref()
        .map_or(StylePairing::Serif, |s| s.config().noto_pairing);

    let splits = discover_five_style_splits(&args.tests_dir, args.seed, args.n_style, args.n_eval)?;
    let kangxi_root = args.tests_dir.join("kangxi-1716");

    let starvector_dir = args.starvector_dir.clone().or_else(|| {
        ws_session
            .as_ref()
            .and_then(|s| s.get_asset(crate::assets::STARVECTOR_ASSET_ID).ok().flatten())
            .map(|r| std::path::PathBuf::from(r.path))
    });
    let vec_report = if args.skip_vectorization || !kangxi_root.is_dir() {
        None
    } else {
        let geo = GeometricVectorizer::default();
        let cfg = VecBenchmarkConfig {
            max_samples: Some(args.vec_samples),
            ..VecBenchmarkConfig::default()
        };
        if let Some(sv_dir) = &starvector_dir {
            let sv_model = StarVectorModel::load(sv_dir, None)?;
            let sv = StarVectorVectorizer::new(sv_model, StarVectorGenConfig::default());
            let rep = benchmark_vectorizers(&kangxi_root, &geo, Some(&sv), &cfg)?;
            sv.release()?;
            Some(rep)
        } else {
            Some(benchmark_vectorizers(&kangxi_root, &geo, None, &cfg)?)
        }
    };

    let gw_path = match &args.glyphwiki_index {
        Some(p) => p.clone(),
        None => ws_session
            .as_ref()
            .and_then(|s| s.get_asset(crate::assets::GLYPHWIKI_ASSET_ID).ok().flatten())
            .map(|r| std::path::PathBuf::from(r.path))
            .ok_or_else(|| CliError::AssetVerification {
                asset: crate::assets::GLYPHWIKI_ASSET_ID.into(),
                reason: "real 5-style benchmark requires --glyphwiki-index <gbk-closure.kidx> or prepared --work-dir".into(),
            })?,
    };
    let gw_index = GlyphWikiIndex::load_from_path(&gw_path)?;

    let cleanup_cfg = CleanupConfig::default();
    let comp_cfg = CompressionConfig::default();
    let launch_target = resolve_synthesizer_target(
        ws_session.as_ref(),
        &SynthesizerLaunchRequest {
            flowvecfont_ckpt: args.flowvecfont_ckpt.as_deref(),
            extended_vae: args.extended_vae.as_deref(),
            #[cfg(feature = "fontdiffuser")]
            generator: args.generator,
            #[cfg(feature = "fontdiffuser")]
            fontdiffuser_dir: args.fontdiffuser_dir.as_deref(),
        },
    )?;
    let synth: Box<dyn MissingGlyphSynthesizer> = load_synthesizer(&launch_target, cleanup_cfg)?;

    let kangxi_index = KangxiSvgIndex::from_dataset_root(&kangxi_root).ok();
    let kangxi_excluded_base = load_kangxi_excluded_codepoints(&kangxi_root).unwrap_or_default();
    let charset = TargetCharset::standard_cached();
    let noto_bundle: Option<NotoBundle> = if let Some(dir) = &args.noto_dir {
        NotoBundle::from_dir(dir, pairing).ok()
    } else if let Some(ws) = ws_session.as_ref() {
        verify_and_load_noto_bundle(ws, pairing, charset).ok()
    } else {
        None
    };

    let extractor = SampleGlyphExtractor::new(
        VectorizeConfig {
            mode: VectorizeMode::Geometric,
            ..VectorizeConfig::default()
        },
        HybridPolicyConfig::default(),
        StarVectorProvider::Disabled,
    )?;
    let codec_cfg = CodecConfig {
        max_len: synth.active_max_len().max(256),
        ..CodecConfig::default()
    };

    let mut needed_by_style: BTreeMap<CalligraphyStyle, BTreeSet<char>> = BTreeMap::new();
    for split in &splits {
        let entry = needed_by_style.entry(split.style).or_default();
        entry.extend(split.style_chars.iter().copied());
        entry.extend(split.eval_chars.iter().copied());
    }

    let mut excluded_by_style: BTreeMap<CalligraphyStyle, BTreeSet<char>> = BTreeMap::new();
    for split in &splits {
        let mut excl = kangxi_excluded_base.clone();
        excl.extend(split.excluded_content_refs.iter().copied());
        excluded_by_style.insert(split.style, excl);
    }

    struct CachedStyleState<'a> {
        key: (Vec<char>, Vec<char>),
        cond_session: ConditioningSession<'a>,
        style_stats: StyleStats,
    }

    struct LiveBenchEval<'a> {
        tests_root: &'a Path,
        charset: &'a TargetCharset,
        needed_by_style: BTreeMap<CalligraphyStyle, BTreeSet<char>>,
        excluded_by_style: &'a BTreeMap<CalligraphyStyle, BTreeSet<char>>,
        gw_index: &'a GlyphWikiIndex,
        glyph_standard: GlyphStandard,
        kangxi_index: Option<&'a KangxiSvgIndex>,
        noto_serif: Option<&'a llmfont_core::ReadOnlyFont>,
        noto_sans: Option<&'a llmfont_core::ReadOnlyFont>,
        synth: Box<dyn MissingGlyphSynthesizer>,
        extractor: SampleGlyphExtractor,
        ranked_cache: BTreeMap<CalligraphyStyle, BTreeMap<char, Vec<RankedSample>>>,
        glyph_cache: BTreeMap<(CalligraphyStyle, char), CanonicalGlyph>,
        active_style: Option<(CalligraphyStyle, CachedStyleState<'a>)>,
        seed: u64,
        cleanup_cfg: CleanupConfig,
        codec_cfg: CodecConfig,
        comp_cfg: CompressionConfig,
        limits: ExpansionLimits,
        qa_cfg: QualityGateConfig,
    }

    impl<'a> LiveBenchEval<'a> {
        fn load_real_glyph(
            &mut self,
            style: CalligraphyStyle,
            ch: char,
        ) -> CliResult<CanonicalGlyph> {
            if let Some(cached) = self.glyph_cache.get(&(style, ch)) {
                return Ok(cached.clone());
            }
            let rel = style.dataset_rel_path();
            if style == CalligraphyStyle::Songti {
                let k_idx = self
                    .kangxi_index
                    .ok_or_else(|| CliError::AssetVerification {
                        asset: "kangxi-1716".into(),
                        reason: "missing kangxi-1716 dataset".into(),
                    })?;
                let raw = k_idx.load_svg(ch)?;
                let g = cleanup_outline(
                    &raw,
                    llmfont_core::GlyphProvenance::SampleGlyph {
                        source_id: format!("songti-{:04X}", ch as u32),
                        rank: 0,
                    },
                    MetricsPolicy::HanCentered1000,
                    &self.cleanup_cfg,
                )?;
                self.glyph_cache.insert((style, ch), g.clone());
                return Ok(g);
            }
            if !self.ranked_cache.contains_key(&style) {
                let (ds, name) = rel
                    .split_once('/')
                    .ok_or_else(|| CliError::Input(format!("invalid style rel path `{rel}`")))?;
                let mut req = SampleIngestionRequest::new(
                    SampleSource::Directory {
                        root: self.tests_root.join(ds),
                        style: Some(name.to_string()),
                    },
                    self.charset,
                );
                if let Some(needed) = self.needed_by_style.get(&style) {
                    req.target_chars = Some(needed.clone());
                    req.min_style_pool_target = 0;
                }
                let ingested = ingest_ranked_samples(&req)?;
                self.ranked_cache.insert(style, ingested.ranked_by_char);
            }
            let ranked = self.ranked_cache[&style]
                .get(&ch)
                .ok_or_else(|| {
                    CliError::Input(format!("missing image for U+{:04X}", ch as u32))
                })?;
            match self.extractor.extract(ch, ranked)? {
                SampleExtractionOutcome::Accepted(sample) => {
                    self.glyph_cache.insert((style, ch), sample.glyph.clone());
                    Ok(sample.glyph)
                }
                SampleExtractionOutcome::FallbackToMissing { failures, .. } => {
                    let detail = failures
                        .iter()
                        .map(|f| format!("{}: {}", f.source_id, f.reason))
                        .collect::<Vec<_>>()
                        .join("; ");
                    Err(CliError::Input(format!(
                        "failed extracting reference glyph U+{:04X}: {detail}",
                        ch as u32
                    )))
                }
            }
        }

        fn ensure_style_state(
            &mut self,
            style: CalligraphyStyle,
            style_chars: &[char],
            excluded_content_refs: &[char],
        ) -> CliResult<()> {
            let key = (style_chars.to_vec(), excluded_content_refs.to_vec());
            if matches!(&self.active_style, Some((s, st)) if *s == style && st.key == key) {
                return Ok(());
            }

            let mut style_glyphs = Vec::with_capacity(style_chars.len());
            for &sc in style_chars {
                if let Ok(g) = self.load_real_glyph(style, sc) {
                    style_glyphs.push(g);
                }
            }
            let cond_cfg = ConditioningConfig {
                glyph_standard: self.glyph_standard,
                kage_style: KageStyle::Mincho,
                kage_limits: self.limits,
                cleanup_config: self.cleanup_cfg,
                compression: self.comp_cfg,
                max_len: self.synth.codec_max_len(),
                upem: llmfont_core::CANONICAL_UPEM,
            };
            let cond_session = ConditioningSession::new(
                self.gw_index,
                self.noto_serif,
                self.noto_sans,
                self.kangxi_index,
                self.excluded_by_style.get(&style),
                &style_glyphs,
                cond_cfg,
            );
            let _ = self
                .synth
                .precache_style_candidates(cond_session.screened_candidates(), &self.comp_cfg);
            let style_stats = StyleStats::from_samples(&cond_session.style_sample_pairs());

            self.active_style = Some((
                style,
                CachedStyleState {
                    key,
                    cond_session,
                    style_stats,
                },
            ));
            Ok(())
        }
    }

    impl BenchmarkEvaluator for LiveBenchEval<'_> {
        fn evaluate_char(&mut self, input: &BenchmarkEvalInput) -> CliResult<BenchmarkEvalOutput> {
            let reference = self.load_real_glyph(input.style, input.codepoint)?;
            let raw_enc = encode_outline(&reference.to_raw_outline(), &self.codec_cfg)?;
            let compressed_token_len = match compress_outline_for_vae(
                &reference.to_raw_outline(),
                &self.codec_cfg,
                &self.comp_cfg,
            )? {
                CompressionOutcome::Compressed {
                    compressed_tokens, ..
                } => Some(compressed_tokens),
                CompressionOutcome::NeedsExtendedVaeOrFallback { .. } => None,
            };

            self.ensure_style_state(
                input.style,
                &input.style_chars,
                &input.excluded_content_refs,
            )?;
            let (_, state) = self.active_style.as_ref().expect("initialized style state");
            let cond = state.cond_session.resolve_character(input.codepoint)?;
            let params = SynthesisParams::new(self.seed)
                .with_compression(self.comp_cfg)
                .with_cleanup_config(self.cleanup_cfg);

            let cand_res = self.synth.synthesize(&cond, &state.cond_session, &params);
            let (candidate, kage_passed, flagged_defect) = match cand_res {
                Ok(outcome) => {
                    let audit = audit_glyph(
                        &outcome.glyph,
                        cond.skeleton.as_ref(),
                        &state.style_stats,
                        &self.qa_cfg,
                        0,
                    );
                    let ok = audit.disposition == GlyphAuditDisposition::RoutineGlyph;
                    (Some(outcome.glyph), ok, !ok)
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
        charset,
        needed_by_style,
        excluded_by_style: &excluded_by_style,
        gw_index: &gw_index,
        glyph_standard,
        kangxi_index: kangxi_index.as_ref(),
        noto_serif: noto_bundle.as_ref().and_then(NotoBundle::serif_sc),
        noto_sans: noto_bundle.as_ref().and_then(NotoBundle::sans_sc),
        synth,
        extractor,
        ranked_cache: BTreeMap::new(),
        glyph_cache: BTreeMap::new(),
        active_style: None,
        seed: args.seed,
        cleanup_cfg,
        codec_cfg,
        comp_cfg,
        limits: ExpansionLimits::default(),
        qa_cfg: QualityGateConfig::default(),
    };

    let res = run_benchmark_suite_with_vae_train(
        &splits,
        &thresholds,
        args.seed,
        vec_report,
        &vae_train_chars,
        &mut evaluator,
        args.report_out.as_deref(),
    );
    let _ = evaluator.extractor.release();
    res
}
