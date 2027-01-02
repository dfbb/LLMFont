use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};
use llmfont_kage::GlyphStandard;
use llmfont_ttf::StylePairing;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum GlyphStandardArg {
    Gb,
    Traditional,
}

impl From<GlyphStandardArg> for GlyphStandard {
    fn from(value: GlyphStandardArg) -> Self {
        match value {
            GlyphStandardArg::Gb => Self::Gb,
            GlyphStandardArg::Traditional => Self::Traditional,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum StylePairingArg {
    Serif,
    Sans,
}

impl From<StylePairingArg> for StylePairing {
    fn from(value: StylePairingArg) -> Self {
        match value {
            StylePairingArg::Serif => Self::Serif,
            StylePairingArg::Sans => Self::Sans,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum VectorizerChoice {
    Geometric,
    StarVector,
    Hybrid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum BuildStage {
    Prepare,
    SampleExtract,
    Generate,
    Compile,
}

#[cfg(feature = "fontdiffuser")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
pub enum GeneratorChoice {
    #[default]
    Flowvecfont,
    FontDiffuser,
}

#[derive(Debug, Parser)]
#[command(
    name = "llmfont",
    about = "AI Chinese calligraphy GBK TrueType font generator",
    version
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Provision, SHA-256-verify, and cache Noto assets, GlyphWiki index, and model weights.
    Prepare(PrepareArgs),
    /// Materialize Noto Fallback Symbols and compile verified `.ttf` from cached Canonical Glyphs.
    Compile(CompileArgs),
    /// Inspect workspace stage progress, failures, assets, and Astra budget (read-only).
    Status(StatusArgs),
    /// Algorithmic Validation Contact Sheet review on bounded pre-clearance samples.
    Validate(ValidateArgs),
    /// End-to-end resumable font build pipeline.
    Build(Box<BuildArgs>),
    /// FVF-VAE Stage 2 long-sequence fine-tuning and 3-part frozen-Flow promotion gate.
    FinetuneVae(FinetuneVaeArgs),
    /// Vectorizer, Stage 1 overflow, and fixed-split 5-style held-out benchmarks.
    Benchmark(BenchmarkArgs),
}

#[derive(Debug, Args)]
pub struct PrepareArgs {
    /// Workspace directory storing SQLite checkpoints, assets, and cache.
    #[arg(long, default_value = ".llmfont-work")]
    pub work_dir: PathBuf,
    /// Offline staging directory containing pinned `noto-manifest.json`, fonts, and OFL notices.
    #[arg(long)]
    pub assets_dir: Option<PathBuf>,
    /// Verified Noto pin lockfile JSON for online downloads (not used in `--offline` mode).
    #[arg(long)]
    pub noto_pins: Option<PathBuf>,
    /// Path to GlyphWiki `dump_newest_only.txt`.
    #[arg(long)]
    pub glyphwiki_dump: Option<PathBuf>,
    /// Optional path to GlyphWiki `dump_all_versions.txt` for pinned `@<N>` lookup.
    #[arg(long)]
    pub glyphwiki_all_versions: Option<PathBuf>,
    /// Path to `FlowVecFont-REF/XL` `model.ckpt`.
    #[arg(long)]
    pub flowvecfont_ckpt: Option<PathBuf>,
    /// Path to sharded `StarVector-8B` safetensors directory.
    #[arg(long)]
    pub starvector_dir: Option<PathBuf>,
    /// Target glyph standard (`gb` or `traditional`).
    #[arg(long, value_enum)]
    pub glyph_standard: Option<GlyphStandardArg>,
    /// Noto Fallback Symbol family pairing (`serif` or `sans`).
    #[arg(long, value_enum, default_value_t = StylePairingArg::Serif)]
    pub noto_pairing: StylePairingArg,
    /// Include CP936 Euro sign (`U+20AC`) for 964 instead of 963 Fallback Symbols.
    #[arg(long)]
    pub include_cp936_euro: bool,
    /// Common Rule Fix config version recorded in workspace cache keys.
    #[arg(long, default_value = "v1")]
    pub common_rule_version: String,
    /// Algorithm version recorded in workspace cache keys.
    #[arg(long, default_value = "v1")]
    pub algorithm_version: String,
    /// Hard cap on Astra calls for the workspace (defaults to 20 on creation; inherits existing cap on re-run).
    #[arg(long)]
    pub max_astra_calls: Option<u64>,
    /// Explicit Astra model identifier passed to `codex exec -m`.
    #[arg(long, default_value = "gpt-6.3-astra")]
    pub astra_model: String,
    /// Forbid all network downloads and fail immediately if assets are missing or corrupt.
    #[arg(long)]
    pub offline: bool,
    /// Explicitly opt in to caching non-commercial FontDiffuser `.pth` weights.
    #[cfg(feature = "fontdiffuser")]
    #[arg(long)]
    pub use_fontdiffuser: bool,
    /// Directory containing opt-in FontDiffuser `.pth` checkpoints.
    #[cfg(feature = "fontdiffuser")]
    #[arg(long)]
    pub fontdiffuser_dir: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub struct CompileArgs {
    /// Workspace directory storing SQLite checkpoints, assets, and cache.
    #[arg(long, default_value = ".llmfont-work")]
    pub work_dir: PathBuf,
    /// Destination path for the compiled `.ttf` font file.
    #[arg(short, long)]
    pub output: PathBuf,
    /// English font family name written to the `name` table.
    #[arg(long, default_value = "LLMFont")]
    pub family_en: String,
    /// Optional Chinese font family name written to the `name` table.
    #[arg(long)]
    pub family_zh: Option<String>,
    /// English style/subfamily name.
    #[arg(long, default_value = "Regular")]
    pub style_en: String,
    /// Optional Chinese style/subfamily name.
    #[arg(long, default_value = "常规体")]
    pub style_zh: Option<String>,
    /// Font version string (e.g. `1.000`).
    #[arg(long, default_value = "1.000")]
    pub version: String,
    /// Optional override for Noto Fallback Symbol family pairing (`serif` or `sans`).
    #[arg(long, value_enum)]
    pub noto_pairing: Option<StylePairingArg>,
    /// Allow compiling a partial subset of Han characters for staged inspection.
    #[arg(long)]
    pub allow_subset: bool,
    /// Enforce strictly offline execution (compile never performs network calls).
    #[arg(long)]
    pub offline: bool,
}

#[derive(Debug, Args)]
pub struct StatusArgs {
    /// Workspace directory to inspect read-only.
    #[arg(long, default_value = ".llmfont-work")]
    pub work_dir: PathBuf,
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct ValidateArgs {
    /// Workspace directory storing SQLite checkpoints, assets, and cache.
    #[arg(long, default_value = ".llmfont-work")]
    pub work_dir: PathBuf,
    /// Optional comma-separated Han characters or `U+XXXX` codepoints to validate.
    #[arg(long)]
    pub chars: Option<String>,
    /// Maximum number of pre-clearance validation samples (1..=32).
    #[arg(long, default_value_t = 8)]
    pub sample_size: usize,
    /// Forbid spawning `codex` and return an explicit offline-bypass report.
    #[arg(long)]
    pub offline: bool,
    /// Optional hard cap override for workspace Astra calls (never resets consumed budget).
    #[arg(long)]
    pub max_astra_calls: Option<u64>,
    /// Explicit Astra model ID (bare `astra` is forbidden).
    #[arg(long, default_value = "gpt-6.3-astra")]
    pub astra_model: String,
    /// Path or binary name of the `codex` CLI executable.
    #[arg(long, default_value = "codex")]
    pub codex_bin: PathBuf,
    /// Optional `kangxi-1716` dataset root for Content References.
    #[arg(long)]
    pub kangxi_dir: Option<PathBuf>,
    /// Optional explicit `FlowVecFont-REF/XL` safetensors path (otherwise uses workspace asset).
    #[arg(long)]
    pub flowvecfont_ckpt: Option<PathBuf>,
    /// Optional promoted extended (`512` or `1024`) `FVF-VAE` safetensors checkpoint
    /// (auto-discovered from workspace assets when omitted).
    #[arg(long)]
    pub extended_vae: Option<PathBuf>,
    /// Explicitly opt in to non-commercial FontDiffuser generator comparison.
    #[cfg(feature = "fontdiffuser")]
    #[arg(long, value_enum, default_value_t = GeneratorChoice::Flowvecfont)]
    pub generator: GeneratorChoice,
    /// Directory containing opt-in FontDiffuser `.pth` checkpoints.
    #[cfg(feature = "fontdiffuser")]
    #[arg(long)]
    pub fontdiffuser_dir: Option<PathBuf>,
    /// Subprocess timeout in seconds for each `codex` invocation.
    #[arg(long, default_value_t = 120)]
    pub timeout_secs: u64,
    /// Optional destination path for the machine-readable validation report JSON.
    #[arg(long)]
    pub report_out: Option<PathBuf>,
    /// Optional destination path for the rendered Contact Sheet PNG.
    #[arg(long)]
    pub sheet_out: Option<PathBuf>,
}

#[derive(Debug, Clone, Args)]
pub struct BuildArgs {
    /// Workspace directory storing SQLite checkpoints, assets, and cache.
    #[arg(long, default_value = ".llmfont-work")]
    pub work_dir: PathBuf,
    /// Destination `.ttf` path.
    #[arg(short, long)]
    pub output: PathBuf,
    /// Optional explicit sample manifest JSON (`llmfont_img::SampleManifest`).
    #[arg(long)]
    pub samples_manifest: Option<PathBuf>,
    /// Optional calligraphy dataset directory to discover Sample Images from.
    #[arg(long)]
    pub samples_dir: Option<PathBuf>,
    /// Optional `kangxi-1716` dataset root for Content References.
    #[arg(long)]
    pub kangxi_dir: Option<PathBuf>,
    /// Target glyph standard (required on initial build; persisted in workspace config).
    #[arg(long, value_enum)]
    pub glyph_standard: Option<GlyphStandardArg>,
    /// Forbid network downloads and spawning `codex`.
    #[arg(long)]
    pub offline: bool,
    /// Hard workspace-wide cap on Astra calls (never reset on resume).
    #[arg(long)]
    pub max_astra_calls: Option<u64>,
    /// Explicit Astra model ID (bare `astra` forbidden).
    #[arg(long, default_value = "gpt-6.3-astra")]
    pub astra_model: String,
    /// Path or name of the `codex` executable.
    #[arg(long, default_value = "codex")]
    pub codex_bin: PathBuf,
    /// Sample vectorization backend (defaults to `hybrid` dual-path policy).
    #[arg(long, value_enum, default_value_t = VectorizerChoice::Hybrid)]
    pub vectorizer: VectorizerChoice,
    /// Optional offline staging assets directory.
    #[arg(long)]
    pub assets_dir: Option<PathBuf>,
    /// Deterministic RNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Optional subset of Han characters (comma-separated glyphs or `U+XXXX`).
    #[arg(long)]
    pub chars: Option<String>,
    /// Resume/start explicitly from a given pipeline stage.
    #[arg(long, value_enum)]
    pub from_stage: Option<BuildStage>,
    /// Allow compiling a partial Han subset for staged inspection.
    #[arg(long)]
    pub allow_subset: bool,
    /// English font family name.
    #[arg(long, default_value = "LLMFont")]
    pub family_en: String,
    /// Optional Chinese font family name.
    #[arg(long)]
    pub family_zh: Option<String>,
    /// English style name.
    #[arg(long, default_value = "Regular")]
    pub style_en: String,
    /// Optional Chinese style name.
    #[arg(long, default_value = "常规体")]
    pub style_zh: Option<String>,
    /// Font version string.
    #[arg(long, default_value = "1.000")]
    pub version: String,
    /// Optional Noto Fallback Symbol pairing override (`serif` or `sans`).
    #[arg(long, value_enum)]
    pub noto_pairing: Option<StylePairingArg>,
    /// Include CP936 Euro sign (`U+20AC`) for 964 Fallback Symbols.
    #[arg(long)]
    pub include_cp936_euro: bool,
    /// Common Rule Fix config version for selective cache invalidation.
    #[arg(long)]
    pub common_rule_version: Option<String>,
    /// Algorithm version for selective cache invalidation.
    #[arg(long)]
    pub algorithm_version: Option<String>,
    /// Optional directory receiving `delivery_report.json` and `qa_review_report.json`.
    #[arg(long)]
    pub report_dir: Option<PathBuf>,
    /// Optional promoted extended (`512` or `1024`) `FVF-VAE` safetensors checkpoint.
    #[arg(long)]
    pub extended_vae: Option<PathBuf>,
    /// Explicitly opt in to non-commercial FontDiffuser generator comparison.
    #[cfg(feature = "fontdiffuser")]
    #[arg(long, value_enum, default_value_t = GeneratorChoice::Flowvecfont)]
    pub generator: GeneratorChoice,
    /// Directory containing opt-in FontDiffuser `.pth` checkpoints.
    #[cfg(feature = "fontdiffuser")]
    #[arg(long)]
    pub fontdiffuser_dir: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub struct FinetuneVaeArgs {
    /// Workspace directory path.
    #[arg(long, default_value = ".llmfont-work")]
    pub work_dir: PathBuf,
    /// Path to `kangxi-1716` dataset root.
    #[arg(long)]
    pub kangxi_dir: Option<PathBuf>,
    /// Base `FlowVecFont-REF/XL` cached `.safetensors` checkpoint.
    #[arg(long)]
    pub checkpoint: Option<PathBuf>,
    /// Output directory for resumable extended VAE checkpoints.
    #[arg(long)]
    pub output_dir: Option<PathBuf>,
    /// Target sequence length (`512` or `1024`).
    #[arg(long, default_value_t = 512)]
    pub target_max_len: usize,
    /// Number of training steps to run.
    #[arg(long, default_value_t = 1)]
    pub steps: usize,
    /// AdamW learning rate.
    #[arg(long, default_value_t = 1e-4)]
    pub learning_rate: f32,
    /// Initial batch size (backs off automatically under memory pressure).
    #[arg(long, default_value_t = 4)]
    pub batch_size: usize,
    /// Deterministic RNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Dataset version string embedded in checkpoint metadata.
    #[arg(long, default_value = "kangxi-1716-v1")]
    pub dataset_version: String,
    /// Optional training character list.
    #[arg(long)]
    pub chars: Option<String>,
    /// Optional held-out benchmark characters excluded from training.
    #[arg(long)]
    pub held_out: Option<String>,
    /// Optional shared benchmark splits JSON used to enforce zero held-out leakage.
    #[arg(long)]
    pub splits_file: Option<PathBuf>,
    /// Resume from existing checkpoint in `--output-dir`.
    #[arg(long)]
    pub resume: bool,
    /// Execute the 3-part frozen-Flow promotion gate after training.
    #[arg(long)]
    pub run_gate: bool,
    /// Promote extended checkpoint ONLY if the 3-part gate passes.
    #[arg(long)]
    pub promote: bool,
    /// Disallow all network downloads.
    #[arg(long)]
    pub offline: bool,
}

#[derive(Debug, Args)]
pub struct BenchmarkArgs {
    /// Root directory containing `kangxi-1716` and `chinese-calligraphy-dataset-with-calligrapher`.
    #[arg(long, default_value = "tests")]
    pub tests_dir: PathBuf,
    /// Optional versioned JSON threshold config file.
    #[arg(long)]
    pub thresholds: Option<PathBuf>,
    /// Deterministic split seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Number of Style Reference characters per style split.
    #[arg(long, default_value_t = 8)]
    pub n_style: usize,
    /// Number of disjoint held-out evaluation characters per style split.
    #[arg(long, default_value_t = 8)]
    pub n_eval: usize,
    /// Maximum `kangxi-1716` pairs for the vectorization sub-benchmark.
    #[arg(long, default_value_t = 16)]
    pub vec_samples: usize,
    /// Skip the `kangxi-1716` vectorization sub-benchmark.
    #[arg(long)]
    pub skip_vectorization: bool,
    /// Optional `StarVector-8B` safetensors dir for dual-path vectorization benchmark.
    #[arg(long)]
    pub starvector_dir: Option<PathBuf>,
    /// Optional `FlowVecFont-REF/XL` safetensors checkpoint for live 5-style evaluation.
    #[arg(long)]
    pub flowvecfont_ckpt: Option<PathBuf>,
    /// Optional workspace directory used to auto-discover promoted extended (`512`/`1024`) VAE assets.
    #[arg(long)]
    pub work_dir: Option<PathBuf>,
    /// Optional promoted extended (`512` or `1024`) `FVF-VAE` safetensors checkpoint.
    #[arg(long)]
    pub extended_vae: Option<PathBuf>,
    /// Optional GlyphWiki closure index `.kidx` for real `StructuralSkeleton` / Quality Gate checks.
    #[arg(long)]
    pub glyphwiki_index: Option<PathBuf>,
    /// Optional staged Noto directory for Content References.
    #[arg(long)]
    pub noto_dir: Option<PathBuf>,
    /// Optional JSON file listing actual VAE fine-tuning codepoints for anti-leakage verification.
    #[arg(long)]
    pub vae_train_manifest: Option<PathBuf>,
    /// Optional destination JSON report path.
    #[arg(long)]
    pub report_out: Option<PathBuf>,
    /// Explicitly opt in to non-commercial FontDiffuser generator comparison.
    #[cfg(feature = "fontdiffuser")]
    #[arg(long, value_enum, default_value_t = GeneratorChoice::Flowvecfont)]
    pub generator: GeneratorChoice,
    /// Directory containing opt-in FontDiffuser `.pth` checkpoints.
    #[cfg(feature = "fontdiffuser")]
    #[arg(long)]
    pub fontdiffuser_dir: Option<PathBuf>,
}
