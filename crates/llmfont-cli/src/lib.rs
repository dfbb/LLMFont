pub mod assets;
pub mod astra;
pub mod benchmark;
pub mod build;
pub mod cache;
pub mod cli;
pub mod commands;
pub mod coretext_smoke;
pub mod error;
pub mod finetune;
mod lock;
pub mod session;
pub mod store;
pub mod synth_launch;

pub use assets::{
    prepare_glyphwiki_index, prepare_model_assets, prepare_noto_bundle,
    verify_and_load_noto_bundle, verify_offline_preflight_for_mode, AssetFetcher, ModelPaths,
    ModelPrepareReport, NotoPinManifest, NotoPinPackage, NotoPrepareReport, ReqwestFetcher,
    EXTENDED_VAE_ASSET_PREFIX, FLOWVECFONT_ASSET_ID, GLYPHWIKI_ASSET_ID, NOTO_ASSET_ID,
    STARVECTOR_ASSET_ID,
};
pub use astra::{
    build_codex_args, build_codex_prompt, validate_astra_model, AstraFallbackKind,
    BudgetedAstraGate, CodexAstraConfig, CodexTransport, CodexTransportOutput,
    CodexTransportRequest, MockCodexAdapter, SubprocessCodexAdapter, DEFAULT_ASTRA_MODEL,
};
pub use benchmark::{
    assert_no_leakage, build_style_split, compute_ssim, discover_five_style_splits, run_benchmark,
    run_benchmark_suite, run_benchmark_suite_with_vae_train, BenchmarkEvalInput,
    BenchmarkEvalOutput, BenchmarkEvaluator, BenchmarkSuiteReport, BenchmarkThresholds,
    CalligraphyStyle, GlyphBenchmarkEntry, Stage1OverflowSummary, StyleBenchmarkReport, StyleSplit,
};
pub use build::{
    run_build, run_build_with_synthesizer, DeliveryReport, QaReviewReport, SampleWarningSummary,
    EXCLUDED_MODELS,
};
pub use cache::{atomic_write_bytes, sha256_file_streaming, CacheKeyInputs};
pub use cli::{
    BenchmarkArgs, BuildArgs, BuildStage, Cli, Commands, CompileArgs, FinetuneVaeArgs,
    GlyphStandardArg, PrepareArgs, StatusArgs, StylePairingArg, ValidateArgs, VectorizerChoice,
};
#[cfg(feature = "fontdiffuser")]
pub use cli::GeneratorChoice;
pub use commands::{
    format_status_text, run_cli, run_compile, run_prepare, run_status, run_validate,
    run_validate_with_candidates, CompileSummary, PrepareSummary, ValidationRunReport,
};
pub use coretext_smoke::{verify_coretext_smoke, CoreTextSmokeReport};
pub use error::{CliError, CliResult, ExitCode};
pub use finetune::{run_finetune_vae, FinetuneVaeReport};
pub use llmfont_qa::AstraPurpose;
pub use session::{SamplePrepAction, Stage1FinalizeReport, WorkspaceSession};
pub use store::{
    AssetRecord, AstraAuditRecord, AstraAuditStatus, AstraBudgetSnapshot, FailedSampleCommit,
    GlyphCheckpoint, GlyphPath, GlyphStage, RecoveryStats, SampleOutcomeCommit, StageCounts,
    StatusSnapshot, WorkspaceConfig, WorkspaceOverrides,
};
pub use synth_launch::{
    load_synthesizer, resolve_synthesizer_target, ResolvedSynthesizerTarget,
    SynthesizerLaunchRequest,
};
