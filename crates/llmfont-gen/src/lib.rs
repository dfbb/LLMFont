//! Pure-Rust MLX `FlowVecFont-REF/XL` generation, `FVF-VAE` codec, 4-reference retrieval,
//! Stage 1 topology-preserving cubic Bézier compression, Stage 2 resumable `512`/`1024`
//! extension & promotion gate, and Stage 3 component/brush structural fallback.

pub mod codec;
pub mod compress;
pub mod conditioning;
pub mod error;
pub mod fallback;
pub mod flow;
#[cfg(feature = "fontdiffuser")]
pub mod fontdiffuser;
pub mod pipeline;
pub mod references;
pub mod synthesizer;
pub mod vae;
pub mod vae_ext;
pub mod weights;

pub use codec::{
    decode_fvf_tokens, encode_glyph, encode_outline, CodecConfig, ElementType, EncodedOutline,
    GenerationFailure, GenerationFailureKind, OverflowBucket, Stage1Telemetry, WindingConvention,
};
pub use compress::{
    compress_glyph_for_vae, compress_outline_for_vae, outlines_preserve_topology,
    CompressionConfig, CompressionOutcome,
};
pub use conditioning::{
    can_fit_glyph_in_budget, screen_style_candidates, ConditioningConfig, ConditioningSession,
    ResolvedConditioning, SynthesisParams,
};
pub use error::{GenError, GenResult};
pub use fallback::{
    apply_resampling_directive, reassemble_from_components, render_calibrated_brush_fallback,
    RepairDirective,
};
pub use flow::{
    mix64_seed, sincos_1d_pos_embed, timestep_sinusoidal_embedding, FlowConfig,
    FlowMatchEulerDiscreteScheduler, FlowModel, SamplingConfig,
};
pub use pipeline::{
    finalize_generated_outline, BatchGenerationItem, FlowVecFontRefXl, GenerationOutcome,
    GenerationRequest, ResamplingPlan, MODEL_ID_REF_XL,
};
pub use references::{
    assemble_content_references, load_kangxi_excluded_codepoints, retrieve_style_references,
    ContentRefProviders, ContentRefSlot, ContentRefSource, ContentReferenceSet,
    SelectedStyleReference, StyleReferenceCandidate, NUM_REFERENCES,
};
pub use synthesizer::{
    resolve_component_conditioning, stage3_overflow_fallback, FlowVecFontSynthesizer,
    MissingGlyphSynthesizer, StyleMuCacheStats, SynthesisOutcome,
};
#[cfg(feature = "fontdiffuser")]
pub use synthesizer::FontDiffuserSynthesizer;
pub use vae::{FvfVae, FvfVaeConfig};
pub use vae_ext::{
    build_kangxi_training_split, evaluate_promotion_gate, load_production_vae,
    load_vae_training_checkpoint, load_vae_training_checkpoint_for_resume,
    partition_promotion_gate_glyphs, promote_extended_vae, read_adamw_state_safetensors,
    run_promotion_gate_live, save_vae_training_checkpoint, save_vae_training_checkpoint_with_cursor,
    train_vae_step, write_adamw_state_safetensors, FrozenFlowCompatMetrics, LongSeqMetrics,
    PartitionedGateGlyphs, PromotionGateReport, PromotionGateThresholds, ShortSeqMetrics,
    VaeCheckpointPaths, VaeCheckpointPointer, VaeStepMetrics, VaeTrainConfig, VaeTrainerState,
    VaeTrainingSample, CHECKPOINT_POINTER_FILE, PROMOTION_CANDIDATE, PROMOTION_PROMOTED,
    PROMOTION_STATUS_KEY,
};
pub use weights::{validate_ref_xl_source, verify_pad_zero_invariant, WeightValidationReport};
