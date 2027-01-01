//! Dual-path vectorization: geometric tracing and StarVector-8B (implemented in Tickets 07, 10).

pub mod benchmark;
pub mod error;
pub mod extractor;
pub mod geometric;
pub mod hybrid;
pub mod pipeline;
pub mod starvector_model;
pub mod starvector_tokenizer;

pub use benchmark::{
    benchmark_vectorizers, compute_chamfer_distance_upm, discover_kangxi_benchmark_pairs,
    BenchmarkConfig, BenchmarkPair, BenchmarkReport, KangxiDiscovery, ModeBenchmarkEntry,
    ModeBenchmarkSummary, KANGXI_SVG_RESIDUAL_NOTE,
};
pub use error::{VecError, VecResult};
pub use extractor::{SampleGlyphExtractor, StarVectorFactory, StarVectorProvider};
pub use geometric::{GeometricConfig, GeometricVectorizer};
pub use hybrid::{
    extract_sample_glyph_hybrid, select_best_candidate, vectorize_hybrid, CandidateEvaluation,
    HybridDecision, HybridPolicyConfig,
};
pub use pipeline::{
    compute_vectorize_metrics, count_input_holes, extract_sample_glyph, extract_sample_glyph_with_backend,
    extract_sample_glyphs, revalidate_confirmed_sample_glyph, vectorize_sample,
    vectorize_with_backend, AcceptedSample, CleanupSummary, FailureStage, SampleAttemptFailure,
    SampleExtractionOutcome, VectorizeConfig, VectorizeMetrics, VectorizeMode, VectorizeResult,
    VectorizerBackend,
};
pub use starvector_model::{
    apply_repetition_penalty, has_degenerate_ngram_loop, parse_starvector_svg,
    preprocess_sample_for_siglip, LmLayerWeights, StarVectorGenConfig, StarVectorModel,
    StarVectorVectorizer, StarVectorWeights, VisionLayerWeights,
};
pub use starvector_tokenizer::{
    validate_starvector_contract, StarVectorModelConfig, StarVectorTokenizer, SvgSpecialTokens,
    EMBED_TOKENS_KEY, EXPECTED_BASE_VOCAB_SIZE, EXPECTED_CAPTION_START_TOKEN_ID,
    EXPECTED_EMBEDDING_ROWS, EXPECTED_HIDDEN_SIZE, EXPECTED_IMAGE_START_TOKEN_ID,
    EXPECTED_PAD_TOKEN_ID, EXPECTED_SVG_END_TOKEN_ID, EXPECTED_SVG_START_TOKEN_ID,
};
