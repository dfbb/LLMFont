//! Sample Image cleanup, normalization, and quality ranking (Ticket 04).

pub mod error;
pub mod ingest;
pub mod loader;
pub mod preprocess;
pub mod rank;

pub use error::{ImgError, ImgResult};
pub use ingest::{
    ingest_ranked_samples, IngestedRankedSamples, SampleIngestionRequest, SampleSource,
    DEFAULT_MIN_STYLE_POOL_TARGET,
};
pub use loader::{
    decode_sample_image, discover_calligraphy_dataset, discover_kangxi_png_dataset,
    load_manifest, parse_manifest_json, DiscoveredSample, ImageFormat, IngestedManifest,
    LoadedSampleImage, ManifestDiagnostic, ManifestDiagnosticKind, ManifestEntry,
    RawManifestEntry, SampleManifest,
};
pub use preprocess::{
    preprocess_file, preprocess_sample, NormalizedSampleImage, PreprocessConfig,
    PreprocessDiagnostics,
};
pub use rank::{
    rank_samples, rank_samples_by_char, score_sample, QualityScore, QualityWeights, RankedSample,
    SampleCandidate,
};
