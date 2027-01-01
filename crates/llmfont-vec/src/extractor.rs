use std::path::PathBuf;

use llmfont_img::RankedSample;

use crate::error::{VecError, VecResult};
use crate::geometric::GeometricVectorizer;
use crate::hybrid::{vectorize_hybrid_with_lazy_starvector, HybridPolicyConfig};
use crate::pipeline::{
    extract_sample_glyph_with_runner, validate_config, vectorize_with_backend,
    SampleExtractionOutcome, VectorizeConfig, VectorizeMode, VectorizerBackend,
};
use crate::starvector_model::{StarVectorGenConfig, StarVectorModel, StarVectorVectorizer};

/// Factory closure producing a Path A backend lazily on first escalation or `StarVector` call.
pub type StarVectorFactory = Box<dyn FnMut() -> VecResult<Box<dyn VectorizerBackend>>>;

/// Explicit Path A (`StarVector-8B`) backend lifecycle provider for [`SampleGlyphExtractor`].
pub enum StarVectorProvider {
    /// No Path A backend configured; `StarVector` mode or `Hybrid` escalation fails explicitly.
    Disabled,
    /// Load `StarVectorModel` into Metal memory lazily on the first Path A invocation.
    LazyModelDir {
        model_dir: PathBuf,
        gen_config: StarVectorGenConfig,
    },
    /// Construct a custom Path A backend lazily on the first Path A invocation.
    LazyFactory(StarVectorFactory),
}

enum LoadedPathA {
    Unloaded,
    StarVector(Box<StarVectorVectorizer>),
    Custom(Box<dyn VectorizerBackend>),
}

impl LoadedPathA {
    fn as_backend(&self) -> Option<&dyn VectorizerBackend> {
        match self {
            Self::Unloaded => None,
            Self::StarVector(sv) => Some(sv.as_ref()),
            Self::Custom(backend) => Some(backend.as_ref()),
        }
    }
}

/// Stateful Stage 1 Sample Glyph extractor owning Path B (`GeometricVectorizer`),
/// hybrid escalation policy, and lazy Path A (`StarVector-8B`) lifecycle.
pub struct SampleGlyphExtractor {
    config: VectorizeConfig,
    policy: HybridPolicyConfig,
    geometric: GeometricVectorizer,
    provider: StarVectorProvider,
    loaded_path_a: LoadedPathA,
    starvector_load_count: usize,
}

impl SampleGlyphExtractor {
    pub fn new(
        config: VectorizeConfig,
        policy: HybridPolicyConfig,
        provider: StarVectorProvider,
    ) -> VecResult<Self> {
        validate_config(&config)?;
        policy.validate()?;
        let geometric = GeometricVectorizer::new(config.geometric);
        Ok(Self {
            config,
            policy,
            geometric,
            provider,
            loaded_path_a: LoadedPathA::Unloaded,
            starvector_load_count: 0,
        })
    }

    /// Extract a character's Sample Glyph across ranked candidates, lazily loading Path A only
    /// when `StarVector` mode runs on a usable sample or `Hybrid` mode escalates from Path B.
    pub fn extract(
        &mut self,
        codepoint: char,
        ranked_samples: &[RankedSample],
    ) -> VecResult<SampleExtractionOutcome> {
        let config = &self.config;
        let policy = &self.policy;
        let geometric = &self.geometric;
        let provider = &mut self.provider;
        let loaded_path_a = &mut self.loaded_path_a;
        let starvector_load_count = &mut self.starvector_load_count;

        extract_sample_glyph_with_runner(
            codepoint,
            ranked_samples,
            config,
            |sample, ch, source_id, rank| match config.mode {
                VectorizeMode::Geometric => {
                    vectorize_with_backend(sample, ch, source_id, rank, geometric, config)
                }
                VectorizeMode::StarVector => {
                    if sample.width == 0 || sample.height == 0 || !sample.is_usable() {
                        return Err(VecError::SourceUnusable {
                            source_id: source_id.to_string(),
                            rank,
                            reason: "sample image is empty or has zero dimensions".into(),
                        });
                    }
                    let sv = ensure_path_a_loaded(
                        loaded_path_a,
                        provider,
                        starvector_load_count,
                        config.mode,
                    )?;
                    vectorize_with_backend(sample, ch, source_id, rank, sv, config)
                }
                VectorizeMode::Hybrid => vectorize_hybrid_with_lazy_starvector(
                    sample,
                    ch,
                    source_id,
                    rank,
                    geometric,
                    VectorizeMode::StarVector,
                    config,
                    policy,
                    |s, c, sid, r| {
                        let sv = ensure_path_a_loaded(
                            loaded_path_a,
                            provider,
                            starvector_load_count,
                            config.mode,
                        )?;
                        vectorize_with_backend(s, c, sid, r, sv, config)
                    },
                )
                .map(|(res, _decision)| res),
            },
        )
    }

    /// Number of times Path A has been loaded into memory across this extractor's lifetime.
    pub fn starvector_load_count(&self) -> usize {
        self.starvector_load_count
    }

    /// Returns `true` when a Path A backend is currently loaded in memory.
    pub fn is_starvector_loaded(&self) -> bool {
        !matches!(self.loaded_path_a, LoadedPathA::Unloaded)
    }

    /// Explicitly drop any loaded Path A backend (and flush Metal buffers for `StarVectorModel`)
    /// before Stage 2 loads `FlowVecFont-REF/XL`.
    pub fn release(&mut self) -> VecResult<()> {
        match std::mem::replace(&mut self.loaded_path_a, LoadedPathA::Unloaded) {
            LoadedPathA::Unloaded => Ok(()),
            LoadedPathA::StarVector(sv) => sv.release(),
            LoadedPathA::Custom(backend) => {
                drop(backend);
                Ok(())
            }
        }
    }
}

fn ensure_path_a_loaded<'a>(
    loaded: &'a mut LoadedPathA,
    provider: &mut StarVectorProvider,
    load_count: &mut usize,
    mode: VectorizeMode,
) -> VecResult<&'a dyn VectorizerBackend> {
    if matches!(loaded, LoadedPathA::Unloaded) {
        let next = match provider {
            StarVectorProvider::Disabled => {
                return Err(VecError::BackendUnavailable {
                    mode,
                    detail: "StarVector-8B backend is not configured".into(),
                });
            }
            StarVectorProvider::LazyModelDir {
                model_dir,
                gen_config,
            } => {
                let model = StarVectorModel::load(model_dir.as_path(), None)?;
                LoadedPathA::StarVector(Box::new(StarVectorVectorizer::new(
                    model,
                    gen_config.clone(),
                )))
            }
            StarVectorProvider::LazyFactory(factory) => LoadedPathA::Custom(factory()?),
        };
        *loaded = next;
        *load_count += 1;
    }
    Ok(loaded
        .as_backend()
        .expect("Path A backend loaded after initialization"))
}
