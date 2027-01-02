//! Workspace-scoped **Conditioning Session** owning **Structural Skeleton** lookup,
//! pure-Rust token-budget screening of **Sample Glyphs**, typed Noto/Kangxi/KAGE providers,
//! and once-per-character **Style Reference** and **Content Reference** resolution.

use std::collections::{BTreeMap, BTreeSet};

use llmfont_core::{CanonicalGlyph, KangxiSvgIndex, RawOutline, ReadOnlyFont, CANONICAL_UPEM};
use llmfont_kage::{
    extract_skeleton, ComponentNode, ExpansionLimits, GlyphStandard, GlyphWikiIndex, KageStyle,
    StructuralSkeleton,
};
use llmfont_pathops::CleanupConfig;

use crate::codec::CodecConfig;
use crate::compress::CompressionConfig;
use crate::error::{GenError, GenResult};
use crate::flow::SamplingConfig;
use crate::pipeline::fit_outline_to_codec;
use crate::references::{
    assemble_content_references, retrieve_style_references, ContentRefProviders,
    ContentReferenceSet, SelectedStyleReference, StyleReferenceCandidate, NUM_REFERENCES,
};
use crate::synthesizer::resolve_component_conditioning;

/// Configuration for [`ConditioningSession`] skeleton extraction, compression screening,
/// and default **Content Reference** assembly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConditioningConfig {
    pub glyph_standard: GlyphStandard,
    pub kage_style: KageStyle,
    pub kage_limits: ExpansionLimits,
    pub cleanup_config: CleanupConfig,
    pub compression: CompressionConfig,
    /// Target `FVF-VAE` sequence token limit (`256`, `512`, `1024`).
    /// `None` disables token-budget screening (e.g. raster-only `FontDiffuser`).
    pub max_len: Option<usize>,
    pub upem: f64,
}

impl Default for ConditioningConfig {
    fn default() -> Self {
        let codec = CodecConfig::default();
        Self {
            glyph_standard: GlyphStandard::Gb,
            kage_style: KageStyle::Mincho,
            kage_limits: ExpansionLimits::default(),
            cleanup_config: CleanupConfig::default(),
            compression: CompressionConfig::default(),
            max_len: Some(codec.max_len),
            upem: CANONICAL_UPEM,
        }
    }
}

impl ConditioningConfig {
    /// Update the target `FVF-VAE` sequence token budget (`None` disables screening).
    pub fn with_max_len(mut self, max_len: Option<usize>) -> Self {
        self.max_len = max_len;
        self
    }

    /// Build the [`CodecConfig`] matching `self.max_len`, or `None` when token screening is disabled.
    pub fn codec_config(&self) -> Option<CodecConfig> {
        self.max_len.map(|max_len| CodecConfig {
            upem: self.upem,
            max_len,
            ..CodecConfig::default()
        })
    }
}

/// Lightweight per-call synthesis parameters passed alongside [`ResolvedConditioning`]
/// across the narrowed [`crate::MissingGlyphSynthesizer`] seam.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SynthesisParams {
    pub seed: u64,
    pub sampling: SamplingConfig,
    pub compression: CompressionConfig,
    pub cleanup_config: CleanupConfig,
}

impl SynthesisParams {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            sampling: SamplingConfig {
                seed,
                ..SamplingConfig::default()
            },
            ..Self::default()
        }
    }

    pub fn with_sampling(mut self, sampling: SamplingConfig) -> Self {
        self.sampling = sampling;
        self
    }

    pub fn with_compression(mut self, compression: CompressionConfig) -> Self {
        self.compression = compression;
        self
    }

    pub fn with_cleanup_config(mut self, cleanup_config: CleanupConfig) -> Self {
        self.cleanup_config = cleanup_config;
        self
    }
}

/// Fully resolved once-per-character conditioning bundle consumed directly by
/// [`crate::MissingGlyphSynthesizer`] adapters, **Quality Gate**, and **Contact Sheet**.
#[derive(Debug, Clone)]
pub struct ResolvedConditioning {
    pub codepoint: char,
    pub skeleton: Option<StructuralSkeleton>,
    pub style_refs: [SelectedStyleReference; NUM_REFERENCES],
    pub content_refs: ContentReferenceSet,
    pub used_japan_fallback: bool,
}

impl ResolvedConditioning {
    /// Return the 4 selected **Style Reference** codepoints (for cache keys & SQLite deps).
    pub fn style_ref_codepoints(&self) -> [char; NUM_REFERENCES] {
        self.style_refs.each_ref().map(|r| r.codepoint)
    }

    /// Return cloned **Style Reference** glyphs for **Quality Gate** / **Contact Sheet**.
    pub fn style_ref_glyphs(&self) -> Vec<CanonicalGlyph> {
        self.style_refs.iter().map(|r| r.glyph.clone()).collect()
    }

    /// Return raw pre-cleanup **Content Reference** outlines for **Quality Gate** audits.
    pub fn raw_content_outlines(&self) -> Vec<RawOutline> {
        self.content_refs
            .slots
            .iter()
            .map(|s| s.outline.clone())
            .collect()
    }

    /// Return cleaned **Content Reference** glyphs (`NotoFallback`, `HanCentered1000`)
    /// for **Contact Sheet** rendering.
    pub fn cleaned_content_refs(&self, cleanup_config: &CleanupConfig) -> Vec<CanonicalGlyph> {
        self.content_refs.cleaned_glyphs(cleanup_config)
    }

    /// Clone this conditioning bundle with replaced **Style References** (e.g. during retry).
    pub fn with_style_refs(
        &self,
        style_refs: [SelectedStyleReference; NUM_REFERENCES],
    ) -> Self {
        Self {
            codepoint: self.codepoint,
            skeleton: self.skeleton.clone(),
            style_refs,
            content_refs: self.content_refs.clone(),
            used_japan_fallback: self.used_japan_fallback,
        }
    }
}

/// Pure-Rust token-budget check matching `FlowVecFontRefXl::encode_style_glyph_mu` identically
/// (zero MLX weight loading).
pub fn can_fit_glyph_in_budget(
    glyph: &CanonicalGlyph,
    codec_cfg: &CodecConfig,
    comp_cfg: &CompressionConfig,
) -> bool {
    fit_outline_to_codec(&glyph.to_raw_outline(), codec_cfg, comp_cfg, "style_ref").is_ok()
}

/// Partition `StyleReferenceCandidate`s using pure-Rust encoding and topology-preserving
/// compression rules, returning `(screened_usable, screened_out_codepoints)`.
pub fn screen_style_candidates(
    candidates: &[StyleReferenceCandidate],
    codec_cfg: &CodecConfig,
    comp_cfg: &CompressionConfig,
) -> (Vec<StyleReferenceCandidate>, Vec<char>) {
    let mut usable = Vec::with_capacity(candidates.len());
    let mut overflowed = Vec::new();
    for cand in candidates {
        if can_fit_glyph_in_budget(&cand.glyph, codec_cfg, comp_cfg) {
            usable.push(cand.clone());
        } else {
            overflowed.push(cand.codepoint);
        }
    }
    (usable, overflowed)
}

/// Workspace-scoped **Conditioning Session** consolidating **Structural Skeleton** extraction,
/// pure-Rust `max_len` screening, typed Noto/Kangxi/KAGE providers, and once-per-character
/// **Style Reference** / **Content Reference** resolution.
///
/// Note on crate DAG: `llmfont-gen` is Tier 2 and must not depend on Tier 3 `llmfont-qa`.
/// Call [`ConditioningSession::style_sample_pairs`] once to compute `llmfont_qa::StyleStats`
/// without duplicating skeleton extraction or `StyleStats` logic.
pub struct ConditioningSession<'a> {
    glyphwiki_index: &'a GlyphWikiIndex,
    noto_serif_sc: Option<&'a ReadOnlyFont>,
    noto_sans_sc: Option<&'a ReadOnlyFont>,
    kangxi: Option<&'a KangxiSvgIndex>,
    kangxi_excluded: Option<&'a BTreeSet<char>>,
    config: ConditioningConfig,
    style_pool: Vec<CanonicalGlyph>,
    style_skeletons: BTreeMap<char, StructuralSkeleton>,
    style_candidates: Vec<StyleReferenceCandidate>,
    screened_candidates: Vec<StyleReferenceCandidate>,
    screened_out_codepoints: Vec<char>,
}

impl<'a> ConditioningSession<'a> {
    /// Construct a session from all confirmed **Sample Glyphs**, extracting each sample's
    /// **Structural Skeleton** once and running pure-Rust `max_len` screening immediately.
    pub fn new(
        glyphwiki_index: &'a GlyphWikiIndex,
        noto_serif_sc: Option<&'a ReadOnlyFont>,
        noto_sans_sc: Option<&'a ReadOnlyFont>,
        kangxi: Option<&'a KangxiSvgIndex>,
        kangxi_excluded: Option<&'a BTreeSet<char>>,
        style_glyphs: &[CanonicalGlyph],
        config: ConditioningConfig,
    ) -> Self {
        let mut style_skeletons = BTreeMap::new();
        let mut style_candidates = Vec::with_capacity(style_glyphs.len());
        let style_pool = style_glyphs.to_vec();

        for glyph in &style_pool {
            let ch = glyph.codepoint();
            if let Ok(skel) = extract_skeleton(
                glyphwiki_index,
                ch,
                config.glyph_standard,
                config.kage_limits,
            ) {
                style_candidates.push(StyleReferenceCandidate::new(
                    ch,
                    glyph.clone(),
                    skel.clone(),
                ));
                style_skeletons.insert(ch, skel);
            }
        }

        let (screened_candidates, screened_out_codepoints) =
            screen_for_config(&style_candidates, &config);

        Self {
            glyphwiki_index,
            noto_serif_sc,
            noto_sans_sc,
            kangxi,
            kangxi_excluded,
            config,
            style_pool,
            style_skeletons,
            style_candidates,
            screened_candidates,
            screened_out_codepoints,
        }
    }

    /// Attach upstream sample artifact hashes (e.g., from SQLite) to both unscreened and
    /// screened **Style Reference** candidates so `ResolvedConditioning` carries them cleanly.
    pub fn with_artifact_hashes(mut self, hashes: &BTreeMap<char, String>) -> Self {
        for cand in &mut self.style_candidates {
            cand.artifact_hash = hashes.get(&cand.codepoint).cloned();
        }
        for cand in &mut self.screened_candidates {
            cand.artifact_hash = hashes.get(&cand.codepoint).cloned();
        }
        self
    }

    pub fn config(&self) -> &ConditioningConfig {
        &self.config
    }

    pub fn glyphwiki_index(&self) -> &'a GlyphWikiIndex {
        self.glyphwiki_index
    }

    pub fn noto_serif_sc(&self) -> Option<&'a ReadOnlyFont> {
        self.noto_serif_sc
    }

    pub fn noto_sans_sc(&self) -> Option<&'a ReadOnlyFont> {
        self.noto_sans_sc
    }

    /// All confirmed **Sample Glyphs** (including samples without skeletons or excluded from
    /// neural conditioning), used by Stage 3 **BrushFallback** profile fitting.
    pub fn style_pool(&self) -> &[CanonicalGlyph] {
        &self.style_pool
    }

    /// Once-extracted **Structural Skeletons** indexed by sample codepoint.
    pub fn style_skeletons(&self) -> &BTreeMap<char, StructuralSkeleton> {
        &self.style_skeletons
    }

    /// Borrowed `(glyph, Option<skeleton>)` pairs across all confirmed **Sample Glyphs**,
    /// ready to pass once into `llmfont_qa::StyleStats::from_samples`.
    pub fn style_sample_pairs(&self) -> Vec<(&CanonicalGlyph, Option<&StructuralSkeleton>)> {
        self.style_pool
            .iter()
            .map(|g| (g, self.style_skeletons.get(&g.codepoint())))
            .collect()
    }

    /// All skeleton-bearing **Sample Glyph** candidates prior to token-budget screening.
    pub fn style_candidates(&self) -> &[StyleReferenceCandidate] {
        &self.style_candidates
    }

    /// Pure-Rust `max_len`-screened **Sample Glyph** candidates safe for neural conditioning.
    pub fn screened_candidates(&self) -> &[StyleReferenceCandidate] {
        &self.screened_candidates
    }

    /// Codepoints excluded by pure-Rust `max_len` token-budget screening.
    pub fn screened_out_codepoints(&self) -> &[char] {
        &self.screened_out_codepoints
    }

    /// Re-run pure-Rust screening for a different target `max_len` (e.g., after discovering
    /// an extended `512`/`1024` VAE or switching to raster-only `None`). Returns usable count.
    pub fn rescreen_for_max_len(&mut self, max_len: Option<usize>) -> usize {
        self.config.max_len = max_len;
        let (screened, overflowed) = screen_for_config(&self.style_candidates, &self.config);
        self.screened_candidates = screened;
        self.screened_out_codepoints = overflowed;
        self.screened_candidates.len()
    }

    /// Construct typed [`ContentRefProviders`] borrowing this session's providers.
    pub fn providers(&self) -> ContentRefProviders<'_> {
        self.providers_with_excluded(self.kangxi_excluded)
    }

    fn providers_with_excluded<'b>(
        &'b self,
        kangxi_excluded: Option<&'b BTreeSet<char>>,
    ) -> ContentRefProviders<'b> {
        ContentRefProviders {
            noto_serif_sc: self.noto_serif_sc,
            noto_sans_sc: self.noto_sans_sc,
            kangxi: self.kangxi,
            kangxi_excluded,
            kage_index: Some(self.glyphwiki_index),
            kage_standard: self.config.glyph_standard,
            kage_style: self.config.kage_style,
            kage_limits: self.config.kage_limits,
        }
    }

    /// Return the cached **Structural Skeleton** for a sample glyph, or extract it from GlyphWiki.
    pub fn skeleton_for(&self, ch: char) -> Option<StructuralSkeleton> {
        self.style_skeletons.get(&ch).cloned().or_else(|| {
            extract_skeleton(
                self.glyphwiki_index,
                ch,
                self.config.glyph_standard,
                self.config.kage_limits,
            )
            .ok()
        })
    }

    /// Deterministically select 4 screened **Style References** without loading MLX or
    /// rendering **Content References** (ensures cold `probe_key` matches hot `eff_key`).
    pub fn resolve_style_refs(
        &self,
        ch: char,
        skeleton: Option<&StructuralSkeleton>,
    ) -> GenResult<[SelectedStyleReference; NUM_REFERENCES]> {
        let pool = &self.screened_candidates;
        if pool.len() < NUM_REFERENCES {
            return Err(GenError::InsufficientStyleReferences {
                available: pool.len(),
                required: NUM_REFERENCES,
            });
        }
        if let Some(target_skel) = skeleton {
            retrieve_style_references(target_skel, ch, pool)
        } else {
            let eligible: Vec<&StyleReferenceCandidate> =
                pool.iter().filter(|c| c.codepoint != ch).collect();
            if eligible.len() < NUM_REFERENCES {
                return Err(GenError::InsufficientStyleReferences {
                    available: eligible.len(),
                    required: NUM_REFERENCES,
                });
            }
            Ok(std::array::from_fn(|i| SelectedStyleReference {
                codepoint: eligible[i].codepoint,
                glyph: eligible[i].glyph.clone(),
                score: 0.0,
                rank: i,
                artifact_hash: eligible[i].artifact_hash.clone(),
            }))
        }
    }

    /// Resolve conditioning once for `ch` (skeleton, 4 screened **Style References**,
    /// 4 **Content References**, and `used_japan_fallback`).
    pub fn resolve_character(&self, ch: char) -> GenResult<ResolvedConditioning> {
        let skel = self.skeleton_for(ch);
        self.resolve_inner(ch, skel, None)
    }

    /// Resolve conditioning using a caller-supplied pre-extracted `skeleton`.
    pub fn resolve_character_with_skeleton(
        &self,
        ch: char,
        skeleton: Option<StructuralSkeleton>,
    ) -> GenResult<ResolvedConditioning> {
        self.resolve_inner(ch, skeleton, None)
    }

    /// Resolve conditioning while additionally excluding `extra_kangxi_excluded` codepoints
    /// from `kangxi-1716` without re-extracting sample skeletons or rescreening candidates.
    pub fn resolve_character_excluding(
        &self,
        ch: char,
        extra_kangxi_excluded: Option<&BTreeSet<char>>,
    ) -> GenResult<ResolvedConditioning> {
        let skel = self.skeleton_for(ch);
        self.resolve_inner(ch, skel, extra_kangxi_excluded)
    }

    fn resolve_inner(
        &self,
        ch: char,
        skeleton: Option<StructuralSkeleton>,
        extra_kangxi_excluded: Option<&BTreeSet<char>>,
    ) -> GenResult<ResolvedConditioning> {
        let style_refs = self.resolve_style_refs(ch, skeleton.as_ref())?;
        let merged_excl;
        let excl_ref = match (self.kangxi_excluded, extra_kangxi_excluded) {
            (None, None) => None,
            (Some(base), None) => Some(base),
            (None, Some(extra)) => Some(extra),
            (Some(base), Some(extra)) => {
                merged_excl = base.union(extra).copied().collect::<BTreeSet<char>>();
                Some(&merged_excl)
            }
        };
        let providers = self.providers_with_excluded(excl_ref);
        let content_refs = assemble_content_references(ch, &providers)?;
        let used_japan_fallback = skeleton.as_ref().is_some_and(skeleton_uses_japan_fallback);
        Ok(ResolvedConditioning {
            codepoint: ch,
            skeleton,
            style_refs,
            content_refs,
            used_japan_fallback,
        })
    }

    /// Lazily resolve a child component's own **Structural Skeleton** and **Content Reference**
    /// set during Stage 3 overflow fallback or `RepairDirective::Reassemble`.
    pub fn resolve_component(
        &self,
        parent_codepoint: char,
        node: &ComponentNode,
    ) -> GenResult<(char, StructuralSkeleton, ContentReferenceSet)> {
        let providers = self.providers();
        resolve_component_conditioning(
            parent_codepoint,
            node,
            self.glyphwiki_index,
            self.config.glyph_standard,
            &providers,
        )
    }
}

pub(crate) fn skeleton_uses_japan_fallback(skel: &StructuralSkeleton) -> bool {
    skel.variant.used_japan_fallback || !skel.subcomponent_japan_fallbacks.is_empty()
}

fn screen_for_config(
    candidates: &[StyleReferenceCandidate],
    config: &ConditioningConfig,
) -> (Vec<StyleReferenceCandidate>, Vec<char>) {
    match config.codec_config() {
        Some(codec_cfg) => screen_style_candidates(candidates, &codec_cfg, &config.compression),
        None => (candidates.to_vec(), Vec::new()),
    }
}
