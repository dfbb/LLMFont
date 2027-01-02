//! Deep unified **Missing Glyph** synthesis interface covering pre-resolved 4+4 conditioning,
//! extended `512`/`1024` VAE auto-loading, Stage 3 per-part `SequenceOverflow` fallback,
//! cached VAE `style_mu` reuse across initial synthesis and repair rounds, and unified
//! `OpenedTensorSource::open_path` weight loading across `FlowVecFont-REF/XL` and opt-in `FontDiffuser`.

use std::collections::BTreeMap;
use std::path::Path;

use llmfont_core::{CanonicalGlyph, RepairDirective};
use llmfont_kage::{
    extract_skeleton, extract_skeleton_by_name, is_bare_unicode_name, render_kage, ComponentNode,
    GlyphStandard, GlyphWikiIndex, StructuralSkeleton,
};
use llmfont_mlx::{Array, OpenedTensorSource, SafetensorsAsset};
use llmfont_pathops::CleanupConfig;

use crate::codec::CodecConfig;
use crate::compress::CompressionConfig;
use crate::conditioning::{
    skeleton_uses_japan_fallback, ConditioningSession, ResolvedConditioning, SynthesisParams,
};
use crate::error::{GenError, GenResult};
use crate::fallback::{
    apply_resampling_directive, reassemble_from_components, render_calibrated_brush_fallback,
};
use crate::flow::{FlowConfig, FlowModel, SamplingConfig};
use crate::pipeline::{BatchGenerationItem, FlowVecFontRefXl, MODEL_ID_REF_XL};
use crate::references::{
    assemble_content_references, ContentRefProviders, ContentRefSlot, ContentRefSource,
    ContentReferenceSet, SelectedStyleReference, StyleReferenceCandidate, NUM_REFERENCES,
};
use crate::vae::FvfVaeConfig;
use crate::vae_ext::load_production_vae;
use crate::weights::metadata_max_len;

const CHILD_SEED_STRIDE: u64 = 0x9E37_79B9;

/// Outcome of one initial **Missing Glyph** synthesis call.
pub struct SynthesisOutcome {
    pub glyph: CanonicalGlyph,
    pub used_stage3_fallback: bool,
    pub used_japan_fallback: bool,
    pub style_refs: [SelectedStyleReference; NUM_REFERENCES],
    pub content_refs: ContentReferenceSet,
}

/// Telemetry for `FlowVecFontSynthesizer`'s pre-encoded VAE `style_mu` cache.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StyleMuCacheStats {
    pub hits: usize,
    pub misses: usize,
    pub cached_entries: usize,
}

/// Deep narrow seam for Tier-2 **Missing Glyph** synthesis and Tier-3 repair execution.
///
/// Adapters receive pre-resolved [`ResolvedConditioning`] directly and must not repeat
/// **Style Reference** retrieval or **Content Reference** assembly internally.
pub trait MissingGlyphSynthesizer {
    fn model_name(&self) -> &'static str;
    fn active_max_len(&self) -> usize;
    /// Sequence token budget for pure-Rust screening (`None` for raster-only models like `FontDiffuser`).
    fn codec_max_len(&self) -> Option<usize> {
        Some(self.active_max_len())
    }
    /// Optional pre-encoding and overflow screening of **Style Reference** candidates.
    /// Returns the subset safe to feed into both Tier-1 generation and Stage 3 subcomponents.
    fn precache_style_candidates(
        &mut self,
        candidates: &[StyleReferenceCandidate],
        _compression: &CompressionConfig,
    ) -> Vec<StyleReferenceCandidate> {
        candidates.to_vec()
    }
    fn synthesize(
        &mut self,
        cond: &ResolvedConditioning,
        session: &ConditioningSession<'_>,
        params: &SynthesisParams,
    ) -> GenResult<SynthesisOutcome>;
    /// Synthesize a Tier-1 micro-batch of **Missing Glyphs** (default falls back to serial calls).
    fn synthesize_batch(
        &mut self,
        items: &[(&ResolvedConditioning, &SynthesisParams)],
        session: &ConditioningSession<'_>,
    ) -> Vec<GenResult<SynthesisOutcome>> {
        items
            .iter()
            .map(|(cond, params)| self.synthesize(cond, session, params))
            .collect()
    }
    fn execute_repair(
        &mut self,
        cond: &ResolvedConditioning,
        session: &ConditioningSession<'_>,
        params: &SynthesisParams,
        directive: &RepairDirective,
    ) -> GenResult<CanonicalGlyph>;
}

/// Resolve a child component's **own** `StructuralSkeleton` and `ContentReferenceSet`
/// (supporting both Unicode `uXXXX` entries and non-Unicode GlyphWiki names).
/// Never returns or substitutes the parent glyph's skeleton.
pub fn resolve_component_conditioning(
    parent_codepoint: char,
    node: &ComponentNode,
    gw_index: &GlyphWikiIndex,
    standard: GlyphStandard,
    providers: &ContentRefProviders<'_>,
) -> GenResult<(char, StructuralSkeleton, ContentReferenceSet)> {
    let parsed_cp = parse_component_codepoint(&node.resolved_name);
    let comp_cp = parsed_cp.unwrap_or(parent_codepoint);

    let child_skel =
        extract_skeleton_by_name(gw_index, &node.resolved_name, standard, providers.kage_limits)
            .or_else(|err| match parsed_cp {
                Some(cp) => extract_skeleton(gw_index, cp, standard, providers.kage_limits),
                None => Err(err),
            })?;

    let child_refs = match parsed_cp.and_then(|cp| assemble_content_references(cp, providers).ok()) {
        Some(set) => set,
        None => {
            let outline = render_kage(
                gw_index,
                &node.resolved_name,
                Some(comp_cp),
                standard,
                providers.kage_style,
                providers.kage_limits,
            )?;
            let slots = ContentRefSource::SLOT_ORDER.map(|slot_source| ContentRefSlot {
                slot_source,
                actual_source: ContentRefSource::Kage,
                substituted: slot_source != ContentRefSource::Kage,
                outline: outline.clone(),
            });
            ContentReferenceSet {
                codepoint: comp_cp,
                slots,
            }
        }
    };

    Ok((comp_cp, child_skel, child_refs))
}

/// Run Stage 3 per-part fallback on `SequenceOverflow` (or unrecoverable child failure),
/// resolving each child node's **own** `StructuralSkeleton` and `ContentReferenceSet` lazily
/// through `session`. Falls back cleanly to calibrated brush rendering on the child's own
/// skeleton if child synthesis fails, or on the parent skeleton if decomposition itself fails.
///
/// Returns `(glyph, used_japan_fallback)`.
pub fn stage3_overflow_fallback<F>(
    cond: &ResolvedConditioning,
    session: &ConditioningSession<'_>,
    seed: u64,
    cleanup_config: &CleanupConfig,
    mut synthesize_part: F,
) -> GenResult<(CanonicalGlyph, bool)>
where
    F: FnMut(char, &StructuralSkeleton, &ContentReferenceSet, u64) -> GenResult<CanonicalGlyph>,
{
    let skel = cond.skeleton.as_ref().ok_or_else(|| {
        GenError::InvalidOutline(format!(
            "cannot run Stage 3 fallback without StructuralSkeleton for U+{:04X}",
            cond.codepoint as u32
        ))
    })?;
    let mut used_japan_fallback = cond.used_japan_fallback || skeleton_uses_japan_fallback(skel);

    if skel.can_reassemble_components() && !skel.component_tree.is_empty() {
        let mut child_jp = false;
        let assembled = reassemble_per_part(
            cond.codepoint,
            skel,
            session,
            seed,
            cleanup_config,
            &mut child_jp,
            &mut synthesize_part,
        );
        if let Ok(glyph) = assembled {
            return Ok((glyph, used_japan_fallback || child_jp));
        }
    }

    let glyph = render_calibrated_brush_fallback(
        cond.codepoint,
        skel,
        session.style_pool(),
        cleanup_config,
    )?;
    used_japan_fallback |= skeleton_uses_japan_fallback(skel);
    Ok((glyph, used_japan_fallback))
}

fn reassemble_per_part<F>(
    codepoint: char,
    skel: &StructuralSkeleton,
    session: &ConditioningSession<'_>,
    seed: u64,
    cleanup_config: &CleanupConfig,
    used_japan_fallback: &mut bool,
    mut synthesize_part: F,
) -> GenResult<CanonicalGlyph>
where
    F: FnMut(char, &StructuralSkeleton, &ContentReferenceSet, u64) -> GenResult<CanonicalGlyph>,
{
    let mut part_idx = 0u64;
    reassemble_from_components(codepoint, skel, cleanup_config, |node| {
        let (comp_cp, child_skel, child_refs) = session.resolve_component(codepoint, node)?;
        *used_japan_fallback |= skeleton_uses_japan_fallback(&child_skel);
        let child_seed = seed.wrapping_add((part_idx + 1) * CHILD_SEED_STRIDE);
        part_idx += 1;

        match synthesize_part(comp_cp, &child_skel, &child_refs, child_seed) {
            Ok(g) => Ok(g),
            Err(_) => render_calibrated_brush_fallback(
                comp_cp,
                &child_skel,
                session.style_pool(),
                cleanup_config,
            ),
        }
    })
}

fn parse_component_codepoint(name: &str) -> Option<char> {
    let without_pin = name.split_once('@').map_or(name, |(base, _)| base);
    let mut parts = without_pin.split('-');
    let base = parts.next()?;
    if !is_bare_unicode_name(base) {
        return None;
    }
    let val = u32::from_str_radix(&base[1..], 16).ok()?;
    // Exclude Ideographic Description Characters (U+2FF0..=U+2FFF) and non-Han scalars.
    if (0x2FF0..=0x2FFF).contains(&val) {
        return None;
    }
    let ch = char::from_u32(val)?;
    if !llmfont_core::TargetCharset::standard_cached().is_han(ch) {
        return None;
    }
    // Allow at most ONE pure regional-source suffix (`g|t|j|k|h|v|kp|us`). Reject compound IDS
    // names and positional/deformed radical suffixes (`-01`, `-g04`, `-jv`) so they route to `render_kage`.
    match (parts.next(), parts.next()) {
        (None, None) => Some(ch),
        (Some("g" | "t" | "j" | "k" | "h" | "v" | "kp" | "us"), None) => Some(ch),
        _ => None,
    }
}

struct SynthBatchItem<'a, L> {
    codepoint: char,
    seed: u64,
    style_refs: &'a [SelectedStyleReference; NUM_REFERENCES],
    style_mu: &'a L,
    style_raw_lens: [usize; NUM_REFERENCES],
    compressed_style_ref: bool,
    content_refs: &'a ContentReferenceSet,
}

trait StyleMuBackend {
    type Latent: Clone;

    fn max_len(&self) -> usize;
    fn encode_style_glyph_mu(
        &self,
        glyph: &CanonicalGlyph,
        comp_cfg: &CompressionConfig,
    ) -> GenResult<(Self::Latent, bool, usize)>;
    fn stack_style_mus(&self, mus: &[Self::Latent]) -> GenResult<Self::Latent>;
    #[allow(clippy::too_many_arguments)]
    fn generate_with_style_mu(
        &self,
        codepoint: char,
        seed: u64,
        style_refs: &[SelectedStyleReference; NUM_REFERENCES],
        style_mu: &Self::Latent,
        style_raw_lens: [usize; NUM_REFERENCES],
        compressed_style: bool,
        content_refs: &ContentReferenceSet,
        repair_round: u8,
        sampling: &SamplingConfig,
        comp_cfg: &CompressionConfig,
    ) -> GenResult<CanonicalGlyph>;
    fn generate_batch_with_style_mu(
        &self,
        items: &[SynthBatchItem<'_, Self::Latent>],
        sampling: &SamplingConfig,
        comp_cfg: &CompressionConfig,
    ) -> Vec<GenResult<CanonicalGlyph>>;
}

impl StyleMuBackend for FlowVecFontRefXl {
    type Latent = Array;

    fn max_len(&self) -> usize {
        self.codec_config().max_len
    }

    fn encode_style_glyph_mu(
        &self,
        glyph: &CanonicalGlyph,
        comp_cfg: &CompressionConfig,
    ) -> GenResult<(Self::Latent, bool, usize)> {
        FlowVecFontRefXl::encode_style_glyph_mu(self, glyph, comp_cfg)
    }

    fn stack_style_mus(&self, mus: &[Self::Latent]) -> GenResult<Self::Latent> {
        let c = self.vae().config().latent_dim;
        let t = self.vae().config().num_latent_tokens;
        Ok(Array::concatenate(mus, 0)?.reshape(&[1, NUM_REFERENCES, t, c])?)
    }

    fn generate_with_style_mu(
        &self,
        codepoint: char,
        seed: u64,
        style_refs: &[SelectedStyleReference; NUM_REFERENCES],
        style_mu: &Self::Latent,
        style_raw_lens: [usize; NUM_REFERENCES],
        compressed_style: bool,
        content_refs: &ContentReferenceSet,
        repair_round: u8,
        sampling: &SamplingConfig,
        comp_cfg: &CompressionConfig,
    ) -> GenResult<CanonicalGlyph> {
        let item = BatchGenerationItem {
            codepoint,
            seed,
            style_refs,
            style_mu,
            style_raw_lens,
            compressed_style_ref: compressed_style,
            content_refs,
            repair_round,
        };
        FlowVecFontRefXl::generate_with_style_mu(self, &item, sampling, comp_cfg)
            .map(|out| out.glyph)
    }

    fn generate_batch_with_style_mu(
        &self,
        items: &[SynthBatchItem<'_, Self::Latent>],
        sampling: &SamplingConfig,
        comp_cfg: &CompressionConfig,
    ) -> Vec<GenResult<CanonicalGlyph>> {
        let batch_items: Vec<BatchGenerationItem<'_>> = items
            .iter()
            .map(|item| BatchGenerationItem {
                codepoint: item.codepoint,
                seed: item.seed,
                style_refs: item.style_refs,
                style_mu: item.style_mu,
                style_raw_lens: item.style_raw_lens,
                compressed_style_ref: item.compressed_style_ref,
                content_refs: item.content_refs,
                repair_round: 0,
            })
            .collect();
        FlowVecFontRefXl::generate_batch_with_style_mu(self, &batch_items, sampling, comp_cfg)
            .into_iter()
            .map(|res| res.map(|out| out.glyph))
            .collect()
    }
}

type StyleMuCacheEntry<L> = (L, bool, usize);

struct FlowSynthState<B: StyleMuBackend> {
    backend: B,
    /// Cached per-`(codepoint, outline_signature)` VAE `(mu [1, T, C], compressed, raw_token_len)`;
    /// `None` marks uncompressible overflowing Sample Glyphs excluded before Tier-1 & Stage 3.
    style_mu_cache: BTreeMap<(char, u64), Option<StyleMuCacheEntry<B::Latent>>>,
    cache_hits: usize,
    cache_misses: usize,
}

impl<B: StyleMuBackend> FlowSynthState<B> {
    fn new(backend: B) -> Self {
        Self {
            backend,
            style_mu_cache: BTreeMap::new(),
            cache_hits: 0,
            cache_misses: 0,
        }
    }

    fn cache_stats(&self) -> StyleMuCacheStats {
        StyleMuCacheStats {
            hits: self.cache_hits,
            misses: self.cache_misses,
            cached_entries: self.style_mu_cache.len(),
        }
    }

    fn ensure_style_mu(
        &mut self,
        glyph: &CanonicalGlyph,
        comp_cfg: &CompressionConfig,
    ) -> GenResult<Option<StyleMuCacheEntry<B::Latent>>> {
        let key = style_cache_key(glyph);
        if let Some(cached) = self.style_mu_cache.get(&key) {
            self.cache_hits += 1;
            return Ok(cached.clone());
        }
        self.cache_misses += 1;
        match self.backend.encode_style_glyph_mu(glyph, comp_cfg) {
            Ok(entry) => {
                self.style_mu_cache.insert(key, Some(entry.clone()));
                Ok(Some(entry))
            }
            Err(GenError::SequenceOverflow { .. }) => {
                self.style_mu_cache.insert(key, None);
                Ok(None)
            }
            Err(err) => Err(err),
        }
    }

    fn stack_style_mu(
        &mut self,
        style_refs: &[SelectedStyleReference; NUM_REFERENCES],
        comp_cfg: &CompressionConfig,
    ) -> GenResult<(B::Latent, bool, [usize; NUM_REFERENCES])> {
        let mut mus = Vec::with_capacity(NUM_REFERENCES);
        let mut raw_lens = [0usize; NUM_REFERENCES];
        let mut compressed_any = false;
        for (i, r) in style_refs.iter().enumerate() {
            let Some((mu, compressed, raw_len)) = self.ensure_style_mu(&r.glyph, comp_cfg)? else {
                let max_len = self.backend.max_len();
                return Err(GenError::SequenceOverflow {
                    role: "style_ref",
                    raw_len: max_len + 1,
                    max_len,
                });
            };
            compressed_any |= compressed;
            raw_lens[i] = raw_len;
            mus.push(mu);
        }
        let stacked = self.backend.stack_style_mus(&mus)?;
        Ok((stacked, compressed_any, raw_lens))
    }

    fn precache_style_candidates(
        &mut self,
        candidates: &[StyleReferenceCandidate],
        compression: &CompressionConfig,
    ) -> Vec<StyleReferenceCandidate> {
        let mut usable = Vec::with_capacity(candidates.len());
        for cand in candidates {
            if let Ok(Some(_)) = self.ensure_style_mu(&cand.glyph, compression) {
                usable.push(cand.clone());
            }
        }
        usable
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_with_stage3(
        &self,
        cond: &ResolvedConditioning,
        session: &ConditioningSession<'_>,
        params: &SynthesisParams,
        style_mu: &B::Latent,
        compressed_style: bool,
        style_raw_lens: [usize; NUM_REFERENCES],
        gen_res: GenResult<CanonicalGlyph>,
    ) -> GenResult<SynthesisOutcome> {
        match gen_res {
            Ok(glyph) => Ok(SynthesisOutcome {
                glyph,
                used_stage3_fallback: false,
                used_japan_fallback: cond.used_japan_fallback,
                style_refs: cond.style_refs.clone(),
                content_refs: cond.content_refs.clone(),
            }),
            Err(GenError::SequenceOverflow { .. }) => {
                let sampling = SamplingConfig {
                    seed: params.seed,
                    ..params.sampling
                };
                let (glyph, fb_jp) = stage3_overflow_fallback(
                    cond,
                    session,
                    params.seed,
                    &params.cleanup_config,
                    |comp_cp, _child_skel, child_refs, child_seed| {
                        let comp_sampling = SamplingConfig {
                            seed: child_seed,
                            ..sampling
                        };
                        self.backend.generate_with_style_mu(
                            comp_cp,
                            child_seed,
                            &cond.style_refs,
                            style_mu,
                            style_raw_lens,
                            compressed_style,
                            child_refs,
                            0,
                            &comp_sampling,
                            &params.compression,
                        )
                    },
                )?;
                Ok(SynthesisOutcome {
                    glyph,
                    used_stage3_fallback: true,
                    used_japan_fallback: cond.used_japan_fallback || fb_jp,
                    style_refs: cond.style_refs.clone(),
                    content_refs: cond.content_refs.clone(),
                })
            }
            Err(err) => Err(err),
        }
    }

    fn synthesize(
        &mut self,
        cond: &ResolvedConditioning,
        session: &ConditioningSession<'_>,
        params: &SynthesisParams,
    ) -> GenResult<SynthesisOutcome> {
        let (style_mu, compressed_style, style_raw_lens) =
            self.stack_style_mu(&cond.style_refs, &params.compression)?;
        let sampling = SamplingConfig {
            seed: params.seed,
            ..params.sampling
        };
        let gen_res = self.backend.generate_with_style_mu(
            cond.codepoint,
            params.seed,
            &cond.style_refs,
            &style_mu,
            style_raw_lens,
            compressed_style,
            &cond.content_refs,
            0,
            &sampling,
            &params.compression,
        );
        self.finish_with_stage3(
            cond,
            session,
            params,
            &style_mu,
            compressed_style,
            style_raw_lens,
            gen_res,
        )
    }

    fn synthesize_batch(
        &mut self,
        items: &[(&ResolvedConditioning, &SynthesisParams)],
        session: &ConditioningSession<'_>,
    ) -> Vec<GenResult<SynthesisOutcome>> {
        if items.is_empty() {
            return Vec::new();
        }
        if items.len() == 1 {
            return vec![self.synthesize(items[0].0, session, items[0].1)];
        }

        let mut results: Vec<Option<GenResult<SynthesisOutcome>>> =
            (0..items.len()).map(|_| None).collect();
        struct Prepared<L> {
            idx: usize,
            style_mu: L,
            compressed_style: bool,
            style_raw_lens: [usize; NUM_REFERENCES],
        }
        let mut prepared = Vec::with_capacity(items.len());
        for (idx, (cond, params)) in items.iter().enumerate() {
            match self.stack_style_mu(&cond.style_refs, &params.compression) {
                Ok((style_mu, compressed_style, style_raw_lens)) => {
                    prepared.push(Prepared {
                        idx,
                        style_mu,
                        compressed_style,
                        style_raw_lens,
                    });
                }
                Err(err) => results[idx] = Some(Err(err)),
            }
        }

        // Group strictly by (num_inference_steps, guidance_scale, compression) so one request's
        // sampling or compression configuration never overwrites a sibling's configuration.
        type BatchGroup<L> = (usize, u32, CompressionConfig, Vec<Prepared<L>>);
        let mut groups: Vec<BatchGroup<B::Latent>> = Vec::new();
        for p in prepared {
            let params = items[p.idx].1;
            let steps = params.sampling.num_inference_steps;
            let cfg_bits = params.sampling.guidance_scale.to_bits();
            let comp = params.compression;
            if let Some((_, _, _, bucket)) = groups
                .iter_mut()
                .find(|(s, c, k, _)| *s == steps && *c == cfg_bits && *k == comp)
            {
                bucket.push(p);
            } else {
                groups.push((steps, cfg_bits, comp, vec![p]));
            }
        }

        for (steps, cfg_bits, comp_cfg, group) in groups {
            let batch_sampling = SamplingConfig {
                num_inference_steps: steps,
                guidance_scale: f32::from_bits(cfg_bits),
                seed: items[group[0].idx].1.seed,
            };
            let batch_items: Vec<SynthBatchItem<'_, B::Latent>> = group
                .iter()
                .map(|p| {
                    let (cond, params) = items[p.idx];
                    SynthBatchItem {
                        codepoint: cond.codepoint,
                        seed: params.seed,
                        style_refs: &cond.style_refs,
                        style_mu: &p.style_mu,
                        style_raw_lens: p.style_raw_lens,
                        compressed_style_ref: p.compressed_style,
                        content_refs: &cond.content_refs,
                    }
                })
                .collect();
            let batch_outs =
                self.backend
                    .generate_batch_with_style_mu(&batch_items, &batch_sampling, &comp_cfg);

            for (p, out_res) in group.into_iter().zip(batch_outs) {
                let (cond, params) = items[p.idx];
                results[p.idx] = Some(self.finish_with_stage3(
                    cond,
                    session,
                    params,
                    &p.style_mu,
                    p.compressed_style,
                    p.style_raw_lens,
                    out_res,
                ));
            }
        }

        results
            .into_iter()
            .map(|r| r.expect("every batch slot populated"))
            .collect()
    }

    fn execute_repair(
        &mut self,
        cond: &ResolvedConditioning,
        session: &ConditioningSession<'_>,
        params: &SynthesisParams,
        directive: &RepairDirective,
    ) -> GenResult<CanonicalGlyph> {
        let base_sampling = SamplingConfig {
            seed: params.seed,
            ..params.sampling
        };
        match directive {
            RepairDirective::Resample {
                round,
                seed_offset,
                guidance_scale_delta,
                reinforce_content_refs,
                alternate_style_ref,
            } => {
                let (next_sampling, next_styles, next_content) = apply_resampling_directive(
                    base_sampling,
                    &cond.style_refs,
                    &cond.content_refs,
                    *seed_offset,
                    *guidance_scale_delta,
                    *reinforce_content_refs,
                    *alternate_style_ref,
                );
                let (style_mu, compressed_style, style_raw_lens) =
                    self.stack_style_mu(&next_styles, &params.compression)?;
                self.backend.generate_with_style_mu(
                    cond.codepoint,
                    next_sampling.seed,
                    &next_styles,
                    &style_mu,
                    style_raw_lens,
                    compressed_style,
                    &next_content,
                    *round,
                    &next_sampling,
                    &params.compression,
                )
            }
            RepairDirective::Reassemble { round, .. } => {
                let skel = cond.skeleton.as_ref().ok_or_else(|| {
                    GenError::InvalidOutline(format!(
                        "missing StructuralSkeleton for Reassemble repair of U+{:04X}",
                        cond.codepoint as u32
                    ))
                })?;
                let (style_mu, compressed_style, style_raw_lens) =
                    self.stack_style_mu(&cond.style_refs, &params.compression)?;
                let mut child_jp = false;
                reassemble_per_part(
                    cond.codepoint,
                    skel,
                    session,
                    params.seed,
                    &params.cleanup_config,
                    &mut child_jp,
                    |comp_cp, _child_skel, child_refs, child_seed| {
                        let comp_sampling = SamplingConfig {
                            seed: child_seed,
                            ..base_sampling
                        };
                        self.backend.generate_with_style_mu(
                            comp_cp,
                            child_seed,
                            &cond.style_refs,
                            &style_mu,
                            style_raw_lens,
                            compressed_style,
                            child_refs,
                            *round,
                            &comp_sampling,
                            &params.compression,
                        )
                    },
                )
            }
            RepairDirective::BrushFallback { .. } => {
                let skel = cond.skeleton.as_ref().ok_or_else(|| {
                    GenError::InvalidOutline(format!(
                        "missing StructuralSkeleton for BrushFallback repair of U+{:04X}",
                        cond.codepoint as u32
                    ))
                })?;
                render_calibrated_brush_fallback(
                    cond.codepoint,
                    skel,
                    session.style_pool(),
                    &params.cleanup_config,
                )
            }
        }
    }
}

/// Production [`MissingGlyphSynthesizer`] backed by `FlowVecFont-REF/XL` with automatic
/// promoted `512`/`1024` extended VAE loading, pre-encoded style VAE `mu` caching across
/// initial synthesis and all repair rounds, Tier-1 micro-batching, and Stage 3 per-part fallback.
pub struct FlowVecFontSynthesizer {
    state: FlowSynthState<FlowVecFontRefXl>,
}

impl FlowVecFontSynthesizer {
    /// Load `FlowVecFont-REF/XL` from `base_model_path` (`.safetensors`, `.index.json`,
    /// sharded directory, `.ckpt`, or `.pth`) via [`OpenedTensorSource::open_path`].
    /// When `extended_vae_path` is `Some`, validates promotion gate metadata via
    /// [`load_production_vae`] and swaps the promoted `512`/`1024` VAE into the pipeline,
    /// keeping the frozen `FlowModel`.
    pub fn load(
        base_model_path: &Path,
        extended_vae_path: Option<&Path>,
        cleanup_config: CleanupConfig,
    ) -> GenResult<Self> {
        let base_vae_cfg = FvfVaeConfig::default_256();
        let flow_cfg = FlowConfig::default_ref_xl();
        let mut base = OpenedTensorSource::open_path(base_model_path)?;
        let model = build_ref_xl_model(
            &mut base,
            extended_vae_path,
            base_vae_cfg,
            flow_cfg,
            cleanup_config,
        )?;
        Ok(Self::from_model(model))
    }

    pub fn from_model(model: FlowVecFontRefXl) -> Self {
        Self {
            state: FlowSynthState::new(model),
        }
    }

    pub fn model(&self) -> &FlowVecFontRefXl {
        &self.state.backend
    }

    pub fn style_mu_cache_stats(&self) -> StyleMuCacheStats {
        self.state.cache_stats()
    }
}

fn style_cache_key(glyph: &CanonicalGlyph) -> (char, u64) {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0100_0000_01b3);
    };
    mix(&mut h, glyph.contours().len() as u64);
    for c in glyph.contours() {
        mix(&mut h, c.segments.len() as u64);
        if let Some(first) = c.segments.first() {
            mix(&mut h, first.p0.x.to_bits());
            mix(&mut h, first.p0.y.to_bits());
        }
        if let Some(last) = c.segments.last() {
            mix(&mut h, last.p3.x.to_bits());
            mix(&mut h, last.p3.y.to_bits());
        }
    }
    if let Some(bb) = glyph.bbox() {
        mix(&mut h, bb.min_x.to_bits());
        mix(&mut h, bb.min_y.to_bits());
        mix(&mut h, bb.max_x.to_bits());
        mix(&mut h, bb.max_y.to_bits());
    }
    (glyph.codepoint(), h)
}

fn build_ref_xl_model(
    base_source: &mut dyn llmfont_mlx::TensorSource,
    extended_vae_path: Option<&Path>,
    base_vae_cfg: FvfVaeConfig,
    flow_cfg: FlowConfig,
    cleanup_config: CleanupConfig,
) -> GenResult<FlowVecFontRefXl> {
    match extended_vae_path {
        Some(ext_path) => {
            let mut ext_asset = SafetensorsAsset::open(ext_path)?;
            let ext_max_len = metadata_max_len(&ext_asset).ok_or_else(|| {
                GenError::WeightMismatch(format!(
                    "extended VAE {} missing required metadata max_len",
                    ext_path.display()
                ))
            })?;
            let ext_vae =
                load_production_vae(&mut ext_asset, base_vae_cfg.with_max_len(ext_max_len)?)?;
            let flow = FlowModel::from_source(base_source, flow_cfg)?;
            let ext_codec = CodecConfig {
                max_len: ext_max_len,
                ..CodecConfig::default()
            };
            Ok(FlowVecFontRefXl::from_parts(
                ext_vae,
                flow,
                ext_codec,
                cleanup_config,
            ))
        }
        None => FlowVecFontRefXl::from_source(
            base_source,
            base_vae_cfg,
            flow_cfg,
            CodecConfig::default(),
            cleanup_config,
        ),
    }
}

impl MissingGlyphSynthesizer for FlowVecFontSynthesizer {
    fn model_name(&self) -> &'static str {
        MODEL_ID_REF_XL
    }

    fn active_max_len(&self) -> usize {
        self.state.backend.codec_config().max_len
    }

    fn codec_max_len(&self) -> Option<usize> {
        Some(self.active_max_len())
    }

    fn precache_style_candidates(
        &mut self,
        candidates: &[StyleReferenceCandidate],
        compression: &CompressionConfig,
    ) -> Vec<StyleReferenceCandidate> {
        self.state.precache_style_candidates(candidates, compression)
    }

    fn synthesize(
        &mut self,
        cond: &ResolvedConditioning,
        session: &ConditioningSession<'_>,
        params: &SynthesisParams,
    ) -> GenResult<SynthesisOutcome> {
        self.state.synthesize(cond, session, params)
    }

    fn synthesize_batch(
        &mut self,
        items: &[(&ResolvedConditioning, &SynthesisParams)],
        session: &ConditioningSession<'_>,
    ) -> Vec<GenResult<SynthesisOutcome>> {
        self.state.synthesize_batch(items, session)
    }

    fn execute_repair(
        &mut self,
        cond: &ResolvedConditioning,
        session: &ConditioningSession<'_>,
        params: &SynthesisParams,
        directive: &RepairDirective,
    ) -> GenResult<CanonicalGlyph> {
        self.state.execute_repair(cond, session, params, directive)
    }
}

/// Strictly opt-in (`--features fontdiffuser`) [`MissingGlyphSynthesizer`] backed by `FontDiffuser`
/// and direct `llmfont_vec::GeometricVectorizer::vectorize_gray_bitmap` 96x96 tracing.
#[cfg(feature = "fontdiffuser")]
pub struct FontDiffuserSynthesizer {
    model: crate::fontdiffuser::FontDiffuser,
    geometric_config: llmfont_vec::GeometricConfig,
    sampling_config: crate::fontdiffuser::FontDiffuserSamplingConfig,
}

#[cfg(feature = "fontdiffuser")]
impl FontDiffuserSynthesizer {
    /// Load `FontDiffuser` from a checkpoint directory (`.safetensors` or `.pth`) or a single
    /// tensor source file (`.safetensors`, `.ckpt`, `.pth`, `.index.json`).
    pub fn load(source_path: &Path) -> GenResult<Self> {
        let model = if source_path.is_dir() {
            crate::fontdiffuser::FontDiffuser::from_checkpoint_dir(source_path)?
        } else {
            let mut src = OpenedTensorSource::open_path(source_path)?;
            crate::fontdiffuser::FontDiffuser::from_source(&mut src)?
        };
        Ok(Self::from_model(model))
    }

    /// Load `FontDiffuser` from three explicit cached part paths (e.g. `prepare`-converted
    /// `<cache_key>.safetensors` files for `content_encoder`, `style_encoder`, `unet`).
    pub fn load_parts(
        content_encoder: &Path,
        style_encoder: &Path,
        unet: &Path,
    ) -> GenResult<Self> {
        let model =
            crate::fontdiffuser::FontDiffuser::from_part_paths(content_encoder, style_encoder, unet)?;
        Ok(Self::from_model(model))
    }

    pub fn from_model(model: crate::fontdiffuser::FontDiffuser) -> Self {
        Self {
            model,
            geometric_config: llmfont_vec::GeometricConfig::default(),
            sampling_config: crate::fontdiffuser::FontDiffuserSamplingConfig::default(),
        }
    }

    pub fn with_geometric_config(mut self, geometric_config: llmfont_vec::GeometricConfig) -> Self {
        self.geometric_config = geometric_config;
        self
    }

    pub fn model(&self) -> &crate::fontdiffuser::FontDiffuser {
        &self.model
    }

    fn generate_with_refs(
        &self,
        codepoint: char,
        style_refs: &[SelectedStyleReference; NUM_REFERENCES],
        content_refs: &ContentReferenceSet,
        sampling: &crate::fontdiffuser::FontDiffuserSamplingConfig,
        repair_round: u8,
        cleanup_config: &CleanupConfig,
    ) -> GenResult<CanonicalGlyph> {
        let opts = llmfont_core::RasterOptions::new(
            crate::fontdiffuser::FONTDIFFUSER_IMAGE_SIZE as u32,
            crate::fontdiffuser::FONTDIFFUSER_IMAGE_SIZE as u32,
        );
        // Invert rasterize_* ink polarity (255 = ink) into FontDiffuser's white background (0 = ink).
        let content_ink = llmfont_core::rasterize_outline(&content_refs.slots[0].outline, &opts)?;
        let content_bm = llmfont_core::GrayBitmap {
            width: content_ink.width,
            height: content_ink.height,
            pixels: content_ink.pixels.into_iter().map(|v| 255 - v).collect(),
        };
        let style_ink = llmfont_core::rasterize_glyph(&style_refs[0].glyph, &opts)?;
        let style_bm = llmfont_core::GrayBitmap {
            width: style_ink.width,
            height: style_ink.height,
            pixels: style_ink.pixels.into_iter().map(|v| 255 - v).collect(),
        };
        self.model.generate_glyph(
            codepoint,
            &content_bm,
            &style_bm,
            sampling,
            repair_round,
            &self.geometric_config,
            cleanup_config,
        )
    }
}

#[cfg(feature = "fontdiffuser")]
impl MissingGlyphSynthesizer for FontDiffuserSynthesizer {
    fn model_name(&self) -> &'static str {
        crate::fontdiffuser::FONTDIFFUSER_MODEL_ID
    }

    /// Spatial raster resolution (`96x96`); `FontDiffuser` has no sequence token limit.
    fn active_max_len(&self) -> usize {
        crate::fontdiffuser::FONTDIFFUSER_IMAGE_SIZE
    }

    fn codec_max_len(&self) -> Option<usize> {
        None
    }

    fn synthesize(
        &mut self,
        cond: &ResolvedConditioning,
        _session: &ConditioningSession<'_>,
        params: &SynthesisParams,
    ) -> GenResult<SynthesisOutcome> {
        let sampling = crate::fontdiffuser::FontDiffuserSamplingConfig {
            seed: params.seed,
            ..self.sampling_config
        };
        let glyph = self.generate_with_refs(
            cond.codepoint,
            &cond.style_refs,
            &cond.content_refs,
            &sampling,
            0,
            &params.cleanup_config,
        )?;
        Ok(SynthesisOutcome {
            glyph,
            used_stage3_fallback: false,
            used_japan_fallback: cond.used_japan_fallback,
            style_refs: cond.style_refs.clone(),
            content_refs: cond.content_refs.clone(),
        })
    }

    fn execute_repair(
        &mut self,
        cond: &ResolvedConditioning,
        session: &ConditioningSession<'_>,
        params: &SynthesisParams,
        directive: &RepairDirective,
    ) -> GenResult<CanonicalGlyph> {
        let base_sampling = SamplingConfig {
            seed: params.seed,
            ..params.sampling
        };
        match directive {
            RepairDirective::Resample {
                round,
                seed_offset,
                guidance_scale_delta,
                reinforce_content_refs,
                alternate_style_ref,
            } => {
                let (next_sampling, next_styles, next_content) = apply_resampling_directive(
                    base_sampling,
                    &cond.style_refs,
                    &cond.content_refs,
                    *seed_offset,
                    *guidance_scale_delta,
                    *reinforce_content_refs,
                    *alternate_style_ref,
                );
                let fd_sampling = crate::fontdiffuser::FontDiffuserSamplingConfig {
                    seed: next_sampling.seed,
                    guidance_scale: (self.sampling_config.guidance_scale + *guidance_scale_delta)
                        .max(1.0),
                    ..self.sampling_config
                };
                self.generate_with_refs(
                    cond.codepoint,
                    &next_styles,
                    &next_content,
                    &fd_sampling,
                    *round,
                    &params.cleanup_config,
                )
            }
            RepairDirective::Reassemble { round, .. } => {
                let skel = cond.skeleton.as_ref().ok_or_else(|| {
                    GenError::InvalidOutline(format!(
                        "missing StructuralSkeleton for Reassemble repair of U+{:04X}",
                        cond.codepoint as u32
                    ))
                })?;
                let mut child_jp = false;
                reassemble_per_part(
                    cond.codepoint,
                    skel,
                    session,
                    params.seed,
                    &params.cleanup_config,
                    &mut child_jp,
                    |comp_cp, _child_skel, child_refs, child_seed| {
                        let fd_sampling = crate::fontdiffuser::FontDiffuserSamplingConfig {
                            seed: child_seed,
                            ..self.sampling_config
                        };
                        self.generate_with_refs(
                            comp_cp,
                            &cond.style_refs,
                            child_refs,
                            &fd_sampling,
                            *round,
                            &params.cleanup_config,
                        )
                    },
                )
            }
            RepairDirective::BrushFallback { .. } => {
                let skel = cond.skeleton.as_ref().ok_or_else(|| {
                    GenError::InvalidOutline(format!(
                        "missing StructuralSkeleton for BrushFallback repair of U+{:04X}",
                        cond.codepoint as u32
                    ))
                })?;
                render_calibrated_brush_fallback(
                    cond.codepoint,
                    skel,
                    session.style_pool(),
                    &params.cleanup_config,
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use llmfont_core::{CubicContour, CubicSegment, FillRule, GlyphProvenance, Point, RawOutline, HAN_ADVANCE_WIDTH};
    use llmfont_kage::{GlyphWikiIndex, IndexDiagnostics};
    use llmfont_pathops::{cleanup_outline, MetricsPolicy};

    use super::*;
    use crate::conditioning::ConditioningConfig;
    use crate::flow::mix64_seed;

    fn rect_sample(ch: char) -> CanonicalGlyph {
        let raw = RawOutline::new(
            Some(ch),
            vec![CubicContour::new(vec![
                CubicSegment::from_line(Point::new(150.0, 100.0), Point::new(150.0, 700.0)),
                CubicSegment::from_line(Point::new(150.0, 700.0), Point::new(850.0, 700.0)),
                CubicSegment::from_line(Point::new(850.0, 700.0), Point::new(850.0, 100.0)),
                CubicSegment::from_line(Point::new(850.0, 100.0), Point::new(150.0, 100.0)),
            ])],
            FillRule::NonZero,
            Some(HAN_ADVANCE_WIDTH),
        );
        cleanup_outline(
            &raw,
            GlyphProvenance::SampleGlyph {
                source_id: format!("s-{:04X}", ch as u32),
                rank: 0,
            },
            MetricsPolicy::HanCentered1000,
            &CleanupConfig::default(),
        )
        .unwrap()
    }

    fn composite_index() -> GlyphWikiIndex {
        let mut map = BTreeMap::new();
        map.insert("u6728".to_string(), "1:0:0:20:40:180:40".to_string());
        map.insert("u624d".to_string(), "1:0:0:20:170:180:170".to_string());
        map.insert(
            "u6750".to_string(),
            "99:0:0:10:10:95:190:u6728:0:0:0$99:0:0:105:10:190:190:u624d:0:0:0".to_string(),
        );
        map.insert("u4e00".to_string(), "1:0:0:20:100:180:100".to_string());
        map.insert("u53e3".to_string(), "1:0:0:20:40:180:40$1:0:0:20:160:180:160".to_string());
        map.insert("u65e5".to_string(), "1:0:0:20:40:180:40$1:0:0:20:100:180:100".to_string());
        map.insert("u6708".to_string(), "1:0:0:20:40:180:40$1:0:0:20:160:180:160".to_string());
        GlyphWikiIndex::from_entries(map, IndexDiagnostics::default())
    }

    #[derive(Clone)]
    struct FakeBackend {
        encoded_chars: Rc<RefCell<Vec<char>>>,
        generated_seeds: Rc<RefCell<Vec<(char, u64)>>>,
        fail_overflow_on: Option<char>,
    }

    impl StyleMuBackend for FakeBackend {
        type Latent = Vec<char>;

        fn max_len(&self) -> usize {
            256
        }

        fn encode_style_glyph_mu(
            &self,
            glyph: &CanonicalGlyph,
            _comp_cfg: &CompressionConfig,
        ) -> GenResult<(Self::Latent, bool, usize)> {
            self.encoded_chars.borrow_mut().push(glyph.codepoint());
            Ok((vec![glyph.codepoint()], false, 16))
        }

        fn stack_style_mus(&self, mus: &[Self::Latent]) -> GenResult<Self::Latent> {
            Ok(mus.iter().flatten().copied().collect())
        }

        fn generate_with_style_mu(
            &self,
            codepoint: char,
            seed: u64,
            _style_refs: &[SelectedStyleReference; NUM_REFERENCES],
            style_mu: &Self::Latent,
            _style_raw_lens: [usize; NUM_REFERENCES],
            _compressed_style: bool,
            _content_refs: &ContentReferenceSet,
            _repair_round: u8,
            _sampling: &SamplingConfig,
            _comp_cfg: &CompressionConfig,
        ) -> GenResult<CanonicalGlyph> {
            assert_eq!(style_mu.len(), NUM_REFERENCES);
            self.generated_seeds
                .borrow_mut()
                .push((codepoint, mix64_seed(seed, codepoint)));
            if self.fail_overflow_on == Some(codepoint) {
                return Err(GenError::SequenceOverflow {
                    role: "content_ref",
                    raw_len: 300,
                    max_len: 256,
                });
            }
            Ok(rect_sample(codepoint))
        }

        fn generate_batch_with_style_mu(
            &self,
            items: &[SynthBatchItem<'_, Self::Latent>],
            sampling: &SamplingConfig,
            comp_cfg: &CompressionConfig,
        ) -> Vec<GenResult<CanonicalGlyph>> {
            items
                .iter()
                .map(|item| {
                    self.generate_with_style_mu(
                        item.codepoint,
                        item.seed,
                        item.style_refs,
                        item.style_mu,
                        item.style_raw_lens,
                        item.compressed_style_ref,
                        item.content_refs,
                        0,
                        sampling,
                        comp_cfg,
                    )
                })
                .collect()
        }
    }

    #[test]
    fn flow_synth_state_reuses_cached_style_mu_across_batch_repair_and_stage3() {
        let idx = composite_index();
        let style_pool: Vec<CanonicalGlyph> = ['一', '口', '日', '月']
            .into_iter()
            .map(rect_sample)
            .collect();
        let session = ConditioningSession::new(
            &idx,
            None,
            None,
            None,
            None,
            &style_pool,
            ConditioningConfig::default(),
        );
        let cond = session.resolve_character('材').unwrap();
        let params = SynthesisParams::new(42);

        let backend = FakeBackend {
            encoded_chars: Rc::new(RefCell::new(Vec::new())),
            generated_seeds: Rc::new(RefCell::new(Vec::new())),
            fail_overflow_on: None,
        };
        let encoded_log = Rc::clone(&backend.encoded_chars);
        let seed_log = Rc::clone(&backend.generated_seeds);
        let mut state = FlowSynthState::new(backend);

        // Precache encodes each of the 4 style candidates exactly once.
        let usable = state.precache_style_candidates(session.screened_candidates(), &params.compression);
        assert_eq!(usable.len(), 4);
        assert_eq!(encoded_log.borrow().len(), 4);
        assert_eq!(state.cache_stats().misses, 4);
        assert_eq!(state.cache_stats().hits, 0);

        // Initial synthesis hits all 4 cached style_mu entries (0 extra encodes).
        let _ = state.synthesize(&cond, &session, &params).unwrap();
        assert_eq!(encoded_log.borrow().len(), 4);
        assert_eq!(state.cache_stats().hits, 4);

        // B=8 micro-batch hits cached style_mu for all 8 items and matches B=1 mix64_seed.
        let batch_items: Vec<(&ResolvedConditioning, &SynthesisParams)> =
            (0..8).map(|_| (&cond, &params)).collect();
        let outs = state.synthesize_batch(&batch_items, &session);
        assert_eq!(outs.len(), 8);
        assert_eq!(encoded_log.borrow().len(), 4);
        assert_eq!(state.cache_stats().hits, 4 + 8 * 4);
        let expected_seed = mix64_seed(42, '材');
        assert!(seed_log.borrow().iter().all(|&(ch, s)| ch != '材' || s == expected_seed));

        // Tier-3 Resample (even with rotated alternate_style_ref) reuses cached style_mu!
        let _ = state
            .execute_repair(
                &cond,
                &session,
                &params,
                &RepairDirective::Resample {
                    round: 1,
                    seed_offset: 9,
                    guidance_scale_delta: 0.5,
                    reinforce_content_refs: true,
                    alternate_style_ref: true,
                },
            )
            .unwrap();
        assert_eq!(encoded_log.borrow().len(), 4, "Resample must reuse cached style_mu");

        // Tier-3 Reassemble stacks cached style_mu once and runs both children with 0 re-encodes!
        let reassembled = state
            .execute_repair(
                &cond,
                &session,
                &params,
                &RepairDirective::Reassemble {
                    round: 2,
                    component_ids: vec!["u6728".to_string(), "u624d".to_string()],
                },
            )
            .unwrap();
        assert!(matches!(
            reassembled.provenance(),
            GlyphProvenance::ComponentAssembled { parts } if parts.as_slice() == ["u6728", "u624d"]
        ));
        assert_eq!(encoded_log.borrow().len(), 4, "Reassemble must reuse cached style_mu");

        // Tier-3 BrushFallback uses session.style_pool() with 0 re-encodes.
        let brushed = state
            .execute_repair(
                &cond,
                &session,
                &params,
                &RepairDirective::BrushFallback { round: 3 },
            )
            .unwrap();
        assert!(matches!(brushed.provenance(), GlyphProvenance::BrushFallback));
        assert_eq!(encoded_log.borrow().len(), 4);

        // Stage 3 overflow fallback during synthesize reuses cached style_mu for child synthesis.
        state.backend.fail_overflow_on = Some('材');
        let fb_out = state.synthesize(&cond, &session, &params).unwrap();
        assert!(fb_out.used_stage3_fallback);
        assert_eq!(encoded_log.borrow().len(), 4, "Stage 3 fallback must reuse cached style_mu");
    }
}
