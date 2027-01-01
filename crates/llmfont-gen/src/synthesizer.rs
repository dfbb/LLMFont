//! Deep unified **Missing Glyph** synthesis interface covering 4+4 conditioning,
//! extended `512`/`1024` VAE auto-loading, Stage 3 per-part `SequenceOverflow` fallback,
//! and Tier-3 `RepairDirective` execution across `FlowVecFont-REF/XL` and opt-in `FontDiffuser`.

use std::fs;
use std::path::Path;

use llmfont_core::{CanonicalGlyph, ReadOnlyFont, RepairDirective};
use llmfont_kage::{
    extract_skeleton, extract_skeleton_by_name, render_kage, ComponentNode, GlyphStandard,
    GlyphWikiIndex, StructuralSkeleton,
};
use llmfont_mlx::{CheckpointArchive, SafetensorsAsset};
use llmfont_pathops::CleanupConfig;
use serde::Deserialize;

use crate::codec::CodecConfig;
use crate::compress::CompressionConfig;
use crate::error::{GenError, GenResult};
use crate::fallback::{
    apply_resampling_directive, reassemble_from_components, render_calibrated_brush_fallback,
};
use crate::flow::{FlowConfig, FlowModel, SamplingConfig};
use crate::pipeline::{FlowVecFontRefXl, GenerationRequest, MODEL_ID_REF_XL};
use crate::references::{
    assemble_content_references, retrieve_style_references, ContentRefProviders, ContentRefSlot,
    ContentRefSource, ContentReferenceSet, SelectedStyleReference, StyleReferenceCandidate,
    NUM_REFERENCES,
};
use crate::vae::FvfVaeConfig;
use crate::vae_ext::load_production_vae;
use crate::weights::metadata_max_len;

const CHILD_SEED_STRIDE: u64 = 0x9E37_79B9;

#[derive(Deserialize)]
struct MinimalNotoManifest {
    serif_sc: String,
    sans_sc: String,
}

/// Load Noto Serif SC and Noto Sans SC faces from `noto_dir` using `noto-manifest.json`
/// when present, falling back to standard filenames (`NotoSerifSC-Regular.ttf`,
/// `NotoSansSC-Regular.ttf`) when the manifest is absent.
pub fn load_noto_sc_faces(noto_dir: &Path) -> Vec<ReadOnlyFont> {
    let manifest_path = noto_dir.join("noto-manifest.json");
    let filenames: Vec<String> = if manifest_path.is_file() {
        let Ok(raw) = fs::read_to_string(&manifest_path) else {
            return Vec::new();
        };
        let Ok(manifest) = serde_json::from_str::<MinimalNotoManifest>(&raw) else {
            return Vec::new();
        };
        vec![manifest.serif_sc, manifest.sans_sc]
    } else {
        vec![
            "NotoSerifSC-Regular.ttf".to_string(),
            "NotoSansSC-Regular.ttf".to_string(),
        ]
    };

    filenames
        .into_iter()
        .filter_map(|name| ReadOnlyFont::from_path(noto_dir.join(name)).ok())
        .collect()
}

/// Shared conditioning bundle passed to any [`MissingGlyphSynthesizer`].
pub struct SynthesizerConditioning<'a> {
    pub codepoint: char,
    pub skeleton: Option<&'a StructuralSkeleton>,
    pub glyphwiki_index: &'a GlyphWikiIndex,
    pub glyph_standard: GlyphStandard,
    pub style_pool: &'a [CanonicalGlyph],
    pub providers: &'a ContentRefProviders<'a>,
    pub seed: u64,
    pub sampling: SamplingConfig,
    pub cleanup_config: &'a CleanupConfig,
    pub compression: &'a CompressionConfig,
}

/// Outcome of one initial **Missing Glyph** synthesis call.
pub struct SynthesisOutcome {
    pub glyph: CanonicalGlyph,
    pub used_stage3_fallback: bool,
    pub used_japan_fallback: bool,
    pub style_refs: [SelectedStyleReference; NUM_REFERENCES],
    pub content_refs: ContentReferenceSet,
}

/// Deep external seam for Tier-2 **Missing Glyph** synthesis and Tier-3 repair execution.
pub trait MissingGlyphSynthesizer {
    fn model_name(&self) -> &'static str;
    fn active_max_len(&self) -> usize;
    fn synthesize(&mut self, req: &SynthesizerConditioning<'_>) -> GenResult<SynthesisOutcome>;
    fn execute_repair(
        &mut self,
        req: &SynthesizerConditioning<'_>,
        directive: &RepairDirective,
        prior_style_refs: &[SelectedStyleReference; NUM_REFERENCES],
        prior_content_refs: &ContentReferenceSet,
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

    let child_skel = extract_skeleton_by_name(gw_index, &node.resolved_name, standard, providers.kage_limits)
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
/// resolving each child node's **own** `StructuralSkeleton` and `ContentReferenceSet`.
/// Falls back cleanly to calibrated brush rendering on the child's own skeleton if child
/// synthesis fails, or on the parent skeleton if decomposition itself fails.
///
/// Returns `(glyph, used_japan_fallback)`.
pub fn stage3_overflow_fallback<F>(
    req: &SynthesizerConditioning<'_>,
    mut synthesize_part: F,
) -> GenResult<(CanonicalGlyph, bool)>
where
    F: FnMut(char, &StructuralSkeleton, &ContentReferenceSet, u64) -> GenResult<CanonicalGlyph>,
{
    let skel = req.skeleton.ok_or_else(|| {
        GenError::InvalidOutline(format!(
            "cannot run Stage 3 fallback without StructuralSkeleton for U+{:04X}",
            req.codepoint as u32
        ))
    })?;
    let mut used_japan_fallback = skeleton_uses_japan_fallback(skel);

    if skel.has_reliable_decomposition && !skel.component_tree.is_empty() {
        let mut child_jp = false;
        let assembled = reassemble_per_part(req, skel, &mut child_jp, &mut synthesize_part);
        if let Ok(glyph) = assembled {
            return Ok((glyph, used_japan_fallback || child_jp));
        }
    }

    let glyph = render_calibrated_brush_fallback(
        req.codepoint,
        skel,
        req.style_pool,
        req.cleanup_config,
    )?;
    used_japan_fallback |= skeleton_uses_japan_fallback(skel);
    Ok((glyph, used_japan_fallback))
}

fn reassemble_per_part<F>(
    req: &SynthesizerConditioning<'_>,
    skel: &StructuralSkeleton,
    used_japan_fallback: &mut bool,
    mut synthesize_part: F,
) -> GenResult<CanonicalGlyph>
where
    F: FnMut(char, &StructuralSkeleton, &ContentReferenceSet, u64) -> GenResult<CanonicalGlyph>,
{
    let mut part_idx = 0u64;
    reassemble_from_components(req.codepoint, skel, req.cleanup_config, |node| {
        let (comp_cp, child_skel, child_refs) = resolve_component_conditioning(
            req.codepoint,
            node,
            req.glyphwiki_index,
            req.glyph_standard,
            req.providers,
        )?;
        *used_japan_fallback |= skeleton_uses_japan_fallback(&child_skel);
        let child_seed = req.seed.wrapping_add((part_idx + 1) * CHILD_SEED_STRIDE);
        part_idx += 1;

        match synthesize_part(comp_cp, &child_skel, &child_refs, child_seed) {
            Ok(g) => Ok(g),
            Err(_) => render_calibrated_brush_fallback(
                comp_cp,
                &child_skel,
                req.style_pool,
                req.cleanup_config,
            ),
        }
    })
}

fn skeleton_uses_japan_fallback(skel: &StructuralSkeleton) -> bool {
    skel.variant.used_japan_fallback || !skel.subcomponent_japan_fallbacks.is_empty()
}

fn parse_component_codepoint(name: &str) -> Option<char> {
    let base = name.split('-').next()?;
    let hex = base.strip_prefix('u')?;
    let val = u32::from_str_radix(hex, 16).ok()?;
    char::from_u32(val)
}

fn resolve_conditioning(
    req: &SynthesizerConditioning<'_>,
) -> GenResult<([SelectedStyleReference; NUM_REFERENCES], ContentReferenceSet, bool)> {
    if req.style_pool.len() < NUM_REFERENCES {
        return Err(GenError::InsufficientStyleReferences {
            available: req.style_pool.len(),
            required: NUM_REFERENCES,
        });
    }

    let style_refs = if let Some(target_skel) = req.skeleton {
        let candidates: Vec<StyleReferenceCandidate> = req
            .style_pool
            .iter()
            .filter_map(|g| {
                let ch = g.codepoint();
                extract_skeleton(
                    req.glyphwiki_index,
                    ch,
                    req.glyph_standard,
                    req.providers.kage_limits,
                )
                .ok()
                .map(|skeleton| StyleReferenceCandidate {
                    codepoint: ch,
                    glyph: g.clone(),
                    skeleton,
                })
            })
            .collect();
        if candidates.len() >= NUM_REFERENCES {
            retrieve_style_references(target_skel, req.codepoint, &candidates)?
        } else {
            default_style_refs(req.style_pool)
        }
    } else {
        default_style_refs(req.style_pool)
    };

    let content_refs = assemble_content_references(req.codepoint, req.providers)?;
    let used_japan_fallback = req.skeleton.is_some_and(skeleton_uses_japan_fallback);
    Ok((style_refs, content_refs, used_japan_fallback))
}

fn default_style_refs(pool: &[CanonicalGlyph]) -> [SelectedStyleReference; NUM_REFERENCES] {
    std::array::from_fn(|i| SelectedStyleReference {
        codepoint: pool[i].codepoint(),
        glyph: pool[i].clone(),
        score: 0.0,
        rank: i,
    })
}

fn is_checkpoint_path(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("ckpt" | "pth")
    )
}

/// Production [`MissingGlyphSynthesizer`] backed by `FlowVecFont-REF/XL` with automatic
/// promoted `512`/`1024` extended VAE loading and Stage 3 per-part fallback.
pub struct FlowVecFontSynthesizer {
    model: FlowVecFontRefXl,
}

impl FlowVecFontSynthesizer {
    /// Load `FlowVecFont-REF/XL` from `base_model_path` (`.safetensors` or `.ckpt`).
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

        let model = if is_checkpoint_path(base_model_path) {
            let mut base = CheckpointArchive::open(base_model_path)?;
            build_ref_xl_model(
                &mut base,
                extended_vae_path,
                base_vae_cfg,
                flow_cfg,
                cleanup_config,
            )?
        } else {
            let mut base = SafetensorsAsset::open(base_model_path)?;
            build_ref_xl_model(
                &mut base,
                extended_vae_path,
                base_vae_cfg,
                flow_cfg,
                cleanup_config,
            )?
        };
        Ok(Self { model })
    }

    pub fn from_model(model: FlowVecFontRefXl) -> Self {
        Self { model }
    }

    pub fn model(&self) -> &FlowVecFontRefXl {
        &self.model
    }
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
        self.model.codec_config().max_len
    }

    fn synthesize(&mut self, req: &SynthesizerConditioning<'_>) -> GenResult<SynthesisOutcome> {
        let (style_refs, content_refs, mut used_japan_fallback) = resolve_conditioning(req)?;
        let sampling = SamplingConfig {
            seed: req.seed,
            ..req.sampling
        };
        let gen_req = GenerationRequest {
            codepoint: req.codepoint,
            style_refs: &style_refs,
            content_refs: &content_refs,
            sampling,
            repair_round: 0,
            compression: *req.compression,
        };

        match self.model.generate(&gen_req) {
            Ok(outcome) => Ok(SynthesisOutcome {
                glyph: outcome.glyph,
                used_stage3_fallback: false,
                used_japan_fallback,
                style_refs,
                content_refs,
            }),
            Err(GenError::SequenceOverflow { .. }) => {
                let (glyph, fb_jp) =
                    stage3_overflow_fallback(req, |comp_cp, _child_skel, child_refs, child_seed| {
                        let comp_sampling = SamplingConfig {
                            seed: child_seed,
                            ..sampling
                        };
                        self.model
                            .generate(&GenerationRequest {
                                codepoint: comp_cp,
                                style_refs: &style_refs,
                                content_refs: child_refs,
                                sampling: comp_sampling,
                                repair_round: 0,
                                compression: *req.compression,
                            })
                            .map(|o| o.glyph)
                    })?;
                used_japan_fallback |= fb_jp;
                Ok(SynthesisOutcome {
                    glyph,
                    used_stage3_fallback: true,
                    used_japan_fallback,
                    style_refs,
                    content_refs,
                })
            }
            Err(err) => Err(err),
        }
    }

    fn execute_repair(
        &mut self,
        req: &SynthesizerConditioning<'_>,
        directive: &RepairDirective,
        prior_style_refs: &[SelectedStyleReference; NUM_REFERENCES],
        prior_content_refs: &ContentReferenceSet,
    ) -> GenResult<CanonicalGlyph> {
        let base_sampling = SamplingConfig {
            seed: req.seed,
            ..req.sampling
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
                    prior_style_refs,
                    prior_content_refs,
                    *seed_offset,
                    *guidance_scale_delta,
                    *reinforce_content_refs,
                    *alternate_style_ref,
                );
                let out = self.model.generate(&GenerationRequest {
                    codepoint: req.codepoint,
                    style_refs: &next_styles,
                    content_refs: &next_content,
                    sampling: next_sampling,
                    repair_round: *round,
                    compression: *req.compression,
                })?;
                Ok(out.glyph)
            }
            RepairDirective::Reassemble { round, .. } => {
                let skel = req.skeleton.ok_or_else(|| {
                    GenError::InvalidOutline(format!(
                        "missing StructuralSkeleton for Reassemble repair of U+{:04X}",
                        req.codepoint as u32
                    ))
                })?;
                let mut child_jp = false;
                reassemble_per_part(
                    req,
                    skel,
                    &mut child_jp,
                    |comp_cp, _child_skel, child_refs, child_seed| {
                        let comp_sampling = SamplingConfig {
                            seed: child_seed,
                            ..base_sampling
                        };
                        self.model
                            .generate(&GenerationRequest {
                                codepoint: comp_cp,
                                style_refs: prior_style_refs,
                                content_refs: child_refs,
                                sampling: comp_sampling,
                                repair_round: *round,
                                compression: *req.compression,
                            })
                            .map(|o| o.glyph)
                    },
                )
            }
            RepairDirective::BrushFallback { .. } => {
                let skel = req.skeleton.ok_or_else(|| {
                    GenError::InvalidOutline(format!(
                        "missing StructuralSkeleton for BrushFallback repair of U+{:04X}",
                        req.codepoint as u32
                    ))
                })?;
                render_calibrated_brush_fallback(
                    req.codepoint,
                    skel,
                    req.style_pool,
                    req.cleanup_config,
                )
            }
        }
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
    /// Load `FontDiffuser` from either a `.pth` checkpoint directory or a combined `.safetensors` file.
    pub fn load(source_path: &Path) -> GenResult<Self> {
        let model = if source_path.is_dir() {
            crate::fontdiffuser::FontDiffuser::from_checkpoint_dir(source_path)?
        } else if is_checkpoint_path(source_path) {
            let mut arch = CheckpointArchive::open(source_path)?;
            crate::fontdiffuser::FontDiffuser::from_source(&mut arch)?
        } else {
            let mut asset = SafetensorsAsset::open(source_path)?;
            crate::fontdiffuser::FontDiffuser::from_source(&mut asset)?
        };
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

    fn synthesize(&mut self, req: &SynthesizerConditioning<'_>) -> GenResult<SynthesisOutcome> {
        let (style_refs, content_refs, used_japan_fallback) = resolve_conditioning(req)?;
        let sampling = crate::fontdiffuser::FontDiffuserSamplingConfig {
            seed: req.seed,
            ..self.sampling_config
        };
        let glyph = self.generate_with_refs(
            req.codepoint,
            &style_refs,
            &content_refs,
            &sampling,
            0,
            req.cleanup_config,
        )?;
        Ok(SynthesisOutcome {
            glyph,
            used_stage3_fallback: false,
            used_japan_fallback,
            style_refs,
            content_refs,
        })
    }

    fn execute_repair(
        &mut self,
        req: &SynthesizerConditioning<'_>,
        directive: &RepairDirective,
        prior_style_refs: &[SelectedStyleReference; NUM_REFERENCES],
        prior_content_refs: &ContentReferenceSet,
    ) -> GenResult<CanonicalGlyph> {
        let base_sampling = SamplingConfig {
            seed: req.seed,
            ..req.sampling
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
                    prior_style_refs,
                    prior_content_refs,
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
                    req.codepoint,
                    &next_styles,
                    &next_content,
                    &fd_sampling,
                    *round,
                    req.cleanup_config,
                )
            }
            RepairDirective::Reassemble { round, .. } => {
                let skel = req.skeleton.ok_or_else(|| {
                    GenError::InvalidOutline(format!(
                        "missing StructuralSkeleton for Reassemble repair of U+{:04X}",
                        req.codepoint as u32
                    ))
                })?;
                let mut child_jp = false;
                reassemble_per_part(
                    req,
                    skel,
                    &mut child_jp,
                    |comp_cp, _child_skel, child_refs, child_seed| {
                        let fd_sampling = crate::fontdiffuser::FontDiffuserSamplingConfig {
                            seed: child_seed,
                            ..self.sampling_config
                        };
                        self.generate_with_refs(
                            comp_cp,
                            prior_style_refs,
                            child_refs,
                            &fd_sampling,
                            *round,
                            req.cleanup_config,
                        )
                    },
                )
            }
            RepairDirective::BrushFallback { .. } => {
                let skel = req.skeleton.ok_or_else(|| {
                    GenError::InvalidOutline(format!(
                        "missing StructuralSkeleton for BrushFallback repair of U+{:04X}",
                        req.codepoint as u32
                    ))
                })?;
                render_calibrated_brush_fallback(
                    req.codepoint,
                    skel,
                    req.style_pool,
                    req.cleanup_config,
                )
            }
        }
    }
}
