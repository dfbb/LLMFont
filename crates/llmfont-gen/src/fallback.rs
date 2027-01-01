//! Stage 3 structural fallback: KAGE `99:...` component-split reassembly,
//! style-calibrated `BrushFallback`, and Tier-2 DAG-clean repair directives.
//!
//! Note on crate DAG: `llmfont-gen` is Tier 2 and must not depend on Tier 3 `llmfont-qa`.
//! `llmfont-cli` (Tier 4) bridges `llmfont_qa::RepairAction` into `RepairDirective` /
//! `FlowRepairEngine` directly.

use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, FillRule, GlyphProvenance, Point, RawOutline,
    CANONICAL_ASCENDER, CANONICAL_DESCENDER, CANONICAL_UPEM, HAN_ADVANCE_WIDTH,
};
use llmfont_kage::{render_brush_fallback, BrushProfile, ComponentNode, PlacementBox, StructuralSkeleton};
use llmfont_pathops::{cleanup_outline, CleanupConfig, MetricsPolicy};
use serde::{Deserialize, Serialize};

use crate::error::{GenError, GenResult};
use crate::flow::SamplingConfig;
use crate::pipeline::{FlowVecFontRefXl, GenerationOutcome, GenerationRequest};
use crate::references::{ContentRefSlot, ContentRefSource, ContentReferenceSet, SelectedStyleReference, NUM_REFERENCES};
use crate::compress::CompressionConfig;

const KAGE_TO_UPM: f64 = 5.0; // 1000.0 / 200.0

/// Tier-2 repair directive mirroring `llmfont_qa::RepairAction` without a reverse Tier-3 edge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum RepairDirective {
    Resample {
        round: u8,
        seed_offset: u64,
        guidance_scale_delta: f32,
        reinforce_content_refs: bool,
        alternate_style_ref: bool,
    },
    Reassemble {
        round: u8,
        component_ids: Vec<String>,
    },
    BrushFallback {
        round: u8,
    },
}

/// Apply controlled resampling parameters (seed offset, CFG delta, style rotation, and
/// KAGE/`kangxi-1716` content-ref reinforcement) deterministically.
pub fn apply_resampling_directive(
    base_sampling: SamplingConfig,
    base_style_refs: &[SelectedStyleReference; NUM_REFERENCES],
    base_content_refs: &ContentReferenceSet,
    seed_offset: u64,
    guidance_scale_delta: f32,
    reinforce_content_refs: bool,
    alternate_style_ref: bool,
) -> (
    SamplingConfig,
    [SelectedStyleReference; NUM_REFERENCES],
    ContentReferenceSet,
) {
    let next_sampling = SamplingConfig {
        num_inference_steps: base_sampling.num_inference_steps,
        guidance_scale: (base_sampling.guidance_scale + guidance_scale_delta).max(1.0),
        seed: base_sampling.seed.wrapping_add(seed_offset),
    };

    let next_styles = if alternate_style_ref {
        std::array::from_fn(|i| {
            let mut item = base_style_refs[(i + 1) % NUM_REFERENCES].clone();
            item.rank = i;
            item
        })
    } else {
        base_style_refs.clone()
    };

    let next_content = if reinforce_content_refs {
        // Reinforce Noto slots (0=Serif, 1=Sans) with KAGE (slot 3) and Kangxi (slot 2).
        let kage_outline = base_content_refs.slots[3].outline.clone();
        let kangxi_outline = base_content_refs.slots[2].outline.clone();
        let slots = [
            ContentRefSlot {
                slot_source: base_content_refs.slots[0].slot_source,
                actual_source: ContentRefSource::Kage,
                substituted: true,
                outline: kage_outline,
            },
            ContentRefSlot {
                slot_source: base_content_refs.slots[1].slot_source,
                actual_source: ContentRefSource::Kangxi1716,
                substituted: true,
                outline: kangxi_outline,
            },
            base_content_refs.slots[2].clone(),
            base_content_refs.slots[3].clone(),
        ];
        ContentReferenceSet {
            codepoint: base_content_refs.codepoint,
            slots,
        }
    } else {
        base_content_refs.clone()
    };

    (next_sampling, next_styles, next_content)
}

/// Decompose an overflow **Han Character** into its top-level KAGE `99:...` components,
/// invoke `generate_part` for each component, transform each into its `200×200` `PlacementBox`,
/// boolean-union via `llmfont_pathops`, and stamp `GlyphProvenance::ComponentAssembled { parts }`.
///
/// Strictly rejects skeletons without reliable decomposition so callers fall back to
/// `render_calibrated_brush_fallback`. Zero `CompVecFont` assets are used.
pub fn reassemble_from_components<F>(
    codepoint: char,
    skeleton: &StructuralSkeleton,
    cleanup_config: &CleanupConfig,
    mut generate_part: F,
) -> GenResult<CanonicalGlyph>
where
    F: FnMut(&ComponentNode) -> GenResult<CanonicalGlyph>,
{
    if !skeleton.has_reliable_decomposition || skeleton.component_tree.is_empty() {
        return Err(GenError::InvalidOutline(format!(
            "U+{:04X} has no reliable KAGE component decomposition; route to BrushFallback",
            codepoint as u32
        )));
    }

    let mut combined_contours = Vec::new();
    let mut parts = Vec::with_capacity(skeleton.component_tree.len());
    for node in &skeleton.component_tree {
        let part_glyph = generate_part(node)?;
        let placed = place_contours_in_box(part_glyph.contours(), node.placement)?;
        combined_contours.extend(placed);
        parts.push(node.resolved_name.clone());
    }

    if combined_contours.is_empty() {
        return Err(GenError::InvalidOutline(format!(
            "component reassembly produced zero contours for U+{:04X}",
            codepoint as u32
        )));
    }

    let raw = RawOutline::new(
        Some(codepoint),
        combined_contours,
        FillRule::NonZero,
        Some(HAN_ADVANCE_WIDTH),
    );
    let glyph = cleanup_outline(
        &raw,
        GlyphProvenance::ComponentAssembled { parts },
        MetricsPolicy::HanCentered1000,
        cleanup_config,
    )?;
    Ok(glyph)
}

fn place_contours_in_box(contours: &[CubicContour], bbox: PlacementBox) -> GenResult<Vec<CubicContour>> {
    let w = bbox.width();
    let h = bbox.height();
    if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
        return Err(GenError::InvalidOutline(format!(
            "invalid component placement box: {bbox:?}"
        )));
    }
    let dst_x0 = bbox.x1 * KAGE_TO_UPM;
    let dst_w = w * KAGE_TO_UPM;
    let dst_y_bottom = CANONICAL_ASCENDER - bbox.y2 * KAGE_TO_UPM;
    let dst_h = h * KAGE_TO_UPM;

    let map_pt = |p: Point| -> Point {
        let u = p.x / CANONICAL_UPEM;
        let v = (p.y - CANONICAL_DESCENDER) / CANONICAL_UPEM;
        Point::new(dst_x0 + u * dst_w, dst_y_bottom + v * dst_h)
    };

    Ok(contours
        .iter()
        .map(|c| {
            let segs = c
                .segments
                .iter()
                .map(|s| CubicSegment::new(map_pt(s.p0), map_pt(s.p1), map_pt(s.p2), map_pt(s.p3)))
                .collect();
            CubicContour::new(segs)
        })
        .collect())
}

/// Render a style-calibrated `BrushFallback` **Canonical Glyph** from a **Structural Skeleton**
/// and the target font's **Sample Glyphs**, routed through `llmfont_pathops`.
/// Never emits raw unstyled KAGE Mincho strokes.
pub fn render_calibrated_brush_fallback(
    codepoint: char,
    skeleton: &StructuralSkeleton,
    style_samples: &[CanonicalGlyph],
    cleanup_config: &CleanupConfig,
) -> GenResult<CanonicalGlyph> {
    let profile = BrushProfile::fit_from_samples(style_samples)?;
    let raw = render_brush_fallback(skeleton, &profile, Some(codepoint))?;
    let glyph = cleanup_outline(
        &raw,
        GlyphProvenance::BrushFallback,
        MetricsPolicy::HanCentered1000,
        cleanup_config,
    )?;
    Ok(glyph)
}

/// Convenience executor wiring `FlowVecFontRefXl` + Stage 3 fallbacks for `llmfont-cli`'s
/// `llmfont_qa::GlyphRepairExecutor` bridge.
pub struct FlowRepairEngine<'a> {
    pub model: &'a FlowVecFontRefXl,
    pub style_samples: &'a [CanonicalGlyph],
    pub cleanup_config: CleanupConfig,
    pub compression_config: CompressionConfig,
}

impl<'a> FlowRepairEngine<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn execute_directive<F>(
        &self,
        codepoint: char,
        directive: &RepairDirective,
        skeleton: &StructuralSkeleton,
        base_sampling: SamplingConfig,
        style_refs: &[SelectedStyleReference; NUM_REFERENCES],
        content_refs: &ContentReferenceSet,
        generate_component: F,
    ) -> GenResult<CanonicalGlyph>
    where
        F: FnMut(&ComponentNode) -> GenResult<CanonicalGlyph>,
    {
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
                    style_refs,
                    content_refs,
                    *seed_offset,
                    *guidance_scale_delta,
                    *reinforce_content_refs,
                    *alternate_style_ref,
                );
                let req = GenerationRequest {
                    codepoint,
                    style_refs: &next_styles,
                    content_refs: &next_content,
                    sampling: next_sampling,
                    repair_round: *round,
                    compression: self.compression_config,
                };
                let outcome: GenerationOutcome = self.model.generate(&req)?;
                Ok(outcome.glyph)
            }
            RepairDirective::Reassemble { .. } => {
                reassemble_from_components(codepoint, skeleton, &self.cleanup_config, generate_component)
            }
            RepairDirective::BrushFallback { .. } => render_calibrated_brush_fallback(
                codepoint,
                skeleton,
                self.style_samples,
                &self.cleanup_config,
            ),
        }
    }

    /// Execute a `RepairDirective` while building per-component `ContentReferenceSet`s for
    /// `RepairDirective::Reassemble` so subcomponents are never conditioned on whole-glyph refs.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_directive_with_component_refs<B>(
        &self,
        codepoint: char,
        directive: &RepairDirective,
        skeleton: &StructuralSkeleton,
        base_sampling: SamplingConfig,
        style_refs: &[SelectedStyleReference; NUM_REFERENCES],
        content_refs: &ContentReferenceSet,
        mut build_component_refs: B,
    ) -> GenResult<CanonicalGlyph>
    where
        B: FnMut(&ComponentNode) -> GenResult<(char, ContentReferenceSet)>,
    {
        match directive {
            RepairDirective::Reassemble { round, .. } => {
                let mut part_idx = 0u64;
                reassemble_from_components(codepoint, skeleton, &self.cleanup_config, |node| {
                    let (comp_cp, comp_refs) = build_component_refs(node)?;
                    if comp_refs.codepoint != comp_cp {
                        return Err(GenError::InvalidOutline(format!(
                            "component content refs codepoint U+{:04X} != component U+{:04X}",
                            comp_refs.codepoint as u32, comp_cp as u32
                        )));
                    }
                    let comp_sampling = SamplingConfig {
                        seed: base_sampling.seed.wrapping_add((part_idx + 1) * 0x9E37_79B9),
                        ..base_sampling
                    };
                    part_idx += 1;
                    let outcome = self.model.generate(&GenerationRequest {
                        codepoint: comp_cp,
                        style_refs,
                        content_refs: &comp_refs,
                        sampling: comp_sampling,
                        repair_round: *round,
                        compression: self.compression_config,
                    })?;
                    Ok(outcome.glyph)
                })
            }
            _ => self.execute_directive(
                codepoint,
                directive,
                skeleton,
                base_sampling,
                style_refs,
                content_refs,
                |_| {
                    Err(GenError::InvalidOutline(
                        "unexpected component generation outside Reassemble directive".into(),
                    ))
                },
            ),
        }
    }
}
