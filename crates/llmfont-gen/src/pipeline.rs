//! End-to-end `FlowVecFont-REF/XL` inference pipeline routing outputs through `llmfont-pathops`.

use llmfont_core::{CanonicalGlyph, GlyphProvenance, RawOutline};
use llmfont_mlx::{eval_all, Array, CheckpointArchive, DType, SafetensorsAsset};
use llmfont_pathops::{cleanup_outline_with_report, CleanupConfig, CleanupReport, MetricsPolicy};
use serde::{Deserialize, Serialize};

use crate::codec::{
    decode_fvf_tokens, encode_glyph, encode_outline, CodecConfig, Stage1Telemetry,
};
use crate::compress::{compress_outline_for_vae, CompressionConfig, CompressionOutcome};
use crate::error::{GenError, GenResult};
use crate::flow::{FlowConfig, FlowModel, SamplingConfig};
use crate::references::{ContentReferenceSet, SelectedStyleReference, NUM_REFERENCES};
use crate::vae::{FvfVae, FvfVaeConfig};

/// Model identifier stamped into `GlyphProvenance::Generated`.
pub const MODEL_ID_REF_XL: &str = "flowvecfont-ref-xl";

/// Controlled resampling knobs for Ticket 14 **Local Glyph Repair**.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResamplingPlan {
    pub sampling: SamplingConfig,
    /// Optional permutation/reordering over the 4 selected style references.
    pub style_ref_order: Option<[usize; NUM_REFERENCES]>,
    /// Optional slot override (`slot_idx -> replacement_slot_idx`) for **Content References**.
    pub content_slot_override: Option<[usize; NUM_REFERENCES]>,
}

/// Complete conditioning bundle for generating one **Missing Glyph**.
pub struct GenerationRequest<'a> {
    pub codepoint: char,
    pub style_refs: &'a [SelectedStyleReference; NUM_REFERENCES],
    pub content_refs: &'a ContentReferenceSet,
    pub sampling: SamplingConfig,
    pub repair_round: u8,
    pub compression: CompressionConfig,
}

/// Result of one `FlowVecFont-REF/XL` generation attempt.
pub struct GenerationOutcome {
    pub glyph: CanonicalGlyph,
    pub raw_outline: RawOutline,
    pub cleanup_report: CleanupReport,
    pub telemetry: Stage1Telemetry,
    pub compressed_any_ref: bool,
}

/// Loaded `FlowVecFont-REF/XL` runtime combining frozen `FVF-VAE` and 28-layer Flow DiT.
pub struct FlowVecFontRefXl {
    vae: FvfVae,
    flow: FlowModel,
    codec_config: CodecConfig,
    cleanup_config: CleanupConfig,
}

impl FlowVecFontRefXl {
    /// Assemble a `FlowVecFontRefXl` from separately loaded/promoted `FvfVae` and frozen `FlowModel`.
    pub fn from_parts(
        vae: FvfVae,
        flow: FlowModel,
        codec_config: CodecConfig,
        cleanup_config: CleanupConfig,
    ) -> Self {
        Self {
            vae,
            flow,
            codec_config,
            cleanup_config,
        }
    }

    pub fn from_checkpoint(
        archive: &mut CheckpointArchive,
        vae_cfg: FvfVaeConfig,
        flow_cfg: FlowConfig,
        codec_config: CodecConfig,
        cleanup_config: CleanupConfig,
    ) -> GenResult<Self> {
        let vae = FvfVae::from_checkpoint(archive, vae_cfg)?;
        let flow = FlowModel::from_checkpoint(archive, flow_cfg)?;
        Ok(Self {
            vae,
            flow,
            codec_config,
            cleanup_config,
        })
    }

    pub fn from_safetensors(
        asset: &SafetensorsAsset,
        vae_cfg: FvfVaeConfig,
        flow_cfg: FlowConfig,
        codec_config: CodecConfig,
        cleanup_config: CleanupConfig,
    ) -> GenResult<Self> {
        let vae = FvfVae::from_safetensors(asset, vae_cfg)?;
        let flow = FlowModel::from_safetensors(asset, flow_cfg)?;
        Ok(Self {
            vae,
            flow,
            codec_config,
            cleanup_config,
        })
    }

    pub fn vae(&self) -> &FvfVae {
        &self.vae
    }

    pub fn flow(&self) -> &FlowModel {
        &self.flow
    }

    pub fn codec_config(&self) -> &CodecConfig {
        &self.codec_config
    }

    /// Generate one **Missing Glyph**, recording Stage 1 overflow telemetry and routing the
    /// decoded outline through `llmfont_pathops::cleanup_outline_with_report` (`HanCentered1000`).
    pub fn generate(&self, req: &GenerationRequest<'_>) -> GenResult<GenerationOutcome> {
        let mut telemetry = Stage1Telemetry::new(self.codec_config.max_len);
        let mut compressed_any_ref = false;

        let (style_types, style_coords) =
            self.encode_style_refs(req.style_refs, &req.compression, &mut telemetry, &mut compressed_any_ref)?;
        let (char_types, char_coords) =
            self.encode_content_refs(req.content_refs, &req.compression, &mut telemetry, &mut compressed_any_ref)?;

        let (style_mu, _) = self.vae.encode(&style_types, &style_coords)?;
        let (char_mu, _) = self.vae.encode(&char_types, &char_coords)?;
        let c = self.vae.config().latent_dim;
        let t = self.vae.config().num_latent_tokens;
        let style_mu = style_mu.reshape(&[1, NUM_REFERENCES, t, c])?;
        let char_mu = char_mu.reshape(&[1, NUM_REFERENCES, t, c])?;
        eval_all(&[style_mu.clone(), char_mu.clone()])?;

        let latent = self
            .flow
            .sample_latents(&style_mu, &char_mu, &req.sampling)?;
        let (type_logits, coord_pred) = self.vae.decode(&latent)?;

        let pred_types = type_logits
            .argmax_axis(-1, false)?
            .astype(DType::Int32)?
            .squeeze_axis(0)?
            .to_vec_i32()?;
        let pred_coords = coord_pred.squeeze_axis(0)?.to_vec_f32()?;

        let raw_outline = match decode_fvf_tokens(
            &pred_types,
            &pred_coords,
            self.codec_config.upem,
            Some(req.codepoint),
        ) {
            Ok(outline) => {
                telemetry.record_generation_ok();
                outline
            }
            Err(failure) => {
                telemetry.record_generation_failure(failure.kind);
                return Err(GenError::GenerationFailed(failure));
            }
        };

        let mut refs = vec![
            format!("seed:{}", req.sampling.seed),
            format!("steps:{}", req.sampling.num_inference_steps),
            format!("cfg:{:.3}", req.sampling.guidance_scale),
        ];
        for s in req.style_refs {
            refs.push(format!("style:U+{:04X}", s.codepoint as u32));
        }
        refs.extend(req.content_refs.provenance_refs());

        let (glyph, cleanup_report) = finalize_generated_outline(
            &raw_outline,
            req.codepoint,
            MODEL_ID_REF_XL,
            refs,
            req.repair_round,
            &self.cleanup_config,
        )?;

        Ok(GenerationOutcome {
            glyph,
            raw_outline,
            cleanup_report,
            telemetry,
            compressed_any_ref,
        })
    }

    fn encode_style_refs(
        &self,
        refs: &[SelectedStyleReference; NUM_REFERENCES],
        comp_cfg: &CompressionConfig,
        telemetry: &mut Stage1Telemetry,
        compressed_any: &mut bool,
    ) -> GenResult<(Array, Array)> {
        let mut all_types = Vec::with_capacity(NUM_REFERENCES * self.codec_config.max_len);
        let mut all_coords = Vec::with_capacity(NUM_REFERENCES * self.codec_config.max_len * 6);
        for r in refs {
            let encoded = encode_glyph(&r.glyph, &self.codec_config)?;
            telemetry.record_style_ref(encoded.raw_token_len);
            let final_enc = self.fit_or_error(
                &r.glyph.to_raw_outline(),
                encoded,
                "style_ref",
                comp_cfg,
                compressed_any,
            )?;
            let (ts, cs) = final_enc.padded("style_ref")?;
            all_types.extend_from_slice(&ts);
            all_coords.extend_from_slice(&cs);
        }
        Ok((
            Array::from_i32(&all_types, &[NUM_REFERENCES, self.codec_config.max_len])?,
            Array::from_f32(&all_coords, &[NUM_REFERENCES, self.codec_config.max_len, 6])?,
        ))
    }

    fn encode_content_refs(
        &self,
        refs: &ContentReferenceSet,
        comp_cfg: &CompressionConfig,
        telemetry: &mut Stage1Telemetry,
        compressed_any: &mut bool,
    ) -> GenResult<(Array, Array)> {
        let mut all_types = Vec::with_capacity(NUM_REFERENCES * self.codec_config.max_len);
        let mut all_coords = Vec::with_capacity(NUM_REFERENCES * self.codec_config.max_len * 6);
        for slot in &refs.slots {
            let encoded = encode_outline(&slot.outline, &self.codec_config)?;
            telemetry.record_content_ref(encoded.raw_token_len);
            let final_enc = self.fit_or_error(
                &slot.outline,
                encoded,
                "content_ref",
                comp_cfg,
                compressed_any,
            )?;
            let (ts, cs) = final_enc.padded("content_ref")?;
            all_types.extend_from_slice(&ts);
            all_coords.extend_from_slice(&cs);
        }
        Ok((
            Array::from_i32(&all_types, &[NUM_REFERENCES, self.codec_config.max_len])?,
            Array::from_f32(&all_coords, &[NUM_REFERENCES, self.codec_config.max_len, 6])?,
        ))
    }

    fn fit_or_error(
        &self,
        outline: &RawOutline,
        encoded: crate::codec::EncodedOutline,
        role: &'static str,
        comp_cfg: &CompressionConfig,
        compressed_any: &mut bool,
    ) -> GenResult<crate::codec::EncodedOutline> {
        if !encoded.overflowed {
            return Ok(encoded);
        }
        match compress_outline_for_vae(outline, &self.codec_config, comp_cfg)? {
            CompressionOutcome::Compressed {
                outline: comp_out, ..
            } => {
                *compressed_any = true;
                encode_outline(&comp_out, &self.codec_config)
            }
            CompressionOutcome::NeedsExtendedVaeOrFallback { raw_tokens, .. } => {
                Err(GenError::SequenceOverflow {
                    role,
                    raw_len: raw_tokens,
                    max_len: self.codec_config.max_len,
                })
            }
        }
    }
}

/// Route a decoded outline through `llmfont_pathops::cleanup_outline_with_report`
/// (`MetricsPolicy::HanCentered1000`) and stamp `GlyphProvenance::Generated`.
pub fn finalize_generated_outline(
    raw_outline: &RawOutline,
    codepoint: char,
    model: impl Into<String>,
    refs: Vec<String>,
    repair_round: u8,
    cleanup_config: &CleanupConfig,
) -> GenResult<(CanonicalGlyph, CleanupReport)> {
    let mut tagged = raw_outline.clone();
    tagged.codepoint = Some(codepoint);
    let provenance = GlyphProvenance::Generated {
        model: model.into(),
        refs,
        repair_round,
    };
    let (glyph, report) = cleanup_outline_with_report(
        &tagged,
        provenance,
        MetricsPolicy::HanCentered1000,
        cleanup_config,
    )?;
    Ok((glyph, report))
}
