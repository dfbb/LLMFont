//! End-to-end `FlowVecFont-REF/XL` inference pipeline routing outputs through `llmfont-pathops`.

use llmfont_core::{CanonicalGlyph, GlyphProvenance, RawOutline};
use llmfont_mlx::{eval_all, Array, DType, TensorSource};
use llmfont_pathops::{cleanup_outline_with_report, CleanupConfig, CleanupReport, MetricsPolicy};
use serde::{Deserialize, Serialize};

use crate::codec::{
    decode_fvf_tokens, encode_glyph, encode_outline, CodecConfig, EncodedOutline, Stage1Telemetry,
};
use crate::compress::{compress_outline_for_vae, CompressionConfig, CompressionOutcome};
use crate::error::{GenError, GenResult};
use crate::flow::{mix64_seed, FlowConfig, FlowModel, SamplingConfig};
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

/// Micro-batch item reusing pre-encoded VAE style latents (`style_mu: [1, NUM_REFERENCES, T, C]`).
pub struct BatchGenerationItem<'a> {
    pub codepoint: char,
    pub seed: u64,
    pub style_refs: &'a [SelectedStyleReference; NUM_REFERENCES],
    pub style_mu: &'a Array,
    pub style_raw_lens: [usize; NUM_REFERENCES],
    pub compressed_style_ref: bool,
    pub content_refs: &'a ContentReferenceSet,
    pub repair_round: u8,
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

    /// Load both `FvfVae` and `FlowModel` from any `llmfont_mlx::TensorSource`.
    pub fn from_source(
        source: &mut dyn TensorSource,
        vae_cfg: FvfVaeConfig,
        flow_cfg: FlowConfig,
        codec_config: CodecConfig,
        cleanup_config: CleanupConfig,
    ) -> GenResult<Self> {
        let vae = FvfVae::from_source(source, vae_cfg)?;
        let flow = FlowModel::from_source(source, flow_cfg)?;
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

        let per_glyph_seed = mix64_seed(req.sampling.seed, req.codepoint);
        let latent = self.flow.sample_latents_with_seeds(
            &style_mu,
            &char_mu,
            &req.sampling,
            &[per_glyph_seed],
        )?;
        let (type_logits, coord_pred) = self.vae.decode(&latent)?;
        self.finalize_decoded_slot(
            &type_logits,
            &coord_pred,
            0,
            req.codepoint,
            req.style_refs,
            req.content_refs,
            &req.sampling,
            req.repair_round,
            telemetry,
            compressed_any_ref,
        )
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

    /// Pre-encode a single **Style Reference** glyph into an evaluated VAE latent `mu [1, T, C]`.
    /// Returns `(mu, compressed, raw_token_len)` or `GenError::SequenceOverflow` if uncompressible.
    pub fn encode_style_glyph_mu(
        &self,
        glyph: &CanonicalGlyph,
        comp_cfg: &CompressionConfig,
    ) -> GenResult<(Array, bool, usize)> {
        let mut compressed = false;
        let encoded = encode_glyph(glyph, &self.codec_config)?;
        let raw_token_len = encoded.raw_token_len;
        let final_enc = self.fit_or_error(
            &glyph.to_raw_outline(),
            encoded,
            "style_ref",
            comp_cfg,
            &mut compressed,
        )?;
        let (ts, cs) = final_enc.padded("style_ref")?;
        let t_arr = Array::from_i32(&ts, &[1, self.codec_config.max_len])?;
        let c_arr = Array::from_f32(&cs, &[1, self.codec_config.max_len, 6])?;
        let (mu, _) = self.vae.encode(&t_arr, &c_arr)?;
        eval_all(std::slice::from_ref(&mu))?;
        Ok((mu, compressed, raw_token_len))
    }

    /// Generate one **Missing Glyph** reusing pre-encoded `style_mu [1, NUM_REFERENCES, T, C]`.
    pub fn generate_with_style_mu(
        &self,
        item: &BatchGenerationItem<'_>,
        sampling: &SamplingConfig,
        comp_cfg: &CompressionConfig,
    ) -> GenResult<GenerationOutcome> {
        let mut out = self.generate_batch_with_style_mu(std::slice::from_ref(item), sampling, comp_cfg);
        out.pop().expect("single-item batch returns one result")
    }

    /// Execute a Tier-1 micro-batch (`B = 1..=16`) reusing pre-encoded `style_mu` tensors.
    /// Every item derives independent Gaussian noise from `mix64_seed(item.seed, item.codepoint)`
    /// so results match `B=1` execution regardless of batch slot or crash-resume boundary.
    pub fn generate_batch_with_style_mu(
        &self,
        items: &[BatchGenerationItem<'_>],
        sampling: &SamplingConfig,
        comp_cfg: &CompressionConfig,
    ) -> Vec<GenResult<GenerationOutcome>> {
        if items.is_empty() {
            return Vec::new();
        }
        let mut results: Vec<Option<GenResult<GenerationOutcome>>> =
            (0..items.len()).map(|_| None).collect();
        let mut ready_indices = Vec::with_capacity(items.len());
        let mut style_mus = Vec::with_capacity(items.len());
        let mut item_seeds = Vec::with_capacity(items.len());
        let mut all_char_types = Vec::with_capacity(items.len() * NUM_REFERENCES * self.codec_config.max_len);
        let mut all_char_coords = Vec::with_capacity(items.len() * NUM_REFERENCES * self.codec_config.max_len * 6);
        let mut ready_meta = Vec::with_capacity(items.len());

        for (idx, item) in items.iter().enumerate() {
            let mut telemetry = Stage1Telemetry::new(self.codec_config.max_len);
            for raw_len in item.style_raw_lens {
                telemetry.record_style_ref(raw_len);
            }
            let mut compressed_any = item.compressed_style_ref;
            match self.encode_content_refs_vecs(
                item.content_refs,
                comp_cfg,
                &mut telemetry,
                &mut compressed_any,
            ) {
                Ok((ts, cs)) => {
                    ready_indices.push(idx);
                    style_mus.push(item.style_mu.clone());
                    item_seeds.push(mix64_seed(item.seed, item.codepoint));
                    all_char_types.extend_from_slice(&ts);
                    all_char_coords.extend_from_slice(&cs);
                    ready_meta.push((telemetry, compressed_any));
                }
                Err(err) => {
                    results[idx] = Some(Err(err));
                }
            }
        }

        if !ready_indices.is_empty() {
            let b = ready_indices.len();
            let c = self.vae.config().latent_dim;
            let t = self.vae.config().num_latent_tokens;
            let l = self.codec_config.max_len;
            let batch_res = (|| -> GenResult<(Array, Array)> {
                let batch_style_mu = if b == 1 {
                    style_mus[0].clone()
                } else {
                    Array::concatenate(&style_mus, 0)?
                };
                let char_types = Array::from_i32(&all_char_types, &[b * NUM_REFERENCES, l])?;
                let char_coords = Array::from_f32(&all_char_coords, &[b * NUM_REFERENCES, l, 6])?;
                let (char_mu, _) = self.vae.encode(&char_types, &char_coords)?;
                let batch_char_mu = char_mu.reshape(&[b, NUM_REFERENCES, t, c])?;
                eval_all(std::slice::from_ref(&batch_char_mu))?;
                let latents = self.flow.sample_latents_with_seeds(
                    &batch_style_mu,
                    &batch_char_mu,
                    sampling,
                    &item_seeds,
                )?;
                self.vae.decode(&latents)
            })();

            match batch_res {
                Ok((type_logits, coord_pred)) => {
                    for (slot_idx, (item_idx, (telemetry, compressed_any))) in
                        ready_indices.into_iter().zip(ready_meta).enumerate()
                    {
                        let item = &items[item_idx];
                        let item_sampling = SamplingConfig {
                            seed: item.seed,
                            ..*sampling
                        };
                        results[item_idx] = Some(self.finalize_decoded_slot(
                            &type_logits,
                            &coord_pred,
                            slot_idx,
                            item.codepoint,
                            item.style_refs,
                            item.content_refs,
                            &item_sampling,
                            item.repair_round,
                            telemetry,
                            compressed_any,
                        ));
                    }
                }
                Err(err) => {
                    let msg = err.to_string();
                    for item_idx in ready_indices {
                        results[item_idx] = Some(Err(GenError::InvalidConfig(format!(
                            "micro-batch inference failed: {msg}"
                        ))));
                    }
                }
            }
        }

        results
            .into_iter()
            .map(|entry| entry.expect("every batch slot resolved"))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_decoded_slot(
        &self,
        type_logits: &Array,
        coord_pred: &Array,
        slot_idx: usize,
        codepoint: char,
        style_refs: &[SelectedStyleReference; NUM_REFERENCES],
        content_refs: &ContentReferenceSet,
        sampling: &SamplingConfig,
        repair_round: u8,
        mut telemetry: Stage1Telemetry,
        compressed_any_ref: bool,
    ) -> GenResult<GenerationOutcome> {
        let l = self.codec_config.max_len as i32;
        let row_types = type_logits
            .slice(&[slot_idx as i32, 0, 0], &[(slot_idx + 1) as i32, l, 7], None)?
            .argmax_axis(-1, false)?
            .astype(DType::Int32)?
            .squeeze_axis(0)?
            .to_vec_i32()?;
        let row_coords = coord_pred
            .slice(&[slot_idx as i32, 0, 0], &[(slot_idx + 1) as i32, l, 6], None)?
            .squeeze_axis(0)?
            .to_vec_f32()?;

        let raw_outline = match decode_fvf_tokens(
            &row_types,
            &row_coords,
            self.codec_config.upem,
            Some(codepoint),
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
            format!("seed:{}", sampling.seed),
            format!("steps:{}", sampling.num_inference_steps),
            format!("cfg:{:.3}", sampling.guidance_scale),
        ];
        for s in style_refs {
            refs.push(format!("style:U+{:04X}", s.codepoint as u32));
        }
        refs.extend(content_refs.provenance_refs());

        let (glyph, cleanup_report) = finalize_generated_outline(
            &raw_outline,
            codepoint,
            MODEL_ID_REF_XL,
            refs,
            repair_round,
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

    fn encode_content_refs_vecs(
        &self,
        refs: &ContentReferenceSet,
        comp_cfg: &CompressionConfig,
        telemetry: &mut Stage1Telemetry,
        compressed_any: &mut bool,
    ) -> GenResult<(Vec<i32>, Vec<f32>)> {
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
        Ok((all_types, all_coords))
    }

    fn encode_content_refs(
        &self,
        refs: &ContentReferenceSet,
        comp_cfg: &CompressionConfig,
        telemetry: &mut Stage1Telemetry,
        compressed_any: &mut bool,
    ) -> GenResult<(Array, Array)> {
        let (all_types, all_coords) =
            self.encode_content_refs_vecs(refs, comp_cfg, telemetry, compressed_any)?;
        Ok((
            Array::from_i32(&all_types, &[NUM_REFERENCES, self.codec_config.max_len])?,
            Array::from_f32(&all_coords, &[NUM_REFERENCES, self.codec_config.max_len, 6])?,
        ))
    }

    fn fit_or_error(
        &self,
        outline: &RawOutline,
        encoded: EncodedOutline,
        role: &'static str,
        comp_cfg: &CompressionConfig,
        compressed_any: &mut bool,
    ) -> GenResult<EncodedOutline> {
        let (final_enc, did_compress) =
            fit_encoded_outline_to_codec(outline, encoded, &self.codec_config, comp_cfg, role)?;
        if did_compress {
            *compressed_any = true;
        }
        Ok(final_enc)
    }
}

/// Shared pure-Rust token-budget fitting rule used identically by `FlowVecFontRefXl` encoding
/// and `ConditioningSession` pre-screening (zero MLX weight loading).
pub(crate) fn fit_outline_to_codec(
    outline: &RawOutline,
    codec_cfg: &CodecConfig,
    comp_cfg: &CompressionConfig,
    role: &'static str,
) -> GenResult<(EncodedOutline, bool)> {
    let encoded = encode_outline(outline, codec_cfg)?;
    fit_encoded_outline_to_codec(outline, encoded, codec_cfg, comp_cfg, role)
}

fn fit_encoded_outline_to_codec(
    outline: &RawOutline,
    encoded: EncodedOutline,
    codec_cfg: &CodecConfig,
    comp_cfg: &CompressionConfig,
    role: &'static str,
) -> GenResult<(EncodedOutline, bool)> {
    if !encoded.overflowed {
        return Ok((encoded, false));
    }
    match compress_outline_for_vae(outline, codec_cfg, comp_cfg)? {
        CompressionOutcome::Compressed {
            outline: comp_out, ..
        } => {
            let reencoded = encode_outline(&comp_out, codec_cfg)?;
            if reencoded.overflowed || reencoded.raw_token_len > codec_cfg.max_len {
                return Err(GenError::SequenceOverflow {
                    role,
                    raw_len: reencoded.raw_token_len,
                    max_len: codec_cfg.max_len,
                });
            }
            Ok((reencoded, true))
        }
        CompressionOutcome::NeedsExtendedVaeOrFallback { raw_tokens, .. } => {
            Err(GenError::SequenceOverflow {
                role,
                raw_len: raw_tokens,
                max_len: codec_cfg.max_len,
            })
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
