#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::path::Path;

use llmfont_core::{
    rasterize_outline, CanonicalGlyph, CubicContour, CubicSegment, FillRule, GlyphProvenance,
    KangxiSvgIndex, Point, RasterOptions, RawOutline, HAN_ADVANCE_WIDTH,
};
use llmfont_gen::{
    compress_outline_for_vae, decode_fvf_tokens, encode_outline, CodecConfig, CompressionConfig,
    CompressionOutcome, ContentRefSlot, ContentRefSource, ContentReferenceSet, FlowConfig,
    FlowVecFontRefXl, FvfVae, FvfVaeConfig, GenerationRequest, SamplingConfig,
    SelectedStyleReference, WindingConvention, MODEL_ID_REF_XL,
};
use llmfont_mlx::{memory_stats, Array, CheckpointArchive, DType};
use llmfont_pathops::{cleanup_outline, CleanupConfig, MetricsPolicy};

const REF_XL_CKPT: &str =
    "/Users/dfbb/Sites/apps/LLMFont/models/flowvecfont/flowvecfont-ref-xl/model.ckpt";
const KANGXI_ROOT: &str = "/Users/dfbb/Sites/apps/LLMFont/tests/kangxi-1716";

fn rect_contour(x0: f64, y0: f64, x1: f64, y1: f64, cw: bool) -> CubicContour {
    let pts = if cw {
        [
            Point::new(x0, y0),
            Point::new(x0, y1),
            Point::new(x1, y1),
            Point::new(x1, y0),
        ]
    } else {
        [
            Point::new(x0, y0),
            Point::new(x1, y0),
            Point::new(x1, y1),
            Point::new(x0, y1),
        ]
    };
    CubicContour::new(vec![
        CubicSegment::from_line(pts[0], pts[1]),
        CubicSegment::from_line(pts[1], pts[2]),
        CubicSegment::from_line(pts[2], pts[3]),
        CubicSegment::from_line(pts[3], pts[0]),
    ])
}

fn synthetic_clean_glyph(ch: char) -> RawOutline {
    let contours = match ch {
        '一' => vec![rect_contour(120.0, 340.0, 880.0, 420.0, true)],
        '十' => vec![
            rect_contour(140.0, 360.0, 860.0, 440.0, true),
            rect_contour(460.0, 60.0, 540.0, 740.0, true),
        ],
        '口' => vec![
            rect_contour(200.0, 120.0, 800.0, 680.0, true),
            rect_contour(280.0, 200.0, 720.0, 600.0, false),
        ],
        '回' => vec![
            rect_contour(140.0, 60.0, 860.0, 740.0, true),
            rect_contour(220.0, 140.0, 780.0, 660.0, false),
            rect_contour(360.0, 260.0, 640.0, 540.0, true),
            rect_contour(430.0, 330.0, 570.0, 470.0, false),
        ],
        _ => vec![
            rect_contour(200.0, 100.0, 800.0, 720.0, true),
            rect_contour(280.0, 180.0, 720.0, 370.0, false),
            rect_contour(280.0, 450.0, 720.0, 640.0, false),
        ],
    };
    RawOutline::new(Some(ch), contours, FillRule::NonZero, Some(HAN_ADVANCE_WIDTH))
}

fn canonical_from_raw(raw: &RawOutline, ch: char) -> CanonicalGlyph {
    cleanup_outline(
        raw,
        GlyphProvenance::SampleGlyph {
            source_id: format!("synth-{:04X}", ch as u32),
            rank: 0,
        },
        MetricsPolicy::HanCentered1000,
        &CleanupConfig::default(),
    )
    .expect("clean synthetic outline")
}

fn round_trip_iou(vae: &FvfVae, outline: &RawOutline, cfg: &CodecConfig) -> (usize, f64) {
    let encoded = encode_outline(outline, cfg).expect("encode outline");
    let (ts, cs) = encoded.padded("round_trip").expect("fits max_len");
    let t_arr = Array::from_i32(&ts, &[1, cfg.max_len]).unwrap();
    let c_arr = Array::from_f32(&cs, &[1, cfg.max_len, 6]).unwrap();
    let (mu, _logvar) = vae.encode(&t_arr, &c_arr).expect("vae encode");
    let (logits, coords) = vae.decode(&mu).expect("vae decode");
    let pred_types = logits
        .argmax_axis(-1, false)
        .unwrap()
        .astype(DType::Int32)
        .unwrap()
        .squeeze_axis(0)
        .unwrap()
        .to_vec_i32()
        .unwrap();
    let pred_coords = coords.squeeze_axis(0).unwrap().to_vec_f32().unwrap();
    let decoded = decode_fvf_tokens(&pred_types, &pred_coords, cfg.upem, outline.codepoint)
        .expect("decode round-trip output");
    let opts = RasterOptions::new(128, 128);
    let src_bm = rasterize_outline(outline, &opts).unwrap();
    let dec_bm = rasterize_outline(&decoded, &opts).unwrap();
    (encoded.raw_token_len, src_bm.iou(&dec_bm, 128).unwrap())
}

#[test]
fn loads_all_ref_xl_weights_into_mlx_arrays() {
    let mut archive = CheckpointArchive::open(Path::new(REF_XL_CKPT)).unwrap();
    let vae_cfg = FvfVaeConfig::from_hyper_parameters(archive.hyper_parameters()).unwrap();
    let flow_cfg = FlowConfig::from_hyper_parameters(archive.hyper_parameters()).unwrap();
    let model = FlowVecFontRefXl::from_source(
        &mut archive,
        vae_cfg,
        flow_cfg,
        CodecConfig::default(),
        CleanupConfig::default(),
    )
    .expect("load full FlowVecFont-REF/XL into MLX");
    assert_eq!(model.vae().parameters_named().len(), 158);
    assert_eq!(model.flow().config(), &FlowConfig::default_ref_xl());
    let stats = memory_stats().unwrap();
    println!(
        "loaded REF/XL: active={}MB peak={}MB",
        stats.active_bytes / (1024 * 1024),
        stats.peak_bytes / (1024 * 1024)
    );
}

#[test]
fn fvf_vae_round_trip_reconstructs_clean_and_kangxi_glyphs_with_high_iou() {
    let mut archive = CheckpointArchive::open(Path::new(REF_XL_CKPT)).unwrap();
    let vae_cfg = FvfVaeConfig::from_hyper_parameters(archive.hyper_parameters()).unwrap();
    let vae = FvfVae::from_source(&mut archive, vae_cfg).unwrap();

    // Check both winding conventions on clean synthetic glyphs to empirically verify torchfont parity.
    for conv in [WindingConvention::CwOuter, WindingConvention::CcwOuter] {
        let cfg = CodecConfig {
            winding: conv,
            ..CodecConfig::default()
        };
        let mut ious = Vec::new();
        for ch in ['一', '十', '口', '回', '日'] {
            let outline = synthetic_clean_glyph(ch);
            let (toks, iou) = round_trip_iou(&vae, &outline, &cfg);
            println!("synth {ch} ({conv:?}): tokens={toks} iou={iou:.4}");
            ious.push(iou);
        }
        let mean_iou: f64 = ious.iter().sum::<f64>() / ious.len() as f64;
        println!("synth mean iou ({conv:?}) = {mean_iou:.4}");
        if conv == WindingConvention::CwOuter {
            assert!(mean_iou >= 0.70, "CwOuter mean_iou too low: {mean_iou:.4}");
        }
    }

    // Real kangxi-1716 glyphs (compressed cleanly if slightly over 256 tokens).
    let kangxi = KangxiSvgIndex::from_dataset_root(Path::new(KANGXI_ROOT)).unwrap();
    let cfg = CodecConfig::default();
    let comp_cfg = CompressionConfig {
        max_token_len: 256,
        max_geometric_error: 4.0,
        corner_angle_rad: 0.45,
        ..CompressionConfig::default()
    };
    let mut tested = 0usize;
    let mut ious = Vec::new();
    for ch in ['一', '十', '口', '日', '月'] {
        let raw = kangxi.load_svg(ch).unwrap();
        let cleaned = cleanup_outline(
            &raw,
            GlyphProvenance::SampleGlyph {
                source_id: format!("kangxi-{:04X}", ch as u32),
                rank: 0,
            },
            MetricsPolicy::HanCentered1000,
            &CleanupConfig::default(),
        )
        .unwrap()
        .to_raw_outline();
        let ready = match compress_outline_for_vae(&cleaned, &cfg, &comp_cfg).unwrap() {
            CompressionOutcome::Compressed { outline, .. } => outline,
            CompressionOutcome::NeedsExtendedVaeOrFallback { raw_tokens, .. } => {
                println!("kangxi {ch}: skipped (raw_tokens={raw_tokens} > 256)");
                continue;
            }
        };
        let (toks, iou) = round_trip_iou(&vae, &ready, &cfg);
        println!("kangxi {ch}: tokens={toks} iou={iou:.4}");
        ious.push(iou);
        tested += 1;
    }
    assert!(tested >= 3, "expected at least 3 clean kangxi glyphs <= 256 tokens");
    let mean_iou: f64 = ious.iter().sum::<f64>() / ious.len() as f64;
    println!("kangxi mean iou = {mean_iou:.4}");
    assert!(mean_iou >= 0.60, "kangxi mean_iou too low: {mean_iou:.4}");
}

#[test]
fn flowvecfont_ref_xl_samples_valid_canonical_glyph_deterministically() {
    let mut archive = CheckpointArchive::open(Path::new(REF_XL_CKPT)).unwrap();
    let vae_cfg = FvfVaeConfig::from_hyper_parameters(archive.hyper_parameters()).unwrap();
    let flow_cfg = FlowConfig::from_hyper_parameters(archive.hyper_parameters()).unwrap();
    let model = FlowVecFontRefXl::from_source(
        &mut archive,
        vae_cfg,
        flow_cfg,
        CodecConfig::default(),
        CleanupConfig::default(),
    )
    .unwrap();

    let style_chars = ['一', '十', '口', '日'];
    let style_refs: [SelectedStyleReference; 4] = std::array::from_fn(|i| {
        let ch = style_chars[i];
        let raw = synthetic_clean_glyph(ch);
        SelectedStyleReference {
            codepoint: ch,
            glyph: canonical_from_raw(&raw, ch),
            score: 1.0 - (i as f64) * 0.1,
            rank: i,
            artifact_hash: None,
        }
    });
    let target_outline = synthetic_clean_glyph('回');
    let content_refs = ContentReferenceSet {
        codepoint: '回',
        slots: std::array::from_fn(|i| ContentRefSlot {
            slot_source: ContentRefSource::SLOT_ORDER[i],
            actual_source: ContentRefSource::SLOT_ORDER[i],
            substituted: false,
            outline: target_outline.clone(),
        }),
    };

    let req = GenerationRequest {
        codepoint: '回',
        style_refs: &style_refs,
        content_refs: &content_refs,
        sampling: SamplingConfig {
            num_inference_steps: 32,
            guidance_scale: 3.0,
            seed: 42,
        },
        repair_round: 0,
        compression: CompressionConfig::default(),
    };
    let out_a = model.generate(&req).expect("first generation");
    let out_b = model.generate(&req).expect("deterministic repeat");

    out_a.glyph.validate().expect("valid canonical glyph");
    assert_eq!(out_a.glyph.codepoint(), '回');
    assert_eq!(out_a.glyph.advance_width(), HAN_ADVANCE_WIDTH);
    assert!(matches!(
        out_a.glyph.provenance(),
        GlyphProvenance::Generated { model, repair_round: 0, .. } if model == MODEL_ID_REF_XL
    ));
    assert_eq!(out_a.telemetry.style_refs.total, 4);
    assert_eq!(out_a.telemetry.content_refs.total, 4);
    assert_eq!(out_a.telemetry.generation_failure_count(), 0);

    // Same seed must reproduce identical contours.
    assert_eq!(out_a.glyph.contour_count(), out_b.glyph.contour_count());
    assert_eq!(out_a.glyph.segment_count(), out_b.glyph.segment_count());
    let opts = RasterOptions::new(128, 128);
    let bm_a = rasterize_outline(&out_a.glyph.to_raw_outline(), &opts).unwrap();
    let bm_b = rasterize_outline(&out_b.glyph.to_raw_outline(), &opts).unwrap();
    let self_iou = bm_a.iou(&bm_b, 128).unwrap();
    println!(
        "generated 回: contours={} segs={} repeat_iou={self_iou:.4}",
        out_a.glyph.contour_count(),
        out_a.glyph.segment_count()
    );
    assert!(self_iou > 0.999, "repeat_iou={self_iou}");
}
