use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, FillRule, GlyphProvenance, Point, RawOutline,
    RepairDirective as CoreRepairDirective, HAN_ADVANCE_WIDTH,
};
use llmfont_gen::{
    load_noto_sc_faces, stage3_overflow_fallback, validate_ref_xl_source, CompressionConfig,
    ContentRefProviders, FlowConfig, FvfVaeConfig, GenError, RepairDirective, SamplingConfig,
    SynthesizerConditioning,
};
use llmfont_kage::{
    extract_skeleton, ExpansionLimits, GlyphStandard, GlyphWikiIndex, IndexDiagnostics, KageStyle,
};
use llmfont_mlx::{DType, InMemoryTensorSource};
use llmfont_pathops::{cleanup_outline, CleanupConfig, MetricsPolicy};

fn rect_glyph(ch: char, x0: f64, y0: f64, x1: f64, y1: f64) -> CanonicalGlyph {
    let raw = RawOutline::new(
        Some(ch),
        vec![CubicContour::new(vec![
            CubicSegment::from_line(Point::new(x0, y0), Point::new(x0, y1)),
            CubicSegment::from_line(Point::new(x0, y1), Point::new(x1, y1)),
            CubicSegment::from_line(Point::new(x1, y1), Point::new(x1, y0)),
            CubicSegment::from_line(Point::new(x1, y0), Point::new(x0, y0)),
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
    .expect("valid sample glyph")
}

fn composite_glyphwiki_index() -> GlyphWikiIndex {
    let mut map = BTreeMap::new();
    // Left child u6728: single top horizontal bar (y=40 in 200x200 KAGE space -> top half in Y-up).
    map.insert("u6728".to_string(), "1:0:0:20:40:180:40".to_string());
    // Right child u624d: single bottom horizontal bar (y=170 in 200x200 KAGE space -> bottom half).
    map.insert("u624d".to_string(), "1:0:0:20:170:180:170".to_string());
    // Composite parent u6750 = left u6728 + right u624d.
    map.insert(
        "u6750".to_string(),
        "99:0:0:10:10:95:190:u6728:0:0:0$99:0:0:105:10:190:190:u624d:0:0:0".to_string(),
    );
    // Non-Unicode child component used inside u6797 (forest composite).
    map.insert("cdp-left".to_string(), "1:0:0:30:50:170:50".to_string());
    // Japan-only child component resolved through bare -> -j alias.
    map.insert("u53e3".to_string(), "99:0:0:0:0:200:200:u53e3-j".to_string());
    map.insert("u53e3-j".to_string(), "1:0:0:20:160:180:160".to_string());
    map.insert(
        "u6797".to_string(),
        "99:0:0:10:10:95:190:cdp-left:0:0:0$99:0:0:105:10:190:190:u53e3:0:0:0".to_string(),
    );
    GlyphWikiIndex::from_entries(map, IndexDiagnostics::default())
}

fn push_modernbert_tensors(
    src: &mut InMemoryTensorSource,
    prefix: &str,
    d: usize,
    ffn: usize,
    layers: usize,
) {
    src.insert_f32(
        format!("{prefix}.embeddings.tok_embeddings.weight"),
        vec![1, d],
        &vec![0.01; d],
    )
    .unwrap();
    src.insert_f32(format!("{prefix}.embeddings.norm.weight"), vec![d], &vec![1.0; d])
        .unwrap();
    for i in 0..layers {
        let p = format!("{prefix}.layers.{i}");
        if i > 0 {
            src.insert_f32(format!("{p}.attn_norm.weight"), vec![d], &vec![1.0; d])
                .unwrap();
        }
        src.insert_f32(
            format!("{p}.attn.Wqkv.weight"),
            vec![3 * d, d],
            &vec![0.01; 3 * d * d],
        )
        .unwrap();
        src.insert_f32(
            format!("{p}.attn.Wo.weight"),
            vec![d, d],
            &vec![0.01; d * d],
        )
        .unwrap();
        src.insert_f32(format!("{p}.mlp_norm.weight"), vec![d], &vec![1.0; d])
            .unwrap();
        src.insert_f32(
            format!("{p}.mlp.Wi.weight"),
            vec![2 * ffn, d],
            &vec![0.01; 2 * ffn * d],
        )
        .unwrap();
        src.insert_f32(
            format!("{p}.mlp.Wo.weight"),
            vec![d, ffn],
            &vec![0.01; d * ffn],
        )
        .unwrap();
    }
    src.insert_f32(format!("{prefix}.final_norm.weight"), vec![d], &vec![1.0; d])
        .unwrap();
}

fn build_tiny_ref_xl_source(vae: &FvfVaeConfig, flow: &FlowConfig) -> InMemoryTensorSource {
    let mut src = InMemoryTensorSource::new();
    src.insert_metadata("max_len", vae.max_len.to_string());

    let d = vae.d_model;
    let c = vae.latent_dim;
    let t = vae.num_latent_tokens;
    src.insert_f32("vae.encoder.latent_token", vec![1, t, d], &vec![0.1; t * d])
        .unwrap();
    // Row 0 (PAD) strictly zero; rows 1..7 non-zero.
    let mut type_emb = vec![0.0f32; 7 * d];
    for r in 1..7 {
        for j in 0..d {
            type_emb[r * d + j] = (r as f32) * 0.1;
        }
    }
    src.insert_f32(
        "vae.encoder.embed.type_embedding.weight",
        vec![7, d],
        &type_emb,
    )
    .unwrap();
    src.insert_f32(
        "vae.encoder.embed.coord_projection.weight",
        vec![d, 6],
        &vec![0.1; d * 6],
    )
    .unwrap();
    push_modernbert_tensors(&mut src, "vae.encoder.transformer", d, vae.dim_feedforward, vae.num_layers);
    src.insert_f32(
        "vae.encoder.to_moments.weight",
        vec![2 * c, d],
        &vec![0.01; 2 * c * d],
    )
    .unwrap();
    src.insert_f32("vae.encoder.to_moments.bias", vec![2 * c], &vec![0.0; 2 * c])
        .unwrap();
    src.insert_f32(
        "vae.decoder.from_latent.weight",
        vec![d, c],
        &vec![0.01; d * c],
    )
    .unwrap();
    src.insert_f32("vae.decoder.from_latent.bias", vec![d], &vec![0.0; d])
        .unwrap();
    src.insert_f32("vae.decoder.mask_token", vec![1, 1, d], &vec![0.05; d])
        .unwrap();
    push_modernbert_tensors(&mut src, "vae.decoder.transformer", d, vae.dim_feedforward, vae.num_layers);
    src.insert_f32(
        "vae.decoder.unembed.type_head.weight",
        vec![7, d],
        &vec![0.01; 7 * d],
    )
    .unwrap();
    src.insert_f32("vae.decoder.unembed.type_head.bias", vec![7], &[0.0; 7])
        .unwrap();
    src.insert_f32(
        "vae.decoder.unembed.coord_head.weight",
        vec![6, d],
        &vec![0.01; 6 * d],
    )
    .unwrap();
    src.insert_f32("vae.decoder.unembed.coord_head.bias", vec![6], &[0.0; 6])
        .unwrap();

    let fd = flow.d_model;
    let fc = flow.latent_dim;
    let ft = flow.num_latent_tokens;
    let fr = flow.num_references;
    let ff = flow.dim_feedforward;
    src.insert_f32(
        "model.time_embedding.linear_1.weight",
        vec![fd, 256],
        &vec![0.01; fd * 256],
    )
    .unwrap();
    src.insert_f32("model.time_embedding.linear_1.bias", vec![fd], &vec![0.0; fd])
        .unwrap();
    src.insert_f32(
        "model.time_embedding.linear_2.weight",
        vec![fd, fd],
        &vec![0.01; fd * fd],
    )
    .unwrap();
    src.insert_f32("model.time_embedding.linear_2.bias", vec![fd], &vec![0.0; fd])
        .unwrap();
    src.insert_f32(
        "model.latent_embedding.weight",
        vec![fd, fc],
        &vec![0.01; fd * fc],
    )
    .unwrap();
    src.insert_f32("model.latent_embedding.bias", vec![fd], &vec![0.0; fd])
        .unwrap();
    src.insert_f32("model.role_embedding", vec![3, fd], &vec![0.0; 3 * fd])
        .unwrap();
    src.insert_f32(
        "model.reference_embedding",
        vec![2, fr, fd],
        &vec![0.0; 2 * fr * fd],
    )
    .unwrap();
    src.insert_f32(
        "model.null_reference",
        vec![2, 1, fd],
        &vec![0.0; 2 * fd],
    )
    .unwrap();
    src.insert_f32(
        "model.position_embedding",
        vec![1, ft, fd],
        &vec![0.0; ft * fd],
    )
    .unwrap();
    for i in 0..flow.num_layers {
        let p = format!("model.blocks.{i}");
        src.insert_f32(
            format!("{p}.norm1.linear.weight"),
            vec![6 * fd, fd],
            &vec![0.01; 6 * fd * fd],
        )
        .unwrap();
        src.insert_f32(
            format!("{p}.norm1.linear.bias"),
            vec![6 * fd],
            &vec![0.0; 6 * fd],
        )
        .unwrap();
        for proj in ["to_q", "to_k", "to_v", "to_out.0"] {
            src.insert_f32(
                format!("{p}.attn1.{proj}.weight"),
                vec![fd, fd],
                &vec![0.01; fd * fd],
            )
            .unwrap();
            src.insert_f32(format!("{p}.attn1.{proj}.bias"), vec![fd], &vec![0.0; fd])
                .unwrap();
        }
        src.insert_f32(
            format!("{p}.ff.net.0.proj.weight"),
            vec![ff, fd],
            &vec![0.01; ff * fd],
        )
        .unwrap();
        src.insert_f32(
            format!("{p}.ff.net.0.proj.bias"),
            vec![ff],
            &vec![0.0; ff],
        )
        .unwrap();
        src.insert_f32(
            format!("{p}.ff.net.2.weight"),
            vec![fd, ff],
            &vec![0.01; fd * ff],
        )
        .unwrap();
        src.insert_f32(format!("{p}.ff.net.2.bias"), vec![fd], &vec![0.0; fd])
            .unwrap();
    }
    src.insert_f32(
        "model.norm_out.linear.weight",
        vec![2 * fd, fd],
        &vec![0.01; 2 * fd * fd],
    )
    .unwrap();
    src.insert_f32("model.norm_out.linear.bias", vec![2 * fd], &vec![0.0; 2 * fd])
        .unwrap();
    src.insert_f32("model.projection.weight", vec![fc, fd], &vec![0.01; fc * fd])
        .unwrap();
    src.insert_f32("model.projection.bias", vec![fc], &vec![0.0; fc])
        .unwrap();
    src
}

fn find_system_ttf() -> Option<PathBuf> {
    [
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    .iter()
    .map(PathBuf::from)
    .find(|p| p.is_file())
}

#[test]
fn repair_directive_is_reexported_from_llmfont_core() {
    let dir: RepairDirective = CoreRepairDirective::BrushFallback { round: 2 };
    let json = serde_json::to_string(&dir).unwrap();
    assert!(json.contains("brush_fallback"));
    let roundtrip: CoreRepairDirective = serde_json::from_str(&json).unwrap();
    assert_eq!(roundtrip, dir);
}

#[test]
fn in_memory_tensor_source_validates_ref_xl_contract_and_rejects_violations() {
    let vae = FvfVaeConfig {
        d_model: 8,
        nhead: 2,
        dim_feedforward: 16,
        num_layers: 2,
        max_len: 16,
        num_latent_tokens: 4,
        latent_dim: 2,
        rope_theta: 10_000.0,
        norm_eps: 1e-5,
    };
    let flow = FlowConfig {
        latent_dim: 2,
        num_latent_tokens: 4,
        num_references: 4,
        d_model: 8,
        nhead: 2,
        dim_feedforward: 16,
        num_layers: 1,
        norm_eps: 1e-5,
        num_train_timesteps: 1000,
        shift: 1.0,
    };

    let mut valid = build_tiny_ref_xl_source(&vae, &flow);
    let report = validate_ref_xl_source(&mut valid, &vae, &flow).expect("valid tiny source");
    assert_eq!(report.vae_tensors, 40);
    assert_eq!(report.flow_tensors, 28);
    assert_eq!(report.total_tensors, 68);
    assert_eq!(report.pad_row_norm, 0.0);

    // Non-zero PAD row 0 must fail.
    let mut bad_pad = valid.clone();
    let mut emb = vec![0.1f32; 7 * vae.d_model];
    emb[0] = 0.25;
    bad_pad
        .insert_f32(
            "vae.encoder.embed.type_embedding.weight",
            vec![7, vae.d_model],
            &emb,
        )
        .unwrap();
    assert!(matches!(
        validate_ref_xl_source(&mut bad_pad, &vae, &flow),
        Err(GenError::WeightMismatch(_))
    ));

    // Wrong dtype must fail.
    let mut bad_dtype = valid.clone();
    bad_dtype
        .insert_bytes(
            "model.projection.bias",
            DType::Float16,
            vec![flow.latent_dim],
            vec![0u8; flow.latent_dim * 2],
        )
        .unwrap();
    assert!(matches!(
        validate_ref_xl_source(&mut bad_dtype, &vae, &flow),
        Err(GenError::WeightMismatch(_))
    ));

    // STR/XL marker must be rejected.
    let mut str_xl = valid.clone();
    str_xl
        .insert_f32("model.character_embedding.weight", vec![4, 8], &[0.0; 32])
        .unwrap();
    assert!(matches!(
        validate_ref_xl_source(&mut str_xl, &vae, &flow),
        Err(GenError::UnsupportedModel(_))
    ));
}

#[test]
fn load_noto_sc_faces_handles_manifest_and_missing_dirs() {
    let missing = std::env::temp_dir().join(format!("llmfont_no_noto_{}", std::process::id()));
    let _ = fs::remove_dir_all(&missing);
    assert!(load_noto_sc_faces(&missing).is_empty());

    let Some(sample_ttf) = find_system_ttf() else {
        return;
    };
    let dir = std::env::temp_dir().join(format!("llmfont_noto_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let serif_path = dir.join("custom-serif.ttf");
    let sans_path = dir.join("custom-sans.ttf");
    fs::copy(&sample_ttf, &serif_path).unwrap();
    fs::copy(&sample_ttf, &sans_path).unwrap();
    fs::write(
        dir.join("noto-manifest.json"),
        r#"{"serif_sc":"custom-serif.ttf","sans_sc":"custom-sans.ttf"}"#,
    )
    .unwrap();

    let faces = load_noto_sc_faces(&dir);
    assert_eq!(faces.len(), 2);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn stage3_overflow_fallback_passes_child_skeletons_not_parent_skeleton() {
    let idx = composite_glyphwiki_index();
    let skel = extract_skeleton(&idx, '材', GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
    let style_pool = vec![rect_glyph('口', 150.0, 80.0, 850.0, 720.0)];
    let providers = ContentRefProviders {
        noto_serif_sc: None,
        noto_sans_sc: None,
        kangxi: None,
        kangxi_excluded: None,
        kage_index: Some(&idx),
        kage_standard: GlyphStandard::Gb,
        kage_style: KageStyle::Mincho,
        kage_limits: ExpansionLimits::default(),
    };
    let cleanup = CleanupConfig::default();
    let compression = CompressionConfig::default();
    let req = SynthesizerConditioning {
        codepoint: '材',
        skeleton: Some(&skel),
        glyphwiki_index: &idx,
        glyph_standard: GlyphStandard::Gb,
        style_pool: &style_pool,
        providers: &providers,
        seed: 7,
        sampling: SamplingConfig::default(),
        cleanup_config: &cleanup,
        compression: &compression,
    };

    let mut seen_children = Vec::new();
    let (assembled, used_jp) =
        stage3_overflow_fallback(&req, |comp_cp, child_skel, child_refs, _seed| {
            assert_ne!(
                child_skel.variant.final_name, skel.variant.final_name,
                "Stage 3 must pass child skeleton, never parent skeleton"
            );
            assert_eq!(child_skel.stroke_count, 1, "each child has 1 stroke vs parent 2");
            assert_eq!(child_refs.codepoint, comp_cp);
            seen_children.push((comp_cp, child_skel.variant.final_name.clone()));
            // Force child fallback to exercise brush fallback on child_skel!
            Err(GenError::SequenceOverflow {
                role: "content_ref",
                raw_len: 999,
                max_len: 256,
            })
        })
        .expect("stage3 fallback succeeds using child brush fallback");

    assert!(!used_jp);
    assert_eq!(
        seen_children,
        vec![('木', "u6728".to_string()), ('才', "u624d".to_string())]
    );
    assembled.validate().unwrap();
    assert!(matches!(
        assembled.provenance(),
        GlyphProvenance::ComponentAssembled { parts } if parts.as_slice() == ["u6728", "u624d"]
    ));
    // Child brush fallback contours must match left-top (木) and right-bottom (才) strokes,
    // NOT two copies of the composite parent 材!
    let mut centers: Vec<(f64, f64)> = assembled
        .contours()
        .iter()
        .map(|c| {
            let bb = c.bbox().unwrap();
            ((bb.min_x + bb.max_x) * 0.5, (bb.min_y + bb.max_y) * 0.5)
        })
        .collect();
    centers.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert_eq!(centers.len(), 2);
    assert!(
        centers[0].1 > centers[1].1 + 300.0,
        "left child (y=40 top) must sit far above right child (y=170 bottom): got {centers:?}"
    );

    // Non-Unicode child + Japan-fallback child must resolve cleanly and set used_japan_fallback.
    let skel_jp = extract_skeleton(&idx, '林', GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
    let req_jp = SynthesizerConditioning {
        codepoint: '林',
        skeleton: Some(&skel_jp),
        ..req
    };
    let mut seen_jp_names = Vec::new();
    let (assembled_jp, used_jp_2) =
        stage3_overflow_fallback(&req_jp, |_comp_cp, child_skel, _child_refs, _seed| {
            seen_jp_names.push(child_skel.variant.final_name.clone());
            Ok(rect_glyph('口', 200.0, 100.0, 800.0, 700.0))
        })
        .expect("non-Unicode + Japan-fallback stage3 succeeds");
    assert!(used_jp_2, "Japan-fallback child must propagate used_japan_fallback=true");
    assert_eq!(seen_jp_names, vec!["cdp-left".to_string(), "u53e3-j".to_string()]);
    assembled_jp.validate().unwrap();
}

#[cfg(feature = "fontdiffuser")]
#[test]
fn fontdiffuser_raster96_traces_directly_without_hook() {
    use llmfont_core::GrayBitmap;
    use llmfont_gen::fontdiffuser::{
        raster96_to_canonical_glyph, FONTDIFFUSER_MODEL_ID,
    };
    use llmfont_vec::GeometricConfig;

    // 96x96 white background (255), black ink square (0) with inner white hole (255).
    let mut pixels = vec![255u8; 96 * 96];
    for y in 16..80 {
        for x in 16..80 {
            let in_hole = (30..66).contains(&x) && (30..66).contains(&y);
            if !in_hole {
                pixels[y * 96 + x] = 0;
            }
        }
    }
    let gray = GrayBitmap {
        width: 96,
        height: 96,
        pixels,
    };
    let glyph = raster96_to_canonical_glyph(
        &gray,
        '口',
        vec!["seed:7".to_string()],
        0,
        &GeometricConfig::default(),
        &CleanupConfig::default(),
    )
    .expect("direct GeometricVectorizer tracing");
    glyph.validate().unwrap();
    assert_eq!(glyph.contour_count(), 2, "outer + inner hole preserved with ink polarity");
    assert!(matches!(
        glyph.provenance(),
        GlyphProvenance::Generated { model, refs, .. }
            if model == FONTDIFFUSER_MODEL_ID && refs.iter().any(|r| r.contains("non-commercial"))
    ));
}
