use std::collections::BTreeMap;

use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, FillRule, GlyphProvenance, Point, RawOutline,
    RepairDirective as CoreRepairDirective, HAN_ADVANCE_WIDTH,
};
use llmfont_gen::{
    stage3_overflow_fallback, validate_ref_xl_source, ConditioningConfig, ConditioningSession,
    ContentRefProviders, FlowConfig, FvfVaeConfig, GenError, MissingGlyphSynthesizer,
    RepairDirective, ResolvedConditioning, SynthesisOutcome, SynthesisParams,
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
fn stage3_overflow_fallback_passes_child_skeletons_not_parent_skeleton() {
    let idx = composite_glyphwiki_index();
    let style_pool = vec![
        rect_glyph('口', 150.0, 80.0, 850.0, 720.0),
        rect_glyph('木', 150.0, 80.0, 850.0, 720.0),
        rect_glyph('才', 150.0, 80.0, 850.0, 720.0),
        rect_glyph('林', 150.0, 80.0, 850.0, 720.0),
    ];
    let cleanup = CleanupConfig::default();
    let session = ConditioningSession::new(
        &idx,
        None,
        None,
        None,
        None,
        &style_pool,
        ConditioningConfig {
            glyph_standard: GlyphStandard::Gb,
            cleanup_config: cleanup,
            ..ConditioningConfig::default()
        },
    );
    let cond = session.resolve_character('材').unwrap();
    let skel = cond.skeleton.as_ref().unwrap();

    let mut seen_children = Vec::new();
    let (assembled, used_jp) = stage3_overflow_fallback(
        &cond,
        &session,
        7,
        &cleanup,
        |comp_cp, child_skel, child_refs, _seed| {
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
        },
    )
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
    let mut style_pool_jp = style_pool;
    style_pool_jp.push(rect_glyph('材', 150.0, 80.0, 850.0, 720.0));
    let session_jp = ConditioningSession::new(
        &idx,
        None,
        None,
        None,
        None,
        &style_pool_jp,
        ConditioningConfig {
            glyph_standard: GlyphStandard::Gb,
            cleanup_config: cleanup,
            ..ConditioningConfig::default()
        },
    );
    let cond_jp = session_jp.resolve_character('林').unwrap();
    let mut seen_jp_names = Vec::new();
    let (assembled_jp, used_jp_2) = stage3_overflow_fallback(
        &cond_jp,
        &session_jp,
        7,
        &cleanup,
        |_comp_cp, child_skel, _child_refs, _seed| {
            seen_jp_names.push(child_skel.variant.final_name.clone());
            Ok(rect_glyph('口', 200.0, 100.0, 800.0, 700.0))
        },
    )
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

#[test]
fn resolve_component_conditioning_rejects_compound_ids_and_ids_control_chars() {
    use llmfont_gen::resolve_component_conditioning;

    let mut map = BTreeMap::new();
    // Use non-full-box 2-part layout so extract_skeleton keeps component_tree nodes instead of unwrapping a full-box alias.
    map.insert(
        "u56ca".to_string(),
        "99:0:0:0:0:200:100:u2ff1-u30009-u5196-03$99:0:0:0:100:200:200:u53e3-j".to_string(),
    );
    map.insert(
        "u56cb".to_string(),
        "99:0:0:0:0:200:100:u2ff0$99:0:0:0:100:200:200:u53e3-j".to_string(),
    );
    map.insert(
        "u56cc".to_string(),
        "99:0:0:0:0:200:100:u4e00-u53e3-01$99:0:0:0:100:200:200:u53e3-j".to_string(),
    );
    map.insert(
        "u9955".to_string(),
        "99:0:0:0:0:200:100:u98df-g04$99:0:0:0:100:200:200:u53e3-j".to_string(),
    );
    map.insert(
        "u9956".to_string(),
        "99:0:0:0:0:200:100:u6c34-01$99:0:0:0:100:200:200:u6728".to_string(),
    );
    map.insert(
        "u9957".to_string(),
        "99:0:0:0:0:200:100:u706b-03$99:0:0:0:100:200:200:u3001".to_string(),
    );
    map.insert("u2ff1-u30009-u5196-03".to_string(), "1:0:0:20:40:180:40".to_string());
    map.insert("u2ff0".to_string(), "1:0:0:20:80:180:80".to_string());
    map.insert("u4e00-u53e3-01".to_string(), "1:0:0:20:120:180:120".to_string());
    map.insert("u98df-g04".to_string(), "1:0:0:20:140:180:140".to_string());
    map.insert("u6c34-01".to_string(), "1:0:0:20:140:180:140".to_string());
    map.insert("u706b-03".to_string(), "1:0:0:20:140:180:140".to_string());
    map.insert("u3001".to_string(), "1:0:0:20:140:180:140".to_string());
    map.insert("u6728".to_string(), "1:0:0:20:140:180:140".to_string());
    map.insert("u53e3-j".to_string(), "1:0:0:20:160:180:160".to_string());
    let idx = GlyphWikiIndex::from_entries(map, IndexDiagnostics::default());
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

    for (parent_cp, bad_name) in [
        ('囊', "u2ff1-u30009-u5196-03"),
        ('仈', "u2ff0"),
        ('仌', "u4e00-u53e3-01"),
    ] {
        // Use synthetic wrapper entry names matching the map keys above.
        let wrapper_cp = match bad_name {
            "u2ff1-u30009-u5196-03" => '囊',
            "u2ff0" => '\u{56CB}',
            _ => '\u{56CC}',
        };
        let skel = extract_skeleton(&idx, wrapper_cp, GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
        let node = &skel.component_tree[0];
        let (comp_cp, child_skel, child_refs) =
            resolve_component_conditioning(parent_cp, node, &idx, GlyphStandard::Gb, &providers)
                .unwrap();
        assert_eq!(
            comp_cp, parent_cp,
            "compound/IDS component `{bad_name}` must not truncate to a bogus Unicode scalar"
        );
        assert_eq!(child_refs.codepoint, parent_cp);
        assert_eq!(child_skel.variant.final_name, bad_name);
        assert!(child_refs
            .slots
            .iter()
            .all(|s| s.actual_source == llmfont_gen::ContentRefSource::Kage));
    }

    // Deformed positional radical suffixes and non-Han scalars must also stay on Kage.
    for (wrapper_cp, node_idx, bad_name) in [
        ('饕', 0usize, "u98df-g04"),
        ('\u{9956}', 0usize, "u6c34-01"),
        ('\u{9957}', 0usize, "u706b-03"),
        ('\u{9957}', 1usize, "u3001"),
    ] {
        let skel = extract_skeleton(&idx, wrapper_cp, GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
        let node = &skel.component_tree[node_idx];
        let (comp_cp, child_skel, child_refs) =
            resolve_component_conditioning('饕', node, &idx, GlyphStandard::Gb, &providers)
                .unwrap();
        assert_eq!(comp_cp, '饕', "deformed/non-Han `{bad_name}` must stay on parent_cp/Kage");
        assert_eq!(child_skel.variant.final_name, bad_name);
        assert!(child_refs
            .slots
            .iter()
            .all(|s| s.actual_source == llmfont_gen::ContentRefSource::Kage));
    }

    // Bare Unicode Han and pure regional-source suffixes still parse cleanly.
    for (wrapper_cp, node_idx, good_name, expected_cp) in [
        ('饕', 1usize, "u53e3-j", '口'),
        ('\u{9956}', 1usize, "u6728", '木'),
    ] {
        let skel = extract_skeleton(&idx, wrapper_cp, GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
        let node = &skel.component_tree[node_idx];
        let (comp_cp, child_skel, child_refs) =
            resolve_component_conditioning('饕', node, &idx, GlyphStandard::Gb, &providers)
                .unwrap();
        assert_eq!(comp_cp, expected_cp, "valid variant `{good_name}` must parse");
        assert_eq!(child_skel.variant.final_name, good_name);
        assert_eq!(child_refs.codepoint, expected_cp);
    }
}

#[test]
fn stage3_overflow_fallback_routes_incomplete_decomposition_to_brush_fallback() {
    let idx = composite_glyphwiki_index();
    let base_skel = extract_skeleton(&idx, '材', GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
    assert!(base_skel.has_reliable_decomposition);

    let style_pool = vec![
        rect_glyph('口', 150.0, 80.0, 850.0, 720.0),
        rect_glyph('木', 150.0, 80.0, 850.0, 720.0),
        rect_glyph('才', 150.0, 80.0, 850.0, 720.0),
        rect_glyph('林', 150.0, 80.0, 850.0, 720.0),
    ];
    let cleanup = CleanupConfig::default();
    let session = ConditioningSession::new(
        &idx,
        None,
        None,
        None,
        None,
        &style_pool,
        ConditioningConfig {
            glyph_standard: GlyphStandard::Gb,
            cleanup_config: cleanup,
            ..ConditioningConfig::default()
        },
    );

    // Case 1: inline top-level strokes present even if caller sets stale has_reliable_decomposition=true.
    let mut inline_skel = base_skel.clone();
    inline_skel.top_level_inline_strokes = 3;
    let cond_inline = session
        .resolve_character_with_skeleton('材', Some(inline_skel))
        .unwrap();
    let mut called = false;
    let (g1, _) = stage3_overflow_fallback(&cond_inline, &session, 7, &cleanup, |_, _, _, _| {
        called = true;
        Ok(rect_glyph('木', 200.0, 100.0, 800.0, 700.0))
    })
    .unwrap();
    assert!(!called, "must not reassemble when top_level_inline_strokes > 0");
    assert!(matches!(g1.provenance(), GlyphProvenance::BrushFallback));

    // Case 2: invalid top-level partition even if has_reliable_decomposition=true.
    let mut bad_part_skel = base_skel;
    bad_part_skel.has_valid_top_level_partition = false;
    let cond_bad_part = session
        .resolve_character_with_skeleton('材', Some(bad_part_skel))
        .unwrap();
    let mut called2 = false;
    let (g2, _) = stage3_overflow_fallback(&cond_bad_part, &session, 7, &cleanup, |_, _, _, _| {
        called2 = true;
        Ok(rect_glyph('木', 200.0, 100.0, 800.0, 700.0))
    })
    .unwrap();
    assert!(!called2, "must not reassemble when has_valid_top_level_partition == false");
    assert!(matches!(g2.provenance(), GlyphProvenance::BrushFallback));
}

#[test]
fn narrow_synthesizer_seam_consumes_resolved_conditioning_directly() {
    struct StubSynth {
        seen_codepoints: Vec<char>,
    }

    impl MissingGlyphSynthesizer for StubSynth {
        fn model_name(&self) -> &'static str {
            "stub"
        }

        fn active_max_len(&self) -> usize {
            256
        }

        fn synthesize(
            &mut self,
            cond: &ResolvedConditioning,
            _session: &ConditioningSession<'_>,
            _params: &SynthesisParams,
        ) -> Result<SynthesisOutcome, GenError> {
            self.seen_codepoints.push(cond.codepoint);
            Ok(SynthesisOutcome {
                glyph: rect_glyph(cond.codepoint, 180.0, 80.0, 820.0, 720.0),
                used_stage3_fallback: false,
                used_japan_fallback: cond.used_japan_fallback,
                style_refs: cond.style_refs.clone(),
                content_refs: cond.content_refs.clone(),
            })
        }

        fn execute_repair(
            &mut self,
            cond: &ResolvedConditioning,
            _session: &ConditioningSession<'_>,
            _params: &SynthesisParams,
            _directive: &RepairDirective,
        ) -> Result<CanonicalGlyph, GenError> {
            Ok(rect_glyph(cond.codepoint, 200.0, 100.0, 800.0, 700.0))
        }
    }

    let idx = composite_glyphwiki_index();
    let style_pool = vec![
        rect_glyph('口', 150.0, 80.0, 850.0, 720.0),
        rect_glyph('木', 150.0, 80.0, 850.0, 720.0),
        rect_glyph('才', 150.0, 80.0, 850.0, 720.0),
        rect_glyph('林', 150.0, 80.0, 850.0, 720.0),
    ];
    let session = ConditioningSession::new(&idx, None, None, None, None, &style_pool, ConditioningConfig::default());
    let cond = session.resolve_character('材').unwrap();
    let params = SynthesisParams::new(42);
    let mut synth = StubSynth {
        seen_codepoints: Vec::new(),
    };

    assert_eq!(synth.codec_max_len(), Some(256));
    let batch = synth.synthesize_batch(&[(&cond, &params)], &session);
    assert_eq!(batch.len(), 1);
    let out = batch.into_iter().next().unwrap().unwrap();
    assert_eq!(out.style_refs.map(|r| r.codepoint), cond.style_ref_codepoints());
    assert_eq!(synth.seen_codepoints, vec!['材']);
    let repaired = synth
        .execute_repair(
            &cond,
            &session,
            &params,
            &RepairDirective::BrushFallback { round: 1 },
        )
        .unwrap();
    assert_eq!(repaired.codepoint(), '材');
}

#[test]
fn reassemble_tightly_aligns_generated_ink_bbox_and_mix64_seed_is_per_codepoint() {
    use llmfont_gen::{mix64_seed, reassemble_from_components};

    // Per-glyph seed determinism: independent of batch slot ordering (B=1 vs B=8).
    assert_eq!(mix64_seed(42, '中'), mix64_seed(42, '中'));
    assert_ne!(mix64_seed(42, '中'), mix64_seed(42, '永'));
    assert_ne!(mix64_seed(42, '中'), mix64_seed(43, '中'));
    let batch8 = ['一', '十', '口', '木', '才', '林', '材', '永'];
    let b1_seeds: Vec<u64> = batch8.iter().map(|&ch| mix64_seed(42, ch)).collect();
    let mut rev = batch8;
    rev.reverse();
    let b8_rev_seeds: Vec<u64> = rev.iter().map(|&ch| mix64_seed(42, ch)).collect();
    for (i, &ch) in batch8.iter().enumerate() {
        let rev_pos = rev.iter().position(|&c| c == ch).unwrap();
        assert_eq!(b1_seeds[i], b8_rev_seeds[rev_pos]);
    }

    let idx = composite_glyphwiki_index();
    let skel = extract_skeleton(&idx, '材', GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
    // Place padded Generated sub-glyphs whose ink occupies only x=[250..750], y=[100..600].
    let assembled = reassemble_from_components('材', &skel, &CleanupConfig::default(), |node| {
        let raw = RawOutline::new(
            Some('口'),
            vec![CubicContour::new(vec![
                CubicSegment::from_line(Point::new(250.0, 100.0), Point::new(250.0, 600.0)),
                CubicSegment::from_line(Point::new(250.0, 600.0), Point::new(750.0, 600.0)),
                CubicSegment::from_line(Point::new(750.0, 600.0), Point::new(750.0, 100.0)),
                CubicSegment::from_line(Point::new(750.0, 100.0), Point::new(250.0, 100.0)),
            ])],
            FillRule::NonZero,
            Some(HAN_ADVANCE_WIDTH),
        );
        let prov = GlyphProvenance::Generated {
            model: "flowvecfont-ref-xl".into(),
            refs: vec![node.resolved_name.clone()],
            repair_round: 0,
        };
        Ok(CanonicalGlyph::try_new('口', raw.contours, HAN_ADVANCE_WIDTH, prov).unwrap())
    })
    .unwrap();

    // Left component `u6728` in `composite_glyphwiki_index()` is a single horizontal bar at y=40
    // mapped into placement x=[10..95], y=[10..190] -> root centerline y=46 (UPM y~650, height~60).
    // Tight ink alignment against the transformed stroke bbox must stay compact around y=650
    // and fill the left component's horizontal stroke span (~340 UPM), NOT stretch to 900 UPM height.
    let mut bbs: Vec<_> = assembled.contours().iter().map(|c| c.bbox().unwrap()).collect();
    bbs.sort_by(|a, b| a.min_x.total_cmp(&b.min_x));
    let left_w = bbs[0].max_x - bbs[0].min_x;
    let left_h = bbs[0].max_y - bbs[0].min_y;
    assert!(
        left_w > 300.0 && left_h > 40.0 && left_h < 150.0,
        "generated component should align tight ink bbox to transformed stroke box (got {left_w:.1}x{left_h:.1})"
    );
}

#[test]
fn reassemble_aligns_narrow_deformed_radicals_to_component_stroke_bbox_for_generated_and_brush() {
    use llmfont_gen::reassemble_from_components;

    // Mirrors real GlyphWiki `囑 U+56D1` / `梆 U+6886`:
    // - Left deformed radical `u53e3-01` draws strokes only in x=24..62, y=44..132 of its local 200x200 frame,
    //   while its parent placement box spans x=6..148, y=0..200.
    // - Right component `u5c6c-g` draws strokes in x=30..180, y=20..180 inside x=40..200, y=0..200.
    // Pairwise box IoU is ~0.557 (<= 0.65), so `can_reassemble_components() == true`.
    let mut map = BTreeMap::new();
    map.insert(
        "u53e3-01".to_string(),
        "1:0:0:24:44:62:44$1:0:0:24:132:62:132$1:0:0:24:44:24:132$1:0:0:62:44:62:132".to_string(),
    );
    map.insert(
        "u5c6c-g".to_string(),
        "1:0:0:30:20:180:20$1:0:0:30:180:180:180$1:0:0:30:20:30:180$1:0:0:180:20:180:180".to_string(),
    );
    map.insert(
        "u56d1".to_string(),
        "99:0:0:6:0:148:200:u53e3-01:0:0:0$99:0:0:40:0:200:200:u5c6c-g:0:0:0".to_string(),
    );
    let idx = GlyphWikiIndex::from_entries(map, IndexDiagnostics::default());
    let skel = extract_skeleton(&idx, '囑', GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
    assert!(skel.can_reassemble_components());

    // Expected transformed left stroke box in parent 200x200 space:
    // sx = 142/200 = 0.71, so x=[6 + 24*0.71, 6 + 62*0.71] = [23.04, 50.02] -> UPM [115..250] (+-30 pad -> [85..280]).
    // Right component transformed x=[40 + 30*0.8, 40 + 180*0.8] = [64, 184] -> UPM [320..920] (+-30 pad -> [290..950]).
    let make_rect = |ch: char, x0: f64, y0: f64, x1: f64, y1: f64, prov: GlyphProvenance| {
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
        cleanup_outline(&raw, prov, MetricsPolicy::HanCentered1000, &CleanupConfig::default()).unwrap()
    };

    for prov_kind in ["generated", "brush_fallback"] {
        let assembled = reassemble_from_components('囑', &skel, &CleanupConfig::default(), |node| {
            let prov = if prov_kind == "generated" {
                GlyphProvenance::Generated {
                    model: "flowvecfont-ref-xl".into(),
                    refs: vec![node.resolved_name.clone()],
                    repair_round: 0,
                }
            } else {
                GlyphProvenance::BrushFallback
            };
            // Simulate HanCentered1000-shifted standalone left radical (centered around x=405..595)
            // vs full-width right component.
            if node.resolved_name == "u53e3-01" {
                Ok(make_rect('口', 405.0, 200.0, 595.0, 640.0, prov))
            } else {
                Ok(make_rect('屬', 150.0, 60.0, 850.0, 740.0, prov))
            }
        })
        .unwrap();

        assert_eq!(
            assembled.contour_count(),
            2,
            "{prov_kind}: narrow left radical must not inflate/shift onto right component (contours={})",
            assembled.contour_count()
        );
        let mut bbs: Vec<_> = assembled.contours().iter().map(|c| c.bbox().unwrap()).collect();
        bbs.sort_by(|a, b| a.min_x.total_cmp(&b.min_x));
        let (left_bb, right_bb) = (bbs[0], bbs[1]);
        assert!(
            left_bb.max_x <= right_bb.min_x + 5.0,
            "{prov_kind}: left radical ({left_bb:?}) overlaps right component ({right_bb:?})"
        );
        assert!(
            left_bb.min_x >= 60.0 && left_bb.max_x <= 300.0,
            "{prov_kind}: left radical x span out of true KAGE bounds: {left_bb:?}"
        );
    }
}
