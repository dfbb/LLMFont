use llmfont_core::{CubicContour, CubicSegment, FillRule, Point, RawOutline, HAN_ADVANCE_WIDTH};
use llmfont_gen::{
    compress_outline_for_vae, decode_fvf_tokens, encode_outline, CodecConfig, CompressionConfig,
    CompressionOutcome, ElementType, GenerationFailureKind, Stage1Telemetry,
};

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

#[test]
fn codec_round_trips_lines_cubics_nested_holes_and_detached_strokes() {
    // 1) ElementType ordinals match model.ckpt (PAD == 0, END == 6).
    assert_eq!(ElementType::Pad as i32, 0);
    assert_eq!(ElementType::MoveTo as i32, 1);
    assert_eq!(ElementType::LineTo as i32, 2);
    assert_eq!(ElementType::QuadTo as i32, 3);
    assert_eq!(ElementType::CurveTo as i32, 4);
    assert_eq!(ElementType::Close as i32, 5);
    assert_eq!(ElementType::End as i32, 6);

    // 2) Square with nested counter (hole) + detached curved stroke.
    let outer = rect_contour(100.0, 0.0, 700.0, 700.0, true);
    let hole = rect_contour(250.0, 150.0, 550.0, 550.0, false);
    let detached = CubicContour::new(vec![
        CubicSegment::new(
            Point::new(780.0, 100.0),
            Point::new(820.0, 300.0),
            Point::new(880.0, 300.0),
            Point::new(920.0, 100.0),
        ),
        CubicSegment::from_line(Point::new(920.0, 100.0), Point::new(780.0, 100.0)),
    ]);

    let outline = RawOutline::new(
        Some('回'),
        vec![detached, hole, outer], // intentionally scrambled order
        FillRule::NonZero,
        Some(HAN_ADVANCE_WIDTH),
    );
    let cfg = CodecConfig::default();
    let encoded = encode_outline(&outline, &cfg).expect("encode outline");
    assert!(!encoded.overflowed);
    assert_eq!(encoded.types.last().copied(), Some(ElementType::End as i32));
    // First contour after NormalizeSubpathOrder starts at lowest-leftmost point (100, 0) in em units (0.1, 0.0).
    assert_eq!(encoded.types[0], ElementType::MoveTo as i32);
    assert!((encoded.coords[4] - 0.1).abs() < 1e-5);
    assert!((encoded.coords[5] - 0.0).abs() < 1e-5);

    let decoded = decode_fvf_tokens(&encoded.types, &encoded.coords, cfg.upem, Some('回'))
        .expect("decode outline");
    assert_eq!(decoded.contours.len(), 3);

    // Raster IoU between original and decoded outline must be ~1.0.
    let opts = llmfont_core::RasterOptions::new(256, 256);
    let bm_src = llmfont_core::rasterize_outline(&outline, &opts).unwrap();
    let bm_dec = llmfont_core::rasterize_outline(&decoded, &opts).unwrap();
    let iou = bm_src.iou(&bm_dec, 128).unwrap();
    assert!(iou > 0.995, "iou={iou}");
}

#[test]
fn decoder_rejects_missing_end_unclosed_subpath_and_illegal_commands() {
    let mut telemetry = Stage1Telemetry::default();

    // Missing END
    let types = [
        ElementType::MoveTo as i32,
        ElementType::LineTo as i32,
        ElementType::Close as i32,
    ];
    let coords = [
        0.0, 0.0, 0.0, 0.0, 0.1, 0.1,
        0.0, 0.0, 0.0, 0.0, 0.5, 0.5,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let err = decode_fvf_tokens(&types, &coords, 1000.0, Some('一')).unwrap_err();
    assert_eq!(err.kind, GenerationFailureKind::MissingEnd);
    telemetry.record_generation_failure(err.kind);

    // Unclosed subpath at END
    let types = [
        ElementType::MoveTo as i32,
        ElementType::LineTo as i32,
        ElementType::End as i32,
    ];
    let err = decode_fvf_tokens(&types, &coords, 1000.0, Some('一')).unwrap_err();
    assert_eq!(err.kind, GenerationFailureKind::UnclosedSubpath);
    telemetry.record_generation_failure(err.kind);

    // Illegal command ID
    let types = [ElementType::MoveTo as i32, 99, ElementType::End as i32];
    let err = decode_fvf_tokens(&types, &coords, 1000.0, Some('一')).unwrap_err();
    assert_eq!(err.kind, GenerationFailureKind::IllegalCommand);
    telemetry.record_generation_failure(err.kind);

    telemetry.record_generation_ok();
    assert_eq!(telemetry.generated_total, 4);
    assert!((telemetry.generation_failure_rate() - 0.75).abs() < 1e-9);
}

fn oversampled_ring(outer_r: f64, inner_r: f64, n_segs: usize) -> RawOutline {
    let make_circle = |r: f64, cw: bool| -> CubicContour {
        let mut segs = Vec::with_capacity(n_segs);
        for i in 0..n_segs {
            let a0 = (i as f64 / n_segs as f64) * std::f64::consts::TAU;
            let a1 = ((i + 1) as f64 / n_segs as f64) * std::f64::consts::TAU;
            let (t0, t1) = if cw { (-a0, -a1) } else { (a0, a1) };
            let dt = t1 - t0;
            let k = (4.0 / 3.0) * (dt / 4.0).tan();
            let p0 = Point::new(500.0 + r * t0.cos(), 380.0 + r * t0.sin());
            let p3 = Point::new(500.0 + r * t1.cos(), 380.0 + r * t1.sin());
            let p1 = Point::new(p0.x - k * r * t0.sin(), p0.y + k * r * t0.cos());
            let p2 = Point::new(p3.x + k * r * t1.sin(), p3.y - k * r * t1.cos());
            segs.push(CubicSegment::new(p0, p1, p2, p3));
        }
        CubicContour::new(segs)
    };
    RawOutline::new(
        Some('回'),
        vec![make_circle(outer_r, true), make_circle(inner_r, false)],
        FillRule::NonZero,
        Some(HAN_ADVANCE_WIDTH),
    )
}

#[test]
fn compression_reduces_oversampled_ring_while_preserving_hole_and_error_bound() {
    // 2 * 140 = 280 curve segments -> > 284 tokens (overflows 256).
    let outline = oversampled_ring(360.0, 200.0, 140);
    let codec_cfg = CodecConfig::default();
    let comp_cfg = CompressionConfig {
        max_token_len: 256,
        max_geometric_error: 2.0,
        corner_angle_rad: 0.45,
        ..CompressionConfig::default()
    };

    let outcome = compress_outline_for_vae(&outline, &codec_cfg, &comp_cfg).expect("compress");
    match outcome {
        CompressionOutcome::Compressed {
            outline: compressed,
            raw_tokens,
            compressed_tokens,
            max_error,
            merged_segments,
        } => {
            assert!(raw_tokens > 256, "raw_tokens={raw_tokens}");
            assert!(compressed_tokens <= 256, "compressed_tokens={compressed_tokens}");
            assert!(max_error <= comp_cfg.max_geometric_error, "max_error={max_error}");
            assert!(merged_segments > 0);
            assert_eq!(compressed.contours.len(), 2, "hole must be preserved");
            assert!(compressed.contours.iter().all(|c| c.is_closed(1e-3)));
            let opts = llmfont_core::RasterOptions::new(256, 256);
            let iou = llmfont_core::rasterize_outline(&outline, &opts)
                .unwrap()
                .iou(&llmfont_core::rasterize_outline(&compressed, &opts).unwrap(), 128)
                .unwrap();
            assert!(iou > 0.99, "iou={iou}");
        }
        other => panic!("expected Compressed, got {other:?}"),
    }
}

#[test]
fn compression_preserves_sharp_corners_and_refuses_silent_truncation() {
    // Sharp zig-zag tooth ring whose corners all exceed corner_angle_rad cannot be merged cleanly.
    let mut segs = Vec::new();
    let n_teeth = 150usize; // 300 straight edges -> 302 tokens > 256
    for i in 0..n_teeth {
        let a0 = (i as f64 / n_teeth as f64) * std::f64::consts::TAU;
        let a1 = ((i as f64 + 0.5) / n_teeth as f64) * std::f64::consts::TAU;
        let a2 = ((i + 1) as f64 / n_teeth as f64) * std::f64::consts::TAU;
        let p0 = Point::new(500.0 + 350.0 * a0.cos(), 380.0 + 350.0 * a0.sin());
        let p1 = Point::new(500.0 + 220.0 * a1.cos(), 380.0 + 220.0 * a1.sin());
        let p2 = Point::new(500.0 + 350.0 * a2.cos(), 380.0 + 350.0 * a2.sin());
        segs.push(CubicSegment::from_line(p0, p1));
        segs.push(CubicSegment::from_line(p1, p2));
    }
    let spiky = RawOutline::new(
        Some('歯'),
        vec![CubicContour::new(segs)],
        FillRule::NonZero,
        Some(HAN_ADVANCE_WIDTH),
    );
    let codec_cfg = CodecConfig::default();
    let comp_cfg = CompressionConfig {
        max_token_len: 256,
        max_geometric_error: 0.5,
        corner_angle_rad: 0.35,
        ..CompressionConfig::default()
    };

    let outcome = compress_outline_for_vae(&spiky, &codec_cfg, &comp_cfg).expect("compress spiky");
    match outcome {
        CompressionOutcome::NeedsExtendedVaeOrFallback {
            raw_tokens,
            best_tokens,
            ..
        } => {
            assert!(raw_tokens > 256);
            assert!(best_tokens > 256);
        }
        other => panic!("must NOT silently truncate spiky corners, got {other:?}"),
    }

    // Verify all 3 telemetry classes remain distinct.
    let mut t = Stage1Telemetry::new(256);
    t.record_raw_input(302);
    t.record_compressed_input(302);
    t.record_style_ref(270);
    t.record_content_ref(180);
    t.record_generation_failure(GenerationFailureKind::UnclosedSubpath);
    assert_eq!(t.raw_input.overflowed, 1);
    assert_eq!(t.compressed_input.overflowed, 1);
    assert_eq!(t.style_refs.overflowed, 1);
    assert_eq!(t.content_refs.overflowed, 0);
    assert_eq!(t.generation_failure_count(), 1);
}

#[test]
fn compression_rejects_merge_that_crosses_nearby_hole_contour() {
    // Outer ring with very tight gap to inner ring: aggressive max_geometric_error lets a
    // single-contour valid merge swing inward and cross the hole contour.
    let outline = oversampled_ring(300.0, 294.0, 140);
    let codec_cfg = CodecConfig::default();
    let comp_cfg = CompressionConfig {
        max_token_len: 120,
        max_geometric_error: 30.0,
        corner_angle_rad: 0.45,
        ..CompressionConfig::default()
    };

    let outcome = compress_outline_for_vae(&outline, &codec_cfg, &comp_cfg).expect("compress ring");
    if let CompressionOutcome::Compressed { outline: comp, .. } = outcome {
        assert_eq!(comp.contours.len(), 2, "must preserve outer + inner hole");
        let hits = llmfont_pathops::find_self_intersections(&comp.contours);
        assert!(
            hits.is_empty(),
            "compressed outline introduced {} cross-contour intersections: {:?}",
            hits.len(),
            hits
        );
    }
}
