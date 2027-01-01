use llmfont_core::{
    CubicContour, CubicSegment, FillRule, GlyphProvenance, GrayBitmap, Point, RawOutline,
    HAN_ADVANCE_WIDTH,
};
use llmfont_img::{NormalizedSampleImage, PreprocessDiagnostics};
use llmfont_vec::{
    vectorize_sample, vectorize_with_backend, GeometricConfig, VecError, VecResult,
    VectorizeConfig, VectorizeMode, VectorizerBackend,
};

fn empty_diagnostics(w: u32, h: u32, ink_ratio: f64) -> PreprocessDiagnostics {
    PreprocessDiagnostics {
        source_width: w,
        source_height: h,
        crop_bbox: (0, 0, w, h),
        deskew_angle_deg: 0.0,
        threshold: 128,
        polarity_inverted: false,
        red_seal_pixels_removed: 0,
        gridline_pixels_removed: 0,
        neighbor_components_removed: 0,
        ambiguous_components_retained: 0,
        detached_components_preserved: 0,
        border_clipping_fraction: 0.0,
        ink_ratio,
        source_sharpness: 1.0,
        source_contrast: 1.0,
        source_noise: 0.0,
        source_centering: 1.0,
        low_confidence: false,
        warnings: Vec::new(),
    }
}

fn build_sample(w: u32, h: u32, draw: impl Fn(u32, u32) -> u8) -> NormalizedSampleImage {
    let mut mask = GrayBitmap::new(w, h).unwrap();
    let mut gray = GrayBitmap::new(w, h).unwrap();
    let mut ink = 0usize;
    for y in 0..h {
        for x in 0..w {
            let g = draw(x, y);
            gray.set(x, y, g);
            if g >= 128 {
                mask.set(x, y, 255);
                ink += 1;
            }
        }
    }
    let ink_ratio = ink as f64 / (w as usize * h as usize) as f64;
    NormalizedSampleImage {
        width: w,
        height: h,
        mask,
        gray,
        diagnostics: empty_diagnostics(w, h, ink_ratio),
    }
}

#[test]
fn vectorizes_solid_rectangle_to_valid_canonical_glyph_with_corners_and_provenance() {
    let sample = build_sample(128, 128, |x, y| {
        if (24..104).contains(&x) && (36..92).contains(&y) {
            255
        } else {
            0
        }
    });
    let cfg = VectorizeConfig::default();
    let res = vectorize_sample(&sample, '一', "syn/rect-1", 0, &cfg).expect("rect should vectorize");

    assert_eq!(res.mode, VectorizeMode::Geometric);
    assert_eq!(res.glyph.codepoint(), '一');
    assert_eq!(res.glyph.advance_width(), HAN_ADVANCE_WIDTH);
    assert_eq!(
        res.glyph.provenance(),
        &GlyphProvenance::SampleGlyph {
            source_id: "syn/rect-1".into(),
            rank: 0,
        }
    );
    assert!(res.glyph.validate().is_ok());
    assert_eq!(res.metrics.outer_contour_count, 1);
    assert_eq!(res.metrics.hole_contour_count, 0);
    assert_eq!(res.metrics.self_intersections, 0);
    assert_eq!(res.metrics.missing_extrema, 0);
    assert!(res.metrics.detached_components_preserved);
    assert!(
        res.metrics.iou >= 0.95,
        "expected high IoU for rectangle, got {}",
        res.metrics.iou
    );
    assert!(
        res.metrics.segment_count <= 16,
        "expected compact corner-preserving contour, got {} segments",
        res.metrics.segment_count
    );

    // Blank sample fails cleanly with SourceUnusable.
    let blank = build_sample(64, 64, |_, _| 0);
    let err = vectorize_sample(&blank, '一', "syn/blank", 2, &cfg).unwrap_err();
    assert!(
        matches!(
            err,
            VecError::SourceUnusable {
                ref source_id,
                rank: 2,
                ..
            } if source_id == "syn/blank"
        ),
        "expected SourceUnusable, got {err:?}"
    );
}

#[test]
fn preserves_interior_counter_nested_island_and_border_touching_ink() {
    let cfg = VectorizeConfig::default();

    // Hollow square ('口'): 1 outer CW + 1 hole CCW.
    let kou = build_sample(160, 160, |x, y| {
        let outer = (28..132).contains(&x) && (28..132).contains(&y);
        let hole = (56..104).contains(&x) && (56..104).contains(&y);
        if outer && !hole { 255 } else { 0 }
    });
    let res_kou = vectorize_sample(&kou, '口', "syn/kou", 0, &cfg).expect("kou");
    assert_eq!(res_kou.metrics.outer_contour_count, 1);
    assert_eq!(res_kou.metrics.hole_contour_count, 1);
    assert_eq!(res_kou.metrics.self_intersections, 0);
    assert_eq!(res_kou.metrics.missing_extrema, 0);
    assert!(res_kou.metrics.iou >= 0.95, "kou IoU={}", res_kou.metrics.iou);

    // Concentric nesting (回-like + solid island): 2 CW + 1 CCW.
    let nested = build_sample(160, 160, |x, y| {
        let outer = (16..144).contains(&x) && (16..144).contains(&y);
        let hole = (40..120).contains(&x) && (40..120).contains(&y);
        let island = (64..96).contains(&x) && (64..96).contains(&y);
        if (outer && !hole) || island { 255 } else { 0 }
    });
    let res_nested = vectorize_sample(&nested, '回', "syn/nested", 0, &cfg).expect("nested");
    assert_eq!(res_nested.metrics.outer_contour_count, 2);
    assert_eq!(res_nested.metrics.hole_contour_count, 1);
    assert_eq!(res_nested.metrics.self_intersections, 0);
    assert!(res_nested.metrics.detached_components_preserved);
    assert!(
        res_nested.metrics.iou >= 0.95,
        "nested IoU={}",
        res_nested.metrics.iou
    );

    // Ink touching every edge of the image frame must still yield closed contours.
    let touching = build_sample(64, 64, |x, y| {
        if !(12..52).contains(&x) || !(12..52).contains(&y) { 255 } else { 0 }
    });
    let res_touch = vectorize_sample(&touching, '口', "syn/border", 0, &cfg).expect("border");
    assert_eq!(res_touch.metrics.outer_contour_count, 1);
    assert_eq!(res_touch.metrics.hole_contour_count, 1);
    assert!(res_touch.glyph.validate().is_ok());
    assert!(res_touch.metrics.iou >= 0.95, "border IoU={}", res_touch.metrics.iou);
}

#[test]
fn preserves_sharp_brush_tip_and_detached_dot() {
    let w = 256u32;
    let h = 256u32;
    let sample = build_sample(w, h, |x, y| {
        let xf = x as f64;
        let yf = y as f64;
        // Horizontal tapered brush stroke ending in a sharp needle tip at (228, 136).
        let in_stroke = if (36.0..=228.0).contains(&xf) {
            let t = (xf - 36.0) / (228.0 - 36.0);
            let half_h = 18.0 * (1.0 - t).powf(0.85);
            let center_y = 136.0;
            (yf - center_y).abs() <= half_h
        } else {
            false
        };
        // Detached circular calligraphy dot above the stroke.
        let in_dot = ((xf - 118.0).powi(2) + (yf - 66.0).powi(2)) <= 14.0_f64.powi(2);
        if in_stroke || in_dot { 255 } else { 0 }
    });

    let cfg = VectorizeConfig::default();
    let res = vectorize_sample(&sample, '永', "syn/tip-dot", 0, &cfg).expect("tip+dot");
    assert_eq!(res.metrics.input_components, 2);
    assert_eq!(res.metrics.outer_contour_count, 2);
    assert_eq!(res.metrics.hole_contour_count, 0);
    assert_eq!(res.metrics.self_intersections, 0);
    assert_eq!(res.metrics.missing_extrema, 0);
    assert!(res.metrics.detached_components_preserved);
    assert!(res.metrics.iou >= 0.94, "tip+dot IoU={}", res.metrics.iou);

    // Verify sharp brush tip apex wasn't rounded off or truncated.
    let expected_tip_x = 228.5 * 1000.0 / f64::from(w) + res.metrics.center_shift_x_upm;
    let max_x = res.glyph.bbox().unwrap().max_x;
    assert!(
        (max_x - expected_tip_x).abs() <= 12.0,
        "brush tip truncated: max_x={max_x:.2}, expected≈{expected_tip_x:.2}"
    );
}

#[test]
fn handles_diagonal_saddle_without_self_intersections() {
    // 2x2-block checkerboard diagonal kiss tests marching-squares saddle disambiguation.
    let sample = build_sample(64, 64, |x, y| {
        let a = (16..32).contains(&x) && (16..32).contains(&y);
        let b = (32..48).contains(&x) && (32..48).contains(&y);
        if a || b { 255 } else { 0 }
    });
    let res = vectorize_sample(&sample, '乂', "syn/saddle", 0, &VectorizeConfig::default())
        .expect("saddle");
    assert_eq!(res.metrics.self_intersections, 0);
    assert_eq!(res.metrics.missing_extrema, 0);
    assert!(res.glyph.validate().is_ok());
    assert!(res.metrics.iou >= 0.95, "saddle IoU={}", res.metrics.iou);
}

#[test]
fn fits_antialiased_circle_compactly_via_gray_subpixel() {
    let w = 160u32;
    let h = 160u32;
    let cx = 80.0f64;
    let cy = 80.0f64;
    let r = 52.0f64;
    let sample = build_sample(w, h, |x, y| {
        let d = ((x as f64 + 0.5 - cx).powi(2) + (y as f64 + 0.5 - cy).powi(2)).sqrt();
        let coverage = (r + 0.5 - d).clamp(0.0, 1.0);
        (coverage * 255.0).round() as u8
    });

    let cfg = VectorizeConfig {
        geometric: GeometricConfig {
            use_gray_subpixel: true,
            ..GeometricConfig::default()
        },
        ..VectorizeConfig::default()
    };
    let res = vectorize_sample(&sample, '〇', "syn/circle", 0, &cfg).expect("circle");
    assert_eq!(res.metrics.outer_contour_count, 1);
    assert_eq!(res.metrics.hole_contour_count, 0);
    assert_eq!(res.metrics.self_intersections, 0);
    assert_eq!(res.metrics.missing_extrema, 0);
    assert!(res.metrics.iou >= 0.98, "circle IoU={}", res.metrics.iou);
    assert!(
        res.metrics.segment_count <= 20,
        "expected compact smooth circle curves, got {} segments",
        res.metrics.segment_count
    );
}

struct StubStarVectorBackend;

impl VectorizerBackend for StubStarVectorBackend {
    fn mode(&self) -> VectorizeMode {
        VectorizeMode::StarVector
    }

    fn vectorize_raw(
        &self,
        _sample: &NormalizedSampleImage,
        codepoint: char,
    ) -> VecResult<RawOutline> {
        let p = [
            Point::new(200.0, 200.0),
            Point::new(800.0, 200.0),
            Point::new(800.0, 600.0),
            Point::new(200.0, 600.0),
        ];
        let contour = CubicContour::new(vec![
            CubicSegment::from_line(p[0], p[1]),
            CubicSegment::from_line(p[1], p[2]),
            CubicSegment::from_line(p[2], p[3]),
            CubicSegment::from_line(p[3], p[0]),
        ]);
        Ok(RawOutline::new(
            Some(codepoint),
            vec![contour],
            FillRule::NonZero,
            Some(HAN_ADVANCE_WIDTH),
        ))
    }
}

#[test]
fn unconfigured_modes_fail_explicitly_and_custom_backend_plugs_in() {
    let sample = build_sample(64, 64, |x, y| {
        if (12..52).contains(&x) && (20..44).contains(&y) {
            255
        } else {
            0
        }
    });

    for mode in [VectorizeMode::StarVector, VectorizeMode::Hybrid] {
        let cfg = VectorizeConfig {
            mode,
            ..VectorizeConfig::default()
        };
        let err = vectorize_sample(&sample, '一', "syn/mode", 0, &cfg).unwrap_err();
        assert!(
            matches!(err, VecError::BackendUnavailable { mode: m, .. } if m == mode),
            "expected BackendUnavailable({mode:?}), got {err:?}"
        );
    }

    let cfg = VectorizeConfig::default();
    let res = vectorize_with_backend(&sample, '口', "syn/stub", 1, &StubStarVectorBackend, &cfg)
        .expect("custom backend should plug through pathops");
    assert_eq!(res.mode, VectorizeMode::StarVector);
    assert_eq!(
        res.glyph.provenance(),
        &GlyphProvenance::SampleGlyph {
            source_id: "syn/stub".into(),
            rank: 1,
        }
    );
    assert_eq!(res.metrics.self_intersections, 0);
    assert_eq!(res.metrics.missing_extrema, 0);

    // Invalid config and empty source_id fail explicitly.
    let bad_cfg = VectorizeConfig {
        min_iou: 1.5,
        ..VectorizeConfig::default()
    };
    assert!(matches!(
        vectorize_sample(&sample, '一', "syn/bad", 0, &bad_cfg),
        Err(VecError::InvalidConfig(_))
    ));
    assert!(matches!(
        vectorize_sample(&sample, '一', "", 0, &cfg),
        Err(VecError::InvalidConfig(_))
    ));
}

#[test]
fn vectorize_gray_bitmap_traces_96x96_hollow_glyph_directly() {
    let mut bitmap = GrayBitmap::new(96, 96).unwrap();
    for y in 0..96u32 {
        for x in 0..96u32 {
            let outer = (16..80).contains(&x) && (16..80).contains(&y);
            let hole = (34..62).contains(&x) && (34..62).contains(&y);
            if outer && !hole {
                bitmap.set(x, y, 255);
            }
        }
    }

    let vectorizer = llmfont_vec::GeometricVectorizer::new(GeometricConfig::default());
    let outline = vectorizer
        .vectorize_gray_bitmap(&bitmap, '口')
        .expect("96x96 hollow bitmap should trace directly");
    assert_eq!(outline.codepoint, Some('口'));
    assert_eq!(outline.advance_width, Some(HAN_ADVANCE_WIDTH));
    assert_eq!(outline.contours.len(), 2);

    let mut cw = 0usize;
    let mut ccw = 0usize;
    for contour in &outline.contours {
        match contour.winding() {
            Some(llmfont_core::Winding::Clockwise) => cw += 1,
            Some(llmfont_core::Winding::CounterClockwise) => ccw += 1,
            None => panic!("contour winding should be defined"),
        }
    }
    assert_eq!(cw, 1);
    assert_eq!(ccw, 1);

    let opts = llmfont_core::RasterOptions {
        width: 96,
        height: 96,
        view_box: llmfont_core::BBox::new(
            0.0,
            llmfont_core::CANONICAL_DESCENDER,
            llmfont_core::CANONICAL_UPEM,
            llmfont_core::CANONICAL_ASCENDER,
        ),
        supersample: 4,
    };
    let rendered = llmfont_core::rasterize_outline(&outline, &opts).expect("rasterize outline");
    let iou = rendered.iou(&bitmap, 128).expect("compute IoU");
    assert!(iou >= 0.95, "expected direct trace IoU >= 0.95, got {iou}");

    let blank = GrayBitmap::new(96, 96).unwrap();
    assert!(matches!(
        vectorizer.vectorize_gray_bitmap(&blank, '口'),
        Err(VecError::SourceUnusable { .. })
    ));
}
