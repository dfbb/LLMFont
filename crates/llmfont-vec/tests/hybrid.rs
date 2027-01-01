use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use llmfont_core::{CubicContour, CubicSegment, FillRule, GrayBitmap, Point, RawOutline, HAN_ADVANCE_WIDTH};
use llmfont_img::{NormalizedSampleImage, PreprocessDiagnostics, QualityScore, RankedSample};
use llmfont_vec::{
    extract_sample_glyph_hybrid, vectorize_hybrid, FailureStage, GeometricVectorizer,
    HybridPolicyConfig, SampleExtractionOutcome, VecError, VecResult, VectorizeConfig,
    VectorizeMode, VectorizerBackend,
};

fn rect_px_outline(codepoint: char, x0: f64, y0: f64, x1: f64, y1: f64, w: u32, h: u32) -> RawOutline {
    let mx = |x: f64| x * 1000.0 / w as f64;
    let my = |y: f64| 880.0 - y * 1000.0 / h as f64;
    let p = [
        Point::new(mx(x0), my(y0)),
        Point::new(mx(x1), my(y0)),
        Point::new(mx(x1), my(y1)),
        Point::new(mx(x0), my(y1)),
    ];
    let c = CubicContour::new(vec![
        CubicSegment::from_line(p[0], p[1]),
        CubicSegment::from_line(p[1], p[2]),
        CubicSegment::from_line(p[2], p[3]),
        CubicSegment::from_line(p[3], p[0]),
    ]);
    RawOutline::new(Some(codepoint), vec![c], FillRule::NonZero, Some(HAN_ADVANCE_WIDTH))
}

fn rect_with_hole_outline(codepoint: char, w: u32, h: u32) -> RawOutline {
    let mx = |x: f64| x * 1000.0 / w as f64;
    let my = |y: f64| 880.0 - y * 1000.0 / h as f64;
    let outer = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(mx(16.0), my(16.0)), Point::new(mx(48.0), my(16.0))),
        CubicSegment::from_line(Point::new(mx(48.0), my(16.0)), Point::new(mx(48.0), my(48.0))),
        CubicSegment::from_line(Point::new(mx(48.0), my(48.0)), Point::new(mx(16.0), my(48.0))),
        CubicSegment::from_line(Point::new(mx(16.0), my(48.0)), Point::new(mx(16.0), my(16.0))),
    ]);
    let hole = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(mx(26.0), my(26.0)), Point::new(mx(26.0), my(38.0))),
        CubicSegment::from_line(Point::new(mx(26.0), my(38.0)), Point::new(mx(38.0), my(38.0))),
        CubicSegment::from_line(Point::new(mx(38.0), my(38.0)), Point::new(mx(38.0), my(26.0))),
        CubicSegment::from_line(Point::new(mx(38.0), my(26.0)), Point::new(mx(26.0), my(26.0))),
    ]);
    RawOutline::new(Some(codepoint), vec![outer, hole], FillRule::NonZero, Some(HAN_ADVANCE_WIDTH))
}

fn make_sample(w: u32, h: u32, low_confidence: bool, draw: impl Fn(u32, u32) -> u8) -> NormalizedSampleImage {
    let mut mask = GrayBitmap::new(w, h).unwrap();
    let mut gray = GrayBitmap::new(w, h).unwrap();
    let mut ink = 0usize;
    for y in 0..h {
        for x in 0..w {
            let v = draw(x, y);
            gray.set(x, y, v);
            if v >= 128 {
                mask.set(x, y, 255);
                ink += 1;
            }
        }
    }
    NormalizedSampleImage {
        width: w,
        height: h,
        mask,
        gray,
        diagnostics: PreprocessDiagnostics {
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
            ink_ratio: ink as f64 / (w * h) as f64,
            source_sharpness: 1.0,
            source_contrast: 1.0,
            source_noise: 0.0,
            source_centering: 1.0,
            low_confidence,
            warnings: Vec::new(),
        },
    }
}

struct CountingBackend {
    mode: VectorizeMode,
    calls: Arc<AtomicUsize>,
    behavior: fn(char, u32, u32) -> VecResult<RawOutline>,
}

impl VectorizerBackend for CountingBackend {
    fn mode(&self) -> VectorizeMode {
        self.mode
    }
    fn vectorize_raw(&self, sample: &NormalizedSampleImage, codepoint: char) -> VecResult<RawOutline> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        (self.behavior)(codepoint, sample.width, sample.height)
    }
}

#[test]
fn hybrid_skips_starvector_when_geometric_is_confident_and_high_iou() {
    let sample = make_sample(64, 64, false, |x, y| {
        if (16..48).contains(&x) && (16..48).contains(&y) { 255 } else { 0 }
    });
    let sv_calls = Arc::new(AtomicUsize::new(0));
    let sv = CountingBackend {
        mode: VectorizeMode::StarVector,
        calls: sv_calls.clone(),
        behavior: |ch, w, h| Ok(rect_px_outline(ch, 16.0, 16.0, 48.0, 48.0, w, h)),
    };
    let (res, dec) = vectorize_hybrid(
        &sample,
        '口',
        "syn/clean",
        0,
        &GeometricVectorizer::default(),
        &sv,
        &VectorizeConfig::default(),
        &HybridPolicyConfig::default(),
    )
    .expect("hybrid should accept geometric");
    assert_eq!(res.mode, VectorizeMode::Geometric);
    assert!(!dec.escalated);
    assert_eq!(dec.winner, Some(VectorizeMode::Geometric));
    assert_eq!(sv_calls.load(Ordering::SeqCst), 0);
}

#[test]
fn hybrid_default_escalation_min_iou_is_0_78() {
    assert_eq!(HybridPolicyConfig::default().escalation_min_iou, 0.78);
}

#[test]
fn hybrid_escalates_on_low_confidence_or_lost_counter_and_prefers_topology_over_raw_iou() {
    // Hollow square sample ('口'): 1 outer + 1 hole.
    let kou = make_sample(64, 64, true, |x, y| {
        let outer = (16..48).contains(&x) && (16..48).contains(&y);
        let hole = (26..38).contains(&x) && (26..38).contains(&y);
        if outer && !hole { 255 } else { 0 }
    });

    // Geometric drops the hole (solid slightly wider rect); StarVector keeps the hole!
    let geo_calls = Arc::new(AtomicUsize::new(0));
    let sv_calls = Arc::new(AtomicUsize::new(0));
    let geo = CountingBackend {
        mode: VectorizeMode::Geometric,
        calls: geo_calls,
        behavior: |ch, w, h| Ok(rect_px_outline(ch, 16.0, 16.0, 48.0, 48.0, w, h)),
    };
    let sv = CountingBackend {
        mode: VectorizeMode::StarVector,
        calls: sv_calls.clone(),
        behavior: |ch, w, h| Ok(rect_with_hole_outline(ch, w, h)),
    };

    let (res, dec) = vectorize_hybrid(
        &kou,
        '口',
        "syn/kou-lowconf",
        0,
        &geo,
        &sv,
        &VectorizeConfig::default(),
        &HybridPolicyConfig::default(),
    )
    .expect("hybrid should escalate and pick counter-preserving StarVector");
    assert!(dec.escalated);
    assert_eq!(sv_calls.load(Ordering::SeqCst), 1);
    assert_eq!(res.mode, VectorizeMode::StarVector);
    assert!(res.metrics.counters_preserved);
    assert_eq!(res.metrics.hole_contour_count, 1);

    // Invalid geometric candidate + valid StarVector -> StarVector wins.
    let geo_fail = CountingBackend {
        mode: VectorizeMode::Geometric,
        calls: Arc::new(AtomicUsize::new(0)),
        behavior: |_, _, _| {
            Err(VecError::VectorizationFailed {
                source_id: String::new(),
                rank: 0,
                reason: "bad contour".into(),
            })
        },
    };
    let (res2, dec2) = vectorize_hybrid(
        &kou,
        '口',
        "syn/geo-fail",
        0,
        &geo_fail,
        &sv,
        &VectorizeConfig::default(),
        &HybridPolicyConfig::default(),
    )
    .expect("valid StarVector rescues failed geometric");
    assert!(dec2.escalated);
    assert!(!dec2.geometric.valid);
    assert_eq!(res2.mode, VectorizeMode::StarVector);
}

#[test]
fn hybrid_advances_to_next_ranked_sample_only_when_both_paths_fail() {
    let blank = make_sample(64, 64, false, |_, _| 0);
    let good = make_sample(64, 64, false, |x, y| {
        if (16..48).contains(&x) && (16..48).contains(&y) { 255 } else { 0 }
    });
    let both_bad_sv = CountingBackend {
        mode: VectorizeMode::StarVector,
        calls: Arc::new(AtomicUsize::new(0)),
        behavior: |_, _, _| {
            Err(VecError::VectorizationFailed {
                source_id: String::new(),
                rank: 0,
                reason: "truncated svg".into(),
            })
        },
    };
    let ranked = vec![
        RankedSample {
            source_id: "bad-0".into(),
            character: '一',
            path: None,
            rank: 0,
            pinned_primary: true,
            score: QualityScore {
                sharpness: 1.0,
                completeness: 1.0,
                centering: 1.0,
                stroke_clarity: 1.0,
                noise_level: 1.0,
                border_clipping_penalty: 0.0,
                ink_ratio: 0.0,
                composite: 1.0,
            },
            normalized: blank,
        },
        RankedSample {
            source_id: "good-1".into(),
            character: '一',
            path: None,
            rank: 1,
            pinned_primary: false,
            score: QualityScore {
                sharpness: 0.8,
                completeness: 0.8,
                centering: 0.8,
                stroke_clarity: 0.8,
                noise_level: 0.8,
                border_clipping_penalty: 0.0,
                ink_ratio: 0.25,
                composite: 0.8,
            },
            normalized: good,
        },
    ];

    match extract_sample_glyph_hybrid(
        '一',
        &ranked,
        &GeometricVectorizer::default(),
        &both_bad_sv,
        &VectorizeConfig::default(),
        &HybridPolicyConfig::default(),
    )
    .expect("hybrid extraction falls back to rank 1")
    {
        SampleExtractionOutcome::Accepted(acc) => {
            assert_eq!(acc.source_id, "good-1");
            assert_eq!(acc.rank, 1);
            assert_eq!(acc.prior_failures.len(), 1);
            assert_eq!(acc.prior_failures[0].source_id, "bad-0");
            assert_eq!(acc.prior_failures[0].stage, FailureStage::SourceUnusable);
        }
        other => panic!("expected Accepted, got {other:?}"),
    }
}

#[test]
fn hybrid_does_not_evict_only_candidate_meeting_min_iou() {
    // Hollow square ('口'): outer [16..48), hole [26..38).
    let kou = make_sample(64, 64, false, |x, y| {
        let outer = (16..48).contains(&x) && (16..48).contains(&y);
        let hole = (26..38).contains(&x) && (26..38).contains(&y);
        if outer && !hole { 255 } else { 0 }
    });

    // Geometric preserves the hole (better topology) but is shifted so IoU < 0.70.
    let geo = CountingBackend {
        mode: VectorizeMode::Geometric,
        calls: Arc::new(AtomicUsize::new(0)),
        behavior: |ch, w, h| {
            let mx = |x: f64| x * 1000.0 / w as f64;
            let my = |y: f64| 880.0 - y * 1000.0 / h as f64;
            let outer = CubicContour::new(vec![
                CubicSegment::from_line(Point::new(mx(6.0), my(16.0)), Point::new(mx(38.0), my(16.0))),
                CubicSegment::from_line(Point::new(mx(38.0), my(16.0)), Point::new(mx(38.0), my(48.0))),
                CubicSegment::from_line(Point::new(mx(38.0), my(48.0)), Point::new(mx(6.0), my(48.0))),
                CubicSegment::from_line(Point::new(mx(6.0), my(48.0)), Point::new(mx(6.0), my(16.0))),
            ]);
            let hole = CubicContour::new(vec![
                CubicSegment::from_line(Point::new(mx(16.0), my(26.0)), Point::new(mx(16.0), my(38.0))),
                CubicSegment::from_line(Point::new(mx(16.0), my(38.0)), Point::new(mx(28.0), my(38.0))),
                CubicSegment::from_line(Point::new(mx(28.0), my(38.0)), Point::new(mx(28.0), my(26.0))),
                CubicSegment::from_line(Point::new(mx(28.0), my(26.0)), Point::new(mx(16.0), my(26.0))),
            ]);
            Ok(RawOutline::new(Some(ch), vec![outer, hole], FillRule::NonZero, Some(HAN_ADVANCE_WIDTH)))
        },
    };
    // StarVector drops the hole (worse topology) but aligns accurately so IoU >= 0.70.
    let sv = CountingBackend {
        mode: VectorizeMode::StarVector,
        calls: Arc::new(AtomicUsize::new(0)),
        behavior: |ch, w, h| Ok(rect_px_outline(ch, 16.0, 16.0, 48.0, 48.0, w, h)),
    };

    let cfg = VectorizeConfig {
        min_iou: 0.70,
        ..VectorizeConfig::default()
    };
    let (res, dec) = vectorize_hybrid(
        &kou,
        '口',
        "syn/kou-iou-rescue",
        0,
        &geo,
        &sv,
        &cfg,
        &HybridPolicyConfig::default(),
    )
    .expect("hybrid should select StarVector meeting min_iou");
    assert!(dec.escalated);
    assert!(!dec.geometric.valid);
    assert_eq!(res.mode, VectorizeMode::StarVector);
    assert!(res.metrics.iou >= cfg.min_iou);

    // Also verify escalation happens when policy.escalation_min_iou < config.min_iou.
    let low_policy = HybridPolicyConfig {
        escalation_min_iou: 0.30,
        escalate_on_missing_components: false,
        escalate_on_missing_counters: false,
        escalate_on_low_confidence: false,
        ..HybridPolicyConfig::default()
    };
    let (res_low, dec_low) = vectorize_hybrid(
        &kou,
        '口',
        "syn/kou-low-policy",
        0,
        &geo,
        &sv,
        &cfg,
        &low_policy,
    )
    .expect("hybrid must still escalate when geometric is below config.min_iou");
    assert!(dec_low.escalated);
    assert_eq!(res_low.mode, VectorizeMode::StarVector);

    let ranked = vec![RankedSample {
        source_id: "kou-0".into(),
        character: '口',
        path: None,
        rank: 0,
        pinned_primary: true,
        score: QualityScore {
            sharpness: 1.0,
            completeness: 1.0,
            centering: 1.0,
            stroke_clarity: 1.0,
            noise_level: 1.0,
            border_clipping_penalty: 0.0,
            ink_ratio: 0.25,
            composite: 1.0,
        },
        normalized: kou,
    }];
    match extract_sample_glyph_hybrid('口', &ranked, &geo, &sv, &cfg, &HybridPolicyConfig::default())
        .expect("extract_sample_glyph_hybrid should succeed")
    {
        SampleExtractionOutcome::Accepted(acc) => {
            assert_eq!(acc.mode, VectorizeMode::StarVector);
            assert!(acc.metrics.iou >= cfg.min_iou);
        }
        other => panic!("expected Accepted StarVector, got {other:?}"),
    }
}
