use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use llmfont_core::{
    CubicContour, CubicSegment, FillRule, GrayBitmap, Point, RawOutline, HAN_ADVANCE_WIDTH,
};
use llmfont_img::{NormalizedSampleImage, PreprocessDiagnostics, QualityScore, RankedSample};
use llmfont_vec::{
    FailureStage, HybridPolicyConfig, SampleExtractionOutcome, SampleGlyphExtractor,
    StarVectorProvider, VecError, VecResult, VectorizeConfig, VectorizeMode, VectorizerBackend,
};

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

fn ranked(source_id: &str, ch: char, sample: NormalizedSampleImage) -> Vec<RankedSample> {
    vec![RankedSample {
        source_id: source_id.into(),
        character: ch,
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
            ink_ratio: sample.diagnostics.ink_ratio,
            composite: 1.0,
        },
        normalized: sample,
    }]
}

fn hollow_square_outline(codepoint: char, w: u32, h: u32) -> RawOutline {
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
    RawOutline::new(
        Some(codepoint),
        vec![outer, hole],
        FillRule::NonZero,
        Some(HAN_ADVANCE_WIDTH),
    )
}

struct CountingStarVector {
    calls: Arc<AtomicUsize>,
}

impl VectorizerBackend for CountingStarVector {
    fn mode(&self) -> VectorizeMode {
        VectorizeMode::StarVector
    }

    fn vectorize_raw(
        &self,
        sample: &NormalizedSampleImage,
        codepoint: char,
    ) -> VecResult<RawOutline> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(hollow_square_outline(codepoint, sample.width, sample.height))
    }
}

fn clean_rect(low_confidence: bool) -> NormalizedSampleImage {
    make_sample(64, 64, low_confidence, |x, y| {
        if (16..48).contains(&x) && (16..48).contains(&y) {
            255
        } else {
            0
        }
    })
}

fn hollow_kou(low_confidence: bool) -> NormalizedSampleImage {
    make_sample(64, 64, low_confidence, |x, y| {
        let outer = (16..48).contains(&x) && (16..48).contains(&y);
        let hole = (26..38).contains(&x) && (26..38).contains(&y);
        if outer && !hole {
            255
        } else {
            0
        }
    })
}

#[test]
fn hybrid_mode_clearing_path_b_never_loads_starvector() {
    let factory_calls = Arc::new(AtomicUsize::new(0));
    let fc = factory_calls.clone();
    let cfg = VectorizeConfig {
        mode: VectorizeMode::Hybrid,
        ..VectorizeConfig::default()
    };
    let mut extractor = SampleGlyphExtractor::new(
        cfg,
        HybridPolicyConfig::default(),
        StarVectorProvider::LazyFactory(Box::new(move || {
            fc.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(CountingStarVector {
                calls: Arc::new(AtomicUsize::new(0)),
            }))
        })),
    )
    .expect("construct extractor");

    for (ch, id) in [('一', "syn/1"), ('口', "syn/2")] {
        let sample = if ch == '口' {
            hollow_kou(false)
        } else {
            clean_rect(false)
        };
        match extractor.extract(ch, &ranked(id, ch, sample)).expect("extract") {
            SampleExtractionOutcome::Accepted(acc) => {
                assert_eq!(acc.mode, VectorizeMode::Geometric);
                assert!(acc.metrics.iou >= 0.90);
            }
            other => panic!("expected Accepted Geometric, got {other:?}"),
        }
    }

    assert_eq!(extractor.starvector_load_count(), 0);
    assert!(!extractor.is_starvector_loaded());
    assert_eq!(factory_calls.load(Ordering::SeqCst), 0);
}

#[test]
fn hybrid_mode_loads_starvector_lazily_once_reuses_and_releases() {
    let factory_calls = Arc::new(AtomicUsize::new(0));
    let backend_calls = Arc::new(AtomicUsize::new(0));
    let fc = factory_calls.clone();
    let bc = backend_calls.clone();
    let cfg = VectorizeConfig {
        mode: VectorizeMode::Hybrid,
        ..VectorizeConfig::default()
    };
    let mut extractor = SampleGlyphExtractor::new(
        cfg,
        HybridPolicyConfig::default(),
        StarVectorProvider::LazyFactory(Box::new(move || {
            fc.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(CountingStarVector { calls: bc.clone() }))
        })),
    )
    .expect("construct extractor");

    // Clean sample clears Path B -> still 0 loads.
    extractor
        .extract('一', &ranked("syn/clean", '一', clean_rect(false)))
        .expect("clean extract");
    assert_eq!(extractor.starvector_load_count(), 0);
    assert!(!extractor.is_starvector_loaded());

    // First escalated sample loads Path A once.
    match extractor
        .extract('口', &ranked("syn/esc-1", '口', hollow_kou(true)))
        .expect("esc-1")
    {
        SampleExtractionOutcome::Accepted(_) => {}
        other => panic!("expected Accepted, got {other:?}"),
    }
    assert_eq!(extractor.starvector_load_count(), 1);
    assert_eq!(factory_calls.load(Ordering::SeqCst), 1);
    assert_eq!(backend_calls.load(Ordering::SeqCst), 1);
    assert!(extractor.is_starvector_loaded());

    // Second escalated sample reuses the loaded backend without reloading.
    extractor
        .extract('口', &ranked("syn/esc-2", '口', hollow_kou(true)))
        .expect("esc-2");
    assert_eq!(extractor.starvector_load_count(), 1);
    assert_eq!(factory_calls.load(Ordering::SeqCst), 1);
    assert_eq!(backend_calls.load(Ordering::SeqCst), 2);
    assert!(extractor.is_starvector_loaded());

    // release() drops the loaded backend; monotonic load count stays 1.
    extractor.release().expect("release");
    assert!(!extractor.is_starvector_loaded());
    assert_eq!(extractor.starvector_load_count(), 1);
}

#[test]
fn hybrid_mode_with_disabled_provider_errors_explicitly_on_escalation() {
    let cfg = VectorizeConfig {
        mode: VectorizeMode::Hybrid,
        ..VectorizeConfig::default()
    };
    let mut extractor = SampleGlyphExtractor::new(
        cfg,
        HybridPolicyConfig::default(),
        StarVectorProvider::Disabled,
    )
    .expect("construct extractor");

    // Clean sample still works with Path B only.
    assert!(matches!(
        extractor.extract('一', &ranked("syn/ok", '一', clean_rect(false))),
        Ok(SampleExtractionOutcome::Accepted(_))
    ));
    assert_eq!(extractor.starvector_load_count(), 0);

    // Escalation must propagate BackendUnavailable instead of Falling back to Missing.
    let err = extractor
        .extract('口', &ranked("syn/esc", '口', hollow_kou(true)))
        .unwrap_err();
    assert!(matches!(
        err,
        VecError::BackendUnavailable {
            mode: VectorizeMode::Hybrid,
            ..
        }
    ));
    assert_eq!(extractor.starvector_load_count(), 0);
}

#[test]
fn starvector_mode_skips_lazy_load_for_blank_sample_and_loads_once_for_usable_sample() {
    let backend_calls = Arc::new(AtomicUsize::new(0));
    let bc = backend_calls.clone();
    let cfg = VectorizeConfig {
        mode: VectorizeMode::StarVector,
        ..VectorizeConfig::default()
    };
    let mut extractor = SampleGlyphExtractor::new(
        cfg,
        HybridPolicyConfig::default(),
        StarVectorProvider::LazyFactory(Box::new(move || {
            Ok(Box::new(CountingStarVector { calls: bc.clone() }))
        })),
    )
    .expect("construct extractor");

    let blank = make_sample(64, 64, false, |_, _| 0);
    match extractor
        .extract('口', &ranked("syn/blank", '口', blank))
        .expect("blank outcome")
    {
        SampleExtractionOutcome::FallbackToMissing { failures, .. } => {
            assert_eq!(failures.len(), 1);
            assert_eq!(failures[0].stage, FailureStage::SourceUnusable);
        }
        other => panic!("expected FallbackToMissing, got {other:?}"),
    }
    assert_eq!(extractor.starvector_load_count(), 0);
    assert!(!extractor.is_starvector_loaded());

    match extractor
        .extract('口', &ranked("syn/kou", '口', hollow_kou(false)))
        .expect("kou outcome")
    {
        SampleExtractionOutcome::Accepted(acc) => {
            assert_eq!(acc.mode, VectorizeMode::StarVector);
        }
        other => panic!("expected Accepted StarVector, got {other:?}"),
    }
    assert_eq!(extractor.starvector_load_count(), 1);
    assert_eq!(backend_calls.load(Ordering::SeqCst), 1);
    assert!(extractor.is_starvector_loaded());

    extractor.release().expect("release");
    assert!(!extractor.is_starvector_loaded());
}
