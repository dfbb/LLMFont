use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, GlyphProvenance, GrayBitmap, Point, RawOutline,
    HAN_ADVANCE_WIDTH,
};
use llmfont_img::{NormalizedSampleImage, PreprocessDiagnostics, QualityScore, RankedSample};
use llmfont_pathops::{CleanupConfig, MetricsPolicy};
use llmfont_vec::{
    extract_sample_glyph, extract_sample_glyph_with_backend, extract_sample_glyphs,
    revalidate_confirmed_sample_glyph, FailureStage, SampleExtractionOutcome, VecError, VecResult,
    VectorizeConfig, VectorizeMode, VectorizerBackend,
};
use std::collections::BTreeMap;

fn diagnostics(w: u32, h: u32, ink_ratio: f64) -> PreprocessDiagnostics {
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

fn ranked_sample(
    source_id: &str,
    character: char,
    rank: usize,
    pinned_primary: bool,
    composite: f64,
    normalized: NormalizedSampleImage,
) -> RankedSample {
    RankedSample {
        source_id: source_id.into(),
        character,
        path: None,
        rank,
        pinned_primary,
        score: QualityScore {
            sharpness: composite,
            completeness: composite,
            centering: composite,
            stroke_clarity: composite,
            noise_level: composite,
            border_clipping_penalty: 0.0,
            ink_ratio: normalized.diagnostics.ink_ratio,
            composite,
        },
        normalized,
    }
}

fn rect_sample(w: u32, h: u32) -> NormalizedSampleImage {
    let mut mask = GrayBitmap::new(w, h).unwrap();
    let mut gray = GrayBitmap::new(w, h).unwrap();
    let mut ink = 0usize;
    for y in (h / 4)..(3 * h / 4) {
        for x in (w / 5)..(4 * w / 5) {
            mask.set(x, y, 255);
            gray.set(x, y, 255);
            ink += 1;
        }
    }
    NormalizedSampleImage {
        width: w,
        height: h,
        mask,
        gray,
        diagnostics: diagnostics(w, h, ink as f64 / (w * h) as f64),
    }
}

fn blank_sample(w: u32, h: u32) -> NormalizedSampleImage {
    NormalizedSampleImage {
        width: w,
        height: h,
        mask: GrayBitmap::new(w, h).unwrap(),
        gray: GrayBitmap::new(w, h).unwrap(),
        diagnostics: diagnostics(w, h, 0.0),
    }
}

struct FailingBackend {
    mode: VectorizeMode,
    kind: &'static str,
}

impl VectorizerBackend for FailingBackend {
    fn mode(&self) -> VectorizeMode {
        self.mode
    }

    fn vectorize_raw(
        &self,
        _sample: &NormalizedSampleImage,
        _codepoint: char,
    ) -> VecResult<RawOutline> {
        match self.kind {
            "unavailable" => Err(VecError::BackendUnavailable {
                mode: self.mode,
                detail: "weights missing".into(),
            }),
            "low_iou" => {
                // Tiny valid square in corner produces valid glyph but very low IoU against rect_sample.
                let contour = CubicContour::new(vec![
                    CubicSegment::from_line(Point::new(10.0, 10.0), Point::new(40.0, 10.0)),
                    CubicSegment::from_line(Point::new(40.0, 10.0), Point::new(40.0, 40.0)),
                    CubicSegment::from_line(Point::new(40.0, 40.0), Point::new(10.0, 40.0)),
                    CubicSegment::from_line(Point::new(10.0, 40.0), Point::new(10.0, 10.0)),
                ]);
                Ok(RawOutline::new(
                    Some('口'),
                    vec![contour],
                    llmfont_core::FillRule::NonZero,
                    Some(HAN_ADVANCE_WIDTH),
                ))
            }
            _ => Err(VecError::VectorizationFailed {
                source_id: String::new(),
                rank: 0,
                reason: "tracing failed".into(),
            }),
        }
    }
}

#[test]
fn respects_pinned_primary_and_falls_back_only_when_source_fails() {
    let cfg = VectorizeConfig::default();

    // Pinned primary succeeds -> accepted even with lower score.
    let cands_ok = vec![
        ranked_sample("auto-high", '一', 1, false, 0.95, rect_sample(64, 64)),
        ranked_sample("pinned-low", '一', 0, true, 0.40, rect_sample(64, 64)),
    ];
    match extract_sample_glyph('一', &cands_ok, &cfg).unwrap() {
        SampleExtractionOutcome::Accepted(accepted) => {
            assert_eq!(accepted.source_id, "pinned-low");
            assert_eq!(accepted.rank, 0);
            assert!(accepted.prior_failures.is_empty());
            assert_eq!(
                accepted.glyph.provenance(),
                &GlyphProvenance::SampleGlyph {
                    source_id: "pinned-low".into(),
                    rank: 0,
                }
            );
        }
        other => panic!("expected Accepted, got {other:?}"),
    }

    // Rank 0 blank (unusable) -> falls through to rank 1 and records failure reason.
    let cands_fb = vec![
        ranked_sample("pinned-blank", '一', 0, true, 0.99, blank_sample(64, 64)),
        ranked_sample("fallback-good", '一', 1, false, 0.70, rect_sample(64, 64)),
    ];
    match extract_sample_glyph('一', &cands_fb, &cfg).unwrap() {
        SampleExtractionOutcome::Accepted(accepted) => {
            assert_eq!(accepted.source_id, "fallback-good");
            assert_eq!(accepted.rank, 1);
            assert_eq!(accepted.prior_failures.len(), 1);
            assert_eq!(accepted.prior_failures[0].source_id, "pinned-blank");
            assert_eq!(accepted.prior_failures[0].rank, 0);
            assert_eq!(accepted.prior_failures[0].stage, FailureStage::SourceUnusable);
        }
        other => panic!("expected Accepted, got {other:?}"),
    }
}

#[test]
fn reports_fallback_to_missing_when_all_sources_fail_and_separates_system_errors() {
    let cfg = VectorizeConfig::default();

    // All samples fail -> explicit FallbackToMissing with recorded per-sample causes.
    let all_bad = vec![
        ranked_sample("s0", '一', 0, false, 0.9, blank_sample(64, 64)),
        ranked_sample("s1", '一', 1, false, 0.5, blank_sample(64, 64)),
    ];
    match extract_sample_glyph('一', &all_bad, &cfg).unwrap() {
        SampleExtractionOutcome::FallbackToMissing { codepoint, failures } => {
            assert_eq!(codepoint, '一');
            assert_eq!(failures.len(), 2);
            assert_eq!(failures[0].source_id, "s0");
            assert_eq!(failures[1].source_id, "s1");
            assert!(failures.iter().all(|f| f.stage == FailureStage::SourceUnusable));
        }
        other => panic!("expected FallbackToMissing, got {other:?}"),
    }

    // Low IoU candidate fails QualityCheck and falls back to Missing when no better sample exists.
    let valid_input = vec![ranked_sample("s0", '口', 0, false, 0.9, rect_sample(64, 64))];
    let low_iou_backend = FailingBackend {
        mode: VectorizeMode::Geometric,
        kind: "low_iou",
    };
    match extract_sample_glyph_with_backend('口', &valid_input, &low_iou_backend, &cfg).unwrap() {
        SampleExtractionOutcome::FallbackToMissing { failures, .. } => {
            assert_eq!(failures.len(), 1);
            assert_eq!(failures[0].stage, FailureStage::QualityCheck);
        }
        other => panic!("expected FallbackToMissing on low IoU, got {other:?}"),
    }

    // BackendUnavailable must NEVER be disguised as FallbackToMissing.
    let unavail = FailingBackend {
        mode: VectorizeMode::StarVector,
        kind: "unavailable",
    };
    let err = extract_sample_glyph_with_backend('口', &valid_input, &unavail, &cfg).unwrap_err();
    assert!(matches!(err, VecError::BackendUnavailable { .. }));

    // Batch extraction preserves per-character outcomes independently.
    let mut map = BTreeMap::new();
    map.insert('一', vec![ranked_sample("ok-yi", '一', 0, false, 0.9, rect_sample(64, 64))]);
    map.insert('二', vec![ranked_sample("bad-er", '二', 0, false, 0.9, blank_sample(64, 64))]);
    let batch = extract_sample_glyphs(&map, &cfg).unwrap();
    assert!(matches!(batch[&'一'], SampleExtractionOutcome::Accepted(_)));
    assert!(matches!(batch[&'二'], SampleExtractionOutcome::FallbackToMissing { .. }));
}

#[test]
fn downstream_error_on_confirmed_sample_glyph_preserves_provenance_and_never_downgrades() {
    let square = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(100.0, 100.0), Point::new(100.0, 500.0)),
        CubicSegment::from_line(Point::new(100.0, 500.0), Point::new(500.0, 500.0)),
        CubicSegment::from_line(Point::new(500.0, 500.0), Point::new(500.0, 100.0)),
        CubicSegment::from_line(Point::new(500.0, 100.0), Point::new(100.0, 100.0)),
    ]);
    let confirmed = CanonicalGlyph::try_new(
        '口',
        vec![square],
        HAN_ADVANCE_WIDTH,
        GlyphProvenance::SampleGlyph {
            source_id: "confirmed/kou-1".into(),
            rank: 0,
        },
    )
    .unwrap();

    // Valid downstream re-cleanup succeeds and keeps exact SampleGlyph provenance.
    let (recleaned, _summary) = revalidate_confirmed_sample_glyph(
        &confirmed,
        MetricsPolicy::HanCentered1000,
        &CleanupConfig::default(),
    )
    .expect("valid confirmed glyph should revalidate");
    assert_eq!(recleaned.provenance(), confirmed.provenance());

    // Forced downstream cleanup failure (invalid PreserveMetrics advance_width = -1.0)
    // must return DownstreamCleanupError retaining exact source_id and rank.
    let err = revalidate_confirmed_sample_glyph(
        &confirmed,
        MetricsPolicy::PreserveMetrics { advance_width: -1.0 },
        &CleanupConfig::default(),
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            VecError::DownstreamCleanupError {
                codepoint: '口',
                ref source_id,
                rank: 0,
                ..
            } if source_id == "confirmed/kou-1"
        ),
        "expected DownstreamCleanupError preserving provenance, got {err:?}"
    );

    // Non-SampleGlyph provenance is rejected explicitly.
    let generated = CanonicalGlyph::try_new(
        '口',
        confirmed.contours().to_vec(),
        HAN_ADVANCE_WIDTH,
        GlyphProvenance::Generated {
            model: "test".into(),
            refs: vec![],
            repair_round: 0,
        },
    )
    .unwrap();
    assert!(matches!(
        revalidate_confirmed_sample_glyph(
            &generated,
            MetricsPolicy::HanCentered1000,
            &CleanupConfig::default()
        ),
        Err(VecError::InvalidConfig(_))
    ));
}
