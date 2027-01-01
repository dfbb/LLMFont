use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, FillRule, GlyphProvenance, Point, RawOutline,
    HAN_ADVANCE_WIDTH,
};
use llmfont_pathops::{cleanup_outline, CleanupConfig, MetricsPolicy};
use llmfont_qa::{
    astra_response_schema, audit_glyph, parse_astra_response, review_hard_glyph,
    review_validation_sheet, AstraGlyphDiagnosis, AstraPurpose, AstraReviewOutcome,
    AstraReviewRequest, AstraReviewer, AstraSuggestedAction, AstraValidationReport, AstraVerdict,
    DefectSeverity, QaError, QaResult, QualityGateConfig, StyleStats,
};

struct SpyAstraReviewer {
    calls: usize,
    requests: Vec<AstraReviewRequest>,
    next_outcome: fn(&AstraReviewRequest) -> QaResult<AstraReviewOutcome>,
}

impl SpyAstraReviewer {
    fn new(next_outcome: fn(&AstraReviewRequest) -> QaResult<AstraReviewOutcome>) -> Self {
        Self {
            calls: 0,
            requests: Vec::new(),
            next_outcome,
        }
    }
}

impl AstraReviewer for SpyAstraReviewer {
    fn review(&mut self, request: &AstraReviewRequest) -> QaResult<AstraReviewOutcome> {
        self.calls += 1;
        self.requests.push(request.clone());
        (self.next_outcome)(request)
    }
}

fn rect_glyph(ch: char, x0: f64, y0: f64, x1: f64, y1: f64) -> CanonicalGlyph {
    let p0 = Point::new(x0, y0);
    let p1 = Point::new(x0, y1);
    let p2 = Point::new(x1, y1);
    let p3 = Point::new(x1, y0);
    let c = CubicContour::new(vec![
        CubicSegment::from_line(p0, p1),
        CubicSegment::from_line(p1, p2),
        CubicSegment::from_line(p2, p3),
        CubicSegment::from_line(p3, p0),
    ]);
    let raw = RawOutline::new(Some(ch), vec![c], FillRule::NonZero, Some(HAN_ADVANCE_WIDTH));
    cleanup_outline(
        &raw,
        GlyphProvenance::Generated {
            model: "fvf".into(),
            refs: vec!["u6c38".into()],
            repair_round: 0,
        },
        MetricsPolicy::PreserveMetrics {
            advance_width: HAN_ADVANCE_WIDTH,
        },
        &CleanupConfig::default(),
    )
    .expect("cleanup")
}

#[test]
fn astra_schema_and_json_contract_round_trip_and_reject_invalid_payloads() {
    let schema = astra_response_schema();
    assert_eq!(schema["type"], "object");
    assert_eq!(schema["additionalProperties"], false);
    assert_eq!(schema["properties"]["verdict"]["enum"], serde_json::json!(["pass", "defect"]));
    assert_eq!(
        schema["properties"]["items"]["items"]["properties"]["suggested_action"]["enum"],
        serde_json::json!(["regenerate", "reassemble", "brush_fallback", "common_rule"])
    );
    assert_eq!(schema["properties"]["items"]["items"]["additionalProperties"], false);

    let report = AstraValidationReport {
        verdict: AstraVerdict::Defect,
        items: vec![AstraGlyphDiagnosis {
            codepoint: "U+6797".into(),
            defect_type: "missing_component".into(),
            region: Some("right_half".into()),
            severity: DefectSeverity::Error,
            suggested_action: AstraSuggestedAction::Reassemble,
        }],
    };
    let json = serde_json::to_string(&report).expect("serialize");
    let parsed = parse_astra_response(&json).expect("parse valid");
    assert_eq!(parsed, report);
    assert_eq!(parsed.items[0].parse_codepoint().expect("cp"), '林');

    // Pass without items is valid.
    let pass_json = r#"{"verdict":"pass","items":[]}"#;
    let pass = parse_astra_response(pass_json).expect("parse pass");
    assert_eq!(pass.verdict, AstraVerdict::Pass);
    assert!(pass.items.is_empty());

    // Reject unknown fields (e.g., Astra attempting to write contours directly).
    let smuggled = r#"{"verdict":"pass","items":[],"contours":[]}"#;
    assert!(matches!(
        parse_astra_response(smuggled),
        Err(QaError::InvalidAstraResponse(_))
    ));

    // Reject invalid action, empty defect items, and contradictory pass+error.
    assert!(parse_astra_response(
        r#"{"verdict":"defect","items":[{"codepoint":"U+4E00","defect_type":"bad","severity":"error","suggested_action":"write_svg"}]}"#
    )
    .is_err());
    assert!(parse_astra_response(r#"{"verdict":"defect","items":[]}"#).is_err());
    assert!(parse_astra_response(
        r#"{"verdict":"pass","items":[{"codepoint":"U+4E00","defect_type":"broken","severity":"error","suggested_action":"regenerate"}]}"#
    )
    .is_err());
}

#[test]
fn gate_blocks_routine_glyphs_and_local_retries_with_zero_astra_invocations() {
    let mut spy = SpyAstraReviewer::new(|_| {
        Ok(AstraReviewOutcome::Report(AstraValidationReport {
            verdict: AstraVerdict::Pass,
            items: Vec::new(),
        }))
    });
    let cfg = QualityGateConfig::default();

    let routine = rect_glyph('口', 150.0, 80.0, 850.0, 680.0);
    let routine_report = audit_glyph(&routine, None, &StyleStats::default(), &cfg, 0);
    assert!(!routine_report.should_invoke_astra());

    let err = review_hard_glyph(&mut spy, &routine_report, vec![1, 2, 3], None)
        .expect_err("routine glyph must be blocked");
    assert!(matches!(err, QaError::RoutineGlyphEscalationBlocked { codepoint: '口', .. }));
    assert_eq!(spy.calls, 0, "RoutineGlyph MUST make zero Astra calls");

    // LocalRetry (retries not exhausted) must also be blocked from Astra.
    let broken = rect_glyph('口', 20.0, -90.0, 90.0, -20.0);
    let retry_report = audit_glyph(&broken, None, &StyleStats::default(), &cfg, 0);
    let err = review_hard_glyph(&mut spy, &retry_report, vec![1, 2, 3], None)
        .expect_err("local retry glyph must be blocked");
    assert!(matches!(err, QaError::RoutineGlyphEscalationBlocked { .. }));
    assert_eq!(spy.calls, 0);

    // Exhausted retries -> HardGlyph IS allowed through the gate.
    let hard_report = audit_glyph(
        &broken,
        None,
        &StyleStats::default(),
        &cfg,
        cfg.max_local_retries,
    );
    let outcome = review_hard_glyph(&mut spy, &hard_report, vec![1, 2, 3], Some("retry exhausted".into()))
        .expect("hard glyph allowed");
    assert!(matches!(outcome, AstraReviewOutcome::Report(_)));
    assert_eq!(spy.calls, 1);
    assert_eq!(spy.requests[0].purpose, AstraPurpose::HardGlyph);
    assert_eq!(spy.requests[0].codepoints, vec!['口']);
}

#[test]
fn validation_sheet_gate_blocks_already_cleared_routines_and_sample_glyphs() {
    let mut spy = SpyAstraReviewer::new(|_| {
        Ok(AstraReviewOutcome::OfflineBypass {
            reason: "offline mode".into(),
        })
    });

    // Attempt to sneak cleared RoutineGlyph '永' into validate -> blocked with 0 calls.
    let err = review_validation_sheet(&mut spy, &['永', '林'], &['永'], &[], vec![0], None)
        .expect_err("cleared routine must be blocked from validate");
    assert!(matches!(err, QaError::RoutineGlyphEscalationBlocked { codepoint: '永', .. }));
    assert_eq!(spy.calls, 0);

    // Attempt to sneak confirmed SampleGlyph '水' into validate -> blocked with 0 calls.
    let err = review_validation_sheet(&mut spy, &['水'], &[], &['水'], vec![0], None)
        .expect_err("sample glyph must be blocked from validate");
    assert!(matches!(err, QaError::SampleGlyphImmutable { codepoint: '水', .. }));
    assert_eq!(spy.calls, 0);

    // Pending validation subset passes cleanly and surfaces OfflineBypass.
    let out = review_validation_sheet(&mut spy, &['林'], &['永'], &['水'], vec![9], None)
        .expect("pending validation allowed");
    assert!(matches!(out, AstraReviewOutcome::OfflineBypass { .. }));
    assert_eq!(spy.calls, 1);
    assert_eq!(spy.requests[0].purpose, AstraPurpose::AlgorithmicValidation);
}

fn assert_strict_schema_recursive(node: &serde_json::Value, path: &str) {
    if let Some(obj) = node.as_object() {
        assert!(
            !obj.contains_key("minLength"),
            "unsupported OpenAI strict keyword `minLength` found at {path}"
        );
        if obj.get("type").and_then(|v| v.as_str()) == Some("object") {
            let props = obj
                .get("properties")
                .and_then(|v| v.as_object())
                .expect("object schema has properties");
            let required: Vec<&str> = obj
                .get("required")
                .and_then(|v| v.as_array())
                .expect("object schema has required array")
                .iter()
                .map(|v| v.as_str().expect("required entry is string"))
                .collect();
            for key in props.keys() {
                assert!(
                    required.contains(&key.as_str()),
                    "strict schema at {path} omits property `{key}` from required: {required:?}"
                );
            }
        }
        for (k, v) in obj {
            assert_strict_schema_recursive(v, &format!("{path}.{k}"));
        }
    } else if let Some(arr) = node.as_array() {
        for (i, v) in arr.iter().enumerate() {
            assert_strict_schema_recursive(v, &format!("{path}[{i}]"));
        }
    }
}

#[test]
fn astra_response_schema_satisfies_openai_strict_structured_outputs() {
    let schema = astra_response_schema();
    assert_strict_schema_recursive(&schema, "$");
    assert_eq!(
        schema["properties"]["items"]["items"]["properties"]["region"]["type"],
        serde_json::json!(["string", "null"])
    );
    // Empty codepoint/defect_type remain rejected semantically by parse_astra_response.
    assert!(parse_astra_response(
        r#"{"verdict":"defect","items":[{"codepoint":"","defect_type":"broken","region":null,"severity":"error","suggested_action":"regenerate"}]}"#
    )
    .is_err());
    assert!(parse_astra_response(
        r#"{"verdict":"defect","items":[{"codepoint":"U+6C38","defect_type":"  ","region":null,"severity":"error","suggested_action":"regenerate"}]}"#
    )
    .is_err());
}

#[test]
fn astra_gates_reject_diagnosis_codepoints_outside_requested_batch() {
    let mut spy = SpyAstraReviewer::new(|_| {
        Ok(AstraReviewOutcome::Report(AstraValidationReport {
            verdict: AstraVerdict::Defect,
            items: vec![AstraGlyphDiagnosis {
                codepoint: "U+6C34".into(), // '水', NOT '永'
                defect_type: "broken_stroke".into(),
                region: None,
                severity: DefectSeverity::Error,
                suggested_action: AstraSuggestedAction::BrushFallback,
            }],
        }))
    });
    let cfg = QualityGateConfig::default();
    let broken = rect_glyph('永', 20.0, -90.0, 90.0, -20.0);
    let hard_report = audit_glyph(&broken, None, &StyleStats::default(), &cfg, cfg.max_local_retries);

    let err = review_hard_glyph(&mut spy, &hard_report, vec![1, 2, 3], None)
        .expect_err("foreign codepoint '水' must be rejected for '永'");
    assert!(matches!(err, QaError::InvalidAstraResponse(_)));

    let err = review_validation_sheet(&mut spy, &['永', '林'], &[], &[], vec![1, 2, 3], None)
        .expect_err("foreign codepoint '水' must be rejected for validation batch");
    assert!(matches!(err, QaError::InvalidAstraResponse(_)));

    // Matching batch codepoint succeeds.
    let mut matching_spy = SpyAstraReviewer::new(|_| {
        Ok(AstraReviewOutcome::Report(AstraValidationReport {
            verdict: AstraVerdict::Defect,
            items: vec![AstraGlyphDiagnosis {
                codepoint: "U+6C38".into(),
                defect_type: "broken_stroke".into(),
                region: None,
                severity: DefectSeverity::Error,
                suggested_action: AstraSuggestedAction::Regenerate,
            }],
        }))
    });
    assert!(review_hard_glyph(&mut matching_spy, &hard_report, vec![1, 2, 3], None).is_ok());

    // Direct parser helper binds codepoints for callers like llmfont-cli before DB commit.
    use llmfont_qa::parse_astra_response_for_codepoints;
    let foreign_json = r#"{"verdict":"defect","items":[{"codepoint":"U+6C34","defect_type":"broken","region":null,"severity":"error","suggested_action":"regenerate"}]}"#;
    assert!(matches!(
        parse_astra_response_for_codepoints(foreign_json, &['永']),
        Err(QaError::InvalidAstraResponse(_))
    ));
    let ok_json = r#"{"verdict":"defect","items":[{"codepoint":"6c38","defect_type":"broken","region":null,"severity":"error","suggested_action":"regenerate"}]}"#;
    assert!(parse_astra_response_for_codepoints(ok_json, &['永']).is_ok());
}
