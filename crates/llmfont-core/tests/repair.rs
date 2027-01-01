use llmfont_core::RepairDirective;

#[test]
fn repair_directive_serde_round_trips_with_snake_case_variant_tags() {
    let cases = [
        (
            RepairDirective::Resample {
                round: 1,
                seed_offset: 42,
                guidance_scale_delta: 0.75,
                reinforce_content_refs: true,
                alternate_style_ref: false,
            },
            "resample",
        ),
        (
            RepairDirective::Reassemble {
                round: 2,
                component_ids: vec!["u4e00".into(), "u4e28".into()],
            },
            "reassemble",
        ),
        (RepairDirective::BrushFallback { round: 3 }, "brush_fallback"),
    ];

    for (directive, expected_tag) in cases {
        let json = serde_json::to_value(&directive).unwrap();
        assert!(
            json.get(expected_tag).is_some(),
            "expected snake_case tag {expected_tag:?} in {json}"
        );
        let decoded: RepairDirective = serde_json::from_value(json).unwrap();
        assert_eq!(decoded, directive);
    }
}
