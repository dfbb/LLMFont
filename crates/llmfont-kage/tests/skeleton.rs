use std::collections::BTreeMap;

use llmfont_kage::{
    extract_skeleton, extract_skeleton_by_name, skeleton_similarity, ExpansionLimits,
    GlyphStandard, GlyphWikiIndex, IndexDiagnostics, KageError, LayoutKind,
};

fn index_from(rows: &[(&str, &str)]) -> GlyphWikiIndex {
    let entries: BTreeMap<String, String> = rows
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    let diag = IndexDiagnostics {
        indexed_entries: entries.len(),
        ..Default::default()
    };
    GlyphWikiIndex::from_entries(entries, diag)
}

#[test]
fn bare_subcomponents_follow_standard_while_explicit_suffixes_stay_verbatim() {
    let idx = index_from(&[
        // U+6797 林 = left bare u6728 + right explicit u6728-01 + explicit u53e3-j (reused)
        (
            "u6797",
            "99:0:0:0:0:100:200:u6728$99:0:0:100:0:200:200:u6728-01$99:0:0:10:10:40:40:u53e3-j",
        ),
        // bare u6728 aliases to -j, while -g and -t exist directly
        ("u6728", "99:0:0:0:0:200:200:u6728-j"),
        ("u6728-g", "1:0:0:20:60:180:60$1:0:0:100:20:100:180"),
        ("u6728-t", "1:0:0:20:65:180:65$1:0:0:100:20:100:180"),
        ("u6728-j", "1:0:0:20:70:180:70$1:0:0:100:20:100:180"),
        // explicit suffixed component MUST NOT be rewritten
        ("u6728-01", "1:0:0:30:60:170:60$1:0:0:100:20:100:180"),
        // explicit -j subcomponent reuse (must NOT flip whole-char used_japan_fallback!)
        ("u53e3-j", "1:0:0:20:20:180:20"),
    ]);

    let sk_gb = extract_skeleton(&idx, '林', GlyphStandard::Gb, ExpansionLimits::default())
        .expect("skeleton gb");
    assert!(!sk_gb.variant.used_japan_fallback);
    assert!(sk_gb.subcomponent_japan_fallbacks.is_empty());
    assert_eq!(sk_gb.explicit_japan_component_refs, vec!["u53e3-j"]);
    assert_eq!(sk_gb.component_tree[0].resolved_name, "u6728-g");
    assert!(sk_gb.component_tree[0].is_bare_unicode_ref);
    assert_eq!(sk_gb.component_tree[1].resolved_name, "u6728-01");
    assert!(sk_gb.component_tree[1].is_explicit_suffixed);
    assert_eq!(sk_gb.component_tree[2].resolved_name, "u53e3-j");
    assert!(sk_gb.component_tree[2].used_explicit_japan_ref);
    assert!(!sk_gb.component_tree[2].used_japan_fallback);
    assert_eq!(sk_gb.stroke_count, 5);
    assert!(sk_gb.has_reliable_decomposition);
    assert!(sk_gb.structural_basis_available);
    // Left bare component u6728-g mapped into [0, 0, 100, 200]: x=20..180 -> 10..90
    assert!((sk_gb.strokes[0].primitive.p1[0] - 10.0).abs() < 1e-6);
    assert!((sk_gb.strokes[0].primitive.p2[0] - 90.0).abs() < 1e-6);

    let sk_trad =
        extract_skeleton(&idx, '林', GlyphStandard::Traditional, ExpansionLimits::default())
            .expect("skeleton trad");
    assert_eq!(sk_trad.component_tree[0].resolved_name, "u6728-t");
    assert_eq!(sk_trad.component_tree[1].resolved_name, "u6728-01");
    assert!(sk_trad.subcomponent_japan_fallbacks.is_empty());
}

#[test]
fn skeleton_flags_missing_pinned_version_and_pure_stroke_glyph_has_no_decomposition() {
    let idx = index_from(&[
        ("u566c", "99:0:0:0:0:170:200:u53e3-01$99:0:0:52:0:197:202:u7b6e-j@2"),
        ("u53e3-01", "1:0:0:20:20:100:20"),
        ("u7b6e-j", "1:0:0:10:10:190:190"), // unpinned newer version must NOT satisfy @2
        // Pure-stroke glyph (like u6c38-g)
        ("u6c38-g", "2:7:8:66:13:102:23:120:43$1:0:2:34:60:100:60"),
    ]);

    let sk_missing = extract_skeleton(&idx, '噬', GlyphStandard::Gb, ExpansionLimits::default())
        .expect("skeleton returns with flagged missing basis");
    assert!(!sk_missing.structural_basis_available);
    assert!(!sk_missing.has_reliable_decomposition);
    assert_eq!(sk_missing.missing_pinned_versions, vec!["u7b6e-j@2"]);

    let sk_yong = extract_skeleton(&idx, '永', GlyphStandard::Gb, ExpansionLimits::default())
        .expect("pure stroke skeleton");
    assert!(sk_yong.structural_basis_available);
    assert!(!sk_yong.has_reliable_decomposition);
    assert_eq!(sk_yong.layout, LayoutKind::Single);
    assert_eq!(sk_yong.stroke_count, 2);
}

#[test]
fn skeleton_layout_similarity_dag_reuse_cycles_and_limits() {
    let idx = index_from(&[
        ("u6728-g", "1:0:0:20:60:180:60$1:0:0:100:20:100:180"),
        ("u53e3-g", "1:0:0:40:40:160:40$1:0:0:40:160:160:160"),
        ("u56d7-g", "1:0:0:10:10:190:10$1:0:0:10:190:190:190$1:0:0:10:10:10:190$1:0:0:190:10:190:190"),
        // DAG reuse: same u6728 used twice must NOT trigger cycle error
        ("lr_same", "99:0:0:0:0:100:200:u6728$99:0:0:100:0:200:200:u6728"),
        ("lr_near", "99:0:0:0:0:95:200:u6728$99:0:0:105:0:200:200:u53e3"),
        ("tb_diff", "99:0:0:0:0:200:100:u53e3$99:0:0:0:100:200:200:u53e3"),
        ("surround", "99:0:0:0:0:200:200:u56d7$99:0:0:50:50:150:150:u53e3"),
        // True cycle
        ("cyc_a", "99:0:0:0:0:100:200:cyc_b"),
        ("cyc_b", "99:0:0:100:0:200:200:cyc_a"),
        // Deep chain
        ("d0", "99:0:0:0:0:200:200:d1"),
        ("d1", "99:0:0:0:0:200:200:d2"),
        ("d2", "99:0:0:0:0:200:200:d3"),
        ("d3", "1:0:0:10:10:190:10"),
    ]);

    let lr_same = extract_skeleton_by_name(&idx, "lr_same", GlyphStandard::Gb, ExpansionLimits::default())
        .expect("DAG reuse succeeds");
    let lr_near = extract_skeleton_by_name(&idx, "lr_near", GlyphStandard::Gb, ExpansionLimits::default())
        .expect("lr_near");
    let tb_diff = extract_skeleton_by_name(&idx, "tb_diff", GlyphStandard::Gb, ExpansionLimits::default())
        .expect("tb_diff");
    let surround = extract_skeleton_by_name(&idx, "surround", GlyphStandard::Gb, ExpansionLimits::default())
        .expect("surround");

    assert_eq!(lr_same.layout, LayoutKind::LeftRight);
    assert_eq!(tb_diff.layout, LayoutKind::TopBottom);
    assert_eq!(surround.layout, LayoutKind::Surround);
    assert_eq!(lr_same.stroke_count, 4);
    assert_eq!(lr_same.root_component_ids, vec!["u6728-g"]);

    assert!((skeleton_similarity(&lr_same, &lr_same) - 1.0).abs() < 1e-9);
    let sim_near = skeleton_similarity(&lr_same, &lr_near);
    let sim_diff = skeleton_similarity(&lr_same, &tb_diff);
    assert!((sim_near - skeleton_similarity(&lr_near, &lr_same)).abs() < 1e-9);
    assert!(
        sim_near > sim_diff,
        "shared root + LeftRight ({sim_near}) must score higher than unrelated TopBottom ({sim_diff})"
    );

    let cyc_err = extract_skeleton_by_name(&idx, "cyc_a", GlyphStandard::Gb, ExpansionLimits::default())
        .expect_err("cycle must fail");
    assert!(matches!(cyc_err, KageError::Cycle { .. }));

    let depth_err = extract_skeleton_by_name(
        &idx,
        "d0",
        GlyphStandard::Gb,
        ExpansionLimits {
            max_depth: 2,
            ..Default::default()
        },
    )
    .expect_err("depth limit must fail");
    assert!(matches!(depth_err, KageError::DepthLimit { .. }));

    let stroke_err = extract_skeleton_by_name(
        &idx,
        "lr_same",
        GlyphStandard::Gb,
        ExpansionLimits {
            max_strokes: 2,
            ..Default::default()
        },
    )
    .expect_err("stroke limit must fail");
    assert!(matches!(stroke_err, KageError::SizeLimit { .. }));
}

#[test]
fn shifted_regional_variant_referencing_its_own_bare_base_does_not_self_cycle() {
    // Mirrors real GlyphWiki U+61CB (懋): `u61cb-g` shifts bare `u61cb` down by 3px.
    let idx = index_from(&[
        ("u61cb", "99:0:0:2:3:198:133:top$99:0:0:0:27:200:196:bot"),
        ("u61cb-g", "99:0:0:0:3:200:203:u61cb:0:0:0"),
        ("top", "1:0:0:20:20:180:20"),
        ("bot", "1:0:0:20:150:180:150"),
    ]);

    let sk = extract_skeleton(&idx, '懋', GlyphStandard::Gb, ExpansionLimits::default())
        .expect("u61cb-g must resolve bare u61cb without self-cycling");
    assert_eq!(sk.variant.final_name, "u61cb-g");
    assert_eq!(sk.component_tree[0].resolved_name, "u61cb");
    assert_eq!(sk.stroke_count, 2);
}

#[test]
fn kage_transforms_are_preserved_applied_and_never_treated_as_aliases() {
    use llmfont_kage::{parse_kage_records, whole_char_alias_target, KageRecord, TransformRecord};

    // Real u029a shape: full-box component followed by 0:98:0 horizontal flip.
    let recs = parse_kage_records("u029a", "99:0:0:0:0:200:200:u025e$0:98:0:0:0:100:200")
        .expect("parse u029a");
    assert_eq!(
        recs[1],
        KageRecord::Transform(TransformRecord {
            a1: 0,
            a2: 98,
            a3: 0,
            x1: 0.0,
            y1: 0.0,
            x2: 100.0,
            y2: 200.0,
        })
    );
    assert_eq!(whole_char_alias_target(&recs), None);

    // No-op 0:0:0:0 (present in real dumps) remains harmless for alias detection.
    let noop_recs = parse_kage_records("alias_noop", "99:0:0:0:0:200:200:target$0:0:0:0")
        .expect("parse noop transform");
    assert_eq!(whole_char_alias_target(&noop_recs), Some("target"));

    let idx = index_from(&[
        ("u025e", "1:0:0:10:40:80:40"),
        ("u029a", "99:0:0:0:0:200:200:u025e$0:98:0:0:0:100:200"),
        ("flip_v", "1:0:0:40:20:40:70$0:97:0:0:0:200:200"),
        ("rot_90", "1:0:0:150:100:150:120$0:99:1:0:0:200:200"),
        ("rot_180", "1:0:0:150:120:160:120$0:99:2:0:0:200:200"),
        ("rot_270", "1:0:0:150:100:150:120$0:99:3:0:0:200:200"),
        ("bad_xform", "99:0:0:0:0:200:200:u025e$0:97:2:0:0:200:200"),
    ]);

    // u029a must NOT collapse to u025e alias; x in [10, 80] mirrors across x=50 to [90, 20].
    let sk_h = extract_skeleton_by_name(&idx, "u029a", GlyphStandard::Gb, ExpansionLimits::default())
        .expect("u029a skeleton");
    assert_eq!(sk_h.variant.final_name, "u029a");
    assert!(sk_h.structural_basis_available);
    assert!((sk_h.strokes[0].primitive.p1[0] - 90.0).abs() < 1e-6);
    assert!((sk_h.strokes[0].primitive.p2[0] - 20.0).abs() < 1e-6);

    // 0:97:0 flips y across [0, 200]: 20..70 -> 180..130.
    let sk_v = extract_skeleton_by_name(&idx, "flip_v", GlyphStandard::Gb, ExpansionLimits::default())
        .expect("flip_v skeleton");
    assert!(sk_v.structural_basis_available);
    assert!((sk_v.strokes[0].primitive.p1[1] - 180.0).abs() < 1e-6);
    assert!((sk_v.strokes[0].primitive.p2[1] - 130.0).abs() < 1e-6);

    // 0:99:1 rotates 90 deg CW around (100, 100): (150, 100) -> (100, 150), (150, 120) -> (80, 150).
    let sk_r90 = extract_skeleton_by_name(&idx, "rot_90", GlyphStandard::Gb, ExpansionLimits::default())
        .expect("rot_90 skeleton");
    assert!(sk_r90.structural_basis_available);
    assert!((sk_r90.strokes[0].primitive.p1[0] - 100.0).abs() < 1e-6);
    assert!((sk_r90.strokes[0].primitive.p1[1] - 150.0).abs() < 1e-6);
    assert!((sk_r90.strokes[0].primitive.p2[0] - 80.0).abs() < 1e-6);
    assert!((sk_r90.strokes[0].primitive.p2[1] - 150.0).abs() < 1e-6);

    // 0:99:2 rotates 180 deg around (100, 100): (150, 120) -> (50, 80).
    let sk_r180 = extract_skeleton_by_name(&idx, "rot_180", GlyphStandard::Gb, ExpansionLimits::default())
        .expect("rot_180 skeleton");
    assert!((sk_r180.strokes[0].primitive.p1[0] - 50.0).abs() < 1e-6);
    assert!((sk_r180.strokes[0].primitive.p1[1] - 80.0).abs() < 1e-6);

    // 0:99:3 rotates 270 deg CW around (100, 100): (150, 100) -> (100, 50).
    let sk_r270 = extract_skeleton_by_name(&idx, "rot_270", GlyphStandard::Gb, ExpansionLimits::default())
        .expect("rot_270 skeleton");
    assert!((sk_r270.strokes[0].primitive.p1[0] - 100.0).abs() < 1e-6);
    assert!((sk_r270.strokes[0].primitive.p1[1] - 50.0).abs() < 1e-6);

    // Unsupported transform marks structural_basis_available = false.
    let sk_bad = extract_skeleton_by_name(&idx, "bad_xform", GlyphStandard::Gb, ExpansionLimits::default())
        .expect("bad_xform skeleton");
    assert!(!sk_bad.structural_basis_available);
    assert!(!sk_bad.has_reliable_decomposition);
}

#[test]
fn expected_connected_components_reflects_stroke_intersection_and_adjacency() {
    use llmfont_kage::estimate_connected_components;

    let idx = index_from(&[
        // Cross (+): 2 intersecting strokes -> 1 connected component
        ("cross", "1:0:0:20:100:180:100$1:0:0:100:20:100:180"),
        // 大: horiz + vertical-slash + right-falling touching horiz -> 1 connected component
        ("da", "1:0:0:17:73:183:73$7:0:7:100:16:100:49:100:153:14:185$2:7:0:110:73:118:147:177:177"),
        // 国-like: outer box + disjoint inner bar -> 2 connected components
        ("box_inner", "1:0:0:20:20:180:20$1:0:0:180:20:180:180$1:0:0:20:180:180:180$1:0:0:20:20:20:180$1:0:0:70:100:130:100"),
        // Three parallel bars separated by > 6.0 KAGE units -> 3 connected components
        ("san", "1:0:0:40:40:160:40$1:0:0:50:100:150:100$1:0:0:20:160:180:160"),
        // Two strokes separated by exactly 5.0 (<= 6.0 tolerance) -> 1 connected component
        ("near_touch", "1:0:0:20:100:95:100$1:0:0:100:100:180:100"),
    ]);

    let sk_cross = extract_skeleton_by_name(&idx, "cross", GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
    assert_eq!(sk_cross.expected_connected_components, 1);

    let sk_da = extract_skeleton_by_name(&idx, "da", GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
    assert_eq!(sk_da.expected_connected_components, 1);

    let sk_box = extract_skeleton_by_name(&idx, "box_inner", GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
    assert_eq!(sk_box.expected_connected_components, 2);

    let sk_san = extract_skeleton_by_name(&idx, "san", GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
    assert_eq!(sk_san.expected_connected_components, 3);
    assert_eq!(estimate_connected_components(&sk_san.strokes), 3);

    let sk_near = extract_skeleton_by_name(&idx, "near_touch", GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
    assert_eq!(sk_near.expected_connected_components, 1);
}

#[test]
fn top_level_inline_strokes_and_invalid_placement_boxes_block_reliable_decomposition() {
    let idx = index_from(&[
        ("part_a", "1:0:0:20:20:180:20"),
        ("part_b", "1:0:0:20:180:180:180"),
        // Mirrors real u9955-g (饕): 2 components + 10 top-level inline strokes, reached via alias!
        ("u9955", "99:0:0:0:0:200:200:u9955-g"),
        (
            "u9955-g",
            "99:0:0:5:10:102:102:part_a\
             $1:0:0:138:24:176:24$1:0:0:138:12:138:34$1:0:0:106:34:178:34\
             $1:0:0:106:34:106:73$1:0:0:178:34:171:47$1:0:0:106:52:165:47\
             $1:0:0:133:37:133:61$1:0:0:130:71:109:97$1:0:0:150:71:182:94\
             $99:0:0:0:30:200:199:part_b$1:0:0:130:71:150:71",
        ),
        // Mirrors real u56ca-g (囊): out-of-bounds y1=-23 and overlapping boxes (IoU = 0.80)
        (
            "u56ca-g",
            "99:0:0:0:0:200:180:part_a$99:0:0:0:-23:200:202:part_b",
        ),
        // Mirrors real u91d1-g (金): full-canvas overlapping layers (IoU ~ 0.97)
        (
            "u91d1-g",
            "99:0:0:0:0:200:206:part_a$99:0:0:0:0:200:200:part_b",
        ),
        // Degenerate thin box (< 20 KAGE units wide)
        (
            "thin_box",
            "99:0:0:0:0:12:200:part_a$99:0:0:100:0:200:200:part_b",
        ),
        // Clean valid top-level left-right partition with 0 inline strokes
        (
            "clean_lr",
            "99:0:0:0:0:100:200:part_a$99:0:0:100:0:200:200:part_b",
        ),
    ]);

    let sk_tao = extract_skeleton(&idx, '饕', GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
    assert_eq!(sk_tao.top_level_inline_strokes, 10, "must count inline strokes even behind alias");
    assert!(sk_tao.structural_basis_available);
    assert!(!sk_tao.has_reliable_decomposition, "u9955-g with inline strokes must not be reliable");

    let sk_nang = extract_skeleton_by_name(&idx, "u56ca-g", GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
    assert_eq!(sk_nang.top_level_inline_strokes, 0);
    assert!(!sk_nang.has_valid_top_level_partition);
    assert!(sk_nang.structural_basis_available);
    assert!(!sk_nang.has_reliable_decomposition);

    let sk_jin = extract_skeleton_by_name(&idx, "u91d1-g", GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
    assert_eq!(sk_jin.top_level_inline_strokes, 0);
    assert!(!sk_jin.has_valid_top_level_partition);
    assert!(sk_jin.structural_basis_available);
    assert!(!sk_jin.has_reliable_decomposition);

    let sk_thin = extract_skeleton_by_name(&idx, "thin_box", GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
    assert!(!sk_thin.has_valid_top_level_partition);
    assert!(!sk_thin.has_reliable_decomposition);

    let sk_clean = extract_skeleton_by_name(&idx, "clean_lr", GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
    assert_eq!(sk_clean.top_level_inline_strokes, 0);
    assert!(sk_clean.has_valid_top_level_partition);
    assert!(sk_clean.has_reliable_decomposition);
    assert!(sk_clean.can_reassemble_components());

    assert!(!sk_tao.can_reassemble_components());
    assert!(!sk_nang.can_reassemble_components());
    assert!(!sk_jin.can_reassemble_components());
    assert!(!sk_thin.can_reassemble_components());

    // Legacy cached JSON defaulting `has_valid_top_level_partition = false` must NOT allow reassembly.
    let mut legacy = sk_clean.clone();
    legacy.has_valid_top_level_partition = false;
    assert!(!legacy.can_reassemble_components());

    // Missing root component IDs must also block reassembly.
    let mut no_roots = sk_clean;
    no_roots.root_component_ids.clear();
    assert!(!no_roots.can_reassemble_components());
}
