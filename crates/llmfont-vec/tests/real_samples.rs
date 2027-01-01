use std::path::PathBuf;

use llmfont_core::{parse_svg, rasterize_glyph, rasterize_outline, BBox, GrayBitmap, RasterOptions};
use llmfont_img::{preprocess_file, rank_samples, PreprocessConfig, QualityWeights, SampleCandidate};
use llmfont_vec::{extract_sample_glyph, vectorize_sample, SampleExtractionOutcome, VectorizeConfig};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

/// Register two outlines onto a common square canvas using each outline's ink bbox
/// (aspect-preserving, centered) so `kangxi-1716` SVG padding differences don't skew shape IoU.
fn aligned_bbox_view(bbox: BBox, margin_frac: f64) -> BBox {
    let side = bbox.width().max(bbox.height()).max(1.0);
    let pad = side * margin_frac;
    let total = side + 2.0 * pad;
    let cx = 0.5 * (bbox.min_x + bbox.max_x);
    let cy = 0.5 * (bbox.min_y + bbox.max_y);
    BBox::new(cx - 0.5 * total, cy - 0.5 * total, cx + 0.5 * total, cy + 0.5 * total)
}

fn svg_aligned_iou(glyph: &llmfont_core::CanonicalGlyph, svg_outline: &llmfont_core::RawOutline) -> f64 {
    let size = 128u32;
    let gb = glyph.bbox().unwrap();
    let sb = svg_outline.bbox().unwrap();
    let g_bmp: GrayBitmap = rasterize_glyph(
        glyph,
        &RasterOptions {
            width: size,
            height: size,
            view_box: aligned_bbox_view(gb, 0.08),
            supersample: 4,
        },
    )
    .unwrap();
    let s_bmp: GrayBitmap = rasterize_outline(
        svg_outline,
        &RasterOptions {
            width: size,
            height: size,
            view_box: aligned_bbox_view(sb, 0.08),
            supersample: 4,
        },
    )
    .unwrap();
    g_bmp.iou(&s_bmp, 128).unwrap()
}

#[test]
fn vectorizes_real_kangxi_1716_png_and_matches_svg_pairs() {
    let root = repo_root();
    let pre_cfg = PreprocessConfig::default();
    let vec_cfg = VectorizeConfig::default();

    let cases: &[(char, &str, usize, usize)] = &[
        ('一', "u04E00.svg", 0, 120),
        ('口', "u053E3.svg", 1, 180),
        ('中', "u04E2D.svg", 2, 240),
        ('田', "u07530.svg", 4, 300),
        ('永', "u06C38.svg", 0, 360),
    ];

    for &(ch, svg_name, min_holes, max_segments) in cases {
        let png_path = root
            .join("tests/kangxi-1716/sources/png/字头PNG")
            .join(format!("{ch}.png"));
        let svg_path = root.join("tests/kangxi-1716/sources/svg").join(svg_name);

        let sample = preprocess_file(&png_path, &pre_cfg)
            .unwrap_or_else(|e| panic!("preprocess failed for {ch}: {e}"));
        let source_id = format!("kangxi/{ch}");

        let res1 = vectorize_sample(&sample, ch, &source_id, 0, &vec_cfg)
            .unwrap_or_else(|e| panic!("vectorize failed for {ch}: {e}"));
        let res2 = vectorize_sample(&sample, ch, &source_id, 0, &vec_cfg)
            .unwrap_or_else(|e| panic!("second vectorize failed for {ch}: {e}"));

        // Deterministic output.
        assert_eq!(
            serde_json::to_string(&res1.glyph).unwrap(),
            serde_json::to_string(&res2.glyph).unwrap(),
            "non-deterministic glyph output for {ch}"
        );

        assert!(res1.glyph.validate().is_ok(), "invalid glyph for {ch}");
        assert_eq!(res1.metrics.self_intersections, 0, "self-intersections for {ch}");
        assert_eq!(res1.metrics.missing_extrema, 0, "missing extrema for {ch}");
        assert!(
            res1.metrics.hole_contour_count >= min_holes,
            "lost counters for {ch}: got {}, expected >= {min_holes}",
            res1.metrics.hole_contour_count
        );
        assert!(
            res1.metrics.segment_count <= max_segments,
            "excessive segments for {ch}: got {}, limit {max_segments}",
            res1.metrics.segment_count
        );
        assert!(
            res1.metrics.iou >= 0.90,
            "low raster IoU for {ch}: {}",
            res1.metrics.iou
        );

        let svg_text = std::fs::read_to_string(&svg_path).unwrap();
        let svg_outline = parse_svg(&svg_text, Some(ch)).unwrap();
        let ref_iou = svg_aligned_iou(&res1.glyph, &svg_outline);
        eprintln!(
            "kangxi {ch}: contours={} (outer={}, holes={}), segs={}, mask_iou={:.4}, svg_aligned_iou={:.4}, input_comps={}, detached_ok={}",
            res1.metrics.contour_count,
            res1.metrics.outer_contour_count,
            res1.metrics.hole_contour_count,
            res1.metrics.segment_count,
            res1.metrics.iou,
            ref_iou,
            res1.metrics.input_components,
            res1.metrics.detached_components_preserved,
        );
        assert!(
            ref_iou >= 0.65,
            "unexpectedly low SVG-aligned IoU for {ch}: {ref_iou:.4}"
        );
    }
}

#[test]
fn extracts_real_calligraphy_gif_samples_and_multi_sample_mifu_yong() {
    let root = repo_root();
    let pre_cfg = PreprocessConfig::default();
    let vec_cfg = VectorizeConfig::default();
    let weights = QualityWeights::default();

    let singles = [
        (
            '永',
            "duobaota/161453",
            "tests/chinese-calligraphy-dataset-with-calligrapher/楷-多宝塔/永/161453.gif",
        ),
        (
            '一',
            "duobaota/158697",
            "tests/chinese-calligraphy-dataset-with-calligrapher/楷-多宝塔/一/158697.gif",
        ),
    ];
    for (ch, id, rel) in singles {
        let sample = preprocess_file(&root.join(rel), &pre_cfg).expect(rel);
        let res = vectorize_sample(&sample, ch, id, 0, &vec_cfg).expect(rel);
        assert!(res.glyph.validate().is_ok(), "{rel}");
        assert_eq!(res.metrics.self_intersections, 0, "{rel}");
        assert_eq!(res.metrics.missing_extrema, 0, "{rel}");
        assert!(res.metrics.iou >= 0.90, "{rel} mask IoU={}", res.metrics.iou);
        eprintln!(
            "gif {id}: contours={} (outer={}, holes={}), segs={}, mask_iou={:.4}, input_comps={}, detached_ok={}",
            res.metrics.contour_count,
            res.metrics.outer_contour_count,
            res.metrics.hole_contour_count,
            res.metrics.segment_count,
            res.metrics.iou,
            res.metrics.input_components,
            res.metrics.detached_components_preserved,
        );
    }

    let mifu_paths = [
        (
            "mifu/98186",
            "tests/chinese-calligraphy-dataset-with-calligrapher/行-米芾/永/98186.gif",
        ),
        (
            "mifu/98187",
            "tests/chinese-calligraphy-dataset-with-calligrapher/行-米芾/永/98187.gif",
        ),
        (
            "mifu/98188",
            "tests/chinese-calligraphy-dataset-with-calligrapher/行-米芾/永/98188.gif",
        ),
    ];
    let candidates: Vec<SampleCandidate> = mifu_paths
        .iter()
        .map(|(id, rel)| SampleCandidate {
            source_id: (*id).into(),
            character: '永',
            path: Some(root.join(rel)),
            pinned_primary: false,
            normalized: preprocess_file(&root.join(rel), &pre_cfg).expect(rel),
        })
        .collect();
    let ranked = rank_samples(candidates, &weights);
    let expected_id = ranked[0].source_id.clone();

    match extract_sample_glyph('永', &ranked, &vec_cfg).expect("mifu extraction") {
        SampleExtractionOutcome::Accepted(accepted) => {
            assert_eq!(accepted.source_id, expected_id);
            assert_eq!(accepted.rank, 0);
            assert!(accepted.prior_failures.is_empty());
            assert!(accepted.glyph.validate().is_ok());
            assert_eq!(accepted.metrics.self_intersections, 0);
            assert_eq!(accepted.metrics.missing_extrema, 0);
            assert!(accepted.metrics.iou >= 0.90, "mifu IoU={}", accepted.metrics.iou);
            eprintln!(
                "mifu winner={}: contours={} (outer={}, holes={}), segs={}, mask_iou={:.4}, input_comps={}, detached_ok={}",
                accepted.source_id,
                accepted.metrics.contour_count,
                accepted.metrics.outer_contour_count,
                accepted.metrics.hole_contour_count,
                accepted.metrics.segment_count,
                accepted.metrics.iou,
                accepted.metrics.input_components,
                accepted.metrics.detached_components_preserved,
            );
        }
        other => panic!("expected Accepted for mifu 永, got {other:?}"),
    }
}
