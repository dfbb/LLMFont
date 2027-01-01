use std::path::PathBuf;

use llmfont_core::GrayBitmap;
use llmfont_img::NormalizedSampleImage;
use llmfont_vec::{
    benchmark_vectorizers, compute_chamfer_distance_upm, discover_kangxi_benchmark_pairs,
    BenchmarkConfig, GeometricVectorizer, VecError, VecResult, VectorizeMode, VectorizerBackend,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

struct AlwaysFailStarVector;

impl VectorizerBackend for AlwaysFailStarVector {
    fn mode(&self) -> VectorizeMode {
        VectorizeMode::StarVector
    }

    fn vectorize_raw(&self, _sample: &NormalizedSampleImage, _codepoint: char) -> VecResult<llmfont_core::RawOutline> {
        Err(VecError::VectorizationFailed {
            source_id: String::new(),
            rank: 0,
            reason: "simulated truncated svg".into(),
        })
    }
}

#[test]
fn discovers_kangxi_pairs_with_aliases_and_excludes_headers_and_duplicates() {
    let root = repo_root().join("tests/kangxi-1716");
    let cfg = BenchmarkConfig {
        sample_chars: Some(vec!['\u{7384}', '口', '永']),
        ..BenchmarkConfig::default()
    };
    let disc = discover_kangxi_benchmark_pairs(&root, &cfg).expect("discover kangxi pairs");
    assert_eq!(disc.excluded_radical_headers, 539);
    assert_eq!(disc.excluded_duplicates, 83);
    assert_eq!(disc.pairs.len(), 3);

    let alias_pair = disc
        .pairs
        .iter()
        .find(|p| p.codepoint == '\u{7384}')
        .expect("U+7384 alias pair must resolve");
    assert_eq!(alias_pair.resolved_svg_codepoint, '\u{248E5}');
    assert!(
        alias_pair.svg_path.ends_with("u248E5.svg"),
        "expected u248E5.svg, got {}",
        alias_pair.svg_path.display()
    );
}

#[test]
fn benchmark_reports_png_and_svg_metrics_with_shared_split_and_failure_accounting() {
    let mut a = GrayBitmap::new(32, 32).unwrap();
    let mut b = GrayBitmap::new(32, 32).unwrap();
    for y in 8..24 {
        for x in 8..24 {
            a.set(x, y, 255);
            b.set(x, y, 255);
        }
    }
    assert_eq!(compute_chamfer_distance_upm(&a, &b, 1000.0, 128), 0.0);

    let root = repo_root().join("tests/kangxi-1716");
    let cfg = BenchmarkConfig {
        sample_chars: Some(vec!['一', '口', '中']),
        raster_size: 128,
        ..BenchmarkConfig::default()
    };
    let report = benchmark_vectorizers(
        &root,
        &GeometricVectorizer::default(),
        Some(&AlwaysFailStarVector),
        &cfg,
    )
    .expect("benchmark should succeed");

    assert_eq!(report.evaluated_pairs, 3);
    assert_eq!(report.excluded_radical_headers, 539);
    assert_eq!(report.excluded_duplicates, 83);
    assert!(report.svg_note.contains("tracing"));
    assert_eq!(report.summaries.len(), 3);

    let geo = report.summaries.iter().find(|s| s.mode == VectorizeMode::Geometric).unwrap();
    let sv = report.summaries.iter().find(|s| s.mode == VectorizeMode::StarVector).unwrap();
    let hy = report.summaries.iter().find(|s| s.mode == VectorizeMode::Hybrid).unwrap();

    assert_eq!(geo.total_samples, 3);
    assert_eq!(geo.succeeded, 3);
    assert_eq!(geo.failure_rate, 0.0);
    assert!(geo.mean_png_iou >= 0.90, "geo mean_png_iou={}", geo.mean_png_iou);
    assert!(
        geo.mean_svg_aligned_iou >= 0.85,
        "geo mean_svg_aligned_iou={}",
        geo.mean_svg_aligned_iou
    );
    assert!(geo.mean_svg_chamfer_upm.is_finite() && geo.mean_svg_chamfer_upm >= 0.0);
    assert_eq!(geo.self_intersection_rate, 0.0);

    assert_eq!(sv.total_samples, 3);
    assert_eq!(sv.failed, 3);
    assert_eq!(sv.failure_rate, 1.0);

    // Hybrid keeps valid Geometric winners even when StarVector fails.
    assert_eq!(hy.total_samples, 3);
    assert_eq!(hy.succeeded, 3);
    assert_eq!(hy.failure_rate, 0.0);
}
