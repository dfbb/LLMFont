use std::path::PathBuf;

use image::{Rgba, RgbaImage};
use llmfont_img::{
    preprocess_file, preprocess_sample, rank_samples, rank_samples_by_char, score_sample,
    PreprocessConfig, QualityWeights, SampleCandidate,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn fill_rect(img: &mut RgbaImage, x0: u32, y0: u32, x1: u32, y1: u32, color: Rgba<u8>) {
    let (w, h) = img.dimensions();
    for y in y0.min(h)..y1.min(h) {
        for x in x0.min(w)..x1.min(w) {
            img.put_pixel(x, y, color);
        }
    }
}

fn clean_centered_kou() -> RgbaImage {
    let mut img = RgbaImage::from_pixel(160, 160, Rgba([255, 255, 255, 255]));
    let black = Rgba([10, 10, 10, 255]);
    fill_rect(&mut img, 40, 40, 120, 52, black);
    fill_rect(&mut img, 40, 108, 120, 120, black);
    fill_rect(&mut img, 40, 40, 52, 120, black);
    fill_rect(&mut img, 108, 40, 120, 120, black);
    img
}

fn blurry_noisy_clipped_kou() -> RgbaImage {
    let mut img = clean_centered_kou();
    // Clip the glyph directly against the left edge and shift off-center.
    let mut shifted = RgbaImage::from_pixel(160, 160, Rgba([230, 230, 230, 255]));
    for y in 0..160u32 {
        for x in 0..160u32 {
            let sx = x + 44;
            if sx < 160 {
                shifted.put_pixel(x, y, *img.get_pixel(sx, y));
            }
        }
    }
    // Simple 3-pass box blur + deterministic background noise speckles.
    for _ in 0..3 {
        let src = shifted.clone();
        for y in 1..159u32 {
            for x in 1..159u32 {
                let mut sum = 0u32;
                for ny in y - 1..=y + 1 {
                    for nx in x - 1..=x + 1 {
                        sum += src.get_pixel(nx, ny)[0] as u32;
                    }
                }
                let v = (sum / 9) as u8;
                shifted.put_pixel(x, y, Rgba([v, v, v, 255]));
            }
        }
    }
    let mut state = 0x1234_5678u32;
    for y in 0..160u32 {
        for x in 0..160u32 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let jitter = ((state >> 26) as i32) - 32;
            let p = shifted.get_pixel(x, y)[0] as i32;
            let v = (p + jitter).clamp(0, 255) as u8;
            shifted.put_pixel(x, y, Rgba([v, v, v, 255]));
        }
    }
    img = shifted;
    img
}

#[test]
fn clean_sharp_centered_sample_outscores_blurry_noisy_clipped_sample() {
    let cfg = PreprocessConfig::default();
    let weights = QualityWeights::default();

    let good = preprocess_sample(&clean_centered_kou(), &cfg).unwrap();
    let bad = preprocess_sample(&blurry_noisy_clipped_kou(), &cfg).unwrap();

    let good_score = score_sample(&good, &weights);
    let bad_score = score_sample(&bad, &weights);

    for v in [
        good_score.sharpness,
        good_score.completeness,
        good_score.centering,
        good_score.stroke_clarity,
        good_score.noise_level,
        good_score.composite,
        bad_score.sharpness,
        bad_score.completeness,
        bad_score.centering,
        bad_score.stroke_clarity,
        bad_score.noise_level,
        bad_score.composite,
    ] {
        assert!((0.0..=1.0).contains(&v), "score out of [0,1]: {v}");
    }

    assert!(good_score.sharpness > bad_score.sharpness);
    assert!(good_score.centering > bad_score.centering);
    assert!(good_score.noise_level > bad_score.noise_level);
    assert!(bad_score.border_clipping_penalty > good_score.border_clipping_penalty);
    assert!(good_score.composite > bad_score.composite);
}

#[test]
fn pinned_primary_always_ranks_first_and_fallbacks_stay_deterministic() {
    let cfg = PreprocessConfig::default();
    let weights = QualityWeights::default();
    let good = preprocess_sample(&clean_centered_kou(), &cfg).unwrap();
    let bad = preprocess_sample(&blurry_noisy_clipped_kou(), &cfg).unwrap();

    let ranked = rank_samples(
        vec![
            SampleCandidate {
                source_id: "b-good".into(),
                character: '口',
                path: None,
                pinned_primary: false,
                normalized: good.clone(),
            },
            SampleCandidate {
                source_id: "c-bad-pinned".into(),
                character: '口',
                path: None,
                pinned_primary: true,
                normalized: bad,
            },
            SampleCandidate {
                source_id: "a-good".into(),
                character: '口',
                path: None,
                pinned_primary: false,
                normalized: good,
            },
        ],
        &weights,
    );

    assert_eq!(ranked.len(), 3);
    assert_eq!(ranked[0].source_id, "c-bad-pinned");
    assert_eq!(ranked[0].rank, 0);
    assert!(ranked[0].pinned_primary);
    assert!(ranked[0].score.composite < ranked[1].score.composite);
    // Equal-score fallbacks break ties deterministically by ascending source_id.
    assert_eq!(ranked[1].source_id, "a-good");
    assert_eq!(ranked[1].rank, 1);
    assert_eq!(ranked[2].source_id, "b-good");
    assert_eq!(ranked[2].rank, 2);
}

#[test]
fn ranks_real_mifu_yong_multi_samples_deterministically_with_group_override() {
    let root = repo_root();
    let cfg = PreprocessConfig::default();
    let weights = QualityWeights::default();

    let paths = [
        ("mifu/98186", "tests/chinese-calligraphy-dataset-with-calligrapher/行-米芾/永/98186.gif"),
        ("mifu/98187", "tests/chinese-calligraphy-dataset-with-calligrapher/行-米芾/永/98187.gif"),
        ("mifu/98188", "tests/chinese-calligraphy-dataset-with-calligrapher/行-米芾/永/98188.gif"),
    ];

    let build = |pinned: Option<&str>| -> Vec<SampleCandidate> {
        paths
            .iter()
            .map(|(id, rel)| SampleCandidate {
                source_id: (*id).into(),
                character: '永',
                path: Some(root.join(rel)),
                pinned_primary: pinned == Some(*id),
                normalized: preprocess_file(&root.join(rel), &cfg).unwrap(),
            })
            .collect()
    };

    let auto_1 = rank_samples_by_char(build(None), &weights);
    let auto_2 = rank_samples_by_char(build(None), &weights);
    let ids_1: Vec<&str> = auto_1[&'永'].iter().map(|r| r.source_id.as_str()).collect();
    let ids_2: Vec<&str> = auto_2[&'永'].iter().map(|r| r.source_id.as_str()).collect();
    assert_eq!(ids_1.len(), 3);
    assert_eq!(ids_1, ids_2);

    // Pin the last-ranked sample and verify it moves to rank 0 while remaining two stay ordered.
    let lowest = ids_1[2];
    let pinned = rank_samples_by_char(build(Some(lowest)), &weights);
    let pinned_ids: Vec<&str> = pinned[&'永'].iter().map(|r| r.source_id.as_str()).collect();
    assert_eq!(pinned_ids[0], lowest);
    assert_eq!(pinned_ids[1], ids_1[0]);
    assert_eq!(pinned_ids[2], ids_1[1]);
}
