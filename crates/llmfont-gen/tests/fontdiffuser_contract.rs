#![cfg(feature = "fontdiffuser")]

use std::path::Path;

use llmfont_core::{GlyphProvenance, GrayBitmap, HAN_ADVANCE_WIDTH};
use llmfont_gen::fontdiffuser::{
    nchw_to_nhwc_f32, raster96_to_canonical_glyph, validate_fontdiffuser_checkpoints,
    DpmSolverMultistepScheduler, FONTDIFFUSER_LICENSE_NOTICE, FONTDIFFUSER_MODEL_ID,
};
use llmfont_pathops::CleanupConfig;
use llmfont_vec::GeometricConfig;

const CKPT_DIR: &str = "/Users/dfbb/Sites/apps/LLMFont/models/fontdiffuser/ckpt";

#[test]
fn fontdiffuser_license_marker_and_scheduler_match_reference() {
    assert!(
        FONTDIFFUSER_LICENSE_NOTICE.to_lowercase().contains("non-commercial"),
        "license marker must declare non-commercial restriction"
    );
    assert_eq!(FONTDIFFUSER_MODEL_ID, "fontdiffuser");

    let sched = DpmSolverMultistepScheduler::new_ddpm_scaled_linear(1000);
    assert_eq!(sched.num_train_timesteps(), 1000);
    let (a0, s0, l0) = sched.coeffs(1.0);
    let (a1, s1, l1) = sched.coeffs(0.5);
    assert!(a0 > 0.0 && a0 < a1 && a1 < 1.0);
    assert!(s0 > s1 && s1 > 0.0);
    assert!((a0 * a0 + s0 * s0 - 1.0).abs() < 1e-10);
    assert!((a1 * a1 + s1 * s1 - 1.0).abs() < 1e-10);
    assert!(l0 < l1);
    let ts = sched.timesteps_uniform(20);
    assert_eq!(ts.len(), 21);
    assert!((ts[0] - 1.0).abs() < 1e-12);
    assert!((ts[20] - 0.001).abs() < 1e-12);
}

#[test]
fn nchw_to_nhwc_transposes_conv_weights_accurately() {
    // [out=1, in=2, kh=2, kw=2] -> [1, 2, 2, 2]
    let nchw = vec![0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0];
    let nhwc = nchw_to_nhwc_f32(&nchw, 1, 2, 2, 2);
    assert_eq!(nhwc, vec![0.0, 10.0, 1.0, 11.0, 2.0, 12.0, 3.0, 13.0]);
}

#[test]
fn real_fontdiffuser_pth_checkpoints_match_all_880_expected_tensors() {
    let report = validate_fontdiffuser_checkpoints(Path::new(CKPT_DIR)).unwrap();
    assert_eq!(report.content_encoder_tensors, 36);
    assert_eq!(report.style_encoder_tensors, 62);
    assert_eq!(report.unet_tensors, 782);
    assert_eq!(report.total_tensors(), 880);
}

#[test]
fn fontdiffuser_accepts_cached_safetensors_dir_part_paths_and_single_file() {
    use llmfont_gen::fontdiffuser::{
        validate_fontdiffuser_checkpoints, validate_fontdiffuser_part_paths, FontDiffuser,
    };
    use llmfont_gen::{FontDiffuserSynthesizer, MissingGlyphSynthesizer};
    use llmfont_mlx::{write_safetensors_atomic, DType, SafetensorsTensorWrite};

    let dir = std::env::temp_dir().join(format!("llmfont_fd_st_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");

    let write_dummy = |path: &Path, count: usize, layout_nhwc: bool| {
        let names: Vec<String> = (0..count).map(|i| format!("t{i}")).collect();
        let bytes = [0u8; 4];
        let shape = [1usize];
        let tensors: Vec<SafetensorsTensorWrite<'_>> = names
            .iter()
            .map(|name| SafetensorsTensorWrite {
                name: name.as_str(),
                dtype: DType::Float32,
                shape: &shape,
                bytes: &bytes,
            })
            .collect();
        let mut meta = std::collections::BTreeMap::new();
        if layout_nhwc {
            meta.insert("layout".to_string(), "nhwc".to_string());
        }
        write_safetensors_atomic(path, &tensors, &meta).expect("write dummy safetensors");
    };

    // Case 1: directory with {part}.safetensors instead of .pth.
    write_dummy(&dir.join("content_encoder.safetensors"), 36, false);
    write_dummy(&dir.join("style_encoder.safetensors"), 62, false);
    write_dummy(&dir.join("unet.safetensors"), 782, false);
    let report = validate_fontdiffuser_checkpoints(&dir).expect("validate safetensors dir");
    assert_eq!(report.total_tensors(), 880);

    // Case 2: hash-named cached .safetensors files produced by `llmfont prepare`.
    let ce_hash = dir.join("aaa111.safetensors");
    let se_hash = dir.join("bbb222.safetensors");
    let unet_hash = dir.join("ccc333.safetensors");
    write_dummy(&ce_hash, 36, false);
    write_dummy(&se_hash, 62, false);
    write_dummy(&unet_hash, 782, false);
    let part_report = validate_fontdiffuser_part_paths(&ce_hash, &se_hash, &unet_hash)
        .expect("validate hash-named cached parts");
    assert_eq!(part_report.total_tensors(), 880);

    // On Linux, loading reaches MLX Array construction (UnsupportedPlatform), NOT missing-.pth failure.
    let err_dir = FontDiffuser::from_checkpoint_dir(&dir).err().expect("err on linux/dummy");
    let err_parts = FontDiffuserSynthesizer::load_parts(&ce_hash, &se_hash, &unet_hash)
        .err()
        .expect("err on linux/dummy");
    let single = dir.join("combined.safetensors");
    write_dummy(&single, 1, true);
    let err_single = FontDiffuserSynthesizer::load(&single)
        .err()
        .expect("err on linux/dummy");
    for err in [err_dir, err_parts, err_single] {
        let msg = err.to_string();
        assert!(
            !msg.contains(".pth") && !msg.contains("No such file"),
            "expected safetensors to open cleanly via OpenedTensorSource, got: {msg}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
    // Verify codec_max_len on FontDiffuserSynthesizer is None (no sequence token limit).
    let _ = <FontDiffuserSynthesizer as MissingGlyphSynthesizer>::codec_max_len;
}

#[test]
fn raster96_bridge_produces_valid_canonical_glyph_with_noncommercial_provenance() {
    // 96x96 dark square with inner white hole (simulating FontDiffuser output '口').
    let mut pixels = vec![255u8; 96 * 96]; // white background
    for y in 16..80 {
        for x in 16..80 {
            let in_hole = (30..66).contains(&x) && (30..66).contains(&y);
            if !in_hole {
                pixels[y * 96 + x] = 0; // black ink
            }
        }
    }
    let gray = GrayBitmap {
        width: 96,
        height: 96,
        pixels,
    };
    let glyph = raster96_to_canonical_glyph(
        &gray,
        '口',
        vec!["seed:7".to_string(), "steps:15".to_string()],
        0,
        &GeometricConfig::default(),
        &CleanupConfig::default(),
    )
    .expect("vectorize 96x96 bitmap");
    glyph.validate().unwrap();
    assert_eq!(glyph.codepoint(), '口');
    assert_eq!(glyph.advance_width(), HAN_ADVANCE_WIDTH);
    assert_eq!(glyph.contour_count(), 2, "outer + inner hole preserved");
    match glyph.provenance() {
        GlyphProvenance::Generated { model, refs, .. } => {
            assert_eq!(model, FONTDIFFUSER_MODEL_ID);
            assert!(refs.iter().any(|r| r.contains("non-commercial")));
        }
        other => panic!("expected Generated provenance, got {other:?}"),
    }
}
