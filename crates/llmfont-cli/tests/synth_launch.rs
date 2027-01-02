use std::collections::BTreeMap;

use llmfont_cli::{
    resolve_synthesizer_target, AssetRecord, ResolvedSynthesizerTarget, SynthesizerLaunchRequest,
    WorkspaceOverrides, WorkspaceSession, EXTENDED_VAE_ASSET_PREFIX, FLOWVECFONT_ASSET_ID,
};
use llmfont_gen::{PROMOTION_PROMOTED, PROMOTION_STATUS_KEY};
use llmfont_mlx::{write_safetensors_atomic, DType, SafetensorsTensorWrite};
use tempfile::tempdir;

fn write_tiny_safetensors(path: &std::path::Path, meta: &BTreeMap<String, String>) {
    let bytes: Vec<u8> = [1.0f32].iter().flat_map(|v| v.to_le_bytes()).collect();
    write_safetensors_atomic(
        path,
        &[SafetensorsTensorWrite {
            name: "w",
            dtype: DType::Float32,
            shape: &[1],
            bytes: &bytes,
        }],
        meta,
    )
    .unwrap();
}

#[test]
fn resolve_synthesizer_target_handles_flowvecfont_and_promoted_extended_vae() {
    let tmp = tempdir().unwrap();
    let work = tmp.path().join("ws");
    let mut session = WorkspaceSession::open_writer(&work, WorkspaceOverrides::default()).unwrap();

    let fvf_path = tmp.path().join("fvf.safetensors");
    write_tiny_safetensors(&fvf_path, &BTreeMap::new());
    session
        .record_asset(&AssetRecord {
            asset_id: FLOWVECFONT_ASSET_ID.into(),
            kind: "model_safetensors_cache".into(),
            path: fvf_path.to_string_lossy().into_owned(),
            sha256: "a".repeat(64),
            version: None,
            license: None,
            metadata_json: None,
        })
        .unwrap();

    let t_base =
        resolve_synthesizer_target(Some(&session), &SynthesizerLaunchRequest::default()).unwrap();
    assert_eq!(t_base.codec_max_len(), Some(256));
    assert_eq!(t_base.model_name(), llmfont_gen::MODEL_ID_REF_XL);
    assert_eq!(t_base.model_hash(), "a".repeat(64));

    let ext_path = tmp.path().join("vae-512.safetensors");
    let mut meta = BTreeMap::new();
    meta.insert("max_len".into(), "512".into());
    meta.insert(PROMOTION_STATUS_KEY.into(), PROMOTION_PROMOTED.into());
    write_tiny_safetensors(&ext_path, &meta);
    session
        .record_asset(&AssetRecord {
            asset_id: format!("{EXTENDED_VAE_ASSET_PREFIX}512"),
            kind: "model_fvf_vae_ext_promoted".into(),
            path: ext_path.to_string_lossy().into_owned(),
            sha256: "b".repeat(64),
            version: None,
            license: None,
            metadata_json: None,
        })
        .unwrap();

    let t_ext =
        resolve_synthesizer_target(Some(&session), &SynthesizerLaunchRequest::default()).unwrap();
    assert_eq!(t_ext.codec_max_len(), Some(512));
    assert!(t_ext.model_hash().starts_with(&format!("{}:ext:", "a".repeat(64))));
    assert!(matches!(
        t_ext,
        ResolvedSynthesizerTarget::FlowVecFont {
            extended_vae: Some(_),
            ..
        }
    ));
}

#[cfg(feature = "fontdiffuser")]
#[test]
fn fontdiffuser_launcher_prefers_cached_safetensors_parts_and_falls_back_to_dir() {
    use llmfont_cli::assets::FONTDIFFUSER_ASSET_PREFIX;
    use llmfont_cli::{load_synthesizer, GeneratorChoice};
    use llmfont_pathops::CleanupConfig;

    let tmp = tempdir().unwrap();
    let work = tmp.path().join("ws-fd");
    let fd_dir = tmp.path().join("fd-dir");
    std::fs::create_dir_all(&fd_dir).unwrap();
    std::fs::write(fd_dir.join("unet.pth"), b"fallback-dir").unwrap();

    let mut session = WorkspaceSession::open_writer(&work, WorkspaceOverrides::default()).unwrap();
    let mut cached_paths = Vec::new();
    for (idx, part) in ["content_encoder", "style_encoder", "unet"].iter().enumerate() {
        let p = tmp.path().join(format!("cached-{part}.safetensors"));
        write_tiny_safetensors(&p, &BTreeMap::new());
        session
            .record_asset(&AssetRecord {
                asset_id: format!("{FONTDIFFUSER_ASSET_PREFIX}{part}"),
                kind: "model_fontdiffuser_opt_in".into(),
                path: p.to_string_lossy().into_owned(),
                sha256: format!("{idx}").repeat(64),
                version: None,
                license: None,
                metadata_json: None,
            })
            .unwrap();
        cached_paths.push(p);
    }

    let req = SynthesizerLaunchRequest {
        generator: GeneratorChoice::FontDiffuser,
        fontdiffuser_dir: Some(&fd_dir),
        ..SynthesizerLaunchRequest::default()
    };
    let target = resolve_synthesizer_target(Some(&session), &req).unwrap();
    assert_eq!(target.codec_max_len(), None);
    assert_eq!(target.model_name(), llmfont_gen::fontdiffuser::FONTDIFFUSER_MODEL_ID);
    assert_eq!(
        target,
        ResolvedSynthesizerTarget::FontDiffuserParts {
            content_encoder: cached_paths[0].clone(),
            style_encoder: cached_paths[1].clone(),
            unet: cached_paths[2].clone(),
            model_name: llmfont_gen::fontdiffuser::FONTDIFFUSER_MODEL_ID,
            model_hash: target.model_hash().to_string(),
        }
    );

    // Calling load_synthesizer on the 1-tensor cached stubs routes through `load_parts`
    // (failing on MLX Linux boundary or tensor-name/count mismatch rather than touching `fd_dir`).
    let err = match load_synthesizer(&target, CleanupConfig::default()) {
        Ok(_) => panic!("expected load_parts error on 1-tensor stub"),
        Err(e) => e,
    };
    let msg = err.to_string();
    assert!(
        msg.contains("content_encoder")
            || msg.contains("missing")
            || msg.contains("tensor")
            || msg.contains("unsupported on platform"),
        "unexpected error from load_parts: {msg}"
    );
    assert!(
        !msg.contains("fd-dir"),
        "cached FontDiffuserParts must not touch fallback dir: {msg}"
    );

    // Removing one cached part forces clean fallback to `fontdiffuser_dir`.
    std::fs::remove_file(&cached_paths[2]).unwrap();
    let fallback = resolve_synthesizer_target(Some(&session), &req).unwrap();
    assert!(matches!(
        fallback,
        ResolvedSynthesizerTarget::FontDiffuserDir { ref dir, .. } if dir == &fd_dir
    ));
}
