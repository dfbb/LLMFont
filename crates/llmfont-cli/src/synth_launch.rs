use std::path::{Path, PathBuf};

use llmfont_gen::{FlowVecFontSynthesizer, MissingGlyphSynthesizer, MODEL_ID_REF_XL};
use llmfont_mlx::SafetensorsAsset;
use llmfont_pathops::CleanupConfig;

use crate::assets::FLOWVECFONT_ASSET_ID;
use crate::cache::sha256_file_streaming;
use crate::error::{CliError, CliResult};
use crate::session::WorkspaceSession;

#[cfg(feature = "fontdiffuser")]
use std::fs;
#[cfg(feature = "fontdiffuser")]
use sha2::{Digest, Sha256};
#[cfg(feature = "fontdiffuser")]
use crate::assets::FONTDIFFUSER_ASSET_PREFIX;
#[cfg(feature = "fontdiffuser")]
use crate::cli::GeneratorChoice;

#[cfg(feature = "fontdiffuser")]
const FONTDIFFUSER_PART_NAMES: [&str; 3] = ["content_encoder", "style_encoder", "unet"];

/// Unified launch request shared by `build`, `validate`, and `benchmark`.
#[derive(Debug, Clone, Default)]
pub struct SynthesizerLaunchRequest<'a> {
    pub flowvecfont_ckpt: Option<&'a Path>,
    pub extended_vae: Option<&'a Path>,
    #[cfg(feature = "fontdiffuser")]
    pub generator: GeneratorChoice,
    #[cfg(feature = "fontdiffuser")]
    pub fontdiffuser_dir: Option<&'a Path>,
}

/// Resolved synthesizer source metadata computed strictly before loading MLX weights.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolvedSynthesizerTarget {
    FlowVecFont {
        model_path: PathBuf,
        extended_vae: Option<PathBuf>,
        model_name: &'static str,
        model_hash: String,
        codec_max_len: usize,
    },
    #[cfg(feature = "fontdiffuser")]
    FontDiffuserParts {
        content_encoder: PathBuf,
        style_encoder: PathBuf,
        unet: PathBuf,
        model_name: &'static str,
        model_hash: String,
    },
    #[cfg(feature = "fontdiffuser")]
    FontDiffuserDir {
        dir: PathBuf,
        model_name: &'static str,
        model_hash: String,
    },
}

impl ResolvedSynthesizerTarget {
    pub fn model_name(&self) -> &'static str {
        match self {
            Self::FlowVecFont { model_name, .. } => model_name,
            #[cfg(feature = "fontdiffuser")]
            Self::FontDiffuserParts { model_name, .. }
            | Self::FontDiffuserDir { model_name, .. } => model_name,
        }
    }

    pub fn model_hash(&self) -> &str {
        match self {
            Self::FlowVecFont { model_hash, .. } => model_hash,
            #[cfg(feature = "fontdiffuser")]
            Self::FontDiffuserParts { model_hash, .. }
            | Self::FontDiffuserDir { model_hash, .. } => model_hash,
        }
    }

    /// Pure-Rust token limit matching the resolved synthesizer (`None` for raster-only models).
    pub fn codec_max_len(&self) -> Option<usize> {
        match self {
            Self::FlowVecFont { codec_max_len, .. } => Some(*codec_max_len),
            #[cfg(feature = "fontdiffuser")]
            Self::FontDiffuserParts { .. } | Self::FontDiffuserDir { .. } => None,
        }
    }
}

/// Resolve synthesizer weights, promoted extended VAE metadata, and cache-key identity
/// without loading model tensors into MLX/Metal.
///
/// Under `--features fontdiffuser`, prefers cached `<cache_key>.safetensors` parts recorded
/// under [`FONTDIFFUSER_ASSET_PREFIX`] by `prepare`, falling back to `fontdiffuser_dir`.
pub fn resolve_synthesizer_target(
    session: Option<&WorkspaceSession>,
    req: &SynthesizerLaunchRequest<'_>,
) -> CliResult<ResolvedSynthesizerTarget> {
    #[cfg(feature = "fontdiffuser")]
    if req.generator == GeneratorChoice::FontDiffuser {
        if let Some(ws) = session {
            if let Some(parts) = resolve_cached_fontdiffuser_parts(ws)? {
                return Ok(parts);
            }
        }
        let fd_dir = req
            .fontdiffuser_dir
            .ok_or_else(|| CliError::AssetVerification {
                asset: "model:fontdiffuser".into(),
                reason: "prepare FontDiffuser assets or pass --fontdiffuser-dir with --generator fontdiffuser".into(),
            })?;
        return Ok(ResolvedSynthesizerTarget::FontDiffuserDir {
            dir: fd_dir.to_path_buf(),
            model_name: llmfont_gen::fontdiffuser::FONTDIFFUSER_MODEL_ID,
            model_hash: compute_dir_file_hash(fd_dir)?,
        });
    }

    let (model_path, base_hash) = match req.flowvecfont_ckpt {
        Some(path) => {
            let (_, sha) = sha256_file_streaming(path)?;
            (path.to_path_buf(), sha)
        }
        None => {
            let rec = session
                .and_then(|s| s.get_asset(FLOWVECFONT_ASSET_ID).ok().flatten())
                .ok_or_else(|| CliError::AssetVerification {
                    asset: FLOWVECFONT_ASSET_ID.into(),
                    reason: "FlowVecFont-REF/XL not prepared; run `llmfont prepare` or pass --flowvecfont-ckpt".into(),
                })?;
            (PathBuf::from(rec.path), rec.sha256)
        }
    };

    let extended_vae = if let Some(ext) = req.extended_vae {
        Some(ext.to_path_buf())
    } else if let Some(ws) = session {
        ws.resolve_promoted_extended_vae_path(None)?
    } else {
        None
    };

    let (model_hash, codec_max_len) = if let Some(ext_path) = &extended_vae {
        let (_, ext_sha) = sha256_file_streaming(ext_path)?;
        let ext_len = read_extended_vae_max_len(ext_path).unwrap_or(256);
        (format!("{base_hash}:ext:{ext_sha}"), ext_len.max(256))
    } else {
        (base_hash, 256)
    };

    Ok(ResolvedSynthesizerTarget::FlowVecFont {
        model_path,
        extended_vae,
        model_name: MODEL_ID_REF_XL,
        model_hash,
        codec_max_len,
    })
}

/// Load the concrete [`MissingGlyphSynthesizer`] described by `target`.
/// Prints the non-commercial `FontDiffuser` license notice exactly once on load.
pub fn load_synthesizer(
    target: &ResolvedSynthesizerTarget,
    cleanup_cfg: CleanupConfig,
) -> CliResult<Box<dyn MissingGlyphSynthesizer>> {
    match target {
        ResolvedSynthesizerTarget::FlowVecFont {
            model_path,
            extended_vae,
            ..
        } => Ok(Box::new(FlowVecFontSynthesizer::load(
            model_path,
            extended_vae.as_deref(),
            cleanup_cfg,
        )?)),
        #[cfg(feature = "fontdiffuser")]
        ResolvedSynthesizerTarget::FontDiffuserParts {
            content_encoder,
            style_encoder,
            unet,
            ..
        } => {
            eprintln!("{}", llmfont_gen::fontdiffuser::FONTDIFFUSER_LICENSE_NOTICE);
            Ok(Box::new(llmfont_gen::FontDiffuserSynthesizer::load_parts(
                content_encoder,
                style_encoder,
                unet,
            )?))
        }
        #[cfg(feature = "fontdiffuser")]
        ResolvedSynthesizerTarget::FontDiffuserDir { dir, .. } => {
            eprintln!("{}", llmfont_gen::fontdiffuser::FONTDIFFUSER_LICENSE_NOTICE);
            Ok(Box::new(llmfont_gen::FontDiffuserSynthesizer::load(dir)?))
        }
    }
}

/// Read `max_len` purely from a `.safetensors` header without loading MLX tensors.
pub(crate) fn read_extended_vae_max_len(path: &Path) -> Option<usize> {
    let asset = SafetensorsAsset::open(path).ok()?;
    asset.metadata().get("max_len")?.parse::<usize>().ok()
}

/// Compute expected `max_len` for `build` cold preflight without loading MLX tensors.
pub(crate) fn probe_codec_max_len(model_name: &str, extended_vae: Option<&Path>) -> Option<usize> {
    #[cfg(feature = "fontdiffuser")]
    if model_name == llmfont_gen::fontdiffuser::FONTDIFFUSER_MODEL_ID {
        return None;
    }
    let _ = model_name;
    let ext = extended_vae.and_then(read_extended_vae_max_len).unwrap_or(256);
    Some(ext.max(256))
}

#[cfg(feature = "fontdiffuser")]
fn resolve_cached_fontdiffuser_parts(
    session: &WorkspaceSession,
) -> CliResult<Option<ResolvedSynthesizerTarget>> {
    let mut paths = Vec::with_capacity(FONTDIFFUSER_PART_NAMES.len());
    let mut hasher = Sha256::new();
    hasher.update(b"fontdiffuser-parts-v1\0");
    for name in FONTDIFFUSER_PART_NAMES {
        let asset_id = format!("{FONTDIFFUSER_ASSET_PREFIX}{name}");
        let Some(rec) = session.get_asset(&asset_id)? else {
            return Ok(None);
        };
        let path = PathBuf::from(&rec.path);
        if !path.is_file() {
            return Ok(None);
        }
        hasher.update(name.as_bytes());
        hasher.update(b"\0");
        hasher.update(rec.sha256.as_bytes());
        hasher.update(b"\n");
        paths.push(path);
    }
    let mut iter = paths.into_iter();
    let content_encoder = iter.next().expect("checked 3 parts");
    let style_encoder = iter.next().expect("checked 3 parts");
    let unet = iter.next().expect("checked 3 parts");
    Ok(Some(ResolvedSynthesizerTarget::FontDiffuserParts {
        content_encoder,
        style_encoder,
        unet,
        model_name: llmfont_gen::fontdiffuser::FONTDIFFUSER_MODEL_ID,
        model_hash: hex::encode(hasher.finalize()),
    }))
}

#[cfg(feature = "fontdiffuser")]
fn compute_dir_file_hash(dir: &Path) -> CliResult<String> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(dir)? {
        let p = entry?.path();
        if p.is_file() {
            paths.push(p);
        }
    }
    paths.sort();
    let mut hasher = Sha256::new();
    for p in paths {
        let (len, sha) = sha256_file_streaming(&p)?;
        hasher.update(
            p.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .as_bytes(),
        );
        hasher.update(len.to_le_bytes());
        hasher.update(sha.as_bytes());
    }
    Ok(hex::encode(hasher.finalize()))
}
