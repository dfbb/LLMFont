use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use llmfont_core::{ReadOnlyFont, TargetCharset};
use llmfont_kage::GlyphWikiIndex;
use llmfont_mlx::{compute_asset_hash, SafetensorsAsset, SafetensorsCache};
use llmfont_ttf::{NotoBundle, NotoFontSlot, StylePairing};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::cache::{atomic_write_bytes, sha256_file_streaming, temp_sibling_path, validate_sha256_hex};
use crate::error::{CliError, CliResult};
use crate::store::{AssetRecord, WorkspaceStore};

pub const NOTO_ASSET_ID: &str = "noto:bundle";
pub const GLYPHWIKI_ASSET_ID: &str = "glyphwiki:gbk-closure";
pub const FLOWVECFONT_ASSET_ID: &str = "model:flowvecfont-ref-xl";
pub const STARVECTOR_ASSET_ID: &str = "model:starvector-8b";
#[cfg(feature = "fontdiffuser")]
pub const FONTDIFFUSER_ASSET_PREFIX: &str = "model:fontdiffuser:";
pub const OFFICIAL_NOTO_SOURCE_URL: &str =
    "https://github.com/notofonts/notofonts.github.io/tree/main/fonts";
pub const REQUIRED_NOTO_LICENSE: &str = "OFL-1.1";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NotoPinPackage {
    pub version: String,
    pub license: String,
    pub sha256: String,
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub ofl_notice: Option<String>,
}

/// Compatible with `llmfont_ttf::NotoBundle::from_dir` (top-level slot strings)
/// while carrying pinned version, OFL-1.1 license, and SHA-256 metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NotoPinManifest {
    pub serif_sc: String,
    pub sans_sc: String,
    pub serif: String,
    pub sans: String,
    pub symbols: String,
    pub packages: BTreeMap<String, NotoPinPackage>,
}

impl NotoPinManifest {
    pub fn filename_for(&self, slot: NotoFontSlot) -> &str {
        match slot {
            NotoFontSlot::SerifSc => &self.serif_sc,
            NotoFontSlot::SansSc => &self.sans_sc,
            NotoFontSlot::Serif => &self.serif,
            NotoFontSlot::Sans => &self.sans,
            NotoFontSlot::Symbols => &self.symbols,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct StagedNotoManifest {
    serif_sc: String,
    sans_sc: String,
    serif: String,
    sans: String,
    symbols: String,
    packages: BTreeMap<String, NotoPinPackage>,
    fallback_coverage_count: usize,
    include_cp936_euro: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NotoPrepareReport {
    pub manifest_path: PathBuf,
    pub manifest_sha256: String,
    pub fallback_coverage_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlyphWikiPrepareReport {
    pub index_path: PathBuf,
    pub sha256: String,
    pub han_covered: usize,
    pub indexed_entries: usize,
    pub pinned_versions_found: usize,
}

#[derive(Debug, Clone, Default)]
pub struct ModelPaths {
    pub flowvecfont_ckpt: Option<PathBuf>,
    pub starvector_dir: Option<PathBuf>,
    #[cfg(feature = "fontdiffuser")]
    pub fontdiffuser_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelPrepareReport {
    pub flowvecfont_cached_path: Option<PathBuf>,
    pub flowvecfont_cache_key: Option<String>,
    pub flowvecfont_cache_hit: bool,
    pub starvector_sha256: Option<String>,
    pub starvector_shard_count: usize,
    pub starvector_tensor_count: usize,
    #[cfg(feature = "fontdiffuser")]
    pub fontdiffuser_cached_files: Vec<String>,
}

/// Network boundary for online asset downloads (disabled under `--offline`).
pub trait AssetFetcher {
    fn fetch_to_file(&self, url: &str, dest: &Path) -> CliResult<()>;
}

/// Default blocking HTTPS fetcher powered by `reqwest` + `rustls`.
pub struct ReqwestFetcher;

impl AssetFetcher for ReqwestFetcher {
    fn fetch_to_file(&self, url: &str, dest: &Path) -> CliResult<()> {
        let client = reqwest::blocking::Client::builder()
            .build()
            .map_err(|e| CliError::Io(std::io::Error::other(e.to_string())))?;
        let mut resp = client
            .get(url)
            .send()
            .map_err(|e| CliError::AssetVerification {
                asset: url.to_string(),
                reason: format!("download failed: {e}"),
            })?;
        if !resp.status().is_success() {
            return Err(CliError::AssetVerification {
                asset: url.to_string(),
                reason: format!("HTTP {} fetching asset", resp.status()),
            });
        }
        let tmp = temp_sibling_path(dest);
        let res = (|| -> CliResult<()> {
            let mut file = File::create(&tmp)?;
            resp.copy_to(&mut file)
                .map_err(|e| std::io::Error::other(e.to_string()))?;
            file.sync_all()?;
            Ok(())
        })();
        match res {
            Ok(()) => {
                fs::rename(&tmp, dest)?;
                Ok(())
            }
            Err(err) => {
                let _ = fs::remove_file(&tmp);
                Err(err)
            }
        }
    }
}

/// Provision, SHA-256-verify, OFL-1.1-verify, and `cmap`-coverage-check the five Noto fallback assets.
pub fn prepare_noto_bundle(
    store: &mut WorkspaceStore,
    assets_dir: Option<&Path>,
    noto_pins_path: Option<&Path>,
    offline: bool,
    pairing: StylePairing,
    charset: &TargetCharset,
    fetcher: &dyn AssetFetcher,
) -> CliResult<NotoPrepareReport> {
    let manifest_src = match (assets_dir, noto_pins_path, offline) {
        (Some(dir), _, _) => {
            let p = dir.join("noto-manifest.json");
            if !p.is_file() {
                return Err(CliError::AssetVerification {
                    asset: NOTO_ASSET_ID.into(),
                    reason: format!("missing pinned manifest {}", p.display()),
                });
            }
            p
        }
        (None, _, true) => {
            return Err(CliError::OfflineViolation(
                "Noto bundle cannot be fetched in --offline mode; pass --assets-dir with pinned noto-manifest.json".into(),
            ));
        }
        (None, Some(pins), false) => pins.to_path_buf(),
        (None, None, false) => {
            return Err(CliError::Input(format!(
                "online Noto fetch requires --noto-pins <manifest.json> with verified SHA-256 digests sourced from {OFFICIAL_NOTO_SOURCE_URL}"
            )));
        }
    };

    let raw_manifest = fs::read_to_string(&manifest_src)?;
    let pin_manifest: NotoPinManifest = serde_json::from_str(&raw_manifest).map_err(|e| {
        CliError::AssetVerification {
            asset: NOTO_ASSET_ID.into(),
            reason: format!("invalid noto-manifest.json: {e}"),
        }
    })?;
    validate_pin_manifest(&pin_manifest)?;

    let noto_dir = store.work_dir().join("assets").join("noto");
    fs::create_dir_all(&noto_dir)?;

    let mut loaded_fonts = BTreeMap::new();
    let mut copied_notices = Vec::new();

    for slot in NotoFontSlot::ALL {
        let key = slot.manifest_key();
        let pkg = &pin_manifest.packages[key];
        let filename = pin_manifest.filename_for(slot);
        let dest = noto_dir.join(filename);
        let tmp = temp_sibling_path(&dest);

        if let Some(src_dir) = assets_dir {
            let src = src_dir.join(filename);
            if !src.is_file() {
                return Err(CliError::AssetVerification {
                    asset: slot.asset_name().into(),
                    reason: format!("missing font file {}", src.display()),
                });
            }
            fs::copy(&src, &tmp)?;
        } else {
            let url = pkg.url.as_deref().ok_or_else(|| CliError::AssetVerification {
                asset: slot.asset_name().into(),
                reason: "missing download url in noto pin manifest".into(),
            })?;
            fetcher.fetch_to_file(url, &tmp)?;
        }

        let (_, actual_sha) = sha256_file_streaming(&tmp)?;
        let expected_sha = pkg.sha256.to_ascii_lowercase();
        if actual_sha != expected_sha {
            let _ = fs::remove_file(&tmp);
            return Err(CliError::AssetVerification {
                asset: slot.asset_name().into(),
                reason: format!("SHA-256 mismatch (expected {expected_sha}, got {actual_sha})"),
            });
        }
        fs::rename(&tmp, &dest)?;

        let font = ReadOnlyFont::from_path(&dest).map_err(|e| CliError::AssetVerification {
            asset: slot.asset_name().into(),
            reason: format!("invalid font binary: {e}"),
        })?;
        loaded_fonts.insert(slot, font);

        if let Some(notice_name) = &pkg.ofl_notice {
            validate_safe_filename(notice_name, "ofl_notice")?;
            if let Some(src_dir) = assets_dir {
                let src_notice = src_dir.join(notice_name);
                if !src_notice.is_file() {
                    return Err(CliError::AssetVerification {
                        asset: slot.asset_name().into(),
                        reason: format!("missing OFL notice file {}", src_notice.display()),
                    });
                }
                let notice_bytes = fs::read(&src_notice)?;
                atomic_write_bytes(&noto_dir.join(notice_name), &notice_bytes)?;
                if !copied_notices.contains(notice_name) {
                    copied_notices.push(notice_name.clone());
                }
            }
        }
    }

    // Write fallback OFL notice summary if no external OFL notice files were staged.
    if copied_notices.is_empty() {
        let mut summary = String::from("SIL Open Font License 1.1 (OFL-1.1) Notices\n");
        for slot in NotoFontSlot::ALL {
            let pkg = &pin_manifest.packages[slot.manifest_key()];
            summary.push_str(&format!(
                "- {} v{} ({}) sha256={}\n",
                slot.asset_name(),
                pkg.version,
                pkg.license,
                pkg.sha256
            ));
        }
        atomic_write_bytes(&noto_dir.join("OFL-NOTICES.txt"), summary.as_bytes())?;
    }

    // Pre-flight cmap check BEFORE writing manifest or committing SQLite asset state.
    let bundle = NotoBundle::from_fonts(pairing, loaded_fonts);
    let coverage = bundle
        .verify_fallback_coverage(charset)
        .map_err(|e| CliError::AssetVerification {
            asset: NOTO_ASSET_ID.into(),
            reason: format!("Fallback Symbol cmap coverage failed: {e}"),
        })?;

    let staged = StagedNotoManifest {
        serif_sc: pin_manifest.serif_sc,
        sans_sc: pin_manifest.sans_sc,
        serif: pin_manifest.serif,
        sans: pin_manifest.sans,
        symbols: pin_manifest.symbols,
        packages: pin_manifest.packages,
        fallback_coverage_count: coverage.len(),
        include_cp936_euro: charset.manifest().include_cp936_euro,
    };
    let manifest_bytes = serde_json::to_vec_pretty(&staged)?;
    let manifest_sha256 = hex::encode(Sha256::digest(&manifest_bytes));
    let manifest_path = noto_dir.join("noto-manifest.json");
    atomic_write_bytes(&manifest_path, &manifest_bytes)?;

    store.record_asset(&AssetRecord {
        asset_id: NOTO_ASSET_ID.into(),
        kind: "noto_bundle".into(),
        path: manifest_path.to_string_lossy().into_owned(),
        sha256: manifest_sha256.clone(),
        version: Some("pinned-ofl-1.1".into()),
        license: Some(REQUIRED_NOTO_LICENSE.into()),
        metadata_json: Some(serde_json::json!({
            "fallback_coverage_count": coverage.len(),
            "source_url": OFFICIAL_NOTO_SOURCE_URL,
        }).to_string()),
    })?;

    Ok(NotoPrepareReport {
        manifest_path,
        manifest_sha256,
        fallback_coverage_count: coverage.len(),
    })
}

/// Compile and atomically cache the compact GlyphWiki GBK recursive-closure index.
pub fn prepare_glyphwiki_index(
    store: &mut WorkspaceStore,
    dump_newest: &Path,
    dump_all_versions: Option<&Path>,
    charset: &TargetCharset,
) -> CliResult<GlyphWikiPrepareReport> {
    if !dump_newest.is_file() {
        return Err(CliError::AssetVerification {
            asset: GLYPHWIKI_ASSET_ID.into(),
            reason: format!("missing GlyphWiki dump {}", dump_newest.display()),
        });
    }
    let index = GlyphWikiIndex::compile_from_dumps(dump_newest, dump_all_versions, charset)?;
    let diag = index.diagnostics();
    if !diag.han_missing.is_empty() {
        return Err(CliError::AssetVerification {
            asset: GLYPHWIKI_ASSET_ID.into(),
            reason: format!(
                "GlyphWiki dump is missing {} required Han characters (first: {})",
                diag.han_missing.len(),
                diag.han_missing[0]
            ),
        });
    }
    if !diag.missing_pinned_versions.is_empty() {
        return Err(CliError::AssetVerification {
            asset: GLYPHWIKI_ASSET_ID.into(),
            reason: format!(
                "missing {} pinned @<N> GlyphWiki versions (first: {}); pass --glyphwiki-all-versions",
                diag.missing_pinned_versions.len(),
                diag.missing_pinned_versions[0]
            ),
        });
    }

    let index_path = store
        .work_dir()
        .join("assets")
        .join("glyphwiki")
        .join("gbk-closure.kidx");
    if let Some(parent) = index_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = temp_sibling_path(&index_path);
    index.save_to_path(&tmp)?;
    fs::rename(&tmp, &index_path)?;

    let (_, sha256) = sha256_file_streaming(&index_path)?;
    store.record_asset(&AssetRecord {
        asset_id: GLYPHWIKI_ASSET_ID.into(),
        kind: "glyphwiki_index".into(),
        path: index_path.to_string_lossy().into_owned(),
        sha256: sha256.clone(),
        version: Some("gbk-closure-v1".into()),
        license: Some("GlyphWiki".into()),
        metadata_json: Some(serde_json::json!({
            "han_covered": diag.han_covered,
            "indexed_entries": diag.indexed_entries,
            "pinned_versions_found": diag.pinned_versions_found.len(),
            "all_versions_source_present": diag.all_versions_source_present,
        }).to_string()),
    })?;

    Ok(GlyphWikiPrepareReport {
        index_path,
        sha256,
        han_covered: diag.han_covered,
        indexed_entries: diag.indexed_entries,
        pinned_versions_found: diag.pinned_versions_found.len(),
    })
}

/// Validate and cache active model checkpoints (`FlowVecFont-REF/XL` and `StarVector-8B`).
/// `FontDiffuser` `.pth` files are completely ignored unless compiled with `--features fontdiffuser`
/// and explicitly passed.
pub fn prepare_model_assets(
    store: &mut WorkspaceStore,
    paths: &ModelPaths,
) -> CliResult<ModelPrepareReport> {
    let mut report = ModelPrepareReport::default();
    let st_cache = SafetensorsCache::new(store.work_dir().join("cache").join("safetensors"));

    if let Some(ckpt_path) = &paths.flowvecfont_ckpt {
        if !ckpt_path.is_file() {
            return Err(CliError::AssetVerification {
                asset: FLOWVECFONT_ASSET_ID.into(),
                reason: format!("missing checkpoint {}", ckpt_path.display()),
            });
        }
        let cached = st_cache.ensure_checkpoint_cached(ckpt_path)?;
        store.record_asset(&AssetRecord {
            asset_id: FLOWVECFONT_ASSET_ID.into(),
            kind: "model_safetensors_cache".into(),
            path: cached.path.to_string_lossy().into_owned(),
            sha256: cached.cache_key.clone(),
            version: Some("ref-xl".into()),
            license: Some("MIT/Apache-2.0".into()),
            metadata_json: Some(serde_json::json!({
                "source_ckpt": ckpt_path,
                "tensor_count": cached.tensor_count,
                "cache_hit": cached.cache_hit,
            }).to_string()),
        })?;
        report.flowvecfont_cached_path = Some(cached.path);
        report.flowvecfont_cache_key = Some(cached.cache_key);
        report.flowvecfont_cache_hit = cached.cache_hit;
    }

    if let Some(sv_dir) = &paths.starvector_dir {
        if !sv_dir.is_dir() {
            return Err(CliError::AssetVerification {
                asset: STARVECTOR_ASSET_ID.into(),
                reason: format!("missing StarVector directory {}", sv_dir.display()),
            });
        }
        let asset = SafetensorsAsset::open(sv_dir)?;
        let shard_count = asset.shard_count();
        let tensor_count = asset.tensor_names().len();
        let sha256 = compute_asset_hash(sv_dir)?;
        store.record_asset(&AssetRecord {
            asset_id: STARVECTOR_ASSET_ID.into(),
            kind: "model_sharded_safetensors".into(),
            path: sv_dir.to_string_lossy().into_owned(),
            sha256: sha256.clone(),
            version: Some("8b-im2svg".into()),
            license: Some("Apache-2.0".into()),
            metadata_json: Some(serde_json::json!({
                "shard_count": shard_count,
                "tensor_count": tensor_count,
            }).to_string()),
        })?;
        report.starvector_sha256 = Some(sha256);
        report.starvector_shard_count = shard_count;
        report.starvector_tensor_count = tensor_count;
    }

    #[cfg(feature = "fontdiffuser")]
    if let Some(fd_dir) = &paths.fontdiffuser_dir {
        if !fd_dir.is_dir() {
            return Err(CliError::AssetVerification {
                asset: "model:fontdiffuser".into(),
                reason: format!("missing FontDiffuser dir {}", fd_dir.display()),
            });
        }
        let mut pth_files = Vec::new();
        for entry in fs::read_dir(fd_dir)? {
            let p = entry?.path();
            if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("pth") {
                pth_files.push(p);
            }
        }
        pth_files.sort();
        for p in pth_files {
            let name = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("ckpt")
                .to_string();
            let cached = st_cache.ensure_checkpoint_cached(&p)?;
            store.record_asset(&AssetRecord {
                asset_id: format!("{FONTDIFFUSER_ASSET_PREFIX}{name}"),
                kind: "model_fontdiffuser_opt_in".into(),
                path: cached.path.to_string_lossy().into_owned(),
                sha256: cached.cache_key,
                version: Some("opt-in".into()),
                license: Some("non-commercial-opt-in".into()),
                metadata_json: Some(serde_json::json!({
                    "source_pth": p,
                    "tensor_count": cached.tensor_count,
                }).to_string()),
            })?;
            report.fontdiffuser_cached_files.push(name);
        }
    }

    Ok(report)
}

/// Strictly verify the staged Noto bundle (manifest SHA-256, font SHA-256s, OFL-1.1, and cmap coverage).
pub fn verify_and_load_noto_bundle(
    store: &WorkspaceStore,
    pairing: StylePairing,
    charset: &TargetCharset,
) -> CliResult<NotoBundle> {
    let rec = store
        .get_asset(NOTO_ASSET_ID)?
        .ok_or_else(|| CliError::AssetVerification {
            asset: NOTO_ASSET_ID.into(),
            reason: "Noto bundle has not been prepared; run `llmfont prepare`".into(),
        })?;
    let manifest_path = PathBuf::from(&rec.path);
    if !manifest_path.is_file() {
        return Err(CliError::AssetVerification {
            asset: NOTO_ASSET_ID.into(),
            reason: format!("missing staged manifest {}", manifest_path.display()),
        });
    }
    let (_, manifest_sha) = sha256_file_streaming(&manifest_path)?;
    if manifest_sha != rec.sha256 {
        return Err(CliError::AssetVerification {
            asset: NOTO_ASSET_ID.into(),
            reason: "staged noto-manifest.json digest mismatch".into(),
        });
    }

    let raw = fs::read_to_string(&manifest_path)?;
    let pin_manifest: NotoPinManifest =
        serde_json::from_str(&raw).map_err(|e| CliError::AssetVerification {
            asset: NOTO_ASSET_ID.into(),
            reason: format!("corrupt noto-manifest.json: {e}"),
        })?;
    validate_pin_manifest(&pin_manifest)?;

    let noto_dir = manifest_path
        .parent()
        .ok_or_else(|| CliError::AssetVerification {
            asset: NOTO_ASSET_ID.into(),
            reason: "noto-manifest.json has no parent directory".into(),
        })?;
    for slot in NotoFontSlot::ALL {
        let pkg = &pin_manifest.packages[slot.manifest_key()];
        let font_path = noto_dir.join(pin_manifest.filename_for(slot));
        if !font_path.is_file() {
            return Err(CliError::AssetVerification {
                asset: slot.asset_name().into(),
                reason: format!("missing staged font {}", font_path.display()),
            });
        }
        let (_, actual_sha) = sha256_file_streaming(&font_path)?;
        if actual_sha != pkg.sha256.to_ascii_lowercase() {
            return Err(CliError::AssetVerification {
                asset: slot.asset_name().into(),
                reason: format!(
                    "staged font tampered (expected {}, got {actual_sha})",
                    pkg.sha256
                ),
            });
        }
    }

    let bundle = NotoBundle::from_dir(noto_dir, pairing)?;
    bundle
        .verify_fallback_coverage(charset)
        .map_err(|e| CliError::AssetVerification {
            asset: NOTO_ASSET_ID.into(),
            reason: format!("Fallback Symbol cmap coverage failed: {e}"),
        })?;
    Ok(bundle)
}

/// Offline pre-flight checking Noto bundle, GlyphWiki index, and any registered active model assets.
pub fn verify_offline_preflight(
    store: &WorkspaceStore,
    pairing: StylePairing,
    charset: &TargetCharset,
) -> CliResult<()> {
    let _ = verify_and_load_noto_bundle(store, pairing, charset)?;

    let gw_rec = store
        .get_asset(GLYPHWIKI_ASSET_ID)?
        .ok_or_else(|| CliError::AssetVerification {
            asset: GLYPHWIKI_ASSET_ID.into(),
            reason: "GlyphWiki index has not been prepared; run `llmfont prepare`".into(),
        })?;
    let gw_path = Path::new(&gw_rec.path);
    if !gw_path.is_file() {
        return Err(CliError::AssetVerification {
            asset: GLYPHWIKI_ASSET_ID.into(),
            reason: format!("missing GlyphWiki index {}", gw_path.display()),
        });
    }
    let (_, gw_sha) = sha256_file_streaming(gw_path)?;
    if gw_sha != gw_rec.sha256 {
        return Err(CliError::AssetVerification {
            asset: GLYPHWIKI_ASSET_ID.into(),
            reason: "GlyphWiki index SHA-256 mismatch".into(),
        });
    }
    let _ = GlyphWikiIndex::load_from_path(gw_path)?;

    if let Some(fvf) = store.get_asset(FLOWVECFONT_ASSET_ID)? {
        let p = Path::new(&fvf.path);
        if !p.is_file() {
            return Err(CliError::AssetVerification {
                asset: FLOWVECFONT_ASSET_ID.into(),
                reason: format!("missing cached safetensors {}", p.display()),
            });
        }
        let meta_path = p.with_file_name(format!("{}.meta.json", fvf.sha256));
        if meta_path.is_file() {
            let meta_val: serde_json::Value = serde_json::from_slice(&fs::read(&meta_path)?)?;
            if let Some(expected_sha) = meta_val.get("cache_sha256").and_then(|v| v.as_str()) {
                let (_, actual_sha) = sha256_file_streaming(p)?;
                if actual_sha != expected_sha {
                    return Err(CliError::AssetVerification {
                        asset: FLOWVECFONT_ASSET_ID.into(),
                        reason: format!(
                            "cached safetensors SHA-256 mismatch (expected {expected_sha}, got {actual_sha})"
                        ),
                    });
                }
            }
        }
        let _ = SafetensorsAsset::open(p)?;
    }

    if let Some(sv) = store.get_asset(STARVECTOR_ASSET_ID)? {
        let p = Path::new(&sv.path);
        let actual = compute_asset_hash(p)?;
        if actual != sv.sha256 {
            return Err(CliError::AssetVerification {
                asset: STARVECTOR_ASSET_ID.into(),
                reason: "StarVector multi-shard SHA-256 mismatch".into(),
            });
        }
    }

    Ok(())
}

fn validate_pin_manifest(manifest: &NotoPinManifest) -> CliResult<()> {
    for slot in NotoFontSlot::ALL {
        let key = slot.manifest_key();
        let filename = manifest.filename_for(slot);
        validate_safe_filename(filename, key)?;
        let pkg = manifest.packages.get(key).ok_or_else(|| CliError::AssetVerification {
            asset: slot.asset_name().into(),
            reason: format!("missing package metadata for `{key}` in noto-manifest.json"),
        })?;
        if pkg.version.trim().is_empty() {
            return Err(CliError::AssetVerification {
                asset: slot.asset_name().into(),
                reason: "package version must not be empty".into(),
            });
        }
        if pkg.license != REQUIRED_NOTO_LICENSE {
            return Err(CliError::AssetVerification {
                asset: slot.asset_name().into(),
                reason: format!(
                    "expected license {REQUIRED_NOTO_LICENSE}, got `{}`",
                    pkg.license
                ),
            });
        }
        validate_sha256_hex(&pkg.sha256).map_err(|e| CliError::AssetVerification {
            asset: slot.asset_name().into(),
            reason: e.to_string(),
        })?;
    }
    Ok(())
}

fn validate_safe_filename(name: &str, field: &str) -> CliResult<()> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
    {
        return Err(CliError::AssetVerification {
            asset: field.into(),
            reason: format!("unsafe filename `{name}` in noto-manifest.json"),
        });
    }
    Ok(())
}
