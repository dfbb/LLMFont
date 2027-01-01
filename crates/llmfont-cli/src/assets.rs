use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use llmfont_core::{ReadOnlyFont, TargetCharset};
use llmfont_kage::GlyphWikiIndex;
use llmfont_mlx::{
    compute_asset_fingerprint, compute_asset_hash, compute_file_fingerprint, AssetFingerprint,
    FileFingerprint, SafetensorsAsset, SafetensorsCache,
};
use llmfont_ttf::{NotoBundle, NotoFontSlot, StylePairing};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::cache::{atomic_write_bytes, sha256_file_streaming, temp_sibling_path, validate_sha256_hex};
use crate::error::{CliError, CliResult};
use crate::session::WorkspaceSession;
use crate::store::AssetRecord;

pub const NOTO_ASSET_ID: &str = "noto:bundle";
pub const GLYPHWIKI_ASSET_ID: &str = "glyphwiki:gbk-closure";
pub const FLOWVECFONT_ASSET_ID: &str = "model:flowvecfont-ref-xl";
pub const STARVECTOR_ASSET_ID: &str = "model:starvector-8b";
pub const EXTENDED_VAE_ASSET_PREFIX: &str = "model:fvf-vae-ext:";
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

/// Compatible with `llmfont_ttf::NotoBundle::from_dir` (top-level slot strings,
/// reusing `llmfont_ttf::NotoPinManifest` for five required slots plus optional `math`)
/// while carrying pinned version, OFL-1.1 license, and SHA-256 metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NotoPinManifest {
    #[serde(flatten)]
    pub slots: llmfont_ttf::NotoPinManifest,
    pub packages: BTreeMap<String, NotoPinPackage>,
}

impl NotoPinManifest {
    pub fn filename_for(&self, slot: NotoFontSlot) -> Option<&str> {
        self.slots.filename_for(slot)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct StagedNotoManifest {
    #[serde(flatten)]
    pin: NotoPinManifest,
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
    session: &mut WorkspaceSession,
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

    let noto_dir = session.work_dir().join("assets").join("noto");
    fs::create_dir_all(&noto_dir)?;

    let mut loaded_fonts = BTreeMap::new();
    let mut copied_notices = Vec::new();
    let mut slot_fingerprints: BTreeMap<String, FileFingerprint> = BTreeMap::new();

    for slot in NotoFontSlot::ALL {
        let Some(filename) = pin_manifest.filename_for(slot) else {
            if slot.is_optional() {
                continue;
            }
            return Err(CliError::AssetVerification {
                asset: slot.asset_name().into(),
                reason: format!(
                    "missing required slot `{}` in noto-manifest.json",
                    slot.manifest_key()
                ),
            });
        };
        let key = slot.manifest_key();
        let pkg = &pin_manifest.packages[key];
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
        slot_fingerprints.insert(key.to_string(), compute_file_fingerprint(&dest)?);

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
            if pin_manifest.filename_for(slot).is_none() && slot.is_optional() {
                continue;
            }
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
    // NotoBundle::verify_fallback_coverage is the single source of truth for coverage.
    let bundle = NotoBundle::from_fonts(pairing, loaded_fonts);
    let coverage = bundle
        .verify_fallback_coverage(charset)
        .map_err(|e| CliError::AssetVerification {
            asset: NOTO_ASSET_ID.into(),
            reason: format!("Fallback Symbol cmap coverage failed: {e}"),
        })?;

    let staged = StagedNotoManifest {
        pin: pin_manifest,
        fallback_coverage_count: coverage.len(),
        include_cp936_euro: charset.manifest().include_cp936_euro,
    };
    let manifest_bytes = serde_json::to_vec_pretty(&staged)?;
    let manifest_sha256 = hex::encode(Sha256::digest(&manifest_bytes));
    let manifest_path = noto_dir.join("noto-manifest.json");
    atomic_write_bytes(&manifest_path, &manifest_bytes)?;
    let manifest_fp = compute_file_fingerprint(&manifest_path)?;

    session.record_asset(&AssetRecord {
        asset_id: NOTO_ASSET_ID.into(),
        kind: "noto_bundle".into(),
        path: manifest_path.to_string_lossy().into_owned(),
        sha256: manifest_sha256.clone(),
        version: Some("pinned-ofl-1.1".into()),
        license: Some(REQUIRED_NOTO_LICENSE.into()),
        metadata_json: Some(serde_json::json!({
            "fallback_coverage_count": coverage.len(),
            "source_url": OFFICIAL_NOTO_SOURCE_URL,
            "fingerprint": manifest_fp,
            "slot_fingerprints": slot_fingerprints,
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
    session: &mut WorkspaceSession,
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
    let source_dump_fp = compute_file_fingerprint(dump_newest)?;
    let all_versions_fp = dump_all_versions
        .map(compute_file_fingerprint)
        .transpose()?;
    let index_path = session
        .work_dir()
        .join("assets")
        .join("glyphwiki")
        .join("gbk-closure.kidx");

    // Perf #1: skip recompiling the 1.2 GB GlyphWiki dump when source + index fingerprints match.
    if index_path.is_file() {
        if let Some(existing) = session.get_asset(GLYPHWIKI_ASSET_ID)? {
            if let Some(meta) = parse_asset_metadata(existing.metadata_json.as_deref()) {
                let src_ok = meta
                    .get("source_dump_fingerprint")
                    .and_then(|v| serde_json::from_value::<FileFingerprint>(v.clone()).ok())
                    .is_some_and(|fp| fp == source_dump_fp);
                let all_ok = meta
                    .get("all_versions_fingerprint")
                    .and_then(|v| serde_json::from_value::<Option<FileFingerprint>>(v.clone()).ok())
                    .is_some_and(|fp| fp == all_versions_fp);
                if src_ok
                    && all_ok
                    && existing.path == index_path.to_string_lossy()
                    && asset_fingerprint_matches(&existing, &index_path)
                {
                    return Ok(GlyphWikiPrepareReport {
                        index_path,
                        sha256: existing.sha256,
                        han_covered: meta
                            .get("han_covered")
                            .and_then(serde_json::Value::as_u64)
                            .unwrap_or(0) as usize,
                        indexed_entries: meta
                            .get("indexed_entries")
                            .and_then(serde_json::Value::as_u64)
                            .unwrap_or(0) as usize,
                        pinned_versions_found: meta
                            .get("pinned_versions_found")
                            .and_then(serde_json::Value::as_u64)
                            .unwrap_or(0) as usize,
                    });
                }
            }
        }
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

    let index_path = session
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
    let index_fp = compute_asset_fingerprint(&index_path)?;
    session.record_asset(&AssetRecord {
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
            "fingerprint": index_fp,
            "source_dump_fingerprint": source_dump_fp,
            "all_versions_fingerprint": all_versions_fp,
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
    session: &mut WorkspaceSession,
    paths: &ModelPaths,
) -> CliResult<ModelPrepareReport> {
    let mut report = ModelPrepareReport::default();
    let st_cache = SafetensorsCache::new(session.work_dir().join("cache").join("safetensors"));

    if let Some(ckpt_path) = &paths.flowvecfont_ckpt {
        if !ckpt_path.is_file() {
            return Err(CliError::AssetVerification {
                asset: FLOWVECFONT_ASSET_ID.into(),
                reason: format!("missing checkpoint {}", ckpt_path.display()),
            });
        }
        let cached = st_cache.ensure_checkpoint_cached(ckpt_path)?;
        let fvf_fp = compute_asset_fingerprint(&cached.path)?;
        session.record_asset(&AssetRecord {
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
                "fingerprint": fvf_fp,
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
        let sv_fp = compute_asset_fingerprint(sv_dir)?;
        let existing_sv = session.get_asset(STARVECTOR_ASSET_ID)?;
        let reuse_sv = existing_sv.as_ref().and_then(|rec| {
            let meta = parse_asset_metadata(rec.metadata_json.as_deref())?;
            let stored_fp: AssetFingerprint =
                serde_json::from_value(meta.get("fingerprint")?.clone()).ok()?;
            if rec.path != sv_dir.to_string_lossy() || stored_fp != sv_fp {
                return None;
            }
            let verified = SafetensorsAsset::verify_metadata_only(sv_dir).ok()?;
            Some((rec.sha256.clone(), verified.shard_count, verified.tensor_count))
        });

        let (sha256, shard_count, tensor_count) = if let Some(cached) = reuse_sv {
            cached
        } else {
            let verified = SafetensorsAsset::verify_metadata_only(sv_dir)?;
            let sha256 = compute_asset_hash(sv_dir)?;
            session.record_asset(&AssetRecord {
                asset_id: STARVECTOR_ASSET_ID.into(),
                kind: "model_sharded_safetensors".into(),
                path: sv_dir.to_string_lossy().into_owned(),
                sha256: sha256.clone(),
                version: Some("8b-im2svg".into()),
                license: Some("Apache-2.0".into()),
                metadata_json: Some(serde_json::json!({
                    "shard_count": verified.shard_count,
                    "tensor_count": verified.tensor_count,
                    "fingerprint": sv_fp,
                }).to_string()),
            })?;
            (sha256, verified.shard_count, verified.tensor_count)
        };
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
            session.record_asset(&AssetRecord {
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
    session: &WorkspaceSession,
    pairing: StylePairing,
    charset: &TargetCharset,
) -> CliResult<NotoBundle> {
    let rec = session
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
    let meta_val = parse_asset_metadata(rec.metadata_json.as_deref());
    let manifest_fp_ok = meta_val
        .as_ref()
        .and_then(|v| v.get("fingerprint"))
        .and_then(|v| serde_json::from_value::<FileFingerprint>(v.clone()).ok())
        .is_some_and(|expected| {
            compute_file_fingerprint(&manifest_path).is_ok_and(|actual| actual == expected)
        });
    if !manifest_fp_ok {
        let (_, manifest_sha) = sha256_file_streaming(&manifest_path)?;
        if manifest_sha != rec.sha256 {
            return Err(CliError::AssetVerification {
                asset: NOTO_ASSET_ID.into(),
                reason: "staged noto-manifest.json digest mismatch".into(),
            });
        }
    }

    let raw = fs::read_to_string(&manifest_path)?;
    let pin_manifest: NotoPinManifest =
        serde_json::from_str(&raw).map_err(|e| CliError::AssetVerification {
            asset: NOTO_ASSET_ID.into(),
            reason: format!("corrupt noto-manifest.json: {e}"),
        })?;
    validate_pin_manifest(&pin_manifest)?;

    let slot_fps: Option<BTreeMap<String, FileFingerprint>> = meta_val
        .as_ref()
        .and_then(|v| v.get("slot_fingerprints"))
        .and_then(|v| serde_json::from_value(v.clone()).ok());

    let noto_dir = manifest_path
        .parent()
        .ok_or_else(|| CliError::AssetVerification {
            asset: NOTO_ASSET_ID.into(),
            reason: "noto-manifest.json has no parent directory".into(),
        })?;
    for slot in NotoFontSlot::ALL {
        let Some(filename) = pin_manifest.filename_for(slot) else {
            if slot.is_optional() {
                continue;
            }
            return Err(CliError::AssetVerification {
                asset: slot.asset_name().into(),
                reason: format!("missing required slot `{}`", slot.manifest_key()),
            });
        };
        let key = slot.manifest_key();
        let pkg = &pin_manifest.packages[key];
        let font_path = noto_dir.join(filename);
        if !font_path.is_file() {
            return Err(CliError::AssetVerification {
                asset: slot.asset_name().into(),
                reason: format!("missing staged font {}", font_path.display()),
            });
        }
        let fp_ok = slot_fps
            .as_ref()
            .and_then(|m| m.get(key))
            .is_some_and(|expected| {
                compute_file_fingerprint(&font_path).is_ok_and(|actual| &actual == expected)
            });
        if !fp_ok {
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

#[derive(Deserialize)]
struct CacheMetaManifest {
    #[serde(default)]
    schema_version: u32,
    source_hash: String,
    byte_len: u64,
    tensor_count: usize,
}

/// Mode-aware offline pre-flight: checks Noto bundle, GlyphWiki index, FlowVecFont, and
/// (when `require_starvector == true`) StarVector. Missing required asset records always fail.
/// Unchanged files skip GB-scale full SHA-256 recomputation while still running O(1)
/// `SafetensorsAsset::verify_metadata_only` and `{sha256}.meta.json` validation.
pub fn verify_offline_preflight_for_mode(
    session: &WorkspaceSession,
    pairing: StylePairing,
    charset: &TargetCharset,
    require_starvector: bool,
) -> CliResult<()> {
    let _ = verify_and_load_noto_bundle(session, pairing, charset)?;

    let gw_rec = session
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
    if !asset_fingerprint_matches(&gw_rec, gw_path) {
        let (_, gw_sha) = sha256_file_streaming(gw_path)?;
        if gw_sha != gw_rec.sha256 {
            return Err(CliError::AssetVerification {
                asset: GLYPHWIKI_ASSET_ID.into(),
                reason: "GlyphWiki index SHA-256 mismatch".into(),
            });
        }
        let _ = GlyphWikiIndex::load_from_path(gw_path)?;
    }

    let fvf = session
        .get_asset(FLOWVECFONT_ASSET_ID)?
        .ok_or_else(|| CliError::AssetVerification {
            asset: FLOWVECFONT_ASSET_ID.into(),
            reason: "FlowVecFont-REF/XL has not been prepared; run `llmfont prepare`".into(),
        })?;
    let fvf_path = Path::new(&fvf.path);
    let st_cache = SafetensorsCache::new(session.work_dir().join("cache").join("safetensors"));
    let expected_meta = session
        .work_dir()
        .join("cache")
        .join("safetensors")
        .join(format!("{}.meta.json", fvf.sha256));
    if fvf_path.is_file() && expected_meta.is_file() && asset_fingerprint_matches(&fvf, fvf_path) {
        let raw_meta = fs::read(&expected_meta)?;
        let manifest: CacheMetaManifest = serde_json::from_slice(&raw_meta).map_err(|e| {
            CliError::AssetVerification {
                asset: FLOWVECFONT_ASSET_ID.into(),
                reason: format!("invalid cached safetensors metadata: {e}"),
            }
        })?;
        let file_len = fs::metadata(fvf_path)?.len();
        if manifest.schema_version != 2
            || manifest.source_hash != fvf.sha256
            || manifest.byte_len != file_len
        {
            return Err(CliError::AssetVerification {
                asset: FLOWVECFONT_ASSET_ID.into(),
                reason: "cached safetensors metadata mismatch".into(),
            });
        }
        let verified = SafetensorsAsset::verify_metadata_only(fvf_path).map_err(|e| {
            CliError::AssetVerification {
                asset: FLOWVECFONT_ASSET_ID.into(),
                reason: e.to_string(),
            }
        })?;
        if verified.tensor_count != manifest.tensor_count {
            return Err(CliError::AssetVerification {
                asset: FLOWVECFONT_ASSET_ID.into(),
                reason: format!(
                    "cached safetensors tensor_count mismatch (expected {}, got {})",
                    manifest.tensor_count, verified.tensor_count
                ),
            });
        }
    } else {
        let status = st_cache.verify_cached(&fvf.sha256).map_err(|e| {
            CliError::AssetVerification {
                asset: FLOWVECFONT_ASSET_ID.into(),
                reason: e.to_string(),
            }
        })?;
        if status.path != fvf_path {
            return Err(CliError::AssetVerification {
                asset: FLOWVECFONT_ASSET_ID.into(),
                reason: format!(
                    "cached safetensors path mismatch (expected {}, got {})",
                    fvf.path,
                    status.path.display()
                ),
            });
        }
    }

    if require_starvector {
        let sv = session
            .get_asset(STARVECTOR_ASSET_ID)?
            .ok_or_else(|| CliError::AssetVerification {
                asset: STARVECTOR_ASSET_ID.into(),
                reason: "StarVector-8B has not been prepared; run `llmfont prepare --starvector-dir <dir>` or use `--vectorizer geometric`".into(),
            })?;
        let p = Path::new(&sv.path);
        if asset_fingerprint_matches(&sv, p) {
            SafetensorsAsset::verify_metadata_only(p).map_err(|e| CliError::AssetVerification {
                asset: STARVECTOR_ASSET_ID.into(),
                reason: e.to_string(),
            })?;
        } else {
            SafetensorsAsset::verify_metadata_only(p).map_err(|e| CliError::AssetVerification {
                asset: STARVECTOR_ASSET_ID.into(),
                reason: e.to_string(),
            })?;
            let actual = compute_asset_hash(p)?;
            if actual != sv.sha256 {
                return Err(CliError::AssetVerification {
                    asset: STARVECTOR_ASSET_ID.into(),
                    reason: "StarVector multi-shard SHA-256 mismatch".into(),
                });
            }
        }
    }

    Ok(())
}

fn parse_asset_metadata(raw: Option<&str>) -> Option<serde_json::Value> {
    raw.and_then(|s| serde_json::from_str(s).ok())
}

fn asset_fingerprint_matches(rec: &AssetRecord, path: &Path) -> bool {
    let Some(expected) = parse_asset_metadata(rec.metadata_json.as_deref())
        .and_then(|v| v.get("fingerprint").cloned())
        .and_then(|v| serde_json::from_value::<AssetFingerprint>(v).ok())
    else {
        return false;
    };
    compute_asset_fingerprint(path).is_ok_and(|actual| actual == expected)
}

fn validate_pin_manifest(manifest: &NotoPinManifest) -> CliResult<()> {
    for slot in NotoFontSlot::ALL {
        let key = slot.manifest_key();
        let filename_opt = manifest.filename_for(slot);
        let pkg_opt = manifest.packages.get(key);
        if slot.is_optional() && filename_opt.is_none() && pkg_opt.is_none() {
            continue;
        }
        let filename = filename_opt.ok_or_else(|| CliError::AssetVerification {
            asset: slot.asset_name().into(),
            reason: format!("missing filename for `{key}` in noto-manifest.json"),
        })?;
        validate_safe_filename(filename, key)?;
        let pkg = pkg_opt.ok_or_else(|| CliError::AssetVerification {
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
