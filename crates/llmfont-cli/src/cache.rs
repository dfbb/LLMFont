use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use llmfont_kage::GlyphStandard;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{CliError, CliResult};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Inputs hashed together to produce a content-addressed artifact cache key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheKeyInputs {
    pub input_hash: String,
    pub upstream_hashes: Vec<String>,
    pub model_hashes: Vec<String>,
    pub algorithm_version: String,
    pub glyph_standard: GlyphStandard,
    pub common_rule_version: String,
}

impl CacheKeyInputs {
    /// Compute a canonical SHA-256 hex key preserving `upstream_hashes` order
    /// (for ordered style/content reference slots) while remaining invariant to
    /// `model_hashes` shard ordering.
    pub fn compute_key(&self) -> String {
        let mut models = self.model_hashes.clone();
        models.sort();

        let mut hasher = Sha256::new();
        hasher.update(b"llmfont-cache-key-v2\0");
        feed_str(&mut hasher, &self.input_hash);
        feed_list(&mut hasher, &self.upstream_hashes);
        feed_list(&mut hasher, &models);
        feed_str(&mut hasher, &self.algorithm_version);
        feed_str(&mut hasher, &self.glyph_standard.to_string());
        feed_str(&mut hasher, &self.common_rule_version);
        hex::encode(hasher.finalize())
    }
}

fn feed_str(hasher: &mut Sha256, s: &str) {
    hasher.update((s.len() as u64).to_le_bytes());
    hasher.update(s.as_bytes());
}

fn feed_list(hasher: &mut Sha256, items: &[String]) {
    hasher.update((items.len() as u64).to_le_bytes());
    for item in items {
        feed_str(hasher, item);
    }
}

/// Validate a 64-character lowercase hex SHA-256 digest (blocks path traversal).
pub fn validate_sha256_hex(digest: &str) -> CliResult<()> {
    if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(CliError::Input(format!(
            "invalid SHA-256 digest `{digest}` (expected 64 hex characters)"
        )));
    }
    Ok(())
}

/// Stream a file from disk and return `(byte_len, lowercase_sha256_hex)`.
pub fn sha256_file_streaming(path: &Path) -> CliResult<(u64, String)> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((total, hex::encode(hasher.finalize())))
}

/// Generate a unique sibling temporary path in the same directory for atomic rename.
pub fn temp_sibling_path(target: &Path) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("artifact");
    target.with_file_name(format!(".{name}.tmp.{}.{seq}", std::process::id()))
}

/// Atomically write `bytes` to `target` via sibling temp file + `sync_all` + `rename`.
pub fn atomic_write_bytes(target: &Path, bytes: &[u8]) -> CliResult<()> {
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = temp_sibling_path(target);
    let res = (|| -> CliResult<()> {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    match res {
        Ok(()) => {
            fs::rename(&tmp, target)?;
            Ok(())
        }
        Err(err) => {
            let _ = fs::remove_file(&tmp);
            Err(err)
        }
    }
}

/// Content-addressed artifact store using atomic temp-write + rename and read-back SHA-256 checks.
#[derive(Debug, Clone)]
pub struct ContentAddressedCache {
    objects_dir: PathBuf,
}

impl ContentAddressedCache {
    pub fn new(cache_root: impl AsRef<Path>) -> Self {
        Self {
            objects_dir: cache_root.as_ref().join("objects"),
        }
    }

    pub fn objects_dir(&self) -> &Path {
        &self.objects_dir
    }

    fn object_path(&self, digest: &str) -> CliResult<PathBuf> {
        validate_sha256_hex(digest)?;
        let lower = digest.to_ascii_lowercase();
        Ok(self.objects_dir.join(&lower[..2]).join(&lower))
    }

    pub fn exists(&self, digest: &str) -> bool {
        self.object_path(digest).is_ok_and(|p| p.is_file())
    }

    pub fn put_bytes(&self, bytes: &[u8]) -> CliResult<String> {
        let digest = hex::encode(Sha256::digest(bytes));
        let path = self.object_path(&digest)?;
        if path.is_file() {
            let (_, actual) = sha256_file_streaming(&path)?;
            if actual == digest {
                return Ok(digest);
            }
        }
        atomic_write_bytes(&path, bytes)?;
        Ok(digest)
    }

    pub fn put_json<T: Serialize>(&self, value: &T) -> CliResult<String> {
        let bytes = serde_json::to_vec(value)?;
        self.put_bytes(&bytes)
    }

    pub fn get_bytes(&self, digest: &str) -> CliResult<Vec<u8>> {
        let path = self.object_path(digest)?;
        let expected = digest.to_ascii_lowercase();
        let bytes = fs::read(&path)?;
        let actual = hex::encode(Sha256::digest(&bytes));
        if actual != expected {
            return Err(CliError::CacheCorrupt {
                digest: expected,
                reason: format!("SHA-256 mismatch on read (actual {actual})"),
            });
        }
        Ok(bytes)
    }

    pub fn get_json<T: DeserializeOwned>(&self, digest: &str) -> CliResult<T> {
        let bytes = self.get_bytes(digest)?;
        serde_json::from_slice(&bytes).map_err(CliError::from)
    }

    /// Delete orphaned `.tmp.*` files left behind by crashed writers without touching committed objects.
    pub fn recover_orphans(&self) -> CliResult<usize> {
        if !self.objects_dir.is_dir() {
            return Ok(0);
        }
        let mut removed = 0usize;
        for bucket in fs::read_dir(&self.objects_dir)? {
            let bucket_path = bucket?.path();
            if !bucket_path.is_dir() {
                continue;
            }
            for entry in fs::read_dir(bucket_path)? {
                let p = entry?.path();
                if p.is_file()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with('.') && n.contains(".tmp."))
                {
                    fs::remove_file(p)?;
                    removed += 1;
                }
            }
        }
        Ok(removed)
    }
}
