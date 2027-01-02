use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use llmfont_core::TargetCharset;

use crate::error::{ImgError, ImgResult};
use crate::loader::{discover_calligraphy_dataset, load_manifest, ManifestDiagnostic};
use crate::preprocess::{preprocess_file, PreprocessConfig};
use crate::rank::{rank_samples_by_char, QualityWeights, RankedSample, SampleCandidate};

/// Default minimum style-pool character target when supplementing a subset build.
pub const DEFAULT_MIN_STYLE_POOL_TARGET: usize = 8;

/// Input source for unified Stage 1 Sample Image ingestion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SampleSource {
    /// Explicit JSON manifest validated without filename inference.
    Manifest(PathBuf),
    /// Calligraphy dataset directory (flat, 2-level single-style, or 3-level multi-style).
    Directory {
        root: PathBuf,
        style: Option<String>,
    },
}

/// Request parameters for [`ingest_ranked_samples`].
#[derive(Debug, Clone)]
pub struct SampleIngestionRequest<'a> {
    pub source: SampleSource,
    pub charset: &'a TargetCharset,
    /// Optional Han Character subset to preprocess. When `Some`, only characters in this set
    /// plus deterministic supplement characters (until `min_style_pool_target` is met) are
    /// preprocessed.
    pub target_chars: Option<BTreeSet<char>>,
    /// Characters already available in the workspace (e.g., confirmed Sample Glyphs), counted
    /// toward `min_style_pool_target` before drawing extra characters from the source.
    pub existing_style_chars: BTreeSet<char>,
    /// Target minimum style-pool size when `target_chars` is `Some`.
    pub min_style_pool_target: usize,
    pub preprocess: PreprocessConfig,
    pub weights: QualityWeights,
}

impl<'a> SampleIngestionRequest<'a> {
    /// Build a request with default preprocessing, quality weights, and style-pool target.
    pub fn new(source: SampleSource, charset: &'a TargetCharset) -> Self {
        Self {
            source,
            charset,
            target_chars: None,
            existing_style_chars: BTreeSet::new(),
            min_style_pool_target: DEFAULT_MIN_STYLE_POOL_TARGET,
            preprocess: PreprocessConfig::default(),
            weights: QualityWeights::default(),
        }
    }
}

/// Output of unified Stage 1 Sample Image ingestion and deterministic ranking.
#[derive(Debug, Clone)]
pub struct IngestedRankedSamples {
    /// Ranked candidates per Han Character (all valid images retained, ordered best-first
    /// with any kept `pinned_primary` always at rank 0).
    pub ranked_by_char: BTreeMap<char, Vec<RankedSample>>,
    /// Per-character preprocessing failures (`"{source_id}: {err}"`) in deterministic order.
    pub failed_by_char: BTreeMap<char, Vec<String>>,
    /// Non-fatal manifest diagnostics (such as `ManifestDiagnosticKind::DuplicatePrimary`).
    pub warnings: Vec<ManifestDiagnostic>,
    /// Characters selected for Stage 1 preprocessing (includes deterministic style-pool
    /// supplements when `target_chars` was supplied).
    pub selected_chars: BTreeSet<char>,
}

struct PendingSample {
    source_id: String,
    character: char,
    path: PathBuf,
    pinned_primary: bool,
}

/// Ingest, preprocess, and deterministically rank Sample Images from a manifest or directory.
pub fn ingest_ranked_samples(
    request: &SampleIngestionRequest<'_>,
) -> ImgResult<IngestedRankedSamples> {
    request.preprocess.validate()?;

    let mut warnings = Vec::new();
    let raw_entries: Vec<PendingSample> = match &request.source {
        SampleSource::Manifest(manifest_path) => {
            let ingested = load_manifest(manifest_path, request.charset)?;
            let mut fatal = Vec::new();
            for diag in ingested.diagnostics {
                if diag.kind.is_warning() {
                    warnings.push(diag);
                } else {
                    fatal.push(diag);
                }
            }
            if !fatal.is_empty() {
                let summary = fatal
                    .iter()
                    .map(|d| format!("#{} ({:?}): {}", d.index, d.kind, d.message))
                    .collect::<Vec<_>>()
                    .join("; ");
                return Err(ImgError::InvalidManifest(format!(
                    "sample manifest validation failed: {summary}"
                )));
            }
            if ingested.entries.is_empty() {
                return Err(ImgError::InvalidManifest(format!(
                    "sample manifest `{}` contained 0 valid Han sample entries",
                    manifest_path.display()
                )));
            }
            ingested
                .entries
                .into_iter()
                .map(|e| PendingSample {
                    source_id: e.source_id,
                    character: e.character,
                    path: e.path,
                    pinned_primary: e.primary,
                })
                .collect()
        }
        SampleSource::Directory { root, style } => {
            let discovered: Vec<PendingSample> =
                discover_calligraphy_dataset(root, style.as_deref())?
                    .into_iter()
                    .filter(|d| request.charset.is_han(d.character))
                    .map(|d| PendingSample {
                        source_id: d.source_id,
                        character: d.character,
                        path: d.path,
                        pinned_primary: false,
                    })
                    .collect();
            if discovered.is_empty() {
                return Err(ImgError::InvalidConfig(format!(
                    "sample directory `{}` contained 0 valid Han sample images",
                    root.display()
                )));
            }
            discovered
        }
    };

    let mut raw_entries = raw_entries;
    let selected_chars = select_target_and_style_pool_entries(
        &mut raw_entries,
        request.target_chars.as_ref(),
        &request.existing_style_chars,
        request.min_style_pool_target,
    );
    let processed = preprocess_in_parallel(&raw_entries, &request.preprocess);

    let mut candidates = Vec::new();
    let mut failed_by_char: BTreeMap<char, Vec<String>> = BTreeMap::new();
    for item in processed {
        match item {
            Ok(c) => candidates.push(c),
            Err((ch, msg)) => failed_by_char.entry(ch).or_default().push(msg),
        }
    }

    Ok(IngestedRankedSamples {
        ranked_by_char: rank_samples_by_char(candidates, &request.weights),
        failed_by_char,
        warnings,
        selected_chars,
    })
}

fn select_target_and_style_pool_entries(
    raw_entries: &mut Vec<PendingSample>,
    target_chars: Option<&BTreeSet<char>>,
    existing_style_chars: &BTreeSet<char>,
    min_style_pool_target: usize,
) -> BTreeSet<char> {
    let Some(targets) = target_chars else {
        return raw_entries.iter().map(|e| e.character).collect();
    };

    let mut selected_chars: BTreeSet<char> = targets.clone();
    let mut available_style_chars: BTreeSet<char> = existing_style_chars.clone();
    for entry in raw_entries.iter() {
        if targets.contains(&entry.character) {
            available_style_chars.insert(entry.character);
        }
    }

    if available_style_chars.len() < min_style_pool_target {
        let mut extras: Vec<(char, String)> = raw_entries
            .iter()
            .filter(|e| !available_style_chars.contains(&e.character))
            .map(|e| (e.character, e.source_id.clone()))
            .collect();
        extras.sort();
        for (ch, _) in extras {
            if available_style_chars.len() >= min_style_pool_target {
                break;
            }
            if available_style_chars.insert(ch) {
                selected_chars.insert(ch);
            }
        }
    }

    raw_entries.retain(|e| selected_chars.contains(&e.character));
    selected_chars
}

type PreprocessOutcome = Result<SampleCandidate, (char, String)>;

fn preprocess_in_parallel(
    entries: &[PendingSample],
    config: &PreprocessConfig,
) -> Vec<PreprocessOutcome> {
    if entries.is_empty() {
        return Vec::new();
    }
    let run_one = |entry: &PendingSample| match preprocess_file(&entry.path, config) {
        Ok(normalized) => Ok(SampleCandidate {
            source_id: entry.source_id.clone(),
            character: entry.character,
            path: Some(entry.path.clone()),
            pinned_primary: entry.pinned_primary,
            normalized,
        }),
        Err(err) => Err((entry.character, format!("{}: {err}", entry.source_id))),
    };

    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(entries.len());
    if workers <= 1 {
        return entries.iter().map(run_one).collect();
    }

    let next_index = AtomicUsize::new(0);
    let mut indexed_results: Vec<(usize, PreprocessOutcome)> =
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    scope.spawn(|| {
                        let mut local = Vec::new();
                        loop {
                            let idx = next_index.fetch_add(1, Ordering::Relaxed);
                            if idx >= entries.len() {
                                break;
                            }
                            local.push((idx, run_one(&entries[idx])));
                        }
                        local
                    })
                })
                .collect();

            let mut all = Vec::with_capacity(entries.len());
            for handle in handles {
                all.extend(handle.join().expect("preprocess worker panicked"));
            }
            all
        });

    indexed_results.sort_by_key(|(idx, _)| *idx);
    indexed_results.into_iter().map(|(_, res)| res).collect()
}
