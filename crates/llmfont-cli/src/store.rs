use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use llmfont_core::{CanonicalGlyph, TargetCharset};
use llmfont_kage::GlyphStandard;
use llmfont_qa::AstraPurpose;
use llmfont_ttf::StylePairing;
use rusqlite::{params, Connection, OpenFlags, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};

use crate::cache::ContentAddressedCache;
use crate::error::{CliError, CliResult};
use crate::lock::WorkspaceLock;

pub const DB_FILENAME: &str = "workspace.sqlite";
const SCHEMA_VERSION: &str = "1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlyphPath {
    Sample,
    Missing,
}

impl GlyphPath {
    fn as_str(self) -> &'static str {
        match self {
            Self::Sample => "sample",
            Self::Missing => "missing",
        }
    }

    fn from_db(s: &str) -> CliResult<Self> {
        match s {
            "sample" => Ok(Self::Sample),
            "missing" => Ok(Self::Missing),
            other => Err(CliError::Input(format!("unknown glyph path `{other}`"))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlyphStage {
    Pending,
    SampleExtracted,
    FallbackToMissing,
    GeneratedAudited,
    Hard,
    Repaired(u8),
    Accepted,
    Unresolved,
    Failed,
}

impl GlyphStage {
    pub fn as_db_str(self) -> String {
        match self {
            Self::Pending => "pending".into(),
            Self::SampleExtracted => "sample_extracted".into(),
            Self::FallbackToMissing => "fallback_to_missing".into(),
            Self::GeneratedAudited => "generated_audited".into(),
            Self::Hard => "hard".into(),
            Self::Repaired(n) => format!("repaired_{n}"),
            Self::Accepted => "accepted".into(),
            Self::Unresolved => "unresolved".into(),
            Self::Failed => "failed".into(),
        }
    }

    pub fn from_db(s: &str) -> CliResult<Self> {
        match s {
            "pending" => Ok(Self::Pending),
            "sample_extracted" => Ok(Self::SampleExtracted),
            "fallback_to_missing" => Ok(Self::FallbackToMissing),
            "generated_audited" => Ok(Self::GeneratedAudited),
            "hard" => Ok(Self::Hard),
            "repaired_1" => Ok(Self::Repaired(1)),
            "repaired_2" => Ok(Self::Repaired(2)),
            "repaired_3" => Ok(Self::Repaired(3)),
            "accepted" => Ok(Self::Accepted),
            "unresolved" => Ok(Self::Unresolved),
            "failed" => Ok(Self::Failed),
            other => Err(CliError::Input(format!("unknown glyph stage `{other}`"))),
        }
    }

    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Accepted | Self::Unresolved | Self::Failed)
    }
}

fn is_valid_transition(path: GlyphPath, from: GlyphStage, to: GlyphStage) -> bool {
    matches!(
        (path, from, to),
        (GlyphPath::Sample, GlyphStage::Pending, GlyphStage::SampleExtracted)
            | (GlyphPath::Sample, GlyphStage::SampleExtracted, GlyphStage::Accepted)
            | (GlyphPath::Sample, GlyphStage::SampleExtracted, GlyphStage::FallbackToMissing)
            | (_, GlyphStage::FallbackToMissing, GlyphStage::GeneratedAudited)
            | (GlyphPath::Missing, GlyphStage::Pending, GlyphStage::GeneratedAudited)
            | (GlyphPath::Missing, GlyphStage::GeneratedAudited, GlyphStage::Accepted)
            | (GlyphPath::Missing, GlyphStage::GeneratedAudited, GlyphStage::Hard)
            | (GlyphPath::Missing, GlyphStage::Hard, GlyphStage::Repaired(1))
            | (
                GlyphPath::Missing,
                GlyphStage::Hard,
                GlyphStage::Accepted | GlyphStage::Unresolved | GlyphStage::Failed,
            )
            | (GlyphPath::Missing, GlyphStage::Repaired(1), GlyphStage::Repaired(2))
            | (GlyphPath::Missing, GlyphStage::Repaired(2), GlyphStage::Repaired(3))
            | (
                GlyphPath::Missing,
                GlyphStage::Repaired(1..=3),
                GlyphStage::Accepted | GlyphStage::Unresolved | GlyphStage::Failed,
            )
    )
}

#[derive(Debug, Clone, Default)]
pub struct WorkspaceOverrides {
    pub glyph_standard: Option<GlyphStandard>,
    /// `None` inherits the persisted flag (defaulting to `false` on new workspaces).
    pub include_cp936_euro: Option<bool>,
    /// `None` inherits the persisted pairing (defaulting to `StylePairing::Serif` on new workspaces).
    pub noto_pairing: Option<StylePairing>,
    pub common_rule_version: Option<String>,
    pub algorithm_version: Option<String>,
    /// `None` preserves existing `max_calls` (defaulting to 20 on new workspaces).
    /// `reserved_calls` is never reset.
    pub max_astra_calls: Option<u64>,
    pub astra_model: Option<String>,
    /// Fail with `CliError::Input` when neither override nor persisted `glyph_standard` exists.
    pub require_glyph_standard: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryStats {
    pub in_progress_recovered: usize,
    pub intermediate_recovered: usize,
    pub stale_config_invalidated: usize,
    pub orphan_cache_files_removed: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceConfig {
    pub glyph_standard: GlyphStandard,
    pub include_cp936_euro: bool,
    pub noto_pairing: StylePairing,
    pub common_rule_version: String,
    pub algorithm_version: String,
    pub max_astra_calls: u64,
    pub astra_model: String,
}

fn astra_purpose_as_str(purpose: AstraPurpose) -> &'static str {
    match purpose {
        AstraPurpose::AlgorithmicValidation => "algorithmic_validation",
        AstraPurpose::HardGlyph => "hard_glyph",
    }
}

fn astra_purpose_from_db(s: &str) -> CliResult<AstraPurpose> {
    match s {
        "algorithmic_validation" => Ok(AstraPurpose::AlgorithmicValidation),
        "hard_glyph" => Ok(AstraPurpose::HardGlyph),
        other => Err(CliError::Input(format!("unknown astra purpose `{other}`"))),
    }
}

fn pairing_as_str(pairing: StylePairing) -> &'static str {
    match pairing {
        StylePairing::Serif => "serif",
        StylePairing::Sans => "sans",
    }
}

fn pairing_from_db(s: &str) -> CliResult<StylePairing> {
    match s {
        "serif" => Ok(StylePairing::Serif),
        "sans" => Ok(StylePairing::Sans),
        other => Err(CliError::Input(format!("unknown noto_pairing `{other}`"))),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AstraAuditStatus {
    Reserved,
    Committed,
    Failed,
    Timeout,
    InvalidResponse,
    OfflineBypass,
}

impl AstraAuditStatus {
    fn as_str(self) -> &'static str {
        match self {
            Self::Reserved => "reserved",
            Self::Committed => "committed",
            Self::Failed => "failed",
            Self::Timeout => "timeout",
            Self::InvalidResponse => "invalid_response",
            Self::OfflineBypass => "offline_bypass",
        }
    }

    fn from_db(s: &str) -> CliResult<Self> {
        match s {
            "reserved" => Ok(Self::Reserved),
            "committed" => Ok(Self::Committed),
            "failed" => Ok(Self::Failed),
            "timeout" => Ok(Self::Timeout),
            "invalid_response" => Ok(Self::InvalidResponse),
            "offline_bypass" => Ok(Self::OfflineBypass),
            other => Err(CliError::Input(format!(
                "unknown astra audit status `{other}`"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AstraBudgetSnapshot {
    pub max_calls: u64,
    pub reserved_calls: u64,
    pub model_id: String,
}

impl AstraBudgetSnapshot {
    pub fn remaining_calls(&self) -> u64 {
        self.max_calls.saturating_sub(self.reserved_calls)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AstraAuditRecord {
    pub id: i64,
    pub purpose: AstraPurpose,
    pub codepoints: Vec<char>,
    pub model_id: String,
    pub contact_sheet_sha256: Option<String>,
    pub status: AstraAuditStatus,
    pub verdict: Option<String>,
    pub disposition: Option<String>,
    pub response_json: Option<String>,
    pub error_message: Option<String>,
    pub created_at: i64,
    pub committed_at: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlyphCheckpoint {
    pub codepoint: char,
    pub path: GlyphPath,
    pub stage: GlyphStage,
    pub last_stable_stage: GlyphStage,
    pub in_progress: bool,
    pub cache_key: Option<String>,
    pub artifact_hash: Option<String>,
    pub input_hash: Option<String>,
    pub model_hash: Option<String>,
    pub glyph_standard: GlyphStandard,
    pub common_rule_version: String,
    pub algorithm_version: String,
    pub sample_score: Option<f64>,
    pub provenance_json: Option<String>,
    pub error_message: Option<String>,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageCounts {
    pub untracked: usize,
    pub pending: usize,
    pub sample_extracted: usize,
    pub fallback_to_missing: usize,
    pub generated_audited: usize,
    pub hard: usize,
    pub repaired_1: usize,
    pub repaired_2: usize,
    pub repaired_3: usize,
    pub accepted: usize,
    pub unresolved: usize,
    pub failed: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssetRecord {
    pub asset_id: String,
    pub kind: String,
    pub path: String,
    pub sha256: String,
    pub version: Option<String>,
    pub license: Option<String>,
    pub metadata_json: Option<String>,
}

/// One extracted Stage 1 sample result staged for single-transaction batch commit.
#[derive(Debug)]
pub struct SampleOutcomeCommit {
    pub ch: char,
    pub sample_key: String,
    pub outcome: llmfont_vec::SampleExtractionOutcome,
    pub winning_score: Option<f64>,
    pub warnings: Vec<String>,
}

/// One Stage 1 preprocessing failure group staged for atomic `FallbackToMissing` commit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FailedSampleCommit {
    pub ch: char,
    pub input_hash: String,
    pub reason: String,
    pub model_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusSnapshot {
    pub total_han: usize,
    pub stage_counts: StageCounts,
    pub failed_codepoints: Vec<String>,
    pub unresolved_codepoints: Vec<String>,
    pub astra_budget: AstraBudgetSnapshot,
    pub assets: Vec<AssetRecord>,
    pub glyph_standard: Option<GlyphStandard>,
    pub common_rule_version: Option<String>,
    pub algorithm_version: Option<String>,
    pub include_cp936_euro: bool,
}

/// Durable SQLite stage-checkpoint store for `.llmfont-work/`.
/// Writers hold an exclusive [`WorkspaceLock`]; read-only handles bypass locking for concurrent `status`.
pub(crate) struct WorkspaceStore {
    conn: Connection,
    work_dir: PathBuf,
    _lock: Option<WorkspaceLock>,
    read_only: bool,
}

impl WorkspaceStore {
    /// Acquire `WorkspaceLock` first, open SQLite, and inside ONE `IMMEDIATE` transaction:
    /// merge `overrides` onto persisted workspace config, recover `in_progress` and intermediate
    /// checkpoints, and invalidate rows whose config versions became stale.
    pub(crate) fn open_writer_with_overrides(
        work_dir: impl AsRef<Path>,
        overrides: &WorkspaceOverrides,
    ) -> CliResult<(Self, WorkspaceConfig, RecoveryStats)> {
        if let Some(model) = overrides.astra_model.as_deref() {
            crate::astra::validate_astra_model(model)?;
        }
        let dir = work_dir.as_ref();
        let lock = WorkspaceLock::try_acquire(dir)?;
        let db_path = dir.join(DB_FILENAME);
        let mut conn = Connection::open(&db_path)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "FULL")?;
        conn.pragma_update(None, "busy_timeout", 5000)?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        init_schema(&conn)?;

        let (resolved_cfg, recovery) = {
            let now = now_unix();
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let existing_std = get_cfg_tx(&tx, "glyph_standard")?
                .map(|s| s.parse::<GlyphStandard>())
                .transpose()?;
            let glyph_standard = match overrides.glyph_standard.or(existing_std) {
                Some(s) => s,
                None if overrides.require_glyph_standard => {
                    return Err(CliError::Input(
                        "--glyph-standard <gb|traditional> is required on initial build".into(),
                    ));
                }
                None => GlyphStandard::Gb,
            };
            let existing_euro = get_cfg_tx(&tx, "include_cp936_euro")?.map(|v| v == "1");
            let include_cp936_euro = overrides.include_cp936_euro.or(existing_euro).unwrap_or(false);
            let existing_pairing = get_cfg_tx(&tx, "noto_pairing")?
                .map(|s| pairing_from_db(&s))
                .transpose()?;
            let noto_pairing = overrides
                .noto_pairing
                .or(existing_pairing)
                .unwrap_or(StylePairing::Serif);
            let common_rule_version = overrides
                .common_rule_version
                .clone()
                .or(get_cfg_tx(&tx, "common_rule_version")?)
                .unwrap_or_else(|| "v1".into());
            let algorithm_version = overrides
                .algorithm_version
                .clone()
                .or(get_cfg_tx(&tx, "algorithm_version")?)
                .unwrap_or_else(|| "v1".into());

            let existing_budget: Option<(i64, i64, String)> = tx
                .query_row(
                    "SELECT max_calls, reserved_calls, model_id FROM astra_budget WHERE id = 1",
                    [],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .optional()?;
            let max_astra_calls = overrides
                .max_astra_calls
                .or_else(|| existing_budget.as_ref().map(|(m, _, _)| (*m).max(0) as u64))
                .unwrap_or(20);
            let astra_model = overrides
                .astra_model
                .clone()
                .or_else(|| existing_budget.as_ref().map(|(_, _, m)| m.clone()))
                .unwrap_or_else(|| crate::astra::DEFAULT_ASTRA_MODEL.into());
            let valid_model = crate::astra::validate_astra_model(&astra_model)?.to_string();

            set_cfg(&tx, "schema_version", SCHEMA_VERSION, now)?;
            set_cfg(&tx, "glyph_standard", &glyph_standard.to_string(), now)?;
            set_cfg(
                &tx,
                "include_cp936_euro",
                if include_cp936_euro { "1" } else { "0" },
                now,
            )?;
            set_cfg(&tx, "noto_pairing", pairing_as_str(noto_pairing), now)?;
            set_cfg(&tx, "common_rule_version", &common_rule_version, now)?;
            set_cfg(&tx, "algorithm_version", &algorithm_version, now)?;

            // Never reset `reserved_calls` when resuming an existing workspace.
            if existing_budget.is_none() {
                tx.execute(
                    "INSERT INTO astra_budget (id, max_calls, reserved_calls, model_id, updated_at)
                     VALUES (1, ?1, 0, ?2, ?3)",
                    params![max_astra_calls as i64, valid_model, now],
                )?;
            } else {
                tx.execute(
                    "UPDATE astra_budget SET max_calls = ?1, model_id = ?2, updated_at = ?3 WHERE id = 1",
                    params![max_astra_calls as i64, valid_model, now],
                )?;
            }

            let in_progress_recovered = tx.execute(
                "UPDATE glyph_checkpoints
                 SET stage = last_stable_stage, in_progress = 0, updated_at = ?1
                 WHERE in_progress = 1",
                params![now],
            )?;
            let intermediate_recovered = tx.execute(
                "UPDATE glyph_checkpoints
                 SET stage = 'pending', last_stable_stage = 'pending', in_progress = 0, updated_at = ?1
                 WHERE stage IN ('sample_extracted', 'generated_audited', 'hard', 'repaired_1', 'repaired_2', 'repaired_3')",
                params![now],
            )?;
            let std_str = glyph_standard.to_string();
            let stale_config_invalidated = tx.execute(
                "UPDATE glyph_checkpoints
                 SET stage = 'pending', last_stable_stage = 'pending', in_progress = 0,
                     cache_key = NULL, artifact_hash = NULL,
                     glyph_standard = ?1, common_rule_version = ?2, algorithm_version = ?3,
                     error_message = 'invalidated by workspace config update', updated_at = ?4
                 WHERE (stage != 'pending' OR artifact_hash IS NOT NULL)
                   AND (glyph_standard != ?1 OR common_rule_version != ?2 OR algorithm_version != ?3)",
                params![std_str, common_rule_version, algorithm_version, now],
            )?;
            tx.execute(
                "UPDATE glyph_checkpoints
                 SET glyph_standard = ?1, common_rule_version = ?2, algorithm_version = ?3, updated_at = ?4
                 WHERE stage = 'pending' AND artifact_hash IS NULL
                   AND (glyph_standard != ?1 OR common_rule_version != ?2 OR algorithm_version != ?3)",
                params![std_str, common_rule_version, algorithm_version, now],
            )?;
            tx.commit()?;

            (
                WorkspaceConfig {
                    glyph_standard,
                    include_cp936_euro,
                    noto_pairing,
                    common_rule_version,
                    algorithm_version,
                    max_astra_calls,
                    astra_model: valid_model,
                },
                RecoveryStats {
                    in_progress_recovered,
                    intermediate_recovered,
                    stale_config_invalidated,
                    orphan_cache_files_removed: 0,
                },
            )
        };

        Ok((
            Self {
                conn,
                work_dir: dir.to_path_buf(),
                _lock: Some(lock),
                read_only: false,
            },
            resolved_cfg,
            recovery,
        ))
    }

    /// Open an existing workspace store strictly read-only without acquiring the writer lock.
    pub(crate) fn open_readonly(work_dir: impl AsRef<Path>) -> CliResult<(Self, WorkspaceConfig)> {
        let dir = work_dir.as_ref();
        let db_path = dir.join(DB_FILENAME);
        if !db_path.is_file() {
            return Err(CliError::Input(format!(
                "workspace database does not exist: {}",
                db_path.display()
            )));
        }
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let conn = Connection::open_with_flags(&db_path, flags)?;
        conn.pragma_update(None, "busy_timeout", 5000)?;
        let store = Self {
            conn,
            work_dir: dir.to_path_buf(),
            _lock: None,
            read_only: true,
        };
        let glyph_standard = store
            .get_config_value("glyph_standard")?
            .map(|s| s.parse::<GlyphStandard>())
            .transpose()?
            .unwrap_or(GlyphStandard::Gb);
        let include_cp936_euro =
            store.get_config_value("include_cp936_euro")?.as_deref() == Some("1");
        let noto_pairing = store
            .get_config_value("noto_pairing")?
            .map(|s| pairing_from_db(&s))
            .transpose()?
            .unwrap_or(StylePairing::Serif);
        let common_rule_version = store
            .get_config_value("common_rule_version")?
            .unwrap_or_else(|| "v1".into());
        let algorithm_version = store
            .get_config_value("algorithm_version")?
            .unwrap_or_else(|| "v1".into());
        let budget = store.astra_budget()?;
        let cfg = WorkspaceConfig {
            glyph_standard,
            include_cp936_euro,
            noto_pairing,
            common_rule_version,
            algorithm_version,
            max_astra_calls: budget.max_calls,
            astra_model: budget.model_id,
        };
        Ok((store, cfg))
    }

    pub fn work_dir(&self) -> &Path {
        &self.work_dir
    }

    fn ensure_writable(&self) -> CliResult<()> {
        if self.read_only {
            return Err(CliError::Input("cannot mutate a read-only workspace store".into()));
        }
        Ok(())
    }

    pub fn get_config_value(&self, key: &str) -> CliResult<Option<String>> {
        let val = self
            .conn
            .query_row(
                "SELECT value FROM workspace_config WHERE key = ?1",
                params![key],
                |r| r.get(0),
            )
            .optional()?;
        Ok(val)
    }

    pub fn init_glyph(
        &mut self,
        ch: char,
        path: GlyphPath,
        charset: &TargetCharset,
        input_hash: &str,
        model_hash: &str,
    ) -> CliResult<()> {
        self.ensure_writable()?;
        ensure_han(ch, charset)?;
        let std_str = self
            .get_config_value("glyph_standard")?
            .ok_or_else(|| CliError::Input("missing glyph_standard in workspace config".into()))?;
        let rule_ver = self.get_config_value("common_rule_version")?.unwrap_or_default();
        let alg_ver = self.get_config_value("algorithm_version")?.unwrap_or_default();
        let now = now_unix();
        self.conn.execute(
            "INSERT INTO glyph_checkpoints (
                codepoint, path, stage, last_stable_stage, in_progress,
                input_hash, model_hash, glyph_standard, common_rule_version, algorithm_version, updated_at
            ) VALUES (?1, ?2, 'pending', 'pending', 0, ?3, ?4, ?5, ?6, ?7, ?8)
            ON CONFLICT(codepoint) DO NOTHING",
            params![
                ch as u32,
                path.as_str(),
                input_hash,
                model_hash,
                std_str,
                rule_ver,
                alg_ver,
                now
            ],
        )?;
        Ok(())
    }

    pub fn transition_glyph(
        &mut self,
        ch: char,
        next_stage: GlyphStage,
        cache_key: Option<&str>,
        sample_score: Option<f64>,
        provenance_json: Option<&str>,
        error_message: Option<&str>,
    ) -> CliResult<()> {
        self.ensure_writable()?;
        let tx = self.conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let cp = ch as u32;
        let (path_str, from_str): (String, String) = tx
            .query_row(
                "SELECT path, stage FROM glyph_checkpoints WHERE codepoint = ?1",
                params![cp],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?
            .ok_or_else(|| CliError::Input(format!("glyph U+{cp:04X} not initialized")))?;
        let path = GlyphPath::from_db(&path_str)?;
        let from = GlyphStage::from_db(&from_str)?;
        if !is_valid_transition(path, from, next_stage) {
            return Err(CliError::InvalidTransition {
                codepoint: cp,
                path,
                from,
                to: next_stage,
            });
        }
        let next_path = if matches!(next_stage, GlyphStage::FallbackToMissing) {
            GlyphPath::Missing
        } else {
            path
        };
        let stage_str = next_stage.as_db_str();
        let now = now_unix();
        tx.execute(
            "UPDATE glyph_checkpoints
             SET path = ?1, stage = ?2, last_stable_stage = ?2, in_progress = 0,
                 cache_key = COALESCE(?3, cache_key),
                 sample_score = COALESCE(?4, sample_score),
                 provenance_json = COALESCE(?5, provenance_json),
                 error_message = COALESCE(?6, error_message),
                 updated_at = ?7
             WHERE codepoint = ?8",
            params![
                next_path.as_str(),
                stage_str,
                cache_key,
                sample_score,
                provenance_json,
                error_message,
                now,
                cp
            ],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn mark_in_progress(&mut self, ch: char, in_progress: bool) -> CliResult<()> {
        self.ensure_writable()?;
        let updated = self.conn.execute(
            "UPDATE glyph_checkpoints SET in_progress = ?1, updated_at = ?2 WHERE codepoint = ?3",
            params![i32::from(in_progress), now_unix(), ch as u32],
        )?;
        if updated == 0 {
            return Err(CliError::Input(format!(
                "glyph U+{:04X} not initialized",
                ch as u32
            )));
        }
        Ok(())
    }

    pub fn update_input_hash(&mut self, ch: char, input_hash: &str) -> CliResult<()> {
        self.ensure_writable()?;
        self.conn.execute(
            "UPDATE glyph_checkpoints SET input_hash = ?1, updated_at = ?2 WHERE codepoint = ?3",
            params![input_hash, now_unix(), ch as u32],
        )?;
        Ok(())
    }

    /// Atomically commit Stage 1 preprocessing failures, extracted sample outcomes (with merged
    /// final warnings already computed), and any extra manifest warnings on reused accepted
    /// samples inside ONE SQLite `IMMEDIATE` transaction.
    pub fn commit_stage1_atomic(
        &mut self,
        cache: &ContentAddressedCache,
        charset: &TargetCharset,
        failed_groups: &[FailedSampleCommit],
        outcomes: &[SampleOutcomeCommit],
        reused_warning_updates: &[(char, Vec<String>)],
    ) -> CliResult<Vec<(char, Option<CanonicalGlyph>)>> {
        if failed_groups.is_empty() && outcomes.is_empty() && reused_warning_updates.is_empty() {
            return Ok(Vec::new());
        }
        self.ensure_writable()?;
        for failed in failed_groups {
            ensure_han(failed.ch, charset)?;
        }

        // Persist content-addressed blobs strictly outside the SQLite write transaction.
        let mut staged: Vec<Option<(String, usize, String)>> = Vec::with_capacity(outcomes.len());
        for item in outcomes {
            match &item.outcome {
                llmfont_vec::SampleExtractionOutcome::Accepted(sample) => {
                    let bytes = serde_json::to_vec(&sample.glyph)?;
                    let digest = cache.put_bytes(&bytes)?;
                    let prov_json = serde_json::to_string(sample.glyph.provenance())?;
                    staged.push(Some((digest, bytes.len(), prov_json)));
                }
                llmfont_vec::SampleExtractionOutcome::FallbackToMissing { .. } => {
                    staged.push(None);
                }
            }
        }

        let now = now_unix();
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let std_str: Option<String> = if failed_groups.is_empty() {
            None
        } else {
            Some(
                tx.query_row(
                    "SELECT value FROM workspace_config WHERE key = 'glyph_standard'",
                    [],
                    |r| r.get(0),
                )
                .optional()?
                .ok_or_else(|| {
                    CliError::Input("missing glyph_standard in workspace config".into())
                })?,
            )
        };
        let rule_ver: String = if failed_groups.is_empty() {
            String::new()
        } else {
            tx.query_row(
                "SELECT value FROM workspace_config WHERE key = 'common_rule_version'",
                [],
                |r| r.get(0),
            )
            .optional()?
            .unwrap_or_default()
        };
        let alg_ver: String = if failed_groups.is_empty() {
            String::new()
        } else {
            tx.query_row(
                "SELECT value FROM workspace_config WHERE key = 'algorithm_version'",
                [],
                |r| r.get(0),
            )
            .optional()?
            .unwrap_or_default()
        };

        for failed in failed_groups {
            let cp = failed.ch as u32;
            let existing: Option<(String, String, Option<String>)> = tx
                .query_row(
                    "SELECT path, stage, input_hash FROM glyph_checkpoints WHERE codepoint = ?1",
                    params![cp],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .optional()?;
            let needs_record = match &existing {
                None => true,
                Some((_, stage_str, input_hash)) => {
                    input_hash.as_deref() != Some(failed.input_hash.as_str())
                        || GlyphStage::from_db(stage_str)? == GlyphStage::Pending
                }
            };
            if !needs_record {
                continue;
            }
            if existing.is_none() {
                tx.execute(
                    "INSERT INTO glyph_checkpoints (
                        codepoint, path, stage, last_stable_stage, in_progress,
                        input_hash, model_hash, glyph_standard, common_rule_version, algorithm_version, updated_at
                    ) VALUES (?1, 'sample', 'pending', 'pending', 0, ?2, ?3, ?4, ?5, ?6, ?7)",
                    params![
                        cp,
                        failed.input_hash,
                        failed.model_id,
                        std_str.as_deref().unwrap_or_default(),
                        rule_ver,
                        alg_ver,
                        now
                    ],
                )?;
            } else {
                invalidate_subtree_tx(
                    &tx,
                    failed.ch,
                    Some(GlyphPath::Sample),
                    "sample image replaced",
                    now,
                )?;
                tx.execute(
                    "UPDATE glyph_checkpoints SET input_hash = ?1, updated_at = ?2 WHERE codepoint = ?3",
                    params![failed.input_hash, now, cp],
                )?;
            }
            let (path_str, from_str): (String, String) = tx.query_row(
                "SELECT path, stage FROM glyph_checkpoints WHERE codepoint = ?1",
                params![cp],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )?;
            let path = GlyphPath::from_db(&path_str)?;
            let from = GlyphStage::from_db(&from_str)?;
            if !is_valid_transition(path, from, GlyphStage::SampleExtracted) {
                return Err(CliError::InvalidTransition {
                    codepoint: cp,
                    path,
                    from,
                    to: GlyphStage::SampleExtracted,
                });
            }
            if !is_valid_transition(path, GlyphStage::SampleExtracted, GlyphStage::FallbackToMissing) {
                return Err(CliError::InvalidTransition {
                    codepoint: cp,
                    path,
                    from: GlyphStage::SampleExtracted,
                    to: GlyphStage::FallbackToMissing,
                });
            }
            tx.execute(
                "UPDATE glyph_checkpoints
                 SET path = 'missing', stage = 'fallback_to_missing',
                     last_stable_stage = 'fallback_to_missing', in_progress = 0,
                     error_message = ?1, updated_at = ?2
                 WHERE codepoint = ?3",
                params![failed.reason, now, cp],
            )?;
        }

        let mut out = Vec::with_capacity(outcomes.len());
        for (item, blob) in outcomes.iter().zip(staged) {
            let cp = item.ch as u32;
            let (path_str, from_str): (String, String) = tx
                .query_row(
                    "SELECT path, stage FROM glyph_checkpoints WHERE codepoint = ?1",
                    params![cp],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()?
                .ok_or_else(|| CliError::Input(format!("glyph U+{cp:04X} not initialized")))?;
            let path = GlyphPath::from_db(&path_str)?;
            let from = GlyphStage::from_db(&from_str)?;
            if !is_valid_transition(path, from, GlyphStage::SampleExtracted) {
                return Err(CliError::InvalidTransition {
                    codepoint: cp,
                    path,
                    from,
                    to: GlyphStage::SampleExtracted,
                });
            }
            let terminal_stage = match &item.outcome {
                llmfont_vec::SampleExtractionOutcome::Accepted(_) => GlyphStage::Accepted,
                llmfont_vec::SampleExtractionOutcome::FallbackToMissing { .. } => {
                    GlyphStage::FallbackToMissing
                }
            };
            if !is_valid_transition(path, GlyphStage::SampleExtracted, terminal_stage) {
                return Err(CliError::InvalidTransition {
                    codepoint: cp,
                    path,
                    from: GlyphStage::SampleExtracted,
                    to: terminal_stage,
                });
            }
            match (&item.outcome, blob) {
                (
                    llmfont_vec::SampleExtractionOutcome::Accepted(sample),
                    Some((digest, byte_len, prov_json)),
                ) => {
                    tx.execute(
                        "INSERT INTO cache_entries (cache_key, object_hash, kind, byte_len, created_at)
                         VALUES (?1, ?2, 'canonical_glyph', ?3, ?4)
                         ON CONFLICT(cache_key) DO UPDATE SET object_hash = excluded.object_hash, byte_len = excluded.byte_len",
                        params![item.sample_key, digest, byte_len as i64, now],
                    )?;
                    let warn_json = if item.warnings.is_empty() {
                        None
                    } else {
                        Some(serde_json::to_string(&item.warnings)?)
                    };
                    tx.execute(
                        "UPDATE glyph_checkpoints
                         SET stage = 'accepted', last_stable_stage = 'accepted', in_progress = 0,
                             cache_key = ?1, artifact_hash = ?2,
                             sample_score = COALESCE(?3, sample_score),
                             provenance_json = ?4, warnings_json = ?5, updated_at = ?6
                         WHERE codepoint = ?7",
                        params![
                            item.sample_key,
                            digest,
                            item.winning_score,
                            prov_json,
                            warn_json,
                            now,
                            cp
                        ],
                    )?;
                    out.push((item.ch, Some(sample.glyph.clone())));
                }
                (
                    llmfont_vec::SampleExtractionOutcome::FallbackToMissing { failures, .. },
                    None,
                ) => {
                    let reason = failures
                        .iter()
                        .map(|f| format!("{}: {}", f.source_id, f.reason))
                        .collect::<Vec<_>>()
                        .join("; ");
                    tx.execute(
                        "UPDATE glyph_checkpoints
                         SET path = 'missing', stage = 'fallback_to_missing',
                             last_stable_stage = 'fallback_to_missing', in_progress = 0,
                             cache_key = ?1, error_message = ?2, updated_at = ?3
                         WHERE codepoint = ?4",
                        params![item.sample_key, reason, now, cp],
                    )?;
                    out.push((item.ch, None));
                }
                _ => unreachable!("outcome/blob pairing matches"),
            }
        }

        for (ch, extra) in reused_warning_updates {
            if extra.is_empty() {
                continue;
            }
            let cp = *ch as u32;
            let existing_raw: Option<Option<String>> = tx
                .query_row(
                    "SELECT warnings_json FROM glyph_checkpoints
                     WHERE codepoint = ?1 AND path = 'sample' AND stage = 'accepted'",
                    params![cp],
                    |r| r.get(0),
                )
                .optional()?;
            let Some(existing_opt) = existing_raw else {
                continue;
            };
            let mut merged: Vec<String> = existing_opt
                .as_deref()
                .map(serde_json::from_str)
                .transpose()?
                .unwrap_or_default();
            let mut changed = false;
            for msg in extra {
                if !merged.iter().any(|m| m == msg) {
                    merged.push(msg.clone());
                    changed = true;
                }
            }
            if changed {
                let warn_json = serde_json::to_string(&merged)?;
                tx.execute(
                    "UPDATE glyph_checkpoints SET warnings_json = ?1, updated_at = ?2 WHERE codepoint = ?3",
                    params![warn_json, now, cp],
                )?;
            }
        }

        tx.commit()?;
        Ok(out)
    }

    /// Load persisted warnings for all accepted Sample Glyphs (for deterministic resumed reports).
    pub fn load_all_sample_warnings(&self) -> CliResult<Vec<(char, Vec<String>)>> {
        let mut stmt = self.conn.prepare(
            "SELECT codepoint, warnings_json FROM glyph_checkpoints
             WHERE path = 'sample' AND stage = 'accepted' AND warnings_json IS NOT NULL
             ORDER BY codepoint",
        )?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, u32>(0)?, r.get::<_, String>(1)?)))?;
        let mut out = Vec::new();
        for row in rows {
            let (cp, raw) = row?;
            if let Some(ch) = char::from_u32(cp) {
                let ws: Vec<String> = serde_json::from_str(&raw)?;
                if !ws.is_empty() {
                    out.push((ch, ws));
                }
            }
        }
        Ok(out)
    }

    /// Load artifact SHA-256 hashes for all accepted Sample Glyphs.
    pub fn load_sample_artifact_hashes(&self) -> CliResult<BTreeMap<char, String>> {
        let mut stmt = self.conn.prepare(
            "SELECT codepoint, artifact_hash FROM glyph_checkpoints
             WHERE path = 'sample' AND stage = 'accepted' AND artifact_hash IS NOT NULL
             ORDER BY codepoint",
        )?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, u32>(0)?, r.get::<_, String>(1)?)))?;
        let mut out = BTreeMap::new();
        for row in rows {
            let (cp, digest) = row?;
            if let Some(ch) = char::from_u32(cp) {
                out.insert(ch, digest);
            }
        }
        Ok(out)
    }

    /// Load ALL accepted Sample Glyphs in the workspace (used as Style References even under `--chars`).
    pub fn load_all_accepted_sample_glyphs(
        &self,
        cache: &ContentAddressedCache,
    ) -> CliResult<Vec<(char, CanonicalGlyph)>> {
        let mut stmt = self.conn.prepare(
            "SELECT codepoint, artifact_hash FROM glyph_checkpoints
             WHERE path = 'sample' AND stage = 'accepted' AND artifact_hash IS NOT NULL
             ORDER BY codepoint",
        )?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, u32>(0)?, r.get::<_, String>(1)?)))?;
        let mut out = Vec::new();
        for row in rows {
            let (cp, digest) = row?;
            if let Some(ch) = char::from_u32(cp) {
                out.push((ch, cache.get_json(&digest)?));
            }
        }
        Ok(out)
    }

    /// Atomically write `glyph` into the content-addressed cache FIRST, then commit
    /// `cache_entries` and transition the checkpoint to `Accepted` in a single SQLite transaction.
    pub fn record_accepted_glyph(
        &mut self,
        cache: &ContentAddressedCache,
        ch: char,
        glyph: &CanonicalGlyph,
        cache_key: &str,
        sample_score: Option<f64>,
    ) -> CliResult<String> {
        self.record_terminal_glyph(cache, ch, glyph, GlyphStage::Accepted, cache_key, sample_score, None)
    }

    /// Atomically persist a glyph artifact (`Accepted` or `Unresolved`) prior to SQLite commit.
    #[allow(clippy::too_many_arguments)]
    pub fn record_terminal_glyph(
        &mut self,
        cache: &ContentAddressedCache,
        ch: char,
        glyph: &CanonicalGlyph,
        stage: GlyphStage,
        cache_key: &str,
        sample_score: Option<f64>,
        error_message: Option<&str>,
    ) -> CliResult<String> {
        self.ensure_writable()?;
        if !matches!(stage, GlyphStage::Accepted | GlyphStage::Unresolved) {
            return Err(CliError::Input(format!(
                "record_terminal_glyph requires Accepted or Unresolved, got {stage:?}"
            )));
        }
        let bytes = serde_json::to_vec(glyph)?;
        let digest = cache.put_bytes(&bytes)?;
        let prov_json = serde_json::to_string(glyph.provenance())?;
        let now = now_unix();
        let cp = ch as u32;

        let tx = self.conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let (path_str, from_str): (String, String) = tx
            .query_row(
                "SELECT path, stage FROM glyph_checkpoints WHERE codepoint = ?1",
                params![cp],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?
            .ok_or_else(|| CliError::Input(format!("glyph U+{cp:04X} not initialized")))?;
        let path = GlyphPath::from_db(&path_str)?;
        let from = GlyphStage::from_db(&from_str)?;
        if !is_valid_transition(path, from, stage) {
            return Err(CliError::InvalidTransition {
                codepoint: cp,
                path,
                from,
                to: stage,
            });
        }
        tx.execute(
            "INSERT INTO cache_entries (cache_key, object_hash, kind, byte_len, created_at)
             VALUES (?1, ?2, 'canonical_glyph', ?3, ?4)
             ON CONFLICT(cache_key) DO UPDATE SET object_hash = excluded.object_hash, byte_len = excluded.byte_len",
            params![cache_key, digest, bytes.len() as i64, now],
        )?;
        let stage_s = stage.as_db_str();
        tx.execute(
            "UPDATE glyph_checkpoints
             SET stage = ?1, last_stable_stage = ?1, in_progress = 0,
                 cache_key = ?2, artifact_hash = ?3,
                 sample_score = COALESCE(?4, sample_score),
                 provenance_json = ?5,
                 error_message = COALESCE(?6, error_message),
                 updated_at = ?7
             WHERE codepoint = ?8",
            params![
                stage_s,
                cache_key,
                digest,
                sample_score,
                prov_json,
                error_message,
                now,
                cp
            ],
        )?;
        tx.commit()?;
        Ok(digest)
    }

    /// Apply multiple forward checkpoint transitions in a single SQLite transaction.
    /// Read-only check whether a Missing Glyph already has a valid cached terminal artifact matching `eff_key`.
    pub fn has_valid_missing_cache(
        &self,
        cache: &ContentAddressedCache,
        ch: char,
        eff_key: &str,
    ) -> CliResult<bool> {
        Ok(match self.get_glyph(ch)? {
            Some(cp) => {
                matches!(cp.stage, GlyphStage::Accepted | GlyphStage::Unresolved)
                    && cp.cache_key.as_deref() == Some(eff_key)
                    && self.load_cached_glyph(cache, ch)?.is_some()
            }
            None => false,
        })
    }

    pub fn load_cached_glyph(
        &self,
        cache: &ContentAddressedCache,
        ch: char,
    ) -> CliResult<Option<CanonicalGlyph>> {
        let digest: Option<String> = self
            .conn
            .query_row(
                "SELECT artifact_hash FROM glyph_checkpoints WHERE codepoint = ?1",
                params![ch as u32],
                |r| r.get(0),
            )
            .optional()?
            .flatten();
        match digest {
            Some(d) => Ok(Some(cache.get_json(&d)?)),
            None => Ok(None),
        }
    }

    /// Load all `Accepted` or `Unresolved` Han `CanonicalGlyph`s that have a cached artifact.
    /// Returns `(glyphs, unresolved_count)`.
    pub fn load_compilable_glyphs(
        &self,
        cache: &ContentAddressedCache,
    ) -> CliResult<(Vec<CanonicalGlyph>, usize)> {
        let mut stmt = self.conn.prepare(
            "SELECT codepoint, stage, artifact_hash FROM glyph_checkpoints
             WHERE stage IN ('accepted', 'unresolved') AND artifact_hash IS NOT NULL
             ORDER BY codepoint",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, u32>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
            ))
        })?;
        let mut glyphs = Vec::new();
        let mut unresolved_count = 0usize;
        for row in rows {
            let (_cp, stage_s, digest) = row?;
            if stage_s == "unresolved" {
                unresolved_count += 1;
            }
            glyphs.push(cache.get_json(&digest)?);
        }
        Ok((glyphs, unresolved_count))
    }

    /// Replace the upstream reference dependencies of `dependent` (used for selective invalidation).
    pub fn set_dependencies(&mut self, dependent: char, refs: &[char]) -> CliResult<()> {
        self.ensure_writable()?;
        let dep_cp = dependent as u32;
        let tx = self.conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "DELETE FROM glyph_dependencies WHERE dependent_cp = ?1",
            params![dep_cp],
        )?;
        for &r in refs {
            tx.execute(
                "INSERT OR IGNORE INTO glyph_dependencies (dependent_cp, ref_cp) VALUES (?1, ?2)",
                params![dep_cp, r as u32],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Invalidate `root` and every downstream glyph transitively referencing it.
    /// Resets affected rows back to `Pending` and clears their cached artifact pointer.
    pub fn invalidate_glyph_and_dependents(&mut self, root: char, reason: &str) -> CliResult<usize> {
        self.invalidate_glyph_and_dependents_with_path(root, None, reason)
    }

    /// Invalidate `root` (optionally transitioning `root`'s `path` to `new_root_path`, e.g.
    /// `Missing -> Sample` when a real Sample Image is added) and every downstream dependent.
    pub fn invalidate_glyph_and_dependents_with_path(
        &mut self,
        root: char,
        new_root_path: Option<GlyphPath>,
        reason: &str,
    ) -> CliResult<usize> {
        self.ensure_writable()?;
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let affected = invalidate_subtree_tx(&tx, root, new_root_path, reason, now_unix())?;
        tx.commit()?;
        Ok(affected)
    }

    pub fn record_asset(&mut self, asset: &AssetRecord) -> CliResult<()> {
        self.ensure_writable()?;
        self.conn.execute(
            "INSERT INTO assets (asset_id, kind, path, sha256, version, license, metadata_json, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
             ON CONFLICT(asset_id) DO UPDATE SET
               kind = excluded.kind,
               path = excluded.path,
               sha256 = excluded.sha256,
               version = excluded.version,
               license = excluded.license,
               metadata_json = excluded.metadata_json,
               updated_at = excluded.updated_at",
            params![
                asset.asset_id,
                asset.kind,
                asset.path,
                asset.sha256,
                asset.version,
                asset.license,
                asset.metadata_json,
                now_unix()
            ],
        )?;
        Ok(())
    }

    pub fn list_assets_by_prefix(&self, prefix: &str) -> CliResult<Vec<AssetRecord>> {
        let pattern = format!("{prefix}%");
        let mut stmt = self.conn.prepare(
            "SELECT asset_id, kind, path, sha256, version, license, metadata_json
             FROM assets WHERE asset_id LIKE ?1 ORDER BY asset_id DESC",
        )?;
        let rows = stmt.query_map(params![pattern], |r| {
            Ok(AssetRecord {
                asset_id: r.get(0)?,
                kind: r.get(1)?,
                path: r.get(2)?,
                sha256: r.get(3)?,
                version: r.get(4)?,
                license: r.get(5)?,
                metadata_json: r.get(6)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(CliError::from)
    }

    pub fn get_asset(&self, asset_id: &str) -> CliResult<Option<AssetRecord>> {
        let row = self
            .conn
            .query_row(
                "SELECT asset_id, kind, path, sha256, version, license, metadata_json
                 FROM assets WHERE asset_id = ?1",
                params![asset_id],
                |r| {
                    Ok(AssetRecord {
                        asset_id: r.get(0)?,
                        kind: r.get(1)?,
                        path: r.get(2)?,
                        sha256: r.get(3)?,
                        version: r.get(4)?,
                        license: r.get(5)?,
                        metadata_json: r.get(6)?,
                    })
                },
            )
            .optional()?;
        Ok(row)
    }

    pub fn get_glyph(&self, ch: char) -> CliResult<Option<GlyphCheckpoint>> {
        let row = self
            .conn
            .query_row(
                "SELECT codepoint, path, stage, last_stable_stage, in_progress,
                        cache_key, artifact_hash, input_hash, model_hash,
                        glyph_standard, common_rule_version, algorithm_version,
                        sample_score, provenance_json, error_message, updated_at
                 FROM glyph_checkpoints WHERE codepoint = ?1",
                params![ch as u32],
                row_to_checkpoint,
            )
            .optional()?;
        row.transpose()
    }

    /// Durably reserve one Astra call binding `model_id` and `contact_sheet_sha256`.
    pub fn reserve_astra_call_with_model_and_sheet(
        &mut self,
        purpose: AstraPurpose,
        codepoints: &[char],
        model_id: &str,
        contact_sheet_sha256: Option<&str>,
        note: &str,
    ) -> CliResult<i64> {
        self.ensure_writable()?;
        let valid_model = crate::astra::validate_astra_model(model_id)?;
        let now = now_unix();
        let tx = self.conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let (max_calls, reserved_calls): (i64, i64) = tx.query_row(
            "SELECT max_calls, reserved_calls FROM astra_budget WHERE id = 1",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        let max_u = max_calls.max(0) as u64;
        let res_u = reserved_calls.max(0) as u64;
        if res_u >= max_u {
            return Err(CliError::AstraBudgetExhausted {
                max: max_u,
                reserved: res_u,
            });
        }
        tx.execute(
            "UPDATE astra_budget SET reserved_calls = reserved_calls + 1, updated_at = ?1 WHERE id = 1",
            params![now],
        )?;
        let cps_json = encode_codepoints_json(codepoints)?;
        let err_note = if note.is_empty() { None } else { Some(note) };
        tx.execute(
            "INSERT INTO astra_audits (purpose, codepoints_json, model_id, contact_sheet_sha256, status, disposition, error_message, created_at)
             VALUES (?1, ?2, ?3, ?4, 'reserved', 'reserved', ?5, ?6)",
            params![astra_purpose_as_str(purpose), cps_json, valid_model, contact_sheet_sha256, err_note, now],
        )?;
        let audit_id = tx.last_insert_rowid();
        tx.commit()?;
        Ok(audit_id)
    }

    pub fn commit_astra_audit_with_verdict(
        &mut self,
        audit_id: i64,
        response_json: &str,
        verdict: &str,
        disposition: &str,
    ) -> CliResult<()> {
        self.ensure_writable()?;
        self.conn.execute(
            "UPDATE astra_audits
             SET status = 'committed', verdict = ?1, disposition = ?2,
                 response_json = ?3, error_message = NULL, committed_at = ?4
             WHERE id = ?5",
            params![verdict, disposition, response_json, now_unix(), audit_id],
        )?;
        Ok(())
    }

    pub fn fail_astra_audit(
        &mut self,
        audit_id: i64,
        status: AstraAuditStatus,
        error_message: &str,
    ) -> CliResult<()> {
        self.ensure_writable()?;
        self.conn.execute(
            "UPDATE astra_audits
             SET status = ?1, disposition = 'local_fallback', error_message = ?2, committed_at = ?3
             WHERE id = ?4",
            params![status.as_str(), error_message, now_unix(), audit_id],
        )?;
        Ok(())
    }

    /// Look up the latest committed Astra diagnosis matching `(purpose, codepoints, contact_sheet_sha256)`.
    pub fn find_committed_astra_audit(
        &self,
        purpose: AstraPurpose,
        codepoints: &[char],
        contact_sheet_sha256: &str,
    ) -> CliResult<Option<AstraAuditRecord>> {
        let cps_json = encode_codepoints_json(codepoints)?;
        let row = self
            .conn
            .query_row(
                "SELECT id, purpose, codepoints_json, model_id, contact_sheet_sha256, status, verdict, disposition,
                        response_json, error_message, created_at, committed_at
                 FROM astra_audits
                 WHERE purpose = ?1 AND codepoints_json = ?2 AND contact_sheet_sha256 = ?3 AND status = 'committed'
                 ORDER BY id DESC LIMIT 1",
                params![astra_purpose_as_str(purpose), cps_json, contact_sheet_sha256],
                row_to_audit,
            )
            .optional()?;
        row.transpose()
    }

    pub fn list_astra_audits(&self) -> CliResult<Vec<AstraAuditRecord>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, purpose, codepoints_json, model_id, contact_sheet_sha256, status, verdict, disposition,
                    response_json, error_message, created_at, committed_at
             FROM astra_audits ORDER BY id",
        )?;
        let rows = stmt.query_map([], row_to_audit)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row??);
        }
        Ok(out)
    }

    /// Return authoritative confirmed Sample Glyph codepoints matching compilable cache rows.
    pub fn confirmed_sample_codepoints(&self) -> CliResult<BTreeSet<char>> {
        let mut stmt = self.conn.prepare(
            "SELECT codepoint, path, stage, provenance_json FROM glyph_checkpoints
             WHERE stage IN ('accepted', 'unresolved') AND artifact_hash IS NOT NULL
             ORDER BY codepoint",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, u32>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, Option<String>>(3)?,
            ))
        })?;
        let mut samples = BTreeSet::new();
        for row in rows {
            let (cp_u, path_s, stage_s, prov_opt) = row?;
            let Some(ch) = char::from_u32(cp_u) else {
                continue;
            };
            let is_sample = (path_s == "sample" && stage_s == "accepted")
                || prov_opt
                    .as_deref()
                    .is_some_and(|p| p.contains("\"sample_glyph\""));
            if is_sample {
                samples.insert(ch);
            }
        }
        Ok(samples)
    }

    /// Return authoritative cleared Routine Glyph codepoints (`accepted` non-sample glyphs).
    pub fn cleared_routine_codepoints(&self) -> CliResult<BTreeSet<char>> {
        let mut stmt = self.conn.prepare(
            "SELECT codepoint, path, provenance_json FROM glyph_checkpoints
             WHERE stage = 'accepted' ORDER BY codepoint",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, u32>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, Option<String>>(2)?,
            ))
        })?;
        let mut cleared = BTreeSet::new();
        for row in rows {
            let (cp_u, path_s, prov_opt) = row?;
            let Some(ch) = char::from_u32(cp_u) else {
                continue;
            };
            let is_sample = path_s == "sample"
                || prov_opt
                    .as_deref()
                    .is_some_and(|p| p.contains("\"sample_glyph\""));
            if !is_sample {
                cleared.insert(ch);
            }
        }
        Ok(cleared)
    }

    pub fn astra_budget(&self) -> CliResult<AstraBudgetSnapshot> {
        let (max_calls, reserved_calls, model_id): (i64, i64, String) = self.conn.query_row(
            "SELECT max_calls, reserved_calls, model_id FROM astra_budget WHERE id = 1",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )?;
        Ok(AstraBudgetSnapshot {
            max_calls: max_calls.max(0) as u64,
            reserved_calls: reserved_calls.max(0) as u64,
            model_id,
        })
    }

    pub fn get_astra_audit(&self, audit_id: i64) -> CliResult<Option<AstraAuditRecord>> {
        let row = self
            .conn
            .query_row(
                "SELECT id, purpose, codepoints_json, model_id, contact_sheet_sha256, status, verdict, disposition,
                        response_json, error_message, created_at, committed_at
                 FROM astra_audits WHERE id = ?1",
                params![audit_id],
                row_to_audit,
            )
            .optional()?;
        row.transpose()
    }

    pub fn status_snapshot(&self, charset: &TargetCharset) -> CliResult<StatusSnapshot> {
        let total_han = charset.han_chars().len();
        let mut counts = StageCounts::default();
        let mut tracked = 0usize;
        let mut stmt = self
            .conn
            .prepare("SELECT stage, COUNT(*) FROM glyph_checkpoints GROUP BY stage")?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))?;
        for row in rows {
            let (stage_s, cnt_i) = row?;
            let cnt = cnt_i.max(0) as usize;
            tracked += cnt;
            match GlyphStage::from_db(&stage_s)? {
                GlyphStage::Pending => counts.pending += cnt,
                GlyphStage::SampleExtracted => counts.sample_extracted += cnt,
                GlyphStage::FallbackToMissing => counts.fallback_to_missing += cnt,
                GlyphStage::GeneratedAudited => counts.generated_audited += cnt,
                GlyphStage::Hard => counts.hard += cnt,
                GlyphStage::Repaired(1) => counts.repaired_1 += cnt,
                GlyphStage::Repaired(2) => counts.repaired_2 += cnt,
                GlyphStage::Repaired(3) => counts.repaired_3 += cnt,
                GlyphStage::Repaired(_) => {}
                GlyphStage::Accepted => counts.accepted += cnt,
                GlyphStage::Unresolved => counts.unresolved += cnt,
                GlyphStage::Failed => counts.failed += cnt,
            }
        }
        counts.untracked = total_han.saturating_sub(tracked);

        let failed_codepoints = query_codepoints_by_stage(&self.conn, "failed")?;
        let unresolved_codepoints = query_codepoints_by_stage(&self.conn, "unresolved")?;
        let astra_budget = self.astra_budget()?;

        let mut asset_stmt = self.conn.prepare(
            "SELECT asset_id, kind, path, sha256, version, license, metadata_json
             FROM assets ORDER BY asset_id",
        )?;
        let assets = asset_stmt
            .query_map([], |r| {
                Ok(AssetRecord {
                    asset_id: r.get(0)?,
                    kind: r.get(1)?,
                    path: r.get(2)?,
                    sha256: r.get(3)?,
                    version: r.get(4)?,
                    license: r.get(5)?,
                    metadata_json: r.get(6)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;

        let glyph_standard = self
            .get_config_value("glyph_standard")?
            .map(|s| s.parse())
            .transpose()?;
        let common_rule_version = self.get_config_value("common_rule_version")?;
        let algorithm_version = self.get_config_value("algorithm_version")?;
        let include_cp936_euro = self.get_config_value("include_cp936_euro")?.as_deref() == Some("1");

        Ok(StatusSnapshot {
            total_han,
            stage_counts: counts,
            failed_codepoints,
            unresolved_codepoints,
            astra_budget,
            assets,
            glyph_standard,
            common_rule_version,
            algorithm_version,
            include_cp936_euro,
        })
    }
}

fn invalidate_subtree_tx(
    tx: &rusqlite::Transaction<'_>,
    root: char,
    new_root_path: Option<GlyphPath>,
    reason: &str,
    now: i64,
) -> CliResult<usize> {
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    let root_cp = root as u32;
    visited.insert(root_cp);
    queue.push_back(root_cp);

    while let Some(cur) = queue.pop_front() {
        let mut stmt =
            tx.prepare("SELECT dependent_cp FROM glyph_dependencies WHERE ref_cp = ?1")?;
        let deps = stmt.query_map(params![cur], |r| r.get::<_, u32>(0))?;
        for dep in deps {
            let d = dep?;
            if visited.insert(d) {
                queue.push_back(d);
            }
        }
    }

    let mut affected = 0usize;
    for cp in visited {
        if cp == root_cp {
            if let Some(p) = new_root_path {
                affected += tx.execute(
                    "UPDATE glyph_checkpoints
                     SET path = ?1, stage = 'pending', last_stable_stage = 'pending', in_progress = 0,
                         cache_key = NULL, artifact_hash = NULL, warnings_json = NULL,
                         error_message = ?2, updated_at = ?3
                     WHERE codepoint = ?4",
                    params![p.as_str(), reason, now, cp],
                )?;
                tx.execute(
                    "DELETE FROM glyph_dependencies WHERE dependent_cp = ?1",
                    params![cp],
                )?;
                continue;
            }
        }
        affected += tx.execute(
            "UPDATE glyph_checkpoints
             SET stage = 'pending', last_stable_stage = 'pending', in_progress = 0,
                 cache_key = NULL, artifact_hash = NULL, error_message = ?1, updated_at = ?2
             WHERE codepoint = ?3",
            params![reason, now, cp],
        )?;
    }
    Ok(affected)
}

fn ensure_han(ch: char, charset: &TargetCharset) -> CliResult<()> {
    if !charset.is_han(ch) {
        return Err(CliError::Input(format!(
            "codepoint U+{:04X} is not a Han Character in Target Charset (Fallback Symbols are not checkpointed)",
            ch as u32
        )));
    }
    Ok(())
}

fn init_schema(conn: &Connection) -> CliResult<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS workspace_config (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS glyph_checkpoints (
            codepoint INTEGER PRIMARY KEY,
            path TEXT NOT NULL,
            stage TEXT NOT NULL,
            last_stable_stage TEXT NOT NULL,
            in_progress INTEGER NOT NULL DEFAULT 0,
            cache_key TEXT,
            artifact_hash TEXT,
            input_hash TEXT,
            model_hash TEXT,
            glyph_standard TEXT NOT NULL,
            common_rule_version TEXT NOT NULL,
            algorithm_version TEXT NOT NULL,
            sample_score REAL,
            provenance_json TEXT,
            warnings_json TEXT,
            error_message TEXT,
            updated_at INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS glyph_dependencies (
            dependent_cp INTEGER NOT NULL,
            ref_cp INTEGER NOT NULL,
            PRIMARY KEY (dependent_cp, ref_cp)
        );
        CREATE TABLE IF NOT EXISTS cache_entries (
            cache_key TEXT PRIMARY KEY,
            object_hash TEXT NOT NULL,
            kind TEXT NOT NULL,
            byte_len INTEGER NOT NULL,
            created_at INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS assets (
            asset_id TEXT PRIMARY KEY,
            kind TEXT NOT NULL,
            path TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            version TEXT,
            license TEXT,
            metadata_json TEXT,
            updated_at INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS astra_budget (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            max_calls INTEGER NOT NULL,
            reserved_calls INTEGER NOT NULL DEFAULT 0,
            model_id TEXT NOT NULL,
            updated_at INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS astra_audits (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            purpose TEXT NOT NULL,
            codepoints_json TEXT NOT NULL,
            model_id TEXT NOT NULL DEFAULT 'gpt-6.3-astra',
            contact_sheet_sha256 TEXT,
            status TEXT NOT NULL,
            verdict TEXT,
            disposition TEXT,
            response_json TEXT,
            error_message TEXT,
            created_at INTEGER NOT NULL,
            committed_at INTEGER
        );",
    )?;
    Ok(())
}

fn get_cfg_tx(conn: &Connection, key: &str) -> CliResult<Option<String>> {
    conn.query_row(
        "SELECT value FROM workspace_config WHERE key = ?1",
        params![key],
        |r| r.get(0),
    )
    .optional()
    .map_err(CliError::from)
}

fn set_cfg(conn: &Connection, key: &str, value: &str, now: i64) -> CliResult<()> {
    conn.execute(
        "INSERT INTO workspace_config (key, value, updated_at) VALUES (?1, ?2, ?3)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
        params![key, value, now],
    )?;
    Ok(())
}

fn query_codepoints_by_stage(conn: &Connection, stage: &str) -> CliResult<Vec<String>> {
    let mut stmt =
        conn.prepare("SELECT codepoint FROM glyph_checkpoints WHERE stage = ?1 ORDER BY codepoint")?;
    let rows = stmt.query_map(params![stage], |r| {
        let cp = r.get::<_, u32>(0)?;
        Ok(format!("U+{cp:04X}"))
    })?;
    rows.collect::<Result<Vec<_>, _>>().map_err(CliError::from)
}

fn row_to_checkpoint(r: &rusqlite::Row<'_>) -> rusqlite::Result<CliResult<GlyphCheckpoint>> {
    let cp_u = r.get::<_, u32>(0)?;
    let path_s = r.get::<_, String>(1)?;
    let stage_s = r.get::<_, String>(2)?;
    let last_stable_s = r.get::<_, String>(3)?;
    let in_progress_i = r.get::<_, i32>(4)?;
    let cache_key = r.get::<_, Option<String>>(5)?;
    let artifact_hash = r.get::<_, Option<String>>(6)?;
    let input_hash = r.get::<_, Option<String>>(7)?;
    let model_hash = r.get::<_, Option<String>>(8)?;
    let glyph_standard_s = r.get::<_, String>(9)?;
    let common_rule_version = r.get::<_, String>(10)?;
    let algorithm_version = r.get::<_, String>(11)?;
    let sample_score = r.get::<_, Option<f64>>(12)?;
    let provenance_json = r.get::<_, Option<String>>(13)?;
    let error_message = r.get::<_, Option<String>>(14)?;
    let updated_at = r.get::<_, i64>(15)?;

    Ok((|| {
        let codepoint = char::from_u32(cp_u)
            .ok_or_else(|| CliError::Input(format!("invalid scalar value U+{cp_u:04X}")))?;
        Ok(GlyphCheckpoint {
            codepoint,
            path: GlyphPath::from_db(&path_s)?,
            stage: GlyphStage::from_db(&stage_s)?,
            last_stable_stage: GlyphStage::from_db(&last_stable_s)?,
            in_progress: in_progress_i != 0,
            cache_key,
            artifact_hash,
            input_hash,
            model_hash,
            glyph_standard: glyph_standard_s.parse()?,
            common_rule_version,
            algorithm_version,
            sample_score,
            provenance_json,
            error_message,
            updated_at,
        })
    })())
}

fn encode_codepoints_json(codepoints: &[char]) -> CliResult<String> {
    let cps: Vec<String> = codepoints
        .iter()
        .map(|c| format!("U+{:04X}", *c as u32))
        .collect();
    serde_json::to_string(&cps).map_err(CliError::from)
}

fn row_to_audit(r: &rusqlite::Row<'_>) -> rusqlite::Result<CliResult<AstraAuditRecord>> {
    let id = r.get::<_, i64>(0)?;
    let purpose_s = r.get::<_, String>(1)?;
    let cps_json = r.get::<_, String>(2)?;
    let model_id = r.get::<_, String>(3)?;
    let contact_sheet_sha256 = r.get::<_, Option<String>>(4)?;
    let status_s = r.get::<_, String>(5)?;
    let verdict = r.get::<_, Option<String>>(6)?;
    let disposition = r.get::<_, Option<String>>(7)?;
    let response_json = r.get::<_, Option<String>>(8)?;
    let error_message = r.get::<_, Option<String>>(9)?;
    let created_at = r.get::<_, i64>(10)?;
    let committed_at = r.get::<_, Option<i64>>(11)?;

    Ok((|| {
        let raw_cps: Vec<String> = serde_json::from_str(&cps_json)?;
        let mut codepoints = Vec::with_capacity(raw_cps.len());
        for s in raw_cps {
            let hex_s = s.strip_prefix("U+").unwrap_or(&s);
            let val = u32::from_str_radix(hex_s, 16)
                .map_err(|e| CliError::Input(format!("invalid codepoint `{s}`: {e}")))?;
            let ch = char::from_u32(val)
                .ok_or_else(|| CliError::Input(format!("invalid scalar value U+{val:04X}")))?;
            codepoints.push(ch);
        }
        Ok(AstraAuditRecord {
            id,
            purpose: astra_purpose_from_db(&purpose_s)?,
            codepoints,
            model_id,
            contact_sheet_sha256,
            status: AstraAuditStatus::from_db(&status_s)?,
            verdict,
            disposition,
            response_json,
            error_message,
            created_at,
            committed_at,
        })
    })())
}

pub(crate) fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}
