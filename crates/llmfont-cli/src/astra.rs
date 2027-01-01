use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use llmfont_qa::{
    astra_response_schema, parse_astra_response_for_codepoints, AstraPurpose as QaAstraPurpose,
    AstraReviewOutcome, AstraReviewRequest, AstraReviewer, AstraVerdict, QaError, QaResult,
};
use sha2::{Digest, Sha256};

use crate::error::{CliError, CliResult};
use crate::store::{AstraAuditStatus, AstraPurpose, WorkspaceStore};

static STAGE_SEQ: AtomicU64 = AtomicU64::new(0);

struct StagingDir(PathBuf);

impl StagingDir {
    fn create(root: &Path) -> std::io::Result<Self> {
        let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = root.join(format!("astra-{}-{seq}", std::process::id()));
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for StagingDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub const DEFAULT_ASTRA_MODEL: &str = "gpt-6.3-astra";

/// Validate an Astra model identifier, rejecting empty values and bare `astra`.
pub fn validate_astra_model(model_id: &str) -> CliResult<&str> {
    let trimmed = model_id.trim();
    if trimmed.is_empty() {
        return Err(CliError::Input(
            "Astra model ID cannot be empty (default is `gpt-6.3-astra`)".into(),
        ));
    }
    if trimmed.eq_ignore_ascii_case("astra") {
        return Err(CliError::Input(
            "bare model alias `astra` is forbidden; use `gpt-6.3-astra` or an explicit valid model ID".into(),
        ));
    }
    Ok(trimmed)
}

#[derive(Debug, Clone)]
pub struct CodexAstraConfig {
    pub codex_bin: PathBuf,
    pub model_id: String,
    pub offline: bool,
    pub timeout: Duration,
}

impl Default for CodexAstraConfig {
    fn default() -> Self {
        Self {
            codex_bin: PathBuf::from("codex"),
            model_id: DEFAULT_ASTRA_MODEL.into(),
            offline: false,
            timeout: Duration::from_secs(120),
        }
    }
}

/// Build the exact `codex exec` CLI arguments, enforcing valid explicit model IDs.
pub fn build_codex_args(
    config: &CodexAstraConfig,
    contact_sheet_path: &Path,
    schema_path: &Path,
    output_path: &Path,
) -> CliResult<Vec<String>> {
    let model = validate_astra_model(&config.model_id)?;
    Ok(vec![
        "exec".into(),
        "-m".into(),
        model.into(),
        "-c".into(),
        "approval_policy=\"never\"".into(),
        "-s".into(),
        "read-only".into(),
        "--skip-git-repo-check".into(),
        "--ephemeral".into(),
        "--color".into(),
        "never".into(),
        "-i".into(),
        contact_sheet_path.to_string_lossy().into_owned(),
        "--output-schema".into(),
        schema_path.to_string_lossy().into_owned(),
        "-o".into(),
        output_path.to_string_lossy().into_owned(),
        "-".into(),
    ])
}

/// Build a concise prompt requesting strictly schema-compliant JSON diagnosis.
pub fn build_codex_prompt(request: &AstraReviewRequest) -> String {
    let purpose = match request.purpose {
        QaAstraPurpose::AlgorithmicValidation => "algorithmic_validation",
        QaAstraPurpose::HardGlyph => "hard_glyph",
    };
    let cps: Vec<String> = request
        .codepoints
        .iter()
        .map(|c| format!("U+{:04X}", *c as u32))
        .collect();
    let note = request.context_note.as_deref().unwrap_or("none");
    format!(
        "Review the attached Contact Sheet PNG for LLMFont ({purpose}).\n\
         Target codepoints: {}.\n\
         Context: {note}\n\
         Return ONLY JSON matching the provided output schema.",
        cps.join(", ")
    )
}

fn to_store_purpose(p: QaAstraPurpose) -> AstraPurpose {
    match p {
        QaAstraPurpose::AlgorithmicValidation => AstraPurpose::AlgorithmicValidation,
        QaAstraPurpose::HardGlyph => AstraPurpose::HardGlyph,
    }
}

fn verdict_str(v: AstraVerdict) -> &'static str {
    match v {
        AstraVerdict::Pass => "pass",
        AstraVerdict::Defect => "defect",
    }
}

/// Sole subprocess adapter permitted in `llmfont-cli`: wraps `codex exec -m gpt-6.3-astra`
/// with crash-safe non-refundable SQLite budget reservations and committed diagnosis reuse.
pub struct CodexAstraAdapter<'a> {
    store: &'a mut WorkspaceStore,
    config: CodexAstraConfig,
}

impl<'a> CodexAstraAdapter<'a> {
    pub fn new(store: &'a mut WorkspaceStore, config: CodexAstraConfig) -> Self {
        Self { store, config }
    }

    pub fn config(&self) -> &CodexAstraConfig {
        &self.config
    }
}

impl AstraReviewer for CodexAstraAdapter<'_> {
    fn review(&mut self, request: &AstraReviewRequest) -> QaResult<AstraReviewOutcome> {
        let model_id = validate_astra_model(&self.config.model_id)
            .map_err(|e| QaError::InvalidInput(e.to_string()))?
            .to_string();
        let store_purpose = to_store_purpose(request.purpose);
        let sheet_sha256 = hex::encode(Sha256::digest(&request.contact_sheet_png));

        // Reuse committed structured diagnoses ONLY when (purpose, codepoints, contact_sheet_sha256) match.
        if let Some(prev) = self
            .store
            .find_committed_astra_audit(store_purpose, &request.codepoints, &sheet_sha256)
            .map_err(|e| QaError::AstraInvocation(e.to_string()))?
        {
            if let Some(raw_json) = prev.response_json {
                if let Ok(report) =
                    parse_astra_response_for_codepoints(&raw_json, &request.codepoints)
                {
                    return Ok(AstraReviewOutcome::Report(report));
                }
            }
        }

        if self.config.offline {
            return Ok(AstraReviewOutcome::OfflineBypass {
                reason: "--offline forbids spawning codex".into(),
            });
        }

        // Durable non-refundable reservation MUST commit BEFORE spawning `codex`.
        let audit_id = match self.store.reserve_astra_call_with_model_and_sheet(
            store_purpose,
            &request.codepoints,
            &model_id,
            Some(&sheet_sha256),
            request.context_note.as_deref().unwrap_or(""),
        ) {
            Ok(id) => id,
            Err(CliError::AstraBudgetExhausted { max, reserved }) => {
                return Ok(AstraReviewOutcome::OfflineBypass {
                    reason: format!("Astra budget exhausted ({reserved}/{max})"),
                });
            }
            Err(err) => return Err(QaError::AstraInvocation(err.to_string())),
        };

        let tmp_root = self.store.work_dir().join("tmp");
        let tmp = match StagingDir::create(&tmp_root) {
            Ok(d) => d,
            Err(e) => {
                let _ = self.store.fail_astra_audit(
                    audit_id,
                    AstraAuditStatus::Failed,
                    &format!("staging dir error: {e}"),
                );
                return Ok(AstraReviewOutcome::OfflineBypass {
                    reason: format!("Astra staging dir failure: {e}"),
                });
            }
        };
        let sheet_path = tmp.path().join("contact-sheet.png");
        let schema_path = tmp.path().join("schema.json");
        let out_path = tmp.path().join("response.json");
        let stderr_path = tmp.path().join("stderr.log");

        let write_inputs = (|| -> std::io::Result<()> {
            fs::write(&sheet_path, &request.contact_sheet_png)?;
            let schema_bytes = serde_json::to_vec_pretty(&astra_response_schema())
                .map_err(|e| std::io::Error::other(e.to_string()))?;
            fs::write(&schema_path, schema_bytes)?;
            Ok(())
        })();
        if let Err(e) = write_inputs {
            let msg = format!("failed staging codex inputs: {e}");
            let _ = self
                .store
                .fail_astra_audit(audit_id, AstraAuditStatus::Failed, &msg);
            return Ok(AstraReviewOutcome::OfflineBypass { reason: msg });
        }

        let stderr_file = match File::create(&stderr_path) {
            Ok(f) => f,
            Err(e) => {
                let msg = format!("failed creating stderr log: {e}");
                let _ = self
                    .store
                    .fail_astra_audit(audit_id, AstraAuditStatus::Failed, &msg);
                return Ok(AstraReviewOutcome::OfflineBypass { reason: msg });
            }
        };

        let argv = build_codex_args(&self.config, &sheet_path, &schema_path, &out_path)
            .map_err(|e| QaError::InvalidInput(e.to_string()))?;
        let prompt = build_codex_prompt(request);

        let mut child = match Command::new(&self.config.codex_bin)
            .args(&argv)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::from(stderr_file))
            .spawn()
        {
            Ok(c) => c,
            Err(e) => {
                let msg = format!("failed spawning `{}`: {e}", self.config.codex_bin.display());
                let _ = self
                    .store
                    .fail_astra_audit(audit_id, AstraAuditStatus::Failed, &msg);
                return Ok(AstraReviewOutcome::OfflineBypass { reason: msg });
            }
        };

        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(prompt.as_bytes());
        }

        let deadline = Instant::now() + self.config.timeout;
        let status = loop {
            match child.try_wait() {
                Ok(Some(st)) => break Ok(st),
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        break Err(());
                    }
                    thread::sleep(Duration::from_millis(15));
                }
                Err(e) => {
                    let msg = format!("wait error: {e}");
                    let _ = self
                        .store
                        .fail_astra_audit(audit_id, AstraAuditStatus::Failed, &msg);
                    return Ok(AstraReviewOutcome::OfflineBypass { reason: msg });
                }
            }
        };

        let exit_status = match status {
            Ok(st) => st,
            Err(()) => {
                let msg = format!("codex timed out after {:?}", self.config.timeout);
                let _ = self
                    .store
                    .fail_astra_audit(audit_id, AstraAuditStatus::Timeout, &msg);
                return Ok(AstraReviewOutcome::OfflineBypass { reason: msg });
            }
        };

        if !exit_status.success() {
            let raw_err = fs::read_to_string(&stderr_path).unwrap_or_default();
            let detail = raw_err.trim();
            let msg = if detail.is_empty() {
                format!("codex exited with status {exit_status}")
            } else {
                let capped = &detail[..detail.len().min(2048)];
                format!("codex exited with status {exit_status}: {capped}")
            };
            let _ = self
                .store
                .fail_astra_audit(audit_id, AstraAuditStatus::Failed, &msg);
            return Ok(AstraReviewOutcome::OfflineBypass { reason: msg });
        }

        let raw_json = match fs::read_to_string(&out_path) {
            Ok(s) => s,
            Err(e) => {
                let msg = format!("missing codex output JSON: {e}");
                let _ = self
                    .store
                    .fail_astra_audit(audit_id, AstraAuditStatus::InvalidResponse, &msg);
                return Ok(AstraReviewOutcome::OfflineBypass { reason: msg });
            }
        };

        match parse_astra_response_for_codepoints(&raw_json, &request.codepoints) {
            Ok(report) => {
                let v = verdict_str(report.verdict);
                let disp = if report.verdict == AstraVerdict::Pass {
                    "pass"
                } else {
                    "defect_reported"
                };
                self.store
                    .commit_astra_audit_with_verdict(audit_id, &raw_json, v, disp)
                    .map_err(|e| QaError::AstraInvocation(e.to_string()))?;
                Ok(AstraReviewOutcome::Report(report))
            }
            Err(e) => {
                let msg = format!("invalid Astra JSON response: {e}");
                let _ = self
                    .store
                    .fail_astra_audit(audit_id, AstraAuditStatus::InvalidResponse, &msg);
                Ok(AstraReviewOutcome::OfflineBypass { reason: msg })
            }
        }
    }
}
