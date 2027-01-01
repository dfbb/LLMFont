use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use llmfont_qa::{
    astra_response_schema, parse_astra_response_for_codepoints, AstraPurpose, AstraReviewOutcome,
    AstraReviewRequest, AstraReviewer, AstraVerdict, QaError, QaResult,
};
use sha2::{Digest, Sha256};

use crate::error::{CliError, CliResult};
use crate::session::WorkspaceSession;
use crate::store::AstraAuditStatus;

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
        AstraPurpose::AlgorithmicValidation => "algorithmic_validation",
        AstraPurpose::HardGlyph => "hard_glyph",
    };
    let cps: Vec<String> = request
        .codepoints
        .iter()
        .map(|c| format!("U+{:04X}", *c as u32))
        .collect();
    let note = request.context_note.as_deref().unwrap_or("none");
    format!(
        "Review the attached Contact Sheet PNG for LLMFont ({purpose}).\n\
         Columns per row: CAND = generated candidate glyph under review; \
         C1..C4 = Content References (standard structural ground truth); \
         S1..S4 = Style References (real calligraphy style samples).\n\
         Report defects ONLY on the CAND column — do NOT report defects in C1..C4 or S1..S4.\n\
         Target codepoints: {}.\n\
         Context: {note}\n\
         Return ONLY JSON matching the provided output schema.",
        cps.join(", ")
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodexTransportRequest {
    pub model_id: String,
    pub prompt: String,
    pub contact_sheet_png: Vec<u8>,
    pub output_schema: serde_json::Value,
    pub tmp_root: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodexTransportOutput {
    ResponseJson(String),
    Failed {
        status: AstraAuditStatus,
        message: String,
    },
}

/// Narrow transport seam isolating `codex exec` subprocess mechanics from budgeting,
/// memoization, provenance gating, and JSON validation.
pub trait CodexTransport {
    fn invoke(&mut self, request: &CodexTransportRequest) -> CliResult<CodexTransportOutput>;
}

/// Sole subprocess adapter permitted in `llmfont-cli`: spawns `codex exec -m <model>`
/// with stderr redirected to `tmp/stderr.log` and bounded timeout polling.
pub struct SubprocessCodexAdapter {
    config: CodexAstraConfig,
}

impl SubprocessCodexAdapter {
    pub fn new(config: CodexAstraConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &CodexAstraConfig {
        &self.config
    }
}

impl CodexTransport for SubprocessCodexAdapter {
    fn invoke(&mut self, request: &CodexTransportRequest) -> CliResult<CodexTransportOutput> {
        let model_id = validate_astra_model(&request.model_id)?.to_string();
        let tmp = match StagingDir::create(&request.tmp_root) {
            Ok(d) => d,
            Err(e) => {
                return Ok(CodexTransportOutput::Failed {
                    status: AstraAuditStatus::Failed,
                    message: format!("staging dir error: {e}"),
                });
            }
        };
        let sheet_path = tmp.path().join("contact-sheet.png");
        let schema_path = tmp.path().join("schema.json");
        let out_path = tmp.path().join("response.json");
        let stderr_path = tmp.path().join("stderr.log");

        let write_inputs = (|| -> std::io::Result<()> {
            fs::write(&sheet_path, &request.contact_sheet_png)?;
            let schema_bytes = serde_json::to_vec_pretty(&request.output_schema)
                .map_err(|e| std::io::Error::other(e.to_string()))?;
            fs::write(&schema_path, schema_bytes)?;
            Ok(())
        })();
        if let Err(e) = write_inputs {
            return Ok(CodexTransportOutput::Failed {
                status: AstraAuditStatus::Failed,
                message: format!("failed staging codex inputs: {e}"),
            });
        }

        let stderr_file = match File::create(&stderr_path) {
            Ok(f) => f,
            Err(e) => {
                return Ok(CodexTransportOutput::Failed {
                    status: AstraAuditStatus::Failed,
                    message: format!("failed creating stderr log: {e}"),
                });
            }
        };

        let argv_cfg = CodexAstraConfig {
            model_id,
            ..self.config.clone()
        };
        let argv = build_codex_args(&argv_cfg, &sheet_path, &schema_path, &out_path)?;

        let mut child = match Command::new(&self.config.codex_bin)
            .args(&argv)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::from(stderr_file))
            .spawn()
        {
            Ok(c) => c,
            Err(e) => {
                return Ok(CodexTransportOutput::Failed {
                    status: AstraAuditStatus::Failed,
                    message: format!("failed spawning `{}`: {e}", self.config.codex_bin.display()),
                });
            }
        };

        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(request.prompt.as_bytes());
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
                    return Ok(CodexTransportOutput::Failed {
                        status: AstraAuditStatus::Failed,
                        message: format!("wait error: {e}"),
                    });
                }
            }
        };

        let exit_status = match status {
            Ok(st) => st,
            Err(()) => {
                return Ok(CodexTransportOutput::Failed {
                    status: AstraAuditStatus::Timeout,
                    message: format!("codex timed out after {:?}", self.config.timeout),
                });
            }
        };

        if !exit_status.success() {
            let raw_err = fs::read_to_string(&stderr_path).unwrap_or_default();
            let detail = raw_err.trim();
            let message = if detail.is_empty() {
                format!("codex exited with status {exit_status}")
            } else {
                let mut end = detail.len().min(2048);
                while !detail.is_char_boundary(end) {
                    end -= 1;
                }
                format!("codex exited with status {exit_status}: {}", &detail[..end])
            };
            return Ok(CodexTransportOutput::Failed {
                status: AstraAuditStatus::Failed,
                message,
            });
        }

        match fs::read_to_string(&out_path) {
            Ok(raw_json) => Ok(CodexTransportOutput::ResponseJson(raw_json)),
            Err(e) => Ok(CodexTransportOutput::Failed {
                status: AstraAuditStatus::InvalidResponse,
                message: format!("missing codex output JSON: {e}"),
            }),
        }
    }
}

/// Deterministic in-memory [`CodexTransport`] test adapter (zero subprocess spawning).
#[derive(Debug, Default)]
pub struct MockCodexAdapter {
    responses: VecDeque<CodexTransportOutput>,
    recorded_requests: Vec<CodexTransportRequest>,
}

impl MockCodexAdapter {
    pub fn new(responses: impl IntoIterator<Item = CodexTransportOutput>) -> Self {
        Self {
            responses: responses.into_iter().collect(),
            recorded_requests: Vec::new(),
        }
    }

    pub fn push_response(&mut self, output: CodexTransportOutput) {
        self.responses.push_back(output);
    }

    pub fn recorded_requests(&self) -> &[CodexTransportRequest] {
        &self.recorded_requests
    }

    pub fn invoke_count(&self) -> usize {
        self.recorded_requests.len()
    }
}

impl CodexTransport for MockCodexAdapter {
    fn invoke(&mut self, request: &CodexTransportRequest) -> CliResult<CodexTransportOutput> {
        self.recorded_requests.push(request.clone());
        Ok(self.responses.pop_front().unwrap_or_else(|| {
            CodexTransportOutput::Failed {
                status: AstraAuditStatus::Failed,
                message: "MockCodexAdapter queue exhausted".into(),
            }
        }))
    }
}

fn verdict_str(v: AstraVerdict) -> &'static str {
    match v {
        AstraVerdict::Pass => "pass",
        AstraVerdict::Defect => "defect",
    }
}

/// Distinguishes intentional offline/budget bypasses from live transport/schema failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AstraFallbackKind {
    OfflineBypass {
        reason: String,
    },
    TransportFallback {
        status: AstraAuditStatus,
        reason: String,
    },
}

/// Deep Astra Quality Gate owning provenance exclusion checks, `(purpose, codepoints,
/// contact_sheet_sha256)` memoization, `--offline` bypass, non-refundable SQLite budget
/// reservation, and response codepoint validation over a narrow [`CodexTransport`].
pub struct BudgetedAstraGate<'a> {
    session: &'a mut WorkspaceSession,
    transport: &'a mut dyn CodexTransport,
    model_id: String,
    offline: bool,
    last_fallback: Option<AstraFallbackKind>,
}

impl<'a> BudgetedAstraGate<'a> {
    pub fn new(
        session: &'a mut WorkspaceSession,
        transport: &'a mut dyn CodexTransport,
        model_id: impl Into<String>,
        offline: bool,
    ) -> CliResult<Self> {
        let model_id = validate_astra_model(&model_id.into())?.to_string();
        Ok(Self {
            session,
            transport,
            model_id,
            offline,
            last_fallback: None,
        })
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn offline(&self) -> bool {
        self.offline
    }

    pub fn take_last_fallback(&mut self) -> Option<AstraFallbackKind> {
        self.last_fallback.take()
    }
}

impl AstraReviewer for BudgetedAstraGate<'_> {
    fn review(&mut self, request: &AstraReviewRequest) -> QaResult<AstraReviewOutcome> {
        self.last_fallback = None;
        let confirmed_samples = self
            .session
            .confirmed_sample_codepoints()
            .map_err(|e| QaError::AstraInvocation(e.to_string()))?;
        for &ch in &request.codepoints {
            if confirmed_samples.contains(&ch) {
                return Err(QaError::SampleGlyphImmutable {
                    codepoint: ch,
                    reason: "confirmed SampleGlyph cannot be routed to Astra".into(),
                });
            }
        }
        if request.purpose == AstraPurpose::AlgorithmicValidation {
            let cleared_routine = self
                .session
                .cleared_routine_codepoints()
                .map_err(|e| QaError::AstraInvocation(e.to_string()))?;
            for &ch in &request.codepoints {
                if cleared_routine.contains(&ch) {
                    return Err(QaError::RoutineGlyphEscalationBlocked {
                        codepoint: ch,
                        reason: "already-cleared RoutineGlyph cannot be routed to Astra validation"
                            .into(),
                    });
                }
            }
        }

        let sheet_sha256 = hex::encode(Sha256::digest(&request.contact_sheet_png));

        // Reuse committed structured diagnoses ONLY when (purpose, codepoints, contact_sheet_sha256) match.
        if let Some(prev) = self
            .session
            .find_committed_astra_audit(request.purpose, &request.codepoints, &sheet_sha256)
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

        if self.offline {
            let reason = "--offline forbids invoking Astra transport".to_string();
            self.last_fallback = Some(AstraFallbackKind::OfflineBypass {
                reason: reason.clone(),
            });
            return Ok(AstraReviewOutcome::OfflineBypass { reason });
        }

        // Durable non-refundable reservation MUST commit BEFORE invoking transport.
        let audit_id = match self.session.reserve_astra_call(
            request.purpose,
            &request.codepoints,
            &self.model_id,
            Some(&sheet_sha256),
            request.context_note.as_deref().unwrap_or(""),
        ) {
            Ok(id) => id,
            Err(CliError::AstraBudgetExhausted { max, reserved }) => {
                let reason = format!("Astra budget exhausted ({reserved}/{max})");
                self.last_fallback = Some(AstraFallbackKind::OfflineBypass {
                    reason: reason.clone(),
                });
                return Ok(AstraReviewOutcome::OfflineBypass { reason });
            }
            Err(err) => return Err(QaError::AstraInvocation(err.to_string())),
        };

        let transport_req = CodexTransportRequest {
            model_id: self.model_id.clone(),
            prompt: build_codex_prompt(request),
            contact_sheet_png: request.contact_sheet_png.clone(),
            output_schema: astra_response_schema(),
            tmp_root: self.session.work_dir().join("tmp"),
        };

        let raw_json = match self.transport.invoke(&transport_req) {
            Ok(CodexTransportOutput::ResponseJson(json)) => json,
            Ok(CodexTransportOutput::Failed { status, message }) => {
                let _ = self.session.fail_astra_audit(audit_id, status, &message);
                self.last_fallback = Some(AstraFallbackKind::TransportFallback {
                    status,
                    reason: message.clone(),
                });
                return Ok(AstraReviewOutcome::OfflineBypass { reason: message });
            }
            Err(err) => {
                let msg = err.to_string();
                let _ = self
                    .session
                    .fail_astra_audit(audit_id, AstraAuditStatus::Failed, &msg);
                self.last_fallback = Some(AstraFallbackKind::TransportFallback {
                    status: AstraAuditStatus::Failed,
                    reason: msg.clone(),
                });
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
                self.session
                    .commit_astra_audit(audit_id, &raw_json, v, disp)
                    .map_err(|e| QaError::AstraInvocation(e.to_string()))?;
                Ok(AstraReviewOutcome::Report(report))
            }
            Err(e) => {
                let msg = format!("invalid Astra JSON response: {e}");
                let _ = self.session.fail_astra_audit(
                    audit_id,
                    AstraAuditStatus::InvalidResponse,
                    &msg,
                );
                self.last_fallback = Some(AstraFallbackKind::TransportFallback {
                    status: AstraAuditStatus::InvalidResponse,
                    reason: msg.clone(),
                });
                Ok(AstraReviewOutcome::OfflineBypass { reason: msg })
            }
        }
    }
}
