use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::audit::{DefectSeverity, GlyphAuditReport};
use crate::error::{QaError, QaResult};

/// Permitted, mutually exclusive purposes for an Astra visual review call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AstraPurpose {
    AlgorithmicValidation,
    HardGlyph,
}

/// Top-level verdict returned by Astra.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AstraVerdict {
    Pass,
    Defect,
}

/// Allowed deterministic repair/rule recommendations from Astra (never raw contours).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AstraSuggestedAction {
    Regenerate,
    Reassemble,
    BrushFallback,
    CommonRule,
}

/// Single structured diagnosis item returned by Astra.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AstraGlyphDiagnosis {
    pub codepoint: String,
    pub defect_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    pub severity: DefectSeverity,
    pub suggested_action: AstraSuggestedAction,
}

impl AstraGlyphDiagnosis {
    /// Parse `"U+XXXX"`, `"XXXX"`, or a single Unicode character into `char`.
    pub fn parse_codepoint(&self) -> QaResult<char> {
        let trimmed = self.codepoint.trim();
        let mut chars = trimmed.chars();
        if let (Some(only), None) = (chars.next(), chars.next()) {
            return Ok(only);
        }
        let hex = trimmed
            .strip_prefix("U+")
            .or_else(|| trimmed.strip_prefix("u+"))
            .or_else(|| trimmed.strip_prefix("0x"))
            .or_else(|| trimmed.strip_prefix("0X"))
            .unwrap_or(trimmed);
        let code = u32::from_str_radix(hex, 16).map_err(|_| {
            QaError::InvalidAstraResponse(format!("invalid codepoint `{}`", self.codepoint))
        })?;
        char::from_u32(code).ok_or_else(|| {
            QaError::InvalidAstraResponse(format!("non-scalar codepoint `{}`", self.codepoint))
        })
    }
}

/// Minimal structured response contract returned by Astra (`docs/spec/llmfont-spec.md` §12).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AstraValidationReport {
    pub verdict: AstraVerdict,
    pub items: Vec<AstraGlyphDiagnosis>,
}

/// Request sent through the `AstraReviewer` port after passing strict gating checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AstraReviewRequest {
    pub purpose: AstraPurpose,
    pub codepoints: Vec<char>,
    pub contact_sheet_png: Vec<u8>,
    pub context_note: Option<String>,
}

/// Result returned by an `AstraReviewer` implementation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AstraReviewOutcome {
    Report(AstraValidationReport),
    OfflineBypass { reason: String },
}

/// Injectable port trait implemented by `CodexAstraAdapter` in `llmfont-cli` (no subprocess in `llmfont-qa`).
pub trait AstraReviewer {
    fn review(&mut self, request: &AstraReviewRequest) -> QaResult<AstraReviewOutcome>;
}

/// JSON Schema (draft 2020-12) passed to `codex exec -m gpt-6.3-astra --output-schema`.
pub fn astra_response_schema() -> serde_json::Value {
    json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "AstraValidationReport",
        "type": "object",
        "additionalProperties": false,
        "required": ["verdict", "items"],
        "properties": {
            "verdict": {
                "type": "string",
                "enum": ["pass", "defect"]
            },
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["codepoint", "defect_type", "region", "severity", "suggested_action"],
                    "properties": {
                        "codepoint": { "type": "string" },
                        "defect_type": { "type": "string" },
                        "region": { "type": ["string", "null"] },
                        "severity": {
                            "type": "string",
                            "enum": ["info", "warning", "error", "critical"]
                        },
                        "suggested_action": {
                            "type": "string",
                            "enum": ["regenerate", "reassemble", "brush_fallback", "common_rule"]
                        }
                    }
                }
            }
        }
    })
}

/// Deserialize and semantically validate a raw JSON response from Astra.
pub fn parse_astra_response(raw_json: &str) -> QaResult<AstraValidationReport> {
    let report: AstraValidationReport = serde_json::from_str(raw_json)
        .map_err(|e| QaError::InvalidAstraResponse(e.to_string()))?;

    for item in &report.items {
        item.parse_codepoint()?;
        if item.defect_type.trim().is_empty() {
            return Err(QaError::InvalidAstraResponse(
                "diagnosis item defect_type cannot be empty".into(),
            ));
        }
    }

    match report.verdict {
        AstraVerdict::Pass => {
            if report
                .items
                .iter()
                .any(|i| matches!(i.severity, DefectSeverity::Error | DefectSeverity::Critical))
            {
                return Err(QaError::InvalidAstraResponse(
                    "verdict `pass` cannot contain error or critical defect items".into(),
                ));
            }
        }
        AstraVerdict::Defect => {
            if report.items.is_empty() {
                return Err(QaError::InvalidAstraResponse(
                    "verdict `defect` must include at least one diagnosis item".into(),
                ));
            }
        }
    }

    Ok(report)
}

/// Deserialize, semantically validate, and bind every diagnosis codepoint to `expected_codepoints`.
pub fn parse_astra_response_for_codepoints(
    raw_json: &str,
    expected_codepoints: &[char],
) -> QaResult<AstraValidationReport> {
    if expected_codepoints.is_empty() {
        return Err(QaError::InvalidInput(
            "expected_codepoints cannot be empty".into(),
        ));
    }
    let report = parse_astra_response(raw_json)?;
    for item in &report.items {
        let cp = item.parse_codepoint()?;
        if !expected_codepoints.contains(&cp) {
            return Err(QaError::InvalidAstraResponse(format!(
                "diagnosis codepoint U+{:04X} is not in requested batch",
                cp as u32
            )));
        }
    }
    Ok(report)
}

/// Strictly gated Astra review entry point for an escalated `HardGlyph`.
/// Refuses cleared `RoutineGlyph`s and unexhausted `LocalRetry` glyphs without invoking `reviewer`.
pub fn review_hard_glyph(
    reviewer: &mut dyn AstraReviewer,
    audit: &GlyphAuditReport,
    contact_sheet_png: Vec<u8>,
    context_note: Option<String>,
) -> QaResult<AstraReviewOutcome> {
    if !audit.should_invoke_astra() {
        return Err(QaError::RoutineGlyphEscalationBlocked {
            codepoint: audit.codepoint,
            reason: format!(
                "disposition {:?} is not eligible for Astra escalation",
                audit.disposition
            ),
        });
    }
    let request = AstraReviewRequest {
        purpose: AstraPurpose::HardGlyph,
        codepoints: vec![audit.codepoint],
        contact_sheet_png,
        context_note,
    };
    let outcome = reviewer.review(&request)?;
    validate_outcome(&outcome, &request.codepoints)?;
    Ok(outcome)
}

/// Strictly gated Astra review entry point for bounded **Algorithmic Validation** **Contact Sheets**.
/// Blocks any attempt to route already-cleared `RoutineGlyph`s or confirmed `SampleGlyph`s into Astra.
pub fn review_validation_sheet(
    reviewer: &mut dyn AstraReviewer,
    target_codepoints: &[char],
    cleared_routine_codepoints: &[char],
    sample_codepoints: &[char],
    contact_sheet_png: Vec<u8>,
    context_note: Option<String>,
) -> QaResult<AstraReviewOutcome> {
    if target_codepoints.is_empty() {
        return Err(QaError::InvalidInput(
            "validation sheet review requires at least one codepoint".into(),
        ));
    }
    for &cp in target_codepoints {
        if cleared_routine_codepoints.contains(&cp) {
            return Err(QaError::RoutineGlyphEscalationBlocked {
                codepoint: cp,
                reason: "already-cleared RoutineGlyph cannot bypass gate via validate".into(),
            });
        }
        if sample_codepoints.contains(&cp) {
            return Err(QaError::SampleGlyphImmutable {
                codepoint: cp,
                reason: "confirmed SampleGlyph cannot be routed to Astra validation".into(),
            });
        }
    }
    let request = AstraReviewRequest {
        purpose: AstraPurpose::AlgorithmicValidation,
        codepoints: target_codepoints.to_vec(),
        contact_sheet_png,
        context_note,
    };
    let outcome = reviewer.review(&request)?;
    validate_outcome(&outcome, &request.codepoints)?;
    Ok(outcome)
}

fn validate_outcome(outcome: &AstraReviewOutcome, expected_codepoints: &[char]) -> QaResult<()> {
    if let AstraReviewOutcome::Report(report) = outcome {
        // Re-validate in-memory reports returned by adapters/doubles against the exact contract.
        let encoded = serde_json::to_string(report)?;
        parse_astra_response_for_codepoints(&encoded, expected_codepoints)?;
    }
    Ok(())
}
