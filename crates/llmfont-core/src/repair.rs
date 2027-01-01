//! Shared repair directive passed between `llmfont-qa` (Tier 3) and `llmfont-gen` (Tier 2).

use serde::{Deserialize, Serialize};

/// Deterministic repair strategy dispatched to repair executors for **Hard Glyphs**.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RepairDirective {
    Resample {
        round: u8,
        seed_offset: u64,
        guidance_scale_delta: f32,
        reinforce_content_refs: bool,
        alternate_style_ref: bool,
    },
    Reassemble {
        round: u8,
        component_ids: Vec<String>,
    },
    BrushFallback {
        round: u8,
    },
}
