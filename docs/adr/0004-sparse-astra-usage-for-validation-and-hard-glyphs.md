# Sparse Astra usage restricted to algorithmic validation and Hard Glyphs

Astra (invoked via `codex exec -m gpt-6.3-astra --output-schema`, overridable via `--astra-model`) is never called on **Routine Glyphs**. All 21,003 **Han Characters** are screened locally using deterministic Rust geometric checks and **Structural Skeleton** (GlyphWiki + KAGE) topology rules. Astra calls are strictly budgeted for two high-leverage roles: (1) small-sample **Algorithmic Validation** on representative **Contact Sheets** to verify generation/repair correctness and drive **Common Rule Fixes**, and (2) escalated **Hard Glyphs** (extreme stroke/outline complexity or glyphs that fail local geometric/topological audits after local retries), capped at 3 repair rounds with anti-regression best-version retention.

## Considered Options

- Sending contact sheets covering all 21,003 glyphs to Astra: rejected due to unnecessary token consumption and wall-clock latency when deterministic rules already catch most routine geometric/topological issues.
- Eliminating Astra from generation/repair completely: rejected because hard calligraphic glyphs and subtle cross-glyph stylistic regressions require multimodal visual judgment.

## Consequences

- Local Rust geometric and KAGE topology auditors carry primary responsibility for routine quality assurance across the 21,003-glyph corpus.
- The CLI exposes explicit Astra call budgets and escalation thresholds (e.g., `--max-astra-calls`, `--offline`) so cost remains predictable and auditable.
