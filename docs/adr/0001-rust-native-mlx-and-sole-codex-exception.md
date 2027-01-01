# Rust-native MLX inference with zero Python and sole Codex CLI exception

All image processing, vectorization, neural inference/fine-tuning, geometric boolean cleanup, and TTF compilation are implemented natively in Rust targeting Apple Silicon MLX, with zero Python runtime or third-party font binaries. Pretrained PyTorch checkpoints (`.ckpt` / `.pth`) are parsed directly by a safe pure-Rust ZIP+Pickle tensor reader and cached locally as `.safetensors`. The `codex` CLI (invoking Astra for visual evaluation and defect diagnosis) is the sole permitted external executable, and the pipeline must still run end-to-end under an `--offline` flag without it.

## Considered Options

- Calling existing Python MLX/PyTorch reference scripts via subprocess or PyO3: rejected because the delivery requirement strictly mandates a standalone Rust binary with zero Python runtime dependency.
- Requiring an offline Python pre-conversion script for `.ckpt`/`.pth` weights: rejected to keep deployment and first-run workflow completely Python-free.
- Removing `codex` CLI entirely in favor of local-only heuristics: rejected because Astra multimodal visual evaluation is required to catch subtle calligraphic stroke errors and style drift across 21,003 glyphs.

## Consequences

- Every invoked model (`FlowVecFont`, `StarVector`, optional `FontDiffuser`) requires an independent Rust MLX implementation validated numerically against reference weights.
- The pure-Rust checkpoint loader only parses tensor storage metadata and raw byte offsets (never executing arbitrary pickle opcodes), eliminating pickle deserialization security risks.
