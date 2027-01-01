# LLMFont Execution Plan

> Derived from [llmfont-spec.md](../spec/llmfont-spec.md), [GLOSSARY.md](../../GLOSSARY.md), and ADRs [0001](../adr/0001-rust-native-mlx-and-sole-codex-exception.md)–[0005](../adr/0005-canonical-glyph-1000-upm-and-glyphwiki-variant-priority.md).
> Individual tracer-bullet tickets live under `.scratch/llmfont/issues/01-*.md` through `17-*.md` (`Status: ready-for-agent`).

## 1. Plan Summary

- **Total tickets**: 17 vertical slices numbered `01`–`17` in strict topological order (all `Blocked by` edges point strictly backward; zero cycles).
- **Execution waves**: 7 waves with up to 4 parallel TDD workers per wave and **100% disjoint crate ownership** within every wave.
- **Scope guardrails**:
  - 100% pure-Rust pipeline targeting Apple Silicon MLX via direct Homebrew `mlx-c 0.8.0` (MLX 0.33.0) FFI; zero Python runtime, zero C++ Skia, zero third-party font binaries.
  - Default generator is `FlowVecFont-REF/XL` (MIT). `FlowVecFont-STR/XL` is strictly Out of Scope; `FontDiffuser` is isolated behind opt-in `--features fontdiffuser`; `CompVecFont` weights are never imported.
  - Astra (`codex exec -m gpt-6.3-astra --output-schema`, overridable via `--astra-model`, never bare `astra`) is strictly sparse—never invoked on **Routine Glyphs**, gated by transactional non-refundable SQLite budget reservations, and bypassed cleanly under `--offline`.

---

## 2. Dependency DAG & Parallel Execution Waves

```mermaid
flowchart TD
  T01["01 core + workspace"]
  T02["02 pathops"]
  T03["03 kage"]
  T04["04 img"]
  T05["05 mlx FFI + autograd"]
  T06["06 mlx ZIP64/pickle + safetensors"]
  T07["07 vec geometric + Sample Glyph"]
  T08["08 ttf Noto + cu2qu + readback"]
  T09["09 qa Quality Gate + repair loop"]
  T10["10 vec StarVector + hybrid + bench"]
  T11["11 gen FVF-REF/XL 256 + Stage 1"]
  T12["12 cli prepare + SQLite + compile/status"]
  T13["13 gen Stage 2 VAE + Stage 3 fallback"]
  T14["14 cli CodexAstraAdapter + validate"]
  T15["15 gen opt-in FontDiffuser"]
  T16["16 cli build + finetune-vae + reports"]
  T17["17 cli 5-style bench + CoreText smoke"]

  T01 --> T02 & T03 & T04 & T05
  T05 --> T06
  T02 --> T07 & T08 & T09 & T11
  T04 --> T07
  T03 --> T09 & T11 & T12
  T06 --> T10 & T11 & T12
  T07 --> T10
  T08 --> T12
  T09 --> T12
  T11 --> T13 & T14
  T12 --> T14
  T10 --> T14 & T15 & T16
  T13 --> T15 & T16
  T14 --> T16
  T15 --> T17
  T16 --> T17
```

### Wave Schedule (Disjoint Crate Ownership)

| Wave | Parallel Tickets | Owned Crate(s) | Direct Blockers | Wave Exit Gate |
|---|---|---|---|---|
| **Wave 1** | `01` | `llmfont-core` (+ root workspace stubs) | None | `cargo check --workspace` & `cargo test -p llmfont-core` green |
| **Wave 2** | `02`, `03`, `04`, `05` | `llmfont-pathops`, `llmfont-kage`, `llmfont-img`, `llmfont-mlx` | `01` | All 4 Tier 1 crates pass unit/integration tests; `05` passes live mac-host `mlx-c 0.8.0` parity & autograd check |
| **Wave 3** | `06`, `07`, `08`, `09` | `llmfont-mlx`, `llmfont-vec`, `llmfont-ttf`, `llmfont-qa` | `05` / `02,04` / `02` / `02,03` | Pickle security & sharded safetensors tests, geometric `Sample Glyph` extraction, `.ttf` binary read-back, and local **Quality Gate** zero-Astra tests green |
| **Wave 4** | `10`, `11`, `12` | `llmfont-vec`, `llmfont-gen`, `llmfont-cli` | `06,07` / `02,03,06` / `03,06,08,09` | `StarVector-8B` & `FlowVecFont-REF/XL` MLX numerical parity on mac-host; `prepare`/`compile`/`status` + SQLite cache green |
| **Wave 5** | `13`, `14` | `llmfont-gen`, `llmfont-cli` | `11` / `10,11,12` | Stage 2 VAE checkpoint resume + frozen Transformer gate + Stage 3 fallback green; `CodexAstraAdapter` (`gpt-6.3-astra`) + pre-clearance `validate` contract tests green |
| **Wave 6** | `15`, `16` | `llmfont-gen` (`fontdiffuser` feature), `llmfont-cli` | `10,13` / `10,13,14` | `--features fontdiffuser` verified isolated from default build; full `--offline` `build`, crash-restart equivalence, selective invalidation, and `finetune-vae` green |
| **Wave 7** | `17` | `llmfont-cli` | `15,16` | 5-style held-out benchmark (leak-free), versioned threshold config, default-build license audit, and mac-host CoreText rendering smoke test green |

> **Concurrency guarantee**: Ticket `01` pre-declares all 5-tier internal crate edges (including non-default `llmfont-cli/fontdiffuser → llmfont-gen/fontdiffuser → dep:llmfont-vec`), pins shared dependencies in root `[workspace.dependencies]`, and commits `Cargo.lock` so Waves 2–7 avoid contending on root `Cargo.toml` or `Cargo.lock`. Parallel workers execute in isolated `workspace:"share"` checkouts with isolated `CARGO_TARGET_DIR`, editing exclusively their assigned crate.

---

## 3. 10-Crate Workspace Ownership Map

| Tier | Crate | Tickets | Responsibility & Acyclic Dependency Boundary |
|---|---|---|---|
| Tier 0 | `llmfont-core` | `01` | `RawOutline`, **Canonical Glyph** (`1000 UPM` Y-up), versioned GBK / GB 18030-2022 **Target Charset** (21,003 **Han Characters** + 963/964 **Fallback Symbols**), provenance, read-only TTF/OTF & closed-path SVG loaders, 2D rasterizer. Zero internal crate deps. |
| Tier 1 | `llmfont-pathops` | `02` | Pure-Rust `kurbo` monotonic split, sweep-line intersection, planar graph, Non-Zero union, extrema, CW/CCW winding, `MetricsPolicy` (`HanCentered1000` / `PreserveMetrics`), constrained refitting + rollback. Deps: `core`. |
| Tier 1 | `llmfont-kage` | `03` | GlyphWiki `dump_newest_only` GBK recursive-closure index, on-demand `dump_all_versions` `@<N>` resolver, `--glyph-standard` full-chain + bare-subcomponent variant resolution, KAGE renderer, **Structural Skeleton** (no QA logic). Deps: `core`. |
| Tier 1 | `llmfont-img` | `04` | Manifest validation, 5-format decode, red seal/noise/gridline/border/neighbor cleanup protecting detached dots, deskew/crop/normalize, multi-sample quality ranking + primary pinning. Deps: `core`. |
| Tier 1 | `llmfont-mlx` | `05`, `06` | Sole `mlx-c 0.8.0` FFI crate: safe arrays/streams, neural ops, VJP autograd, AdamW, Metal memory-pool backoff (`05`); pure-Rust ZIP64 + passive Pickle AST reader and atomic sharded `.safetensors` cache (`06`). Deps: `core`. |
| Tier 2 | `llmfont-vec` | `07`, `10` | Path B native geometric contour tracer + cubic Bézier fitting + **Sample Glyph** multi-sample fallback (`07`); Path A MLX `StarVector-8B` (`[49157, 4608]` embedding & 5 SVG special tokens) + `hybrid` escalation + `kangxi-1716` benchmark (`10`). Deps: `core`, `img`, `mlx`, `pathops`. |
| Tier 2 | `llmfont-gen` | `11`, `13`, `15` | `FlowVecFont-REF/XL` 4-ref retrieval, `torchfont 0.13.13` FVF-VAE codec, 256 baseline + Stage 1 compression (`11`); Stage 2 MLX VAE 512/1024 fine-tuning + frozen Transformer gate + Stage 3 component/brush fallback (`13`); opt-in `--features fontdiffuser` (`15`). Deps: `core`, `mlx`, `kage`, `pathops` (+ optional `vec` under `fontdiffuser`). |
| Tier 3 | `llmfont-ttf` | `08` | Verified Noto **Fallback Symbol** weight/metric matching, pure-Rust `cu2qu` + `int16` quantization, `.ttf` table compilation (`cmap` Format 4 + Format 12 + Plane-2), and mandatory binary `.ttf` read-back validator. Deps: `core`, `pathops`. |
| Tier 3 | `llmfont-qa` | `09` | Deterministic geometric + **Structural Skeleton** **Quality Gate** (zero Astra on **Routine Glyphs**), style-aware cursive tolerance, **Contact Sheet** renderer, `AstraReviewer` & `GlyphRepairExecutor` port traits, 3-round lexicographic anti-regression repair loop. Deps: `core`, `pathops`, `kage`. |
| Tier 4 | `llmfont-cli` | `12`, `14`, `16`, `17` | `prepare`, SQLite checkpoint store, exclusive write lock, atomic content-addressed cache, `compile`, `status` (`12`); `CodexAstraAdapter` (`gpt-6.3-astra`), non-refundable budget reservation, `validate` (`14`); resumable `build`, `finetune-vae`, delivery reports (`16`); 5-style held-out `benchmark`, versioned threshold config, opt-in `fontdiffuser` flag, macOS CoreText smoke (`17`). Deps: all lower tiers. |

---

## 4. TDD Verification Strategy

Every ticket follows strict Red → Green → Refactor TDD across the three high-level spec seams (**Canonical Glyph seam**, **MLX numerical seam**, and **CLI end-to-end seam**), avoiding brittle mocks of private internals:

1. **Workspace hygiene, target isolation & conditional native FFI**:
   - Parallel workers run inside isolated `workspace:"share"` checkouts with per-worker `CARGO_TARGET_DIR`. Run `cargo-reclaim . --all --yes` (or `~/.gemini/config/scripts/rust-build.sh`) only inside an isolated worker workspace/target or at synchronized wave boundaries on `mac-host`—never concurrently against a shared `target/` directory.
   - Native Apple Silicon FFI linkage (`mlx-c 0.8.0` in `05` and macOS `CoreText` in `17`) is gated with `#[cfg(all(target_os = "macos", target_arch = "aarch64"))]` (compile-clean `UnsupportedPlatform` stubs elsewhere) so pure-Rust workspace checks pass on Linux sandboxes while live `mac-host` Apple Silicon tests remain mandatory for wave exit gates.
   - Fast deterministic unit/integration tests (`cargo test --workspace`) run on small fixed fixtures with zero network access and zero `codex` installation.
   - Heavyweight MLX model-weight, fine-tuning, and full-corpus tests carry explicit test tags (`#[ignore]` / dedicated feature/target filters) executed deterministically on `mac-host`.

2. **mac-host Apple Silicon live `mlx-c 0.8.0` verification** (Waves 2–7 via `mac-host` Shell / `ssh dfbb@mac-host` fallback on shared `/Users/dfbb/Sites/apps/LLMFont`):
   - **Wave 2 (`05`)**: Confirm Homebrew `mlx-c 0.8.0` (MLX 0.33.0) dynamic linkage, run MLX op & VJP gradient parity tests against recorded reference tensors, verify AdamW convergence, and check Metal memory-pool reclamation.
   - **Wave 3 (`06`)**: Load real tensor slices from `models/flowvecfont` (ZIP64 `.ckpt`) and `models/starvector` (4-shard BF16 `.safetensors`) into live MLX arrays and verify `.safetensors` cache round-trip checksums.
   - **Wave 4 (`10`, `11`)**: Run numerical forward-pass parity checks for `StarVector-8B` and `FlowVecFont-REF/XL` (VAE + Flow Transformer) on Apple Silicon against pre-recorded reference outputs.
   - **Wave 5 (`13`)**: Run short MLX FVF-VAE fine-tuning step + checkpoint resume equivalence + 3-part frozen Transformer compatibility gate on mac-host.

3. **Security, Contract, and Licensing Gates**:
   - **Pickle safety (`06`)**: Adversarial pickle fixtures assert zero `GLOBAL`/`REDUCE` execution, strict `state_dict` allowlist, bounds/overflow/zip-bomb rejection.
   - **Astra & offline contract (`09`, `14`, `16`)**: Fake `codex` binary asserts `-m gpt-6.3-astra` (or `--astra-model`), forbids bare `-m astra`, proves zero Astra invocations on **Routine Glyphs**, blocks cleared **Routine Glyphs** in `validate`, verifies non-refundable SQLite budget across crash/timeout/error/invalid JSON, and completes `--offline` end-to-end with no `codex` binary present.
   - **License cleanliness (`01`, `15`, `16`, `17`)**: `cargo tree` / default-feature checks prove zero `FontDiffuser`, zero `FlowVecFont-STR/XL`, zero `CompVecFont` weights, and zero Python/C++ Skia dependencies in default builds.

4. **Binary `.ttf` Read-Back & macOS CoreText Smoke Gate (`08`, `16`, `17`)**:
   - Every compiled `.ttf` is parsed back from disk to verify `glyf`, `loca`, `head.checkSumAdjustment`, `maxp`, `hhea`, `hmtx`, `OS/2`, `cmap` Format 4 + Format 12 consistency, 100% **Target Charset** coverage (zero `.notdef`), and **Sample Glyph** outline preservation.
   - On mac-host (`17`), the CoreText smoke test loads the output `.ttf`, queries glyph IDs directly from the target `CTFont`, and verifies actual rendered font identity (blocking silent macOS system font fallback) across **Sample Glyphs**, generated **Han Characters**, complex glyphs, Plane-2 GB 18030-2022 **Han Characters**, ASCII, space, punctuation, and kana.
