# Direct mlx-c FFI binding and pure-Rust PathOps over kurbo

The Rust MLX engine (`llmfont-mlx`) binds directly to Homebrew's official `mlx-c` 0.8.0 (MLX 0.33.0, MIT license) via a thin safe FFI layer rather than depending on community `mlx-rs` bindings that may lag behind current MLX releases or Apple M5 Max kernels. Likewise, contour boolean cleanup (`llmfont-pathops`) is implemented in pure Rust over `kurbo` (monotonic cubic splitting, sweep-line intersection, planar graph construction, Non-Zero union, extrema insertion, and curve refitting) instead of linking C++ Skia PathOps.

## Considered Options

- Using third-party `mlx-rs`: rejected due to frequent version lag behind MLX C++ releases and incomplete autograd/op coverage needed for FVF-VAE fine-tuning.
- Writing custom Metal compute shaders from scratch: rejected as unnecessary duplication of MLX's optimized Apple Silicon matmul, SDPA, and VJP autodiff graph.
- Wrapping `3rd/skia-pathops` via C++ FFI: rejected to honor the strict zero-C++-third-party-binary and Rust-native delivery constraint.

## Consequences

- `llmfont-mlx` owns lifecycle safety (reference-counted MLX arrays/streams and Metal memory-pool throttling) across inference and VAE fine-tuning.
- `llmfont-pathops` must be regression-tested against complex multi-contour outlines from `kangxi-1716` to guarantee zero self-intersections and valid TrueType winding.
