# Primary FlowVecFont with staged 512/1024 VAE extension and dual-path vectorization

`FlowVecFont-REF/XL` (MIT license, vector-native latent flow matching) is the default generator, with `FontDiffuser` (non-commercial research license) kept strictly behind an optional comparison/fallback feature flag so default builds remain license-clean. Because the released FVF-VAE is trained at `max_len=256`, sequence extension to 512/1024 follows a staged path: (1) establish a 256-token baseline with topology-preserving cubic Bézier compression to measure truncation rates on ancient calligraphy, (2) fine-tune FVF-VAE on Apple Silicon MLX to 512/1024 using `kangxi-1716` and open-source CJK vector data, and (3) use GlyphWiki IDS component decomposition as a fallback for extreme outlier glyphs. Similarly, sample vectorization implements both Rust+MLX `StarVector-8B` and native geometric contour-tracing + cubic Bézier fitting, selecting or hybridizing them based on quantitative benchmarks against `kangxi-1716` PNG/SVG ground truth.

## Considered Options

- Blindly increasing FVF-VAE decoder `mask_tokens` from 256 to 1024 at inference without fine-tuning: rejected because RoPE positions beyond 256 were never trained and cause severe outline degradation.
- Using `FontDiffuser` (96×96 raster diffusion + vectorization) as the sole primary generator: rejected due to its non-commercial research license and raster-resolution loss on fine calligraphic brush tips.
- Using `StarVector-8B` as the sole sample vectorizer: rejected without benchmarking because an 8B icon-trained VLM is slow and risks hallucinating or smoothing intricate ancient brush strokes compared to precision contour tracing.

## Consequences

- The Rust MLX layer must support both inference and lightweight VAE fine-tuning (autograd + AdamW) on Apple Silicon.
- Both vectorizers and generators must share the exact same `Canonical Glyph` interface so automated benchmarks can compare them apples-to-apples.
