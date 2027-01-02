# Canonical Glyph 1000 UPM geometry, GlyphWiki variant priority, and Noto fallbacks

Every pipeline stage operates on a single **Canonical Glyph** representation normalized to `1000 UPM` (`ascender = 880`, `descender = -120`, Y-up), closed cubic Bézier contours, Non-Zero fill, TrueType winding (CW outer / CCW inner), and optically centered `1000` advance width for Han characters. Because `3rd/glyphwiki/dump_newest_only.txt` maps many bare codepoints to Japanese (`-j`) forms (e.g., `u6c38` → `u6c38-j`), the offline GBK closure index resolves variants explicitly via `--glyph-standard` (`gb`: `-g` → bare → `-t` → `-j`; `traditional`: `-t`/`-k` → bare → `-g` → `-j`). Non-Han GBK characters (ASCII, digits, punctuation, symbols) are filled from open-source Noto Fonts (`notofonts/notofonts.github.io`, Regular weights) optically scaled to the target calligraphy median height and paired across Serif/Sans families, and final compilation converts cubic curves to quadratic via `cu2qu` into a standard cross-platform `.ttf`.

## Considered Options

- Using raw GlyphWiki bare codepoint lookups: rejected because Japanese `-j` glyph variants silently corrupt Chinese GBK/ancient structural skeletons.
- Storing quadratic curves internally to match TTF `glyf` directly: rejected because FlowVecFont, StarVector, and calligraphic brush fitting operate natively on cubic Béziers, and repeated conversion degrades brush tips.
- Computing per-glyph raster `stroke_density` across all 21,003 Han characters for synthetic weight matching: rejected because only Regular Noto weights are pinned/shipped, leaving raster stroke density unused while adding 21,003 unnecessary CPU rasterizations per delivery; optical bbox height scaling plus Serif/Sans family pairing satisfies delivery metrics in O(1).

## Consequences

- A one-time Rust indexer compiles the 290 MB `dump_newest_only.txt` into a compact local GBK recursive-closure index (not committed to Git) for millisecond lookups.
- The Noto asset manager caches verified TTFs locally and pairs Serif/Sans families with target calligraphy styles.
