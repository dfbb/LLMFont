# LLMFont

AI Chinese calligraphy font generation domain: turning a small set of ancient single-character images into a complete, specification-compliant GBK TrueType font through vector extraction, style-conditioned generation, structural repair, and automated visual verification.

## Core Artifacts

**Sample Image**:
An input single-character raster image from an ancient book, stele rubbing, or calligraphy dataset.
_Avoid_: Input photo, raw scan, source picture

**Sample Glyph**:
A **Canonical Glyph** extracted directly from a **Sample Image** and preserved faithfully in the final font rather than regenerated.
_Avoid_: Original vector, extracted char

**Style Reference**:
A **Sample Glyph** selected as conditioning input to convey brush tip, stroke weight, and calligraphic structure during generation.
_Avoid_: Reference image, style sample

**Content Reference**:
A standard-structure **Canonical Glyph** representing the target character's strokes and topology, used to guide generation of a **Missing Glyph**.
_Avoid_: Reference glyph, template char, base char

**Missing Glyph**:
A character within the **Target Charset** that has no **Sample Glyph** and must be synthesized by the generation pipeline.
_Avoid_: Unseen char, generated char

**Canonical Glyph**:
The single unified internal vector representation of a character across extraction, generation, repair, boolean cleanup, and compilation, storing normalized cubic Bézier contours, metrics, and provenance.
_Avoid_: Intermediate SVG, outline struct, glyph IR

**Target Charset**:
The full GBK (CP936) character set required for font delivery, partitioned into 21,003 **Han Characters** and the remaining **Fallback Symbols**.
_Avoid_: Charset, glyph list

**Han Character**:
One of the 21,003 Chinese characters in the **Target Charset**, always populated via **Sample Glyph** retention or AI generation and quality verification.
_Avoid_: CJK char, ideograph

**Fallback Symbol**:
A non-Han character in the **Target Charset** (ASCII, digits, punctuation, kana, and typographic symbols) populated from open-source **Noto** base outlines optically scaled and Serif/Sans family-paired to match the generated font's metrics.
_Avoid_: Non-Han glyph, punctuation fallback

**Conditioning Session**:
A workspace-scoped conditioning module that owns **Structural Skeleton** lookup, token-budget screening of **Sample Glyphs**, style metric aggregation, and once-per-character **Style Reference** and **Content Reference** resolution ahead of neural synthesis and caching.
_Avoid_: Conditioning helper, ref manager, synth context

## Structure & Quality

**Structural Skeleton**:
A stroke- and component-level structural description of a **Han Character** derived from GlyphWiki and KAGE definitions, used for stroke-count auditing, component decomposition, and structural repair.
_Avoid_: KAGE string, IDS tree, stroke graph

**Quality Gate**:
The tiered verification mechanism that clears **Routine Glyphs** purely through deterministic geometric and **Structural Skeleton** rules, while reserving Astra visual calls strictly for **Algorithmic Validation** and **Hard Glyph** escalation.
_Avoid_: QA check, AI review, full-set visual scan

**Routine Glyph**:
A generated **Canonical Glyph** that passes local geometric and **Structural Skeleton** checks without invoking Astra.
_Avoid_: Normal char, standard glyph

**Hard Glyph**:
A **Han Character** that exceeds normal complexity limits or fails local geometric, topological, or retry checks, making it eligible for Astra visual diagnosis, guided generation, or **Local Glyph Repair**.
_Avoid_: Complex char, failed glyph, outlier

**Algorithmic Validation**:
Small-sample visual inspection of **Contact Sheets** via Astra used to verify pipeline correctness, style consistency, and model parameters so recurring bugs are fixed through **Common Rule Fixes** rather than per-character calls.
_Avoid_: Smoke test, full audit

**Contact Sheet**:
A rendered grid image pairing a small sample of generated **Canonical Glyphs** with their **Content References** and **Style References** for **Algorithmic Validation** by Astra.
_Avoid_: Preview grid, sprite sheet

**Common Rule Fix**:
A systematic adjustment to generation conditioning, curve cleanup, or component assembly applied globally after **Quality Gate** identifies a recurring defect pattern across multiple glyphs.
_Avoid_: Global fix, pipeline tweak

**Local Glyph Repair**:
A character-specific repair (targeted regeneration, skeleton-guided stroke correction, or component reassembly) applied to an individual defective **Canonical Glyph** after **Common Rule Fixes** are exhausted.
_Avoid_: Manual fix, per-char patch

**Repair Directive**:
A declarative, character-specific repair instruction (targeted resampling, component reassembly, or brush fallback) issued by the **Quality Gate** to drive **Local Glyph Repair** on a **Hard Glyph**.
_Avoid_: Repair action, fix command, retry config
