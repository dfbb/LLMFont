use serde::{Deserialize, Serialize};

use crate::error::{KageError, KageResult};

/// KAGE stroke primitive type (`a1 % 100`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum KageStrokeKind {
    Transform,
    Line,
    Curve,
    Bend,
    Otsu,
    Bezier,
    VerticalSlash,
    CurveLine,
    Component,
    Other(u8),
}

impl KageStrokeKind {
    pub fn from_a1(a1: i32) -> Self {
        match a1.rem_euclid(100) {
            0 => Self::Transform,
            1 => Self::Line,
            2 => Self::Curve,
            3 => Self::Bend,
            4 => Self::Otsu,
            6 => Self::Bezier,
            7 => Self::VerticalSlash,
            12 => Self::CurveLine,
            99 => Self::Component,
            other => Self::Other(other as u8),
        }
    }
}

/// Non-component KAGE stroke record (`a1 % 100 != 0 && != 99`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrokePrimitive {
    pub a1: i32,
    pub a2: i32,
    pub a3: i32,
    pub p1: [f64; 2],
    pub p2: [f64; 2],
    pub p3: [f64; 2],
    pub p4: [f64; 2],
}

impl StrokePrimitive {
    pub fn kind(&self) -> KageStrokeKind {
        KageStrokeKind::from_a1(self.a1)
    }

    pub fn a1_base(&self) -> i32 {
        self.a1.rem_euclid(100)
    }

    pub fn a1_opt(&self) -> i32 {
        self.a1.div_euclid(100)
    }

    pub fn a2_base(&self) -> i32 {
        self.a2.rem_euclid(100)
    }

    pub fn a2_opt(&self) -> i32 {
        self.a2.div_euclid(100)
    }

    pub fn a2_opt_1(&self) -> i32 {
        self.a2_opt().rem_euclid(10)
    }

    pub fn a2_opt_2(&self) -> i32 {
        self.a2_opt().div_euclid(10).rem_euclid(10)
    }

    pub fn a2_opt_3(&self) -> i32 {
        self.a2_opt().div_euclid(100)
    }

    pub fn a3_base(&self) -> i32 {
        self.a3.rem_euclid(100)
    }

    pub fn a3_opt(&self) -> i32 {
        self.a3.div_euclid(100)
    }

    pub fn a3_opt_1(&self) -> i32 {
        self.a3_opt().rem_euclid(10)
    }

    pub fn a3_opt_2(&self) -> i32 {
        self.a3_opt().div_euclid(10)
    }
}

/// KAGE `99:...` component placement record in `200×200` coordinate space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComponentRef {
    pub sx: f64,
    pub sy: f64,
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
    pub name: String,
    pub sx2: f64,
    pub sy2: f64,
}

/// KAGE `0:...` special transform record (flip / rotate / no-op).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransformRecord {
    pub a1: i32,
    pub a2: i32,
    pub a3: i32,
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
}

impl TransformRecord {
    /// True iff this record carries no active transform operation (`0:0:0:...`).
    pub fn is_noop(&self) -> bool {
        self.a1.div_euclid(100) == 0 && self.a2 == 0 && self.a3 == 0
    }
}

/// Parsed record inside a GlyphWiki KAGE definition string (`$`-separated).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum KageRecord {
    Transform(TransformRecord),
    Stroke(StrokePrimitive),
    Component(ComponentRef),
}

/// Effective regional classification of a GlyphWiki glyph name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum VariantRegion {
    Gb,
    Taiwan,
    Korea,
    Neutral,
    Japan,
}

/// Parse a GlyphWiki KAGE data string into typed records.
pub fn parse_kage_records(entry_name: &str, data: &str) -> KageResult<Vec<KageRecord>> {
    let trimmed = data.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }

    let mut records = Vec::new();
    for part in trimmed.split('$') {
        if part.is_empty() {
            continue;
        }
        let cols: Vec<&str> = part.split(':').collect();
        let a1 = cols[0].parse::<i32>().map_err(|_| KageError::InvalidKage {
            name: entry_name.to_string(),
            reason: format!("invalid stroke type `{}`", cols[0]),
        })?;
        let a1_base = a1.rem_euclid(100);

        if a1_base == 0 {
            if cols.len() < 3 {
                return Err(KageError::InvalidKage {
                    name: entry_name.to_string(),
                    reason: format!("transform record needs >= 3 columns, got {}", cols.len()),
                });
            }
            let a2 = parse_i32(entry_name, cols[1], "a2")?;
            let a3 = parse_i32(entry_name, cols[2], "a3")?;
            let is_noop = a1.div_euclid(100) == 0 && a2 == 0 && a3 == 0;
            if !is_noop && cols.len() < 7 {
                return Err(KageError::InvalidKage {
                    name: entry_name.to_string(),
                    reason: format!("transform record needs >= 7 columns, got {}", cols.len()),
                });
            }
            let opt_coord = |idx: usize, field: &str, default: f64| -> KageResult<f64> {
                if cols.len() > idx && !cols[idx].is_empty() {
                    parse_f64(entry_name, cols[idx], field)
                } else {
                    Ok(default)
                }
            };
            let x1 = opt_coord(3, "x1", 0.0)?;
            let y1 = opt_coord(4, "y1", 0.0)?;
            let x2 = opt_coord(5, "x2", 200.0)?;
            let y2 = opt_coord(6, "y2", 200.0)?;
            records.push(KageRecord::Transform(TransformRecord {
                a1,
                a2,
                a3,
                x1,
                y1,
                x2,
                y2,
            }));
            continue;
        }

        if a1_base == 99 {
            if cols.len() < 8 {
                return Err(KageError::InvalidKage {
                    name: entry_name.to_string(),
                    reason: format!("component record needs >= 8 columns, got {}", cols.len()),
                });
            }
            let comp_name = cols[7].trim();
            if comp_name.is_empty() {
                return Err(KageError::InvalidKage {
                    name: entry_name.to_string(),
                    reason: "component record has empty component name".to_string(),
                });
            }
            let sx = parse_f64(entry_name, cols[1], "sx")?;
            let sy = parse_f64(entry_name, cols[2], "sy")?;
            let x1 = parse_f64(entry_name, cols[3], "x1")?;
            let y1 = parse_f64(entry_name, cols[4], "y1")?;
            let x2 = parse_f64(entry_name, cols[5], "x2")?;
            let y2 = parse_f64(entry_name, cols[6], "y2")?;
            let sx2 = if cols.len() > 9 && !cols[9].is_empty() {
                parse_f64(entry_name, cols[9], "sx2")?
            } else {
                0.0
            };
            let sy2 = if cols.len() > 10 && !cols[10].is_empty() {
                parse_f64(entry_name, cols[10], "sy2")?
            } else {
                0.0
            };
            records.push(KageRecord::Component(ComponentRef {
                sx,
                sy,
                x1,
                y1,
                x2,
                y2,
                name: comp_name.to_string(),
                sx2,
                sy2,
            }));
            continue;
        }

        let needed = match a1_base {
            1 => 7,
            2..=4 => 9,
            6 | 7 | 12 => 11,
            _ => 7,
        };
        if cols.len() < needed {
            return Err(KageError::InvalidKage {
                name: entry_name.to_string(),
                reason: format!(
                    "stroke type {a1_base} needs >= {needed} columns, got {}",
                    cols.len()
                ),
            });
        }
        let a2 = parse_i32(entry_name, cols[1], "a2")?;
        let a3 = parse_i32(entry_name, cols[2], "a3")?;
        let p1 = [
            parse_f64(entry_name, cols[3], "x1")?,
            parse_f64(entry_name, cols[4], "y1")?,
        ];
        let p2 = [
            parse_f64(entry_name, cols[5], "x2")?,
            parse_f64(entry_name, cols[6], "y2")?,
        ];
        let p3 = if cols.len() >= 9 {
            [
                parse_f64(entry_name, cols[7], "x3")?,
                parse_f64(entry_name, cols[8], "y3")?,
            ]
        } else {
            [0.0, 0.0]
        };
        let p4 = if cols.len() >= 11 {
            [
                parse_f64(entry_name, cols[9], "x4")?,
                parse_f64(entry_name, cols[10], "y4")?,
            ]
        } else {
            [0.0, 0.0]
        };
        records.push(KageRecord::Stroke(StrokePrimitive {
            a1,
            a2,
            a3,
            p1,
            p2,
            p3,
            p4,
        }));
    }

    Ok(records)
}

fn parse_i32(entry_name: &str, raw: &str, field: &str) -> KageResult<i32> {
    raw.parse::<i32>().map_err(|_| KageError::InvalidKage {
        name: entry_name.to_string(),
        reason: format!("invalid integer for {field}: `{raw}`"),
    })
}

fn parse_f64(entry_name: &str, raw: &str, field: &str) -> KageResult<f64> {
    let val = raw.parse::<f64>().map_err(|_| KageError::InvalidKage {
        name: entry_name.to_string(),
        reason: format!("invalid float for {field}: `{raw}`"),
    })?;
    if !val.is_finite() {
        return Err(KageError::InvalidKage {
            name: entry_name.to_string(),
            reason: format!("non-finite float for {field}: `{raw}`"),
        });
    }
    Ok(val)
}

/// Returns `Some(target_name)` if `records` represents a whole-character equivalence alias
/// (`99:0:0:0:0:200:200:<target>` with no stretching and no other drawable records).
pub fn whole_char_alias_target(records: &[KageRecord]) -> Option<&str> {
    let mut alias: Option<&str> = None;
    for rec in records {
        match rec {
            KageRecord::Transform(t) if t.is_noop() => continue,
            KageRecord::Transform(_) => return None,
            KageRecord::Stroke(_) => return None,
            KageRecord::Component(comp) => {
                if alias.is_some() {
                    return None;
                }
                let is_full_box = comp.sx == 0.0
                    && comp.sy == 0.0
                    && comp.sx2 == 0.0
                    && comp.sy2 == 0.0
                    && comp.x1 == 0.0
                    && comp.y1 == 0.0
                    && comp.x2 == 200.0
                    && comp.y2 == 200.0;
                if !is_full_box {
                    return None;
                }
                alias = Some(comp.name.as_str());
            }
        }
    }
    alias
}

/// True iff `name` is an unsuffixed bare Unicode codepoint name (`uXXXX`..`uXXXXXX`, lowercase hex).
pub fn is_bare_unicode_name(name: &str) -> bool {
    let Some(hex) = name.strip_prefix('u') else {
        return false;
    };
    (4..=6).contains(&hex.len())
        && hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Returns `(base_name, version)` when `name` carries an explicit `@<version>` pin.
pub fn split_pinned_version(name: &str) -> Option<(&str, &str)> {
    let (base, ver) = name.split_once('@')?;
    if base.is_empty() || ver.is_empty() {
        return None;
    }
    Some((base, ver))
}

/// True iff `name` includes an explicit `@<version>` pin.
pub fn has_pinned_version(name: &str) -> bool {
    split_pinned_version(name).is_some()
}

/// Classify a GlyphWiki name's regional variant suffix (ignoring any `@<N>` pin solely for suffix check).
pub fn region_of_name(name: &str) -> VariantRegion {
    let base = split_pinned_version(name).map_or(name, |(b, _)| b);
    if base.ends_with("-g") {
        VariantRegion::Gb
    } else if base.ends_with("-t") {
        VariantRegion::Taiwan
    } else if base.ends_with("-k") {
        VariantRegion::Korea
    } else if base.ends_with("-j") {
        VariantRegion::Japan
    } else {
        VariantRegion::Neutral
    }
}

/// Unescape `\@` -> `@` in GlyphWiki PostgreSQL dump name columns.
pub(crate) fn unescape_dump_name(raw: &str) -> String {
    if raw.contains(r"\@") {
        raw.replace(r"\@", "@")
    } else {
        raw.to_string()
    }
}

/// Format a Unicode codepoint as a bare GlyphWiki name (`uXXXX`, lowercase hex, at least 4 digits).
pub fn codepoint_to_glyph_name(codepoint: char) -> String {
    format!("u{:04x}", codepoint as u32)
}
