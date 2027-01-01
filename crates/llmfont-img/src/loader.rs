use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use image::RgbaImage;
use llmfont_core::TargetCharset;
use serde::{Deserialize, Serialize};

use crate::error::{ImgError, ImgResult};

/// The five supported Sample Image raster formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ImageFormat {
    Png,
    Jpg,
    Gif,
    Tiff,
    Bmp,
}

impl ImageFormat {
    pub fn from_extension(ext: &str) -> Option<Self> {
        match ext.to_ascii_lowercase().as_str() {
            "png" => Some(Self::Png),
            "jpg" | "jpeg" => Some(Self::Jpg),
            "gif" => Some(Self::Gif),
            "tif" | "tiff" => Some(Self::Tiff),
            "bmp" => Some(Self::Bmp),
            _ => None,
        }
    }

    pub fn from_path(path: &Path) -> Option<Self> {
        path.extension()
            .and_then(|s| s.to_str())
            .and_then(Self::from_extension)
    }

    fn from_crate_format(fmt: image::ImageFormat) -> Option<Self> {
        match fmt {
            image::ImageFormat::Png => Some(Self::Png),
            image::ImageFormat::Jpeg => Some(Self::Jpg),
            image::ImageFormat::Gif => Some(Self::Gif),
            image::ImageFormat::Tiff => Some(Self::Tiff),
            image::ImageFormat::Bmp => Some(Self::Bmp),
            _ => None,
        }
    }

    pub fn to_image_format(self) -> image::ImageFormat {
        match self {
            Self::Png => image::ImageFormat::Png,
            Self::Jpg => image::ImageFormat::Jpeg,
            Self::Gif => image::ImageFormat::Gif,
            Self::Tiff => image::ImageFormat::Tiff,
            Self::Bmp => image::ImageFormat::Bmp,
        }
    }
}

/// Decoded RGBA Sample Image alongside its source metadata.
#[derive(Debug, Clone)]
pub struct LoadedSampleImage {
    pub path: PathBuf,
    pub format: ImageFormat,
    pub width: u32,
    pub height: u32,
    pub rgba: RgbaImage,
}

/// Top-level JSON manifest declaring explicit Sample Image -> character mappings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SampleManifest {
    pub samples: Vec<RawManifestEntry>,
}

/// Raw manifest record parsed before per-entry validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawManifestEntry {
    #[serde(default)]
    pub source_id: Option<String>,
    pub path: String,
    #[serde(default)]
    pub character: Option<String>,
    #[serde(default)]
    pub primary: bool,
}

/// Validated manifest entry guaranteed to reference a readable Han Character Sample Image.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestEntry {
    pub source_id: String,
    pub path: PathBuf,
    pub character: char,
    pub primary: bool,
}

/// Category for itemized manifest validation diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ManifestDiagnosticKind {
    UnreadableFile,
    UnsupportedFormat,
    MissingCharacterMapping,
    InvalidCharacterMapping,
    OutOfTargetCharset,
    NonHanCharacter,
    DuplicatePrimary,
    EmptySourceId,
}

/// Single diagnostic emitted when validating a manifest entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestDiagnostic {
    pub index: usize,
    pub path: Option<String>,
    pub character: Option<char>,
    pub kind: ManifestDiagnosticKind,
    pub message: String,
}

/// Result of parsing and validating a Sample Image manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IngestedManifest {
    pub entries: Vec<ManifestEntry>,
    pub diagnostics: Vec<ManifestDiagnostic>,
}

impl IngestedManifest {
    pub fn entries_by_char(&self) -> BTreeMap<char, Vec<&ManifestEntry>> {
        let mut map: BTreeMap<char, Vec<&ManifestEntry>> = BTreeMap::new();
        for entry in &self.entries {
            map.entry(entry.character).or_default().push(entry);
        }
        map
    }
}

/// Sample file discovered in a known dataset directory layout.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredSample {
    pub source_id: String,
    pub path: PathBuf,
    pub character: char,
    pub style: Option<String>,
}

/// Decode a Sample Image restricted strictly to PNG, JPG, GIF, TIFF, and BMP.
pub fn decode_sample_image(path: &Path) -> ImgResult<LoadedSampleImage> {
    let bytes = fs::read(path)?;
    let format = detect_supported_format(&bytes, path)?;
    let dynamic = image::load_from_memory_with_format(&bytes, format.to_image_format())
        .map_err(|err| ImgError::Decode(format!("{}: {err}", path.display())))?;
    let rgba = dynamic.to_rgba8();
    let (width, height) = rgba.dimensions();
    Ok(LoadedSampleImage {
        path: path.to_path_buf(),
        format,
        width,
        height,
        rgba,
    })
}

fn detect_supported_format(header: &[u8], path: &Path) -> ImgResult<ImageFormat> {
    match image::guess_format(header) {
        Ok(detected) => ImageFormat::from_crate_format(detected).ok_or_else(|| {
            ImgError::UnsupportedFormat(format!("{}: detected {detected:?}", path.display()))
        }),
        Err(_) => ImageFormat::from_path(path).ok_or_else(|| {
            ImgError::UnsupportedFormat(format!("{}: unrecognized format", path.display()))
        }),
    }
}

/// Load and validate a JSON manifest from disk, resolving relative paths against its parent dir.
pub fn load_manifest(manifest_path: &Path, charset: &TargetCharset) -> ImgResult<IngestedManifest> {
    let json = fs::read_to_string(manifest_path)?;
    let base_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    parse_manifest_json(&json, base_dir, charset)
}

/// Parse and validate a JSON manifest without ever inferring characters from filenames.
pub fn parse_manifest_json(
    json: &str,
    base_dir: &Path,
    charset: &TargetCharset,
) -> ImgResult<IngestedManifest> {
    let manifest: SampleManifest = serde_json::from_str(json)?;
    let mut entries = Vec::with_capacity(manifest.samples.len());
    let mut diagnostics = Vec::new();
    let mut seen_primary: HashSet<char> = HashSet::new();

    for (index, raw) in manifest.samples.into_iter().enumerate() {
        let source_id = match raw.source_id {
            Some(id) => {
                let trimmed = id.trim();
                if trimmed.is_empty() {
                    diagnostics.push(ManifestDiagnostic {
                        index,
                        path: Some(raw.path),
                        character: None,
                        kind: ManifestDiagnosticKind::EmptySourceId,
                        message: "source_id must not be blank".into(),
                    });
                    continue;
                }
                trimmed.to_string()
            }
            None => raw.path.clone(),
        };

        let ch = match raw.character.as_deref() {
            None | Some("") => {
                diagnostics.push(ManifestDiagnostic {
                    index,
                    path: Some(raw.path),
                    character: None,
                    kind: ManifestDiagnosticKind::MissingCharacterMapping,
                    message: "missing explicit character mapping (filename inference is disabled)"
                        .into(),
                });
                continue;
            }
            Some(text) => {
                let mut chars = text.chars();
                match (chars.next(), chars.next()) {
                    (Some(c), None) if !c.is_control() && !c.is_whitespace() => c,
                    _ => {
                        diagnostics.push(ManifestDiagnostic {
                            index,
                            path: Some(raw.path),
                            character: None,
                            kind: ManifestDiagnosticKind::InvalidCharacterMapping,
                            message: format!(
                                "character mapping must be exactly one non-whitespace Unicode scalar, got {text:?}"
                            ),
                        });
                        continue;
                    }
                }
            }
        };

        if !charset.contains(ch) {
            diagnostics.push(ManifestDiagnostic {
                index,
                path: Some(raw.path),
                character: Some(ch),
                kind: ManifestDiagnosticKind::OutOfTargetCharset,
                message: format!(
                    "character '{ch}' (U+{:04X}) is outside Target Charset",
                    ch as u32
                ),
            });
            continue;
        }

        if !charset.is_han(ch) {
            diagnostics.push(ManifestDiagnostic {
                index,
                path: Some(raw.path),
                character: Some(ch),
                kind: ManifestDiagnosticKind::NonHanCharacter,
                message: format!(
                    "character '{ch}' (U+{:04X}) is a Fallback Symbol; Sample Glyph path accepts Han Characters only",
                    ch as u32
                ),
            });
            continue;
        }

        let resolved = if Path::new(&raw.path).is_absolute() {
            PathBuf::from(&raw.path)
        } else {
            base_dir.join(&raw.path)
        };

        let mut header = [0u8; 32];
        let n = match File::open(&resolved).and_then(|mut f| f.read(&mut header)) {
            Ok(n) => n,
            Err(err) => {
                diagnostics.push(ManifestDiagnostic {
                    index,
                    path: Some(raw.path),
                    character: Some(ch),
                    kind: ManifestDiagnosticKind::UnreadableFile,
                    message: format!("cannot read '{}': {err}", resolved.display()),
                });
                continue;
            }
        };

        if let Err(err) = detect_supported_format(&header[..n], &resolved) {
            diagnostics.push(ManifestDiagnostic {
                index,
                path: Some(raw.path),
                character: Some(ch),
                kind: ManifestDiagnosticKind::UnsupportedFormat,
                message: err.to_string(),
            });
            continue;
        }

        let mut primary = raw.primary;
        if primary && !seen_primary.insert(ch) {
            diagnostics.push(ManifestDiagnostic {
                index,
                path: Some(raw.path),
                character: Some(ch),
                kind: ManifestDiagnosticKind::DuplicatePrimary,
                message: format!(
                    "duplicate primary flag for '{ch}' (U+{:04X}); keeping first pinned primary",
                    ch as u32
                ),
            });
            primary = false;
        }

        entries.push(ManifestEntry {
            source_id,
            path: resolved,
            character: ch,
            primary,
        });
    }

    Ok(IngestedManifest {
        entries,
        diagnostics,
    })
}

/// Discover samples inside `chinese-calligraphy-dataset-with-calligrapher` (`<style>/<char>/<id>.gif`).
/// Discover calligraphy sample images under `root` with adaptive layout recognition:
/// - When `style = Some(name)`, preserve the strict 3-level lookup `<root>/<name>/<char>/*.<ext>`.
/// - When `style = None`, auto-detect:
///   1. Flat single-character files `<root>/<char|U+XXXX>.<ext>`.
///   2. Two-level single-calligrapher directory `<root>/<char>/*.<ext>`.
///   3. Three-level multi-style root `<root>/<style>/<char>/*.<ext>` — returns an error listing
///      available styles if 2+ style subdirectories exist instead of silently mixing calligraphers.
pub fn discover_calligraphy_dataset(
    root: &Path,
    style: Option<&str>,
) -> ImgResult<Vec<DiscoveredSample>> {
    if let Some(name) = style {
        return collect_style_dir_samples(name, &root.join(name));
    }

    let root_label = root
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("samples");

    let mut entries = Vec::new();
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let name = match entry.file_name().to_str() {
            Some(n) if !n.starts_with('.') => n.to_string(),
            _ => continue,
        };
        entries.push((name, entry.path()));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let mut flat_samples: Vec<(char, String, PathBuf)> = Vec::new();
    let mut char_dir_samples: Vec<DiscoveredSample> = Vec::new();
    let mut style_dirs: Vec<(String, PathBuf)> = Vec::new();

    for (name, path) in entries {
        if path.is_file() {
            if ImageFormat::from_path(&path).is_none() {
                continue;
            }
            if let Some(ch) = path.file_stem().and_then(|s| s.to_str()).and_then(parse_char_stem) {
                flat_samples.push((ch, name, path));
            }
        } else if path.is_dir() {
            match probe_subdir(&name, &path)? {
                SubdirKind::StyleDir => style_dirs.push((name, path)),
                SubdirKind::CharDir { ch, mut files } => {
                    files.sort_by(|a, b| a.0.cmp(&b.0));
                    for (_, img_path) in files {
                        let stem = img_path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("sample");
                        char_dir_samples.push(DiscoveredSample {
                            source_id: format!("{root_label}/{ch}/{stem}"),
                            path: img_path,
                            character: ch,
                            style: Some(root_label.to_string()),
                        });
                    }
                }
                SubdirKind::EmptyOrUnrelated => {}
            }
        }
    }

    if style_dirs.len() >= 2 {
        let names: Vec<&str> = style_dirs.iter().map(|(n, _)| n.as_str()).collect();
        return Err(ImgError::InvalidConfig(format!(
            "multiple style subdirectories found under {} ({}); specify an explicit style name or point --samples-dir directly to a single calligrapher directory",
            root.display(),
            names.join(", ")
        )));
    }
    if let Some((style_name, style_dir)) = style_dirs.into_iter().next() {
        return collect_style_dir_samples(&style_name, &style_dir);
    }
    if !char_dir_samples.is_empty() {
        char_dir_samples.sort_by(|a, b| a.character.cmp(&b.character).then_with(|| a.path.cmp(&b.path)));
        return Ok(char_dir_samples);
    }
    if !flat_samples.is_empty() {
        flat_samples.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        return Ok(flat_samples
            .into_iter()
            .map(|(ch, _, path)| {
                let stem = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("sample");
                DiscoveredSample {
                    source_id: format!("{root_label}/{ch}/{stem}"),
                    path,
                    character: ch,
                    style: Some(root_label.to_string()),
                }
            })
            .collect());
    }
    Ok(Vec::new())
}

enum SubdirKind {
    StyleDir,
    CharDir {
        ch: char,
        files: Vec<(String, PathBuf)>,
    },
    EmptyOrUnrelated,
}

fn probe_subdir(dir_name: &str, dir_path: &Path) -> ImgResult<SubdirKind> {
    let dir_char = single_char(dir_name);
    let mut direct_files = Vec::new();
    let mut child_dirs = Vec::new();

    for entry in fs::read_dir(dir_path)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() {
            if dir_char.is_some() && ImageFormat::from_path(&path).is_some() {
                if let Some(fname) = entry.file_name().to_str() {
                    direct_files.push((fname.to_string(), path));
                }
            }
        } else if path.is_dir() {
            if let Some(name) = entry.file_name().to_str() {
                if !name.starts_with('.') && single_char(name).is_some() {
                    child_dirs.push(path);
                }
            }
        }
    }

    if !direct_files.is_empty() {
        return Ok(SubdirKind::CharDir {
            ch: dir_char.expect("checked Some above"),
            files: direct_files,
        });
    }
    for child in child_dirs {
        if dir_contains_image(&child)? {
            return Ok(SubdirKind::StyleDir);
        }
    }
    Ok(SubdirKind::EmptyOrUnrelated)
}

fn dir_contains_image(dir: &Path) -> ImgResult<bool> {
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_file() && ImageFormat::from_path(&path).is_some() {
            return Ok(true);
        }
    }
    Ok(false)
}

fn collect_style_dir_samples(style_name: &str, style_dir: &Path) -> ImgResult<Vec<DiscoveredSample>> {
    let mut char_dirs = Vec::new();
    for entry in fs::read_dir(style_dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        if let Some(name) = entry.file_name().to_str() {
            if let Some(ch) = single_char(name) {
                char_dirs.push((ch, path));
            }
        }
    }
    char_dirs.sort_by_key(|(ch, _)| *ch);

    let mut out = Vec::new();
    for (ch, char_dir) in char_dirs {
        let mut files = Vec::new();
        for entry in fs::read_dir(&char_dir)? {
            let entry = entry?;
            let path = entry.path();
            if !path.is_file() || ImageFormat::from_path(&path).is_none() {
                continue;
            }
            if let Some(fname) = entry.file_name().to_str() {
                files.push((fname.to_string(), path));
            }
        }
        files.sort_by(|a, b| a.0.cmp(&b.0));

        for (_, path) in files {
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("sample");
            out.push(DiscoveredSample {
                source_id: format!("{style_name}/{ch}/{stem}"),
                path,
                character: ch,
                style: Some(style_name.to_string()),
            });
        }
    }

    Ok(out)
}

fn parse_char_stem(stem: &str) -> Option<char> {
    if let Some(ch) = single_char(stem) {
        return Some(ch);
    }
    let hex = stem
        .strip_prefix("U+")
        .or_else(|| stem.strip_prefix("u+"))?;
    if hex.is_empty() || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let cp = u32::from_str_radix(hex, 16).ok()?;
    char::from_u32(cp).filter(|ch| !ch.is_control() && !ch.is_whitespace())
}

/// Discover single-character PNG headwords inside `kangxi-1716/sources/png` (or its `字头PNG` child),
/// explicitly excluding `部首标题` and `重复字头`.
pub fn discover_kangxi_png_dataset(root: &Path) -> ImgResult<Vec<DiscoveredSample>> {
    let headword_dir = if root.join("字头PNG").is_dir() {
        root.join("字头PNG")
    } else {
        root.to_path_buf()
    };

    if headword_dir.components().any(|c| {
        let name = c.as_os_str().to_string_lossy();
        name == "部首标题" || name == "重复字头"
    }) {
        return Ok(Vec::new());
    }

    let mut files = Vec::new();
    for entry in fs::read_dir(&headword_dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        if ImageFormat::from_path(&path) != Some(ImageFormat::Png) {
            continue;
        }
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
            if let Some(ch) = single_char(stem) {
                files.push((ch, path));
            }
        }
    }
    files.sort_by_key(|(ch, _)| *ch);

    Ok(files
        .into_iter()
        .map(|(ch, path)| DiscoveredSample {
            source_id: format!("kangxi/{ch}"),
            path,
            character: ch,
            style: Some("kangxi-1716".into()),
        })
        .collect())
}

fn single_char(s: &str) -> Option<char> {
    let mut chars = s.chars();
    match (chars.next(), chars.next()) {
        (Some(ch), None) if !ch.is_control() && !ch.is_whitespace() => Some(ch),
        _ => None,
    }
}
