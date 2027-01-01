use std::collections::{BTreeMap, BTreeSet, HashSet};

use serde::{Deserialize, Serialize};

use crate::error::{KageError, KageResult};
use crate::index::{GlyphStandard, GlyphWikiIndex, ResolvedVariant};
use crate::kage_syntax::{
    codepoint_to_glyph_name, has_pinned_version, is_bare_unicode_name, parse_kage_records,
    region_of_name, KageRecord, KageStrokeKind, StrokePrimitive, TransformRecord, VariantRegion,
};

/// Bounds protecting recursive `99:...` expansion from cycles, bombs, or runaway depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpansionLimits {
    pub max_depth: usize,
    pub max_nodes: usize,
    pub max_strokes: usize,
}

impl Default for ExpansionLimits {
    fn default() -> Self {
        Self {
            max_depth: 32,
            max_nodes: 1024,
            max_strokes: 4096,
        }
    }
}

/// Axis-aligned rectangle in KAGE `200×200` coordinate space (Y-down).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlacementBox {
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
}

impl PlacementBox {
    pub const fn new(x1: f64, y1: f64, x2: f64, y2: f64) -> Self {
        Self { x1, y1, x2, y2 }
    }

    pub const fn full() -> Self {
        Self::new(0.0, 0.0, 200.0, 200.0)
    }

    pub const fn empty() -> Self {
        Self::new(0.0, 0.0, 0.0, 0.0)
    }

    pub fn width(self) -> f64 {
        (self.x2 - self.x1).max(0.0)
    }

    pub fn height(self) -> f64 {
        (self.y2 - self.y1).max(0.0)
    }

    pub fn area(self) -> f64 {
        self.width() * self.height()
    }

    pub fn center(self) -> [f64; 2] {
        [(self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5]
    }

    pub fn intersection_area(self, other: Self) -> f64 {
        let ix1 = self.x1.max(other.x1);
        let iy1 = self.y1.max(other.y1);
        let ix2 = self.x2.min(other.x2);
        let iy2 = self.y2.min(other.y2);
        (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0)
    }

    pub fn iou(self, other: Self) -> f64 {
        let inter = self.intersection_area(other);
        let union = self.area() + other.area() - inter;
        if union <= 1e-9 {
            0.0
        } else {
            inter / union
        }
    }

    fn map_child(self, local: Self) -> Self {
        let sx = (self.x2 - self.x1) / 200.0;
        let sy = (self.y2 - self.y1) / 200.0;
        Self::new(
            self.x1 + local.x1 * sx,
            self.y1 + local.y1 * sy,
            self.x1 + local.x2 * sx,
            self.y1 + local.y2 * sy,
        )
    }
}

/// Spatial layout classification derived purely from top-level `99:...` placement boxes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LayoutKind {
    Single,
    LeftRight,
    TopBottom,
    Surround,
    Composite,
}

/// Flattened stroke primitive transformed into root KAGE `200×200` coordinate space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpandedStroke {
    pub kind: KageStrokeKind,
    pub primitive: StrokePrimitive,
}

/// Recursive `99:...` component tree node with variant-resolution provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComponentNode {
    pub requested_name: String,
    pub resolved_name: String,
    pub alias_chain: Vec<String>,
    pub is_bare_unicode_ref: bool,
    pub is_explicit_suffixed: bool,
    pub is_pinned_version: bool,
    pub used_japan_fallback: bool,
    pub used_explicit_japan_ref: bool,
    pub placement: PlacementBox,
    pub local_placement: PlacementBox,
    pub sx: f64,
    pub sy: f64,
    pub sx2: f64,
    pub sy2: f64,
    pub depth: usize,
    pub stroke_count: usize,
    pub children: Vec<ComponentNode>,
    pub missing: bool,
    pub missing_pinned: bool,
}

/// Structural descriptor derived from GlyphWiki/KAGE for retrieval and downstream QA.
/// Contains zero auditing decisions (pass/fail/hard-glyph live exclusively in `llmfont-qa`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructuralSkeleton {
    pub codepoint: Option<char>,
    pub variant: ResolvedVariant,
    pub stroke_count: usize,
    pub stroke_counts_by_kind: BTreeMap<KageStrokeKind, usize>,
    pub strokes: Vec<ExpandedStroke>,
    pub component_tree: Vec<ComponentNode>,
    pub root_component_ids: Vec<String>,
    pub component_ids: Vec<String>,
    pub placement_boxes: Vec<(String, PlacementBox)>,
    pub layout: LayoutKind,
    pub expected_bbox: PlacementBox,
    pub aspect_ratio: f64,
    pub total_stroke_length: f64,
    pub stroke_density: f64,
    #[serde(default)]
    pub expected_connected_components: usize,
    #[serde(default)]
    pub top_level_inline_strokes: usize,
    #[serde(default)]
    pub has_valid_top_level_partition: bool,
    pub has_reliable_decomposition: bool,
    pub structural_basis_available: bool,
    pub subcomponent_japan_fallbacks: Vec<String>,
    pub explicit_japan_component_refs: Vec<String>,
    pub missing_pinned_versions: Vec<String>,
    pub missing_components: Vec<String>,
}

impl StructuralSkeleton {
    /// Single source of truth determining whether Stage 3 / QA may safely dispatch
    /// component-based reassembly for this skeleton (safely rejects legacy cached JSON
    /// whose `#[serde(default)] has_valid_top_level_partition` deserializes to `false`).
    pub fn can_reassemble_components(&self) -> bool {
        self.has_reliable_decomposition
            && self.has_valid_top_level_partition
            && self.top_level_inline_strokes == 0
            && !self.root_component_ids.is_empty()
    }
}

/// Extract the **Structural Skeleton** for a Unicode codepoint using `standard` variant priority.
pub fn extract_skeleton(
    index: &GlyphWikiIndex,
    codepoint: char,
    standard: GlyphStandard,
    limits: ExpansionLimits,
) -> KageResult<StructuralSkeleton> {
    let bare = codepoint_to_glyph_name(codepoint);
    let mut skeleton = extract_skeleton_by_name(index, &bare, standard, limits)?;
    skeleton.codepoint = Some(codepoint);
    Ok(skeleton)
}

/// Extract the **Structural Skeleton** for any GlyphWiki entry name using `standard` priority
/// on bare `uXXXX` roots and bare `uXXXX` subcomponents.
pub fn extract_skeleton_by_name(
    index: &GlyphWikiIndex,
    name: &str,
    standard: GlyphStandard,
    limits: ExpansionLimits,
) -> KageResult<StructuralSkeleton> {
    let variant = index.resolve_name(name, standard)?;
    let alias_depth = variant.alias_chain.len().saturating_sub(1);
    if alias_depth > limits.max_depth {
        return Err(KageError::DepthLimit {
            name: variant.final_name,
            limit: limits.max_depth,
        });
    }
    let mut state = ExpandState::new(limits);
    let mut active_stack = Vec::new();
    let mut active_set = HashSet::new();

    for entry in &variant.alias_chain {
        active_stack.push(entry.clone());
        active_set.insert(entry.clone());
    }

    let (strokes, component_tree, top_level_inline_strokes) = expand_entry(
        index,
        &variant.final_name,
        standard,
        alias_depth,
        PlacementBox::full(),
        &mut active_stack,
        &mut active_set,
        &mut state,
    )?;

    let mut stroke_counts_by_kind: BTreeMap<KageStrokeKind, usize> = BTreeMap::new();
    let mut total_stroke_length = 0.0;
    for s in &strokes {
        *stroke_counts_by_kind.entry(s.kind).or_insert(0) += 1;
        total_stroke_length += estimate_stroke_length(&s.primitive);
    }

    let expected_bbox = compute_strokes_bbox(&strokes).unwrap_or_else(PlacementBox::empty);
    let aspect_ratio = if expected_bbox.height() > 1e-6 {
        expected_bbox.width() / expected_bbox.height()
    } else {
        0.0
    };
    let bbox_area = expected_bbox.area();
    let stroke_density = if bbox_area > 1.0 {
        total_stroke_length / bbox_area
    } else {
        0.0
    };

    let mut root_ids: BTreeSet<String> = BTreeSet::new();
    let mut all_ids: BTreeSet<String> = BTreeSet::new();
    let mut placement_boxes: Vec<(String, PlacementBox)> = Vec::new();
    for node in &component_tree {
        root_ids.insert(node.resolved_name.clone());
        collect_component_metadata(node, &mut all_ids, &mut placement_boxes);
    }

    let layout = classify_layout(&component_tree);
    let expected_connected_components = estimate_connected_components(&strokes);
    let has_valid_top_level_partition = validate_top_level_partition(&component_tree);
    let structural_basis_available = state.missing_pinned_versions.is_empty()
        && state.missing_components.is_empty()
        && state.unsupported_transforms.is_empty();
    let has_reliable_decomposition =
        has_valid_top_level_partition && top_level_inline_strokes == 0 && structural_basis_available;

    Ok(StructuralSkeleton {
        codepoint: None,
        variant,
        stroke_count: strokes.len(),
        stroke_counts_by_kind,
        strokes,
        component_tree,
        root_component_ids: root_ids.into_iter().collect(),
        component_ids: all_ids.into_iter().collect(),
        placement_boxes,
        layout,
        expected_bbox,
        aspect_ratio,
        total_stroke_length,
        stroke_density,
        expected_connected_components,
        top_level_inline_strokes,
        has_valid_top_level_partition,
        has_reliable_decomposition,
        structural_basis_available,
        subcomponent_japan_fallbacks: state.subcomponent_japan_fallbacks.into_iter().collect(),
        explicit_japan_component_refs: state.explicit_japan_component_refs.into_iter().collect(),
        missing_pinned_versions: state.missing_pinned_versions.into_iter().collect(),
        missing_components: state.missing_components.into_iter().collect(),
    })
}

/// Deterministic symmetric similarity score in `[0.0, 1.0]` for **Style Reference** retrieval.
pub fn skeleton_similarity(a: &StructuralSkeleton, b: &StructuralSkeleton) -> f64 {
    let root_score = jaccard_str(&a.root_component_ids, &b.root_component_ids);
    let comp_score = jaccard_str(&a.component_ids, &b.component_ids);
    let layout_score = if a.layout == b.layout { 1.0 } else { 0.0 };
    let stroke_max = a.stroke_count.max(b.stroke_count).max(1) as f64;
    let stroke_score = 1.0 - (a.stroke_count as f64 - b.stroke_count as f64).abs() / stroke_max;
    let dens_max = a.stroke_density.max(b.stroke_density).max(1e-6);
    let dens_score =
        1.0 - (a.stroke_density - b.stroke_density).abs() / dens_max;
    let box_iou = root_box_overlap(a, b);

    // Weighted sum == 1.0
    0.30 * root_score
        + 0.20 * comp_score
        + 0.15 * box_iou
        + 0.15 * layout_score
        + 0.10 * stroke_score
        + 0.10 * dens_score
}

struct ExpandState {
    limits: ExpansionLimits,
    nodes_visited: usize,
    strokes_emitted: usize,
    subcomponent_japan_fallbacks: BTreeSet<String>,
    explicit_japan_component_refs: BTreeSet<String>,
    missing_pinned_versions: BTreeSet<String>,
    missing_components: BTreeSet<String>,
    unsupported_transforms: BTreeSet<String>,
}

impl ExpandState {
    fn new(limits: ExpansionLimits) -> Self {
        Self {
            limits,
            nodes_visited: 0,
            strokes_emitted: 0,
            subcomponent_japan_fallbacks: BTreeSet::new(),
            explicit_japan_component_refs: BTreeSet::new(),
            missing_pinned_versions: BTreeSet::new(),
            missing_components: BTreeSet::new(),
            unsupported_transforms: BTreeSet::new(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_entry(
    index: &GlyphWikiIndex,
    entry_name: &str,
    standard: GlyphStandard,
    depth: usize,
    parent_box: PlacementBox,
    active_stack: &mut Vec<String>,
    active_set: &mut HashSet<String>,
    state: &mut ExpandState,
) -> KageResult<(Vec<ExpandedStroke>, Vec<ComponentNode>, usize)> {
    if depth > state.limits.max_depth {
        return Err(KageError::DepthLimit {
            name: entry_name.to_string(),
            limit: state.limits.max_depth,
        });
    }
    state.nodes_visited += 1;
    if state.nodes_visited > state.limits.max_nodes {
        return Err(KageError::SizeLimit {
            name: entry_name.to_string(),
            limit: state.limits.max_nodes,
        });
    }

    let Some(raw) = index.get_raw(entry_name) else {
        if has_pinned_version(entry_name) {
            state.missing_pinned_versions.insert(entry_name.to_string());
        } else {
            state.missing_components.insert(entry_name.to_string());
        }
        return Ok((Vec::new(), Vec::new(), 0));
    };

    let records = parse_kage_records(entry_name, raw)?;
    let mut strokes = Vec::new();
    let mut children = Vec::new();
    let mut inline_strokes = 0usize;

    for rec in records {
        match rec {
            KageRecord::Transform(t) => {
                if !apply_transform(&mut strokes, &t) {
                    state
                        .unsupported_transforms
                        .insert(format!("{entry_name}:{}:{}:{}", t.a1, t.a2, t.a3));
                }
            }
            KageRecord::Stroke(prim) => {
                state.strokes_emitted += 1;
                if state.strokes_emitted > state.limits.max_strokes {
                    return Err(KageError::SizeLimit {
                        name: entry_name.to_string(),
                        limit: state.limits.max_strokes,
                    });
                }
                inline_strokes += 1;
                strokes.push(ExpandedStroke {
                    kind: prim.kind(),
                    primitive: prim,
                });
            }
            KageRecord::Component(comp) => {
                let local_box = PlacementBox::new(comp.x1, comp.y1, comp.x2, comp.y2);
                let root_box = parent_box.map_child(local_box);
                let is_pinned = has_pinned_version(&comp.name);
                let is_bare = is_bare_unicode_name(&comp.name);
                let is_explicit_suffixed = !is_bare;

                // Resolve bare uXXXX subcomponents with `standard`; preserve explicit suffixes and `@<N>` verbatim.
                let (resolved_name, alias_chain, used_j_fallback, used_explicit_j, missing, missing_pin) =
                    if is_bare {
                        let resolved = match index.resolve_name(&comp.name, standard) {
                            Ok(rv) if active_set.contains(&rv.final_name) && rv.final_name != comp.name && index.get_raw(&comp.name).is_some() => {
                                // Regional variant (e.g. `u61cb-g` shifted from bare `u61cb`) must not loop back onto itself.
                                index.follow_alias_chain(&comp.name, &comp.name)
                            }
                            other => other,
                        };
                        match resolved {
                            Ok(rv) => {
                                if rv.used_japan_fallback {
                                    state
                                        .subcomponent_japan_fallbacks
                                        .insert(rv.final_name.clone());
                                }
                                (
                                    rv.final_name,
                                    rv.alias_chain,
                                    rv.used_japan_fallback,
                                    false,
                                    false,
                                    false,
                                )
                            }
                            Err(KageError::MissingEntry(_)) => {
                                state.missing_components.insert(comp.name.clone());
                                (
                                    comp.name.clone(),
                                    vec![comp.name.clone()],
                                    false,
                                    false,
                                    true,
                                    false,
                                )
                            }
                            Err(err) => return Err(err),
                        }
                    } else {
                        let explicit_j = region_of_name(&comp.name) == VariantRegion::Japan;
                        if explicit_j {
                            state
                                .explicit_japan_component_refs
                                .insert(comp.name.clone());
                        }
                        if index.get_raw(&comp.name).is_none() {
                            if is_pinned {
                                state.missing_pinned_versions.insert(comp.name.clone());
                            } else {
                                state.missing_components.insert(comp.name.clone());
                            }
                            (
                                comp.name.clone(),
                                vec![comp.name.clone()],
                                false,
                                explicit_j,
                                true,
                                is_pinned,
                            )
                        } else {
                            (
                                comp.name.clone(),
                                vec![comp.name.clone()],
                                false,
                                explicit_j,
                                false,
                                false,
                            )
                        }
                    };

                if missing {
                    children.push(ComponentNode {
                        requested_name: comp.name,
                        resolved_name,
                        alias_chain,
                        is_bare_unicode_ref: is_bare,
                        is_explicit_suffixed,
                        is_pinned_version: is_pinned,
                        used_japan_fallback: used_j_fallback,
                        used_explicit_japan_ref: used_explicit_j,
                        placement: root_box,
                        local_placement: local_box,
                        sx: comp.sx,
                        sy: comp.sy,
                        sx2: comp.sx2,
                        sy2: comp.sy2,
                        depth: depth + 1,
                        stroke_count: 0,
                        children: Vec::new(),
                        missing: true,
                        missing_pinned: missing_pin,
                    });
                    continue;
                }

                // Cycle check uses the active ancestor stack so DAG reuse (e.g. 林 = 木 + 木) succeeds.
                if active_set.contains(&resolved_name) {
                    let pos = active_stack
                        .iter()
                        .position(|s| s == &resolved_name)
                        .unwrap_or(0);
                    let mut chain: Vec<String> = active_stack[pos..].to_vec();
                    chain.push(resolved_name);
                    return Err(KageError::Cycle { chain });
                }

                active_stack.push(resolved_name.clone());
                active_set.insert(resolved_name.clone());

                let (mut sub_strokes, sub_children, _) = expand_entry(
                    index,
                    &resolved_name,
                    standard,
                    depth + 1,
                    root_box,
                    active_stack,
                    active_set,
                    state,
                )?;

                active_set.remove(&resolved_name);
                active_stack.pop();

                transform_component_strokes(&mut sub_strokes, &comp);
                let sub_count = sub_strokes.len();
                strokes.extend(sub_strokes);

                children.push(ComponentNode {
                    requested_name: comp.name,
                    resolved_name,
                    alias_chain,
                    is_bare_unicode_ref: is_bare,
                    is_explicit_suffixed,
                    is_pinned_version: is_pinned,
                    used_japan_fallback: used_j_fallback,
                    used_explicit_japan_ref: used_explicit_j,
                    placement: root_box,
                    local_placement: local_box,
                    sx: comp.sx,
                    sy: comp.sy,
                    sx2: comp.sx2,
                    sy2: comp.sy2,
                    depth: depth + 1,
                    stroke_count: sub_count,
                    children: sub_children,
                    missing: false,
                    missing_pinned: false,
                });
            }
        }
    }

    Ok((strokes, children, inline_strokes))
}

fn validate_top_level_partition(roots: &[ComponentNode]) -> bool {
    const MIN_COORD: f64 = -10.0;
    const MAX_COORD: f64 = 210.0;
    const MIN_EXTENT: f64 = 20.0;
    const MAX_PAIR_IOU: f64 = 0.65;

    if roots.is_empty() {
        return false;
    }
    for node in roots {
        let b = node.placement;
        if !b.x1.is_finite() || !b.y1.is_finite() || !b.x2.is_finite() || !b.y2.is_finite() {
            return false;
        }
        if b.x1 < MIN_COORD || b.y1 < MIN_COORD || b.x2 > MAX_COORD || b.y2 > MAX_COORD {
            return false;
        }
        if (b.x2 - b.x1) < MIN_EXTENT || (b.y2 - b.y1) < MIN_EXTENT {
            return false;
        }
    }
    for i in 0..roots.len() {
        for j in (i + 1)..roots.len() {
            if roots[i].placement.iou(roots[j].placement) > MAX_PAIR_IOU {
                return false;
            }
        }
    }
    true
}

fn apply_transform(strokes: &mut [ExpandedStroke], t: &TransformRecord) -> bool {
    if t.is_noop() {
        return true;
    }
    if t.a1.div_euclid(100) != 0 || !matches!((t.a2, t.a3), (97, 0) | (98, 0) | (99, 1..=3)) {
        return false;
    }
    let cx = 0.5 * (t.x1 + t.x2);
    let cy = 0.5 * (t.y1 + t.y2);
    for s in strokes.iter_mut() {
        let p = &mut s.primitive;
        let pts = active_point_count(p.a1_base());
        for pt in [&mut p.p1, &mut p.p2, &mut p.p3, &mut p.p4]
            .into_iter()
            .take(pts)
        {
            *pt = match (t.a2, t.a3) {
                (97, 0) => [pt[0], t.y1 + t.y2 - pt[1]],
                (98, 0) => [t.x1 + t.x2 - pt[0], pt[1]],
                (99, 1) => [cx - (pt[1] - cy), cy + (pt[0] - cx)],
                (99, 2) => [t.x1 + t.x2 - pt[0], t.y1 + t.y2 - pt[1]],
                (99, 3) => [cx + (pt[1] - cy), cy - (pt[0] - cx)],
                _ => unreachable!(),
            };
        }
    }
    true
}

fn transform_component_strokes(strokes: &mut [ExpandedStroke], comp: &crate::kage_syntax::ComponentRef) {
    let Some(cbox) = compute_strokes_bbox(strokes) else {
        return;
    };
    let has_stretch = comp.sx != 0.0 || comp.sy != 0.0;
    let (sx, sx2, sy2) = if has_stretch {
        if comp.sx > 100.0 {
            (comp.sx - 200.0, comp.sx2, comp.sy2)
        } else {
            (comp.sx, 0.0, 0.0)
        }
    } else {
        (0.0, 0.0, 0.0)
    };
    let scale_x = (comp.x2 - comp.x1) / 200.0;
    let scale_y = (comp.y2 - comp.y1) / 200.0;

    for s in strokes.iter_mut() {
        let p = &mut s.primitive;
        let pts = active_point_count(p.a1_base());
        for pt in [&mut p.p1, &mut p.p2, &mut p.p3, &mut p.p4].into_iter().take(pts) {
            if has_stretch {
                if sx != 0.0 || sx2 != 0.0 {
                    pt[0] = stretch_coord(sx, sx2, pt[0], cbox.x1, cbox.x2);
                }
                if comp.sy != 0.0 || sy2 != 0.0 {
                    pt[1] = stretch_coord(comp.sy, sy2, pt[1], cbox.y1, cbox.y2);
                }
            }
            pt[0] = comp.x1 + pt[0] * scale_x;
            pt[1] = comp.y1 + pt[1] * scale_y;
        }
    }
}

fn stretch_coord(dp: f64, sp: f64, p: f64, min_v: f64, max_v: f64) -> f64 {
    let (p1, p2, p3, p4) = if p < sp + 100.0 {
        (min_v, sp + 100.0, min_v, dp + 100.0)
    } else {
        (sp + 100.0, max_v, dp + 100.0, max_v)
    };
    let denom = p2 - p1;
    if denom.abs() < 1e-9 {
        return p3;
    }
    (((p - p1) / denom) * (p4 - p3) + p3).floor()
}

fn active_point_count(a1_base: i32) -> usize {
    match a1_base {
        1 => 2,
        2..=4 => 3,
        6 | 7 | 12 => 4,
        _ => 2,
    }
}

fn compute_strokes_bbox(strokes: &[ExpandedStroke]) -> Option<PlacementBox> {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for s in strokes {
        let p = &s.primitive;
        let pts = active_point_count(p.a1_base());
        for pt in [p.p1, p.p2, p.p3, p.p4].into_iter().take(pts) {
            min_x = min_x.min(pt[0]);
            min_y = min_y.min(pt[1]);
            max_x = max_x.max(pt[0]);
            max_y = max_y.max(pt[1]);
        }
    }

    if min_x.is_finite() && min_y.is_finite() && max_x.is_finite() && max_y.is_finite() {
        Some(PlacementBox::new(min_x, min_y, max_x, max_y))
    } else {
        None
    }
}

fn estimate_stroke_length(p: &StrokePrimitive) -> f64 {
    let dist = |a: [f64; 2], b: [f64; 2]| (b[0] - a[0]).hypot(b[1] - a[1]);
    match p.a1_base() {
        1 => dist(p.p1, p.p2),
        2..=4 => dist(p.p1, p.p2) + dist(p.p2, p.p3),
        6 | 7 | 12 => dist(p.p1, p.p2) + dist(p.p2, p.p3) + dist(p.p3, p.p4),
        _ => dist(p.p1, p.p2),
    }
}

fn collect_component_metadata(
    node: &ComponentNode,
    all_ids: &mut BTreeSet<String>,
    boxes: &mut Vec<(String, PlacementBox)>,
) {
    all_ids.insert(node.resolved_name.clone());
    boxes.push((node.resolved_name.clone(), node.placement));
    for child in &node.children {
        collect_component_metadata(child, all_ids, boxes);
    }
}

fn classify_layout(roots: &[ComponentNode]) -> LayoutKind {
    if roots.len() <= 1 {
        return LayoutKind::Single;
    }

    for (i, a) in roots.iter().enumerate() {
        let a_area = a.placement.area();
        for (j, b) in roots.iter().enumerate() {
            if i == j {
                continue;
            }
            let b_area = b.placement.area();
            if b_area > 1.0 && a_area > b_area * 1.8 {
                let overlap = a.placement.intersection_area(b.placement) / b_area;
                if overlap >= 0.70 {
                    return LayoutKind::Surround;
                }
            }
        }
    }

    let mut min_cx = f64::INFINITY;
    let mut max_cx = f64::NEG_INFINITY;
    let mut min_cy = f64::INFINITY;
    let mut max_cy = f64::NEG_INFINITY;
    for node in roots {
        let [cx, cy] = node.placement.center();
        min_cx = min_cx.min(cx);
        max_cx = max_cx.max(cx);
        min_cy = min_cy.min(cy);
        max_cy = max_cy.max(cy);
    }
    let dx = max_cx - min_cx;
    let dy = max_cy - min_cy;
    if dx > dy * 1.35 {
        LayoutKind::LeftRight
    } else if dy > dx * 1.35 {
        LayoutKind::TopBottom
    } else {
        LayoutKind::Composite
    }
}

fn jaccard_str(a: &[String], b: &[String]) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let sa: HashSet<&str> = a.iter().map(String::as_str).collect();
    let sb: HashSet<&str> = b.iter().map(String::as_str).collect();
    let inter = sa.intersection(&sb).count() as f64;
    let union = sa.union(&sb).count() as f64;
    if union == 0.0 {
        0.0
    } else {
        inter / union
    }
}

fn root_box_overlap(a: &StructuralSkeleton, b: &StructuralSkeleton) -> f64 {
    if a.component_tree.is_empty() && b.component_tree.is_empty() {
        return a.expected_bbox.iou(b.expected_bbox);
    }
    if a.component_tree.is_empty() || b.component_tree.is_empty() {
        return 0.0;
    }
    let avg_best = |src: &[ComponentNode], dst: &[ComponentNode]| -> f64 {
        let sum: f64 = src
            .iter()
            .map(|n| {
                dst.iter()
                    .filter(|m| m.resolved_name == n.resolved_name)
                    .map(|m| n.placement.iou(m.placement))
                    .fold(0.0_f64, f64::max)
            })
            .sum();
        sum / src.len() as f64
    };
    0.5 * (avg_best(&a.component_tree, &b.component_tree)
        + avg_best(&b.component_tree, &a.component_tree))
}

/// Stroke-width proximity tolerance (in KAGE `200×200` units) for merging intersecting or
/// touching strokes into a single connected component.
pub const STROKE_CONNECT_TOL: f64 = 6.0;

/// Flatten a KAGE stroke primitive into its rendered centerline polyline in `200×200` space.
pub fn stroke_centerline(primitive: &StrokePrimitive) -> Vec<[f64; 2]> {
    const K_MAGE: f64 = 10.0;
    let mut pts = Vec::new();
    for seg in crate::renderer::stroke_centerline_segments(primitive, K_MAGE) {
        if pts.is_empty() {
            pts.extend(seg);
        } else {
            pts.extend(seg.into_iter().skip(1));
        }
    }
    pts
}

/// Count connected stroke clusters in KAGE `200×200` space under `STROKE_CONNECT_TOL`.
pub fn estimate_connected_components(strokes: &[ExpandedStroke]) -> usize {
    let polylines: Vec<Vec<[f64; 2]>> = strokes
        .iter()
        .map(|s| stroke_centerline(&s.primitive))
        .filter(|p| !p.is_empty())
        .collect();
    let n = polylines.len();
    if n <= 1 {
        return n;
    }

    let boxes: Vec<PlacementBox> = polylines
        .iter()
        .map(|pts| polyline_bbox(pts))
        .collect();
    let mut parent: Vec<usize> = (0..n).collect();
    let find = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };

    let tol_sq = STROKE_CONNECT_TOL * STROKE_CONNECT_TOL;
    for i in 0..n {
        for j in (i + 1)..n {
            if boxes_distance_sq(boxes[i], boxes[j]) > tol_sq {
                continue;
            }
            let ri = find(&mut parent, i);
            let rj = find(&mut parent, j);
            if ri == rj {
                continue;
            }
            if polylines_within_tol_sq(&polylines[i], &polylines[j], tol_sq) {
                parent[rj] = ri;
            }
        }
    }

    let mut roots = HashSet::new();
    for i in 0..n {
        roots.insert(find(&mut parent, i));
    }
    roots.len()
}

fn polyline_bbox(pts: &[[f64; 2]]) -> PlacementBox {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &p in pts {
        min_x = min_x.min(p[0]);
        min_y = min_y.min(p[1]);
        max_x = max_x.max(p[0]);
        max_y = max_y.max(p[1]);
    }
    PlacementBox::new(min_x, min_y, max_x, max_y)
}

fn boxes_distance_sq(a: PlacementBox, b: PlacementBox) -> f64 {
    let dx = (a.x1 - b.x2).max(b.x1 - a.x2).max(0.0);
    let dy = (a.y1 - b.y2).max(b.y1 - a.y2).max(0.0);
    dx * dx + dy * dy
}

fn polylines_within_tol_sq(a: &[[f64; 2]], b: &[[f64; 2]], tol_sq: f64) -> bool {
    if a.len() == 1 && b.len() == 1 {
        return pt_dist_sq(a[0], b[0]) <= tol_sq;
    }
    if a.len() == 1 {
        return b.windows(2).any(|w| point_to_seg_dist_sq(a[0], w[0], w[1]) <= tol_sq);
    }
    if b.len() == 1 {
        return a.windows(2).any(|w| point_to_seg_dist_sq(b[0], w[0], w[1]) <= tol_sq);
    }
    for wa in a.windows(2) {
        for wb in b.windows(2) {
            if seg_to_seg_dist_sq(wa[0], wa[1], wb[0], wb[1]) <= tol_sq {
                return true;
            }
        }
    }
    false
}

fn pt_dist_sq(a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    dx * dx + dy * dy
}

fn point_to_seg_dist_sq(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len_sq = abx * abx + aby * aby;
    if len_sq <= 1e-12 {
        return pt_dist_sq(p, a);
    }
    let t = (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len_sq).clamp(0.0, 1.0);
    let proj = [a[0] + abx * t, a[1] + aby * t];
    pt_dist_sq(p, proj)
}

fn seg_to_seg_dist_sq(a1: [f64; 2], a2: [f64; 2], b1: [f64; 2], b2: [f64; 2]) -> f64 {
    if segments_intersect(a1, a2, b1, b2) {
        return 0.0;
    }
    point_to_seg_dist_sq(a1, b1, b2)
        .min(point_to_seg_dist_sq(a2, b1, b2))
        .min(point_to_seg_dist_sq(b1, a1, a2))
        .min(point_to_seg_dist_sq(b2, a1, a2))
}

fn orient(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn segments_intersect(a1: [f64; 2], a2: [f64; 2], b1: [f64; 2], b2: [f64; 2]) -> bool {
    let o1 = orient(a1, a2, b1);
    let o2 = orient(a1, a2, b2);
    let o3 = orient(b1, b2, a1);
    let o4 = orient(b1, b2, a2);
    ((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0))
        && ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0))
}
