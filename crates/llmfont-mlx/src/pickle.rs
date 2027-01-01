//! Safe pure-Rust passive Pickle AST parser (protocols 2–5).
//! Never imports or executes any Python callable; enforces strict opcode, global, and resource limits.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;

use serde::{Deserialize, Serialize};

use crate::{DType, MlxError, MlxResult};

/// Byte order of raw tensor storage bytes inside a PyTorch archive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ByteOrder {
    Little,
    Big,
}

/// Explicit security and resource limits for checkpoint/safetensors parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointLimits {
    pub max_archive_entries: usize,
    pub max_pickle_bytes: u64,
    pub max_pickle_ops: usize,
    pub max_recursion_depth: usize,
    pub max_stack_depth: usize,
    pub max_memo_entries: usize,
    pub max_tensor_elements: usize,
    pub max_decompressed_bytes: u64,
    pub max_safetensors_header_bytes: u64,
}

impl Default for CheckpointLimits {
    fn default() -> Self {
        Self {
            max_archive_entries: 50_000,
            max_pickle_bytes: 64 * 1024 * 1024,
            max_pickle_ops: 5_000_000,
            max_recursion_depth: 64,
            max_stack_depth: 200_000,
            max_memo_entries: 200_000,
            max_tensor_elements: 512 * 1024 * 1024,
            max_decompressed_bytes: 16 * 1024 * 1024 * 1024,
            max_safetensors_header_bytes: 64 * 1024 * 1024,
        }
    }
}

/// Persistent storage descriptor referenced by one or more tensors (supporting shared storages).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageDescriptor {
    pub dtype: DType,
    pub key: String,
    pub device: String,
    pub numel: usize,
}

/// Tensor metadata decoded passively from `_rebuild_tensor_v2` / `_rebuild_tensor`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorDescriptor {
    pub storage: StorageDescriptor,
    pub storage_offset: usize,
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
    pub requires_grad: bool,
}

/// Result of passively parsing a PyTorch `data.pkl` stream.
#[derive(Debug, Clone)]
pub struct ParsedCheckpointPickle {
    pub tensors: BTreeMap<String, TensorDescriptor>,
    pub hyper_parameters: BTreeMap<String, serde_json::Value>,
    pub ignored_metadata_keys: Vec<String>,
}

type DictEntries = Vec<(AstValue, AstValue)>;

struct TupleNode {
    items: Vec<AstValue>,
    depth: usize,
}

struct ListNode {
    items: Vec<AstValue>,
    depth: usize,
}

struct DictNode {
    entries: DictEntries,
    depth: usize,
}

#[derive(Clone)]
enum AstValue {
    None,
    Bool(bool),
    Int(i128),
    Float(f64),
    Str(String),
    Bytes,
    List(Rc<RefCell<ListNode>>),
    Tuple(Rc<TupleNode>),
    Dict(Rc<RefCell<DictNode>>),
    Global { module: String, name: String },
    Storage(StorageDescriptor),
    Tensor(TensorDescriptor),
    IgnoredMetadata(String),
}

impl AstValue {
    fn kind_name(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Bool(_) => "bool",
            Self::Int(_) => "int",
            Self::Float(_) => "float",
            Self::Str(_) => "str",
            Self::Bytes => "bytes",
            Self::List(_) => "list",
            Self::Tuple(_) => "tuple",
            Self::Dict(_) => "dict",
            Self::Global { .. } => "global",
            Self::Storage(_) => "storage",
            Self::Tensor(_) => "tensor",
            Self::IgnoredMetadata(_) => "ignored_metadata",
        }
    }

    fn depth(&self) -> usize {
        match self {
            Self::List(l) => l.borrow().depth,
            Self::Tuple(t) => t.depth,
            Self::Dict(d) => d.borrow().depth,
            _ => 0,
        }
    }

    fn container_ref(&self) -> Option<(usize, ContainerRef)> {
        match self {
            Self::Tuple(rc) => Some((Rc::as_ptr(rc) as usize, ContainerRef::Tuple(Rc::clone(rc)))),
            Self::List(rc) => Some((Rc::as_ptr(rc) as usize, ContainerRef::List(Rc::clone(rc)))),
            Self::Dict(rc) => Some((Rc::as_ptr(rc) as usize, ContainerRef::Dict(Rc::clone(rc)))),
            _ => None,
        }
    }
}

impl std::fmt::Debug for AstValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.kind_name())
    }
}

fn drain_ast_iteratively(values: impl IntoIterator<Item = AstValue>) {
    let mut stack: Vec<AstValue> = values.into_iter().collect();
    while let Some(val) = stack.pop() {
        match val {
            AstValue::Tuple(rc) => {
                if let Ok(node) = Rc::try_unwrap(rc) {
                    stack.extend(node.items);
                }
            }
            AstValue::List(rc) => {
                if let Ok(cell) = Rc::try_unwrap(rc) {
                    stack.extend(cell.into_inner().items);
                }
            }
            AstValue::Dict(rc) => {
                if let Ok(cell) = Rc::try_unwrap(rc) {
                    for (k, v) in cell.into_inner().entries {
                        stack.push(k);
                        stack.push(v);
                    }
                }
            }
            _ => {}
        }
    }
}

enum ContainerRef {
    Tuple(Rc<TupleNode>),
    List(Rc<RefCell<ListNode>>),
    Dict(Rc<RefCell<DictNode>>),
}

fn charge_nodes(used: &mut usize, add: usize, limit: usize) -> MlxResult<()> {
    let next = used
        .checked_add(add)
        .ok_or_else(|| MlxError::PickleSecurity("pickle AST node budget overflow".into()))?;
    if next > limit {
        return Err(MlxError::PickleSecurity(format!(
            "pickle AST node count exceeded limit {limit}"
        )));
    }
    *used = next;
    Ok(())
}

fn make_tuple(
    items: Vec<AstValue>,
    max_depth: usize,
    ast_nodes: &mut usize,
    max_ast_nodes: usize,
) -> MlxResult<AstValue> {
    let child_depth = items.iter().map(AstValue::depth).max().unwrap_or(0);
    let depth = child_depth.saturating_add(1);
    if depth > max_depth {
        return Err(MlxError::PickleSecurity(format!(
            "pickle AST nesting depth exceeded limit {max_depth}"
        )));
    }
    charge_nodes(ast_nodes, items.len().max(1), max_ast_nodes)?;
    Ok(AstValue::Tuple(Rc::new(TupleNode { items, depth })))
}

fn make_list(
    items: Vec<AstValue>,
    max_depth: usize,
    ast_nodes: &mut usize,
    max_ast_nodes: usize,
) -> MlxResult<AstValue> {
    let child_depth = items.iter().map(AstValue::depth).max().unwrap_or(0);
    let depth = child_depth.saturating_add(1);
    if depth > max_depth {
        return Err(MlxError::PickleSecurity(format!(
            "pickle AST nesting depth exceeded limit {max_depth}"
        )));
    }
    charge_nodes(ast_nodes, items.len().max(1), max_ast_nodes)?;
    Ok(AstValue::List(Rc::new(RefCell::new(ListNode {
        items,
        depth,
    }))))
}

fn make_dict(
    entries: DictEntries,
    max_depth: usize,
    ast_nodes: &mut usize,
    max_ast_nodes: usize,
) -> MlxResult<AstValue> {
    let child_depth = entries
        .iter()
        .map(|(k, v)| k.depth().max(v.depth()))
        .max()
        .unwrap_or(0);
    let depth = child_depth.saturating_add(1);
    if depth > max_depth {
        return Err(MlxError::PickleSecurity(format!(
            "pickle AST nesting depth exceeded limit {max_depth}"
        )));
    }
    charge_nodes(ast_nodes, entries.len().max(1), max_ast_nodes)?;
    Ok(AstValue::Dict(Rc::new(RefCell::new(DictNode {
        entries,
        depth,
    }))))
}

fn validate_container_insert(
    target_ptr: usize,
    val: &AstValue,
    max_depth: usize,
    max_visit: usize,
) -> MlxResult<usize> {
    let Some((root_id, root_ref)) = val.container_ref() else {
        return Ok(0);
    };
    let val_depth = val.depth();
    if val_depth.saturating_add(1) > max_depth {
        return Err(MlxError::PickleSecurity(format!(
            "pickle AST nesting depth exceeded limit {max_depth}"
        )));
    }
    let mut visited = HashSet::new();
    let mut stack = vec![(root_id, root_ref)];
    while let Some((id, node)) = stack.pop() {
        if id == target_ptr {
            return Err(MlxError::PickleSecurity(
                "cyclic container mutation in pickle stream".into(),
            ));
        }
        if !visited.insert(id) {
            continue;
        }
        if visited.len() > max_visit {
            return Err(MlxError::PickleSecurity(format!(
                "pickle AST cycle check exceeded limit {max_visit}"
            )));
        }
        match node {
            ContainerRef::Tuple(t) => {
                for item in &t.items {
                    if let Some(c) = item.container_ref() {
                        stack.push(c);
                    }
                }
            }
            ContainerRef::List(l) => {
                for item in &l.borrow().items {
                    if let Some(c) = item.container_ref() {
                        stack.push(c);
                    }
                }
            }
            ContainerRef::Dict(d) => {
                for (k, v) in &d.borrow().entries {
                    if let Some(c) = k.container_ref() {
                        stack.push(c);
                    }
                    if let Some(c) = v.container_ref() {
                        stack.push(c);
                    }
                }
            }
        }
    }
    Ok(val_depth)
}

fn verify_ast_depth(root: &AstValue, max_depth: usize, max_visit: usize) -> MlxResult<()> {
    let Some((root_id, root_ref)) = root.container_ref() else {
        return Ok(());
    };
    let mut heights: HashMap<usize, usize> = HashMap::new();
    let mut on_stack: HashSet<usize> = HashSet::new();
    let mut work: Vec<(usize, ContainerRef, bool)> = vec![(root_id, root_ref, false)];
    let mut visits = 0usize;
    while let Some((id, node, done)) = work.pop() {
        if done {
            on_stack.remove(&id);
            let max_child = match node {
                ContainerRef::Tuple(t) => t
                    .items
                    .iter()
                    .filter_map(|v| v.container_ref().and_then(|(cid, _)| heights.get(&cid).copied()))
                    .max()
                    .unwrap_or(0),
                ContainerRef::List(l) => l
                    .borrow()
                    .items
                    .iter()
                    .filter_map(|v| v.container_ref().and_then(|(cid, _)| heights.get(&cid).copied()))
                    .max()
                    .unwrap_or(0),
                ContainerRef::Dict(d) => d
                    .borrow()
                    .entries
                    .iter()
                    .map(|(k, v)| {
                        let kh = k.container_ref().and_then(|(cid, _)| heights.get(&cid).copied()).unwrap_or(0);
                        let vh = v.container_ref().and_then(|(cid, _)| heights.get(&cid).copied()).unwrap_or(0);
                        kh.max(vh)
                    })
                    .max()
                    .unwrap_or(0),
            };
            let h = max_child.saturating_add(1);
            if h > max_depth {
                return Err(MlxError::PickleSecurity(format!(
                    "pickle AST nesting depth exceeded limit {max_depth}"
                )));
            }
            heights.insert(id, h);
        } else {
            if heights.contains_key(&id) {
                continue;
            }
            if !on_stack.insert(id) {
                return Err(MlxError::PickleSecurity(
                    "cyclic container graph in pickle stream".into(),
                ));
            }
            visits = visits.saturating_add(1);
            if visits > max_visit {
                return Err(MlxError::PickleSecurity(format!(
                    "pickle AST traversal exceeded limit {max_visit}"
                )));
            }
            let children = match &node {
                ContainerRef::Tuple(t) => t.items.iter().filter_map(AstValue::container_ref).collect::<Vec<_>>(),
                ContainerRef::List(l) => l.borrow().items.iter().filter_map(AstValue::container_ref).collect::<Vec<_>>(),
                ContainerRef::Dict(d) => d
                    .borrow()
                    .entries
                    .iter()
                    .flat_map(|(k, v)| [k.container_ref(), v.container_ref()])
                    .flatten()
                    .collect::<Vec<_>>(),
            };
            work.push((id, node, true));
            for (cid, cref) in children {
                work.push((cid, cref, false));
            }
        }
    }
    Ok(())
}

fn is_forbidden_global(module: &str, name: &str) -> bool {
    let root_mod = module.split('.').next().unwrap_or(module);
    let bad_mod = matches!(
        root_mod,
        "os" | "posix"
            | "nt"
            | "sys"
            | "subprocess"
            | "builtins"
            | "__builtin__"
            | "operator"
            | "importlib"
            | "shutil"
            | "socket"
            | "ctypes"
            | "marshal"
            | "pickle"
            | "_pickle"
            | "codecs"
            | "runpy"
            | "webbrowser"
            | "urllib"
            | "http"
            | "pathlib"
            | "tempfile"
            | "glob"
            | "io"
            | "types"
            | "gc"
            | "inspect"
            | "signal"
            | "threading"
            | "multiprocessing"
            | "asyncio"
            | "eval"
            | "exec"
            | "compile"
    );
    let bad_name = matches!(
        name,
        "eval"
            | "exec"
            | "compile"
            | "__import__"
            | "system"
            | "popen"
            | "Popen"
            | "check_output"
            | "check_call"
            | "run"
            | "getattr"
            | "setattr"
            | "delattr"
            | "globals"
            | "locals"
            | "open"
            | "load"
            | "loads"
    );
    bad_mod || bad_name
}

fn storage_dtype_for(module: &str, name: &str) -> Option<DType> {
    if module != "torch" {
        return None;
    }
    match name {
        "FloatStorage" => Some(DType::Float32),
        "HalfStorage" => Some(DType::Float16),
        "BFloat16Storage" => Some(DType::BFloat16),
        "DoubleStorage" => Some(DType::Float64),
        "LongStorage" => Some(DType::Int64),
        "IntStorage" => Some(DType::Int32),
        "ShortStorage" => Some(DType::Int16),
        "CharStorage" => Some(DType::Int8),
        "ByteStorage" => Some(DType::Uint8),
        "BoolStorage" => Some(DType::Bool),
        _ => None,
    }
}

fn validate_storage_key(key: &str) -> MlxResult<()> {
    if key.is_empty()
        || key.contains('/')
        || key.contains('\\')
        || key.contains('\0')
        || key == "."
        || key == ".."
    {
        return Err(MlxError::PickleSecurity(format!(
            "invalid storage key in checkpoint: {key:?}"
        )));
    }
    Ok(())
}

fn as_non_negative_usize(val: &AstValue, label: &str) -> MlxResult<usize> {
    match val {
        AstValue::Int(v) if *v >= 0 => usize::try_from(*v).map_err(|_| {
            MlxError::PickleSecurity(format!("{label} overflows usize: {v}"))
        }),
        other => Err(MlxError::PickleSecurity(format!(
            "expected non-negative integer for {label}, got {}",
            other.kind_name()
        ))),
    }
}

fn as_usize_vec(val: &AstValue, label: &str) -> MlxResult<Vec<usize>> {
    match val {
        AstValue::Tuple(node) => node
            .items
            .iter()
            .map(|item| as_non_negative_usize(item, label))
            .collect(),
        AstValue::List(node) => node
            .borrow()
            .items
            .iter()
            .map(|item| as_non_negative_usize(item, label))
            .collect(),
        other => Err(MlxError::PickleSecurity(format!(
            "expected tuple/list of ints for {label}, got {}",
            other.kind_name()
        ))),
    }
}

fn decode_persid_storage(val: AstValue) -> MlxResult<StorageDescriptor> {
    let node = match val {
        AstValue::Tuple(node) => node,
        other => {
            return Err(MlxError::PickleSecurity(format!(
                "expected storage tuple in BINPERSID, got {}",
                other.kind_name()
            )));
        }
    };
    let items = &node.items;
    if items.len() < 5 {
        return Err(MlxError::PickleSecurity(format!(
            "storage tuple too short: len={}",
            items.len()
        )));
    }
    match &items[0] {
        AstValue::Str(tag) if tag == "storage" => {}
        other => {
            return Err(MlxError::PickleSecurity(format!(
                "unsupported BINPERSID tag: {}",
                other.kind_name()
            )));
        }
    }
    let dtype = match &items[1] {
        AstValue::Global { module, name } => storage_dtype_for(module, name).ok_or_else(|| {
            MlxError::PickleSecurity(format!("unsupported storage type: {module}.{name}"))
        })?,
        other => {
            return Err(MlxError::PickleSecurity(format!(
                "storage type must be allowlisted torch storage global, got {}",
                other.kind_name()
            )));
        }
    };
    let key = match &items[2] {
        AstValue::Str(k) => {
            validate_storage_key(k)?;
            k.clone()
        }
        other => {
            return Err(MlxError::PickleSecurity(format!(
                "storage key must be string, got {}",
                other.kind_name()
            )));
        }
    };
    let device = match &items[3] {
        AstValue::Str(d) => d.clone(),
        other => {
            return Err(MlxError::PickleSecurity(format!(
                "storage device must be string, got {}",
                other.kind_name()
            )));
        }
    };
    let numel = as_non_negative_usize(&items[4], "storage.numel")?;
    Ok(StorageDescriptor {
        dtype,
        key,
        device,
        numel,
    })
}

fn decode_rebuild_tensor(args: &[AstValue], v2: bool) -> MlxResult<TensorDescriptor> {
    let min_args = if v2 { 5 } else { 4 };
    if args.len() < min_args {
        return Err(MlxError::PickleSecurity(format!(
            "_rebuild_tensor expected at least {min_args} args, got {}",
            args.len()
        )));
    }
    let storage = match &args[0] {
        AstValue::Storage(s) => s.clone(),
        other => {
            return Err(MlxError::PickleSecurity(format!(
                "tensor storage arg must be Storage descriptor, got {}",
                other.kind_name()
            )));
        }
    };
    let storage_offset = as_non_negative_usize(&args[1], "storage_offset")?;
    let shape = as_usize_vec(&args[2], "shape")?;
    let strides = as_usize_vec(&args[3], "strides")?;
    if shape.len() != strides.len() {
        return Err(MlxError::PickleSecurity(format!(
            "tensor shape rank ({}) != stride rank ({})",
            shape.len(),
            strides.len()
        )));
    }
    let requires_grad = if v2 {
        match &args[4] {
            AstValue::Bool(b) => *b,
            other => {
                return Err(MlxError::PickleSecurity(format!(
                    "requires_grad must be bool, got {}",
                    other.kind_name()
                )));
            }
        }
    } else {
        false
    };
    Ok(TensorDescriptor {
        storage,
        storage_offset,
        shape,
        strides,
        requires_grad,
    })
}

fn reduce_ast(
    callable: AstValue,
    args: AstValue,
    limits: &CheckpointLimits,
    ast_nodes: &mut usize,
    max_ast_nodes: usize,
) -> MlxResult<AstValue> {
    let (module, name) = match callable {
        AstValue::Global { module, name } => (module, name),
        AstValue::IgnoredMetadata(desc) => {
            return Ok(AstValue::IgnoredMetadata(desc));
        }
        other => {
            return Err(MlxError::PickleSecurity(format!(
                "REDUCE on non-global callable disallowed: {}",
                other.kind_name()
            )));
        }
    };

    if module == "collections" && name == "OrderedDict" {
        let arg_node = match args {
            AstValue::Tuple(t) => t,
            other => {
                return Err(MlxError::PickleSecurity(format!(
                    "OrderedDict args must be tuple, got {}",
                    other.kind_name()
                )));
            }
        };
        let mut entries = Vec::new();
        if let Some(first) = arg_node.items.first() {
            match first {
                AstValue::List(list) => {
                    for pair in &list.borrow().items {
                        if let AstValue::Tuple(kv) = pair {
                            if kv.items.len() == 2 {
                                entries.push((kv.items[0].clone(), kv.items[1].clone()));
                            }
                        }
                    }
                }
                AstValue::Tuple(pairs) => {
                    for pair in &pairs.items {
                        if let AstValue::Tuple(kv) = pair {
                            if kv.items.len() == 2 {
                                entries.push((kv.items[0].clone(), kv.items[1].clone()));
                            }
                        }
                    }
                }
                other => {
                    return Err(MlxError::PickleSecurity(format!(
                        "OrderedDict init must be list/tuple of pairs, got {}",
                        other.kind_name()
                    )));
                }
            }
        }
        return make_dict(entries, limits.max_recursion_depth, ast_nodes, max_ast_nodes);
    }

    if module == "torch._utils" && (name == "_rebuild_tensor_v2" || name == "_rebuild_tensor") {
        let arg_node = match args {
            AstValue::Tuple(t) => t,
            other => {
                return Err(MlxError::PickleSecurity(format!(
                    "{name} args must be tuple, got {}",
                    other.kind_name()
                )));
            }
        };
        return Ok(AstValue::Tensor(decode_rebuild_tensor(
            &arg_node.items,
            name == "_rebuild_tensor_v2",
        )?));
    }

    // Any other global is never executed and tagged opaque; inside `state_dict` it is strictly rejected.
    Ok(AstValue::IgnoredMetadata(format!("{module}.{name}")))
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn read_u8(&mut self) -> MlxResult<u8> {
        let b = *self
            .data
            .get(self.pos)
            .ok_or_else(|| MlxError::PickleSecurity("unexpected EOF in pickle stream".into()))?;
        self.pos += 1;
        Ok(b)
    }

    fn read_exact(&mut self, n: usize) -> MlxResult<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| MlxError::PickleSecurity("pickle length overflow".into()))?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| MlxError::PickleSecurity("unexpected EOF in pickle stream".into()))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_line(&mut self) -> MlxResult<String> {
        let rest = &self.data[self.pos..];
        let nl = rest
            .iter()
            .position(|&b| b == b'\n')
            .ok_or_else(|| MlxError::PickleSecurity("unterminated line in pickle stream".into()))?;
        let line = std::str::from_utf8(&rest[..nl])
            .map_err(|_| MlxError::PickleSecurity("invalid UTF-8 line in pickle stream".into()))?;
        self.pos += nl + 1;
        Ok(line.to_string())
    }

    fn read_u16_le(&mut self) -> MlxResult<u16> {
        let b = self.read_exact(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32_le(&mut self) -> MlxResult<u32> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32_le(&mut self) -> MlxResult<i32> {
        let b = self.read_exact(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64_le(&mut self) -> MlxResult<u64> {
        let b = self.read_exact(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f64_be(&mut self) -> MlxResult<f64> {
        let b = self.read_exact(8)?;
        Ok(f64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
}

fn decode_signed_le_bytes(bytes: &[u8]) -> MlxResult<i128> {
    if bytes.is_empty() {
        return Ok(0);
    }
    if bytes.len() > 16 {
        return Err(MlxError::PickleSecurity(format!(
            "LONG integer exceeds 128 bits: {} bytes",
            bytes.len()
        )));
    }
    let sign = if bytes[bytes.len() - 1] & 0x80 != 0 {
        0xFFu8
    } else {
        0x00u8
    };
    let mut buf = [sign; 16];
    buf[..bytes.len()].copy_from_slice(bytes);
    Ok(i128::from_le_bytes(buf))
}

fn push_stack(stack: &mut Vec<AstValue>, val: AstValue, limit: usize) -> MlxResult<()> {
    if stack.len() >= limit {
        return Err(MlxError::PickleSecurity(format!(
            "pickle stack depth exceeded limit {limit}"
        )));
    }
    stack.push(val);
    Ok(())
}

fn pop_stack(stack: &mut Vec<AstValue>) -> MlxResult<AstValue> {
    stack
        .pop()
        .ok_or_else(|| MlxError::PickleSecurity("pickle stack underflow".into()))
}

fn pop_mark(stack: &mut Vec<AstValue>, marks: &mut Vec<usize>) -> MlxResult<Vec<AstValue>> {
    let idx = marks
        .pop()
        .ok_or_else(|| MlxError::PickleSecurity("pickle MARK stack underflow".into()))?;
    if idx > stack.len() {
        return Err(MlxError::PickleSecurity("invalid pickle MARK index".into()));
    }
    Ok(stack.split_off(idx))
}

fn put_memo(memo: &mut HashMap<u32, AstValue>, key: u32, val: AstValue, limit: usize) -> MlxResult<()> {
    if !memo.contains_key(&key) && memo.len() >= limit {
        return Err(MlxError::PickleSecurity(format!(
            "pickle memo size exceeded limit {limit}"
        )));
    }
    memo.insert(key, val);
    Ok(())
}

fn get_memo(memo: &HashMap<u32, AstValue>, key: u32) -> MlxResult<AstValue> {
    memo.get(&key)
        .cloned()
        .ok_or_else(|| MlxError::PickleSecurity(format!("unknown pickle memo key: {key}")))
}

fn read_global(module: String, name: String) -> MlxResult<AstValue> {
    if is_forbidden_global(&module, &name) {
        return Err(MlxError::PickleSecurity(format!(
            "disallowed pickle global: {module}.{name}"
        )));
    }
    Ok(AstValue::Global { module, name })
}

fn ast_to_json(
    val: &AstValue,
    depth: usize,
    max_depth: usize,
    remaining_nodes: &mut usize,
) -> Option<serde_json::Value> {
    if depth > max_depth || *remaining_nodes == 0 {
        return None;
    }
    *remaining_nodes -= 1;
    match val {
        AstValue::None => Some(serde_json::Value::Null),
        AstValue::Bool(b) => Some(serde_json::Value::Bool(*b)),
        AstValue::Int(i) => {
            i64::try_from(*i).ok().map(|n| serde_json::Value::Number(n.into()))
        }
        AstValue::Float(f) => serde_json::Number::from_f64(*f).map(serde_json::Value::Number),
        AstValue::Str(s) => Some(serde_json::Value::String(s.clone())),
        AstValue::List(node) => Some(serde_json::Value::Array(
            node.borrow()
                .items
                .iter()
                .filter_map(|v| ast_to_json(v, depth + 1, max_depth, remaining_nodes))
                .collect(),
        )),
        AstValue::Tuple(node) => Some(serde_json::Value::Array(
            node.items
                .iter()
                .filter_map(|v| ast_to_json(v, depth + 1, max_depth, remaining_nodes))
                .collect(),
        )),
        AstValue::Dict(node) => {
            let mut map = serde_json::Map::new();
            for (k, v) in &node.borrow().entries {
                if let AstValue::Str(ks) = k {
                    if let Some(jv) = ast_to_json(v, depth + 1, max_depth, remaining_nodes) {
                        map.insert(ks.clone(), jv);
                    }
                }
            }
            Some(serde_json::Value::Object(map))
        }
        AstValue::Bytes | AstValue::Global { .. } | AstValue::Storage(_) | AstValue::Tensor(_) | AstValue::IgnoredMetadata(_) => None,
    }
}

fn extract_state_dict(
    entries: &DictEntries,
    limits: &CheckpointLimits,
) -> MlxResult<BTreeMap<String, TensorDescriptor>> {
    let mut tensors = BTreeMap::new();
    for (k, v) in entries {
        let key = match k {
            AstValue::Str(s) => s.clone(),
            other => {
                return Err(MlxError::PickleSecurity(format!(
                    "state_dict key must be string, got {}",
                    other.kind_name()
                )));
            }
        };
        match v {
            AstValue::Tensor(desc) => {
                // Validate element count overflow and limit eagerly.
                let numel = desc.shape.iter().try_fold(1usize, |acc, &d| {
                    acc.checked_mul(d).ok_or_else(|| {
                        MlxError::PickleSecurity(format!(
                            "tensor {key:?} shape overflows usize: {:?}",
                            desc.shape
                        ))
                    })
                })?;
                if numel > limits.max_tensor_elements {
                    return Err(MlxError::PickleSecurity(format!(
                        "tensor {key:?} element count ({numel}) exceeds limit ({})",
                        limits.max_tensor_elements
                    )));
                }
                if tensors.insert(key.clone(), desc.clone()).is_some() {
                    return Err(MlxError::PickleSecurity(format!(
                        "duplicate tensor key in state_dict: {key:?}"
                    )));
                }
            }
            other => {
                return Err(MlxError::PickleSecurity(format!(
                    "disallowed non-tensor value for state_dict[{key:?}]: {}",
                    other.kind_name()
                )));
            }
        }
    }
    Ok(tensors)
}

/// Passively parses a PyTorch `data.pkl` byte stream into validated tensor descriptors
/// and harmless primitive `hyper_parameters` without executing any pickle callable.
pub fn parse_pickle_ast(bytes: &[u8], limits: &CheckpointLimits) -> MlxResult<ParsedCheckpointPickle> {
    if (bytes.len() as u64) > limits.max_pickle_bytes {
        return Err(MlxError::PickleSecurity(format!(
            "pickle stream size ({}) exceeds limit ({})",
            bytes.len(),
            limits.max_pickle_bytes
        )));
    }

    let mut r = Reader { data: bytes, pos: 0 };
    let mut stack: Vec<AstValue> = Vec::new();
    let mut marks: Vec<usize> = Vec::new();
    let mut memo: HashMap<u32, AstValue> = HashMap::new();
    let mut ops = 0usize;
    let mut ast_nodes = 0usize;
    let max_ast_nodes = limits.max_stack_depth.saturating_mul(4);
    let mut root_slot: Option<AstValue> = None;

    let parse_res: MlxResult<ParsedCheckpointPickle> = (|| {
    let root = loop {
        ops += 1;
        if ops > limits.max_pickle_ops {
            return Err(MlxError::PickleSecurity(format!(
                "pickle opcode count exceeded limit {}",
                limits.max_pickle_ops
            )));
        }
        let op = r.read_u8()?;
        match op {
            0x80 => {
                // PROTO
                let ver = r.read_u8()?;
                if !(2..=5).contains(&ver) {
                    return Err(MlxError::PickleSecurity(format!(
                        "unsupported pickle protocol version: {ver}"
                    )));
                }
            }
            0x95 => {
                // FRAME (validate frame fits in buffer)
                let frame_len = r.read_u64_le()?;
                let remaining = (r.data.len() - r.pos) as u64;
                if frame_len > remaining {
                    return Err(MlxError::PickleSecurity(
                        "pickle FRAME length exceeds remaining buffer".into(),
                    ));
                }
            }
            b'N' => push_stack(&mut stack, AstValue::None, limits.max_stack_depth)?,
            0x88 => push_stack(&mut stack, AstValue::Bool(true), limits.max_stack_depth)?,
            0x89 => push_stack(&mut stack, AstValue::Bool(false), limits.max_stack_depth)?,
            b'K' => {
                let v = r.read_u8()? as i128;
                push_stack(&mut stack, AstValue::Int(v), limits.max_stack_depth)?;
            }
            b'M' => {
                let v = r.read_u16_le()? as i128;
                push_stack(&mut stack, AstValue::Int(v), limits.max_stack_depth)?;
            }
            b'J' => {
                let v = r.read_i32_le()? as i128;
                push_stack(&mut stack, AstValue::Int(v), limits.max_stack_depth)?;
            }
            0x8a => {
                // LONG1
                let len = r.read_u8()? as usize;
                let data = r.read_exact(len)?;
                push_stack(
                    &mut stack,
                    AstValue::Int(decode_signed_le_bytes(data)?),
                    limits.max_stack_depth,
                )?;
            }
            0x8b => {
                // LONG4
                let len = r.read_u32_le()? as usize;
                let data = r.read_exact(len)?;
                push_stack(
                    &mut stack,
                    AstValue::Int(decode_signed_le_bytes(data)?),
                    limits.max_stack_depth,
                )?;
            }
            b'I' => {
                let line = r.read_line()?;
                let v = if line == "01" {
                    AstValue::Bool(true)
                } else if line == "00" {
                    AstValue::Bool(false)
                } else {
                    AstValue::Int(line.parse::<i128>().map_err(|_| {
                        MlxError::PickleSecurity(format!("invalid INT literal: {line:?}"))
                    })?)
                };
                push_stack(&mut stack, v, limits.max_stack_depth)?;
            }
            b'G' => {
                let v = r.read_f64_be()?;
                push_stack(&mut stack, AstValue::Float(v), limits.max_stack_depth)?;
            }
            0x8c => {
                // SHORT_BINUNICODE
                let len = r.read_u8()? as usize;
                let raw = r.read_exact(len)?;
                let s = std::str::from_utf8(raw)
                    .map_err(|_| MlxError::PickleSecurity("invalid UTF-8 BINUNICODE".into()))?;
                push_stack(&mut stack, AstValue::Str(s.to_string()), limits.max_stack_depth)?;
            }
            b'X' => {
                // BINUNICODE
                let len = r.read_u32_le()? as usize;
                let raw = r.read_exact(len)?;
                let s = std::str::from_utf8(raw)
                    .map_err(|_| MlxError::PickleSecurity("invalid UTF-8 BINUNICODE".into()))?;
                push_stack(&mut stack, AstValue::Str(s.to_string()), limits.max_stack_depth)?;
            }
            0x8d => {
                // BINUNICODE8
                let len = usize::try_from(r.read_u64_le()?)
                    .map_err(|_| MlxError::PickleSecurity("BINUNICODE8 length overflow".into()))?;
                let raw = r.read_exact(len)?;
                let s = std::str::from_utf8(raw)
                    .map_err(|_| MlxError::PickleSecurity("invalid UTF-8 BINUNICODE8".into()))?;
                push_stack(&mut stack, AstValue::Str(s.to_string()), limits.max_stack_depth)?;
            }
            b'C' => {
                // SHORT_BINBYTES
                let len = r.read_u8()? as usize;
                let _ = r.read_exact(len)?;
                push_stack(&mut stack, AstValue::Bytes, limits.max_stack_depth)?;
            }
            b'B' => {
                // BINBYTES
                let len = r.read_u32_le()? as usize;
                let _ = r.read_exact(len)?;
                push_stack(&mut stack, AstValue::Bytes, limits.max_stack_depth)?;
            }
            0x8e => {
                // BINBYTES8
                let len = usize::try_from(r.read_u64_le()?)
                    .map_err(|_| MlxError::PickleSecurity("BINBYTES8 length overflow".into()))?;
                let _ = r.read_exact(len)?;
                push_stack(&mut stack, AstValue::Bytes, limits.max_stack_depth)?;
            }
            b'(' => {
                if marks.len() >= limits.max_recursion_depth {
                    return Err(MlxError::PickleSecurity(format!(
                        "pickle recursion depth exceeded limit {}",
                        limits.max_recursion_depth
                    )));
                }
                marks.push(stack.len());
            }
            b')' => {
                let t = make_tuple(
                    Vec::new(),
                    limits.max_recursion_depth,
                    &mut ast_nodes,
                    max_ast_nodes,
                )?;
                push_stack(&mut stack, t, limits.max_stack_depth)?;
            }
            0x85 => {
                // TUPLE1
                let a = pop_stack(&mut stack)?;
                let t = make_tuple(
                    vec![a],
                    limits.max_recursion_depth,
                    &mut ast_nodes,
                    max_ast_nodes,
                )?;
                push_stack(&mut stack, t, limits.max_stack_depth)?;
            }
            0x86 => {
                // TUPLE2
                let b = pop_stack(&mut stack)?;
                let a = pop_stack(&mut stack)?;
                let t = make_tuple(
                    vec![a, b],
                    limits.max_recursion_depth,
                    &mut ast_nodes,
                    max_ast_nodes,
                )?;
                push_stack(&mut stack, t, limits.max_stack_depth)?;
            }
            0x87 => {
                // TUPLE3
                let c = pop_stack(&mut stack)?;
                let b = pop_stack(&mut stack)?;
                let a = pop_stack(&mut stack)?;
                let t = make_tuple(
                    vec![a, b, c],
                    limits.max_recursion_depth,
                    &mut ast_nodes,
                    max_ast_nodes,
                )?;
                push_stack(&mut stack, t, limits.max_stack_depth)?;
            }
            b't' => {
                let items = pop_mark(&mut stack, &mut marks)?;
                let t = make_tuple(
                    items,
                    limits.max_recursion_depth,
                    &mut ast_nodes,
                    max_ast_nodes,
                )?;
                push_stack(&mut stack, t, limits.max_stack_depth)?;
            }
            b']' => {
                let l = make_list(
                    Vec::new(),
                    limits.max_recursion_depth,
                    &mut ast_nodes,
                    max_ast_nodes,
                )?;
                push_stack(&mut stack, l, limits.max_stack_depth)?;
            }
            b'l' => {
                let items = pop_mark(&mut stack, &mut marks)?;
                let l = make_list(
                    items,
                    limits.max_recursion_depth,
                    &mut ast_nodes,
                    max_ast_nodes,
                )?;
                push_stack(&mut stack, l, limits.max_stack_depth)?;
            }
            b'a' => {
                let item = pop_stack(&mut stack)?;
                let list = stack
                    .last()
                    .ok_or_else(|| MlxError::PickleSecurity("APPEND on empty stack".into()))?;
                match list {
                    AstValue::List(l) => {
                        let ptr = Rc::as_ptr(l) as usize;
                        let item_depth = validate_container_insert(
                            ptr,
                            &item,
                            limits.max_recursion_depth,
                            max_ast_nodes,
                        )?;
                        charge_nodes(&mut ast_nodes, 1, max_ast_nodes)?;
                        let mut guard = l.borrow_mut();
                        guard.depth = guard.depth.max(item_depth.saturating_add(1));
                        guard.items.push(item);
                    }
                    AstValue::IgnoredMetadata(_) => {}
                    _ => return Err(MlxError::PickleSecurity("APPEND target is not a list".into())),
                }
            }
            b'e' => {
                let items = pop_mark(&mut stack, &mut marks)?;
                let list = stack
                    .last()
                    .ok_or_else(|| MlxError::PickleSecurity("APPENDS on empty stack".into()))?;
                match list {
                    AstValue::List(l) => {
                        let ptr = Rc::as_ptr(l) as usize;
                        let mut max_item_depth = 0usize;
                        for item in &items {
                            let d = validate_container_insert(
                                ptr,
                                item,
                                limits.max_recursion_depth,
                                max_ast_nodes,
                            )?;
                            max_item_depth = max_item_depth.max(d);
                        }
                        charge_nodes(&mut ast_nodes, items.len(), max_ast_nodes)?;
                        let mut guard = l.borrow_mut();
                        guard.depth = guard.depth.max(max_item_depth.saturating_add(1));
                        guard.items.extend(items);
                    }
                    AstValue::IgnoredMetadata(_) => {}
                    _ => return Err(MlxError::PickleSecurity("APPENDS target is not a list".into())),
                }
            }
            b'}' => {
                let d = make_dict(
                    Vec::new(),
                    limits.max_recursion_depth,
                    &mut ast_nodes,
                    max_ast_nodes,
                )?;
                push_stack(&mut stack, d, limits.max_stack_depth)?;
            }
            b'd' => {
                let items = pop_mark(&mut stack, &mut marks)?;
                if items.len() % 2 != 0 {
                    return Err(MlxError::PickleSecurity("DICT has odd item count".into()));
                }
                let mut entries = Vec::with_capacity(items.len() / 2);
                let mut iter = items.into_iter();
                while let (Some(k), Some(v)) = (iter.next(), iter.next()) {
                    entries.push((k, v));
                }
                let d = make_dict(
                    entries,
                    limits.max_recursion_depth,
                    &mut ast_nodes,
                    max_ast_nodes,
                )?;
                push_stack(&mut stack, d, limits.max_stack_depth)?;
            }
            b's' => {
                let v = pop_stack(&mut stack)?;
                let k = pop_stack(&mut stack)?;
                let dict = stack
                    .last()
                    .ok_or_else(|| MlxError::PickleSecurity("SETITEM on empty stack".into()))?;
                match dict {
                    AstValue::Dict(d) => {
                        let ptr = Rc::as_ptr(d) as usize;
                        let kd = validate_container_insert(
                            ptr,
                            &k,
                            limits.max_recursion_depth,
                            max_ast_nodes,
                        )?;
                        let vd = validate_container_insert(
                            ptr,
                            &v,
                            limits.max_recursion_depth,
                            max_ast_nodes,
                        )?;
                        charge_nodes(&mut ast_nodes, 1, max_ast_nodes)?;
                        let mut guard = d.borrow_mut();
                        guard.depth = guard.depth.max(kd.max(vd).saturating_add(1));
                        guard.entries.push((k, v));
                    }
                    AstValue::IgnoredMetadata(_) => {}
                    _ => return Err(MlxError::PickleSecurity("SETITEM target is not a dict".into())),
                }
            }
            b'u' => {
                let items = pop_mark(&mut stack, &mut marks)?;
                if items.len() % 2 != 0 {
                    return Err(MlxError::PickleSecurity("SETITEMS has odd item count".into()));
                }
                let dict = stack
                    .last()
                    .ok_or_else(|| MlxError::PickleSecurity("SETITEMS on empty stack".into()))?;
                match dict {
                    AstValue::Dict(d) => {
                        let ptr = Rc::as_ptr(d) as usize;
                        let mut max_item_depth = 0usize;
                        for item in &items {
                            let id = validate_container_insert(
                                ptr,
                                item,
                                limits.max_recursion_depth,
                                max_ast_nodes,
                            )?;
                            max_item_depth = max_item_depth.max(id);
                        }
                        charge_nodes(&mut ast_nodes, items.len() / 2, max_ast_nodes)?;
                        let mut map = d.borrow_mut();
                        map.depth = map.depth.max(max_item_depth.saturating_add(1));
                        let mut iter = items.into_iter();
                        while let (Some(k), Some(v)) = (iter.next(), iter.next()) {
                            map.entries.push((k, v));
                        }
                    }
                    AstValue::IgnoredMetadata(_) => {}
                    _ => return Err(MlxError::PickleSecurity("SETITEMS target is not a dict".into())),
                }
            }
            b'q' => {
                let key = r.read_u8()? as u32;
                let top = stack
                    .last()
                    .cloned()
                    .ok_or_else(|| MlxError::PickleSecurity("BINPUT on empty stack".into()))?;
                put_memo(&mut memo, key, top, limits.max_memo_entries)?;
            }
            b'r' => {
                let key = r.read_u32_le()?;
                let top = stack
                    .last()
                    .cloned()
                    .ok_or_else(|| MlxError::PickleSecurity("LONG_BINPUT on empty stack".into()))?;
                put_memo(&mut memo, key, top, limits.max_memo_entries)?;
            }
            0x94 => {
                // MEMOIZE
                let key = u32::try_from(memo.len())
                    .map_err(|_| MlxError::PickleSecurity("memo key overflow".into()))?;
                let top = stack
                    .last()
                    .cloned()
                    .ok_or_else(|| MlxError::PickleSecurity("MEMOIZE on empty stack".into()))?;
                put_memo(&mut memo, key, top, limits.max_memo_entries)?;
            }
            b'h' => {
                let key = r.read_u8()? as u32;
                let val = get_memo(&memo, key)?;
                push_stack(&mut stack, val, limits.max_stack_depth)?;
            }
            b'j' => {
                let key = r.read_u32_le()?;
                let val = get_memo(&memo, key)?;
                push_stack(&mut stack, val, limits.max_stack_depth)?;
            }
            b'0' => {
                let _ = pop_stack(&mut stack)?;
            }
            b'1' => {
                let _ = pop_mark(&mut stack, &mut marks)?;
            }
            b'2' => {
                let top = stack
                    .last()
                    .cloned()
                    .ok_or_else(|| MlxError::PickleSecurity("DUP on empty stack".into()))?;
                push_stack(&mut stack, top, limits.max_stack_depth)?;
            }
            b'c' => {
                let module = r.read_line()?;
                let name = r.read_line()?;
                let val = read_global(module, name)?;
                push_stack(&mut stack, val, limits.max_stack_depth)?;
            }
            0x93 => {
                // STACK_GLOBAL
                let name = match pop_stack(&mut stack)? {
                    AstValue::Str(s) => s,
                    other => {
                        return Err(MlxError::PickleSecurity(format!(
                            "STACK_GLOBAL name must be str, got {}",
                            other.kind_name()
                        )));
                    }
                };
                let module = match pop_stack(&mut stack)? {
                    AstValue::Str(s) => s,
                    other => {
                        return Err(MlxError::PickleSecurity(format!(
                            "STACK_GLOBAL module must be str, got {}",
                            other.kind_name()
                        )));
                    }
                };
                let val = read_global(module, name)?;
                push_stack(&mut stack, val, limits.max_stack_depth)?;
            }
            b'Q' => {
                let val = pop_stack(&mut stack)?;
                let storage = decode_persid_storage(val)?;
                push_stack(&mut stack, AstValue::Storage(storage), limits.max_stack_depth)?;
            }
            b'R' => {
                let args = pop_stack(&mut stack)?;
                let callable = pop_stack(&mut stack)?;
                let out = reduce_ast(callable, args, limits, &mut ast_nodes, max_ast_nodes)?;
                push_stack(&mut stack, out, limits.max_stack_depth)?;
            }
            b'b' => {
                // BUILD: inertly discard state update for ignored objects/OrderedDict metadata,
                // keeping tensor descriptors untouched (backward hooks).
                let _state = pop_stack(&mut stack)?;
                let _obj = stack
                    .last()
                    .ok_or_else(|| MlxError::PickleSecurity("BUILD on empty stack".into()))?;
            }
            b'.' => {
                if !marks.is_empty() {
                    return Err(MlxError::PickleSecurity("unclosed MARK at STOP".into()));
                }
                break pop_stack(&mut stack)?;
            }
            other => {
                return Err(MlxError::PickleSecurity(format!(
                    "disallowed or unsupported pickle opcode: 0x{other:02x}"
                )));
            }
        }
    };

    root_slot = Some(root);
    let root_ref = root_slot.as_ref().expect("root just assigned");
    verify_ast_depth(root_ref, limits.max_recursion_depth, max_ast_nodes)?;

    let root_dict = match root_ref {
        AstValue::Dict(d) => d,
        other => {
            return Err(MlxError::PickleSecurity(format!(
                "checkpoint pickle root must be dict/OrderedDict, got {}",
                other.kind_name()
            )));
        }
    };

    let root_borrow = root_dict.borrow();
    let root_entries = &root_borrow.entries;
    let mut state_dict_entry = None;
    let mut hyper_parameters = BTreeMap::new();
    let mut ignored_metadata_keys = Vec::new();
    let mut all_tensors = !root_entries.is_empty();
    let mut json_budget = limits.max_stack_depth;

    for (k, v) in root_entries {
        if !matches!(v, AstValue::Tensor(_)) {
            all_tensors = false;
        }
        if let AstValue::Str(key) = k {
            if key == "state_dict" {
                state_dict_entry = Some(v.clone());
            } else if key == "hyper_parameters" {
                if let AstValue::Dict(hp) = v {
                    for (hk, hv) in &hp.borrow().entries {
                        if let AstValue::Str(hks) = hk {
                            if let Some(jv) =
                                ast_to_json(hv, 0, limits.max_recursion_depth, &mut json_budget)
                            {
                                hyper_parameters.insert(hks.clone(), jv);
                            }
                        }
                    }
                }
            } else {
                ignored_metadata_keys.push(key.clone());
            }
        }
    }

    let tensors = if let Some(sd_val) = state_dict_entry {
        match sd_val {
            AstValue::Dict(d) => extract_state_dict(&d.borrow().entries, limits)?,
            other => {
                return Err(MlxError::PickleSecurity(format!(
                    "state_dict must be dict/OrderedDict, got {}",
                    other.kind_name()
                )));
            }
        }
    } else if all_tensors {
        extract_state_dict(root_entries, limits)?
    } else {
        return Err(MlxError::Checkpoint(
            "checkpoint pickle has neither `state_dict` nor a flat tensor dict".into(),
        ));
    };

    Ok(ParsedCheckpointPickle {
        tensors,
        hyper_parameters,
        ignored_metadata_keys,
    })
    })();
    if let Some(root) = root_slot {
        drain_ast_iteratively([root]);
    }
    drain_ast_iteratively(stack);
    drain_ast_iteratively(memo.into_values());
    parse_res
}
