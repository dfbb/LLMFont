//! Safe `mlx-c 0.8.0` (MLX 0.33.0) FFI runtime, neural ops, autograd, AdamW, and Metal memory control.

mod array;
mod autograd;
mod checkpoint;
mod device;
mod dtype;
mod error;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod ffi;
mod memory;
mod ops;
mod optim;
mod pickle;
mod safetensors_io;
mod tensor_source;

pub use array::{async_eval_all, eval_all, Array};
pub use autograd::{value_and_grad, vjp};
pub use checkpoint::{ByteOrderPolicy, CheckpointArchive, TensorMeta};
pub use device::{
    metal_is_available, metal_is_nax_available, mlx_version, synchronize_default, Device,
    DeviceType, Stream,
};
pub use dtype::DType;
pub use error::{is_memory_pressure_error, MlxError, MlxResult};
pub use memory::{
    clear_cache, memory_stats, release_stage_and_clear, reset_peak_memory, set_cache_limit,
    set_memory_limit, set_wired_limit, MemoryBackoffConfig, MemoryPoolConfig,
    MemoryPressureController, MemoryStats,
};
pub use optim::{AdamW, AdamWConfig, AdamWParamSnapshot, AdamWStateSnapshot};
pub use pickle::{
    parse_pickle_ast, ByteOrder, CheckpointLimits, ParsedCheckpointPickle, StorageDescriptor,
    TensorDescriptor,
};
pub use safetensors_io::{
    compute_asset_fingerprint, compute_asset_hash, compute_file_fingerprint,
    verify_safetensors_asset_fast, write_safetensors_atomic, AssetFingerprint, CacheResult,
    CachedSafetensorsStatus, FileFingerprint, SafetensorsAsset, SafetensorsCache,
    SafetensorsTensorWrite, VerifiedSafetensorsAsset, VerifiedSafetensorsMetadata,
};
pub use tensor_source::{InMemoryTensorSource, OpenedTensorSource, TensorSource};
