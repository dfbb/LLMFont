use serde::{Deserialize, Serialize};

use crate::{is_memory_pressure_error, MlxError, MlxResult};

/// Snapshot of Metal/MLX allocator memory counters (in bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryStats {
    pub active_bytes: u64,
    pub cache_bytes: u64,
    pub peak_bytes: u64,
    pub limit_bytes: u64,
}

/// Optional Metal memory-pool ceilings applied between pipeline stages.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryPoolConfig {
    pub memory_limit_bytes: Option<u64>,
    pub cache_limit_bytes: Option<u64>,
    pub wired_limit_bytes: Option<u64>,
}

impl MemoryPoolConfig {
    /// Applies configured limits to the live MLX allocator.
    pub fn apply(&self) -> MlxResult<()> {
        if let Some(limit) = self.memory_limit_bytes {
            let _ = set_memory_limit(limit)?;
        }
        if let Some(limit) = self.cache_limit_bytes {
            let _ = set_cache_limit(limit)?;
        }
        if let Some(limit) = self.wired_limit_bytes {
            let _ = set_wired_limit(limit)?;
        }
        Ok(())
    }
}

/// Configuration for automatic OOM cache flush + batch-size backoff.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MemoryBackoffConfig {
    pub initial_batch_size: usize,
    pub min_batch_size: usize,
    pub backoff_factor: f32,
}

impl MemoryBackoffConfig {
    pub fn validate(&self) -> MlxResult<()> {
        if self.min_batch_size == 0 {
            return Err(MlxError::InvalidArgument(
                "min_batch_size must be >= 1".into(),
            ));
        }
        if self.initial_batch_size < self.min_batch_size {
            return Err(MlxError::InvalidArgument(format!(
                "initial_batch_size ({}) must be >= min_batch_size ({})",
                self.initial_batch_size, self.min_batch_size
            )));
        }
        if !self.backoff_factor.is_finite()
            || self.backoff_factor <= 0.0
            || self.backoff_factor >= 1.0
        {
            return Err(MlxError::InvalidArgument(format!(
                "backoff_factor ({}) must be finite and in (0, 1)",
                self.backoff_factor
            )));
        }
        Ok(())
    }
}

/// Stateful memory-pressure backoff controller: flushes cache and halves batch size on OOM.
#[derive(Debug, Clone)]
pub struct MemoryPressureController {
    config: MemoryBackoffConfig,
    current_batch_size: usize,
    cache_flushes: usize,
}

impl MemoryPressureController {
    pub fn new(config: MemoryBackoffConfig) -> MlxResult<Self> {
        config.validate()?;
        Ok(Self {
            current_batch_size: config.initial_batch_size,
            config,
            cache_flushes: 0,
        })
    }

    pub fn current_batch_size(&self) -> usize {
        self.current_batch_size
    }

    pub fn cache_flushes(&self) -> usize {
        self.cache_flushes
    }

    pub fn reset(&mut self) {
        self.current_batch_size = self.config.initial_batch_size;
    }

    /// Runs `op(batch_size)`, clearing cache and reducing batch size on memory-pressure errors.
    pub fn run_with_backoff<T, F>(&mut self, op: F) -> MlxResult<T>
    where
        F: FnMut(usize) -> MlxResult<T>,
    {
        self.run_with_backoff_using(clear_cache, op)
    }

    /// Injectable-flush variant so backoff logic is tested cleanly without global mocking.
    pub fn run_with_backoff_using<T, C, F>(&mut self, mut flush_cache: C, mut op: F) -> MlxResult<T>
    where
        C: FnMut() -> MlxResult<()>,
        F: FnMut(usize) -> MlxResult<T>,
    {
        let mut attempts = 0usize;
        loop {
            attempts += 1;
            let batch_size = self.current_batch_size;
            match op(batch_size) {
                Ok(value) => return Ok(value),
                Err(err) if is_memory_pressure_error(&err) => {
                    self.cache_flushes += 1;
                    let _ = flush_cache();
                    if batch_size <= self.config.min_batch_size {
                        return Err(MlxError::MemoryPressureExhausted {
                            min_batch_size: self.config.min_batch_size,
                            attempts,
                            last_error: err.to_string(),
                        });
                    }
                    let scaled = ((batch_size as f32) * self.config.backoff_factor).floor() as usize;
                    let next = scaled.max(self.config.min_batch_size);
                    self.current_batch_size = if next >= batch_size {
                        batch_size - 1
                    } else {
                        next
                    };
                }
                Err(err) => return Err(err),
            }
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod imp {
    use super::MemoryStats;
    use crate::ffi;
    use crate::{MlxError, MlxResult};

    pub fn memory_stats() -> MlxResult<MemoryStats> {
        ffi::ensure_error_handler();
        ffi::clear_last_error();
        let mut active = 0usize;
        let mut cache = 0usize;
        let mut peak = 0usize;
        let mut limit = 0usize;
        unsafe {
            ffi::check(
                ffi::mlx_get_active_memory(&mut active),
                "mlx_get_active_memory",
            )?;
            ffi::check(
                ffi::mlx_get_cache_memory(&mut cache),
                "mlx_get_cache_memory",
            )?;
            ffi::check(ffi::mlx_get_peak_memory(&mut peak), "mlx_get_peak_memory")?;
            ffi::check(
                ffi::mlx_get_memory_limit(&mut limit),
                "mlx_get_memory_limit",
            )?;
        }
        Ok(MemoryStats {
            active_bytes: active as u64,
            cache_bytes: cache as u64,
            peak_bytes: peak as u64,
            limit_bytes: limit as u64,
        })
    }

    pub fn clear_cache() -> MlxResult<()> {
        ffi::ensure_error_handler();
        ffi::clear_last_error();
        unsafe { ffi::check(ffi::mlx_clear_cache(), "mlx_clear_cache") }
    }

    pub fn reset_peak_memory() -> MlxResult<()> {
        ffi::ensure_error_handler();
        ffi::clear_last_error();
        unsafe { ffi::check(ffi::mlx_reset_peak_memory(), "mlx_reset_peak_memory") }
    }

    fn to_usize(bytes: u64, name: &str) -> MlxResult<usize> {
        usize::try_from(bytes)
            .map_err(|_| MlxError::InvalidArgument(format!("{name} overflows usize: {bytes}")))
    }

    pub fn set_memory_limit(bytes: u64) -> MlxResult<u64> {
        ffi::ensure_error_handler();
        ffi::clear_last_error();
        let mut prev = 0usize;
        let limit = to_usize(bytes, "memory_limit")?;
        unsafe {
            ffi::check(
                ffi::mlx_set_memory_limit(&mut prev, limit),
                "mlx_set_memory_limit",
            )?;
        }
        Ok(prev as u64)
    }

    pub fn set_cache_limit(bytes: u64) -> MlxResult<u64> {
        ffi::ensure_error_handler();
        ffi::clear_last_error();
        let mut prev = 0usize;
        let limit = to_usize(bytes, "cache_limit")?;
        unsafe {
            ffi::check(
                ffi::mlx_set_cache_limit(&mut prev, limit),
                "mlx_set_cache_limit",
            )?;
        }
        Ok(prev as u64)
    }

    pub fn set_wired_limit(bytes: u64) -> MlxResult<u64> {
        ffi::ensure_error_handler();
        ffi::clear_last_error();
        let mut prev = 0usize;
        let limit = to_usize(bytes, "wired_limit")?;
        unsafe {
            ffi::check(
                ffi::mlx_set_wired_limit(&mut prev, limit),
                "mlx_set_wired_limit",
            )?;
        }
        Ok(prev as u64)
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
mod imp {
    use super::MemoryStats;
    use crate::{MlxError, MlxResult};

    fn unsupported() -> MlxError {
        MlxError::UnsupportedPlatform(std::env::consts::OS)
    }

    pub fn memory_stats() -> MlxResult<MemoryStats> {
        Err(unsupported())
    }

    pub fn clear_cache() -> MlxResult<()> {
        Err(unsupported())
    }

    pub fn reset_peak_memory() -> MlxResult<()> {
        Err(unsupported())
    }

    pub fn set_memory_limit(_bytes: u64) -> MlxResult<u64> {
        Err(unsupported())
    }

    pub fn set_cache_limit(_bytes: u64) -> MlxResult<u64> {
        Err(unsupported())
    }

    pub fn set_wired_limit(_bytes: u64) -> MlxResult<u64> {
        Err(unsupported())
    }
}

pub use imp::{
    clear_cache, memory_stats, reset_peak_memory, set_cache_limit, set_memory_limit,
    set_wired_limit,
};

/// Evaluates pending arrays, drops them to return Metal buffers, synchronizes, and clears cache.
pub fn release_stage_and_clear(pending: Vec<crate::Array>) -> MlxResult<()> {
    if !pending.is_empty() {
        crate::eval_all(&pending)?;
    }
    drop(pending);
    crate::synchronize_default()?;
    clear_cache()
}
