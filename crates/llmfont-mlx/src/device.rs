use serde::{Deserialize, Serialize};

/// MLX execution device kind (matching `mlx_device_type` in `device.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DeviceType {
    Cpu,
    Gpu,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod imp {
    use std::ffi::c_int;
    use std::sync::Arc;

    use super::DeviceType;
    use crate::ffi;
    use crate::{MlxError, MlxResult};

    struct RawDevice(ffi::mlx_device);
    unsafe impl Send for RawDevice {}
    unsafe impl Sync for RawDevice {}

    impl Drop for RawDevice {
        fn drop(&mut self) {
            if !self.0.ctx.is_null() {
                unsafe {
                    let _ = ffi::mlx_device_free(self.0);
                }
            }
        }
    }

    struct RawStream(ffi::mlx_stream);
    unsafe impl Send for RawStream {}

    impl Drop for RawStream {
        fn drop(&mut self) {
            if !self.0.ctx.is_null() {
                unsafe {
                    let _ = ffi::mlx_stream_free(self.0);
                }
            }
        }
    }

    /// Reference-counted RAII wrapper over `mlx_device`.
    #[derive(Clone)]
    pub struct Device(Arc<RawDevice>);

    /// Reference-counted RAII wrapper over `mlx_stream`.
    #[derive(Clone)]
    pub struct Stream(Arc<RawStream>);

    fn type_to_c(dt: DeviceType) -> c_int {
        match dt {
            DeviceType::Cpu => ffi::MLX_DEVICE_CPU,
            DeviceType::Gpu => ffi::MLX_DEVICE_GPU,
        }
    }

    fn type_from_c(raw: c_int) -> MlxResult<DeviceType> {
        match raw {
            ffi::MLX_DEVICE_CPU => Ok(DeviceType::Cpu),
            ffi::MLX_DEVICE_GPU => Ok(DeviceType::Gpu),
            other => Err(MlxError::Runtime {
                code: other,
                message: format!("unknown mlx_device_type: {other}"),
            }),
        }
    }

    impl Device {
        pub fn new(device_type: DeviceType, index: i32) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let raw = unsafe { ffi::mlx_device_new_type(type_to_c(device_type), index) };
            if raw.ctx.is_null() {
                return Err(MlxError::Runtime {
                    code: 1,
                    message: "mlx_device_new_type returned null device".into(),
                });
            }
            Ok(Self(Arc::new(RawDevice(raw))))
        }

        pub fn cpu(index: i32) -> MlxResult<Self> {
            Self::new(DeviceType::Cpu, index)
        }

        pub fn gpu(index: i32) -> MlxResult<Self> {
            Self::new(DeviceType::Gpu, index)
        }

        pub fn default_device() -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let mut raw = unsafe { ffi::mlx_device_new() };
            let res = unsafe { ffi::mlx_get_default_device(&mut raw) };
            if let Err(err) = ffi::check(res, "mlx_get_default_device") {
                if !raw.ctx.is_null() {
                    unsafe {
                        let _ = ffi::mlx_device_free(raw);
                    }
                }
                return Err(err);
            }
            Ok(Self(Arc::new(RawDevice(raw))))
        }

        pub fn set_default(&self) -> MlxResult<()> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            unsafe { ffi::check(ffi::mlx_set_default_device(self.0 .0), "mlx_set_default_device") }
        }

        pub fn device_type(&self) -> MlxResult<DeviceType> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let mut raw = 0;
            unsafe {
                ffi::check(
                    ffi::mlx_device_get_type(&mut raw, self.0 .0),
                    "mlx_device_get_type",
                )?;
            }
            type_from_c(raw)
        }

        pub fn index(&self) -> MlxResult<i32> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let mut idx = 0;
            unsafe {
                ffi::check(
                    ffi::mlx_device_get_index(&mut idx, self.0 .0),
                    "mlx_device_get_index",
                )?;
            }
            Ok(idx)
        }

        pub fn is_available(&self) -> MlxResult<bool> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let mut avail = false;
            unsafe {
                ffi::check(
                    ffi::mlx_device_is_available(&mut avail, self.0 .0),
                    "mlx_device_is_available",
                )?;
            }
            Ok(avail)
        }

        pub fn count(device_type: DeviceType) -> MlxResult<i32> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let mut count = 0;
            unsafe {
                ffi::check(
                    ffi::mlx_device_count(&mut count, type_to_c(device_type)),
                    "mlx_device_count",
                )?;
            }
            Ok(count)
        }

        pub(crate) fn raw(&self) -> ffi::mlx_device {
            self.0 .0
        }
    }

    impl Stream {
        pub fn on_device(device: &Device) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let raw = unsafe { ffi::mlx_stream_new_device(device.raw()) };
            if raw.ctx.is_null() {
                return Err(MlxError::Runtime {
                    code: 1,
                    message: "mlx_stream_new_device returned null stream".into(),
                });
            }
            Ok(Self(Arc::new(RawStream(raw))))
        }

        pub fn default_cpu() -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let raw = unsafe { ffi::mlx_default_cpu_stream_new() };
            if raw.ctx.is_null() {
                return Err(MlxError::Runtime {
                    code: 1,
                    message: "mlx_default_cpu_stream_new returned null stream".into(),
                });
            }
            Ok(Self(Arc::new(RawStream(raw))))
        }

        pub fn default_gpu() -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let raw = unsafe { ffi::mlx_default_gpu_stream_new() };
            if raw.ctx.is_null() {
                return Err(MlxError::Runtime {
                    code: 1,
                    message: "mlx_default_gpu_stream_new returned null stream".into(),
                });
            }
            Ok(Self(Arc::new(RawStream(raw))))
        }

        pub fn default_for(device: &Device) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let mut raw = unsafe { ffi::mlx_stream_new() };
            let res = unsafe { ffi::mlx_get_default_stream(&mut raw, device.raw()) };
            if let Err(err) = ffi::check(res, "mlx_get_default_stream") {
                if !raw.ctx.is_null() {
                    unsafe {
                        let _ = ffi::mlx_stream_free(raw);
                    }
                }
                return Err(err);
            }
            Ok(Self(Arc::new(RawStream(raw))))
        }

        pub fn set_default(&self) -> MlxResult<()> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            unsafe {
                ffi::check(
                    ffi::mlx_set_default_stream(self.0 .0),
                    "mlx_set_default_stream",
                )
            }
        }

        pub fn synchronize(&self) -> MlxResult<()> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            unsafe { ffi::check(ffi::mlx_synchronize(self.0 .0), "mlx_synchronize") }
        }

        pub fn device(&self) -> MlxResult<Device> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let mut raw = unsafe { ffi::mlx_device_new() };
            let res = unsafe { ffi::mlx_stream_get_device(&mut raw, self.0 .0) };
            if let Err(err) = ffi::check(res, "mlx_stream_get_device") {
                if !raw.ctx.is_null() {
                    unsafe {
                        let _ = ffi::mlx_device_free(raw);
                    }
                }
                return Err(err);
            }
            Ok(Device(Arc::new(RawDevice(raw))))
        }

        pub fn index(&self) -> MlxResult<i32> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let mut idx = 0;
            unsafe {
                ffi::check(
                    ffi::mlx_stream_get_index(&mut idx, self.0 .0),
                    "mlx_stream_get_index",
                )?;
            }
            Ok(idx)
        }
    }

    pub(crate) fn current_default_stream() -> MlxResult<Stream> {
        let dev = Device::default_device()?;
        Stream::default_for(&dev)
    }

    pub(crate) fn raw_stream(stream: &Stream) -> ffi::mlx_stream {
        stream.0 .0
    }

    pub fn synchronize_default() -> MlxResult<()> {
        ffi::ensure_error_handler();
        ffi::clear_last_error();
        unsafe { ffi::check(ffi::mlx_synchronize_default(), "mlx_synchronize_default") }
    }

    pub fn mlx_version() -> MlxResult<String> {
        ffi::ensure_error_handler();
        ffi::clear_last_error();
        let mut s = unsafe { ffi::mlx_string_new() };
        let res = unsafe { ffi::mlx_version(&mut s) };
        if let Err(err) = ffi::check(res, "mlx_version") {
            if !s.ctx.is_null() {
                unsafe {
                    let _ = ffi::mlx_string_free(s);
                }
            }
            return Err(err);
        }
        Ok(ffi::read_mlx_string(s))
    }

    pub fn metal_is_available() -> MlxResult<bool> {
        ffi::ensure_error_handler();
        ffi::clear_last_error();
        let mut avail = false;
        unsafe {
            ffi::check(
                ffi::mlx_metal_is_available(&mut avail),
                "mlx_metal_is_available",
            )?;
        }
        Ok(avail)
    }

    pub fn metal_is_nax_available() -> MlxResult<bool> {
        ffi::ensure_error_handler();
        ffi::clear_last_error();
        let mut avail = false;
        unsafe {
            ffi::check(
                ffi::mlx_metal_is_nax_available(&mut avail),
                "mlx_metal_is_nax_available",
            )?;
        }
        Ok(avail)
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
mod imp {
    use super::DeviceType;
    use crate::{MlxError, MlxResult};

    fn unsupported() -> MlxError {
        MlxError::UnsupportedPlatform(std::env::consts::OS)
    }

    #[derive(Clone, Debug)]
    pub struct Device;

    #[derive(Clone, Debug)]
    pub struct Stream;

    impl Device {
        pub fn new(_device_type: DeviceType, _index: i32) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn cpu(_index: i32) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn gpu(_index: i32) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn default_device() -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn set_default(&self) -> MlxResult<()> {
            Err(unsupported())
        }
        pub fn device_type(&self) -> MlxResult<DeviceType> {
            Err(unsupported())
        }
        pub fn index(&self) -> MlxResult<i32> {
            Err(unsupported())
        }
        pub fn is_available(&self) -> MlxResult<bool> {
            Err(unsupported())
        }
        pub fn count(_device_type: DeviceType) -> MlxResult<i32> {
            Err(unsupported())
        }
    }

    impl Stream {
        pub fn on_device(_device: &Device) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn default_cpu() -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn default_gpu() -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn default_for(_device: &Device) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn set_default(&self) -> MlxResult<()> {
            Err(unsupported())
        }
        pub fn synchronize(&self) -> MlxResult<()> {
            Err(unsupported())
        }
        pub fn device(&self) -> MlxResult<Device> {
            Err(unsupported())
        }
        pub fn index(&self) -> MlxResult<i32> {
            Err(unsupported())
        }
    }

    pub fn synchronize_default() -> MlxResult<()> {
        Err(unsupported())
    }

    pub fn mlx_version() -> MlxResult<String> {
        Err(unsupported())
    }

    pub fn metal_is_available() -> MlxResult<bool> {
        Err(unsupported())
    }

    pub fn metal_is_nax_available() -> MlxResult<bool> {
        Err(unsupported())
    }
}

pub use imp::{
    metal_is_available, metal_is_nax_available, mlx_version, synchronize_default, Device, Stream,
};

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) use imp::{current_default_stream, raw_stream};
