use std::ffi::{c_int, c_uint, c_void};

use libloading::Library;

use crate::error::{Error, Result};

const CUDA_SUCCESS: c_int = 0;
const CU_MEMORYTYPE_HOST: c_uint = 1;
const CU_MEMORYTYPE_DEVICE: c_uint = 2;
const CU_STREAM_NON_BLOCKING: c_uint = 1;

#[repr(C)]
struct CudaMemcpy2D {
    src_x_in_bytes: usize,
    src_y: usize,
    src_memory_type: c_uint,
    src_host: *const c_void,
    src_device: u64,
    src_array: *mut c_void,
    src_pitch: usize,
    dst_x_in_bytes: usize,
    dst_y: usize,
    dst_memory_type: c_uint,
    dst_host: *mut c_void,
    dst_device: u64,
    dst_array: *mut c_void,
    dst_pitch: usize,
    width_in_bytes: usize,
    height: usize,
}

type CuCtxPushCurrent = unsafe extern "system" fn(*mut c_void) -> c_int;
type CuCtxPopCurrent = unsafe extern "system" fn(*mut *mut c_void) -> c_int;
type CuStreamCreate = unsafe extern "system" fn(*mut *mut c_void, c_uint) -> c_int;
type CuStreamDestroy = unsafe extern "system" fn(*mut c_void) -> c_int;
type CuMemcpy2DAsync = unsafe extern "system" fn(*const CudaMemcpy2D, *mut c_void) -> c_int;
type CuStreamSynchronize = unsafe extern "system" fn(*mut c_void) -> c_int;

pub(crate) struct CudaDriver {
    _library: Library,
    ctx_push: CuCtxPushCurrent,
    ctx_pop: CuCtxPopCurrent,
    stream_create: CuStreamCreate,
    stream_destroy: CuStreamDestroy,
    memcpy_2d_async: CuMemcpy2DAsync,
    stream_sync: CuStreamSynchronize,
}

// SAFETY: CUDA driver function pointers are process-global and thread-safe.
unsafe impl Send for CudaDriver {}
unsafe impl Sync for CudaDriver {}

impl CudaDriver {
    pub(crate) fn load() -> Result<Self> {
        #[cfg(target_os = "windows")]
        let lib_name = "nvcuda.dll";
        #[cfg(not(target_os = "windows"))]
        let lib_name = "libcuda.so.1";

        let library = unsafe { Library::new(lib_name) }.map_err(|e| {
            Error::NvdecUnavailable(format!("failed to load CUDA driver {lib_name}: {e}"))
        })?;

        macro_rules! load_sym {
            ($name:literal, $ty:ty) => {{
                let sym = unsafe { library.get::<$ty>(concat!($name, "\0").as_bytes()) }.map_err(
                    |e| {
                        Error::NvdecUnavailable(format!(
                            "CUDA driver missing symbol {}: {e}",
                            $name
                        ))
                    },
                )?;
                *sym
            }};
        }

        let ctx_push = load_sym!("cuCtxPushCurrent_v2", CuCtxPushCurrent);
        let ctx_pop = load_sym!("cuCtxPopCurrent_v2", CuCtxPopCurrent);
        let stream_create = load_sym!("cuStreamCreate", CuStreamCreate);
        let stream_destroy = load_sym!("cuStreamDestroy_v2", CuStreamDestroy);
        let memcpy_2d_async = load_sym!("cuMemcpy2DAsync_v2", CuMemcpy2DAsync);
        let stream_sync = load_sym!("cuStreamSynchronize", CuStreamSynchronize);

        Ok(Self {
            _library: library,
            ctx_push,
            ctx_pop,
            stream_create,
            stream_destroy,
            memcpy_2d_async,
            stream_sync,
        })
    }

    pub(crate) unsafe fn push_context(&self, ctx: *mut c_void) -> Result<ContextGuard<'_>> {
        let rc = unsafe { (self.ctx_push)(ctx) };
        if rc != CUDA_SUCCESS {
            return Err(Error::NvdecSessionOpen(format!(
                "cuCtxPushCurrent_v2 failed with CUresult {rc}"
            )));
        }
        Ok(ContextGuard { driver: self })
    }

    pub(crate) unsafe fn create_non_blocking_stream(&self) -> Result<*mut c_void> {
        let mut stream = std::ptr::null_mut();
        let rc = unsafe { (self.stream_create)(&mut stream, CU_STREAM_NON_BLOCKING) };
        if rc != CUDA_SUCCESS || stream.is_null() {
            return Err(Error::NvdecSessionOpen(format!(
                "cuStreamCreate failed with CUresult {rc}"
            )));
        }
        Ok(stream)
    }

    pub(crate) unsafe fn destroy_stream(&self, stream: *mut c_void) {
        if !stream.is_null() {
            let _ = unsafe { (self.stream_destroy)(stream) };
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn memcpy_2d_d2h_async(
        &self,
        src_device: u64,
        src_pitch: usize,
        dst_host: *mut u8,
        dst_pitch: usize,
        width_bytes: usize,
        height: usize,
        stream: *mut c_void,
    ) -> std::result::Result<(), c_int> {
        let copy = CudaMemcpy2D {
            src_x_in_bytes: 0,
            src_y: 0,
            src_memory_type: CU_MEMORYTYPE_DEVICE,
            src_host: std::ptr::null(),
            src_device,
            src_array: std::ptr::null_mut(),
            src_pitch,
            dst_x_in_bytes: 0,
            dst_y: 0,
            dst_memory_type: CU_MEMORYTYPE_HOST,
            dst_host: dst_host.cast(),
            dst_device: 0,
            dst_array: std::ptr::null_mut(),
            dst_pitch,
            width_in_bytes: width_bytes,
            height,
        };
        let rc = unsafe { (self.memcpy_2d_async)(&copy, stream) };
        if rc != CUDA_SUCCESS { Err(rc) } else { Ok(()) }
    }

    pub(crate) unsafe fn stream_synchronize(&self, stream: *mut c_void) -> std::result::Result<(), c_int> {
        let rc = unsafe { (self.stream_sync)(stream) };
        if rc != CUDA_SUCCESS { Err(rc) } else { Ok(()) }
    }
}

pub(crate) struct ContextGuard<'a> {
    driver: &'a CudaDriver,
}

impl Drop for ContextGuard<'_> {
    fn drop(&mut self) {
        let mut popped: *mut c_void = std::ptr::null_mut();
        unsafe {
            let _ = (self.driver.ctx_pop)(&mut popped);
        }
    }
}
