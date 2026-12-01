//! The CUDA driver API, opened from `nvcuda.dll` at run time.

use core::ffi::{CStr, c_char};

use crate::LoadError;
use crate::ffi::windows::cuda::*;
use crate::library::{Library, entry_points};

entry_points! {
    /// The driver entry points vp9e calls. Where `cuda.h` maps a plain name onto a versioned
    /// export (`_v2`), the versioned one is resolved: the plain export keeps an older, narrower
    /// signature for binaries built before the change.
    pub struct Api {
        init: tcuInit = c"cuInit",
        driver_get_version: tcuDriverGetVersion = c"cuDriverGetVersion",
        device_get_count: tcuDeviceGetCount = c"cuDeviceGetCount",
        device_get: tcuDeviceGet = c"cuDeviceGet",
        device_get_name: tcuDeviceGetName = c"cuDeviceGetName",
        device_get_attribute: tcuDeviceGetAttribute = c"cuDeviceGetAttribute",
        device_get_luid: tcuDeviceGetLuid = c"cuDeviceGetLuid",
        ctx_create: tcuCtxCreate_v2 = c"cuCtxCreate_v2",
        ctx_destroy: tcuCtxDestroy_v2 = c"cuCtxDestroy_v2",
        ctx_push_current: tcuCtxPushCurrent_v2 = c"cuCtxPushCurrent_v2",
        ctx_pop_current: tcuCtxPopCurrent_v2 = c"cuCtxPopCurrent_v2",
        mem_alloc: tcuMemAlloc_v2 = c"cuMemAlloc_v2",
        mem_free: tcuMemFree_v2 = c"cuMemFree_v2",
        memcpy_htod: tcuMemcpyHtoD_v2 = c"cuMemcpyHtoD_v2",
        memcpy_dtoh: tcuMemcpyDtoH_v2 = c"cuMemcpyDtoH_v2",
        module_load_data: tcuModuleLoadData = c"cuModuleLoadData",
        module_unload: tcuModuleUnload = c"cuModuleUnload",
        module_get_function: tcuModuleGetFunction = c"cuModuleGetFunction",
        launch_kernel: tcuLaunchKernel = c"cuLaunchKernel",
        stream_create: tcuStreamCreate = c"cuStreamCreate",
        stream_destroy: tcuStreamDestroy_v2 = c"cuStreamDestroy_v2",
        stream_synchronize: tcuStreamSynchronize = c"cuStreamSynchronize",
        get_error_name: tcuGetErrorName = c"cuGetErrorName",
    }
}

/// The CUDA driver, loaded.
#[derive(Debug)]
pub struct Cuda {
    pub api: Api,
    _library: Library,
}

/// A failed driver call: the status as the driver returned it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaError(pub CUresult);

/// Turns a driver status into a result.
pub fn check(status: CUresult) -> Result<(), CudaError> {
    if status == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(CudaError(status))
    }
}

impl Cuda {
    /// Opens the driver. A machine without NVIDIA's driver reports [`LoadError::Missing`].
    pub fn load() -> Result<Self, LoadError> {
        let library = Library::system("nvcuda.dll")?;
        // SAFETY: the generated typedefs are the driver's signatures.
        let api = unsafe { Api::resolve(&library) }?;
        Ok(Self {
            api,
            _library: library,
        })
    }

    /// The driver's name for a status, such as `CUDA_ERROR_INVALID_VALUE`.
    pub fn error_name(&self, error: CudaError) -> &str {
        let mut name: *const c_char = core::ptr::null();
        // SAFETY: on success the driver stores a pointer to one of its static strings.
        let status = unsafe { (self.api.get_error_name)(error.0, &mut name) };
        if status != CUDA_SUCCESS || name.is_null() {
            return "CUDA_ERROR_UNRECOGNIZED";
        }
        // SAFETY: as above; the string lives as long as the driver stays loaded, which `self`
        // guarantees for the returned borrow.
        unsafe { CStr::from_ptr(name) }
            .to_str()
            .unwrap_or("CUDA_ERROR_UNRECOGNIZED")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn the_driver_loads_and_reports_a_device() {
        let cuda = Cuda::load().unwrap();
        // SAFETY: flags must be zero.
        check(unsafe { (cuda.api.init)(0) }).unwrap();

        let mut version = 0;
        // SAFETY: the driver writes one int.
        check(unsafe { (cuda.api.driver_get_version)(&mut version) }).unwrap();
        assert!(version >= 11_000, "driver supports CUDA {version}");

        let mut count = 0;
        // SAFETY: the driver writes one int.
        check(unsafe { (cuda.api.device_get_count)(&mut count) }).unwrap();
        assert!(count >= 1);

        let mut device: CUdevice = 0;
        // SAFETY: ordinal 0 exists, per the count above.
        check(unsafe { (cuda.api.device_get)(&mut device, 0) }).unwrap();
        let mut name = [0 as c_char; 128];
        // SAFETY: the buffer's length is passed with it.
        check(unsafe { (cuda.api.device_get_name)(name.as_mut_ptr(), 128, device) }).unwrap();
        // SAFETY: the driver NUL-terminates within the given length.
        let name = unsafe { CStr::from_ptr(name.as_ptr()) };
        assert!(!name.to_bytes().is_empty());
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn statuses_have_names() {
        let cuda = Cuda::load().unwrap();
        // The driver names statuses only once initialized.
        // SAFETY: flags must be zero.
        check(unsafe { (cuda.api.init)(0) }).unwrap();
        assert_eq!(
            cuda.error_name(CudaError(CUDA_ERROR_NOT_READY)),
            "CUDA_ERROR_NOT_READY"
        );
    }
}
