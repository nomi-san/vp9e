//! The CUDA driver API, opened from `nvcuda.dll` at run time.

use core::ffi::{CStr, c_char};

use crate::LoadError;
use crate::ffi::windows::cuda::*;
use crate::library::{Library, entry_points};

/// Driver entry points that nv-codec-headers' `dynlink_cuda.h` does not declare, transcribed from
/// CUDA 12.0's `cuda.h` in the shape bindgen gives the others. Every driver from the R525 line on
/// exports them.
// The names are cuda.h's.
#[allow(non_camel_case_types, non_snake_case)]
pub mod extra {
    use core::ffi::{c_int, c_uint, c_ulonglong, c_void};

    use crate::ffi::windows::cuda::{
        CUdeviceptr, CUevent, CUexternalMemoryHandleType, CUexternalSemaphoreHandleType,
        CUfunction, CUlimit, CUresult, CUstream,
    };

    #[repr(C)]
    #[derive(Debug, Copy, Clone)]
    pub struct CUgraph_st {
        _unused: [u8; 0],
    }
    pub type CUgraph = *mut CUgraph_st;
    #[repr(C)]
    #[derive(Debug, Copy, Clone)]
    pub struct CUgraphNode_st {
        _unused: [u8; 0],
    }
    pub type CUgraphNode = *mut CUgraphNode_st;
    #[repr(C)]
    #[derive(Debug, Copy, Clone)]
    pub struct CUgraphExec_st {
        _unused: [u8; 0],
    }
    pub type CUgraphExec = *mut CUgraphExec_st;
    pub type CUstreamCaptureMode = c_int;
    pub type CUgraphExecUpdateResult = c_int;
    #[repr(C)]
    #[derive(Debug, Copy, Clone)]
    pub struct CUgraphExecUpdateResultInfo {
        pub result: CUgraphExecUpdateResult,
        pub errorNode: CUgraphNode,
        pub errorFromNode: CUgraphNode,
    }

    /// `cuInit`: the driver finds no device.
    pub const CUDA_ERROR_NO_DEVICE: CUresult = 100;
    /// `cuImportExternalMemory`: an NT handle to a Direct3D 11 resource.
    pub const CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_RESOURCE: CUexternalMemoryHandleType = 6;
    /// `cuImportExternalMemory`: the memory is a dedicated allocation, as a Direct3D 11
    /// resource's must be declared.
    pub const CUDA_EXTERNAL_MEMORY_DEDICATED: c_uint = 0x1;
    /// `cuImportExternalSemaphore`: an NT handle to a Direct3D 11 fence.
    pub const CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D11_FENCE: CUexternalSemaphoreHandleType = 5;
    /// `cuMemHostAlloc`: pinned host memory the device can map.
    pub const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;
    /// `cuFuncGetAttribute`: the local memory each thread of a function uses, in bytes.
    pub const CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: c_int = 3;
    /// `cuStreamBeginCapture`: no thread is barred from calls that are unsafe during a capture.
    pub const CU_STREAM_CAPTURE_MODE_RELAXED: CUstreamCaptureMode = 2;
    /// `cuEventRecordWithFlags`: in a stream capture, a node of the graph that records the
    /// event.
    pub const CU_EVENT_RECORD_EXTERNAL: c_uint = 0x1;

    pub type tcuCtxGetLimit =
        Option<unsafe extern "C" fn(pvalue: *mut usize, limit: CUlimit) -> CUresult>;
    pub type tcuFuncGetAttribute =
        Option<unsafe extern "C" fn(pi: *mut c_int, attrib: c_int, hfunc: CUfunction) -> CUresult>;

    pub type tcuStreamCreateWithPriority = Option<
        unsafe extern "C" fn(phStream: *mut CUstream, flags: c_uint, priority: c_int) -> CUresult,
    >;
    pub type tcuCtxGetStreamPriorityRange = Option<
        unsafe extern "C" fn(leastPriority: *mut c_int, greatestPriority: *mut c_int) -> CUresult,
    >;
    pub type tcuMemHostAlloc = Option<
        unsafe extern "C" fn(pp: *mut *mut c_void, bytesize: usize, Flags: c_uint) -> CUresult,
    >;
    pub type tcuMemFreeHost = Option<unsafe extern "C" fn(p: *mut c_void) -> CUresult>;
    /// `cuMemHostGetDevicePointer`, which `cuda.h` maps onto the `_v2` export.
    pub type tcuMemHostGetDevicePointer_v2 = Option<
        unsafe extern "C" fn(pdptr: *mut CUdeviceptr, p: *mut c_void, Flags: c_uint) -> CUresult,
    >;
    pub type tcuMemsetD32Async = Option<
        unsafe extern "C" fn(
            dstDevice: CUdeviceptr,
            ui: c_uint,
            N: usize,
            hStream: CUstream,
        ) -> CUresult,
    >;
    pub type tcuEventElapsedTime = Option<
        unsafe extern "C" fn(pMilliseconds: *mut f32, hStart: CUevent, hEnd: CUevent) -> CUresult,
    >;
    /// `CUhostFn`: `CUDA_CB` is `__stdcall` on Windows.
    pub type CUhostFn = Option<unsafe extern "system" fn(userData: *mut c_void)>;
    pub type tcuLaunchHostFunc = Option<
        unsafe extern "C" fn(hStream: CUstream, fn_: CUhostFn, userData: *mut c_void) -> CUresult,
    >;
    pub type tcuEventRecordWithFlags =
        Option<unsafe extern "C" fn(hEvent: CUevent, hStream: CUstream, flags: c_uint) -> CUresult>;
    /// `cuStreamBeginCapture`, which `cuda.h` maps onto the `_v2` export.
    pub type tcuStreamBeginCapture_v2 =
        Option<unsafe extern "C" fn(hStream: CUstream, mode: CUstreamCaptureMode) -> CUresult>;
    pub type tcuStreamEndCapture =
        Option<unsafe extern "C" fn(hStream: CUstream, phGraph: *mut CUgraph) -> CUresult>;
    /// `cuGraphInstantiate`, which `cuda.h` maps onto `cuGraphInstantiateWithFlags`.
    pub type tcuGraphInstantiateWithFlags = Option<
        unsafe extern "C" fn(
            phGraphExec: *mut CUgraphExec,
            hGraph: CUgraph,
            flags: c_ulonglong,
        ) -> CUresult,
    >;
    /// `cuGraphExecUpdate`, which `cuda.h` maps onto the `_v2` export.
    pub type tcuGraphExecUpdate_v2 = Option<
        unsafe extern "C" fn(
            hGraphExec: CUgraphExec,
            hGraph: CUgraph,
            resultInfo: *mut CUgraphExecUpdateResultInfo,
        ) -> CUresult,
    >;
    pub type tcuGraphLaunch =
        Option<unsafe extern "C" fn(hGraphExec: CUgraphExec, hStream: CUstream) -> CUresult>;
    pub type tcuGraphExecDestroy =
        Option<unsafe extern "C" fn(hGraphExec: CUgraphExec) -> CUresult>;
    pub type tcuGraphDestroy = Option<unsafe extern "C" fn(hGraph: CUgraph) -> CUresult>;
}

use extra::*;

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
        ctx_get_stream_priority_range: tcuCtxGetStreamPriorityRange =
            c"cuCtxGetStreamPriorityRange",
        ctx_set_limit: tcuCtxSetLimit = c"cuCtxSetLimit",
        ctx_get_limit: tcuCtxGetLimit = c"cuCtxGetLimit",
        mem_alloc: tcuMemAlloc_v2 = c"cuMemAlloc_v2",
        mem_free: tcuMemFree_v2 = c"cuMemFree_v2",
        mem_host_alloc: tcuMemHostAlloc = c"cuMemHostAlloc",
        mem_free_host: tcuMemFreeHost = c"cuMemFreeHost",
        mem_host_get_device_pointer: tcuMemHostGetDevicePointer_v2 =
            c"cuMemHostGetDevicePointer_v2",
        memcpy_async: tcuMemcpyAsync = c"cuMemcpyAsync",
        memcpy_2d_async: tcuMemcpy2DAsync_v2 = c"cuMemcpy2DAsync_v2",
        memset_d32_async: tcuMemsetD32Async = c"cuMemsetD32Async",
        module_load_data: tcuModuleLoadData = c"cuModuleLoadData",
        module_unload: tcuModuleUnload = c"cuModuleUnload",
        module_get_function: tcuModuleGetFunction = c"cuModuleGetFunction",
        func_get_attribute: tcuFuncGetAttribute = c"cuFuncGetAttribute",
        launch_kernel: tcuLaunchKernel = c"cuLaunchKernel",
        stream_create_with_priority: tcuStreamCreateWithPriority = c"cuStreamCreateWithPriority",
        stream_destroy: tcuStreamDestroy_v2 = c"cuStreamDestroy_v2",
        stream_synchronize: tcuStreamSynchronize = c"cuStreamSynchronize",
        stream_begin_capture: tcuStreamBeginCapture_v2 = c"cuStreamBeginCapture_v2",
        stream_end_capture: tcuStreamEndCapture = c"cuStreamEndCapture",
        graph_instantiate: tcuGraphInstantiateWithFlags = c"cuGraphInstantiateWithFlags",
        graph_exec_update: tcuGraphExecUpdate_v2 = c"cuGraphExecUpdate_v2",
        graph_launch: tcuGraphLaunch = c"cuGraphLaunch",
        graph_exec_destroy: tcuGraphExecDestroy = c"cuGraphExecDestroy",
        graph_destroy: tcuGraphDestroy = c"cuGraphDestroy",
        event_create: tcuEventCreate = c"cuEventCreate",
        event_destroy: tcuEventDestroy_v2 = c"cuEventDestroy_v2",
        event_record: tcuEventRecord = c"cuEventRecord",
        event_record_with_flags: tcuEventRecordWithFlags = c"cuEventRecordWithFlags",
        event_query: tcuEventQuery = c"cuEventQuery",
        event_synchronize: tcuEventSynchronize = c"cuEventSynchronize",
        event_elapsed_time: tcuEventElapsedTime = c"cuEventElapsedTime",
        launch_host_func: tcuLaunchHostFunc = c"cuLaunchHostFunc",
        import_external_memory: tcuImportExternalMemory = c"cuImportExternalMemory",
        destroy_external_memory: tcuDestroyExternalMemory = c"cuDestroyExternalMemory",
        external_memory_get_mapped_mipmapped_array: tcuExternalMemoryGetMappedMipmappedArray =
            c"cuExternalMemoryGetMappedMipmappedArray",
        mipmapped_array_get_level: tcuMipmappedArrayGetLevel = c"cuMipmappedArrayGetLevel",
        mipmapped_array_destroy: tcuMipmappedArrayDestroy = c"cuMipmappedArrayDestroy",
        import_external_semaphore: tcuImportExternalSemaphore = c"cuImportExternalSemaphore",
        destroy_external_semaphore: tcuDestroyExternalSemaphore = c"cuDestroyExternalSemaphore",
        signal_external_semaphores_async: tcuSignalExternalSemaphoresAsync =
            c"cuSignalExternalSemaphoresAsync",
        wait_external_semaphores_async: tcuWaitExternalSemaphoresAsync =
            c"cuWaitExternalSemaphoresAsync",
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
