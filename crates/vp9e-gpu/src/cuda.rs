//! The CUDA runtime: one context on one device.

use core::ffi::{CStr, c_char, c_void};
use core::marker::PhantomData;
use core::ptr::null_mut;

use vp9e_kernels::{Kernel, KernelParams};
use vp9e_sys::cuda::{Cuda, CudaError, check};
use vp9e_sys::ffi::windows::cuda::*;

use crate::Error;

impl From<CudaError> for Error {
    fn from(error: CudaError) -> Self {
        Self::Cuda(error)
    }
}

/// A CUDA context on one device. The context is current on the thread that opened it and every
/// call must come from that thread, so the type is neither `Send` nor `Sync`.
#[derive(Debug)]
pub struct CudaDevice {
    cuda: Cuda,
    context: CUcontext,
    name: String,
    _thread_bound: PhantomData<*const ()>,
}

impl CudaDevice {
    /// Opens device `ordinal`, with a new context made current on this thread.
    pub fn open(ordinal: i32) -> Result<Self, Error> {
        let cuda = Cuda::load()?;
        // SAFETY: the flags must be zero.
        check(unsafe { (cuda.api.init)(0) })?;
        let mut device: CUdevice = 0;
        // SAFETY: the driver writes one handle.
        check(unsafe { (cuda.api.device_get)(&mut device, ordinal) })
            .map_err(|_| Error::NoDevice)?;
        let mut name = [0 as c_char; 256];
        // SAFETY: the buffer's length is passed with it.
        check(unsafe { (cuda.api.device_get_name)(name.as_mut_ptr(), 256, device) })?;
        // SAFETY: the driver NUL-terminates the name within the buffer.
        let name = unsafe { CStr::from_ptr(name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let mut context: CUcontext = null_mut();
        // SAFETY: creates a context and makes it current on this thread.
        check(unsafe { (cuda.api.ctx_create)(&mut context, 0, device) })?;
        Ok(Self {
            cuda,
            context,
            name,
            _thread_bound: PhantomData,
        })
    }

    /// The device's name, as the driver reports it.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Allocates `bytes` of device memory.
    pub fn alloc(&self, bytes: usize) -> Result<CudaBuffer<'_>, Error> {
        let mut ptr: CUdeviceptr = 0;
        // SAFETY: the context is current on this thread; the driver writes one address.
        check(unsafe { (self.cuda.api.mem_alloc)(&mut ptr, bytes) })?;
        Ok(CudaBuffer {
            device: self,
            ptr,
            bytes,
        })
    }

    /// Loads a kernel from its PTX. The driver compiles PTX for this GPU on first load and caches
    /// the result.
    pub fn load(&self, kernel: &Kernel) -> Result<CudaKernel<'_>, Error> {
        let mut module: CUmodule = null_mut();
        // SAFETY: the PTX is NUL-terminated (`Kernel::ptx`).
        check(unsafe {
            (self.cuda.api.module_load_data)(&mut module, kernel.ptx.as_ptr().cast())
        })?;
        let mut function: CUfunction = null_mut();
        // SAFETY: the module is loaded and the name is NUL-terminated.
        let found = check(unsafe {
            (self.cuda.api.module_get_function)(&mut function, module, kernel.name.as_ptr())
        });
        if let Err(error) = found {
            // SAFETY: the module was loaded above and is unloaded once.
            unsafe { (self.cuda.api.module_unload)(module) };
            return Err(error.into());
        }
        Ok(CudaKernel {
            device: self,
            module,
            function,
            group_size: kernel.group_size,
        })
    }

    /// Queues `groups` workgroups of `kernel` on the default stream.
    pub fn dispatch<P: KernelParams>(
        &self,
        kernel: &CudaKernel<'_>,
        groups: u32,
        params: &P,
    ) -> Result<(), Error> {
        let mut args = [(params as *const P).cast_mut().cast::<c_void>()];
        // SAFETY: every kernel takes exactly one parameter, a struct laid out as `P`
        // (`KernelParams`); the driver copies it before returning.
        check(unsafe {
            (self.cuda.api.launch_kernel)(
                kernel.function,
                groups,
                1,
                1,
                kernel.group_size,
                1,
                1,
                0,
                null_mut(),
                args.as_mut_ptr(),
                null_mut(),
            )
        })?;
        Ok(())
    }

    /// Waits for all queued work on the default stream.
    pub fn synchronize(&self) -> Result<(), Error> {
        // SAFETY: the null stream is the context's default stream.
        check(unsafe { (self.cuda.api.stream_synchronize)(null_mut()) })?;
        Ok(())
    }
}

impl Drop for CudaDevice {
    fn drop(&mut self) {
        // SAFETY: the context was created by `open` and is destroyed once, after every buffer and
        // kernel borrowing this device.
        unsafe { (self.cuda.api.ctx_destroy)(self.context) };
    }
}

/// Device memory, freed on drop.
#[derive(Debug)]
pub struct CudaBuffer<'d> {
    device: &'d CudaDevice,
    ptr: CUdeviceptr,
    bytes: usize,
}

impl CudaBuffer<'_> {
    /// The device address kernels take.
    pub fn address(&self) -> u64 {
        self.ptr
    }

    /// Copies `data` to the start of the buffer, synchronously.
    pub fn upload(&self, data: &[u8]) -> Result<(), Error> {
        if data.len() > self.bytes {
            return Err(Error::OutOfBounds);
        }
        // SAFETY: the copy fits the allocation, and the source is valid for its length.
        check(unsafe {
            (self.device.cuda.api.memcpy_htod)(self.ptr, data.as_ptr().cast(), data.len())
        })?;
        Ok(())
    }

    /// Copies the start of the buffer into `data`, synchronously.
    pub fn download(&self, data: &mut [u8]) -> Result<(), Error> {
        if data.len() > self.bytes {
            return Err(Error::OutOfBounds);
        }
        // SAFETY: as above, in the other direction.
        check(unsafe {
            (self.device.cuda.api.memcpy_dtoh)(data.as_mut_ptr().cast(), self.ptr, data.len())
        })?;
        Ok(())
    }
}

impl Drop for CudaBuffer<'_> {
    fn drop(&mut self) {
        // SAFETY: the allocation came from `alloc` and is freed once.
        unsafe { (self.device.cuda.api.mem_free)(self.ptr) };
    }
}

/// A loaded kernel, unloaded on drop.
#[derive(Debug)]
pub struct CudaKernel<'d> {
    device: &'d CudaDevice,
    module: CUmodule,
    function: CUfunction,
    group_size: u32,
}

impl Drop for CudaKernel<'_> {
    fn drop(&mut self) {
        // SAFETY: the module came from `load` and is unloaded once.
        unsafe { (self.device.cuda.api.module_unload)(self.module) };
    }
}
