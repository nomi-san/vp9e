//! The CUDA runtime: one context on one device, and one stream at the highest priority the
//! context allows (D10). All work runs on that stream, in order.
//!
//! Every object holds the context. Each driver call makes it current for its duration and then
//! restores whatever was current before, so the runtime can share threads with a host
//! application's own CUDA work.

use core::ffi::{CStr, c_char, c_void};
use core::ptr::null_mut;
use std::sync::Arc;

use vp9e_kernels::{Kernel, KernelParams};
use vp9e_sys::cuda::extra::CU_MEMHOSTALLOC_DEVICEMAP;
use vp9e_sys::cuda::{Api, Cuda, CudaError, check};
use vp9e_sys::ffi::windows::cuda::*;

use crate::{Error, Gpu, GpuBuffer, Memory, fits};

impl From<CudaError> for Error {
    fn from(error: CudaError) -> Self {
        Self::Cuda(error)
    }
}

/// The driver, a context, and the stream all work runs on.
#[derive(Debug)]
struct Context {
    cuda: Cuda,
    context: CUcontext,
    stream: CUstream,
}

// SAFETY: driver API calls are thread-safe, and every call makes the context current around
// itself (`Context::run`), so the handles may be used from any thread.
unsafe impl Send for Context {}
// SAFETY: as above.
unsafe impl Sync for Context {}

impl Context {
    /// Runs `f` with the context current on this thread, then restores the previous one.
    fn run<R>(&self, f: impl FnOnce(&Api) -> Result<R, CudaError>) -> Result<R, Error> {
        let api = &self.cuda.api;
        // SAFETY: the context lives as long as `self`.
        check(unsafe { (api.ctx_push_current)(self.context) })?;
        let result = f(api);
        let mut popped: CUcontext = null_mut();
        // SAFETY: pops the context pushed above.
        let popped = check(unsafe { (api.ctx_pop_current)(&mut popped) });
        let value = result?;
        popped?;
        Ok(value)
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        let api = &self.cuda.api;
        // SAFETY: every buffer, kernel, batch and pending result holds this context, so none is
        // left; the stream and the context are destroyed once each, the stream while the context
        // is current.
        unsafe {
            if !self.stream.is_null() && (api.ctx_push_current)(self.context) == CUDA_SUCCESS {
                (api.stream_destroy)(self.stream);
                let mut popped: CUcontext = null_mut();
                (api.ctx_pop_current)(&mut popped);
            }
            (api.ctx_destroy)(self.context);
        }
    }
}

/// A CUDA device, ready to run vp9e's kernels.
#[derive(Debug, Clone)]
pub struct CudaDevice {
    cx: Arc<Context>,
    name: Arc<str>,
}

impl CudaDevice {
    /// Opens device `ordinal`: a new context, and a stream at the context's greatest priority.
    pub fn open(ordinal: i32) -> Result<Self, Error> {
        let cuda = Cuda::load()?;
        let api = &cuda.api;
        // SAFETY: the flags must be zero.
        check(unsafe { (api.init)(0) })?;
        let mut device: CUdevice = 0;
        // SAFETY: the driver writes one handle.
        check(unsafe { (api.device_get)(&mut device, ordinal) }).map_err(|_| Error::NoDevice)?;
        let mut name = [0 as c_char; 256];
        // SAFETY: the buffer's length is passed with it.
        check(unsafe { (api.device_get_name)(name.as_mut_ptr(), 256, device) })?;
        // SAFETY: the driver NUL-terminates the name within the buffer.
        let name: Arc<str> = unsafe { CStr::from_ptr(name.as_ptr()) }
            .to_string_lossy()
            .into();
        let mut context: CUcontext = null_mut();
        // SAFETY: creates a context and pushes it onto this thread's stack.
        check(unsafe { (api.ctx_create)(&mut context, 0, device) })?;
        let mut popped: CUcontext = null_mut();
        // SAFETY: pops the context just created, leaving the thread as it was.
        check(unsafe { (api.ctx_pop_current)(&mut popped) })?;
        // From here on the context is owned, and destroyed on any error.
        let mut cx = Context {
            cuda,
            context,
            stream: null_mut(),
        };
        let stream = cx.run(|api| {
            let (mut least, mut greatest) = (0, 0);
            // SAFETY: the driver writes two ints.
            check(unsafe { (api.ctx_get_stream_priority_range)(&mut least, &mut greatest) })?;
            let mut stream: CUstream = null_mut();
            // SAFETY: creates a stream in the current context. A non-blocking stream does not
            // wait for work the host application queues on the context's default stream.
            check(unsafe {
                (api.stream_create_with_priority)(&mut stream, CU_STREAM_NON_BLOCKING, greatest)
            })?;
            Ok(stream)
        })?;
        cx.stream = stream;
        Ok(Self {
            cx: Arc::new(cx),
            name,
        })
    }
}

/// Device memory or pinned host memory, freed on drop.
#[derive(Debug)]
pub struct CudaBuffer {
    cx: Arc<Context>,
    /// The address kernels and copies use.
    address: CUdeviceptr,
    /// The host mapping of host memory; null for device memory.
    host: *mut u8,
    size: usize,
}

// SAFETY: the buffer owns its allocation; the host pointer is used only for copies the caller
// sequences against GPU work, as `GpuBuffer` requires.
unsafe impl Send for CudaBuffer {}
// SAFETY: as above; `&self` methods only copy through the pointer.
unsafe impl Sync for CudaBuffer {}

impl GpuBuffer for CudaBuffer {
    fn size(&self) -> usize {
        self.size
    }

    fn address(&self) -> u64 {
        self.address
    }

    fn memory(&self) -> Memory {
        if self.host.is_null() {
            Memory::Device
        } else {
            Memory::Host
        }
    }

    fn write(&self, offset: usize, data: &[u8]) -> Result<(), Error> {
        if self.host.is_null() {
            return Err(Error::NotHostMemory);
        }
        if !fits(offset, data.len(), self.size) {
            return Err(Error::OutOfBounds);
        }
        // SAFETY: the range lies inside the allocation (checked above), which is not Rust memory
        // and is not used by GPU work in flight (the trait's contract).
        unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), self.host.add(offset), data.len()) };
        Ok(())
    }

    fn read(&self, offset: usize, out: &mut [u8]) -> Result<(), Error> {
        if self.host.is_null() {
            return Err(Error::NotHostMemory);
        }
        if !fits(offset, out.len(), self.size) {
            return Err(Error::OutOfBounds);
        }
        // SAFETY: as in `write`, in the other direction.
        unsafe {
            core::ptr::copy_nonoverlapping(self.host.add(offset), out.as_mut_ptr(), out.len())
        };
        Ok(())
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        let (address, host) = (self.address, self.host);
        let _ = self.cx.run(|api| {
            if host.is_null() {
                // SAFETY: the allocation came from `alloc` and is freed once, in its context.
                check(unsafe { (api.mem_free)(address) })
            } else {
                // SAFETY: as above.
                check(unsafe { (api.mem_free_host)(host.cast()) })
            }
        });
    }
}

/// A loaded kernel, unloaded on drop.
#[derive(Debug)]
pub struct CudaKernel {
    cx: Arc<Context>,
    module: CUmodule,
    function: CUfunction,
    group: [u32; 3],
}

// SAFETY: module and function handles may be used from any thread under their context.
unsafe impl Send for CudaKernel {}
// SAFETY: as above.
unsafe impl Sync for CudaKernel {}

impl Drop for CudaKernel {
    fn drop(&mut self) {
        let module = self.module;
        let _ = self.cx.run(|api| {
            // SAFETY: the module came from `load` and is unloaded once, in its context.
            check(unsafe { (api.module_unload)(module) })
        });
    }
}

/// Events, destroyed on drop.
#[derive(Debug)]
struct Events {
    cx: Arc<Context>,
    events: Vec<CUevent>,
}

// SAFETY: event handles may be used from any thread under their context.
unsafe impl Send for Events {}

impl Events {
    /// Creates an event with `flags` and records it on the stream.
    fn record(&mut self, flags: u32) -> Result<CUevent, Error> {
        let stream = self.cx.stream;
        let event = self.cx.run(|api| {
            let mut event: CUevent = null_mut();
            // SAFETY: the driver writes one handle.
            check(unsafe { (api.event_create)(&mut event, flags) })?;
            // SAFETY: the event and the stream belong to the current context.
            let recorded = check(unsafe { (api.event_record)(event, stream) });
            if let Err(error) = recorded {
                // SAFETY: the event was created above and is destroyed once.
                unsafe { (api.event_destroy)(event) };
                return Err(error);
            }
            Ok(event)
        })?;
        self.events.push(event);
        Ok(event)
    }
}

impl Drop for Events {
    fn drop(&mut self) {
        let events = core::mem::take(&mut self.events);
        let _ = self.cx.run(|api| {
            for event in events {
                // SAFETY: each event came from `record` and is destroyed once, in its context.
                // The driver defers the release of an event still pending on the stream.
                unsafe { (api.event_destroy)(event) };
            }
            Ok(())
        });
    }
}

/// Work being recorded. Operations start on the stream as soon as they are recorded.
#[derive(Debug)]
pub struct CudaBatch {
    marks: Events,
}

/// Submitted work: its timestamps and the event that marks its end.
#[derive(Debug)]
pub struct CudaPending {
    marks: Events,
    end: Events,
}

impl CudaPending {
    fn end(&self) -> CUevent {
        self.end.events.first().copied().unwrap_or(null_mut())
    }
}

impl Gpu for CudaDevice {
    type Buffer = CudaBuffer;
    type Kernel = CudaKernel;
    type Batch = CudaBatch;
    type Pending = CudaPending;

    fn name(&self) -> &str {
        &self.name
    }

    fn alloc(&self, bytes: usize, memory: Memory) -> Result<CudaBuffer, Error> {
        let size = bytes.max(4);
        let (address, host) = self.cx.run(|api| match memory {
            Memory::Device => {
                let mut address: CUdeviceptr = 0;
                // SAFETY: the driver writes one address.
                check(unsafe { (api.mem_alloc)(&mut address, size) })?;
                Ok((address, null_mut()))
            }
            Memory::Host => {
                let mut host: *mut c_void = null_mut();
                // SAFETY: the driver writes one pointer to `size` pinned, mapped bytes.
                check(unsafe { (api.mem_host_alloc)(&mut host, size, CU_MEMHOSTALLOC_DEVICEMAP) })?;
                let mut address: CUdeviceptr = 0;
                // SAFETY: `host` is a mapped allocation of this context; flags must be zero.
                let mapped =
                    check(unsafe { (api.mem_host_get_device_pointer)(&mut address, host, 0) });
                if let Err(error) = mapped {
                    // SAFETY: allocated above, freed once.
                    unsafe { (api.mem_free_host)(host) };
                    return Err(error);
                }
                Ok((address, host.cast::<u8>()))
            }
        })?;
        Ok(CudaBuffer {
            cx: Arc::clone(&self.cx),
            address,
            host,
            size,
        })
    }

    /// Loads the kernel's PTX. The driver compiles it for this GPU on first load and caches the
    /// result.
    fn load(&self, kernel: &Kernel) -> Result<CudaKernel, Error> {
        let (module, function) = self.cx.run(|api| {
            let mut module: CUmodule = null_mut();
            // SAFETY: the PTX is NUL-terminated (`Kernel::ptx`).
            check(unsafe { (api.module_load_data)(&mut module, kernel.ptx.as_ptr().cast()) })?;
            let mut function: CUfunction = null_mut();
            // SAFETY: the module is loaded and the name is NUL-terminated.
            let found = check(unsafe {
                (api.module_get_function)(&mut function, module, kernel.name.as_ptr())
            });
            if let Err(error) = found {
                // SAFETY: loaded above, unloaded once.
                unsafe { (api.module_unload)(module) };
                return Err(error);
            }
            Ok((module, function))
        })?;
        Ok(CudaKernel {
            cx: Arc::clone(&self.cx),
            module,
            function,
            group: kernel.group,
        })
    }

    fn batch(&self) -> Result<CudaBatch, Error> {
        Ok(CudaBatch {
            marks: Events {
                cx: Arc::clone(&self.cx),
                events: Vec::new(),
            },
        })
    }

    fn copy(
        &self,
        _batch: &mut CudaBatch,
        from: &CudaBuffer,
        from_offset: usize,
        to: &CudaBuffer,
        to_offset: usize,
        bytes: usize,
    ) -> Result<(), Error> {
        if !fits(from_offset, bytes, from.size) || !fits(to_offset, bytes, to.size) {
            return Err(Error::OutOfBounds);
        }
        let stream = self.cx.stream;
        self.cx.run(|api| {
            // SAFETY: both ranges lie inside their allocations (checked above). The addresses
            // are unified: the driver tells host from device memory itself.
            check(unsafe {
                (api.memcpy_async)(
                    to.address + to_offset as u64,
                    from.address + from_offset as u64,
                    bytes,
                    stream,
                )
            })
        })
    }

    fn fill(
        &self,
        _batch: &mut CudaBatch,
        buffer: &CudaBuffer,
        offset: usize,
        bytes: usize,
        value: u32,
    ) -> Result<(), Error> {
        if !offset.is_multiple_of(4) || !bytes.is_multiple_of(4) {
            return Err(Error::Unaligned);
        }
        if !fits(offset, bytes, buffer.size) {
            return Err(Error::OutOfBounds);
        }
        let stream = self.cx.stream;
        self.cx.run(|api| {
            // SAFETY: the range lies inside the allocation and is word-aligned (checked above).
            check(unsafe {
                (api.memset_d32_async)(buffer.address + offset as u64, value, bytes / 4, stream)
            })
        })
    }

    fn dispatch<P: KernelParams>(
        &self,
        _batch: &mut CudaBatch,
        kernel: &CudaKernel,
        groups: [u32; 3],
        params: &P,
    ) -> Result<(), Error> {
        let stream = self.cx.stream;
        let mut args = [(params as *const P).cast_mut().cast::<c_void>()];
        let [x, y, z] = kernel.group;
        self.cx.run(|api| {
            // SAFETY: every kernel takes exactly one parameter, a struct laid out as `P`
            // (`KernelParams`); the driver copies it before returning.
            check(unsafe {
                (api.launch_kernel)(
                    kernel.function,
                    groups[0],
                    groups[1],
                    groups[2],
                    x,
                    y,
                    z,
                    0,
                    stream,
                    args.as_mut_ptr(),
                    null_mut(),
                )
            })
        })
    }

    fn timestamp(&self, batch: &mut CudaBatch) -> Result<(), Error> {
        batch.marks.record(CU_EVENT_DEFAULT).map(|_| ())
    }

    fn submit(&self, batch: CudaBatch) -> Result<CudaPending, Error> {
        let mut end = Events {
            cx: Arc::clone(&self.cx),
            events: Vec::new(),
        };
        // Waiting on the end blocks the thread rather than spinning: the host should not compete
        // with a game for a CPU core while the GPU works.
        end.record(CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING)?;
        Ok(CudaPending {
            marks: batch.marks,
            end,
        })
    }

    fn wait(&self, pending: &CudaPending) -> Result<(), Error> {
        let end = pending.end();
        self.cx.run(|api| {
            // SAFETY: the event was recorded on this context's stream.
            check(unsafe { (api.event_synchronize)(end) })
        })
    }

    fn done(&self, pending: &CudaPending) -> Result<bool, Error> {
        let end = pending.end();
        self.cx.run(|api| {
            // SAFETY: the event was recorded on this context's stream.
            match unsafe { (api.event_query)(end) } {
                CUDA_SUCCESS => Ok(true),
                CUDA_ERROR_NOT_READY => Ok(false),
                status => Err(CudaError(status)),
            }
        })
    }

    fn timestamps(&self, pending: &CudaPending) -> Result<Vec<u64>, Error> {
        let events = &pending.marks.events;
        let Some(&first) = events.first() else {
            return Ok(Vec::new());
        };
        self.cx.run(|api| {
            events
                .iter()
                .map(|&event| {
                    let mut ms = 0f32;
                    // SAFETY: both events were recorded with timing on this context's stream.
                    check(unsafe { (api.event_elapsed_time)(&mut ms, first, event) })?;
                    Ok(milliseconds_to_ns(ms))
                })
                .collect()
        })
    }
}

/// CUDA reports elapsed time as fractional milliseconds, with a resolution of about half a
/// microsecond.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a nonnegative duration far below 2^64 ns"
)]
fn milliseconds_to_ns(ms: f32) -> u64 {
    (f64::from(ms) * 1e6).round().max(0.0) as u64
}
