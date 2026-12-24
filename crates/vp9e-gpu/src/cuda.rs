//! The CUDA runtime: one context on one device, and one stream at the highest priority the
//! context allows (D10). All work runs on that stream, in order.
//!
//! A batch's work is not launched as it is recorded: the batch captures it on a stream of its
//! own into a graph, and `submit` launches the graph on the stream as one executable graph. The
//! context keeps an executable graph for each shape of batch (the kinds of its operations, in
//! order, and a texture copy's parameters, which no update can change) and updates it with each
//! new batch of that shape, which costs a fraction of making one. Launched one at a time, a 1080p
//! P frame's kernels took an RTX 5060 0.5-0.7 ms longer (D74).
//!
//! Every object holds the context. Each driver call makes it current for its duration and then
//! restores whatever was current before, so the runtime can share threads with a host
//! application's own CUDA work.
//!
//! The driver reserves each thread's stack (its local memory) for every thread the device can
//! hold at once, for as long as the context lives: 1 KiB a thread by default, 44 MiB on a 30-SM
//! GPU. The context starts with none and grows it as kernels load, to the most any of them needs,
//! so that no launch has to grow it.

use core::ffi::{CStr, c_char, c_void};
use core::ptr::{null, null_mut};
use core::time::Duration;
use std::sync::{Arc, Mutex, PoisonError};

use windows_sys::Win32::Foundation::{
    CloseHandle, GetLastError, HANDLE, WAIT_OBJECT_0, WAIT_TIMEOUT,
};
use windows_sys::Win32::System::Threading::{
    CreateEventW, INFINITE, ResetEvent, SetEvent, WaitForSingleObject,
};

use vp9e_kernels::{Kernel, KernelParams};
use vp9e_sys::cuda::extra::{
    CU_EVENT_RECORD_EXTERNAL, CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_RESOURCE,
    CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D11_FENCE, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
    CU_MEMHOSTALLOC_DEVICEMAP, CU_STREAM_CAPTURE_MODE_RELAXED, CUDA_ERROR_NO_DEVICE,
    CUDA_EXTERNAL_MEMORY_DEDICATED, CUgraph, CUgraphExec, CUgraphExecUpdateResultInfo,
};
use vp9e_sys::cuda::{Api, Cuda, CudaError, check};
use vp9e_sys::ffi::windows::cuda::*;

use crate::{DeviceInfo, Error, Gpu, GpuBuffer, Memory, TextureFormat, Vendor, fits, texture_rows};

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
    /// The stack each thread has: the most local memory any loaded kernel uses.
    stack: Mutex<usize>,
    /// Event sets that batches handed back, for the next ones.
    events: Mutex<Vec<EventSet>>,
    /// Streams that batches captured their work on, for the next ones.
    captures: Mutex<Vec<CUstream>>,
    /// Executable graphs and the shape of batch each was made for, the most recently launched
    /// first; `GRAPHS` at most.
    graphs: Mutex<Vec<(u64, CUgraphExec)>>,
}

/// The executable graphs a context keeps: one for each shape a session's frames take (a texture
/// input's frames, one for each texture and frame slot, with and without the copy of a frame kept
/// for recovery), beside the one-off shapes its setup passes through.
const GRAPHS: usize = 32;

// SAFETY: driver API calls are thread-safe, and every call makes the context current around
// itself (`Context::run`), so the handles may be used from any thread.
unsafe impl Send for Context {}
// SAFETY: as above.
unsafe impl Sync for Context {}

/// The local memory each thread of `function` uses, in bytes.
fn local_size(api: &Api, function: CUfunction) -> Result<usize, CudaError> {
    let mut bytes = 0;
    // SAFETY: the driver writes one int.
    check(unsafe {
        (api.func_get_attribute)(&mut bytes, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, function)
    })?;
    Ok(usize::try_from(bytes).unwrap_or(0))
}

impl Context {
    /// Grows each thread's stack to what `function` needs, if that is more than it has.
    fn reserve_stack(&self, function: CUfunction) -> Result<(), Error> {
        let mut stack = self.stack.lock().unwrap_or_else(PoisonError::into_inner);
        self.run(|api| {
            let needed = local_size(api, function)?;
            if needed > *stack {
                // SAFETY: a limit of the current context; the driver waits for work in flight.
                check(unsafe { (api.ctx_set_limit)(CU_LIMIT_STACK_SIZE, needed) })?;
                *stack = needed;
            }
            Ok(())
        })
    }

    /// A set of events for a batch: one an earlier batch handed back, or a new, empty one.
    fn take_events(&self) -> EventSet {
        let mut free = self.events.lock().unwrap_or_else(PoisonError::into_inner);
        free.pop().unwrap_or(EventSet {
            marks: Vec::new(),
            used: 0,
            end: null_mut(),
            done: null_mut(),
        })
    }

    /// Takes back a batch's events. An event may be recorded again while an earlier recording of
    /// it is pending, so the batch's work need not be done.
    fn give_events(&self, mut set: EventSet) {
        set.used = 0;
        let mut free = self.events.lock().unwrap_or_else(PoisonError::into_inner);
        free.push(set);
    }

    /// Records `event`, creating it with `flags` first if it is null: as a node of the graph a
    /// batch captures on `capture`, or else on the stream.
    fn record(
        &self,
        event: &mut CUevent,
        flags: u32,
        capture: Option<CUstream>,
    ) -> Result<(), Error> {
        let stream = self.stream;
        self.run(|api| {
            if event.is_null() {
                // SAFETY: the driver writes one handle.
                check(unsafe { (api.event_create)(event, flags) })?;
            }
            match capture {
                // SAFETY: the event and the capturing stream belong to the current context.
                Some(capture) => check(unsafe {
                    (api.event_record_with_flags)(*event, capture, CU_EVENT_RECORD_EXTERNAL)
                }),
                // SAFETY: the event and the stream belong to the current context.
                None => check(unsafe { (api.event_record)(*event, stream) }),
            }
        })
    }

    /// A stream for a batch to capture its work on: one an earlier batch handed back, or a new
    /// one.
    fn take_capture(&self) -> Result<CUstream, Error> {
        let free = self
            .captures
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop();
        if let Some(stream) = free {
            return Ok(stream);
        }
        self.run(|api| {
            let mut stream: CUstream = null_mut();
            // SAFETY: creates a stream in the current context. Nothing runs on it, so its
            // priority does not matter; non-blocking, as the stream is, so that a capture never
            // depends on the context's default stream.
            check(unsafe {
                (api.stream_create_with_priority)(&mut stream, CU_STREAM_NON_BLOCKING, 0)
            })?;
            Ok(stream)
        })
    }

    /// Ends the capture on `capture`, a batch's stream, and takes the stream back; returns the
    /// graph of the work captured.
    fn end_capture(&self, capture: CUstream) -> Result<CUgraph, Error> {
        let graph = self.run(|api| {
            let mut graph: CUgraph = null_mut();
            // SAFETY: the stream belongs to the current context and is capturing. Even when the
            // capture fails, it ends.
            check(unsafe { (api.stream_end_capture)(capture, &mut graph) })?;
            Ok(graph)
        });
        self.captures
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(capture);
        graph
    }

    /// Runs `graph`, a batch's work of `shape`, on the stream, and destroys it.
    fn launch(&self, graph: CUgraph, shape: u64) -> Result<(), Error> {
        let stream = self.stream;
        // Held until the launch: an executable graph runs as it was last updated, and is not to
        // be used from two threads at once.
        let mut graphs = self.graphs.lock().unwrap_or_else(PoisonError::into_inner);
        self.run(|api| {
            let exec = executable(api, &mut graphs, graph, shape);
            // SAFETY: the capture made the graph, destroyed here once; an executable graph does
            // not need the graph it was made or updated from.
            unsafe { (api.graph_destroy)(graph) };
            // SAFETY: the executable graph and the stream belong to the current context.
            check(unsafe { (api.graph_launch)(exec?, stream) })
        })
    }

    /// Destroys the executable graphs kept, before a kernel, a texture or a fence that they may
    /// name goes: the driver may give its handle to the next one made, which an update could not
    /// tell from it.
    fn forget_graphs(&self) {
        let mut graphs = self.graphs.lock().unwrap_or_else(PoisonError::into_inner);
        let _ = self.run(|api| {
            for (_, exec) in graphs.drain(..) {
                // SAFETY: `executable` made it, and it is destroyed once; a launch in flight frees
                // it when it ends.
                unsafe { (api.graph_exec_destroy)(exec) };
            }
            Ok(())
        });
    }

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

/// The executable graph to run `graph`, a batch's work of `shape`, as: the one kept for that
/// shape, updated to it, or a new one, which then goes first in `graphs`. The last of more than
/// `GRAPHS` is destroyed.
fn executable(
    api: &Api,
    graphs: &mut Vec<(u64, CUgraphExec)>,
    graph: CUgraph,
    shape: u64,
) -> Result<CUgraphExec, CudaError> {
    let kept = graphs.iter().position(|&(kept, _)| kept == shape);
    let mut exec = kept.map_or(null_mut(), |index| graphs.remove(index).1);
    if !exec.is_null() {
        let mut info = CUgraphExecUpdateResultInfo {
            result: 0,
            errorNode: null_mut(),
            errorFromNode: null_mut(),
        };
        // SAFETY: both belong to the current context, and the driver writes the information.
        // Launches in flight keep the parameters they had.
        if unsafe { (api.graph_exec_update)(exec, graph, &mut info) } != CUDA_SUCCESS {
            // A change an update cannot make that the shape does not hold, such as the memory a
            // copy reads from moving to another kind.
            // SAFETY: made here and destroyed once; a launch in flight frees it when it ends.
            unsafe { (api.graph_exec_destroy)(exec) };
            exec = null_mut();
        }
    }
    if exec.is_null() {
        // SAFETY: the driver writes one handle; no flags.
        check(unsafe { (api.graph_instantiate)(&mut exec, graph, 0) })?;
    }
    graphs.insert(0, (shape, exec));
    if graphs.len() > GRAPHS
        && let Some((_, last)) = graphs.pop()
    {
        // SAFETY: as above.
        unsafe { (api.graph_exec_destroy)(last) };
    }
    Ok(exec)
}

impl Drop for Context {
    fn drop(&mut self) {
        let api = &self.cuda.api;
        let sets = core::mem::take(
            self.events
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner),
        );
        let captures = core::mem::take(
            self.captures
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner),
        );
        let graphs = core::mem::take(
            self.graphs
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner),
        );
        // SAFETY: every buffer, kernel, batch and pending result holds this context, so none is
        // left; the executable graphs, the events, the streams and the context are destroyed
        // once each, all but the context while it is current.
        unsafe {
            if !self.stream.is_null() && (api.ctx_push_current)(self.context) == CUDA_SUCCESS {
                for &(_, exec) in &graphs {
                    (api.graph_exec_destroy)(exec);
                }
                for &capture in &captures {
                    (api.stream_destroy)(capture);
                }
                for set in &sets {
                    for &event in set.marks.iter().chain([&set.end]) {
                        if !event.is_null() {
                            (api.event_destroy)(event);
                        }
                    }
                    if !set.done.is_null() {
                        CloseHandle(set.done);
                    }
                }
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
    /// The devices the driver reports, in ordinal order, without opening any. A machine without
    /// NVIDIA's driver, or with the driver and no device, has none.
    pub fn devices() -> Result<Vec<DeviceInfo>, Error> {
        let cuda = match Cuda::load() {
            Ok(cuda) => cuda,
            Err(vp9e_sys::LoadError::Missing(_)) => return Ok(Vec::new()),
            Err(e) => return Err(e.into()),
        };
        let api = &cuda.api;
        // SAFETY: the flags must be zero.
        match unsafe { (api.init)(0) } {
            CUDA_ERROR_NO_DEVICE => return Ok(Vec::new()),
            status => check(status)?,
        }
        let mut count = 0;
        // SAFETY: the driver writes one int.
        check(unsafe { (api.device_get_count)(&mut count) })?;
        (0..count)
            .map(|ordinal| {
                let mut device: CUdevice = 0;
                // SAFETY: the driver writes one handle.
                check(unsafe { (api.device_get)(&mut device, ordinal) })?;
                let mut name = [0 as c_char; 256];
                // SAFETY: the buffer's length is passed with it.
                check(unsafe { (api.device_get_name)(name.as_mut_ptr(), 256, device) })?;
                let (mut luid, mut mask) = ([0 as c_char; 8], 0);
                // SAFETY: the driver writes 8 bytes and one int; a device outside WDDM has no LUID.
                let found = unsafe { (api.device_get_luid)(luid.as_mut_ptr(), &mut mask, device) };
                Ok(DeviceInfo {
                    // SAFETY: the driver NUL-terminates the name within the buffer.
                    name: unsafe { CStr::from_ptr(name.as_ptr()) }
                        .to_string_lossy()
                        .into_owned(),
                    luid: (found == CUDA_SUCCESS)
                        .then(|| luid.map(|byte| u8::from_ne_bytes(byte.to_ne_bytes()))),
                })
            })
            .collect()
    }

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
            stack: Mutex::new(0),
            events: Mutex::new(Vec::new()),
            captures: Mutex::new(Vec::new()),
            graphs: Mutex::new(Vec::new()),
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
        cx.run(|api| {
            // SAFETY: a limit of the current context, before any work.
            check(unsafe { (api.ctx_set_limit)(CU_LIMIT_STACK_SIZE, 0) })
        })?;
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

    unsafe fn host_bytes(&self, offset: usize, len: usize) -> Result<&[u8], Error> {
        if self.host.is_null() {
            return Err(Error::NotHostMemory);
        }
        if !fits(offset, len, self.size) {
            return Err(Error::OutOfBounds);
        }
        // SAFETY: the range lies inside the allocation (checked above), which lives as long as
        // `self`, and nothing writes it while the slice lives (the caller's contract).
        Ok(unsafe { core::slice::from_raw_parts(self.host.add(offset), len) })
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
        self.cx.forget_graphs();
        let module = self.module;
        let _ = self.cx.run(|api| {
            // SAFETY: the module came from `load` and is unloaded once, in its context.
            check(unsafe { (api.module_unload)(module) })
        });
    }
}

/// A batch's events: those its timestamps record, `used` of them so far, the one that marks its
/// end, and a Win32 event that a host function on the stream sets just before it, for waits
/// with a timeout, which the driver's events lack. The two ends are null until first made. The
/// context keeps them from batch to batch, and destroys them with itself.
#[derive(Debug)]
struct EventSet {
    marks: Vec<CUevent>,
    used: usize,
    end: CUevent,
    done: HANDLE,
}

/// Sets the Win32 event `done` (`cuLaunchHostFunc`'s callback, on a thread of the driver's).
unsafe extern "system" fn set_done(done: *mut c_void) {
    // SAFETY: `done` is the event of a set whose pending result waits for this call before the
    // set is used again or destroyed.
    unsafe { SetEvent(done) };
}

// SAFETY: event handles may be used from any thread under their context.
unsafe impl Send for EventSet {}

/// Work being recorded, captured into a graph that runs once the batch is submitted.
#[derive(Debug)]
pub struct CudaBatch {
    cx: Arc<Context>,
    /// The stream capturing the work; null once the capture has ended.
    capture: CUstream,
    /// The kinds of the operations captured so far, in order, and those of their parameters
    /// that an update cannot change, hashed (FNV-1a).
    shape: u64,
    /// Taken by `submit`.
    events: Option<EventSet>,
    /// The fence to set once the batch's work is done, which `submit` queues after it.
    signal: Option<(CUexternalSemaphore, u64)>,
}

/// The kinds of operation a batch's graph is made of, as its shape counts them.
#[derive(Debug, Clone, Copy)]
enum Operation {
    Copy = 1,
    Fill,
    Dispatch,
    Timestamp,
    CopyTexture,
    WaitFence,
}

impl CudaBatch {
    /// The shape of a batch with no operations.
    const EMPTY: u64 = 0xcbf2_9ce4_8422_2325;

    /// Adds an operation to the batch's shape, with those of its parameters that an update
    /// cannot change.
    fn add(&mut self, operation: Operation, fixed: &[u64]) {
        for &value in [operation as u64].iter().chain(fixed) {
            self.shape = (self.shape ^ value).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

impl Drop for CudaBatch {
    fn drop(&mut self) {
        if !self.capture.is_null() {
            // Never submitted: nothing runs what it captured.
            if let Ok(graph) = self.cx.end_capture(self.capture) {
                let _ = self.cx.run(|api| {
                    // SAFETY: the capture made the graph, destroyed here once.
                    check(unsafe { (api.graph_destroy)(graph) })
                });
            }
        }
        if let Some(set) = self.events.take() {
            self.cx.give_events(set);
        }
    }
}

/// Submitted work: its timestamps and the event that marks its end.
#[derive(Debug)]
pub struct CudaPending {
    cx: Arc<Context>,
    /// Some while the pending result lives.
    events: Option<EventSet>,
}

impl Drop for CudaPending {
    fn drop(&mut self) {
        if let Some(set) = self.events.take() {
            // The host function that sets `done` runs before the end event completes: once the
            // end is reached, nothing will set `done` again until the set is submitted anew.
            let end = set.end;
            let _ = self.cx.run(|api| {
                // SAFETY: the event was recorded on this context's stream.
                check(unsafe { (api.event_synchronize)(end) })
            });
            self.cx.give_events(set);
        }
    }
}

impl CudaPending {
    fn end(&self) -> CUevent {
        self.events.as_ref().map_or(null_mut(), |set| set.end)
    }
}

/// A Direct3D 11 texture imported into the context: an array over its memory.
#[derive(Debug)]
pub struct CudaTexture {
    cx: Arc<Context>,
    memory: CUexternalMemory,
    mipmap: CUmipmappedArray,
    /// The mipmapped array's one level, which belongs to it.
    array: CUarray,
    format: TextureFormat,
    width: u32,
    height: u32,
}

// SAFETY: the handles may be used from any thread under their context.
unsafe impl Send for CudaTexture {}
// SAFETY: as above.
unsafe impl Sync for CudaTexture {}

impl Drop for CudaTexture {
    fn drop(&mut self) {
        self.cx.forget_graphs();
        let (memory, mipmap, stream) = (self.memory, self.mipmap, self.cx.stream);
        let _ = self.cx.run(|api| {
            // SAFETY: the stream belongs to the current context; work queued so far may read the
            // texture.
            let synced = check(unsafe { (api.stream_synchronize)(stream) });
            // SAFETY: both came from `import_texture` and are destroyed once, the array before
            // the memory it maps; a null one was never made.
            unsafe {
                if !mipmap.is_null() {
                    (api.mipmapped_array_destroy)(mipmap);
                }
                if !memory.is_null() {
                    (api.destroy_external_memory)(memory);
                }
            }
            synced
        });
    }
}

/// A Direct3D 11 fence imported into the context.
#[derive(Debug)]
pub struct CudaFence {
    cx: Arc<Context>,
    semaphore: CUexternalSemaphore,
}

// SAFETY: the handle may be used from any thread under its context.
unsafe impl Send for CudaFence {}
// SAFETY: as above.
unsafe impl Sync for CudaFence {}

impl Drop for CudaFence {
    fn drop(&mut self) {
        self.cx.forget_graphs();
        let (semaphore, stream) = (self.semaphore, self.cx.stream);
        let _ = self.cx.run(|api| {
            // SAFETY: as for a texture: work queued so far may wait for or signal the fence.
            let synced = check(unsafe { (api.stream_synchronize)(stream) });
            if !semaphore.is_null() {
                // SAFETY: it came from `import_fence` and is destroyed once.
                unsafe { (api.destroy_external_semaphore)(semaphore) };
            }
            synced
        });
    }
}

impl CudaDevice {
    /// Queues setting `semaphore` to `value` once the work on the stream so far is done.
    fn signal(&self, semaphore: CUexternalSemaphore, value: u64) -> Result<(), Error> {
        let stream = self.cx.stream;
        self.cx.run(|api| {
            // SAFETY: plain data, zero for every field but the value.
            let mut params: CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS = unsafe { core::mem::zeroed() };
            params.params.fence.value = value;
            // SAFETY: the semaphore and the stream belong to the current context.
            check(unsafe { (api.signal_external_semaphores_async)(&semaphore, &params, 1, stream) })
        })
    }

    /// Ends a batch on the stream: the host function that sets `set`'s Win32 event, then the end
    /// event. The stream runs the host function in order, so the end completes only once the
    /// Win32 event is set.
    fn end(&self, set: &mut EventSet) -> Result<(), Error> {
        if set.done.is_null() {
            // SAFETY: a manual-reset event, not set, without a name or security attributes.
            set.done = unsafe { CreateEventW(null(), 1, 0, null()) };
            if set.done.is_null() {
                // SAFETY: reads this thread's last error.
                return Err(Error::Windows(unsafe { GetLastError() }));
            }
        }
        // SAFETY: the event is live, and no host function will set it again: the set's last
        // pending result waited for its end.
        if unsafe { ResetEvent(set.done) } == 0 {
            // SAFETY: reads this thread's last error.
            return Err(Error::Windows(unsafe { GetLastError() }));
        }
        let (stream, done) = (self.cx.stream, set.done);
        self.cx.run(|api| {
            // SAFETY: the stream belongs to the current context; the callback takes the event,
            // which outlives the call (see `set_done`).
            check(unsafe { (api.launch_host_func)(stream, Some(set_done), done) })
        })?;
        // Waiting on the end blocks the thread rather than spinning: the host should not compete
        // with a game for a CPU core while the GPU works.
        self.cx.record(
            &mut set.end,
            CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING,
            None,
        )
    }
}

impl Gpu for CudaDevice {
    type Buffer = CudaBuffer;
    type Kernel = CudaKernel;
    type Batch = CudaBatch;
    type Pending = CudaPending;
    type Texture = CudaTexture;
    type Fence = CudaFence;

    fn name(&self) -> &str {
        &self.name
    }

    fn vendor(&self) -> Vendor {
        Vendor::Nvidia
    }

    fn caches_host_memory(&self) -> bool {
        false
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
        let kernel = CudaKernel {
            cx: Arc::clone(&self.cx),
            module,
            function,
            group: kernel.group,
        };
        self.cx.reserve_stack(function)?;
        Ok(kernel)
    }

    fn batch(&self) -> Result<CudaBatch, Error> {
        let capture = self.cx.take_capture()?;
        let begun = self.cx.run(|api| {
            // SAFETY: the stream belongs to the current context and is not capturing: a batch
            // ends its capture before the stream is handed back. Relaxed: the capture bars no
            // thread from any call, so the host application's CUDA work is not affected.
            check(unsafe { (api.stream_begin_capture)(capture, CU_STREAM_CAPTURE_MODE_RELAXED) })
        });
        if let Err(error) = begun {
            self.cx
                .captures
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(capture);
            return Err(error);
        }
        Ok(CudaBatch {
            cx: Arc::clone(&self.cx),
            capture,
            shape: CudaBatch::EMPTY,
            events: Some(self.cx.take_events()),
            signal: None,
        })
    }

    fn copy(
        &self,
        batch: &mut CudaBatch,
        from: &CudaBuffer,
        from_offset: usize,
        to: &CudaBuffer,
        to_offset: usize,
        bytes: usize,
    ) -> Result<(), Error> {
        if !fits(from_offset, bytes, from.size) || !fits(to_offset, bytes, to.size) {
            return Err(Error::OutOfBounds);
        }
        let stream = batch.capture;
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
        })?;
        batch.add(Operation::Copy, &[]);
        Ok(())
    }

    fn fill(
        &self,
        batch: &mut CudaBatch,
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
        let stream = batch.capture;
        self.cx.run(|api| {
            // SAFETY: the range lies inside the allocation and is word-aligned (checked above).
            check(unsafe {
                (api.memset_d32_async)(buffer.address + offset as u64, value, bytes / 4, stream)
            })
        })?;
        batch.add(Operation::Fill, &[]);
        Ok(())
    }

    fn dispatch<P: KernelParams>(
        &self,
        batch: &mut CudaBatch,
        kernel: &CudaKernel,
        groups: [u32; 3],
        params: &P,
    ) -> Result<(), Error> {
        let stream = batch.capture;
        let mut args = [(params as *const P).cast_mut().cast::<c_void>()];
        let [x, y, z] = kernel.group;
        self.cx.run(|api| {
            // SAFETY: every kernel takes exactly one parameter, a struct laid out as `P`
            // (`KernelParams`); the driver copies it into the graph before returning.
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
        })?;
        batch.add(Operation::Dispatch, &[]);
        Ok(())
    }

    fn timestamp(&self, batch: &mut CudaBatch) -> Result<(), Error> {
        let set = batch.events.as_mut().ok_or(Error::OutOfBounds)?;
        if set.used == set.marks.len() {
            set.marks.push(null_mut());
        }
        let event = set.marks.get_mut(set.used).ok_or(Error::OutOfBounds)?;
        self.cx
            .record(event, CU_EVENT_DEFAULT, Some(batch.capture))?;
        set.used += 1;
        batch.add(Operation::Timestamp, &[]);
        Ok(())
    }

    fn submit(&self, mut batch: CudaBatch) -> Result<CudaPending, Error> {
        let capture = core::mem::replace(&mut batch.capture, null_mut());
        self.cx.launch(self.cx.end_capture(capture)?, batch.shape)?;
        let signalled = match batch.signal.take() {
            Some((semaphore, value)) => self.signal(semaphore, value),
            None => Ok(()),
        };
        let mut set = batch.events.take().ok_or(Error::OutOfBounds)?;
        let ended = self.end(&mut set);
        let pending = CudaPending {
            cx: Arc::clone(&self.cx),
            events: Some(set),
        };
        signalled?;
        ended.map(|()| pending)
    }

    fn wait(&self, pending: &CudaPending) -> Result<(), Error> {
        let end = pending.end();
        self.cx.run(|api| {
            // SAFETY: the event was recorded on this context's stream.
            check(unsafe { (api.event_synchronize)(end) })
        })
    }

    fn wait_timeout(&self, pending: &CudaPending, timeout: Duration) -> Result<bool, Error> {
        let done = pending.events.as_ref().map_or(null_mut(), |set| set.done);
        if done.is_null() {
            return Err(Error::OutOfBounds);
        }
        let ms = if timeout == Duration::MAX {
            INFINITE
        } else {
            // Rounded up, so a short wait is a wait, below INFINITE.
            let ms = timeout.as_nanos().div_ceil(1_000_000);
            u32::try_from(ms).unwrap_or(INFINITE - 1).min(INFINITE - 1)
        };
        // SAFETY: the event lives as long as the pending result.
        match unsafe { WaitForSingleObject(done, ms) } {
            WAIT_OBJECT_0 => Ok(true),
            WAIT_TIMEOUT => Ok(false),
            // SAFETY: reads this thread's last error.
            _ => Err(Error::Windows(unsafe { GetLastError() })),
        }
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

    fn timestamps(&self, pending: &CudaPending, out: &mut [u64]) -> Result<usize, Error> {
        let Some(set) = &pending.events else {
            return Ok(0);
        };
        let marks = set.marks.get(..set.used).ok_or(Error::OutOfBounds)?;
        let Some(&first) = marks.first() else {
            return Ok(0);
        };
        let out = out.get_mut(..marks.len()).ok_or(Error::OutOfBounds)?;
        self.cx.run(|api| {
            for (time, &event) in out.iter_mut().zip(marks) {
                let mut ms = 0f32;
                // SAFETY: both events were recorded with timing on this context's stream.
                check(unsafe { (api.event_elapsed_time)(&mut ms, first, event) })?;
                *time = milliseconds_to_ns(ms);
            }
            Ok(marks.len())
        })
    }

    unsafe fn import_texture(
        &self,
        handle: *mut c_void,
        width: u32,
        height: u32,
        format: TextureFormat,
    ) -> Result<CudaTexture, Error> {
        let (w, h) = (
            usize::try_from(width).map_err(|_| Error::OutOfBounds)?,
            usize::try_from(height).map_err(|_| Error::OutOfBounds)?,
        );
        // CUDA wants the memory's size, which D3D11 does not report and the driver does not
        // check for a texture, as long as it is not zero: the texture's own bytes.
        let bytes = u64::from(width) * u64::from(height) * format.texel_bytes() as u64;
        let mut texture = CudaTexture {
            cx: Arc::clone(&self.cx),
            memory: null_mut(),
            mipmap: null_mut(),
            array: null_mut(),
            format,
            width,
            height,
        };
        // From here on what is made is the texture's, destroyed on any error.
        self.cx.run(|api| {
            // SAFETY: plain data, zero for every field not set.
            let mut desc: CUDA_EXTERNAL_MEMORY_HANDLE_DESC = unsafe { core::mem::zeroed() };
            desc.type_ = CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_RESOURCE;
            desc.handle.win32.handle = handle;
            desc.size = bytes;
            desc.flags = CUDA_EXTERNAL_MEMORY_DEDICATED;
            // SAFETY: the handle is a D3D11 texture's (the caller's contract); the import does
            // not take it over.
            check(unsafe { (api.import_external_memory)(&mut texture.memory, &desc) })?;
            // SAFETY: plain data, zero for every field not set.
            let mut array: CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC =
                unsafe { core::mem::zeroed() };
            array.arrayDesc.Width = w;
            array.arrayDesc.Height = h;
            (array.arrayDesc.Format, array.arrayDesc.NumChannels) = match format {
                TextureFormat::Bgra8 => (CU_AD_FORMAT_UNSIGNED_INT8, 4),
                // CUDA 12.0 has no array of 10-bit channels: a texel is one word.
                TextureFormat::Rgb10a2 => (CU_AD_FORMAT_UNSIGNED_INT32, 1),
                TextureFormat::Rgba16f => (CU_AD_FORMAT_HALF, 4),
            };
            array.numLevels = 1;
            // SAFETY: the description is the texture's (the caller's contract).
            check(unsafe {
                (api.external_memory_get_mapped_mipmapped_array)(
                    &mut texture.mipmap,
                    texture.memory,
                    &array,
                )
            })?;
            // SAFETY: the mipmapped array has one level.
            check(unsafe { (api.mipmapped_array_get_level)(&mut texture.array, texture.mipmap, 0) })
        })?;
        Ok(texture)
    }

    fn copy_texture(
        &self,
        batch: &mut CudaBatch,
        texture: &CudaTexture,
        buffer: &CudaBuffer,
        offset: usize,
        pitch: usize,
    ) -> Result<(), Error> {
        let (width, height) = (texture.width, texture.height);
        let (row_bytes, rows) =
            texture_rows(texture.format, width, height, offset, pitch, buffer.size)?;
        let stream = batch.capture;
        self.cx.run(|api| {
            // SAFETY: plain data, zero for every field not set.
            let mut copy: CUDA_MEMCPY2D = unsafe { core::mem::zeroed() };
            copy.srcMemoryType = CU_MEMORYTYPE_ARRAY;
            copy.srcArray = texture.array;
            copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
            copy.dstDevice = buffer.address + offset as u64;
            copy.dstPitch = pitch;
            copy.WidthInBytes = row_bytes;
            copy.Height = rows;
            // SAFETY: the rows lie inside the buffer (checked above), and the array is the
            // texture's, of that many rows of that many bytes.
            check(unsafe { (api.memcpy_2d_async)(&copy, stream) })
        })?;
        // The driver updates no copy out of an array, so the copy's every parameter is part of
        // the shape: each texture and destination has an executable graph of its own.
        let fixed = [
            texture.array as u64,
            buffer.address + offset as u64,
            pitch as u64,
        ];
        batch.add(Operation::CopyTexture, &fixed);
        Ok(())
    }

    unsafe fn import_fence(&self, handle: *mut c_void) -> Result<CudaFence, Error> {
        let mut fence = CudaFence {
            cx: Arc::clone(&self.cx),
            semaphore: null_mut(),
        };
        self.cx.run(|api| {
            // SAFETY: plain data, zero for every field not set.
            let mut desc: CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC = unsafe { core::mem::zeroed() };
            desc.type_ = CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D11_FENCE;
            desc.handle.win32.handle = handle;
            // SAFETY: the handle is a D3D11 fence's (the caller's contract); the import does not
            // take it over.
            check(unsafe { (api.import_external_semaphore)(&mut fence.semaphore, &desc) })
        })?;
        Ok(fence)
    }

    fn wait_fence(
        &self,
        batch: &mut CudaBatch,
        fence: &CudaFence,
        value: u64,
    ) -> Result<(), Error> {
        let stream = batch.capture;
        self.cx.run(|api| {
            // SAFETY: plain data, zero for every field but the value.
            let mut params: CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS = unsafe { core::mem::zeroed() };
            params.params.fence.value = value;
            // SAFETY: the semaphore and the stream belong to the current context.
            check(unsafe {
                (api.wait_external_semaphores_async)(&fence.semaphore, &params, 1, stream)
            })
        })?;
        batch.add(Operation::WaitFence, &[]);
        Ok(())
    }

    fn signal_fence(
        &self,
        batch: &mut CudaBatch,
        fence: &CudaFence,
        value: u64,
    ) -> Result<(), Error> {
        if batch.signal.is_some() {
            return Err(Error::Unsupported);
        }
        batch.signal = Some((fence.semaphore, value));
        Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;
    use vp9e_kernels::{inter_sb, smoke};

    fn stack(gpu: &CudaDevice) -> usize {
        gpu.cx
            .run(|api| {
                let mut bytes = 0;
                // SAFETY: the driver writes one size.
                check(unsafe { (api.ctx_get_limit)(&mut bytes, CU_LIMIT_STACK_SIZE) })?;
                Ok(bytes)
            })
            .unwrap()
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn each_thread_gets_the_stack_of_the_hungriest_loaded_kernel() {
        let gpu = CudaDevice::open(0).unwrap();
        assert_eq!(stack(&gpu), 0);
        let candidates = gpu.load(&inter_sb::CANDIDATES).unwrap();
        let needed = gpu
            .cx
            .run(|api| local_size(api, candidates.function))
            .unwrap();
        assert!(needed > 0);
        // The driver may round the limit up, at most to a multiple of 16 bytes.
        let reserved = stack(&gpu);
        assert!(
            (needed..=needed.next_multiple_of(16)).contains(&reserved),
            "{reserved} bytes reserved for {needed}"
        );
        // The smoke kernel needs none, which leaves the stack as it is.
        let _smoke = gpu.load(&smoke::KERNEL).unwrap();
        assert_eq!(stack(&gpu), reserved);
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn batches_of_one_shape_update_one_executable_graph() {
        let gpu = CudaDevice::open(0).unwrap();
        let (device, host) = (
            gpu.alloc(64, Memory::Device).unwrap(),
            gpu.alloc(64, Memory::Host).unwrap(),
        );
        let graphs = || gpu.cx.graphs.lock().unwrap().clone();
        // `fills` fills of `value`, then a copy out: a shape for each count of fills.
        let run = |fills: u32, value: u32| {
            let mut batch = gpu.batch().unwrap();
            for _ in 0..fills {
                gpu.fill(&mut batch, &device, 0, 64, value).unwrap();
            }
            gpu.copy(&mut batch, &device, 0, &host, 0, 64).unwrap();
            gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
            let mut out = [0; 64];
            host.read(0, &mut out).unwrap();
            let words = out.as_chunks::<4>().0;
            assert!(
                words.iter().all(|&word| u32::from_le_bytes(word) == value),
                "{fills} fills of {value}"
            );
        };
        run(1, 0);
        let one = graphs()[0];
        for value in 1..4 {
            run(2, value + 10);
            run(1, value);
            // The batch's own values, through the same executable graph, updated.
            assert_eq!(graphs()[0], one);
        }
        assert_eq!(graphs().len(), 2);
        for fills in (3..).take(GRAPHS) {
            run(fills, fills);
        }
        assert_eq!(graphs().len(), GRAPHS);
        // None outlives a kernel it may run: the next one loaded may get its handle.
        drop(gpu.load(&smoke::KERNEL).unwrap());
        assert!(graphs().is_empty());
        run(1, 1);
    }
}
