//! The GPU runtimes: CUDA on NVIDIA and Vulkan everywhere, running the same kernels from
//! `vp9e-kernels`, behind one trait, [`Gpu`], that the encoder is written against.

#[cfg(windows)]
pub mod cuda;
#[cfg(windows)]
pub mod vulkan;

use core::fmt;
use core::time::Duration;

use vp9e_kernels::{Kernel, KernelParams};

/// Where a buffer lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Memory {
    /// GPU memory. The host reaches it only through copies.
    Device,
    /// Pinned host memory: the host reads and writes it directly, and the GPU across the bus,
    /// with copies or from kernels. Uploads, and results read back without another copy.
    Host,
}

/// A GPU the encoder runs on.
///
/// Work is recorded into a [`Gpu::Batch`] and runs in the order recorded; batches run in the
/// order submitted. Each operation sees the complete results of everything before it. Submitting
/// returns a [`Gpu::Pending`], which the host waits on before it reads results. A batch's
/// resources outlive it: dropping its pending result hands them back to the runtime for the next
/// batch, so a steady stream of batches allocates nothing.
///
/// Some runtimes start recorded work before the batch is submitted, so dropping a batch does not
/// cancel it.
pub trait Gpu {
    type Buffer: GpuBuffer;
    type Kernel;
    type Batch;
    type Pending;

    /// The device's name, as its driver reports it.
    fn name(&self) -> &str;

    /// Allocates `bytes` (at least 4) of `memory`.
    fn alloc(&self, bytes: usize, memory: Memory) -> Result<Self::Buffer, Error>;

    /// Loads a compiled kernel.
    fn load(&self, kernel: &Kernel) -> Result<Self::Kernel, Error>;

    /// Starts recording work.
    fn batch(&self) -> Result<Self::Batch, Error>;

    /// Copies `bytes` from `from` at `from_offset` to `to` at `to_offset`. The ranges must not
    /// overlap.
    fn copy(
        &self,
        batch: &mut Self::Batch,
        from: &Self::Buffer,
        from_offset: usize,
        to: &Self::Buffer,
        to_offset: usize,
        bytes: usize,
    ) -> Result<(), Error>;

    /// Sets each 32-bit word of `bytes` at `offset` to `value`; both are multiples of 4.
    fn fill(
        &self,
        batch: &mut Self::Batch,
        buffer: &Self::Buffer,
        offset: usize,
        bytes: usize,
        value: u32,
    ) -> Result<(), Error>;

    /// Runs `groups` workgroups of `kernel` with `params`.
    fn dispatch<P: KernelParams>(
        &self,
        batch: &mut Self::Batch,
        kernel: &Self::Kernel,
        groups: [u32; 3],
        params: &P,
    ) -> Result<(), Error>;

    /// Records the time at which everything recorded so far has finished.
    fn timestamp(&self, batch: &mut Self::Batch) -> Result<(), Error>;

    /// Submits the batch.
    fn submit(&self, batch: Self::Batch) -> Result<Self::Pending, Error>;

    /// Blocks until the submitted work has finished.
    fn wait(&self, pending: &Self::Pending) -> Result<(), Error>;

    /// Blocks until the submitted work has finished or `timeout` has passed, and returns whether
    /// it has finished. A zero timeout only checks; `Duration::MAX` waits as long as it takes.
    fn wait_timeout(&self, pending: &Self::Pending, timeout: Duration) -> Result<bool, Error>;

    /// Whether the submitted work has finished, without blocking.
    fn done(&self, pending: &Self::Pending) -> Result<bool, Error>;

    /// Writes the time of each timestamp, in nanoseconds after the first, into `out`, once the
    /// work has finished, and returns how many there are; `out` must have room for them all.
    fn timestamps(&self, pending: &Self::Pending, out: &mut [u64]) -> Result<usize, Error>;
}

/// A buffer of either kind of [`Memory`].
pub trait GpuBuffer {
    /// The size in bytes.
    fn size(&self) -> usize;

    /// The address kernels take for it.
    fn address(&self) -> u64;

    fn memory(&self) -> Memory;

    /// Copies `data` into a host buffer at `offset`. No GPU work in flight may use the range.
    fn write(&self, offset: usize, data: &[u8]) -> Result<(), Error>;

    /// Copies a host buffer's bytes at `offset` into `out`. No GPU work in flight may write the
    /// range.
    fn read(&self, offset: usize, out: &mut [u8]) -> Result<(), Error>;

    /// A host buffer's `len` bytes at `offset`, in place, without a copy.
    ///
    /// # Safety
    ///
    /// No GPU work in flight, nor any later, may write the range while the slice lives.
    unsafe fn host_bytes(&self, offset: usize, len: usize) -> Result<&[u8], Error>;
}

/// Whether `offset + bytes` fits in `size`.
fn fits(offset: usize, bytes: usize, size: usize) -> bool {
    offset.checked_add(bytes).is_some_and(|end| end <= size)
}

/// Why a GPU operation failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// A driver library is not installed, or lacks an entry point.
    #[cfg(windows)]
    Load(vp9e_sys::LoadError),
    /// The Vulkan loader is not installed.
    VulkanMissing,
    /// A CUDA call failed with this status.
    #[cfg(windows)]
    Cuda(vp9e_sys::cuda::CudaError),
    /// A Vulkan call failed with this result.
    #[cfg(windows)]
    Vulkan(ash::vk::Result),
    /// No device matches the request.
    NoDevice,
    /// No memory type satisfies an allocation.
    NoMemoryType,
    /// A kernel's compiled form is malformed.
    InvalidKernel,
    /// A copy does not fit the buffer.
    OutOfBounds,
    /// A range is not a multiple of 4 bytes, or does not start at one.
    Unaligned,
    /// The host reads and writes only host memory.
    NotHostMemory,
    /// A Windows call failed with this error code.
    Windows(u32),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            #[cfg(windows)]
            Self::Load(error) => write!(f, "{error}"),
            Self::VulkanMissing => f.write_str("the Vulkan loader is not installed"),
            #[cfg(windows)]
            Self::Cuda(error) => write!(f, "CUDA status {}", error.0),
            #[cfg(windows)]
            Self::Vulkan(result) => write!(f, "Vulkan result {result}"),
            Self::NoDevice => f.write_str("no such device"),
            Self::NoMemoryType => f.write_str("no memory type satisfies the allocation"),
            Self::InvalidKernel => f.write_str("malformed kernel"),
            Self::OutOfBounds => f.write_str("copy does not fit the buffer"),
            Self::Unaligned => f.write_str("range not aligned to 4 bytes"),
            Self::NotHostMemory => f.write_str("not host memory"),
            Self::Windows(code) => write!(f, "Windows error {code}"),
        }
    }
}

impl core::error::Error for Error {}

#[cfg(windows)]
impl From<vp9e_sys::LoadError> for Error {
    fn from(error: vp9e_sys::LoadError) -> Self {
        Self::Load(error)
    }
}
