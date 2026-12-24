//! The GPU runtimes: CUDA on NVIDIA and Vulkan everywhere, running the same kernels from
//! `vp9e-kernels`, behind one trait, [`Gpu`], that the encoder is written against.

#[cfg(windows)]
pub mod cuda;
#[cfg(windows)]
pub mod vulkan;

use core::ffi::c_void;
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

/// A device as its runtime lists it, before it is opened.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub name: String,
    /// The adapter's locally unique identifier, the bytes of the `LUID` DXGI and Direct3D name it
    /// by, if the driver reports one.
    pub luid: Option<[u8; 8]>,
}

/// The maker of a device's GPU, by its PCI vendor ID: kernels whose fastest layout differs
/// between architectures choose by it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Vendor {
    Amd,
    Intel,
    Nvidia,
    Other,
}

impl Vendor {
    pub const fn from_pci(id: u32) -> Self {
        match id {
            0x1002 => Self::Amd,
            0x8086 => Self::Intel,
            0x10de => Self::Nvidia,
            _ => Self::Other,
        }
    }
}

/// The format of a texture another API shares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureFormat {
    /// 8-bit blue, green, red and alpha.
    Bgra8,
    /// 10-bit red, green and blue from the lowest bits up, then 2 bits of alpha.
    Rgb10a2,
    /// Half floats of red, green, blue and alpha.
    Rgba16f,
}

impl TextureFormat {
    /// The bytes of each texel.
    pub const fn texel_bytes(self) -> usize {
        match self {
            Self::Bgra8 | Self::Rgb10a2 => 4,
            Self::Rgba16f => 8,
        }
    }
}

/// A GPU the encoder runs on.
///
/// Work is recorded into a [`Gpu::Batch`] and runs in the order recorded; batches run in the
/// order submitted. Each operation sees the complete results of everything before it. Submitting
/// returns a [`Gpu::Pending`], which the host waits on before it reads results. A batch's
/// resources outlive it: dropping its pending result hands them back to the runtime for the next
/// batch, so a steady stream of batches allocates nothing.
///
/// Recorded work starts only once its batch is submitted: dropping a batch discards it.
pub trait Gpu {
    type Buffer: GpuBuffer;
    type Kernel;
    type Batch;
    type Pending;
    /// A texture another API shares. Dropping it waits for the work submitted so far.
    type Texture;
    /// A fence another API shares. Dropping it waits for the work submitted so far.
    type Fence;

    /// The device's name, as its driver reports it.
    fn name(&self) -> &str;

    fn vendor(&self) -> Vendor;

    /// Whether the GPU caches the host memory its kernels read. Where it does not, what several
    /// subgroups read crosses the bus for each of them, and a kernel whose subgroups share much of
    /// a buffer reads it faster from a copy in device memory.
    fn caches_host_memory(&self) -> bool;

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

    /// Opens a Direct3D 11 texture that a device on the same adapter shares by NT handle:
    /// `width` by `height` texels of `format`. The handle stays the caller's to close.
    ///
    /// # Safety
    ///
    /// `handle` is an NT handle to a Direct3D 11 texture of that size and format, on this
    /// device's adapter.
    unsafe fn import_texture(
        &self,
        handle: *mut c_void,
        width: u32,
        height: u32,
        format: TextureFormat,
    ) -> Result<Self::Texture, Error>;

    /// Copies `texture` into `buffer` at `offset`, its rows `pitch` bytes apart. The texture must
    /// not be written meanwhile: its writer and the batch keep apart through fences.
    fn copy_texture(
        &self,
        batch: &mut Self::Batch,
        texture: &Self::Texture,
        buffer: &Self::Buffer,
        offset: usize,
        pitch: usize,
    ) -> Result<(), Error>;

    /// Opens a Direct3D 11 fence that a device on the same adapter shares by NT handle. The
    /// handle stays the caller's to close.
    ///
    /// # Safety
    ///
    /// `handle` is an NT handle to a Direct3D 11 fence on this device's adapter.
    unsafe fn import_fence(&self, handle: *mut c_void) -> Result<Self::Fence, Error>;

    /// Holds the batch's work until `fence` reaches `value`. Record it before any work, since
    /// the CUDA stream waits where the wait is recorded. A batch waits for one fence at most.
    fn wait_fence(
        &self,
        batch: &mut Self::Batch,
        fence: &Self::Fence,
        value: u64,
    ) -> Result<(), Error>;

    /// Sets `fence` to `value` once all of the batch's work has finished. A batch signals one
    /// fence at most.
    fn signal_fence(
        &self,
        batch: &mut Self::Batch,
        fence: &Self::Fence,
        value: u64,
    ) -> Result<(), Error>;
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

/// Checks where [`Gpu::copy_texture`] puts a `width` by `height` texture of `format` in a
/// buffer of `size` bytes: at whole texels, rows that fit. Gives the bytes of a row, and the rows.
#[cfg_attr(
    not(windows),
    expect(dead_code, reason = "the runtimes are Windows-only")
)]
fn texture_rows(
    format: TextureFormat,
    width: u32,
    height: u32,
    offset: usize,
    pitch: usize,
    size: usize,
) -> Result<(usize, usize), Error> {
    let texel = format.texel_bytes();
    if !offset.is_multiple_of(texel) || !pitch.is_multiple_of(texel) {
        return Err(Error::Unaligned);
    }
    let rows = usize::try_from(height).map_err(|_| Error::OutOfBounds)?;
    let row_bytes = usize::try_from(width)
        .ok()
        .and_then(|w| w.checked_mul(texel))
        .ok_or(Error::OutOfBounds)?;
    let span = rows
        .checked_sub(1)
        .and_then(|r| r.checked_mul(pitch))
        .and_then(|b| b.checked_add(row_bytes));
    if row_bytes == 0 || pitch < row_bytes || !span.is_some_and(|span| fits(offset, span, size)) {
        return Err(Error::OutOfBounds);
    }
    Ok((row_bytes, rows))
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
    /// A range is not a multiple of 4 bytes, or does not start at one; or a texture's copy is
    /// not at whole texels.
    Unaligned,
    /// The host reads and writes only host memory.
    NotHostMemory,
    /// A Windows call failed with this error code.
    Windows(u32),
    /// The device cannot share with Direct3D 11, or a batch waits for or signals more than one
    /// fence.
    Unsupported,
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
            Self::Unsupported => f.write_str("not supported"),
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
