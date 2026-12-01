//! The GPU runtimes: CUDA on NVIDIA and Vulkan everywhere, running the same kernels from
//! `vp9e-kernels`.
//!
//! For now each runtime offers what the toolchain smoke test needs: open a device, allocate a
//! buffer the host can fill and read back, load a kernel, dispatch it and wait. The frame pipeline,
//! and the trait both runtimes implement, arrive with the first encoder kernels.

#[cfg(windows)]
pub mod cuda;
#[cfg(windows)]
pub mod vulkan;

use core::fmt;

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
