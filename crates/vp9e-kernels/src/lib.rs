//! The GPU kernels: Slang sources under `kernels/`, compiled ahead of time by
//! `scripts/build-kernels.sh` to SPIR-V for Vulkan and PTX for CUDA, and committed under
//! `compiled/`. Building this crate needs neither a shader compiler nor the CUDA toolkit.
//!
//! Every kernel takes a single parameter struct: push constants on Vulkan, the one kernel
//! parameter on CUDA. Buffers inside it are device addresses, so neither runtime manages
//! descriptors. Each struct is declared here with `#[repr(C)]`, field for field with its Slang
//! declaration.

use core::ffi::CStr;

/// One kernel, in both compiled forms.
#[derive(Debug, Clone, Copy)]
pub struct Kernel {
    /// The entry point, named the same in both modules.
    pub name: &'static CStr,
    /// SPIR-V for Vulkan, as little-endian bytes of its words.
    pub spirv: &'static [u8],
    /// PTX for CUDA, NUL-terminated as `cuModuleLoadData` reads it.
    pub ptx: &'static [u8],
    /// The workgroup width the kernel declares with `[numthreads]`.
    pub group_size: u32,
}

/// A kernel's parameter struct, passed to the GPU as raw bytes.
///
/// # Safety
///
/// The type is `#[repr(C)]`, has no padding bytes, and matches its Slang struct field for field:
/// its bytes are copied into push constants or a kernel parameter unchecked.
pub unsafe trait KernelParams: Copy + 'static {}

/// The bytes of a parameter struct.
pub fn param_bytes<P: KernelParams>(params: &P) -> &[u8] {
    // SAFETY: `KernelParams` guarantees a padding-free `repr(C)` type, so every byte is
    // initialized.
    unsafe { core::slice::from_raw_parts((params as *const P).cast::<u8>(), size_of::<P>()) }
}

macro_rules! kernel {
    ($name:literal, group_size = $group:literal) => {
        Kernel {
            name: match CStr::from_bytes_with_nul(concat!($name, "\0").as_bytes()) {
                Ok(name) => name,
                Err(_) => panic!("kernel names contain no NUL"),
            },
            spirv: include_bytes!(concat!("../compiled/", $name, ".spv")),
            ptx: concat!(include_str!(concat!("../compiled/", $name, ".ptx")), "\0").as_bytes(),
            group_size: $group,
        }
    };
}

/// The toolchain and runtime smoke test, `kernels/smoke.slang`.
pub mod smoke {
    use super::{CStr, Kernel, KernelParams};

    pub const KERNEL: Kernel = kernel!("smoke", group_size = 64);

    /// `SmokeParams`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        /// Device address of `count` 32-bit words, hashed in place.
        pub data: u64,
        pub count: u32,
        pub seed: u32,
    }

    // SAFETY: repr(C), 8 + 4 + 4 bytes with no padding, the order of the Slang struct.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 16);
}
