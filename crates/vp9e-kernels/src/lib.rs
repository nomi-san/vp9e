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
    /// The workgroup shape the kernel declares with `[numthreads]`. CUDA launches take it as the
    /// block shape, which must match for thread indices to agree with Vulkan's.
    pub group: [u32; 3],
}

/// A kernel's parameter struct, or a struct a kernel reads from a buffer, passed to the GPU as raw
/// bytes.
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
    ($name:literal, group = $group:expr) => {
        Kernel {
            name: match CStr::from_bytes_with_nul(concat!($name, "\0").as_bytes()) {
                Ok(name) => name,
                Err(_) => panic!("kernel names contain no NUL"),
            },
            spirv: include_bytes!(concat!("../compiled/", $name, ".spv")),
            ptx: concat!(include_str!(concat!("../compiled/", $name, ".ptx")), "\0").as_bytes(),
            group: $group,
        }
    };
}

/// The toolchain and runtime smoke test, `kernels/smoke.slang`.
pub mod smoke {
    use super::{CStr, Kernel, KernelParams};

    pub const KERNEL: Kernel = kernel!("smoke", group = [64, 1, 1]);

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

/// `kernels/convert_bgra.slang`: BGRA8 to the encoder's planar source picture. One thread per
/// 8x2 luma samples.
pub mod convert_bgra {
    use super::{CStr, Kernel, KernelParams};

    pub const KERNEL: Kernel = kernel!("convert_bgra", group = [8, 8, 1]);

    /// `ConvertBgraParams`. Pitches and strides count 32-bit words.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        pub bgra: u64,
        pub y: u64,
        pub u: u64,
        pub v: u64,
        pub width: u32,
        pub height: u32,
        pub pitch: u32,
        pub y_stride: u32,
        pub uv_stride: u32,
        /// Luma rows of the padded planes.
        pub rows: u32,
    }

    // SAFETY: repr(C), four 8-byte addresses then six 4-byte words, no padding, the order of the
    // Slang struct.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 56);
}

/// `kernels/convert_nv12.slang`: NV12 to the encoder's planar source picture. One thread per
/// 8x2 luma samples.
pub mod convert_nv12 {
    use super::{CStr, Kernel, KernelParams};

    pub const KERNEL: Kernel = kernel!("convert_nv12", group = [8, 8, 1]);

    /// `ConvertNv12Params`. Pitches and strides count 32-bit words.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        pub luma: u64,
        pub uv: u64,
        pub y: u64,
        pub u: u64,
        pub v: u64,
        pub width: u32,
        pub height: u32,
        pub luma_pitch: u32,
        pub uv_pitch: u32,
        pub y_stride: u32,
        pub uv_stride: u32,
        /// Luma rows of the padded planes.
        pub rows: u32,
        /// Keeps the size a multiple of 8 without implicit padding.
        pub pad: u32,
    }

    // SAFETY: repr(C), five 8-byte addresses then eight 4-byte words, no padding, the order of
    // the Slang struct.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 72);
}

/// `kernels/test_transform.slang`: the transform module on one block per workgroup, forward from
/// residuals or back from levels with `reconstruct_levels`, for property tests against vp9e-ref.
pub mod test_transform {
    use super::{CStr, Kernel, KernelParams};

    pub const KERNEL: Kernel = kernel!("test_transform", group = [32, 1, 1]);

    /// `TestTransformParams`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        /// `n * n` 32-bit values per block, block after block. The inverse overwrites the
        /// levels with the final ones.
        pub input: u64,
        pub output: u64,
        /// One 32-bit word per block: how many times the inverse halved its levels.
        pub halvings: u64,
        /// 2 for 4x4 up to 5 for 32x32.
        pub n_log2: u32,
        /// DCT_DCT 0, ADST_DCT 1, DCT_ADST 2, ADST_ADST 3.
        pub tx_type: u32,
        /// Nonzero: reconstruct the residual of the input levels.
        pub inverse: u32,
        pub pad: u32,
        pub quantizer: super::intra_sb::Quantizer,
    }

    // SAFETY: repr(C), three 8-byte addresses, four 4-byte words and six more in the quantizer,
    // no padding, the order of the Slang struct.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 64);
}

/// `kernels/intra_sb.slang`: intra coding of a key frame, one superblock per workgroup, one
/// anti-diagonal of superblocks per dispatch.
pub mod intra_sb {
    use super::{CStr, Kernel, KernelParams};

    pub const KERNEL: Kernel = kernel!("intra_sb", group = [32, 1, 1]);

    /// `IntraParams`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        /// Device address of the frame's [`Frame`].
        pub frame: u64,
        /// Superblock row plus column of every superblock this dispatch codes.
        pub diagonal: u32,
        pub pad: u32,
    }

    // SAFETY: repr(C), an 8-byte address then two 4-byte words, no padding, the order of the
    // Slang struct.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 16);

    /// `Quantizer` in `kernels/lib/transform.slang`: DC then AC of each.
    #[repr(C)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Quantizer {
        pub dequant: [i32; 2],
        pub round: [i32; 2],
        pub quant: [i32; 2],
    }

    /// `IntraFrame`, read from a buffer.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Frame {
        pub source_y: u64,
        pub source_u: u64,
        pub source_v: u64,
        pub recon_y: u64,
        pub recon_u: u64,
        pub recon_v: u64,
        pub levels_y: u64,
        pub levels_u: u64,
        pub levels_v: u64,
        pub grid: u64,
        /// Samples per luma row, a multiple of 64.
        pub stride_y: u32,
        pub mi_rows: u32,
        pub mi_cols: u32,
        pub sb_cols: u32,
        pub tile_cols_log2: u32,
        /// ONLY_4X4 0 to ALLOW_32X32 3.
        pub tx_mode: u32,
        pub quant_y: Quantizer,
        pub quant_uv: Quantizer,
    }

    // SAFETY: repr(C), ten 8-byte addresses, six 4-byte words and two structs of six 4-byte
    // words, no padding, the order of the Slang struct.
    unsafe impl KernelParams for Frame {}
    const _: () = assert!(size_of::<Frame>() == 152);
}

#[cfg(test)]
mod tests {
    /// Every committed PTX module keeps the CUDA backend's driver floor: PTX ISA 8.0 (CUDA 12.0's
    /// NVRTC, run by the R525 driver line and later) for sm_50. A kernel rebuilt with another
    /// NVRTC would quietly raise it.
    #[test]
    fn ptx_keeps_the_driver_floor() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("compiled");
        let mut modules = 0;
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|e| e == "ptx") {
                let text = std::fs::read_to_string(&path).unwrap();
                let has = |line: &str| text.lines().any(|l| l.trim() == line);
                assert!(has(".version 8.0"), "{}: not PTX ISA 8.0", path.display());
                assert!(has(".target sm_50"), "{}: not sm_50", path.display());
                modules += 1;
            }
        }
        assert!(modules > 0);
    }
}
