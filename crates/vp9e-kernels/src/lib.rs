//! The GPU kernels: Slang sources under `kernels/`, compiled ahead of time by
//! `scripts/build-kernels.sh` to SPIR-V for Vulkan and PTX for CUDA, and committed under
//! `compiled/`. Building this crate needs neither a shader compiler nor the CUDA toolkit.
//!
//! Every kernel takes a single parameter struct: push constants on Vulkan, the one kernel
//! parameter on CUDA. Buffers inside it are device addresses, so neither runtime manages
//! descriptors. Each struct is declared here with `#[repr(C)]`, field for field with its Slang
//! declaration.
//!
//! Kernels read and write 8-bit pictures. A module's `KERNEL_10` is its kernel compiled for 10-bit
//! ones (`kernels/lib/depth.slang`), with the same parameters.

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
/// Parameter structs hold scalars and addresses only. Anything with an array in it goes into a
/// buffer and is passed by its address: Intel's Vulkan driver reads arrays nested in push
/// constants from the wrong offsets.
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
        kernel!($name, file = $name, group = $group)
    };
    ($name:literal, file = $file:literal, group = $group:expr) => {
        Kernel {
            name: match CStr::from_bytes_with_nul(concat!($name, "\0").as_bytes()) {
                Ok(name) => name,
                Err(_) => panic!("kernel names contain no NUL"),
            },
            spirv: include_bytes!(concat!("../compiled/", $file, ".spv")),
            ptx: concat!(include_str!(concat!("../compiled/", $file, ".ptx")), "\0").as_bytes(),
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

/// `kernels/convert_p010.slang`: P010 to the encoder's planar source picture of 10-bit samples. One
/// thread per 8x2 luma samples.
pub mod convert_p010 {
    use super::{CStr, Kernel};

    pub const KERNEL: Kernel = kernel!("convert_p010", group = [8, 8, 1]);

    /// `ConvertP010Params`, `ConvertNv12Params`'s fields.
    pub use super::convert_nv12::Params;
}

/// `kernels/scale_down.slang`: a plane of 1, 2 or 4 interleaved bytes a sample scaled down by area
/// averaging, as vp9e-ref's `color::scale_down` scales it. One thread per output word.
pub mod scale_down {
    use super::{CStr, Kernel, KernelParams};

    pub const KERNEL: Kernel = kernel!("scale_down", group = [32, 2, 1]);

    /// `ScaleDownParams`. Pitches count 32-bit words, sizes samples.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        pub input: u64,
        pub output: u64,
        pub in_width: u32,
        pub in_height: u32,
        pub in_pitch: u32,
        pub width: u32,
        pub height: u32,
        pub out_pitch: u32,
        /// Bytes per sample: 1, 2 or 4.
        pub channels: u32,
        /// Keeps the size a multiple of 8 without implicit padding.
        pub pad: u32,
    }

    // SAFETY: repr(C), two 8-byte addresses then eight 4-byte words, no padding, the order of the
    // Slang struct.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 48);
}

/// `kernels/lib/hdr.slang`: the tables the kernels for HDR pictures read.
pub mod hdr {
    use super::KernelParams;

    /// vp9e-core's `PQ_SIGNALS` and `PQ_LIGHTS`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Tables {
        pub signals: [u32; 863],
        pub lights: [u32; 1024],
    }

    // SAFETY: repr(C), arrays of 32-bit words only, no padding.
    unsafe impl KernelParams for Tables {}
    const _: () = assert!(size_of::<Tables>() == (863 + 1024) * 4);
}

/// `kernels/lib/convert_hdr.slang`: HDR pictures, a kernel for each pixel format, to the encoder's
/// planar source picture of 10-bit samples in BT.2020 with PQ. One thread per 4x2 luma samples.
pub mod convert_hdr {
    use super::{CStr, Kernel, KernelParams};

    /// Half-float scRGB.
    pub const RGBA16F: Kernel = kernel!("convert_rgba16f", group = [16, 8, 1]);
    /// HDR10's R10G10B10A2.
    pub const RGB10A2: Kernel = kernel!("convert_rgb10a2", group = [16, 8, 1]);

    /// `ConvertHdrParams`. Pitches and strides count 32-bit words.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        pub input: u64,
        /// [`super::hdr::Tables::signals`].
        pub signals: u64,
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

    // SAFETY: repr(C), five 8-byte addresses then six 4-byte words, no padding, the order of the
    // Slang struct.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 64);
}

/// `kernels/lib/scale_hdr.slang`: HDR pictures, a kernel for each pixel format, scaled down by area
/// averaging of their light into R10G10B10A2. One thread per output pixel.
pub mod scale_hdr {
    use super::{CStr, Kernel, KernelParams};

    /// Half-float scRGB.
    pub const RGBA16F: Kernel = kernel!("scale_rgba16f", group = [8, 8, 1]);
    /// HDR10's R10G10B10A2.
    pub const RGB10A2: Kernel = kernel!("scale_rgb10a2", group = [8, 8, 1]);

    /// `ScaleHdrParams`. Pitches count 32-bit words.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        pub input: u64,
        pub output: u64,
        /// [`super::hdr::Tables::signals`].
        pub signals: u64,
        /// [`super::hdr::Tables::lights`].
        pub lights: u64,
        pub in_width: u32,
        pub in_height: u32,
        pub in_pitch: u32,
        pub width: u32,
        pub height: u32,
        pub out_pitch: u32,
    }

    // SAFETY: repr(C), four 8-byte addresses then six 4-byte words, no padding, the order of the
    // Slang struct.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 56);
}

/// `kernels/test_transform.slang`: the transform module on one block per workgroup, forward from
/// residuals or back from levels with `reconstruct_levels`, for property tests against vp9e-ref.
pub mod test_transform {
    use super::{CStr, Kernel, KernelParams};

    pub const KERNEL: Kernel = kernel!("test_transform", group = [32, 1, 1]);
    pub const KERNEL_10: Kernel = kernel!(
        "test_transform",
        file = "test_transform_10",
        group = [32, 1, 1]
    );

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
        /// An `intra_sb::Quantizer`, read by the inverse.
        pub quantizer: u64,
        /// 2 for 4x4 up to 5 for 32x32.
        pub n_log2: u32,
        /// DCT_DCT 0, ADST_DCT 1, DCT_ADST 2, ADST_ADST 3.
        pub tx_type: u32,
        /// Nonzero: reconstruct the residual of the input levels.
        pub inverse: u32,
        pub pad: u32,
    }

    // SAFETY: repr(C), four 8-byte addresses then four 4-byte words, no padding, the order of
    // the Slang struct.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 48);
}

/// `kernels/intra_sb.slang`: intra coding of a key frame in 16x16 squares, a workgroup for a
/// square's luma and one for its chroma, one anti-diagonal of squares of every tile column per
/// dispatch.
pub mod intra_sb {
    use super::{CStr, Kernel, KernelParams};

    pub const KERNEL: Kernel = kernel!("intra_sb", group = [32, 1, 1]);
    pub const KERNEL_10: Kernel = kernel!("intra_sb", file = "intra_sb_10", group = [32, 1, 1]);

    /// `IntraParams`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        /// Device address of the frame's [`Frame`].
        pub frame: u64,
        /// Row plus column, in its tile column, of every 16x16 square this dispatch codes.
        pub step: u32,
        /// The first of their rows.
        pub first_row: u32,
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

    // SAFETY: repr(C), six 4-byte words, no padding, the order of the Slang struct.
    unsafe impl KernelParams for Quantizer {}
    const _: () = assert!(size_of::<Quantizer>() == 24);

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
        /// One word per 4x4 unit of each plane: its transform block's word, 0 where it keeps no
        /// nonzero level, otherwise its end of block in bits 0-10 and its tokens' bool symbols
        /// above them (`kernels/lib/tokens.slang`).
        pub nonzero_y: u64,
        pub nonzero_u: u64,
        pub nonzero_v: u64,
        pub grid: u64,
        /// Device address of a [`super::tx_block::Scans`].
        pub scans: u64,
        /// Samples per luma row, a multiple of 64.
        pub stride_y: u32,
        pub mi_rows: u32,
        pub mi_cols: u32,
        pub tile_cols_log2: u32,
        pub quant_y: Quantizer,
        pub quant_uv: Quantizer,
    }

    // SAFETY: repr(C), fourteen 8-byte addresses, four 4-byte words and two structs of six 4-byte
    // words, no padding, the order of the Slang struct.
    unsafe impl KernelParams for Frame {}
    const _: () = assert!(size_of::<Frame>() == 176);
}

/// `kernels/lib/tx_block.slang`'s scans, read from a buffer, from which the frame coding kernels
/// find each transform block's end of block and count its tokens' bool symbols.
pub mod tx_block {
    use super::KernelParams;

    /// Every scan of one direction: 4x4, 8x8 and 16x16 in their default, column and row scans,
    /// then 32x32 in its default, its only one.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct ScanSet {
        pub scan4: [[u32; 16]; 3],
        pub scan8: [[u32; 64]; 3],
        pub scan16: [[u32; 256]; 3],
        pub scan32: [u32; 1024],
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Scans {
        /// For each raster position, its place in the scan.
        pub inverse: ScanSet,
        /// For each place in the scan, its raster position.
        pub forward: ScanSet,
    }

    // SAFETY: repr(C), arrays of 32-bit words only, no padding, the layout the kernels index.
    unsafe impl KernelParams for ScanSet {}
    unsafe impl KernelParams for Scans {}
    const _: () = assert!(size_of::<ScanSet>() == (48 + 192 + 768 + 1024) * 4);
    const _: () = assert!(size_of::<Scans>() == 2 * size_of::<ScanSet>());
}

/// `MvRefTables` in `kernels/lib/mvref.slang`: VP9's motion vector prediction tables, read from a
/// buffer.
pub mod mvref {
    use super::KernelParams;

    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Tables {
        /// Per block size, the (row, column) offsets of the eight candidate positions.
        pub search: [[[i32; 2]; 8]; 13],
        /// Each y_mode's weight in the inter mode's context.
        pub mode_2_counter: [u32; 14],
        pub counter_to_context: [u32; 19],
    }

    // SAFETY: repr(C), arrays of 32-bit words only, no padding, the order of the Slang struct.
    unsafe impl KernelParams for Tables {}
    const _: () = assert!(size_of::<Tables>() == (208 + 14 + 19) * 4);
}

/// `kernels/lib/inter_sb.slang`: inter frame coding, one superblock per workgroup, in passes, each
/// a kernel of its own (`kernels/inter_sb_<pass>.slang`), which takes only the registers and
/// groupshared memory its pass needs: the vectors of the host's decisions settled, one
/// anti-diagonal of superblocks per dispatch; every decided blocks' candidate vectors weighed in
/// one dispatch, then their vectors chosen in rounds, a dispatch each; every superblock's inter
/// blocks coded in one dispatch; the intra blocks whose neighbours are coded, in rounds, a
/// dispatch each, then those left, one anti-diagonal per dispatch; decided inter blocks
/// relabelled with the cheapest mode for their vector in one dispatch. The passes that read or
/// write samples have builds for 10-bit pictures, their names with `_10`.
pub mod inter_sb {
    use super::intra_sb::Quantizer;
    use super::{CStr, Kernel, KernelParams};

    /// Settles the vectors of the host's decisions, a dispatch per anti-diagonal.
    pub const SETTLE: Kernel = kernel!("inter_sb_settle", group = [32, 1, 1]);
    /// Weighs decided blocks' candidates, one dispatch, a workgroup per superblock in raster
    /// order.
    pub const CANDIDATES: Kernel = kernel!("inter_sb_candidates", group = [32, 1, 1]);
    pub const CANDIDATES_10: Kernel = kernel!(
        "inter_sb_candidates",
        file = "inter_sb_candidates_10",
        group = [32, 1, 1]
    );
    /// Chooses decided blocks' vectors, a dispatch per round, each after a copy of the vectors
    /// into [`Frame::round_mvs`].
    pub const CHOOSE: Kernel = kernel!("inter_sb_choose", group = [32, 1, 1]);
    /// Merges a changed superblock's 16x16 blocks where one of their search vectors predicts them
    /// about as well as their own, one dispatch, before [`CANDIDATES`] on decided frames that
    /// merge blocks.
    pub const PARTITION: Kernel = kernel!("inter_sb_partition", group = [32, 1, 1]);
    pub const PARTITION_10: Kernel = kernel!(
        "inter_sb_partition",
        file = "inter_sb_partition_10",
        group = [32, 1, 1]
    );
    /// Codes the inter blocks, one dispatch.
    pub const CODE: Kernel = kernel!("inter_sb_code", group = [32, 1, 1]);
    pub const CODE_10: Kernel = kernel!(
        "inter_sb_code",
        file = "inter_sb_code_10",
        group = [32, 1, 1]
    );
    /// [`CODE`] for frames whose residuals take transforms of at most 8x8, those that decide
    /// their blocks under TX_MODE_SELECT: a quarter of its groupshared memory, so about three
    /// times as many superblocks are coded at once.
    pub const CODE_8X8: Kernel = kernel!("inter_sb_code8x8", group = [32, 1, 1]);
    pub const CODE_8X8_10: Kernel = kernel!(
        "inter_sb_code8x8",
        file = "inter_sb_code8x8_10",
        group = [32, 1, 1]
    );
    /// Codes the squares of 16x16 samples of the intra blocks [`CODE`] listed roughly into the
    /// reconstruction, with [`Frame::shape_intra`]: one dispatch of any number of workgroups.
    pub const ROUGH: Kernel = kernel!("inter_sb_rough", group = [32, 1, 1]);
    pub const ROUGH_10: Kernel = kernel!(
        "inter_sb_rough",
        file = "inter_sb_rough_10",
        group = [32, 1, 1]
    );
    /// Chooses the listed blocks' sizes, transforms and modes, after [`ROUGH`], likewise.
    pub const SHAPE: Kernel = kernel!("inter_sb_shape", group = [32, 1, 1]);
    pub const SHAPE_10: Kernel = kernel!(
        "inter_sb_shape",
        file = "inter_sb_shape_10",
        group = [32, 1, 1]
    );
    /// Counts each intra block's intra neighbours and queues the blocks with none, one dispatch,
    /// a 64-thread workgroup per superblock, after [`Frame::intra_queue`] is filled with
    /// `u32::MAX` and [`Frame::intra_counters`] with 0.
    pub const PREPARE: Kernel = kernel!("inter_sb_prepare", group = [64, 1, 1]);
    /// Codes every intra block once its neighbours are, one dispatch of any number of
    /// workgroups that take the blocks from PREPARE's queue as they become ready.
    pub const INTRA: Kernel = kernel!("inter_sb_intra", group = [32, 1, 1]);
    pub const INTRA_10: Kernel = kernel!(
        "inter_sb_intra",
        file = "inter_sb_intra_10",
        group = [32, 1, 1]
    );
    /// Relabels decided inter blocks, one dispatch.
    pub const RELABEL: Kernel = kernel!("inter_sb_relabel", group = [32, 1, 1]);

    /// `InterParams`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        /// Device address of the frame's [`Frame`].
        pub frame: u64,
        /// For SETTLE, which runs on anti-diagonals: superblock row plus column of every
        /// superblock this dispatch codes. For CHOOSE, the round from 0.
        pub diagonal: u32,
        pub pad: u32,
    }

    // SAFETY: repr(C), an 8-byte address then two 4-byte words, no padding, the order of the
    // Slang struct.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 16);

    /// The interpolation filters, `[filter][sixteenth of a sample][tap]`, read from a buffer.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Filters {
        pub taps: [[[i32; 8]; 16]; 4],
    }

    // SAFETY: repr(C), an array of 32-bit words, no padding.
    unsafe impl KernelParams for Filters {}
    const _: () = assert!(size_of::<Filters>() == 512 * 4);

    /// `InterFrame`, read from a buffer.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Frame {
        pub source_y: u64,
        pub source_u: u64,
        pub source_v: u64,
        pub recon_y: u64,
        pub recon_u: u64,
        pub recon_v: u64,
        /// LAST's picture.
        pub last_y: u64,
        pub last_u: u64,
        pub last_v: u64,
        pub levels_y: u64,
        pub levels_u: u64,
        pub levels_v: u64,
        pub nonzero_y: u64,
        pub nonzero_u: u64,
        pub nonzero_v: u64,
        /// One cell and one motion vector per 8x8: the host's decisions, then the coded blocks.
        pub grid: u64,
        pub mvs: u64,
        /// A copy of `mvs` the CHOOSE passes read while they rewrite `mvs`, as many words; and
        /// ten words per cell: each decided block's candidates, then what [`SHAPE`] sums up.
        pub round_mvs: u64,
        pub choices: u64,
        /// The previous frame's cells and vectors, read when `use_prev` is set.
        pub prev_grid: u64,
        pub prev_mvs: u64,
        /// Device address of a [`super::mvref::Tables`].
        pub mvref: u64,
        /// Device address of a [`Filters`].
        pub filters: u64,
        /// With `decide`: device addresses of a [`ModeCosts`], and of the motion search's vector
        /// for each 16x16 block in raster order.
        pub costs: u64,
        pub searched: u64,
        /// With `use_statics`: one word per superblock in raster order, 1 where it is static.
        pub statics: u64,
        /// Device address of a [`super::tx_block::Scans`].
        pub scans: u64,
        /// The intra blocks' order, PREPARE's and INTRA's: a word per cell (the neighbours an
        /// intra block still waits for, at its first cell), a queue of a word per cell, and
        /// [`INTRA_COUNTERS`] words. The last two list the squares for [`ROUGH`] and [`SHAPE`]
        /// first.
        pub intra_waits: u64,
        pub intra_queue: u64,
        pub intra_counters: u64,
        /// Samples per luma row, a multiple of 64.
        pub stride_y: u32,
        pub mi_rows: u32,
        pub mi_cols: u32,
        pub sb_cols: u32,
        pub tile_cols_log2: u32,
        /// ONLY_4X4 0 to ALLOW_32X32 3, or TX_MODE_SELECT 4: each block's luma size in its cell.
        pub tx_mode: u32,
        /// The visible size.
        pub width: u32,
        pub height: u32,
        /// Regular 0, smooth 1, sharp 2, bilinear 3.
        pub filter: u32,
        pub allow_hp: u32,
        pub use_prev: u32,
        /// Whether the kernel decides each block's modes and skip itself.
        pub decide: u32,
        /// The rate's weight: libvpx's `sad_per_bit` and `rdmult`.
        pub sad_per_bit: u32,
        pub rdmult: u32,
        /// Whether static superblocks are coded as static blocks: the largest squares the frame's
        /// edges allow, whose cells are this cell with their size in bits 0-3.
        pub use_statics: u32,
        pub static_cell: u32,
        /// With `decide`, where [`PARTITION`] runs: the bits it takes a merge into a 32x32 block
        /// and into a 64x64 block to save, weighed by `sad_per_bit`; each at most 2^16.
        pub merge32: u32,
        pub merge64: u32,
        pub quant_y: Quantizer,
        pub quant_uv: Quantizer,
        /// The quantizers, sad per bit and rdmult of the refreshed superblocks (D137): the
        /// address of the pick's second [`rate_pick::Picked`](super::rate_pick::Picked), or 0
        /// where no superblock is refreshed.
        pub refresh: u64,
        /// With `decide` under TX_MODE_SELECT, whether CODE lists the intra blocks for [`ROUGH`]
        /// and [`SHAPE`], [`Frame::intra_counters`] then filled with 0 before it too.
        pub shape_intra: u32,
        pub pad: u32,
    }

    // SAFETY: repr(C), thirty 8-byte addresses, eighteen 4-byte words, two structs of six 4-byte
    // words, an 8-byte address and two 4-byte words, no padding, the order of the Slang struct.
    unsafe impl KernelParams for Frame {}
    const _: () = assert!(size_of::<Frame>() == 376);

    /// The intra blocks' counters, [`Frame::intra_counters`]: the queue's slots taken and filled,
    /// the status, and the blocks PREPARE counted (lib/inter_sb's `INTRA_` constants).
    pub const INTRA_COUNTERS: usize = 4;
    /// The status: not 0 if INTRA went wrong (a wait ran out, a block was queued twice or counted
    /// down past zero; never), which the frame is replaced for.
    pub const INTRA_STATUS: usize = 2;

    /// `ModeCosts`, read from a buffer: in 1/512 bits, the cost of every choice the mode decision
    /// weighs.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct ModeCosts {
        /// `[context][flag]`.
        pub skip: [[u32; 2]; 3],
        pub is_inter: [[u32; 2]; 4],
        /// Predicting from LAST, by `single_ref_p1`'s context.
        pub last: [u32; 5],
        /// `[context][NEARESTMV, NEARMV, ZEROMV, NEWMV]`.
        pub inter_mode: [[u32; 4]; 7],
        /// Intra luma modes by block size group, chroma modes by luma mode.
        pub y_mode: [[u32; 10]; 4],
        pub uv_mode: [[u32; 10]; 10],
        /// Motion vector differences: the joint, then each component's, vertical first.
        pub mv_joint: [u32; 4],
        pub mv_sign: [[u32; 2]; 2],
        pub mv_class: [[u32; 11]; 2],
        pub mv_class0: [[u32; 2]; 2],
        pub mv_bits: [[[u32; 2]; 10]; 2],
        pub mv_class0_fp: [[[u32; 4]; 2]; 2],
        pub mv_fp: [[u32; 4]; 2],
        pub mv_class0_hp: [[u32; 2]; 2],
        pub mv_hp: [[u32; 2]; 2],
    }

    // SAFETY: repr(C), arrays of 32-bit words, no padding, the order of the Slang struct.
    unsafe impl KernelParams for ModeCosts {}
    const _: () = assert!(size_of::<ModeCosts>() == 293 * 4);
}

/// `kernels/loop_filter.slang`: the loop filter of a coded frame, in place, one workgroup per
/// superblock and plane (its y) and a dispatch per diagonal of 2 row + column, after
/// `loop_filter_edges`.
pub mod loop_filter {
    use super::{CStr, Kernel, KernelParams};

    pub const KERNEL: Kernel = kernel!("loop_filter", group = [64, 1, 1]);
    pub const KERNEL_10: Kernel =
        kernel!("loop_filter", file = "loop_filter_10", group = [128, 1, 1]);

    /// Words of [`Frame::edges`] per superblock: `lib/filter`'s `EDGE_WORDS`.
    pub const EDGE_WORDS: usize = 97;

    /// `FilterParams`, which `loop_filter_edges` takes too.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        /// Device address of the frame's [`Frame`].
        pub frame: u64,
        /// Twice the superblock row plus the column, of every superblock this dispatch filters.
        pub diagonal: u32,
        pub pad: u32,
    }

    // SAFETY: repr(C), an 8-byte address then two 4-byte words, no padding, the order of the
    // Slang struct.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 16);

    /// `FilterFrame`, read from a buffer.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Frame {
        pub recon_y: u64,
        pub recon_u: u64,
        pub recon_v: u64,
        pub grid: u64,
        /// Device address of the frame's [`Levels`].
        pub levels: u64,
        /// Device address of [`EDGE_WORDS`] words per superblock, in raster order: every edge
        /// point's decision, which `loop_filter_edges` writes and `loop_filter` reads.
        pub edges: u64,
        /// Samples per luma row, a multiple of 64.
        pub stride_y: u32,
        pub mi_rows: u32,
        pub mi_cols: u32,
        pub sb_cols: u32,
        /// ONLY_4X4 0 to ALLOW_32X32 3, or TX_MODE_SELECT 4: each block's luma size in its cell.
        pub tx_mode: u32,
        pub sharpness: u32,
    }

    // SAFETY: repr(C), six 8-byte addresses then six 4-byte words, no padding, the order of the
    // Slang struct.
    unsafe impl KernelParams for Frame {}
    const _: () = assert!(size_of::<Frame>() == 72);

    /// `FilterLevels`: the filter level by segment, reference and mode type.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Levels {
        pub lvl: [[[u32; 2]; 4]; 8],
    }

    // SAFETY: repr(C), an array of 32-bit words, no padding.
    unsafe impl KernelParams for Levels {}
    const _: () = assert!(size_of::<Levels>() == 256);
}

/// `kernels/loop_filter_edges.slang`: the loop filter's decision at every edge point of a coded
/// frame, before `loop_filter`, one workgroup per superblock in raster order. Takes
/// [`loop_filter::Params`].
pub mod loop_filter_edges {
    use super::{CStr, Kernel};

    pub const KERNEL: Kernel = kernel!("loop_filter_edges", group = [64, 1, 1]);
}

/// `kernels/static_sb.slang`: whether each superblock's source is the previous frame's, sample
/// for sample, and either every block of it was skipped in the previous frame or its source has
/// been unchanged for long enough. One workgroup per superblock.
pub mod static_sb {
    use super::{CStr, Kernel, KernelParams};

    pub const KERNEL: Kernel = kernel!("static_sb", group = [64, 1, 1]);
    pub const KERNEL_10: Kernel = kernel!("static_sb", file = "static_sb_10", group = [64, 1, 1]);

    /// `StaticParams`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        pub source_y: u64,
        pub source_u: u64,
        pub source_v: u64,
        /// The previous frame's source.
        pub prev_y: u64,
        pub prev_u: u64,
        pub prev_v: u64,
        /// The previous frame's mode-info cells.
        pub prev_grid: u64,
        /// One word per superblock in raster order: bit 1 set where its source is unchanged, bit
        /// 0 where it has also settled.
        pub statics: u64,
        /// One word per superblock: how many frames in a row its source has been unchanged, up to
        /// `settle_frames`. The kernel updates it, and keeps the counts it found in `saved`.
        pub ages: u64,
        pub saved: u64,
        /// Samples per luma row, a multiple of 64.
        pub stride_y: u32,
        /// The visible size.
        pub width: u32,
        pub height: u32,
        pub sb_cols: u32,
        pub mi_rows: u32,
        pub mi_cols: u32,
        /// The unchanged frames after which a superblock is static, settled or not.
        pub settle_frames: u32,
        pub pad: u32,
        /// Out, one word per superblock: the sum of absolute differences between its visible luma
        /// samples and the previous frame's, on the scale of 8-bit samples.
        pub sads: u64,
    }

    // SAFETY: repr(C), ten 8-byte addresses, eight 4-byte words, then an 8-byte address, no
    // padding, the order of the Slang struct.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 120);
}

/// `kernels/downsample.slang`: a plane at half size in 8-bit samples, each the rounded mean of a 2x2
/// square. One thread per output word.
pub mod downsample {
    use super::{CStr, Kernel, KernelParams};

    pub const KERNEL: Kernel = kernel!("downsample", group = [64, 1, 1]);
    /// From a plane of 10-bit samples.
    pub const KERNEL_10: Kernel = kernel!("downsample", file = "downsample_10", group = [64, 1, 1]);

    /// `DownsampleParams`. Strides and sizes count samples; strides are multiples of 4.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        pub input: u64,
        pub output: u64,
        pub in_stride: u32,
        pub in_width: u32,
        pub in_height: u32,
        pub out_stride: u32,
        pub out_width: u32,
        pub out_height: u32,
    }

    // SAFETY: repr(C), two 8-byte addresses then six 4-byte words, no padding, the order of the
    // Slang struct.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 40);
}

/// `kernels/motion_search.slang`: a motion vector for each 16x16 block, one workgroup per block.
pub mod motion_search {
    use super::{CStr, Kernel, KernelParams};

    pub const KERNEL: Kernel = kernel!("motion_search", group = [64, 1, 1]);
    /// At full size on 10-bit samples; the pyramid stays 8-bit.
    pub const KERNEL_10: Kernel = kernel!(
        "motion_search",
        file = "motion_search_10",
        group = [64, 1, 1]
    );

    /// `SearchParams`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        /// Device address of the frame's [`Frame`].
        pub frame: u64,
    }

    // SAFETY: repr(C), one 8-byte address, the Slang struct.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 8);

    /// `SearchFrame`, read from a buffer.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Frame {
        /// The source and LAST at full, half and quarter size.
        pub source0: u64,
        pub source1: u64,
        pub source2: u64,
        pub last0: u64,
        pub last1: u64,
        pub last2: u64,
        /// Device address of an [`super::inter_sb::Filters`].
        pub filters: u64,
        /// Per block in raster order: the vector (row in the low 16 bits, column in the high 16,
        /// eighths of a sample) and its sum of absolute differences.
        pub vectors: u64,
        pub costs: u64,
        /// With `use_statics`: one word per superblock in raster order, 1 where it is static.
        pub statics: u64,
        /// With `use_prev`: the previous frame's mode-info cells and their vectors, a word each
        /// per 8x8 cell in raster order, `mi_cols` to a row.
        pub prev_grid: u64,
        pub prev_mvs: u64,
        /// Per superblock in raster order: its jump at a quarter of the size, from
        /// [`super::motion_jumps`].
        pub jumps: u64,
        pub stride0: u32,
        pub stride1: u32,
        pub stride2: u32,
        pub width0: u32,
        pub height0: u32,
        pub width1: u32,
        pub height1: u32,
        pub width2: u32,
        pub height2: u32,
        pub blocks_wide: u32,
        pub blocks_high: u32,
        /// Regular 0, smooth 1, sharp 2, bilinear 3.
        pub filter: u32,
        pub allow_hp: u32,
        /// Whether the blocks of static superblocks are left unsearched.
        pub use_statics: u32,
        /// Whether each block also searches around its vector in the previous frame.
        pub use_prev: u32,
        /// 8x8 cells across.
        pub mi_cols: u32,
        /// The quarter-size search's reach around zero, in quarter-size samples: 16 or 8.
        pub reach: u32,
        /// The finest step the fractional refinements take, in eighths of a sample: 1 as far as
        /// `allow_hp` lets them, 4 half samples, 8 none.
        pub finest: u32,
        /// Whether the half-size refinement runs.
        pub half_size: u32,
        /// Whether each block also searches around its vector in the previous frame and its
        /// superblock's jump, where those lie beyond the reach.
        pub windows: u32,
    }

    // SAFETY: repr(C), thirteen 8-byte addresses then twenty 4-byte words, no padding, the order
    // of the Slang struct.
    unsafe impl KernelParams for Frame {}
    const _: () = assert!(size_of::<Frame>() == 184);
}

/// `kernels/motion_jumps.slang`: each changed superblock's move straight up, down, left or right
/// beyond the motion search's reach, one workgroup per superblock.
pub mod motion_jumps {
    use super::{CStr, Kernel, KernelParams};

    pub const KERNEL: Kernel = kernel!("motion_jumps", group = [256, 1, 1]);

    /// `JumpParams`. The planes are at a quarter of the size; the stride counts samples, a
    /// multiple of 4.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        pub source: u64,
        pub last: u64,
        /// With `use_statics`: one word per superblock in raster order, 1 where it is static.
        pub statics: u64,
        /// Per superblock in raster order: its jump (row in the low 16 bits, column in the high
        /// 16, samples at a quarter of the size), 0 for none.
        pub jumps: u64,
        pub stride: u32,
        pub width: u32,
        pub height: u32,
        pub sb_cols: u32,
        /// Whether static superblocks are left without a jump.
        pub use_statics: u32,
        pub pad: u32,
    }

    // SAFETY: repr(C), four 8-byte addresses then six 4-byte words, no padding, the order of the
    // Slang struct.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 56);
}

/// `kernels/lib/entropy.slang`'s structs, which every entropy kernel reads.
pub mod entropy {
    use super::KernelParams;

    /// The parameter of the kernels that take the frame alone: `ScanParams`, `TokensParams` and
    /// `WalkParams`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        /// Device address of the frame's [`Frame`].
        pub frame: u64,
    }

    // SAFETY: repr(C), one 8-byte address, the Slang structs.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 8);

    /// `EntropyFrame`, read from a buffer.
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    pub struct Frame {
        pub grid: u64,
        /// Each cell's motion vector, and the previous frame's cells and vectors, read when
        /// `use_prev` is set.
        pub mvs: u64,
        pub prev_grid: u64,
        pub prev_mvs: u64,
        pub levels_y: u64,
        pub levels_u: u64,
        pub levels_v: u64,
        pub nonzero_y: u64,
        pub nonzero_u: u64,
        pub nonzero_v: u64,
        /// Device address of a [`Tables`].
        pub tables: u64,
        /// Device address of the frame's probabilities, a word per slot (`vp9e_core::probs::slot`),
        /// which `entropy_choose` writes.
        pub probs: u64,
        /// Device address of a [`super::mvref::Tables`].
        pub mvref: u64,
        /// Device address of the frame's [`Segments`].
        pub segments: u64,
        /// `capacity` bytes per tile, tile after tile in raster order.
        pub output: u64,
        /// Each tile's size in bytes, or `u32::MAX` where its slot overflowed.
        pub sizes: u64,
        /// Each superblock's kind after the quantizer choice, raster order over the frame: 0
        /// changed, 2 unchanged and coded (refined), 3 static, and bit 2 set where a changed one
        /// is refreshed (D137). Read for an inter frame when `has_map` is set; otherwise every
        /// superblock counts as changed.
        pub statics: u64,
        /// Per tile, two words: the bits of its changed superblocks, refreshed ones among them,
        /// and of its refined ones.
        pub parts: u64,
        /// With `has_map`, per superblock: its history (D48), which the kernel sets for those it
        /// codes, from their last quantizer before the frame and after it.
        pub history: u64,
        pub saved_q: u64,
        pub last_q: u64,
        /// `symbol_capacity` bool symbols, two a 32-bit word, the first in the
        /// low half, each (prob << 1) | bit or 0 for the padding of a writer's run; per
        /// superblock in tile order, two words of counts, its symbols and its transform blocks,
        /// and two of firsts, where they start; three words per transform block, the token
        /// writer's jobs; and seven words of layout: the frame's symbols, 1 where they and its
        /// digits fit, 0 where they do not and the frame is not coded, its jobs, chunks, groups,
        /// digits and words of output.
        pub symbols: u64,
        pub counts: u64,
        pub firsts: u64,
        pub jobs: u64,
        pub layout: u64,
        /// The parallel bool coder: per tile, ten words of layout; per chunk of `chunk_words`
        /// symbol words, and per group of `group_chunks` chunks, 128 words of spec; per group,
        /// two words of start; per superblock in tile order, the position of its first symbol;
        /// and `digit_capacity` words of digits, a word per coded byte, which must be 0 before a
        /// frame and are again after it.
        pub tile_layout: u64,
        pub spec: u64,
        pub group_spec: u64,
        pub group_starts: u64,
        pub sb_starts: u64,
        pub digits: u64,
        /// Samples per luma row of the level planes.
        pub stride_y: u32,
        pub mi_rows: u32,
        pub mi_cols: u32,
        pub tile_cols_log2: u32,
        pub tile_rows_log2: u32,
        /// ONLY_4X4 0 to ALLOW_32X32 3, or TX_MODE_SELECT 4: each block's luma size in its cell.
        pub tx_mode: u32,
        /// A multiple of 4.
        pub capacity: u32,
        /// Nonzero for an inter frame, and its motion vector precision.
        pub inter: u32,
        pub allow_hp: u32,
        pub use_prev: u32,
        pub has_map: u32,
        pub symbol_capacity: u32,
        /// 1 to 128.
        pub chunk_words: u32,
        /// At least 1.
        pub group_chunks: u32,
        pub digit_capacity: u32,
        /// The chunks and groups the bool coder's buffers have room for.
        pub chunk_capacity: u32,
        pub group_capacity: u32,
        pub pad: u32,
        /// With [`Segments::map_prob`]: the static map's refresh words, the second the segment
        /// tree's probability 1 the frame's quantizer choice made (D137); otherwise 0.
        pub refresh: u64,
    }

    // SAFETY: repr(C), thirty-two 8-byte addresses, eighteen 4-byte words, then an 8-byte
    // address, no padding, the order of the Slang struct.
    unsafe impl KernelParams for Frame {}
    const _: () = assert!(size_of::<Frame>() == 336);

    /// `Segments`: the frame's segmentation, read from a buffer.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Segments {
        pub enabled: u32,
        pub update_map: u32,
        /// The map update predicts ids from the previous map.
        pub temporal: u32,
        /// Nonzero: the tree's probability for ids 0 to 3 being 2 or 3 is the second of the
        /// static map's refresh words ([`Frame::refresh`]), the frame's quantizer choice's
        /// (D137), rather than `tree_probs[1]`.
        pub map_prob: u32,
        pub tree_probs: [u32; 7],
        pub pred_probs: [u32; 3],
        /// Per segment: whether its blocks skip, and the reference it fixes, 0 intra or 1 LAST,
        /// or 4 for none.
        pub skip: [u32; 8],
        pub ref_frame: [u32; 8],
    }

    // SAFETY: repr(C), 32-bit words and arrays of them, no padding.
    unsafe impl KernelParams for Segments {}
    const _: () = assert!(size_of::<Segments>() == 30 * 4);

    /// `EntropyTables`: VP9's static tables, every entry a 32-bit word.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Tables {
        /// The default, column (DCT_ADST) and row (ADST_DCT) scans.
        pub scan4: [[u32; 16]; 3],
        pub scan8: [[u32; 64]; 3],
        pub scan16: [[u32; 256]; 3],
        pub scan32: [u32; 1024],
        pub neighbors4: [[u32; 34]; 3],
        pub neighbors8: [[u32; 130]; 3],
        pub neighbors16: [[u32; 514]; 3],
        pub neighbors32: [u32; 2050],
        pub band4: [u32; 16],
        pub band8plus: [u32; 1024],
        pub pareto: [[u32; 8]; 255],
        /// DCT_VAL_CATEGORY1 to 6, one after the other.
        pub cat_probs: [u32; 29],
        pub energy_class: [u32; 12],
        pub kf_y_mode: [[[u32; 9]; 10]; 10],
        pub kf_uv_mode: [[u32; 9]; 10],
        pub kf_partition: [[u32; 3]; 16],
        /// Inter frames' chroma modes by luma mode, which no header updates.
        pub uv_mode: [[u32; 9]; 10],
    }

    // SAFETY: repr(C), arrays of 32-bit words only, no padding, the order of the Slang struct.
    unsafe impl KernelParams for Tables {}
    const _: () = assert!(size_of::<Tables>() == 10_365 * 4);
}

/// `kernels/entropy_count.slang`: how often the frame's symbols code each probability its
/// compressed header can update, workgroups taking the symbols in turns.
pub mod entropy_count {
    use super::{CStr, Kernel, KernelParams};

    pub const KERNEL: Kernel = kernel!("entropy_count", group = [256, 1, 1]);

    /// `CountParams`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        /// Device address of the frame's [`super::entropy::Frame`].
        pub frame: u64,
        /// Device address of the frame's counts: per slot, the symbols coded 0 and those coded
        /// 1, zero before the frame.
        pub counts: u64,
        /// The workgroups dispatched.
        pub groups: u32,
        pub pad: u32,
    }

    // SAFETY: repr(C), two 8-byte addresses then two 4-byte words, no padding, the Slang struct.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 24);
}

/// `kernels/entropy_choose.slang`: the frame's probability updates from its counts, in five
/// workgroups: one per coefficient transform size, one for the rest.
pub mod entropy_choose {
    use super::{CStr, Kernel, KernelParams};

    pub const KERNEL: Kernel = kernel!("entropy_choose", group = [512, 1, 1]);

    /// The slots of lib/entropy: the probabilities a frame's compressed header can update and
    /// the coefficient tails, a word each in a frame's table.
    pub const SLOTS: usize = 6539;

    /// `ChooseParams`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        /// Device address of the frame's [`super::entropy::Frame`].
        pub frame: u64,
        /// Device address of the frame's counts, which the kernel clears.
        pub counts: u64,
        /// Device address of the probabilities every frame starts from, a word per slot.
        pub defaults: u64,
        /// Device address of an [`UpdateTables`].
        pub tables: u64,
    }

    // SAFETY: repr(C), four 8-byte addresses, the Slang struct.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 32);

    /// `UpdateTables` (lib/updates): libvpx's probability costs, delta bits and delta map, every
    /// entry a 32-bit word.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct UpdateTables {
        pub prob_cost: [u32; 256],
        pub update_bits: [u32; 255],
        pub map_table: [u32; 254],
        pub pad: u32,
    }

    // SAFETY: repr(C), arrays of 32-bit words and one more, no padding, the Slang struct.
    unsafe impl KernelParams for UpdateTables {}
    const _: () = assert!(size_of::<UpdateTables>() == 766 * 4);
}

/// `kernels/entropy_header.slang`: the frame's compressed header staged from its probabilities,
/// one workgroup describing each probability's symbols into device memory, which
/// [`entropy_contribute`]'s last workgroup codes.
pub mod entropy_header {
    use super::{CStr, Kernel, KernelParams};

    pub const KERNEL: Kernel = kernel!("entropy_header", group = [256, 1, 1]);

    /// Room in words for the staged symbols: one per probability the header may update, and one
    /// with a bit per transform size whose coefficient probabilities change:
    /// `lib/header_coding`'s `HEADER_ENTRIES` + 1, 1788 words.
    pub const UNIT_WORDS: usize = 2048;

    /// `HeaderParams`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        /// Device address of the frame's [`super::entropy::Frame`].
        pub frame: u64,
        /// Device address of the probabilities every frame starts from, a word per slot.
        pub defaults: u64,
        /// Device address of a [`super::entropy_choose::UpdateTables`].
        pub tables: u64,
        /// Device address of [`UNIT_WORDS`] words for the staged symbols.
        pub units: u64,
    }

    // SAFETY: repr(C), four 8-byte addresses, no padding, the Slang struct.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 32);
}

/// `kernels/entropy_modes.slang`: the entropy coder's superblocks, a workgroup each, counting its
/// symbols and transform blocks, or writing its mode info and listing them.
pub mod entropy_modes {
    use super::{CStr, Kernel, KernelParams};

    pub const KERNEL: Kernel = kernel!("entropy_modes", group = [32, 1, 1]);

    /// `ModesParams`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        /// Device address of the frame's [`super::entropy::Frame`].
        pub frame: u64,
        /// 0 to count, 1 to write.
        pub write: u32,
        pub pad: u32,
    }

    // SAFETY: repr(C), an 8-byte address then two 4-byte words, no padding, the Slang struct.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 16);
}

/// `kernels/entropy_scan.slang`: the entropy coder's layout, in one workgroup.
pub mod entropy_scan {
    use super::{CStr, Kernel};

    pub const KERNEL: Kernel = kernel!("entropy_scan", group = [256, 1, 1]);
}

/// `kernels/entropy_tokens.slang`: the entropy coder's tokens, one thread per transform block.
pub mod entropy_tokens {
    use super::{CStr, Kernel};

    pub const KERNEL: Kernel = kernel!("entropy_tokens", group = [64, 1, 1]);
    pub const KERNEL_10: Kernel = kernel!(
        "entropy_tokens",
        file = "entropy_tokens_10",
        group = [64, 1, 1]
    );
}

/// `kernels/entropy_spec.slang` and `kernels/entropy_spec4.slang`: the parallel bool coder's
/// chunks, run from every start range, their runs merged once they reach the same range
/// (`kernels/lib/spec.slangh`). The two lay the chunks out differently and write the same specs.
pub mod entropy_spec {
    use super::{CStr, Kernel, KernelParams};

    /// One chunk a workgroup: the faster layout on NVIDIA's and Intel's GPUs.
    pub const KERNEL: Kernel = kernel!("entropy_spec", group = [128, 1, 1]);

    /// Four chunks a workgroup: the faster layout on AMD's GPUs.
    pub const KERNEL4: Kernel = kernel!("entropy_spec4", group = [128, 1, 1]);

    /// The chunks a workgroup of [`KERNEL`] and of [`KERNEL4`] takes at a time.
    pub const KERNEL_CHUNKS: u32 = 1;
    pub const KERNEL4_CHUNKS: u32 = 4;

    /// `SpecParams`, and the parameters of the bool coder's other kernels that take their work in
    /// turns: `GroupParams`, `ContributeParams` and `OutputParams`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        /// Device address of the frame's [`super::entropy::Frame`].
        pub frame: u64,
        /// The workgroups dispatched (entropy_spec, entropy_group) or the threads (entropy_
        /// contribute, entropy_output).
        pub stride: u32,
        pub pad: u32,
    }

    // SAFETY: repr(C), an 8-byte address then two 4-byte words, no padding, the Slang structs.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 16);
}

/// `kernels/entropy_group.slang`: the parallel bool coder's groups of chunks, a workgroup each,
/// composed from the chunks' runs; [`entropy_spec::Params`].
pub mod entropy_group {
    use super::{CStr, Kernel};

    pub const KERNEL: Kernel = kernel!("entropy_group", group = [128, 1, 1]);
}

/// `kernels/entropy_walk.slang`: the parallel bool coder's tiles, a thread each in one
/// workgroup: each group's start, the tile's length, and whether the frame's digits fit.
pub mod entropy_walk {
    use super::{CStr, Kernel};

    pub const KERNEL: Kernel = kernel!("entropy_walk", group = [256, 1, 1]);
}

/// `kernels/entropy_contribute.slang`: the parallel bool coder's contributions to the digits, a
/// thread per chunk; and in one more workgroup, the last, the frame's compressed header coded
/// from what [`entropy_header`] staged, into host memory where it ends at the tiles.
pub mod entropy_contribute {
    use super::{CStr, Kernel, KernelParams};

    pub const KERNEL: Kernel = kernel!("entropy_contribute", group = [64, 1, 1]);

    /// `ContributeParams`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        /// Device address of the frame's [`super::entropy::Frame`].
        pub frame: u64,
        /// The threads dispatched for the chunks, which take the frame's chunks in turn.
        pub threads: u32,
        /// The workgroup that codes the header: the one after the chunks'.
        pub header_group: u32,
        /// Device address of `scratch_bytes` for the header's bytes.
        pub scratch: u64,
        /// Device address, in host memory, of `room` bytes that end where the tiles start.
        pub out: u64,
        /// Device address, in host memory, of a word for the header's length.
        pub length: u64,
        /// Device address of the symbols [`entropy_header`] staged.
        pub units: u64,
        pub scratch_bytes: u32,
        pub room: u32,
        /// Nonzero for a lossless frame, and for an inter frame whose references' sign biases
        /// differ.
        pub lossless: u32,
        pub compound_allowed: u32,
    }

    // SAFETY: repr(C), an 8-byte address, two 4-byte words, four addresses and four words, no
    // padding, the Slang struct.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 64);
}

/// `kernels/entropy_output.slang`: the parallel bool coder's bytes, a thread per word, and each
/// superblock's bits; [`entropy_spec::Params`].
pub mod entropy_output {
    use super::{CStr, Kernel};

    pub const KERNEL: Kernel = kernel!("entropy_output", group = [64, 1, 1]);
}

/// `kernels/gather_tiles.slang`: the coded tiles, from their slots into one buffer as the frame
/// carries them. Each thread makes every `threads`th 32-bit word of the output.
pub mod gather_tiles {
    use super::{CStr, Kernel, KernelParams};

    pub const KERNEL: Kernel = kernel!("gather_tiles", group = [64, 1, 1]);

    /// `GatherParams`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        pub slots: u64,
        pub sizes: u64,
        pub out: u64,
        /// Three words: the output's length in bytes, with the top bit set where the frame was
        /// not gathered, its tiles over `limit`, one over its slot or the frame not coded for
        /// want of room, and the rest is their length, estimated for a frame not coded; then the
        /// bits of the frame's changed superblocks and of its refined ones. And a fourth, the
        /// compressed header's length, which [`entropy_contribute`] wrote.
        pub length: u64,
        /// Per tile, the bits of its changed superblocks and of its refined ones.
        pub parts: u64,
        /// The entropy coder's layout (see [`super::entropy::Frame`]), and its digits, of
        /// which the gather clears those the frame used.
        pub layout: u64,
        pub digits: u64,
        pub tiles: u32,
        pub capacity: u32,
        /// The threads dispatched.
        pub threads: u32,
        /// The most bytes the tiles may take.
        pub limit: u32,
    }

    // SAFETY: repr(C), seven 8-byte addresses then four 4-byte words, no padding, the order of
    // the Slang struct.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 72);
}

/// `kernels/scene_estimate.slang`: a scene change's histogram of its blocks' coefficient magnitudes
/// per superblock, for the pick's bound on its size, one workgroup per superblock (D270).
pub mod scene_estimate {
    use super::{CStr, Kernel, KernelParams};

    pub const KERNEL: Kernel = kernel!("scene_estimate", group = [64, 1, 1]);
    pub const KERNEL_10: Kernel = kernel!(
        "scene_estimate",
        file = "scene_estimate_10",
        group = [64, 1, 1]
    );

    /// The histogram's bins: `vp9e_core::rate::ESTIMATE_BINS`.
    pub const BINS: usize = 52;

    /// `EstimateParams`. The planes are the source's and LAST's, Y, U and V, of one size.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        pub source_y: u64,
        pub source_u: u64,
        pub source_v: u64,
        pub last_y: u64,
        pub last_u: u64,
        pub last_v: u64,
        /// One word per superblock: change detection's classes (bit 1 where unchanged) and luma
        /// sums of absolute differences.
        pub statics: u64,
        pub sads: u64,
        /// One word: scene detection's running average.
        pub scene: u64,
        /// [`BINS`] words, zero before the frame: on a scene change, each superblock's histogram
        /// added in.
        pub histogram: u64,
        /// Samples per row, luma and chroma; the luma's visible size.
        pub stride_y: u32,
        pub stride_uv: u32,
        pub width: u32,
        pub height: u32,
        pub sb_cols: u32,
        pub sb_count: u32,
        /// `vp9e_core::rate::Scene`: 0 off, 1 track, 2 detect; only 2 measures.
        pub scene_mode: u32,
        pub pad: u32,
    }

    // SAFETY: repr(C), ten 8-byte addresses then eight 4-byte words, no padding, the order of the
    // Slang struct.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 112);
}

/// `kernels/rate_pick.slang`: a P frame's quantizer, from the macroblocks of the superblocks that
/// are not static, as `vp9e_core::rate::pick_q` chooses it, and what depends on it, into the
/// frame's coding and filter parameters and its header. One 256-thread workgroup.
pub mod residual_sse {
    use super::{CStr, Kernel, KernelParams};

    pub const KERNEL: Kernel = kernel!("residual_sse", group = [64, 1, 1]);
    pub const KERNEL_10: Kernel =
        kernel!("residual_sse", file = "residual_sse_10", group = [64, 1, 1]);

    /// `ResidualParams`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        pub source_y: u64,
        pub source_u: u64,
        pub source_v: u64,
        /// The previous frame's reconstruction.
        pub recon_y: u64,
        pub recon_u: u64,
        pub recon_v: u64,
        /// One word per superblock: bit 1 set where its source is unchanged.
        pub statics: u64,
        /// One word per superblock: the quantizer index it was last coded at.
        pub last_q: u64,
        /// Out, three words per superblock: its residual's squared error, luma, U and V; zeros
        /// for a superblock no refinement prices.
        pub sse: u64,
        /// Samples per luma row, a multiple of 64.
        pub stride_y: u32,
        /// The visible size.
        pub width: u32,
        pub height: u32,
        pub sb_cols: u32,
        /// The finest quantizer index a refinement reaches.
        pub floor: u32,
        pub pad: u32,
    }

    // SAFETY: repr(C), nine 8-byte addresses then six 4-byte words, no padding, the order of the
    // Slang struct.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 96);
}

pub mod rate_pick {
    use super::intra_sb::Quantizer;
    use super::loop_filter::Levels;
    use super::{CStr, Kernel, KernelParams};

    pub const KERNEL: Kernel = kernel!("rate_pick", group = [256, 1, 1]);

    /// `PickParams`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        /// Device address of the frame's [`Frame`].
        pub frame: u64,
    }

    // SAFETY: repr(C), one 8-byte address, the Slang struct.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 8);

    /// `PickFrame`, read from a buffer.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Frame {
        /// One word per superblock in raster order: bit 1 set where its source is unchanged, bit
        /// 0 where it has also settled; the kernel rewrites bit 0, set where the frame leaves the
        /// superblock static, and sets bit 2 where it refreshes it.
        pub statics: u64,
        /// One word per superblock: the quantizer index it was last coded at, which the kernel
        /// sets for those the frame codes, keeping the values it found in `saved_q`.
        pub last_q: u64,
        pub saved_q: u64,
        /// One word per superblock: its history (D48), which prices its refinement, and which
        /// the kernel keeps in `saved_history`.
        pub history: u64,
        pub saved_history: u64,
        /// 256 words: bits per macroblock at each quantizer index, scaled by 2^9.
        pub bits_per_mb: u64,
        /// A [`Picked`] for each quantizer index.
        pub table: u64,
        /// Out: the frame's [`Picked`], then its refresh quantizer's.
        pub picked: u64,
        /// Out, in host memory, [`RESULT_WORDS`] words: the quantizer index, the changed
        /// macroblocks, the refinement's bits before the refinement factor, the unchanged
        /// superblocks coded, the superblocks left with something to gain, the macroblocks of the
        /// unchanged superblocks coded, the macroblocks refreshed, the refresh quantizer (the
        /// frame's for none), the superblock the next frame's refresh starts from, 1 for a scene
        /// change, 0 for none, and the residual model's price of the refined superblocks it
        /// decides (D163), whose bits the third word leaves out.
        pub result: u64,
        /// The frame's target, and half the cap on its size, in bits.
        pub target: i64,
        pub limit: i64,
        /// Nonzero: the quantizer is `fixed_q`, but for the cap.
        pub fixed: u32,
        pub fixed_q: u32,
        pub best: u32,
        pub worst: u32,
        /// 0 none, 1 the quantizer kept in the window, 2 the same with an overshoot before.
        pub window: u32,
        pub window_low: u32,
        pub window_high: u32,
        pub range_low: u32,
        pub range_high: u32,
        pub beyond_worst: u32,
        /// What re-coding a macroblock costs before any residual, scaled by 2^9.
        pub recode_bits: u32,
        pub mi_rows: u32,
        pub mi_cols: u32,
        pub sb_cols: u32,
        pub sb_count: u32,
        /// The refinement factor, 16.16.
        pub refinement_scale: u32,
        /// The static map's two refresh words (D137): the superblock the refresh's scan starts
        /// from, which the kernel moves to where it stops; and out, the frame's segment tree
        /// probability 1. And the refresh's quota of 8x8 blocks, 0 for none.
        pub refresh: u64,
        pub refresh_cells: u32,
        /// Scene detection (D156): 0 none, 1 the running average only, 2 the average and the
        /// detection.
        pub scene_mode: u32,
        /// One word per superblock: the sum of absolute differences of its luma from the previous
        /// frame's, from change detection.
        pub sads: u64,
        /// One word: the running average of the frame's sampled sums, which the kernel moves,
        /// keeping the value it found in `saved_scene`.
        pub scene: u64,
        pub saved_scene: u64,
        /// Three words per superblock: its residual's squared error, luma, U and V (D163). And a
        /// [`ResidualTables`].
        pub sse: u64,
        pub residual: u64,
        /// On a scene change (D270): [`super::scene_estimate::BINS`] words, the frame's
        /// histogram, which the kernel zeroes once it has read them; and a [`Bounds`].
        pub histogram: u64,
        pub bounds: u64,
        /// [`Picked::sad_per_bit`] and [`Picked::rdmult`] at `range_high` under a bitrate, in place
        /// of the table's (D290).
        pub coarsest_sad_per_bit: u32,
        pub coarsest_rdmult: u32,
    }

    // SAFETY: repr(C), nine 8-byte addresses, two 8-byte integers, sixteen 4-byte words, an
    // 8-byte address, two 4-byte words, seven 8-byte addresses and two 4-byte words, no padding,
    // the order of the Slang struct.
    unsafe impl KernelParams for Frame {}
    const _: () = assert!(size_of::<Frame>() == 232);

    /// A scene change's bound on its size at each quantizer index (D270): for each, the bits each
    /// bin of the histogram's coefficients may take, scaled by 2^8.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Bounds {
        pub weights: [[u32; super::scene_estimate::BINS]; 256],
    }

    // SAFETY: repr(C), 4-byte words.
    unsafe impl KernelParams for Bounds {}

    /// The residual model's tables (D163): `vp9e_core::rate`'s `RESIDUAL_RATE_Q10` and
    /// `RESIDUAL_XSQ_Q10`, then `residual_step` at each quantizer index.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct ResidualTables {
        pub words: [u32; 464],
    }

    // SAFETY: repr(C), 4-byte words.
    unsafe impl KernelParams for ResidualTables {}

    /// The words of a frame's result.
    pub const RESULT_WORDS: usize = 11;

    /// What depends on a P frame's quantizer: `PICKED_WORDS` words.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Picked {
        pub quant_y: Quantizer,
        pub quant_uv: Quantizer,
        pub sad_per_bit: u32,
        pub rdmult: u32,
        /// The refresh quantizer at this one (D137, `vp9e_core::rate::refresh_q`).
        pub refresh_q: u32,
        pub pad: u32,
        pub levels: Levels,
    }

    // SAFETY: repr(C), 4-byte words throughout, no padding.
    unsafe impl KernelParams for Picked {}
    const _: () = assert!(size_of::<Picked>() == 80 * 4);

    /// A [`Picked`] for each quantizer index, read from a buffer.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Table {
        pub picked: [Picked; 256],
    }

    // SAFETY: repr(C), an array of padding-free structs.
    unsafe impl KernelParams for Table {}
    const _: () = assert!(size_of::<Table>() == 256 * 80 * 4);
}

/// `kernels/replace_frame.slang`: the state behind a frame over the size cap put back as it was,
/// range by range, when the gather marked the frame. One 256-thread workgroup.
pub mod replace_frame {
    use super::{CStr, Kernel, KernelParams};

    pub const KERNEL: Kernel = kernel!("replace_frame", group = [256, 1, 1]);

    /// `ReplaceParams`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Params {
        /// The gather's length word, in host memory.
        pub length: u64,
        /// Device address of `count` [`Range`]s.
        pub ranges: u64,
        /// With `check_status` not 0, device address of the inter coder's status word: a frame
        /// whose status is not 0 is marked and replaced as one over the cap.
        pub status: u64,
        pub count: u32,
        pub check_status: u32,
    }

    // SAFETY: repr(C), three 8-byte addresses then two 4-byte words, no padding, the order of the
    // Slang struct.
    unsafe impl KernelParams for Params {}
    const _: () = assert!(size_of::<Params>() == 32);

    /// `Range`: `words` words copied from `from` to `to`, or filled with `fill` when it is not 0.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Range {
        pub from: u64,
        pub to: u64,
        pub words: u32,
        pub fill: u32,
    }

    // SAFETY: repr(C), two 8-byte addresses then two 4-byte words, no padding.
    unsafe impl KernelParams for Range {}
    const _: () = assert!(size_of::<Range>() == 24);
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
