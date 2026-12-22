//! Motion search on the GPU: a pyramid of the source's and LAST's luma at half and quarter size, in
//! 8-bit samples at either bit depth,
//! then a search per 16x16 block from a quarter of the size down to an eighth of a sample, or to
//! a whole sample where the block's source is screen-like. Each block also searches around its
//! vector in the previous frame, and around its superblock's jump straight up, down, left or right,
//! where those lie beyond the search's reach around zero. A fast preset searches less
//! ([`SearchDepth`]).

use vp9e_core::header::{InterpFilter, Profile};
use vp9e_core::tables::filter::SUBPEL_FILTERS;
use vp9e_gpu::{Error, Gpu, GpuBuffer, Memory};
use vp9e_kernels::{downsample, inter_sb, motion_jumps, motion_search, param_bytes};

use crate::frame::FrameOutput;
use crate::inter::upload;
use crate::intra::word;
use crate::source::{GpuPicture, check_profile, kernel_of};
use crate::statics::StaticMap;

/// How a frame's vectors are searched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MotionParams {
    /// The frame's interpolation filter, which the fractional refinements predict with; not
    /// `Switchable`.
    pub filter: InterpFilter,
    /// Refine to eighths of a sample; otherwise to quarters.
    pub allow_high_precision_mv: bool,
    pub depth: SearchDepth,
}

/// How much of the search runs: what the presets trade for speed (D292).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchDepth {
    /// The quarter-size search's reach around zero, in quarter-size samples: 16 (+-64 samples
    /// at full size) or 8.
    pub reach: u32,
    /// The finest step the fractional refinements take, in eighths of a sample: 1 as far as
    /// `allow_high_precision_mv` lets them, 4 half samples, 8 none.
    pub finest: u32,
    /// Refine at half size before the full-size refinement.
    pub half_size: bool,
    /// Search around each block's vector in the previous frame and around its superblock's jump,
    /// where those lie beyond the reach.
    pub windows: bool,
}

impl SearchDepth {
    /// All of the search.
    pub const FULL: Self = Self {
        reach: 16,
        finest: 1,
        half_size: true,
        windows: true,
    };
}

/// A level of the pyramid: its samples per row (a multiple of 4) and visible size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Level {
    stride: usize,
    width: usize,
    height: usize,
}

impl Level {
    fn half(self) -> Self {
        let (width, height) = (self.width.div_ceil(2), self.height.div_ceil(2));
        Self {
            stride: width.next_multiple_of(4),
            width,
            height,
        }
    }
}

/// Where one frame's search runs and what it finds, in device memory.
#[derive(Debug)]
pub struct MotionOutput<B> {
    /// Per 16x16 block in raster order: its vector, the row in the low 16 bits and the column in
    /// the high 16, in eighths of a sample; and its sum of absolute differences.
    pub vectors: B,
    pub costs: B,
    /// The source's luma at half and quarter size, then LAST's, in 8-bit samples.
    pub pyramid: [B; 4],
    /// Per superblock in raster order: its jump.
    jumps: B,
    frame: B,
    staging: B,
    pub(crate) width: usize,
    pub(crate) height: usize,
}

impl<B: GpuBuffer> MotionOutput<B> {
    pub fn new<G: Gpu<Buffer = B>>(gpu: &G, width: usize, height: usize) -> Result<Self, Error> {
        let full = Level {
            stride: width.next_multiple_of(64),
            width,
            height,
        };
        let (half, quarter) = (full.half(), full.half().half());
        let blocks = width.div_ceil(16) * height.div_ceil(16);
        let plane = |level: Level| gpu.alloc(level.stride * level.height, Memory::Device);
        Ok(Self {
            vectors: gpu.alloc(blocks * 4, Memory::Device)?,
            costs: gpu.alloc(blocks * 4, Memory::Device)?,
            pyramid: [plane(half)?, plane(quarter)?, plane(half)?, plane(quarter)?],
            jumps: gpu.alloc(width.div_ceil(64) * height.div_ceil(64) * 4, Memory::Device)?,
            frame: gpu.alloc(size_of::<motion_search::Frame>(), Memory::Device)?,
            staging: gpu.alloc(size_of::<motion_search::Frame>(), Memory::Host)?,
            width,
            height,
        })
    }
}

/// The motion search kernels, loaded, for frames of one bit depth, and the filters they read, in
/// device memory.
#[derive(Debug)]
pub struct MotionSearch<K, B> {
    /// To half size, from the frames' samples; to a quarter, from 8-bit ones.
    to_half: K,
    to_quarter: K,
    jumps: K,
    search: K,
    filters: B,
    profile: Profile,
}

impl<K, B: GpuBuffer> MotionSearch<K, B> {
    /// Loads the kernels for frames of `profile` and uploads the filters, waiting for the upload.
    pub fn new<G: Gpu<Kernel = K, Buffer = B>>(gpu: &G, profile: Profile) -> Result<Self, Error> {
        let load = |eight, ten| gpu.load(&kernel_of(profile, eight, ten));
        let filters = inter_sb::Filters {
            taps: SUBPEL_FILTERS.map(|filter| filter.map(|phase| phase.map(i32::from))),
        };
        Ok(Self {
            to_half: load(downsample::KERNEL, downsample::KERNEL_10)?,
            to_quarter: gpu.load(&downsample::KERNEL)?,
            jumps: gpu.load(&motion_jumps::KERNEL)?,
            search: load(motion_search::KERNEL, motion_search::KERNEL_10)?,
            filters: upload(gpu, &filters)?,
            profile,
        })
    }

    /// Records the search of every 16x16 block of `source` in `last`, of the same size, into
    /// `out`; with `statics`, of the blocks of the superblocks that are not static, the others
    /// getting the zero vector; with `prev`, the previous frame's coded blocks, each block also
    /// around its vector there; and each block around its superblock's jump, where that lies
    /// beyond the search's reach; all as deep as `params.depth`, whose reach must be 16 or 8.
    ///
    /// The host writes the search's parameters into `out`'s staging memory now, so no earlier
    /// recording into the same `out` may still be in flight.
    #[expect(
        clippy::too_many_arguments,
        reason = "two pictures, the static superblocks, the previous frame and the output"
    )]
    pub fn record<G: Gpu<Kernel = K, Buffer = B>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        source: &GpuPicture<B>,
        last: &GpuPicture<B>,
        params: &MotionParams,
        statics: Option<&StaticMap<B>>,
        prev: Option<&FrameOutput<B>>,
        out: &MotionOutput<B>,
    ) -> Result<(), Error> {
        check_profile(source, self.profile)?;
        check_profile(last, self.profile)?;
        let (width, height) = (source.width, source.height);
        if (last.width, last.height) != (width, height)
            || (out.width, out.height) != (width, height)
            || statics.is_some_and(|s| (s.width, s.height) != (width, height))
            || prev.is_some_and(|p| (p.recon.width, p.recon.height) != (width, height))
            || !matches!(params.depth.reach, 8 | 16)
        {
            return Err(Error::OutOfBounds);
        }
        let full = Level {
            stride: source.strides()[0],
            width,
            height,
        };
        let (half, quarter) = (full.half(), full.half().half());
        let [source1, source2, last1, last2] = &out.pyramid;
        for (kernel, input, from, output, to) in [
            (&self.to_half, &source.planes[0], full, source1, half),
            (&self.to_quarter, source1, half, source2, quarter),
            (&self.to_half, &last.planes[0], full, last1, half),
            (&self.to_quarter, last1, half, last2, quarter),
        ] {
            let params = downsample::Params {
                input: input.address(),
                output: output.address(),
                in_stride: word(from.stride)?,
                in_width: word(from.width)?,
                in_height: word(from.height)?,
                out_stride: word(to.stride)?,
                out_width: word(to.width)?,
                out_height: word(to.height)?,
            };
            let words = to.stride / 4 * to.height;
            gpu.dispatch(batch, kernel, [word(words.div_ceil(64))?, 1, 1], &params)?;
        }
        let (sb_cols, sb_rows) = (width.div_ceil(64), height.div_ceil(64));
        let jumps = motion_jumps::Params {
            source: source2.address(),
            last: last2.address(),
            statics: statics.map_or(0, |s| s.statics.address()),
            jumps: out.jumps.address(),
            stride: word(quarter.stride)?,
            width: word(quarter.width)?,
            height: word(quarter.height)?,
            sb_cols: word(sb_cols)?,
            use_statics: u32::from(statics.is_some()),
            pad: 0,
        };
        if params.depth.windows {
            gpu.dispatch(batch, &self.jumps, [word(sb_cols * sb_rows)?, 1, 1], &jumps)?;
        }
        let (blocks_wide, blocks_high) = (width.div_ceil(16), height.div_ceil(16));
        let frame = motion_search::Frame {
            source0: source.planes[0].address(),
            source1: source1.address(),
            source2: source2.address(),
            last0: last.planes[0].address(),
            last1: last1.address(),
            last2: last2.address(),
            filters: self.filters.address(),
            vectors: out.vectors.address(),
            costs: out.costs.address(),
            statics: statics.map_or(0, |s| s.statics.address()),
            prev_grid: prev.map_or(0, |p| p.grid.address()),
            prev_mvs: prev.map_or(0, |p| p.mvs.address()),
            jumps: out.jumps.address(),
            stride0: word(full.stride)?,
            stride1: word(half.stride)?,
            stride2: word(quarter.stride)?,
            width0: word(width)?,
            height0: word(height)?,
            width1: word(half.width)?,
            height1: word(half.height)?,
            width2: word(quarter.width)?,
            height2: word(quarter.height)?,
            blocks_wide: word(blocks_wide)?,
            blocks_high: word(blocks_high)?,
            filter: params.filter as u32,
            allow_hp: u32::from(params.allow_high_precision_mv),
            use_statics: u32::from(statics.is_some()),
            use_prev: u32::from(prev.is_some()),
            mi_cols: word(width.div_ceil(8))?,
            reach: params.depth.reach,
            finest: params.depth.finest,
            half_size: u32::from(params.depth.half_size),
            windows: u32::from(params.depth.windows),
        };
        let bytes = param_bytes(&frame);
        out.staging.write(0, bytes)?;
        gpu.copy(batch, &out.staging, 0, &out.frame, 0, bytes.len())?;
        gpu.dispatch(
            batch,
            &self.search,
            [word(blocks_wide * blocks_high)?, 1, 1],
            &motion_search::Params {
                frame: out.frame.address(),
            },
        )
    }
}
