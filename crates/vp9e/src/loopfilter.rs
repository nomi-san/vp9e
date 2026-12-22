//! The loop filter on the GPU (specification 8.8): every edge point's decision for the whole frame
//! at once, then a coded frame's reconstruction filtered in place, superblocks on one diagonal of
//! 2 row + column at a time, as `kernels/loop_filter.slang` explains.

use vp9e_core::compressed::TxMode;
use vp9e_core::header::Profile;
use vp9e_gpu::{Error, Gpu, GpuBuffer};
use vp9e_kernels::{loop_filter, loop_filter_edges, param_bytes};

use crate::frame::FrameOutput;
use crate::intra::word;
use crate::source::check_profile;

/// How a frame is filtered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FilterParams {
    /// The filter level by segment, reference (intra, LAST, GOLDEN, ALTREF) and mode type (0 for
    /// intra modes and ZEROMV, 1 for the other inter modes): the specification's LvlLookup. All 0
    /// leaves the frame as it is.
    pub levels: [[[u8; 2]; 4]; 8],
    pub sharpness: u8,
    /// The frame's transform mode, which gives its blocks' transform sizes; not `Select`.
    pub tx_mode: TxMode,
}

/// The loop filter kernels, loaded, for frames of one bit depth.
#[derive(Debug)]
pub struct FrameFilter<K> {
    edges: K,
    kernel: K,
    profile: Profile,
}

impl<K> FrameFilter<K> {
    /// Loads the kernels for frames of `profile`.
    pub fn new<G: Gpu<Kernel = K>>(gpu: &G, profile: Profile) -> Result<Self, Error> {
        let kernel = match profile {
            Profile::Zero => &loop_filter::KERNEL,
            Profile::Two => &loop_filter::KERNEL_10,
        };
        Ok(Self {
            edges: gpu.load(&loop_filter_edges::KERNEL)?,
            kernel: gpu.load(kernel)?,
            profile,
        })
    }

    /// Records the filtering of `out`'s reconstruction in place, by `out`'s blocks.
    ///
    /// The host writes the parameters into `out`'s staging memory now, so no earlier recording
    /// into the same `out` may still be in flight.
    pub fn record<G: Gpu<Kernel = K>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        out: &FrameOutput<G::Buffer>,
        params: &FilterParams,
    ) -> Result<(), Error> {
        self.record_at(gpu, batch, out, params, None)
    }

    /// [`Self::record`], with the levels read from the device address `levels`, a
    /// [`loop_filter::Levels`], instead of `params`, when given: the GPU's, for a frame whose
    /// quantizer it chose ([`crate::pick`]).
    pub fn record_at<G: Gpu<Kernel = K>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        out: &FrameOutput<G::Buffer>,
        params: &FilterParams,
        levels: Option<u64>,
    ) -> Result<(), Error> {
        check_profile(&out.recon, self.profile)?;
        if levels.is_none() && params.levels.iter().flatten().flatten().all(|&l| l == 0) {
            return Ok(());
        }
        let (width, height) = (out.recon.width, out.recon.height);
        let (mi_rows, mi_cols) = (height.div_ceil(8), width.div_ceil(8));
        let (sb_rows, sb_cols) = (mi_rows.div_ceil(8), mi_cols.div_ceil(8));
        let frame_size = size_of::<loop_filter::Frame>();
        let frame = loop_filter::Frame {
            recon_y: out.recon.planes[0].address(),
            recon_u: out.recon.planes[1].address(),
            recon_v: out.recon.planes[2].address(),
            grid: out.grid.address(),
            levels: match levels {
                Some(levels) => levels,
                None => {
                    out.filter.address()
                        + u64::try_from(frame_size).map_err(|_| Error::OutOfBounds)?
                }
            },
            edges: out.filter_edges.address(),
            stride_y: word(out.recon.strides()[0])?,
            mi_rows: word(mi_rows)?,
            mi_cols: word(mi_cols)?,
            sb_cols: word(sb_cols)?,
            tx_mode: params.tx_mode as u32,
            sharpness: u32::from(params.sharpness),
        };
        let levels = loop_filter::Levels {
            lvl: params.levels.map(|r| r.map(|m| m.map(u32::from))),
        };
        out.filter_staging.write(0, param_bytes(&frame))?;
        out.filter_staging.write(frame_size, param_bytes(&levels))?;
        let bytes = frame_size + size_of::<loop_filter::Levels>();
        gpu.copy(batch, &out.filter_staging, 0, &out.filter, 0, bytes)?;
        let params = loop_filter::Params {
            frame: out.filter.address(),
            diagonal: 0,
            pad: 0,
        };
        gpu.dispatch(
            batch,
            &self.edges,
            [word(sb_rows * sb_cols)?, 1, 1],
            &params,
        )?;
        // Superblocks (row, column) with 2 row + column on the diagonal, the column in the frame.
        for diagonal in 0..2 * (sb_rows - 1) + sb_cols {
            let first = if diagonal >= sb_cols {
                (diagonal - sb_cols + 2) / 2
            } else {
                0
            };
            let last = (diagonal / 2).min(sb_rows - 1);
            if last < first {
                continue;
            }
            let params = loop_filter::Params {
                frame: out.filter.address(),
                diagonal: word(diagonal)?,
                pad: 0,
            };
            // A workgroup for each superblock's luma, U and V.
            gpu.dispatch(
                batch,
                &self.kernel,
                [word(last - first + 1)?, 3, 1],
                &params,
            )?;
        }
        Ok(())
    }
}
