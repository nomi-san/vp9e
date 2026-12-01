//! Static superblocks: those whose source is the previous frame's, sample for sample, in every
//! plane. An inter frame codes their blocks in the static segment, where blocks skip, predict from
//! LAST with the zero vector and are not loop filtered, as libvpx's active map does for the parts
//! of a screen that have not changed. Neither the motion search nor the mode decision spends time
//! on them.

use vp9e_core::block::BlockSize;
use vp9e_core::header::{SegmentData, SegmentFeatures, SegmentMapUpdate, Segmentation};
use vp9e_core::modes::{BlockInfo, InterMode, Mv, Prediction, RefFrame};
use vp9e_gpu::{Error, Gpu, GpuBuffer, Memory};
use vp9e_kernels::static_sb;

use crate::frame::cell_words;
use crate::intra::word;
use crate::source::GpuPicture;

/// The static segment. Every other block is in segment 0, which carries no features: AMD's
/// D3D11VA decoder keeps applying segment 0's loop filter level once a frame turns segmentation
/// off.
pub const STATIC_SEGMENT: u8 = 1;

/// The segment tree's probabilities. With ids 0 and 1 only, the first two bits are always 0; the
/// last is 0 for 91% of the blocks whose id the previous map does not predict, on desktop
/// captures, a still screen and a scroll.
const TREE_PROBS: [u8; 7] = [255, 255, 255, 233, 255, 255, 255];

/// The probabilities, out of 256, that a block's id is not the one the previous map predicts, by
/// how many of the blocks above and to the left took theirs, measured as above: 98%, 8% and 0.04%.
/// Segments change in regions, so a block whose neighbours kept theirs almost always keeps its own.
const PREDICTION_PROBS: [u8; 3] = [251, 21, 1];

/// The segmentation of every inter frame: a map update predicted from the previous frame's map,
/// so that a block that keeps its segment costs a fraction of a bit, and the static segment's
/// features: skip, LAST, and a loop filter level 63 below the frame's, which makes it 0.
pub fn segmentation() -> Segmentation {
    let mut features = [SegmentFeatures::default(); 8];
    features[usize::from(STATIC_SEGMENT)] = SegmentFeatures {
        alt_q: None,
        alt_lf: Some(-63),
        ref_frame: Some(1),
        skip: true,
    };
    Segmentation {
        enabled: true,
        map: Some(SegmentMapUpdate {
            tree_probs: TREE_PROBS,
            temporal: Some(PREDICTION_PROBS),
        }),
        data: Some(SegmentData {
            absolute: false,
            features,
        }),
    }
}

/// A static block: in the static segment, skipped, predicting from LAST with the zero vector.
pub fn static_block(size: BlockSize) -> BlockInfo {
    BlockInfo {
        size,
        skip: true,
        segment_id: STATIC_SEGMENT,
        prediction: Prediction::Inter {
            reference: RefFrame::Last,
            mode: InterMode::Zero,
            mv: Mv::ZERO,
        },
    }
}

/// A static block's mode-info cell without its size, which the kernels add.
pub(crate) fn static_cell() -> u32 {
    cell_words(&static_block(BlockSize::B8x8))[0] & !0xf
}

/// Which superblocks of a frame are static: one word each in raster order, 1 where static.
#[derive(Debug)]
pub struct StaticMap<B> {
    pub statics: B,
    /// The frame's size.
    pub width: usize,
    pub height: usize,
}

impl<B: GpuBuffer> StaticMap<B> {
    pub fn new<G: Gpu<Buffer = B>>(gpu: &G, width: usize, height: usize) -> Result<Self, Error> {
        let superblocks = width.div_ceil(64) * height.div_ceil(64);
        Ok(Self {
            statics: gpu.alloc(4 * superblocks, Memory::Device)?,
            width,
            height,
        })
    }
}

/// The change detection kernel, loaded.
#[derive(Debug)]
pub struct ChangeDetector<K> {
    kernel: K,
}

impl<K> ChangeDetector<K> {
    pub fn new<G: Gpu<Kernel = K>>(gpu: &G) -> Result<Self, Error> {
        Ok(Self {
            kernel: gpu.load(&static_sb::KERNEL)?,
        })
    }

    /// Records the comparison of `source` with `prev`, the previous frame's source, of the same
    /// size, into `out`.
    pub fn record<G: Gpu<Kernel = K>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        source: &GpuPicture<G::Buffer>,
        prev: &GpuPicture<G::Buffer>,
        out: &StaticMap<G::Buffer>,
    ) -> Result<(), Error> {
        let (width, height) = (source.width, source.height);
        if (prev.width, prev.height) != (width, height)
            || (out.width, out.height) != (width, height)
        {
            return Err(Error::OutOfBounds);
        }
        let sb_cols = width.div_ceil(64);
        let params = static_sb::Params {
            source_y: source.planes[0].address(),
            source_u: source.planes[1].address(),
            source_v: source.planes[2].address(),
            prev_y: prev.planes[0].address(),
            prev_u: prev.planes[1].address(),
            prev_v: prev.planes[2].address(),
            statics: out.statics.address(),
            stride_y: word(source.strides()[0])?,
            width: word(width)?,
            height: word(height)?,
            sb_cols: word(sb_cols)?,
        };
        gpu.dispatch(
            batch,
            &self.kernel,
            [word(sb_cols * height.div_ceil(64))?, 1, 1],
            &params,
        )
    }
}
