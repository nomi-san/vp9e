//! Static superblocks: those whose source is the previous frame's, sample for sample, in every
//! plane, and that the frame does not code again. An inter frame codes their blocks in the static
//! segment, where blocks skip, predict from LAST with the zero vector and are not loop filtered,
//! as libvpx's active map does for the parts of a screen that have not changed. Neither the
//! motion search nor the mode decision spends time on them.
//!
//! Change detection ([`ChangeDetector`]) finds the unchanged superblocks, and which of them have
//! settled, the previous frame having skipped every block of them, or have been unchanged for
//! [`SETTLE_FRAMES`] frames in a row. The frame's quantizer choice ([`crate::pick`]) then decides:
//! an unchanged superblock last coded at a coarser quantizer is refined, one at the frame's own is
//! coded again until it settles, and the rest stay static, keeping the quality they reached
//! (D30, D31, D41, D45). [`StaticMap::last_q`] keeps each superblock's last quantizer.
//!
//! A frame that changes most of its macroblocks may also refresh some of its changed superblocks
//! at a finer quantizer, in the refresh segment ([`REFRESH_SEGMENT`], D137): the quantizer choice
//! picks them and [`StaticMap::refresh`] keeps where its scan goes on.
//!
//! Change detection also sums each superblock's absolute luma differences from the previous
//! frame ([`StaticMap::sads`]), from which the quantizer choice detects a scene change and keeps
//! its running average in [`StaticMap::scene`] (D156); and, for the unchanged superblocks a
//! refinement may price, their residual's squared error against the previous reconstruction
//! ([`StaticMap::sse`], D163).

use vp9e_core::block::BlockSize;
use vp9e_core::header::{Profile, SegmentData, SegmentFeatures, SegmentMapUpdate, Segmentation};
use vp9e_core::modes::{BlockInfo, InterMode, Mv, Prediction, RefFrame};
use vp9e_gpu::{Error, Gpu, GpuBuffer, Memory};
use vp9e_kernels::{residual_sse, static_sb};

use crate::frame::{FrameOutput, cell_words};
use crate::intra::word;
use crate::source::{GpuPicture, check_profile, kernel_of};

/// The unchanged frames after which a superblock is static even if it has not settled. Some
/// blocks never settle, re-coding a little residual every frame; by the 8th unchanged frame a
/// still screen has 99.6% of the quality re-coding gives it.
pub const SETTLE_FRAMES: u32 = 8;

/// The static segment. Every other block is in segment 0, which carries no features: AMD's
/// D3D11VA decoder keeps applying segment 0's loop filter level once a frame turns segmentation
/// off.
pub const STATIC_SEGMENT: u8 = 1;

/// The refresh segment (D137): the blocks of the changed superblocks a frame refreshes, at the
/// refresh quantizer, which the header gives as the segment's quantizer delta.
pub const REFRESH_SEGMENT: u8 = 2;

/// The segment tree's probability that a block's id is 0 or 1 rather than 2 or 3, out of 256, in
/// a frame that refreshes moved content (D104's value) and in one that does not. The quantizer
/// choice picks one for each frame, and the header carries it either way, coded as a literal
/// (any value but 255 is), so its length does not depend on the choice.
pub const REFRESH_TREE_PROB: u8 = 192;
pub const PLAIN_TREE_PROB: u8 = 254;

/// The segment tree's probabilities, the second [`PLAIN_TREE_PROB`] until the quantizer choice
/// says otherwise. Ids 0 to 2 only: the first bit is always 0; the last is 0 for about 9 in 10 of
/// the blocks whose id the previous map does not predict, on desktop captures, a still screen and
/// a scroll.
const TREE_PROBS: [u8; 7] = [255, PLAIN_TREE_PROB, 255, 233, 255, 255, 255];

/// The probabilities, out of 256, that a block's id is not the one the previous map predicts, by
/// how many of the blocks above and to the left took theirs, measured as above. Segments change in
/// regions, so a block whose neighbours kept theirs almost always keeps its own.
const PREDICTION_PROBS: [u8; 3] = [251, 21, 1];

/// The segmentation of every inter frame: a map update predicted from the previous frame's map,
/// so that a block that keeps its segment costs a fraction of a bit; the static segment's
/// features: skip, LAST, and a loop filter level 63 below the frame's, which makes it 0; and the
/// refresh segment's quantizer delta, 0 until the frame's quantizer choice sets it (D137), present
/// in every frame so that the header's length does not depend on it.
pub fn segmentation() -> Segmentation {
    let mut features = [SegmentFeatures::default(); 8];
    features[usize::from(STATIC_SEGMENT)] = SegmentFeatures {
        alt_q: None,
        alt_lf: Some(-63),
        ref_frame: Some(1),
        skip: true,
    };
    features[usize::from(REFRESH_SEGMENT)] = SegmentFeatures {
        alt_q: Some(0),
        ..SegmentFeatures::default()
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

/// A static block: in the static segment, skipped, predicting from LAST with the zero vector,
/// and so in the largest transform size that fits under P frames' TX_MODE_SELECT.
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
        tx_size: size.max_tx_size(),
    }
}

/// A static block's mode-info cell without its size, which the kernels add, and its transform
/// size, which its size implies.
pub(crate) fn static_cell() -> u32 {
    cell_words(&static_block(BlockSize::B8x8))[0] & !0x6f
}

/// Which superblocks of a frame are static, how long each has been unchanged, and the quantizer
/// each was last coded at. Every key frame codes every superblock afresh, so the map must
/// [`restart`](Self::restart) with each one, the first included.
#[derive(Debug)]
pub struct StaticMap<B> {
    /// One word per superblock in raster order: bit 1 set where its source is unchanged, and bit
    /// 0, after change detection, where it has also settled; after the quantizer choice, where it
    /// is static.
    pub statics: B,
    /// One word per superblock: how many frames in a row its source has been unchanged, up to
    /// [`SETTLE_FRAMES`].
    pub ages: B,
    /// The counts before the last frame's change detection, for a frame that is replaced or coded
    /// again.
    pub saved: B,
    /// One word per superblock: the quantizer index it was last coded at, and the indices before
    /// the last frame's quantizer choice, for a frame that is replaced or coded again.
    pub last_q: B,
    pub saved_q: B,
    /// One word per superblock: its [`vp9e_core::rate::History`], which the entropy coder sets,
    /// and the words before the last frame's quantizer choice, for a frame that is replaced or
    /// coded again.
    pub history: B,
    pub saved_history: B,
    /// Three words for the refresh of moved content (D137): the superblock the next frame's scan
    /// starts from, which the quantizer choice moves; the segment tree's probability 1 it chose
    /// for its frame, [`REFRESH_TREE_PROB`] if the frame refreshes and [`PLAIN_TREE_PROB`] if
    /// not, which the entropy coder reads; and the superblock its frame's scan started from, for
    /// a frame that is coded again.
    pub refresh: B,
    /// One word per superblock: the sum of absolute differences between its visible luma samples
    /// and the previous frame's, from change detection (D156), on the scale of 8-bit samples.
    pub sads: B,
    /// One word: scene detection's running average of the frame's sampled sums (libvpx's
    /// `avg_source_sad`), which the quantizer choice updates and key frames keep; and the word
    /// before the last frame's quantizer choice, for a frame that is replaced (D156).
    pub scene: B,
    pub saved_scene: B,
    /// Three words per superblock: the summed squared error of its residual against the previous
    /// frame's reconstruction, luma, U and V, in the frame's own samples, for the unchanged
    /// superblocks last coded above the refinement's floor, zeros for the others (D163).
    pub sse: B,
    /// [`crate::estimate::BINS`] words: on a scene change, the frame's histogram of coefficient
    /// magnitudes, which the quantizer choice bounds the frame's size with and then zeroes
    /// (D270).
    pub histogram: B,
    /// The frame's size.
    pub width: usize,
    pub height: usize,
}

impl<B: GpuBuffer> StaticMap<B> {
    pub fn new<G: Gpu<Buffer = B>>(gpu: &G, width: usize, height: usize) -> Result<Self, Error> {
        let superblocks = width.div_ceil(64) * height.div_ceil(64);
        Ok(Self {
            statics: gpu.alloc(4 * superblocks, Memory::Device)?,
            ages: gpu.alloc(4 * superblocks, Memory::Device)?,
            saved: gpu.alloc(4 * superblocks, Memory::Device)?,
            last_q: gpu.alloc(4 * superblocks, Memory::Device)?,
            saved_q: gpu.alloc(4 * superblocks, Memory::Device)?,
            history: gpu.alloc(4 * superblocks, Memory::Device)?,
            saved_history: gpu.alloc(4 * superblocks, Memory::Device)?,
            refresh: gpu.alloc(12, Memory::Device)?,
            sads: gpu.alloc(4 * superblocks, Memory::Device)?,
            scene: gpu.alloc(4, Memory::Device)?,
            saved_scene: gpu.alloc(4, Memory::Device)?,
            sse: gpu.alloc(12 * superblocks, Memory::Device)?,
            histogram: gpu.alloc(4 * crate::estimate::BINS, Memory::Device)?,
            width,
            height,
        })
    }

    /// Records the restart of every superblock's count of unchanged frames, and its last
    /// quantizer, for a key frame at quantizer index `q`; and of the refresh's scan, at the first
    /// superblock, as libvpx's at a key frame.
    pub fn restart<G: Gpu<Buffer = B>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        q: u8,
    ) -> Result<(), Error> {
        gpu.fill(batch, &self.ages, 0, self.ages.size(), 0)?;
        gpu.fill(batch, &self.last_q, 0, self.last_q.size(), u32::from(q))?;
        gpu.fill(batch, &self.refresh, 0, self.refresh.size(), 0)
    }

    /// Records the map's return to what the last frame's change detection started from, for
    /// another attempt at the frame (D279): its counts of unchanged frames, last quantizers and
    /// histories, and the refresh's start, so that the attempt refreshes the same superblocks and
    /// its size follows from the last attempt's. Scene detection's average has taken the frame
    /// already.
    pub fn rewind<G: Gpu<Buffer = B>>(&self, gpu: &G, batch: &mut G::Batch) -> Result<(), Error> {
        for (from, to) in [
            (&self.saved, &self.ages),
            (&self.saved_q, &self.last_q),
            (&self.saved_history, &self.history),
        ] {
            gpu.copy(batch, from, 0, to, 0, to.size())?;
        }
        gpu.copy(batch, &self.refresh, 8, &self.refresh, 0, 4)
    }

    /// Records the start of scene detection's running average at zero, as libvpx's starts, for a
    /// session's first frame: the key frames after it keep the average (D156). And of the scene
    /// change's histogram, which each pick that reads it zeroes again (D270).
    pub fn start_scene<G: Gpu<Buffer = B>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
    ) -> Result<(), Error> {
        gpu.fill(batch, &self.scene, 0, self.scene.size(), 0)?;
        gpu.fill(batch, &self.histogram, 0, self.histogram.size(), 0)
    }
}

/// The change detection kernel and the residual's, loaded, for frames of one bit depth.
#[derive(Debug)]
pub struct ChangeDetector<K> {
    kernel: K,
    residual: K,
    profile: Profile,
}

impl<K> ChangeDetector<K> {
    /// Loads the kernels for frames of `profile`.
    pub fn new<G: Gpu<Kernel = K>>(gpu: &G, profile: Profile) -> Result<Self, Error> {
        let load = |eight, ten| gpu.load(&kernel_of(profile, eight, ten));
        Ok(Self {
            kernel: load(static_sb::KERNEL, static_sb::KERNEL_10)?,
            residual: load(residual_sse::KERNEL, residual_sse::KERNEL_10)?,
            profile,
        })
    }

    /// Records the search for the unchanged and settled superblocks of `source` into `out`, with
    /// `prev` the previous frame's source and `prev_frame` its coded blocks, all of the same size,
    /// updates `out`'s counts of unchanged frames, and sums each superblock's absolute luma
    /// differences into `out.sads`; then, for the unchanged superblocks last coded above `floor`,
    /// the finest quantizer index a refinement reaches, the squared error of their residual
    /// against `prev_frame`'s reconstruction into `out.sse`.
    #[expect(
        clippy::too_many_arguments,
        reason = "two pictures, the frame before's blocks, the output and the floor"
    )]
    pub fn record<G: Gpu<Kernel = K>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        source: &GpuPicture<G::Buffer>,
        prev: &GpuPicture<G::Buffer>,
        prev_frame: &FrameOutput<G::Buffer>,
        out: &StaticMap<G::Buffer>,
        floor: u8,
    ) -> Result<(), Error> {
        let (width, height) = (source.width, source.height);
        let recon = &prev_frame.recon;
        for picture in [source, prev, recon] {
            check_profile(picture, self.profile)?;
        }
        if (prev.width, prev.height) != (width, height)
            || (recon.width, recon.height) != (width, height)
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
            prev_grid: prev_frame.grid.address(),
            statics: out.statics.address(),
            ages: out.ages.address(),
            saved: out.saved.address(),
            stride_y: word(source.strides()[0])?,
            width: word(width)?,
            height: word(height)?,
            sb_cols: word(sb_cols)?,
            mi_rows: word(height.div_ceil(8))?,
            mi_cols: word(width.div_ceil(8))?,
            settle_frames: SETTLE_FRAMES,
            pad: 0,
            sads: out.sads.address(),
        };
        let groups = [word(sb_cols * height.div_ceil(64))?, 1, 1];
        gpu.dispatch(batch, &self.kernel, groups, &params)?;
        let residual = residual_sse::Params {
            source_y: source.planes[0].address(),
            source_u: source.planes[1].address(),
            source_v: source.planes[2].address(),
            recon_y: recon.planes[0].address(),
            recon_u: recon.planes[1].address(),
            recon_v: recon.planes[2].address(),
            statics: out.statics.address(),
            last_q: out.last_q.address(),
            sse: out.sse.address(),
            stride_y: word(source.strides()[0])?,
            width: word(width)?,
            height: word(height)?,
            sb_cols: word(sb_cols)?,
            floor: floor.into(),
            pad: 0,
        };
        gpu.dispatch(batch, &self.residual, groups, &residual)
    }
}
