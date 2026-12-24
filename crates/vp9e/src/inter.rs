//! Inter frames on the GPU, for decisions the host makes or that the kernel makes from the motion
//! search. The host's vectors are settled as the decoder will derive them, one anti-diagonal of
//! superblocks at a time. Decided superblocks first merge their 16x16 blocks into larger ones
//! where one of their search vectors predicts them about as well. Decided blocks weigh their
//! candidate vectors, every superblock at once, then choose among them in rounds, half of the
//! blocks at a time, so that neighbours can agree. Every superblock then predicts its inter blocks
//! from LAST and codes their residual, decided blocks choosing skip and intra. The intra blocks may
//! then be shaped, all side by side: coded roughly, and given the sizes, transforms and modes that
//! cost least. Predicting from their neighbours' final reconstruction, they are then each coded
//! once those neighbours are, in one dispatch whose workgroups take them from a queue as they
//! become ready.
//! Each decided inter block then takes the cheapest mode that gives its vector from its final
//! candidates.

use vp9e_core::bool_coder::Prob;
use vp9e_core::compressed::TxMode;
use vp9e_core::cost;
use vp9e_core::header::{InterpFilter, Profile, Quantization, TileLayout};
use vp9e_core::probs::FrameContext;
use vp9e_core::quant::quantizer;
use vp9e_core::tables::filter::SUBPEL_FILTERS;
use vp9e_core::tables::mvref::{COUNTER_TO_CONTEXT, MODE_2_COUNTER, MV_REF_BLOCKS};
use vp9e_gpu::{Error, Gpu, GpuBuffer, Memory};
use vp9e_kernels::{KernelParams, inter_sb, intra_sb, mvref, param_bytes, rate_pick};

use crate::frame::{Decisions, FrameOutput, scans};
use crate::intra::{kernel_quantizer, word};
use crate::motion::MotionOutput;
use crate::source::{GpuPicture, check_profile, kernel_of};
use crate::statics::{StaticMap, static_cell};

/// What one inter frame is coded from and with.
#[derive(Debug)]
pub struct InterFrameParams<'a, B> {
    /// Every block's decisions: square blocks of 8x8 and larger; intra blocks with the modes DC,
    /// V, H or TM; inter blocks predicting from LAST, with NEWMV's vector. The kernel settles the
    /// vectors of the other inter modes. A block marked skipped keeps its prediction, without
    /// residual.
    pub decisions: &'a Decisions<B>,
    /// The motion search of this frame's source in LAST. When given, the kernel decides every
    /// block's modes, NEWMV's vector and skip itself, and keeps only the blocks' sizes and segment
    /// ids from `decisions`.
    pub motion: Option<&'a MotionOutput<B>>,
    /// The frame's static superblocks. When given, each static superblock's blocks are the
    /// largest squares the frame's edges allow, whatever `decisions` says, each a
    /// [`crate::statics::static_block`]; the frame must carry
    /// [`crate::statics::segmentation`].
    pub statics: Option<&'a StaticMap<B>>,
    /// LAST's picture, of the frame's size.
    pub last: &'a GpuPicture<B>,
    /// The previous frame's blocks, where the specification's `UsePrevFrameMvs` holds: the
    /// previous frame had this frame's size and was shown, and this frame is not error resilient.
    pub prev: Option<&'a FrameOutput<B>>,
    pub tiles: TileLayout,
    pub tx_mode: TxMode,
    pub quantization: Quantization,
    /// The quantizer-dependent parameters as the GPU chose them ([`crate::pick`]), a
    /// [`rate_pick::Picked`]: they replace those `quantization` gives, on the GPU, before the
    /// frame is coded. A second one follows for the superblocks the frame refreshes (D137), those
    /// `statics` marks, which their blocks are coded with.
    pub picked: Option<&'a B>,
    /// The frame's interpolation filter, not `Switchable`.
    pub filter: InterpFilter,
    pub allow_high_precision_mv: bool,
    /// With `motion`: the 16x16 blocks of `decisions` to merge into 32x32 and 64x64 blocks where
    /// one of their search vectors predicts them about as well as their own ([`Merge`]).
    pub merge: Option<Merge>,
    /// With `motion`: the rounds in which decided blocks choose their vectors, each round half of
    /// them, so that each chooses at least once in two rounds, and a vector a block takes reaches
    /// the blocks beside it the next round.
    pub choice_rounds: u32,
    /// With `motion` and [`TxMode::Select`], whether the intra blocks are shaped, given the sizes,
    /// transforms and modes that cost least by squared error and an estimated rate, from one 32x32
    /// block to 8x8 ones and 4x4 transforms. Text and interface that a window or a slide brings
    /// take fewer bits so; natural pictures hardly do. It takes `decisions` of 16x16 blocks alone,
    /// 8x8 where the frame's edge would cut them ([`crate::intra::partition`]).
    pub shape_intra: bool,
}

/// What a merge must save for the kernel to make it. A changed superblock's quadrant of four
/// 16x16 blocks becomes one 32x32 block when one of their search vectors (without the
/// eighth-sample bit) predicts the quadrant's luma with a sum of absolute differences no larger
/// than the blocks' own vectors do plus `bits32` bits, weighed by the frame's `sad_per_bit` as
/// the mode decision weighs rate; a superblock of four merged quadrants becomes one 64x64 block
/// likewise at one of the quadrants' vectors, with `bits64`. Blocks with one vector merge even at
/// 0. A block merges only where the frame's edges let the bitstream code it whole. From 2^16 up,
/// every block merges that may.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Merge {
    pub bits32: u32,
    pub bits64: u32,
}

/// The workgroups that code the intra blocks in one dispatch: at least as many as a 1080p frame's
/// 8x8 intra blocks can ever have ready at once (240, an anti-diagonal in each of four tiles), and
/// few enough that those left with nothing to take cost little (with no intra block, 512 took 4
/// us on an RTX 5060 and 4096 took 17).
const INTRA_GROUPS: u32 = 256;

/// The workgroups that take the squares of the blocks to shape: none waits for another, so as many
/// as a large GPU runs at once.
const SHAPE_GROUPS: u32 = 512;

/// VP9's motion vector prediction tables, as the kernels read them.
pub(crate) fn mvref_tables() -> mvref::Tables {
    mvref::Tables {
        search: MV_REF_BLOCKS.map(|size| size.map(|at| at.map(i32::from))),
        mode_2_counter: MODE_2_COUNTER.map(u32::from),
        counter_to_context: COUNTER_TO_CONTEXT.map(u32::from),
    }
}

/// What the mode decision counts bits with: the costs of `context`'s probabilities.
fn mode_costs(context: &FrameContext) -> inter_sb::ModeCosts {
    let pair = |p: Prob| [cost::bit(p, false), cost::bit(p, true)];
    let comps = context.mv.comps;
    inter_sb::ModeCosts {
        skip: context.skip.map(pair),
        is_inter: context.is_inter.map(pair),
        last: context.single_ref.map(|p| cost::bit(p[0], false)),
        inter_mode: context.inter_mode.map(|p| cost::inter_modes(&p)),
        y_mode: context.y_mode.map(|p| cost::intra_modes(&p)),
        uv_mode: context.uv_mode.map(|p| cost::intra_modes(&p)),
        mv_joint: cost::mv_joints(&context.mv.joints),
        mv_sign: comps.map(|c| pair(c.sign)),
        mv_class: comps.map(|c| cost::mv_classes(&c.classes)),
        mv_class0: comps.map(|c| pair(c.class0[0])),
        mv_bits: comps.map(|c| c.bits.map(pair)),
        mv_class0_fp: comps.map(|c| c.class0_fp.map(|p| cost::mv_fractions(&p))),
        mv_fp: comps.map(|c| cost::mv_fractions(&c.fp)),
        mv_class0_hp: comps.map(|c| pair(c.class0_hp)),
        mv_hp: comps.map(|c| pair(c.hp)),
    }
}

/// Uploads `tables` into a device buffer of their own, waiting for the copy.
pub(crate) fn upload<G: Gpu, T: KernelParams>(gpu: &G, tables: &T) -> Result<G::Buffer, Error> {
    let bytes = param_bytes(tables);
    let staging = gpu.alloc(bytes.len(), Memory::Host)?;
    staging.write(0, bytes)?;
    let buffer = gpu.alloc(bytes.len(), Memory::Device)?;
    let mut batch = gpu.batch()?;
    gpu.copy(&mut batch, &staging, 0, &buffer, 0, bytes.len())?;
    gpu.wait(&gpu.submit(batch)?)?;
    Ok(buffer)
}

/// The inter coding kernels, one for each pass, loaded, for frames of one bit depth, and the tables
/// they read, in device memory.
#[derive(Debug)]
pub struct InterCoder<K, B> {
    settle: K,
    candidates: K,
    choose: K,
    partition: K,
    code: K,
    code_8x8: K,
    rough: K,
    shape: K,
    prepare: K,
    intra: K,
    relabel: K,
    mvref: B,
    filters: B,
    /// The mode decision's costs, of the default probabilities, which every frame codes with (see
    /// [`crate::entropy::EntropyCoder`]).
    costs: B,
    scans: B,
    profile: Profile,
}

impl<K, B: GpuBuffer> InterCoder<K, B> {
    /// Loads the kernels for frames of `profile` and uploads their tables, waiting for the upload.
    pub fn new<G: Gpu<Kernel = K, Buffer = B>>(gpu: &G, profile: Profile) -> Result<Self, Error> {
        let load = |eight, ten| gpu.load(&kernel_of(profile, eight, ten));
        let filters = inter_sb::Filters {
            taps: SUBPEL_FILTERS.map(|filter| filter.map(|phase| phase.map(i32::from))),
        };
        Ok(Self {
            settle: gpu.load(&inter_sb::SETTLE)?,
            candidates: load(inter_sb::CANDIDATES, inter_sb::CANDIDATES_10)?,
            choose: gpu.load(&inter_sb::CHOOSE)?,
            partition: load(inter_sb::PARTITION, inter_sb::PARTITION_10)?,
            code: load(inter_sb::CODE, inter_sb::CODE_10)?,
            code_8x8: load(inter_sb::CODE_8X8, inter_sb::CODE_8X8_10)?,
            rough: load(inter_sb::ROUGH, inter_sb::ROUGH_10)?,
            shape: load(inter_sb::SHAPE, inter_sb::SHAPE_10)?,
            prepare: gpu.load(&inter_sb::PREPARE)?,
            intra: load(inter_sb::INTRA, inter_sb::INTRA_10)?,
            relabel: gpu.load(&inter_sb::RELABEL)?,
            mvref: upload(gpu, &mvref_tables())?,
            filters: upload(gpu, &filters)?,
            costs: upload(gpu, &mode_costs(&FrameContext::DEFAULT))?,
            scans: upload(gpu, &scans())?,
            profile,
        })
    }

    /// Records the coding of `source` as an inter frame into `out`, which must not be the output
    /// that holds `params.last` or `params.prev`: the kernel reads those while it writes `out`.
    ///
    /// The host writes the frame's parameters and the decisions into `out`'s staging memory now,
    /// so no earlier recording into the same `out` may still be in flight.
    pub fn record<G: Gpu<Kernel = K, Buffer = B>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        source: &GpuPicture<B>,
        params: &InterFrameParams<'_, B>,
        out: &FrameOutput<B>,
    ) -> Result<(), Error> {
        for picture in [source, params.last, &out.recon] {
            check_profile(picture, self.profile)?;
        }
        let (width, height) = (source.width, source.height);
        let (mi_rows, mi_cols) = (height.div_ceil(8), width.div_ceil(8));
        let (sb_rows, sb_cols) = (mi_rows.div_ceil(8), mi_cols.div_ceil(8));
        let same = |p: &GpuPicture<B>| (p.width, p.height) == (width, height);
        if !same(&out.recon)
            || !same(params.last)
            || params.prev.is_some_and(|prev| !same(&prev.recon))
            || params
                .motion
                .is_some_and(|m| (m.width, m.height) != (width, height))
            || params
                .statics
                .is_some_and(|s| (s.width, s.height) != (width, height))
            || (params.decisions.width, params.decisions.height) != (width, height)
        {
            return Err(Error::OutOfBounds);
        }
        let decide = params.motion.is_some();
        let shape = params.shape_intra && decide && params.tx_mode == TxMode::Select;
        let prev = params.prev.unwrap_or(out);
        let merge = params.merge.unwrap_or(Merge {
            bits32: 0,
            bits64: 0,
        });
        let frame = inter_sb::Frame {
            source_y: source.planes[0].address(),
            source_u: source.planes[1].address(),
            source_v: source.planes[2].address(),
            recon_y: out.recon.planes[0].address(),
            recon_u: out.recon.planes[1].address(),
            recon_v: out.recon.planes[2].address(),
            last_y: params.last.planes[0].address(),
            last_u: params.last.planes[1].address(),
            last_v: params.last.planes[2].address(),
            levels_y: out.levels[0].address(),
            levels_u: out.levels[1].address(),
            levels_v: out.levels[2].address(),
            nonzero_y: out.nonzero[0].address(),
            nonzero_u: out.nonzero[1].address(),
            nonzero_v: out.nonzero[2].address(),
            grid: out.grid.address(),
            mvs: out.mvs.address(),
            round_mvs: out.round_mvs.address(),
            choices: out.choices.address(),
            prev_grid: prev.grid.address(),
            prev_mvs: prev.mvs.address(),
            mvref: self.mvref.address(),
            filters: self.filters.address(),
            costs: self.costs.address(),
            searched: params.motion.map_or(0, |m| m.vectors.address()),
            statics: params.statics.map_or(0, |s| s.statics.address()),
            scans: self.scans.address(),
            intra_waits: out.intra_waits.address(),
            intra_queue: out.intra_queue.address(),
            intra_counters: out.intra_counters.address(),
            stride_y: word(source.strides()[0])?,
            mi_rows: word(mi_rows)?,
            mi_cols: word(mi_cols)?,
            sb_cols: word(sb_cols)?,
            tile_cols_log2: u32::from(params.tiles.log2_cols),
            tx_mode: params.tx_mode as u32,
            width: word(width)?,
            height: word(height)?,
            filter: params.filter as u32,
            allow_hp: u32::from(params.allow_high_precision_mv),
            use_prev: u32::from(params.prev.is_some()),
            decide: u32::from(decide),
            sad_per_bit: cost::sad_per_bit(params.quantization.base_q_idx, self.profile),
            rdmult: cost::rdmult(params.quantization.base_q_idx, self.profile),
            use_statics: u32::from(params.statics.is_some()),
            static_cell: static_cell(),
            merge32: merge.bits32.min(1 << 16),
            merge64: merge.bits64.min(1 << 16),
            quant_y: kernel_quantizer(quantizer(&params.quantization, 0, self.profile)),
            quant_uv: kernel_quantizer(quantizer(&params.quantization, 1, self.profile)),
            refresh: match params.picked {
                Some(picked) => {
                    picked.address() + u64::try_from(size_of::<rate_pick::Picked>()).unwrap_or(0)
                }
                None => 0,
            },
            shape_intra: u32::from(shape),
            pad: 0,
        };
        let frame_bytes = param_bytes(&frame);
        out.staging.write(0, frame_bytes)?;
        gpu.copy(batch, &out.staging, 0, &out.frame, 0, frame_bytes.len())?;
        if let Some(picked) = params.picked {
            use core::mem::offset_of;
            use inter_sb::Frame;
            use rate_pick::Picked;
            let quantizer = size_of::<intra_sb::Quantizer>();
            for (from, to, bytes) in [
                (
                    offset_of!(Picked, quant_y),
                    offset_of!(Frame, quant_y),
                    quantizer,
                ),
                (
                    offset_of!(Picked, quant_uv),
                    offset_of!(Frame, quant_uv),
                    quantizer,
                ),
                (
                    offset_of!(Picked, sad_per_bit),
                    offset_of!(Frame, sad_per_bit),
                    4,
                ),
                (offset_of!(Picked, rdmult), offset_of!(Frame, rdmult), 4),
            ] {
                gpu.copy(batch, picked, from, &out.frame, to, bytes)?;
            }
        }
        let decisions = params.decisions;
        let cells = decisions.cells.size().min(out.grid.size());
        gpu.copy(batch, &decisions.cells, 0, &out.grid, 0, cells)?;
        gpu.copy(batch, &decisions.mvs, 0, &out.mvs, 0, cells)?;
        for plane in out
            .recon
            .planes
            .iter()
            .chain(&out.levels)
            .chain(&out.nonzero)
        {
            gpu.fill(batch, plane, 0, plane.size(), 0)?;
        }
        // The host's vectors settled in order, or decided superblocks' 16x16 blocks merged and
        // their blocks' candidates weighed and their vectors chosen, each round reading a copy of
        // the round before's; then every superblock's inter blocks coded at once; the intra
        // blocks shaped, SHAPE_GROUPS workgroups taking their squares from CODE's list, and then
        // coded, each once its neighbours, whose final reconstruction it predicts from, are: their
        // neighbours counted and those with none queued, then INTRA_GROUPS workgroups taking them
        // from the queue as they become ready; and decided inter blocks relabelled.
        let pass = |diagonal| inter_sb::Params {
            frame: out.frame.address(),
            diagonal,
            pad: 0,
        };
        let wavefront = |batch: &mut G::Batch, kernel: &K| -> Result<(), Error> {
            for diagonal in 0..sb_rows + sb_cols - 1 {
                let first = diagonal.saturating_sub(sb_cols - 1);
                let last = diagonal.min(sb_rows - 1);
                let groups = [word(last - first + 1)?, 1, 1];
                gpu.dispatch(batch, kernel, groups, &pass(word(diagonal)?))?;
            }
            Ok(())
        };
        let superblocks = [word(sb_rows * sb_cols)?, 1, 1];
        if decide {
            if params.merge.is_some() {
                gpu.dispatch(batch, &self.partition, superblocks, &pass(0))?;
            }
            gpu.dispatch(batch, &self.candidates, superblocks, &pass(0))?;
            for round in 0..params.choice_rounds {
                gpu.copy(batch, &out.mvs, 0, &out.round_mvs, 0, cells)?;
                gpu.dispatch(batch, &self.choose, superblocks, &pass(round))?;
            }
        } else {
            wavefront(batch, &self.settle)?;
        }
        // Frames that decide their blocks under TX_MODE_SELECT code residuals in 4x4 and 8x8
        // transforms only.
        let code = if decide && params.tx_mode == TxMode::Select {
            &self.code_8x8
        } else {
            &self.code
        };
        if shape {
            gpu.fill(batch, &out.intra_counters, 0, out.intra_counters.size(), 0)?;
        }
        gpu.dispatch(batch, code, superblocks, &pass(0))?;
        if shape {
            gpu.dispatch(batch, &self.rough, [SHAPE_GROUPS, 1, 1], &pass(0))?;
            gpu.dispatch(batch, &self.shape, [SHAPE_GROUPS, 1, 1], &pass(0))?;
        }
        gpu.fill(batch, &out.intra_queue, 0, out.intra_queue.size(), u32::MAX)?;
        gpu.fill(batch, &out.intra_counters, 0, out.intra_counters.size(), 0)?;
        gpu.dispatch(batch, &self.prepare, superblocks, &pass(0))?;
        gpu.dispatch(batch, &self.intra, [INTRA_GROUPS, 1, 1], &pass(0))?;
        if decide {
            gpu.dispatch(batch, &self.relabel, superblocks, &pass(0))?;
        }
        Ok(())
    }
}
