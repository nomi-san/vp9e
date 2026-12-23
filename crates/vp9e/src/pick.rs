//! A P frame's quantizer, and the superblocks it codes, chosen on the GPU once change detection
//! has classified them (D38, D41, D45): [`vp9e_core::rate::pick_frame`], by
//! `kernels/rate_pick.slang`. The kernel writes what depends on the quantizer where the coding and
//! filter kernels read it, then what depends on the refresh quantizer of the superblocks it
//! refreshes (D137); the static, refreshed and last quantizers of the superblocks into the
//! [`StaticMap`], with where the next frame's refresh starts and the segment tree's probability
//! its frame codes with. The host reads the choice back with the frame, and writes its header.
//! At the coarsest quantizer a bitrate may take, what a bit weighs comes with the pick instead of
//! from the table: more, the further the link is behind (D290, [`vp9e_core::rate::Weights`]).
//!
//! Under a bitrate the kernel first runs scene detection on change detection's sums (D156,
//! [`vp9e_core::rate::detect_scene`]), moving its running average in the [`StaticMap`], and picks
//! a frame that finds a scene change at the finest quantizer at which the bound on its size from
//! [`crate::estimate`]'s histogram fits its target, else at the configured worst (D270,
//! [`vp9e_core::rate::change_q`]). A refinement costs no less
//! than its residual's model (D163, [`vp9e_core::rate::residual_price`]), from the squared errors
//! change detection leaves in the [`StaticMap`] and the model's tables, which the kernel reads
//! from device memory.

use vp9e_core::header::Profile;
use vp9e_core::rate::{
    Choice, FramePick, Pick, RECODE_MB_BITS, RESIDUAL_RATE_Q10, RESIDUAL_XSQ_Q10, Scene,
    residual_step,
};
use vp9e_gpu::{Error, Gpu, GpuBuffer, Memory};
use vp9e_kernels::{param_bytes, rate_pick};

use crate::intra::word;
use crate::statics::StaticMap;

/// Where the bits per macroblock sit after the frame's parameters.
const BITS_AT: usize = 256;
const FRAME_BYTES: usize = BITS_AT + 256 * 4;
const _: () = assert!(size_of::<rate_pick::Frame>() <= BITS_AT);

/// What depends on a P frame's quantizer, at each index: [`rate_pick::Picked`].
pub type Table = rate_pick::Table;

/// The kernel, and its tables in device memory: what depends on the quantizer, the residual
/// model's, and a scene change's bounds ([`crate::estimate::bound_weights`]).
#[derive(Debug)]
pub struct QuantizerPick<K, B> {
    kernel: K,
    table: B,
    residual: B,
    bounds: B,
    profile: Profile,
}

/// Where one frame's pick goes.
#[derive(Debug)]
pub struct PickOutput<B> {
    /// The kernel's parameters and the bits per macroblock, and where the host writes them
    /// first.
    frame: B,
    staging: B,
    /// The frame's [`rate_pick::Picked`], then its refresh quantizer's (D137), in device memory.
    pub picked: B,
    /// The choice, [`rate_pick::RESULT_WORDS`] words in host memory.
    result: B,
}

impl<B: GpuBuffer> PickOutput<B> {
    pub fn new<G: Gpu<Buffer = B>>(gpu: &G) -> Result<Self, Error> {
        Ok(Self {
            frame: gpu.alloc(FRAME_BYTES, Memory::Device)?,
            staging: gpu.alloc(FRAME_BYTES, Memory::Host)?,
            picked: gpu.alloc(2 * size_of::<rate_pick::Picked>(), Memory::Device)?,
            result: gpu.alloc(4 * rate_pick::RESULT_WORDS, Memory::Host)?,
        })
    }

    /// Once the frame's work is done: the choice it made.
    pub fn result(&self) -> Result<FramePick, Error> {
        let mut bytes = [0; 4 * rate_pick::RESULT_WORDS];
        self.result.read(0, &mut bytes)?;
        let mut words = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w));
        let mut next = || words.next().ok_or(Error::OutOfBounds);
        let q = u8::try_from(next()?).map_err(|_| Error::OutOfBounds)?;
        Ok(FramePick {
            q,
            changed_mbs: next()?,
            refinement_bits: next()?,
            refined: next()?,
            pending: next()?,
            recoded_mbs: next()?,
            refreshed_mbs: next()?,
            refresh_q: u8::try_from(next()?).map_err(|_| Error::OutOfBounds)?,
            refresh_next: next()?,
            scene: next()? != 0,
            model_bits: next()?,
        })
    }
}

/// The residual model's tables for frames of `profile` as the kernel reads them (D163).
fn residual_tables(profile: Profile) -> rate_pick::ResidualTables {
    let mut words = [0u32; 464];
    let (rate, rest) = words.split_at_mut(104);
    let (xsq, steps) = rest.split_at_mut(104);
    rate.copy_from_slice(&RESIDUAL_RATE_Q10);
    xsq.copy_from_slice(&RESIDUAL_XSQ_Q10);
    for (q, step) in (0..=u8::MAX).zip(steps.iter_mut()) {
        *step = residual_step(q, profile);
    }
    rate_pick::ResidualTables { words }
}

impl<K, B: GpuBuffer> QuantizerPick<K, B> {
    /// Loads the kernel, for frames of `profile`, with `table` for its quantizers.
    pub fn new<G: Gpu<Kernel = K, Buffer = B>>(
        gpu: &G,
        table: &Table,
        profile: Profile,
    ) -> Result<Self, Error> {
        Ok(Self {
            kernel: gpu.load(&rate_pick::KERNEL)?,
            table: crate::inter::upload(gpu, table)?,
            residual: crate::inter::upload(gpu, &residual_tables(profile))?,
            bounds: crate::inter::upload(gpu, &*crate::estimate::bounds(profile))?,
            profile,
        })
    }

    /// Records the choice of the quantizer of a frame of `mi_rows` by `mi_cols` 8x8 blocks, and
    /// of the superblocks it codes, from the classification and last quantizers `statics` holds by
    /// now, as `pick` describes it: into `out` and into `statics`.
    ///
    /// The host writes the parameters into `out`'s staging memory now, so no earlier recording
    /// into the same `out` may still be in flight.
    pub fn record<G: Gpu<Kernel = K, Buffer = B>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        statics: &StaticMap<B>,
        pick: &Pick,
        (mi_rows, mi_cols): (usize, usize),
        out: &PickOutput<B>,
    ) -> Result<(), Error> {
        // Its tables would price a pick of another depth on the wrong scale.
        if pick.profile != self.profile {
            return Err(Error::OutOfBounds);
        }
        let (sb_rows, sb_cols) = (mi_rows.div_ceil(8), mi_cols.div_ceil(8));
        let (fixed, fixed_q) = match pick.choice {
            Choice::Fixed(q) => (1, u32::from(q)),
            Choice::Regulate { .. } => (0, 0),
        };
        let (best, worst, window, range, beyond_worst) = match pick.choice {
            Choice::Regulate {
                best,
                worst,
                window,
                range,
                beyond_worst,
            } => (best, worst, window, range, beyond_worst),
            Choice::Fixed(_) => (0, 0, None, (0, 0), false),
        };
        let (window, window_low, window_high) = match window {
            None => (0, 0, 0),
            Some(w) => (
                if w.overshot { 2 } else { 1 },
                u32::from(w.low),
                u32::from(w.high),
            ),
        };
        let at = |offset: usize| -> Result<u64, Error> {
            Ok(out.frame.address() + u64::try_from(offset).map_err(|_| Error::OutOfBounds)?)
        };
        let frame = rate_pick::Frame {
            statics: statics.statics.address(),
            last_q: statics.last_q.address(),
            saved_q: statics.saved_q.address(),
            history: statics.history.address(),
            saved_history: statics.saved_history.address(),
            bits_per_mb: at(BITS_AT)?,
            table: self.table.address(),
            picked: out.picked.address(),
            result: out.result.address(),
            target: pick.target,
            limit: pick.cap / 2,
            fixed,
            fixed_q,
            best: best.into(),
            worst: worst.into(),
            window,
            window_low,
            window_high,
            range_low: range.0.into(),
            range_high: range.1.into(),
            beyond_worst: beyond_worst.into(),
            recode_bits: RECODE_MB_BITS.unsigned_abs(),
            mi_rows: word(mi_rows)?,
            mi_cols: word(mi_cols)?,
            sb_cols: word(sb_cols)?,
            sb_count: word(sb_rows * sb_cols)?,
            refinement_scale: pick.refinement_scale,
            refresh: statics.refresh.address(),
            refresh_cells: pick.refresh_cells,
            scene_mode: match pick.scene {
                Scene::Off => 0,
                Scene::Track => 1,
                Scene::Detect => 2,
            },
            sads: statics.sads.address(),
            scene: statics.scene.address(),
            saved_scene: statics.saved_scene.address(),
            sse: statics.sse.address(),
            residual: self.residual.address(),
            histogram: statics.histogram.address(),
            bounds: self.bounds.address(),
            coarsest_sad_per_bit: pick.coarsest.sad_per_bit,
            coarsest_rdmult: pick.coarsest.rdmult,
        };
        let mut bits = [0u8; 256 * 4];
        for (to, from) in bits
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(&pick.bits_per_mb)
        {
            *to = from.to_le_bytes();
        }
        out.staging.write(0, param_bytes(&frame))?;
        out.staging.write(BITS_AT, &bits)?;
        gpu.copy(batch, &out.staging, 0, &out.frame, 0, FRAME_BYTES)?;
        let params = rate_pick::Params {
            frame: out.frame.address(),
        };
        gpu.dispatch(batch, &self.kernel, [1, 1, 1], &params)
    }
}
