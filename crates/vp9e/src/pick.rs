//! A P frame's quantizer, and the superblocks it codes, chosen on the GPU once change detection
//! has classified them (D38, D41, D45): [`vp9e_core::rate::pick_frame`], by
//! `kernels/rate_pick.slang`. The kernel writes the quantizer and its loop filter level into the
//! frame's header, what depends on the quantizer where the coding and filter kernels read it, and
//! the static superblocks and last quantizers into the [`StaticMap`]; the host reads the choice
//! back with the frame.

use vp9e_core::header::QuantizerBits;
use vp9e_core::rate::{Choice, FramePick, Pick, RECODE_MB_BITS};
use vp9e_gpu::{Error, Gpu, GpuBuffer, Memory};
use vp9e_kernels::{param_bytes, rate_pick};

use crate::intra::word;
use crate::statics::StaticMap;

/// Where the bits per macroblock sit after the frame's parameters, then those of refinement.
const BITS_AT: usize = 256;
const REFINE_AT: usize = BITS_AT + 256 * 4;
const FRAME_BYTES: usize = REFINE_AT + 256 * 4;
const _: () = assert!(size_of::<rate_pick::Frame>() <= BITS_AT);

/// What depends on a P frame's quantizer, at each index: [`rate_pick::Picked`].
pub type Table = rate_pick::Table;

/// The kernel, and its table in device memory.
#[derive(Debug)]
pub struct QuantizerPick<K, B> {
    kernel: K,
    table: B,
}

/// Where one frame's pick goes.
#[derive(Debug)]
pub struct PickOutput<B> {
    /// The kernel's parameters and the two tables of bits per macroblock, and where the host
    /// writes them first.
    frame: B,
    staging: B,
    /// The frame's [`rate_pick::Picked`], in device memory.
    pub picked: B,
    /// The choice, [`rate_pick::RESULT_WORDS`] words in host memory.
    result: B,
}

impl<B: GpuBuffer> PickOutput<B> {
    pub fn new<G: Gpu<Buffer = B>>(gpu: &G) -> Result<Self, Error> {
        Ok(Self {
            frame: gpu.alloc(FRAME_BYTES, Memory::Device)?,
            staging: gpu.alloc(FRAME_BYTES, Memory::Host)?,
            picked: gpu.alloc(size_of::<rate_pick::Picked>(), Memory::Device)?,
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
            refinement_mbs: next()?,
            refined: next()?,
            pending: next()?,
            recoded_mbs: next()?,
        })
    }
}

/// Where a frame's headers are: the host buffer, the byte they start at, and where their
/// quantizer fields sit.
#[derive(Debug, Clone, Copy)]
pub struct HeaderAt {
    pub address: u64,
    pub byte: usize,
    pub bits: QuantizerBits,
}

impl<K, B: GpuBuffer> QuantizerPick<K, B> {
    pub fn new<G: Gpu<Kernel = K, Buffer = B>>(gpu: &G, table: &Table) -> Result<Self, Error> {
        Ok(Self {
            kernel: gpu.load(&rate_pick::KERNEL)?,
            table: crate::inter::upload(gpu, table)?,
        })
    }

    /// Records the choice of the quantizer of a frame of `mi_rows` by `mi_cols` 8x8 blocks, and
    /// of the superblocks it codes, from the classification and last quantizers `statics` holds by
    /// now, as `pick` describes it: into `out`, into the headers at `header`, and into
    /// `statics`.
    ///
    /// The host writes the parameters into `out`'s staging memory now, so no earlier recording
    /// into the same `out` may still be in flight.
    #[expect(
        clippy::too_many_arguments,
        reason = "one call per frame, each argument distinct"
    )]
    pub fn record<G: Gpu<Kernel = K, Buffer = B>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        statics: &StaticMap<B>,
        pick: &Pick,
        header: HeaderAt,
        (mi_rows, mi_cols): (usize, usize),
        out: &PickOutput<B>,
    ) -> Result<(), Error> {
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
            bits_per_mb: at(BITS_AT)?,
            refine_bits_per_mb: at(REFINE_AT)?,
            table: self.table.address(),
            picked: out.picked.address(),
            result: out.result.address(),
            header: header.address,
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
            header_byte: word(header.byte)?,
            lf_bit: word(header.bits.loop_filter_level)?,
            q_bit: word(header.bits.base_q_idx)?,
            mi_rows: word(mi_rows)?,
            mi_cols: word(mi_cols)?,
            sb_cols: word(sb_cols)?,
            sb_count: word(sb_rows * sb_cols)?,
        };
        let bytes = |table: &[i32; 256]| {
            let mut bits = [0u8; 256 * 4];
            for (to, from) in bits.as_chunks_mut::<4>().0.iter_mut().zip(table) {
                *to = from.to_le_bytes();
            }
            bits
        };
        out.staging.write(0, param_bytes(&frame))?;
        out.staging.write(BITS_AT, &bytes(&pick.bits_per_mb))?;
        out.staging
            .write(REFINE_AT, &bytes(&pick.refinement_bits_per_mb))?;
        gpu.copy(batch, &out.staging, 0, &out.frame, 0, FRAME_BYTES)?;
        let params = rate_pick::Params {
            frame: out.frame.address(),
        };
        gpu.dispatch(batch, &self.kernel, [1, 1, 1], &params)
    }
}
