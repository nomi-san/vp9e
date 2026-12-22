//! Test streams for the decoder oracles: synthetic pictures and random coding decisions, coded
//! with the reference encoder and loop filtered, together with the pictures every decoder must
//! output. Deterministic for a given seed.

use vp9e_core::WriteError;
use vp9e_core::block::{BlockSize, Partition, TxSize};
use vp9e_core::compressed::TxMode;
use vp9e_core::frame::{Frame, Levels};
use vp9e_core::header::{
    ColorConfig, ColorSpace, FrameHeader, FrameType, InterParams, InterpFilter, LoopFilter,
    LoopFilterDeltas, MAX_SEGMENTS, Profile, Quantization, RefSlot, SegmentData, SegmentFeatures,
    SegmentMapUpdate, Segmentation, TileLayout, tile_cols_log2_range,
};
use vp9e_core::loopfilter::{Deltas, levels as filter_levels};
use vp9e_core::modes::{BlockInfo, InterMode, IntraMode, Mv, Prediction, RefFrame};
use vp9e_core::probs::FrameContext;
use vp9e_core::tokens::max_level;

use crate::encoder::{
    CodedFrame, Layout, Picture, blocks_in_order, encode_inter_frame, encode_key_frame,
};
use crate::loopfilter::loop_filter;
use crate::sample::Sample;

/// A small deterministic generator: xorshift64*.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// A value in `0..bound`.
    pub fn below(&mut self, bound: u64) -> u64 {
        self.next_u64() % bound
    }

    /// One of `items`.
    pub fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[usize::try_from(self.below(items.len() as u64)).unwrap_or(0)]
    }
}

pub const INTRA_MODES: [IntraMode; 10] = [
    IntraMode::Dc,
    IntraMode::V,
    IntraMode::H,
    IntraMode::D45,
    IntraMode::D135,
    IntraMode::D117,
    IntraMode::D153,
    IntraMode::D207,
    IntraMode::D63,
    IntraMode::Tm,
];

pub const TX_MODES: [TxMode; 4] = [
    TxMode::Only4x4,
    TxMode::Allow8x8,
    TxMode::Allow16x16,
    TxMode::Allow32x32,
];

/// The transform modes a test stream takes ([`StreamConfig::tx_mode`]): [`TX_MODES`], and
/// `Select`, where P frames code each block's size.
pub const STREAM_TX_MODES: [TxMode; 5] = [
    TxMode::Only4x4,
    TxMode::Allow8x8,
    TxMode::Allow16x16,
    TxMode::Allow32x32,
    TxMode::Select,
];

const TX_SIZES: [TxSize; 4] = [
    TxSize::Tx4x4,
    TxSize::Tx8x8,
    TxSize::Tx16x16,
    TxSize::Tx32x32,
];

/// The transform mode of a key frame in a stream whose P frames take `tx_mode`: the same, but
/// `Allow32x32` for `Select`, as key frames do not choose their sizes.
pub fn key_tx_mode(tx_mode: TxMode) -> TxMode {
    match tx_mode {
        TxMode::Select => TxMode::Allow32x32,
        fixed => fixed,
    }
}

/// A transform size for a block of `size` under `tx_mode`: what the mode sets, or under `Select`
/// any that fits, at random, where the block codes its own (`coded`: it is intra or has
/// residual).
pub fn random_tx_size(rng: &mut Rng, tx_mode: TxMode, size: BlockSize, coded: bool) -> TxSize {
    if tx_mode == TxMode::Select && coded {
        rng.pick(&TX_SIZES[..=size.max_tx_size() as usize])
    } else {
        tx_mode.tx_size(size)
    }
}

/// The intra modes the GPU's coders predict with.
pub const GPU_INTRA_MODES: [IntraMode; 4] =
    [IntraMode::Dc, IntraMode::V, IntraMode::H, IntraMode::Tm];

const INTER_MODES: [InterMode; 4] = [
    InterMode::Nearest,
    InterMode::Near,
    InterMode::Zero,
    InterMode::New,
];

const INTERP_FILTERS: [InterpFilter; 4] = [
    InterpFilter::Regular,
    InterpFilter::Smooth,
    InterpFilter::Sharp,
    InterpFilter::Bilinear,
];

/// Partitions every superblock at random, as far as the frame edges allow, into blocks of 8x8
/// and larger, `squares` only or of any shape, whose decisions `block` makes from their size.
pub fn random_partition(
    layout: &Layout,
    rng: &mut Rng,
    squares: bool,
    block: &mut dyn FnMut(&mut Rng, BlockSize) -> BlockInfo,
) -> Vec<BlockInfo> {
    let unset = BlockInfo {
        size: BlockSize::B4x4,
        skip: true,
        segment_id: 0,
        prediction: Prediction::Intra {
            y: IntraMode::Dc,
            uv: IntraMode::Dc,
        },
        tx_size: TxSize::Tx4x4,
    };
    let mut grid = std::vec![unset; layout.mi_rows * layout.mi_cols];
    for row in (0..layout.mi_rows).step_by(8) {
        for col in (0..layout.mi_cols).step_by(8) {
            split(&mut grid, layout, rng, row, col, 3, squares, block);
        }
    }
    grid
}

#[expect(clippy::too_many_arguments, reason = "the square, and how to fill it")]
fn split(
    grid: &mut [BlockInfo],
    layout: &Layout,
    rng: &mut Rng,
    row: usize,
    col: usize,
    level: u8,
    squares: bool,
    block: &mut dyn FnMut(&mut Rng, BlockSize) -> BlockInfo,
) {
    use Partition::*;
    if row >= layout.mi_rows || col >= layout.mi_cols {
        return;
    }
    let half = (1usize << level) >> 1;
    let allowed: &[Partition] = match (
        level,
        row + half < layout.mi_rows,
        col + half < layout.mi_cols,
    ) {
        (0, ..) => &[None],
        (_, true, true) if squares => &[None, Split],
        (_, _, _) if squares => &[Split],
        (_, true, true) => &[None, Horz, Vert, Split],
        (_, false, true) => &[Horz, Split],
        (_, true, false) => &[Vert, Split],
        (_, false, false) => &[Split],
    };
    let partition = rng.pick(allowed);
    let origins = match partition {
        None => std::vec![(row, col)],
        Horz => std::vec![(row, col), (row + half, col)],
        Vert => std::vec![(row, col), (row, col + half)],
        Split => {
            for (r, c) in [
                (row, col),
                (row, col + half),
                (row + half, col),
                (row + half, col + half),
            ] {
                split(grid, layout, rng, r, c, level - 1, squares, block);
            }
            return;
        }
    };
    let size = BlockSize::part(level, partition);
    let (w, h) = size.mi_dimensions();
    for (row, col) in origins {
        let info = block(rng, size);
        for r in row..(row + h as usize).min(layout.mi_rows) {
            for c in col..(col + w as usize).min(layout.mi_cols) {
                grid[r * layout.mi_cols + c] = info;
            }
        }
    }
}

/// Random partitions with random intra modes, and transform sizes as [`random_tx_size`] gives.
pub fn random_intra_grid(layout: &Layout, rng: &mut Rng, skip: bool) -> Vec<BlockInfo> {
    random_partition(layout, rng, false, &mut |rng, size| BlockInfo {
        size,
        skip,
        segment_id: 0,
        prediction: Prediction::Intra {
            y: rng.pick(&INTRA_MODES),
            uv: rng.pick(&INTRA_MODES),
        },
        tx_size: random_tx_size(rng, layout.tx_mode, size, true),
    })
}

/// Random partitions, a fifth of the blocks intra with random modes, the rest predicting from
/// LAST with a random inter mode and a random vector. The vector counts for NEWMV only: the
/// encoder replaces it with what the other modes imply. Vectors are mostly a few samples long,
/// some reach far past small frames. Transform sizes as [`random_tx_size`] gives, for blocks with
/// residual; the encoder gives a skipped inter block the size its mode implies.
pub fn random_inter_grid(layout: &Layout, rng: &mut Rng) -> Vec<BlockInfo> {
    random_partition(layout, rng, false, &mut |rng, size| {
        random_inter_block(rng, size, &INTRA_MODES, layout.tx_mode)
    })
}

/// [`random_inter_grid`] as the GPU's inter coder takes it: square blocks, and intra blocks with
/// the modes of [`GPU_INTRA_MODES`].
pub fn random_gpu_inter_grid(layout: &Layout, rng: &mut Rng) -> Vec<BlockInfo> {
    random_partition(layout, rng, true, &mut |rng, size| {
        random_inter_block(rng, size, &GPU_INTRA_MODES, layout.tx_mode)
    })
}

fn random_inter_block(
    rng: &mut Rng,
    size: BlockSize,
    intra_modes: &[IntraMode],
    tx_mode: TxMode,
) -> BlockInfo {
    BlockInfo {
        size,
        skip: false,
        segment_id: 0,
        tx_size: random_tx_size(rng, tx_mode, size, true),
        prediction: if rng.below(5) == 0 {
            Prediction::Intra {
                y: rng.pick(intra_modes),
                uv: rng.pick(intra_modes),
            }
        } else {
            let mode = rng.pick(&INTER_MODES);
            // In eighths of a sample. The longest differences from a candidate take the
            // largest magnitude class.
            let reach: u16 = rng.pick(&[16, 64, 512, 4096, 8191]);
            let mut component = || {
                i16::try_from(rng.below(2 * u64::from(reach) + 1)).unwrap_or(0)
                    - reach.cast_signed()
            };
            Prediction::Inter {
                reference: RefFrame::Last,
                mode,
                mv: Mv {
                    row: component(),
                    col: component(),
                },
            }
        },
    }
}

/// A tile layout allowed for `width`, at random.
pub fn random_tiles(width: usize, rng: &mut Rng) -> TileLayout {
    let (min, max) = tile_cols_log2_range(u32::try_from(width).unwrap_or(u32::MAX));
    TileLayout {
        log2_cols: rng.pick(&(min..=max).collect::<Vec<u8>>()),
        log2_rows: rng.pick(&[0, 1, 2]),
    }
}

/// A picture with what a codec finds hard and easy side by side: gradients, a sharp two-level
/// pattern like text, and noise, in 16x16 patches; and, as desktops have, flat 32x32 areas of
/// nearby values, where the loop filter's widest filter applies. At 10 bits its values take the
/// whole range, and some flat areas are dithered, by up to 4, which the loop filter still takes
/// for flat, or by more.
pub fn synthetic_picture<S: Sample>(width: usize, height: usize, rng: &mut Rng) -> Picture<S> {
    let mut picture = Picture::new(width, height, S::default());
    let max = (1 << S::BIT_DEPTH) - 1;
    let scale = S::BIT_DEPTH - 8;
    let sample = |value: u64| S::clip(i64::try_from(value).unwrap_or(i64::MAX));
    for p in 0..3 {
        let (w, h) = picture.plane_size(p);
        let stride = picture.strides[p];
        let areas = w.div_ceil(32);
        // Each flat area's value, and how far above it its dither goes.
        let flat: Vec<Option<(u64, u64)>> = (0..areas * h.div_ceil(32))
            .map(|_| {
                (rng.below(3) == 0).then(|| {
                    let value = 100 + rng.pick(&[0, 1, 2, 6, 12, 24]);
                    let dither = if scale > 0 {
                        rng.pick(&[0, 4, 5, 8])
                    } else {
                        0
                    };
                    (value << scale, dither)
                })
            })
            .collect();
        for y in 0..h {
            for x in 0..w {
                let value = match flat[(y / 32) * areas + x / 32] {
                    Some((value, 0)) => value,
                    Some((value, dither)) => value + rng.below(dither + 1),
                    None => match (x / 16 + y / 16 + p) % 3 {
                        0 => (x * max / w) as u64,
                        1 if (x / 2 + y / 3) % 2 == 0 => 30 << scale,
                        1 => 220 << scale,
                        _ => rng.next_u64() % (max as u64 + 1),
                    },
                };
                picture.planes[p][y * stride + x] = sample(value);
            }
        }
    }
    picture.extend_edges();
    picture
}

/// Random texture at every scale, as real content has and a motion search's pyramid needs: random
/// values on grids 16, 4 and 1 samples apart, the coarser two interpolated bilinearly, summed
/// around mid-grey. Every block matches in one place only, at every level of a pyramid, which
/// pure noise does not: shifted by a fraction of a sample, its 4x4 averages no longer correlate.
pub fn textured_picture<S: Sample>(width: usize, height: usize, rng: &mut Rng) -> Picture<S> {
    // The value in 8-bit samples, 16 fractional bits.
    let mut sum = std::vec![0i64; width * height];
    for (spacing, amplitude) in [(16usize, 200i64), (4, 90), (1, 40)] {
        let (gw, gh) = (width / spacing + 2, height / spacing + 2);
        let values: Vec<i64> = (0..gw * gh)
            .map(|_| (i64::try_from(rng.below(1 << 16)).unwrap_or(0) - (1 << 15)) * amplitude)
            .collect();
        let s = i64::try_from(spacing).unwrap_or(1);
        let v = |i: usize, j: usize| values[j * gw + i];
        for y in 0..height {
            for x in 0..width {
                let (x0, y0) = (x / spacing, y / spacing);
                let ax = i64::try_from(x % spacing).unwrap_or(0);
                let ay = i64::try_from(y % spacing).unwrap_or(0);
                let top = v(x0, y0) * (s - ax) + v(x0 + 1, y0) * ax;
                let bottom = v(x0, y0 + 1) * (s - ax) + v(x0 + 1, y0 + 1) * ax;
                sum[y * width + x] += (top * (s - ay) + bottom * ay) / (s * s);
            }
        }
    }
    let scale = S::BIT_DEPTH - 8;
    let mut picture = Picture::new(width, height, S::default());
    for p in 0..3 {
        let (w, h) = picture.plane_size(p);
        let stride = picture.strides[p];
        for y in 0..h {
            for x in 0..w {
                let value = (128 << scale) + (sum[y * width + x] >> (16 - scale));
                picture.planes[p][y * stride + x] = S::clip(value);
            }
        }
    }
    picture.extend_edges();
    picture
}

fn header(
    width: usize,
    height: usize,
    frame_type: FrameType,
    tiles: TileLayout,
    base_q_idx: u8,
) -> FrameHeader {
    FrameHeader {
        profile: Profile::Zero,
        frame_type,
        show_frame: true,
        error_resilient: false,
        color: ColorConfig {
            space: ColorSpace::Bt709,
            full_range: false,
        },
        width: u32::try_from(width).unwrap_or(u32::MAX),
        height: u32::try_from(height).unwrap_or(u32::MAX),
        render_size: None,
        reset_frame_context: 0,
        refresh_frame_context: false,
        frame_parallel_decoding: true,
        frame_context_idx: 0,
        loop_filter: LoopFilter {
            level: 0,
            sharpness: 0,
            deltas: None,
        },
        quantization: Quantization {
            base_q_idx,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
        },
        segmentation: Segmentation::default(),
        tiles,
    }
}

/// The header of a key frame without loop filtering or segmentation.
pub fn key_header(width: usize, height: usize, tiles: TileLayout, base_q_idx: u8) -> FrameHeader {
    header(width, height, FrameType::Key, tiles, base_q_idx)
}

/// What a P frame predicting from LAST refers to: LAST, GOLDEN and ALTREF in slots 0, 1 and 2,
/// without sign bias, the frame's size taken from LAST, and the frame stored into slot 0.
pub fn last_only(interp_filter: InterpFilter, allow_high_precision_mv: bool) -> InterParams {
    InterParams {
        refresh: 1,
        refs: [0, 1, 2].map(|slot| RefSlot {
            slot,
            sign_bias: false,
        }),
        size_from_ref: Some(0),
        allow_high_precision_mv,
        interp_filter,
    }
}

/// [`last_only`] with a random interpolation filter and motion vector precision.
pub fn random_inter_params(rng: &mut Rng) -> InterParams {
    last_only(rng.pick(&INTERP_FILTERS), rng.below(2) == 0)
}

/// The header of a P frame coded with `params`, without loop filtering or segmentation.
pub fn inter_header(
    width: usize,
    height: usize,
    tiles: TileLayout,
    base_q_idx: u8,
    params: InterParams,
) -> FrameHeader {
    header(width, height, FrameType::Inter(params), tiles, base_q_idx)
}

/// The header of a P frame that repeats LAST: segment 0, every block's segment, implies skip and
/// LAST, which predict with ZEROMV and code nothing. It stores itself into slot 0.
pub fn copy_header(width: usize, height: usize, tiles: TileLayout, base_q_idx: u8) -> FrameHeader {
    let mut h = header(
        width,
        height,
        FrameType::Inter(last_only(InterpFilter::Regular, false)),
        tiles,
        base_q_idx,
    );
    let mut features = [SegmentFeatures::default(); MAX_SEGMENTS];
    features[0] = SegmentFeatures {
        ref_frame: Some(1),
        skip: true,
        ..SegmentFeatures::default()
    };
    h.segmentation = Segmentation {
        enabled: true,
        map: None,
        data: Some(SegmentData {
            absolute: false,
            features,
        }),
    };
    h
}

/// Loop filter adjustments and levels the streams pick from: none, small ones, and ones that
/// saturate.
const DELTAS: [i8; 9] = [-63, -8, -2, -1, 0, 1, 3, 9, 63];

/// A random loop filter for a frame at `base_q_idx`: off a quarter of the time, otherwise any
/// level and sharpness, and half the time with adjustments, each of which the frame changes or
/// keeps. Lossless frames are not filtered, as libvpx's encoder leaves them.
pub fn random_loop_filter(rng: &mut Rng, base_q_idx: u8) -> LoopFilter {
    let level = if base_q_idx == 0 || rng.below(4) == 0 {
        0
    } else {
        u8::try_from(1 + rng.below(63)).unwrap_or(1)
    };
    let sharpness = u8::try_from(rng.below(8)).unwrap_or(0);
    let delta = |rng: &mut Rng| (rng.below(2) == 0).then(|| rng.pick(&DELTAS));
    let deltas = (rng.below(2) == 0).then(|| LoopFilterDeltas {
        ref_deltas: core::array::from_fn(|_| delta(rng)),
        mode_deltas: core::array::from_fn(|_| delta(rng)),
    });
    LoopFilter {
        level,
        sharpness,
        deltas,
    }
}

/// Filters a frame's reconstruction as a decoder does, with the frame's loop filter, the
/// adjustments in force after its header (which `deltas` tracks), and the segment features it
/// sends.
fn filter_frame<S: Sample>(
    picture: &mut Picture<S>,
    grid: &[BlockInfo],
    layout: &Layout,
    header: &FrameHeader,
    deltas: &mut Deltas,
) {
    let lf = &header.loop_filter;
    deltas.update(lf);
    let segments = header
        .segmentation
        .data
        .as_ref()
        .filter(|_| header.segmentation.enabled);
    let levels = filter_levels(lf, deltas, segments);
    loop_filter(picture, grid, layout, &levels, lf.sharpness);
}

/// What a decoder keeps from frame to frame besides its reference pictures, which a stream's
/// frames depend on: the loop filter's adjustments and the segment map.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecoderState {
    pub deltas: Deltas,
    /// The specification's `PrevSegmentIds`: one id per mode-info cell.
    pub segment_ids: Vec<u8>,
}

impl DecoderState {
    /// What `setup_past_independence` leaves, as a key frame does, for a frame of `cells`
    /// mode-info cells.
    pub fn reset(cells: usize) -> Self {
        Self {
            deltas: Deltas::DEFAULT,
            segment_ids: std::vec![0; cells],
        }
    }

    /// After a frame of `grid` is decoded: its ids replace the map when it has segmentation on
    /// and updates the map.
    pub fn end_frame(&mut self, header: &FrameHeader, grid: &[BlockInfo]) {
        let seg = &header.segmentation;
        if seg.enabled && seg.map.is_some() {
            self.segment_ids = grid.iter().map(|b| b.segment_id).collect();
        }
    }
}

/// A random segment's loop filter level: none, or one from a list, absolute or relative.
fn random_alt_lf(rng: &mut Rng, absolute: bool) -> Option<i8> {
    match rng.below(3) {
        0 => None,
        _ if absolute => Some(rng.pick(&[0, 1, 9, 40, 63])),
        _ => Some(rng.pick(&DELTAS)),
    }
}

/// A random segmentation: off half the time; otherwise [`random_gpu_segmentation`]'s, without its
/// map update a quarter of the time.
fn random_segmentation(rng: &mut Rng, key_frame: bool) -> Segmentation {
    if rng.below(2) == 0 {
        return Segmentation::default();
    }
    let mut segmentation = random_gpu_segmentation(rng, key_frame);
    if rng.below(4) == 0 {
        segmentation.map = None;
    }
    segmentation
}

/// A random segmentation as the GPU's frames carry it: on, with a map update, predicted from the
/// previous map half the time on P frames, so that each frame's cells hold the decoder's map.
/// Every segment but 0 has features: a loop filter level, and on P frames skip and a reference,
/// intra or LAST. No segment changes the quantizer.
///
/// Two decoders constrain it. Segment 0 has no features: AMD's D3D11VA decoder keeps applying
/// segment 0's loop filter level once a later frame turns segmentation off. Key frames' segments
/// do not skip: rusty_vp9 reads a key frame block's skip flag even where its segment implies it.
/// The specification, libvpx and FFmpeg do neither.
pub fn random_gpu_segmentation(rng: &mut Rng, key_frame: bool) -> Segmentation {
    let prob = |rng: &mut Rng| rng.pick(&[1u8, 40, 128, 220, 255]);
    let map = Some(SegmentMapUpdate {
        tree_probs: core::array::from_fn(|_| prob(rng)),
        temporal: (!key_frame && rng.below(2) == 0).then(|| core::array::from_fn(|_| prob(rng))),
    });
    let absolute = rng.below(2) == 0;
    let mut features: [SegmentFeatures; MAX_SEGMENTS] = core::array::from_fn(|_| SegmentFeatures {
        alt_q: None,
        alt_lf: random_alt_lf(rng, absolute),
        ref_frame: if key_frame {
            None
        } else {
            rng.pick(&[None, None, Some(0), Some(1)])
        },
        skip: !key_frame && rng.below(4) == 0,
    });
    features[0] = SegmentFeatures::default();
    Segmentation {
        enabled: true,
        map,
        data: Some(SegmentData { absolute, features }),
    }
}

/// Gives every block of `grid` its segment id, and the decisions its segment implies. Without a
/// map update an id is what the decoder predicts from `prev`, the map before the frame (0 on key
/// frames); with one, half the time the predicted id and otherwise any. A segment's reference
/// makes a block intra, with modes from `intra_modes`, or inter (ZEROMV); a skip segment skips
/// it, with ZEROMV if inter.
pub fn assign_segments(
    grid: &mut [BlockInfo],
    layout: &Layout,
    header: &FrameHeader,
    prev: &[u8],
    intra_modes: &[IntraMode],
    rng: &mut Rng,
) {
    let seg = &header.segmentation;
    let Some(data) = seg.data.as_ref().filter(|_| seg.enabled) else {
        return;
    };
    let key_frame = matches!(header.frame_type, FrameType::Key);
    let zero = Prediction::Inter {
        reference: RefFrame::Last,
        mode: InterMode::Zero,
        mv: Mv::ZERO,
    };
    for at in blocks_in_order(grid, layout) {
        let mut block = grid[at.mi_row * layout.mi_cols + at.mi_col];
        let (w, h) = block.size.mi_dimensions();
        let rows = at.mi_row..(at.mi_row + h as usize).min(layout.mi_rows);
        let cols = at.mi_col..(at.mi_col + w as usize).min(layout.mi_cols);
        let predicted = if key_frame {
            0
        } else {
            rows.clone()
                .flat_map(|r| cols.clone().map(move |c| prev[r * layout.mi_cols + c]))
                .min()
                .unwrap_or(0)
        };
        block.segment_id = match seg.map {
            Some(_) if rng.below(2) == 0 => u8::try_from(rng.below(8)).unwrap_or(0),
            _ => predicted,
        };
        let features = data.features[usize::from(block.segment_id)];
        match (features.ref_frame, block.prediction) {
            (Some(0), Prediction::Inter { .. }) => {
                block.prediction = Prediction::Intra {
                    y: rng.pick(intra_modes),
                    uv: rng.pick(intra_modes),
                };
            }
            (Some(1), Prediction::Intra { .. }) => block.prediction = zero,
            _ => {}
        }
        if features.skip {
            block.skip = true;
            if let Prediction::Inter { .. } = block.prediction {
                block.prediction = zero;
            }
        }
        for r in rows {
            for c in cols.clone() {
                grid[r * layout.mi_cols + c] = block;
            }
        }
    }
}

/// What a test stream is made of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamConfig {
    pub width: usize,
    pub height: usize,
    /// 0 makes the key frame lossless, which needs `TxMode::Only4x4`.
    pub base_q_idx: u8,
    /// The frames' transform mode, one of [`STREAM_TX_MODES`]: under `Select` the P frames code
    /// each block's size and the key frame takes `Allow32x32`.
    pub tx_mode: TxMode,
    pub tiles: TileLayout,
    /// P frames after the key frame, each predicting from the frame before it: all but the last
    /// code random modes, motion vectors and residual, and the last repeats its reference.
    pub inter_frames: usize,
    pub seed: u64,
}

/// A coded test stream, frame by frame, with the picture every decoder must output for each.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestStream<S = u8> {
    pub frames: Vec<Vec<u8>>,
    pub pictures: Vec<Picture<S>>,
}

fn write(frame: &Frame<'_>) -> Result<Vec<u8>, WriteError> {
    let (w, h) = (frame.header.width as usize, frame.header.height as usize);
    let mut out = std::vec![0; (1 << 16) + 16 * w * h];
    let len = frame.write(&mut out)?;
    out.truncate(len);
    Ok(out)
}

/// The coefficient levels of a coded frame, as the frame writer reads them.
fn levels<S>(coded: &CodedFrame<S>) -> [Levels<'_>; 3] {
    [0, 1, 2].map(|p| Levels {
        levels: &coded.levels[p],
        stride: coded.recon.strides[p],
    })
}

/// Codes a key frame of a synthetic picture with random partitions and intra modes, then the P
/// frames [`append_inter_frames`] codes.
pub fn test_stream<S: Sample>(config: &StreamConfig) -> Result<TestStream<S>, WriteError> {
    let StreamConfig {
        width,
        height,
        base_q_idx,
        tx_mode,
        tiles,
        seed,
        ..
    } = *config;
    let mut rng = Rng::new(seed);
    let tx_mode = key_tx_mode(tx_mode);
    let layout = Layout::new(width, height, tiles.log2_cols, tx_mode);
    let source = synthetic_picture(width, height, &mut rng);
    let mut grid = random_intra_grid(&layout, &mut rng, false);
    let mut header = key_header(width, height, tiles, base_q_idx);
    header.profile = S::PROFILE;
    header.loop_filter = random_loop_filter(&mut rng, base_q_idx);
    header.segmentation = random_segmentation(&mut rng, true);
    // A key frame resets what the decoder keeps.
    let mut state = DecoderState::reset(grid.len());
    assign_segments(
        &mut grid,
        &layout,
        &header,
        &state.segment_ids,
        &INTRA_MODES,
        &mut rng,
    );
    let mut coded = encode_key_frame(&source, &mut grid, &layout, &header.quantization);
    filter_frame(&mut coded.recon, &grid, &layout, &header, &mut state.deltas);
    let frame = write(&Frame {
        header,
        tx_mode,
        probs: &FrameContext::DEFAULT,
        updates: true,
        blocks: &grid,
        levels: Some(levels(&coded)),
        prev_blocks: None,
        prev_segment_ids: None,
    })?;
    state.end_frame(&header, &grid);
    let mut stream = TestStream {
        frames: std::vec![frame],
        pictures: std::vec![coded.recon],
    };
    append_inter_frames(config, &mut rng, grid, &mut state, &mut stream)?;
    Ok(stream)
}

/// A test stream's last P frame, which repeats its reference ([`copy_header`]) over a random
/// partition, after a frame whose grid is `prev` and whose picture is `last`, with `state` what
/// the decoder keeps. It codes no segment map, so its blocks take the ids the decoder's map
/// predicts, and every segment skips and predicts from LAST, with a level of its own, absolute or
/// relative. It filters its blocks' edges with a random loop filter. Returns its bytes, its grid
/// and its picture.
#[expect(
    clippy::type_complexity,
    reason = "the bytes, the grid and the picture"
)]
pub fn copy_frame<S: Sample>(
    config: &StreamConfig,
    rng: &mut Rng,
    prev: &[BlockInfo],
    last: &Picture<S>,
    state: &mut DecoderState,
) -> Result<(Vec<u8>, Vec<BlockInfo>, Picture<S>), WriteError> {
    let StreamConfig {
        width,
        height,
        base_q_idx,
        tx_mode,
        tiles,
        ..
    } = *config;
    let layout = Layout::new(width, height, tiles.log2_cols, tx_mode);
    let mut grid = random_partition(&layout, rng, false, &mut |_, size| BlockInfo {
        size,
        skip: true,
        segment_id: 0,
        prediction: Prediction::Inter {
            reference: RefFrame::Last,
            mode: InterMode::Zero,
            mv: Mv::ZERO,
        },
        tx_size: tx_mode.tx_size(size),
    });
    let mut header = copy_header(width, height, tiles, base_q_idx);
    header.profile = S::PROFILE;
    header.loop_filter = random_loop_filter(rng, base_q_idx);
    if let Some(data) = &mut header.segmentation.data {
        data.absolute = rng.below(2) == 0;
        let absolute = data.absolute;
        for features in &mut data.features {
            *features = SegmentFeatures {
                ref_frame: Some(1),
                skip: true,
                alt_lf: random_alt_lf(rng, absolute),
                alt_q: None,
            };
        }
    }
    assign_segments(
        &mut grid,
        &layout,
        &header,
        &state.segment_ids,
        &INTRA_MODES,
        rng,
    );
    // ZEROMV from LAST: past its visible edges, a reference repeats them (8.5.2.4), and the loop
    // filter reads samples there.
    let mut picture = last.clone();
    picture.extend_edges();
    filter_frame(&mut picture, &grid, &layout, &header, &mut state.deltas);
    let frame = write(&Frame {
        header,
        tx_mode,
        probs: &FrameContext::DEFAULT,
        updates: true,
        blocks: &grid,
        levels: None,
        prev_blocks: Some(prev),
        prev_segment_ids: Some(&state.segment_ids),
    })?;
    state.end_frame(&header, &grid);
    Ok((frame, grid, picture))
}

/// Appends the P frames of `config` to `stream`, whose last frame has the grid `prev`, with
/// `state` what the decoder keeps after it. Each but the last codes a new synthetic picture or its
/// reference's picture again over a random inter grid ([`random_inter_grid`]), with a random
/// interpolation filter, motion vector precision, loop filter and segmentation; the last repeats
/// its reference ([`copy_frame`]). Every P frame predicts from the frame before it, filtered, and
/// reads that frame's motion vectors.
pub fn append_inter_frames<S: Sample>(
    config: &StreamConfig,
    rng: &mut Rng,
    mut prev: Vec<BlockInfo>,
    state: &mut DecoderState,
    stream: &mut TestStream<S>,
) -> Result<(), WriteError> {
    let StreamConfig {
        width,
        height,
        base_q_idx,
        tx_mode,
        tiles,
        inter_frames,
        ..
    } = *config;
    let layout = Layout::new(width, height, tiles.log2_cols, tx_mode);
    for i in 0..inter_frames {
        let last = &stream.pictures[stream.pictures.len() - 1];
        let (frame, picture, grid) = if i + 1 == inter_frames {
            let (frame, grid, picture) = copy_frame(config, rng, &prev, last, state)?;
            (frame, picture, grid)
        } else {
            // A new picture, or LAST's again: then every block predicting with a zero vector is
            // left without residual.
            let source = if rng.below(2) == 0 {
                synthetic_picture(width, height, rng)
            } else {
                last.clone()
            };
            let mut grid = random_inter_grid(&layout, rng);
            // Some blocks skipped: they keep their prediction, and the loop filter leaves the
            // transform edges inside skipped inter blocks alone, but not inside intra ones.
            for cell in &mut grid {
                cell.skip = rng.below(4) == 0;
            }
            let params = random_inter_params(rng);
            let mut header = inter_header(width, height, tiles, base_q_idx, params);
            header.profile = S::PROFILE;
            header.loop_filter = random_loop_filter(rng, base_q_idx);
            header.segmentation = random_segmentation(rng, false);
            assign_segments(
                &mut grid,
                &layout,
                &header,
                &state.segment_ids,
                &INTRA_MODES,
                rng,
            );
            let mut coded = encode_inter_frame(
                &source,
                &mut grid,
                &layout,
                &header.quantization,
                &header.segmentation,
                &params,
                last,
                Some(&prev),
                &[],
                &[],
            );
            filter_frame(&mut coded.recon, &grid, &layout, &header, &mut state.deltas);
            let frame = write(&Frame {
                header,
                tx_mode,
                probs: &FrameContext::DEFAULT,
                updates: true,
                blocks: &grid,
                levels: Some(levels(&coded)),
                prev_blocks: Some(&prev),
                prev_segment_ids: Some(&state.segment_ids),
            })?;
            state.end_frame(&header, &grid);
            (frame, coded.recon, grid)
        };
        stream.frames.push(frame);
        stream.pictures.push(picture);
        prev = grid;
    }
    Ok(())
}

/// A 10-bit key frame with levels only 10 bits have, those that need DCT_VAL_CATEGORY6's two high
/// bits: a black half predicted from the white half above it, in 32x32 transforms at the finest
/// quantizer. No smaller transform reaches such levels, and 32x32 ones only at quantizer indices
/// up to 4 and near full scale, so that random streams may never have one.
pub fn high_level_stream() -> Result<TestStream<u16>, WriteError> {
    let (width, height) = (128, 128);
    let tx_mode = TxMode::Allow32x32;
    let layout = Layout::new(width, height, 0, tx_mode);
    let mut source = Picture::new(width, height, u16::clip(i64::MAX));
    for plane in &mut source.planes {
        let half = plane.len() / 2;
        plane[half..].fill(0);
    }
    let size = BlockSize::B32x32;
    let block = BlockInfo {
        size,
        skip: false,
        segment_id: 0,
        prediction: Prediction::Intra {
            y: IntraMode::V,
            uv: IntraMode::V,
        },
        tx_size: tx_mode.tx_size(size),
    };
    let mut grid = std::vec![block; layout.mi_rows * layout.mi_cols];
    let mut header = key_header(width, height, TileLayout::default(), 1);
    header.profile = u16::PROFILE;
    let coded = encode_key_frame(&source, &mut grid, &layout, &header.quantization);
    let largest = coded.levels[0].iter().map(|l| l.unsigned_abs()).max();
    assert!(
        largest > Some(max_level(u8::PROFILE)),
        "no level needs the high bits: {largest:?}"
    );
    let frame = write(&Frame {
        header,
        tx_mode,
        probs: &FrameContext::DEFAULT,
        updates: true,
        blocks: &grid,
        levels: Some(levels(&coded)),
        prev_blocks: None,
        prev_segment_ids: None,
    })?;
    Ok(TestStream {
        frames: std::vec![frame],
        pictures: std::vec![coded.recon],
    })
}
