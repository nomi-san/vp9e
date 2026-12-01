//! Test streams for the decoder oracles: synthetic pictures and random coding decisions, coded
//! with the reference encoder and loop filtered, together with the pictures every decoder must
//! output. Deterministic for a given seed.

use vp9e_core::WriteError;
use vp9e_core::block::{BlockSize, Partition};
use vp9e_core::compressed::TxMode;
use vp9e_core::frame::{Frame, Levels};
use vp9e_core::header::{
    ColorConfig, ColorSpace, FrameHeader, FrameType, InterParams, InterpFilter, LoopFilter,
    LoopFilterDeltas, MAX_SEGMENTS, Profile, Quantization, RefSlot, SegmentData, SegmentFeatures,
    Segmentation, TileLayout, tile_cols_log2_range,
};
use vp9e_core::modes::{BlockInfo, InterMode, IntraMode, Mv, Prediction, RefFrame};
use vp9e_core::probs::FrameContext;

use crate::encoder::{CodedFrame, Layout, Picture, encode_inter_frame, encode_key_frame};
use crate::loopfilter::{Deltas, levels as filter_levels, loop_filter};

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

/// Random partitions with random intra modes.
pub fn random_intra_grid(layout: &Layout, rng: &mut Rng, skip: bool) -> Vec<BlockInfo> {
    random_partition(layout, rng, false, &mut |rng, size| BlockInfo {
        size,
        skip,
        segment_id: 0,
        prediction: Prediction::Intra {
            y: rng.pick(&INTRA_MODES),
            uv: rng.pick(&INTRA_MODES),
        },
    })
}

/// Random partitions, a fifth of the blocks intra with random modes, the rest predicting from
/// LAST with a random inter mode and a random vector. The vector counts for NEWMV only: the
/// encoder replaces it with what the other modes imply. Vectors are mostly a few samples long,
/// some reach far past small frames.
pub fn random_inter_grid(layout: &Layout, rng: &mut Rng) -> Vec<BlockInfo> {
    random_partition(layout, rng, false, &mut |rng, size| {
        random_inter_block(rng, size, &INTRA_MODES)
    })
}

/// [`random_inter_grid`] as the GPU's inter coder takes it: square blocks, and intra blocks with
/// the modes of [`GPU_INTRA_MODES`].
pub fn random_gpu_inter_grid(layout: &Layout, rng: &mut Rng) -> Vec<BlockInfo> {
    random_partition(layout, rng, true, &mut |rng, size| {
        random_inter_block(rng, size, &GPU_INTRA_MODES)
    })
}

fn random_inter_block(rng: &mut Rng, size: BlockSize, intra_modes: &[IntraMode]) -> BlockInfo {
    BlockInfo {
        size,
        skip: false,
        segment_id: 0,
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
/// nearby values, where the loop filter's widest filter applies.
pub fn synthetic_picture(width: usize, height: usize, rng: &mut Rng) -> Picture {
    let mut picture = Picture::new(width, height, 0);
    for p in 0..3 {
        let (w, h) = picture.plane_size(p);
        let stride = picture.strides[p];
        let areas = w.div_ceil(32);
        let flat: Vec<Option<u8>> = (0..areas * h.div_ceil(32))
            .map(|_| (rng.below(3) == 0).then(|| 100 + rng.pick(&[0, 1, 2, 6, 12, 24])))
            .collect();
        for y in 0..h {
            for x in 0..w {
                if let Some(value) = flat[(y / 32) * areas + x / 32] {
                    picture.planes[p][y * stride + x] = value;
                    continue;
                }
                picture.planes[p][y * stride + x] = match (x / 16 + y / 16 + p) % 3 {
                    0 => u8::try_from(x * 255 / w).unwrap_or(u8::MAX),
                    1 => {
                        if (x / 2 + y / 3) % 2 == 0 {
                            30
                        } else {
                            220
                        }
                    }
                    _ => rng.next_u64().to_le_bytes()[0],
                };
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
pub fn textured_picture(width: usize, height: usize, rng: &mut Rng) -> Picture {
    // Sixteenths of a sample's value, 16 fractional bits.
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
    let mut picture = Picture::new(width, height, 0);
    for p in 0..3 {
        let (w, h) = picture.plane_size(p);
        let stride = picture.strides[p];
        for y in 0..h {
            for x in 0..w {
                let value = (128 + (sum[y * width + x] >> 16)).clamp(0, 255);
                picture.planes[p][y * stride + x] = u8::try_from(value).unwrap_or(u8::MAX);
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
fn filter_frame(
    picture: &mut Picture,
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

/// What a test stream is made of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamConfig {
    pub width: usize,
    pub height: usize,
    /// 0 makes the key frame lossless, which needs `TxMode::Only4x4`.
    pub base_q_idx: u8,
    pub tx_mode: TxMode,
    pub tiles: TileLayout,
    /// P frames after the key frame, each predicting from the frame before it: all but the last
    /// code random modes, motion vectors and residual, and the last repeats its reference.
    pub inter_frames: usize,
    pub seed: u64,
}

/// A coded test stream, frame by frame, with the picture every decoder must output for each.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestStream {
    pub frames: Vec<Vec<u8>>,
    pub pictures: Vec<Picture>,
}

fn write(frame: &Frame<'_>) -> Result<Vec<u8>, WriteError> {
    let (w, h) = (frame.header.width as usize, frame.header.height as usize);
    let mut out = std::vec![0; (1 << 16) + 16 * w * h];
    let len = frame.write(&mut out)?;
    out.truncate(len);
    Ok(out)
}

/// The coefficient levels of a coded frame, as the frame writer reads them.
fn levels(coded: &CodedFrame) -> [Levels<'_>; 3] {
    [0, 1, 2].map(|p| Levels {
        levels: &coded.levels[p],
        stride: coded.recon.strides[p],
    })
}

/// Codes a key frame of a synthetic picture with random partitions and intra modes, then the P
/// frames [`append_inter_frames`] codes.
pub fn test_stream(config: &StreamConfig) -> Result<TestStream, WriteError> {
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
    let layout = Layout::new(width, height, tiles.log2_cols, tx_mode);
    let source = synthetic_picture(width, height, &mut rng);
    let mut grid = random_intra_grid(&layout, &mut rng, false);
    let mut header = key_header(width, height, tiles, base_q_idx);
    header.loop_filter = random_loop_filter(&mut rng, base_q_idx);
    let mut coded = encode_key_frame(&source, &mut grid, &layout, &header.quantization);
    // A key frame resets the adjustments.
    let mut deltas = Deltas::DEFAULT;
    filter_frame(&mut coded.recon, &grid, &layout, &header, &mut deltas);
    let frame = write(&Frame {
        header,
        tx_mode,
        probs: &FrameContext::DEFAULT,
        blocks: &grid,
        levels: Some(levels(&coded)),
        prev_blocks: None,
    })?;
    let mut stream = TestStream {
        frames: std::vec![frame],
        pictures: std::vec![coded.recon],
    };
    append_inter_frames(config, &mut rng, grid, &mut deltas, &mut stream)?;
    Ok(stream)
}

/// A test stream's last P frame, which repeats its reference ([`copy_header`]) over a random
/// partition, after a frame whose grid is `prev` and whose picture is `last`. It filters its
/// blocks' edges with a random loop filter, the segment's level absolute, a delta or the frame's,
/// and `deltas` the adjustments in force before it. Returns its bytes, its grid and its picture.
pub fn copy_frame(
    config: &StreamConfig,
    rng: &mut Rng,
    prev: &[BlockInfo],
    last: &Picture,
    deltas: &mut Deltas,
) -> Result<(Vec<u8>, Vec<BlockInfo>, Picture), WriteError> {
    let StreamConfig {
        width,
        height,
        base_q_idx,
        tx_mode,
        tiles,
        ..
    } = *config;
    let layout = Layout::new(width, height, tiles.log2_cols, tx_mode);
    let grid = random_partition(&layout, rng, false, &mut |_, size| BlockInfo {
        size,
        skip: true,
        segment_id: 0,
        prediction: Prediction::Inter {
            reference: RefFrame::Last,
            mode: InterMode::Zero,
            mv: Mv::ZERO,
        },
    });
    let mut header = copy_header(width, height, tiles, base_q_idx);
    header.loop_filter = random_loop_filter(rng, base_q_idx);
    if let Some(data) = &mut header.segmentation.data {
        data.absolute = rng.below(2) == 0;
        data.features[0].alt_lf = match rng.below(3) {
            0 => None,
            _ if data.absolute => Some(rng.pick(&[0, 1, 9, 40, 63])),
            _ => Some(rng.pick(&DELTAS)),
        };
    }
    // ZEROMV from LAST: past its visible edges, a reference repeats them (8.5.2.4), and the loop
    // filter reads samples there.
    let mut picture = last.clone();
    picture.extend_edges();
    filter_frame(&mut picture, &grid, &layout, &header, deltas);
    let frame = write(&Frame {
        header,
        tx_mode,
        probs: &FrameContext::DEFAULT,
        blocks: &grid,
        levels: None,
        prev_blocks: Some(prev),
    })?;
    Ok((frame, grid, picture))
}

/// Appends the P frames of `config` to `stream`, whose last frame has the grid `prev`, with
/// `deltas` the loop filter adjustments in force after it. Each but the last codes a new synthetic
/// picture or its reference's picture again over a random inter grid ([`random_inter_grid`]),
/// with a random interpolation filter, motion vector precision and loop filter; the last repeats
/// its reference ([`copy_frame`]). Every P frame predicts from the frame before it, filtered, and
/// reads that frame's motion vectors.
pub fn append_inter_frames(
    config: &StreamConfig,
    rng: &mut Rng,
    mut prev: Vec<BlockInfo>,
    deltas: &mut Deltas,
    stream: &mut TestStream,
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
            let (frame, grid, picture) = copy_frame(config, rng, &prev, last, deltas)?;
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
            header.loop_filter = random_loop_filter(rng, base_q_idx);
            let mut coded = encode_inter_frame(
                &source,
                &mut grid,
                &layout,
                &header.quantization,
                &params,
                last,
                Some(&prev),
            );
            filter_frame(&mut coded.recon, &grid, &layout, &header, deltas);
            let frame = write(&Frame {
                header,
                tx_mode,
                probs: &FrameContext::DEFAULT,
                blocks: &grid,
                levels: Some(levels(&coded)),
                prev_blocks: Some(&prev),
            })?;
            (frame, coded.recon, grid)
        };
        stream.frames.push(frame);
        stream.pictures.push(picture);
        prev = grid;
    }
    Ok(())
}
