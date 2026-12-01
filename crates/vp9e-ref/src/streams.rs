//! Test streams for the decoder oracles: synthetic pictures and random coding decisions, coded
//! with the reference encoder, together with the pictures every decoder must output.
//! Deterministic for a given seed.

use vp9e_core::WriteError;
use vp9e_core::block::{BlockSize, Partition};
use vp9e_core::compressed::TxMode;
use vp9e_core::frame::{Frame, Levels};
use vp9e_core::header::{
    ColorConfig, ColorSpace, FrameHeader, FrameType, InterParams, InterpFilter, LoopFilter,
    MAX_SEGMENTS, Profile, Quantization, RefSlot, SegmentData, SegmentFeatures, Segmentation,
    TileLayout, tile_cols_log2_range,
};
use vp9e_core::modes::{BlockInfo, InterMode, IntraMode, Prediction, RefFrame};
use vp9e_core::probs::FrameContext;

use crate::encoder::{Layout, Picture, encode_key_frame};
use crate::transform::NonConformant;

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

/// Partitions every superblock at random, as far as the frame edges allow, into blocks of 8x8
/// and larger whose decisions `block` makes from their size.
pub fn random_partition(
    layout: &Layout,
    rng: &mut Rng,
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
            split(&mut grid, layout, rng, row, col, 3, block);
        }
    }
    grid
}

fn split(
    grid: &mut [BlockInfo],
    layout: &Layout,
    rng: &mut Rng,
    row: usize,
    col: usize,
    level: u8,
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
                split(grid, layout, rng, r, c, level - 1, block);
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
    random_partition(layout, rng, &mut |rng, size| BlockInfo {
        size,
        skip,
        segment_id: 0,
        prediction: Prediction::Intra {
            y: rng.pick(&INTRA_MODES),
            uv: rng.pick(&INTRA_MODES),
        },
    })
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
/// pattern like text, and noise, in 16x16 patches.
pub fn synthetic_picture(width: usize, height: usize, rng: &mut Rng) -> Picture {
    let mut picture = Picture::new(width, height, 0);
    for p in 0..3 {
        let (w, h) = picture.plane_size(p);
        let stride = picture.strides[p];
        for y in 0..h {
            for x in 0..w {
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

/// The header of a P frame that repeats LAST: segment 0, every block's segment, implies skip and
/// LAST, which predict with ZEROMV and code nothing. It stores itself into slot 0.
pub fn copy_header(width: usize, height: usize, tiles: TileLayout, base_q_idx: u8) -> FrameHeader {
    let refs = [0, 1, 2].map(|slot| RefSlot {
        slot,
        sign_bias: false,
    });
    let mut h = header(
        width,
        height,
        FrameType::Inter(InterParams {
            refresh: 1,
            refs,
            size_from_ref: Some(0),
            allow_high_precision_mv: false,
            interp_filter: InterpFilter::Regular,
        }),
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

/// What a test stream is made of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamConfig {
    pub width: usize,
    pub height: usize,
    /// 0 makes the key frame lossless, which needs `TxMode::Only4x4`.
    pub base_q_idx: u8,
    pub tx_mode: TxMode,
    pub tiles: TileLayout,
    /// P frames after the key frame, each repeating it.
    pub inter_frames: usize,
    pub seed: u64,
}

/// A coded test stream, frame by frame, with the picture every decoder must output for each.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestStream {
    pub frames: Vec<Vec<u8>>,
    pub pictures: Vec<Picture>,
}

/// Why a test stream could not be made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamError {
    /// The key frame's coefficients broke the specification's range requirements.
    NonConformant,
    Write(WriteError),
}

impl From<NonConformant> for StreamError {
    fn from(NonConformant: NonConformant) -> Self {
        Self::NonConformant
    }
}

impl From<WriteError> for StreamError {
    fn from(e: WriteError) -> Self {
        Self::Write(e)
    }
}

fn write(frame: &Frame<'_>) -> Result<Vec<u8>, WriteError> {
    let (w, h) = (frame.header.width as usize, frame.header.height as usize);
    let mut out = std::vec![0; (1 << 16) + 16 * w * h];
    let len = frame.write(&mut out)?;
    out.truncate(len);
    Ok(out)
}

/// Codes a key frame of a synthetic picture with random partitions and intra modes, then
/// `inter_frames` P frames that repeat it, each with its own random partition.
pub fn test_stream(config: &StreamConfig) -> Result<TestStream, StreamError> {
    let StreamConfig {
        width,
        height,
        base_q_idx,
        tx_mode,
        tiles,
        inter_frames,
        seed,
    } = *config;
    let mut rng = Rng::new(seed);
    let layout = Layout::new(width, height, tiles.log2_cols, tx_mode);
    let source = synthetic_picture(width, height, &mut rng);
    let mut grid = random_intra_grid(&layout, &mut rng, false);
    let header = key_header(width, height, tiles, base_q_idx);
    let coded = encode_key_frame(&source, &mut grid, &layout, &header.quantization)?;
    let levels = [0, 1, 2].map(|p| Levels {
        levels: &coded.levels[p],
        stride: source.strides[p],
    });
    let mut frames = std::vec![write(&Frame {
        header,
        tx_mode,
        probs: &FrameContext::DEFAULT,
        blocks: &grid,
        levels: Some(levels),
    })?];
    for _ in 0..inter_frames {
        let grid = random_partition(&layout, &mut rng, &mut |_, size| BlockInfo {
            size,
            skip: true,
            segment_id: 0,
            prediction: Prediction::Inter {
                reference: RefFrame::Last,
                mode: InterMode::Zero,
            },
        });
        frames.push(write(&Frame {
            header: copy_header(width, height, tiles, base_q_idx),
            tx_mode,
            probs: &FrameContext::DEFAULT,
            blocks: &grid,
            levels: None,
        })?);
    }
    let pictures = std::vec![coded.recon; frames.len()];
    Ok(TestStream { frames, pictures })
}
