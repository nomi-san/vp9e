//! A frame's coded blocks in device memory: what the frame coding kernels write, what the entropy
//! coder reads, and what the next frame predicts from.

use vp9e_core::block::{BlockSize, TxSize, TxType};
use vp9e_core::compressed::TxMode;
use vp9e_core::header::Profile;
use vp9e_core::modes::{BlockInfo, InterMode, IntraMode, Mv, Prediction, RefFrame};
use vp9e_core::tokens::scan;
use vp9e_gpu::{Error, Gpu, GpuBuffer, Memory};
use vp9e_kernels::{inter_sb, intra_sb, loop_filter, tx_block};

use crate::intra::partition;
use crate::source::GpuPicture;

/// A frame's blocks before coding, in device memory: one mode-info cell and one motion vector per
/// 8x8 cell in raster order, as [`cell_words`] makes them. Uploaded once, they are coded from as
/// often as wanted: the frame coders copy them into their output on the GPU.
#[derive(Debug)]
pub struct Decisions<B> {
    pub(crate) cells: B,
    pub(crate) mvs: B,
    /// The frame's size.
    pub(crate) width: usize,
    pub(crate) height: usize,
}

impl<B: GpuBuffer> Decisions<B> {
    /// `blocks`, one per 8x8 cell of a `width` by `height` frame in raster order, uploaded.
    /// Waits for the upload.
    pub fn new<G: Gpu<Buffer = B>>(
        gpu: &G,
        width: usize,
        height: usize,
        blocks: &[BlockInfo],
    ) -> Result<Self, Error> {
        if blocks.len() != width.div_ceil(8) * height.div_ceil(8) {
            return Err(Error::OutOfBounds);
        }
        let words: Vec<[u32; 2]> = blocks.iter().map(cell_words).collect();
        let cells: Vec<u8> = words.iter().flat_map(|w| w[0].to_le_bytes()).collect();
        let mvs: Vec<u8> = words.iter().flat_map(|w| w[1].to_le_bytes()).collect();
        let bytes = cells.len();
        let staging = gpu.alloc(2 * bytes, Memory::Host)?;
        staging.write(0, &cells)?;
        staging.write(bytes, &mvs)?;
        let decisions = Self {
            cells: gpu.alloc(bytes, Memory::Device)?,
            mvs: gpu.alloc(bytes, Memory::Device)?,
            width,
            height,
        };
        let mut batch = gpu.batch()?;
        gpu.copy(&mut batch, &staging, 0, &decisions.cells, 0, bytes)?;
        gpu.copy(&mut batch, &staging, bytes, &decisions.mvs, 0, bytes)?;
        gpu.wait(&gpu.submit(batch)?)?;
        Ok(decisions)
    }

    /// A key frame's blocks: squares of `block` where they can be coded whole, smaller ones at
    /// the frame's edges ([`partition`]), for the kernel to decide.
    pub fn partition<G: Gpu<Buffer = B>>(
        gpu: &G,
        width: usize,
        height: usize,
        block: BlockSize,
    ) -> Result<Self, Error> {
        let blocks: Vec<BlockInfo> = partition(height.div_ceil(8), width.div_ceil(8), block)
            .into_iter()
            .map(|size| BlockInfo {
                size,
                skip: false,
                segment_id: 0,
                prediction: Prediction::Intra {
                    y: IntraMode::Dc,
                    uv: IntraMode::Dc,
                },
                tx_size: size.max_tx_size(),
            })
            .collect();
        Self::new(gpu, width, height, &blocks)
    }
}

/// A frame's coded blocks, in device memory.
#[derive(Debug)]
pub struct FrameOutput<B> {
    pub recon: GpuPicture<B>,
    /// Each plane's coefficient levels, one 32-bit value per sample position.
    pub levels: [B; 3],
    /// Each plane's nonzero map: one 32-bit word per 4x4 unit, the word of the transform block
    /// covering it: 0 where it keeps no nonzero level, otherwise its end of block (one past the
    /// last place in its scan of a nonzero level) in bits 0-10 and the bool symbols its tokens
    /// take above them. The entropy coder reads token contexts, ends of block and symbol counts
    /// from it.
    pub nonzero: [B; 3],
    /// The mode-info grid, one 32-bit cell per 8x8, and each cell's motion vector (see
    /// [`block_info`]).
    pub grid: B,
    pub mvs: B,
    /// The inter coder's own: a copy of `mvs` it reads while it rewrites them, and ten words per
    /// cell for its choice of vectors.
    pub(crate) round_mvs: B,
    pub(crate) choices: B,
    /// The inter coder's order of intra blocks: a word per cell for the neighbours each still
    /// waits for, a queue of as many words, and four counters (lib/inter_sb's `INTRA_`).
    pub(crate) intra_waits: B,
    pub(crate) intra_queue: B,
    /// After an inter frame, `vp9e_kernels::inter_sb::INTRA_STATUS` is 0 unless its intra blocks
    /// went wrong.
    pub intra_counters: B,
    /// The coding kernel's frame parameters.
    pub(crate) frame: B,
    /// Where the host writes the frame parameters, and any decisions, before they are copied.
    pub(crate) staging: B,
    /// The loop filter's parameters, and where the host writes them first.
    pub(crate) filter: B,
    pub(crate) filter_staging: B,
    /// The loop filter's decision at every edge point (`loop_filter::Frame::edges`).
    pub(crate) filter_edges: B,
}

impl<B: GpuBuffer> FrameOutput<B> {
    /// What a frame of `width` by `height` samples of `profile`'s bit depth is coded into.
    pub fn new<G: Gpu<Buffer = B>>(
        gpu: &G,
        width: usize,
        height: usize,
        profile: Profile,
    ) -> Result<Self, Error> {
        let recon = GpuPicture::new(gpu, width, height, profile)?;
        let levels = [
            gpu.alloc(recon.samples(0) * 4, Memory::Device)?,
            gpu.alloc(recon.samples(1) * 4, Memory::Device)?,
            gpu.alloc(recon.samples(2) * 4, Memory::Device)?,
        ];
        // One 4-byte word per 16 samples.
        let nonzero = [
            gpu.alloc(recon.samples(0) / 4, Memory::Device)?,
            gpu.alloc(recon.samples(1) / 4, Memory::Device)?,
            gpu.alloc(recon.samples(2) / 4, Memory::Device)?,
        ];
        let cells = width.div_ceil(8) * height.div_ceil(8);
        let params = size_of::<intra_sb::Frame>().max(size_of::<inter_sb::Frame>());
        let filter = size_of::<loop_filter::Frame>() + size_of::<loop_filter::Levels>();
        let superblocks = width.div_ceil(64) * height.div_ceil(64);
        Ok(Self {
            recon,
            levels,
            nonzero,
            grid: gpu.alloc(cells * 4, Memory::Device)?,
            mvs: gpu.alloc(cells * 4, Memory::Device)?,
            round_mvs: gpu.alloc(cells * 4, Memory::Device)?,
            choices: gpu.alloc(cells * 10 * 4, Memory::Device)?,
            intra_waits: gpu.alloc(cells * 4, Memory::Device)?,
            intra_queue: gpu.alloc(cells * 4, Memory::Device)?,
            intra_counters: gpu.alloc(inter_sb::INTRA_COUNTERS * 4, Memory::Device)?,
            frame: gpu.alloc(params, Memory::Device)?,
            staging: gpu.alloc(params, Memory::Host)?,
            filter: gpu.alloc(filter, Memory::Device)?,
            filter_staging: gpu.alloc(filter, Memory::Host)?,
            filter_edges: gpu.alloc(superblocks * loop_filter::EDGE_WORDS * 4, Memory::Device)?,
        })
    }

    /// The device address of the inter coder's status word for the frame's intra blocks: not 0
    /// if they went wrong (never), and the frame is then replaced ([`crate::replace`]).
    pub(crate) fn intra_status(&self) -> u64 {
        self.intra_counters.address() + (inter_sb::INTRA_STATUS * 4) as u64
    }
}

/// Every block size, in the order the cells number them.
const SIZES: [BlockSize; 13] = [
    BlockSize::B4x4,
    BlockSize::B4x8,
    BlockSize::B8x4,
    BlockSize::B8x8,
    BlockSize::B8x16,
    BlockSize::B16x8,
    BlockSize::B16x16,
    BlockSize::B16x32,
    BlockSize::B32x16,
    BlockSize::B32x32,
    BlockSize::B32x64,
    BlockSize::B64x32,
    BlockSize::B64x64,
];

const INTRA_MODES: [IntraMode; 10] = [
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

const TX_SIZES: [TxSize; 4] = [
    TxSize::Tx4x4,
    TxSize::Tx8x8,
    TxSize::Tx16x16,
    TxSize::Tx32x32,
];

const INTER_MODES: [InterMode; 4] = [
    InterMode::Nearest,
    InterMode::Near,
    InterMode::Zero,
    InterMode::New,
];

/// A block's decisions from its mode-info cell and its motion vector word, as the kernels read
/// and write them, in a frame of transform mode `tx_mode`. The cell holds the block size in bits
/// 0-3, skip in bit 4, the luma transform size in bits 5-6 (its log2 less 2, read under `Select`
/// where the block codes one; the mode sets the others'), the luma mode in bits 8-11, numbered as
/// the specification's `y_mode` (the intra modes, then NEARESTMV 10, NEARMV 11, ZEROMV 12 and
/// NEWMV 13), an intra block's chroma mode in bits 12-15, and the segment id in bits 16-18. The
/// word holds the vector's row in its low 16 bits and its column in the high 16. Inter blocks
/// predict from LAST.
pub fn block_info(cell: u32, mv: u32, tx_mode: TxMode) -> Option<BlockInfo> {
    let field = |shift: u32| usize::try_from((cell >> shift) & 0xf).ok();
    let y_mode = field(8)?;
    let prediction = match y_mode.checked_sub(10) {
        None => Prediction::Intra {
            y: *INTRA_MODES.get(y_mode)?,
            uv: *INTRA_MODES.get(field(12)?)?,
        },
        Some(mode) => {
            let [r0, r1, c0, c1] = mv.to_le_bytes();
            Prediction::Inter {
                reference: RefFrame::Last,
                mode: *INTER_MODES.get(mode)?,
                mv: Mv {
                    row: i16::from_le_bytes([r0, r1]),
                    col: i16::from_le_bytes([c0, c1]),
                },
            }
        }
    };
    let size = *SIZES.get(field(0)?)?;
    let skip = cell & 0x10 != 0;
    let inter = matches!(prediction, Prediction::Inter { .. });
    let tx_size = if tx_mode == TxMode::Select && !(skip && inter) {
        let tx = *TX_SIZES.get(usize::try_from((cell >> 5) & 3).ok()?)?;
        (tx <= size.max_tx_size()).then_some(tx)?
    } else {
        tx_mode.tx_size(size)
    };
    Some(BlockInfo {
        size,
        skip,
        segment_id: u8::try_from((cell >> 16) & 7).ok()?,
        prediction,
        tx_size,
    })
}

/// A block's cell and motion vector word (see [`block_info`]). The reference is not stored: inter
/// blocks predict from LAST.
pub fn cell_words(block: &BlockInfo) -> [u32; 2] {
    let (y, uv) = match block.prediction {
        Prediction::Intra { y, uv } => (y as u32, uv as u32),
        Prediction::Inter { mode, .. } => (10 + mode as u32, 0),
    };
    let mv = block.mv();
    let ([r0, r1], [c0, c1]) = (mv.row.to_le_bytes(), mv.col.to_le_bytes());
    [
        block.size as u32
            | u32::from(block.skip) << 4
            | (block.tx_size as u32) << 5
            | y << 8
            | uv << 12
            | u32::from(block.segment_id) << 16,
        u32::from_le_bytes([r0, r1, c0, c1]),
    ]
}

/// The scans the frame coding kernels find each transform block's end of block and count its
/// tokens' symbols with.
pub(crate) fn scans() -> tx_block::Scans {
    fn set(direction: fn(&[u16], &mut [u32])) -> tx_block::ScanSet {
        fn one<const N: usize>(
            size: TxSize,
            tx_type: TxType,
            direction: fn(&[u16], &mut [u32]),
        ) -> [u32; N] {
            let mut words = [0; N];
            direction(scan(size, tx_type).order, &mut words);
            words
        }
        // The default scan, then the column scan, DCT_ADST's, then the row scan, ADST_DCT's.
        let types = [TxType::DctDct, TxType::DctAdst, TxType::AdstDct];
        tx_block::ScanSet {
            scan4: types.map(|t| one(TxSize::Tx4x4, t, direction)),
            scan8: types.map(|t| one(TxSize::Tx8x8, t, direction)),
            scan16: types.map(|t| one(TxSize::Tx16x16, t, direction)),
            scan32: one(TxSize::Tx32x32, TxType::DctDct, direction),
        }
    }
    tx_block::Scans {
        // For each raster position, its place in the scan.
        inverse: set(|order, words| {
            for (place, &pos) in (0u32..).zip(order) {
                words[usize::from(pos)] = place;
            }
        }),
        // For each place in the scan, its raster position.
        forward: set(|order, words| {
            for (word, &pos) in words.iter_mut().zip(order) {
                *word = u32::from(pos);
            }
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vp9e_kernels::param_bytes;

    /// The words at lib/tx_block's `inverse_scan_at` offsets, by size and transform type, invert
    /// the specification's scans, and as many words further on they are the scans.
    #[test]
    fn scans_are_where_the_kernels_read_them() {
        let table = scans();
        let words: Vec<u32> = param_bytes(&table)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        let types = [
            TxType::DctDct,
            TxType::AdstDct,
            TxType::DctAdst,
            TxType::AdstAdst,
        ];
        for (log2, size) in [
            (2, TxSize::Tx4x4),
            (3, TxSize::Tx8x8),
            (4, TxSize::Tx16x16),
            (5, TxSize::Tx32x32),
        ] {
            for tx_type in types {
                // Where lib/tx_block's inverse_scan_at looks.
                let first = [0, 48, 240, 1008][log2 - 2];
                let kind = match tx_type {
                    TxType::DctAdst => 1,
                    TxType::AdstDct => 2,
                    _ => 0,
                };
                let at = if log2 == 5 {
                    first
                } else {
                    first + kind * (1 << (2 * log2))
                };
                let order = scan(size, tx_type).order;
                for (place, &pos) in order.iter().enumerate() {
                    assert_eq!(
                        words[at + usize::from(pos)] as usize,
                        place,
                        "{size:?} {tx_type:?}"
                    );
                    // FORWARD_SCANS.
                    assert_eq!(
                        words[2032 + at + place],
                        u32::from(pos),
                        "{size:?} {tx_type:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn cells_round_trip() {
        let cell = BlockSize::B32x32 as u32 | 0x10 | (3 << 5) | (2 << 8) | (9 << 12);
        let info = block_info(cell, 0, TxMode::Allow32x32).unwrap();
        assert_eq!(info.size, BlockSize::B32x32);
        assert!(info.skip);
        assert_eq!(info.tx_size, TxSize::Tx32x32);
        assert_eq!(
            info.prediction,
            Prediction::Intra {
                y: IntraMode::H,
                uv: IntraMode::Tm
            }
        );
        assert_eq!(cell_words(&info), [cell, 0]);
        let inter = BlockInfo {
            size: BlockSize::B16x16,
            skip: false,
            segment_id: 0,
            prediction: Prediction::Inter {
                reference: RefFrame::Last,
                mode: InterMode::New,
                mv: Mv { row: -3, col: 1000 },
            },
            tx_size: TxSize::Tx4x4,
        };
        let [cell, mv] = cell_words(&inter);
        assert_eq!((cell >> 8) & 0xf, 13);
        assert_eq!(block_info(cell, mv, TxMode::Select), Some(inter));
        // Other modes set the size; under Select a skipped inter block takes the largest, and a
        // coded size must fit.
        assert_eq!(
            block_info(cell, mv, TxMode::Allow8x8).map(|b| b.tx_size),
            Some(TxSize::Tx8x8)
        );
        assert_eq!(
            block_info(cell | 0x10, mv, TxMode::Select).map(|b| b.tx_size),
            Some(TxSize::Tx16x16)
        );
        assert_eq!(block_info(cell | 3 << 5, mv, TxMode::Select), None);
        // The mode field takes 0 to 13 only.
        assert_eq!(
            block_info(BlockSize::B8x8 as u32 | 14 << 8, 0, TxMode::Select),
            None
        );
        assert_eq!(block_info(13, 0, TxMode::Select), None);
    }
}
