//! Intra coding of key frames on the GPU: a fixed partition policy, and the kernel that picks
//! each block's modes and codes it, one anti-diagonal of superblocks at a time.

use vp9e_core::block::BlockSize;
use vp9e_core::compressed::TxMode;
use vp9e_core::header::{Quantization, TileLayout};
use vp9e_core::modes::{BlockInfo, IntraMode, Prediction};
use vp9e_core::quant::{Quantizer, quantizer};
use vp9e_gpu::{Error, Gpu, GpuBuffer, Memory};
use vp9e_kernels::{intra_sb, param_bytes};

use crate::source::GpuPicture;

/// How a key frame is partitioned and transformed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntraPolicy {
    /// The block size: 8x8, 16x16, 32x32 or 64x64.
    pub block: BlockSize,
    /// The largest transform. Each block uses the largest its size and this allow.
    pub tx_mode: TxMode,
}

/// What one key frame is coded with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntraFrameParams {
    pub policy: IntraPolicy,
    /// Prediction does not cross a tile's left edge, and the entropy coder codes each tile on
    /// its own.
    pub tiles: TileLayout,
    pub quantization: Quantization,
}

const SQUARES: [BlockSize; 4] = [
    BlockSize::B8x8,
    BlockSize::B16x16,
    BlockSize::B32x32,
    BlockSize::B64x64,
];

/// Each 8x8 cell's block size under `block`: squares of that size where they can be coded
/// whole, and smaller squares at the frame's right and bottom edges, where the bitstream cannot
/// code a square that lies more than half outside.
pub fn partition(mi_rows: usize, mi_cols: usize, block: BlockSize) -> Vec<BlockSize> {
    let target = SQUARES.iter().position(|&s| s == block).unwrap_or(0);
    let mut sizes = vec![BlockSize::B8x8; mi_rows * mi_cols];
    let mut stack: Vec<(usize, usize, usize)> = Vec::new();
    for sb_row in (0..mi_rows).step_by(8) {
        for sb_col in (0..mi_cols).step_by(8) {
            stack.push((3, sb_row, sb_col));
        }
    }
    while let Some((level, row, col)) = stack.pop() {
        if row >= mi_rows || col >= mi_cols {
            continue;
        }
        let half = (1 << level) >> 1;
        let whole = level == 0 || (row + half < mi_rows && col + half < mi_cols);
        if level <= target && whole {
            for r in row..(row + (1 << level)).min(mi_rows) {
                for c in col..(col + (1 << level)).min(mi_cols) {
                    sizes[r * mi_cols + c] = SQUARES[level];
                }
            }
        } else {
            for (r, c) in [(0, 0), (0, half), (half, 0), (half, half)] {
                stack.push((level - 1, row + r, col + c));
            }
        }
    }
    sizes
}

const MODES: [IntraMode; 10] = [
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

/// A block's decisions from its mode-info cell, as the kernel writes it: block size in bits 0-3,
/// skip in bit 4, the luma mode in bits 8-11 and the chroma mode in bits 12-15.
pub fn block_info(cell: u32) -> Option<BlockInfo> {
    let field = |shift: u32| usize::try_from((cell >> shift) & 0xf).ok();
    let size_index = field(0)?;
    Some(BlockInfo {
        size: *SQUARES.iter().find(|&&s| s as usize == size_index)?,
        skip: cell & 0x10 != 0,
        segment_id: 0,
        prediction: Prediction::Intra {
            y: *MODES.get(field(8)?)?,
            uv: *MODES.get(field(12)?)?,
        },
    })
}

/// What the kernel writes for one key frame, in device memory.
#[derive(Debug)]
pub struct IntraOutput<B> {
    pub recon: GpuPicture<B>,
    /// Each plane's coefficient levels, one 32-bit value per sample position.
    pub levels: [B; 3],
    /// Each plane's nonzero map: one 32-bit word per 4x4 unit, set where the transform block
    /// covering it keeps a nonzero level. The entropy coder reads token contexts from it.
    pub nonzero: [B; 3],
    /// The mode-info grid, one 32-bit cell per 8x8 (see [`block_info`]).
    pub grid: B,
    /// The kernel's frame parameters.
    frame: B,
    /// Where the host writes the frame parameters and the partition before they are copied.
    staging: B,
}

impl<B: GpuBuffer> IntraOutput<B> {
    pub fn new<G: Gpu<Buffer = B>>(gpu: &G, width: usize, height: usize) -> Result<Self, Error> {
        let recon = GpuPicture::new(gpu, width, height)?;
        let levels = [
            gpu.alloc(recon.planes[0].size() * 4, Memory::Device)?,
            gpu.alloc(recon.planes[1].size() * 4, Memory::Device)?,
            gpu.alloc(recon.planes[2].size() * 4, Memory::Device)?,
        ];
        // One 4-byte word per 16 samples.
        let nonzero = [
            gpu.alloc(recon.planes[0].size() / 4, Memory::Device)?,
            gpu.alloc(recon.planes[1].size() / 4, Memory::Device)?,
            gpu.alloc(recon.planes[2].size() / 4, Memory::Device)?,
        ];
        let cells = width.div_ceil(8) * height.div_ceil(8);
        Ok(Self {
            recon,
            levels,
            nonzero,
            grid: gpu.alloc(cells * 4, Memory::Device)?,
            frame: gpu.alloc(size_of::<intra_sb::Frame>(), Memory::Device)?,
            staging: gpu.alloc(size_of::<intra_sb::Frame>() + cells * 4, Memory::Host)?,
        })
    }
}

fn word(value: usize) -> Result<u32, Error> {
    u32::try_from(value).map_err(|_| Error::OutOfBounds)
}

fn kernel_quantizer(q: Quantizer) -> intra_sb::Quantizer {
    intra_sb::Quantizer {
        dequant: q.dequant,
        round: q.round,
        quant: q.quant,
    }
}

/// The intra coding kernel, loaded.
#[derive(Debug)]
pub struct IntraCoder<K> {
    kernel: K,
}

impl<K> IntraCoder<K> {
    pub fn new<G: Gpu<Kernel = K>>(gpu: &G) -> Result<Self, Error> {
        Ok(Self {
            kernel: gpu.load(&intra_sb::KERNEL)?,
        })
    }

    /// Records the coding of `source` as a key frame into `out`.
    ///
    /// The host writes the frame's parameters into `out`'s staging memory now, so no earlier
    /// recording into the same `out` may still be in flight.
    pub fn record<G: Gpu<Kernel = K>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        source: &GpuPicture<G::Buffer>,
        out: &IntraOutput<G::Buffer>,
        params: &IntraFrameParams,
    ) -> Result<(), Error> {
        let IntraFrameParams {
            policy,
            tiles,
            quantization,
        } = *params;
        let (width, height) = (source.width, source.height);
        if (out.recon.width, out.recon.height) != (width, height) {
            return Err(Error::OutOfBounds);
        }
        let (mi_rows, mi_cols) = (height.div_ceil(8), width.div_ceil(8));
        let (sb_rows, sb_cols) = (mi_rows.div_ceil(8), mi_cols.div_ceil(8));
        let frame = intra_sb::Frame {
            source_y: source.planes[0].address(),
            source_u: source.planes[1].address(),
            source_v: source.planes[2].address(),
            recon_y: out.recon.planes[0].address(),
            recon_u: out.recon.planes[1].address(),
            recon_v: out.recon.planes[2].address(),
            levels_y: out.levels[0].address(),
            levels_u: out.levels[1].address(),
            levels_v: out.levels[2].address(),
            nonzero_y: out.nonzero[0].address(),
            nonzero_u: out.nonzero[1].address(),
            nonzero_v: out.nonzero[2].address(),
            grid: out.grid.address(),
            stride_y: word(source.strides()[0])?,
            mi_rows: word(mi_rows)?,
            mi_cols: word(mi_cols)?,
            sb_cols: word(sb_cols)?,
            tile_cols_log2: u32::from(tiles.log2_cols),
            tx_mode: (policy.tx_mode.largest() as u32).min(3),
            quant_y: kernel_quantizer(quantizer(&quantization, 0)),
            quant_uv: kernel_quantizer(quantizer(&quantization, 1)),
        };
        let frame_bytes = param_bytes(&frame);
        let cells: Vec<u8> = partition(mi_rows, mi_cols, policy.block)
            .iter()
            .flat_map(|&size| (size as u32).to_le_bytes())
            .collect();
        out.staging.write(0, frame_bytes)?;
        out.staging.write(frame_bytes.len(), &cells)?;
        gpu.copy(batch, &out.staging, 0, &out.frame, 0, frame_bytes.len())?;
        gpu.copy(
            batch,
            &out.staging,
            frame_bytes.len(),
            &out.grid,
            0,
            cells.len(),
        )?;
        for plane in out
            .recon
            .planes
            .iter()
            .chain(&out.levels)
            .chain(&out.nonzero)
        {
            gpu.fill(batch, plane, 0, plane.size(), 0)?;
        }
        for diagonal in 0..sb_rows + sb_cols - 1 {
            let first = diagonal.saturating_sub(sb_cols - 1);
            let last = diagonal.min(sb_rows - 1);
            let params = intra_sb::Params {
                frame: out.frame.address(),
                diagonal: word(diagonal)?,
                pad: 0,
            };
            gpu.dispatch(
                batch,
                &self.kernel,
                [word(last - first + 1)?, 1, 1],
                &params,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_partition_splits_only_where_the_frame_edge_forces_it() {
        // 96x40: 12x5 cells. A square is coded whole only with more than half of it inside.
        let sizes = partition(5, 12, BlockSize::B64x64);
        assert_eq!(sizes[0], BlockSize::B64x64);
        // The second superblock holds four of its eight columns: it splits, and so does the
        // 32x32 below that holds one of its four rows.
        assert_eq!(sizes[8], BlockSize::B32x32);
        assert_eq!(sizes[4 * 12 + 8], BlockSize::B8x8);
        // Five of eight columns inside is enough.
        assert_eq!(partition(5, 13, BlockSize::B64x64)[8], BlockSize::B64x64);
        let sizes = partition(5, 13, BlockSize::B16x16);
        assert!(sizes[..12].iter().all(|&s| s == BlockSize::B16x16));
        assert_eq!(sizes[12], BlockSize::B8x8);
    }

    #[test]
    fn cells_round_trip() {
        let cell = BlockSize::B32x32 as u32 | 0x10 | (2 << 8) | (9 << 12);
        let info = block_info(cell).unwrap();
        assert_eq!(info.size, BlockSize::B32x32);
        assert!(info.skip);
        assert_eq!(
            info.prediction,
            Prediction::Intra {
                y: IntraMode::H,
                uv: IntraMode::Tm
            }
        );
        assert_eq!(block_info(5), None);
    }
}
