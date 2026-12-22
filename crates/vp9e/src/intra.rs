//! Intra coding of key frames on the GPU: a fixed partition policy, and the kernel that picks
//! each block's modes and codes it, one anti-diagonal of superblocks at a time.

use vp9e_core::block::BlockSize;
use vp9e_core::compressed::TxMode;
use vp9e_core::header::{Profile, Quantization, TileLayout};
use vp9e_core::quant::{Quantizer, quantizer};
use vp9e_gpu::{Error, Gpu, GpuBuffer};
use vp9e_kernels::{intra_sb, param_bytes};

use crate::frame::{Decisions, FrameOutput, scans};
use crate::inter::upload;
use crate::source::{GpuPicture, check_profile};

/// What one key frame is coded with.
#[derive(Debug)]
pub struct IntraFrameParams<'a, B> {
    /// The blocks: squares of 8x8 to 64x64 ([`Decisions::partition`]), whose modes the kernel
    /// decides.
    pub partition: &'a Decisions<B>,
    /// The largest transform. Each block uses the largest its size and this allow.
    pub tx_mode: TxMode,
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

pub(crate) fn word(value: usize) -> Result<u32, Error> {
    u32::try_from(value).map_err(|_| Error::OutOfBounds)
}

pub(crate) fn kernel_quantizer(q: Quantizer) -> intra_sb::Quantizer {
    intra_sb::Quantizer {
        dequant: q.dequant,
        round: q.round,
        quant: q.quant,
    }
}

/// The intra coding kernel, loaded, for frames of one bit depth, and the scans it reads, in device
/// memory.
#[derive(Debug)]
pub struct IntraCoder<K, B> {
    kernel: K,
    scans: B,
    profile: Profile,
}

impl<K, B: GpuBuffer> IntraCoder<K, B> {
    /// Loads the kernel for frames of `profile` and uploads its table, waiting for the upload.
    pub fn new<G: Gpu<Kernel = K, Buffer = B>>(gpu: &G, profile: Profile) -> Result<Self, Error> {
        let kernel = match profile {
            Profile::Zero => &intra_sb::KERNEL,
            Profile::Two => &intra_sb::KERNEL_10,
        };
        Ok(Self {
            kernel: gpu.load(kernel)?,
            scans: upload(gpu, &scans())?,
            profile,
        })
    }

    /// Records the coding of `source` as a key frame into `out`. Every motion vector of `out` is
    /// zero, as the next frame reads them.
    ///
    /// The host writes the frame's parameters into `out`'s staging memory now, so no earlier
    /// recording into the same `out` may still be in flight.
    pub fn record<G: Gpu<Kernel = K, Buffer = B>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        source: &GpuPicture<B>,
        out: &FrameOutput<B>,
        params: &IntraFrameParams<'_, B>,
    ) -> Result<(), Error> {
        let IntraFrameParams {
            partition,
            tx_mode,
            tiles,
            quantization,
        } = *params;
        check_profile(source, self.profile)?;
        check_profile(&out.recon, self.profile)?;
        let (width, height) = (source.width, source.height);
        if (out.recon.width, out.recon.height) != (width, height)
            || (partition.width, partition.height) != (width, height)
        {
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
            scans: self.scans.address(),
            stride_y: word(source.strides()[0])?,
            mi_rows: word(mi_rows)?,
            mi_cols: word(mi_cols)?,
            sb_cols: word(sb_cols)?,
            tile_cols_log2: u32::from(tiles.log2_cols),
            tx_mode: (tx_mode.largest() as u32).min(3),
            quant_y: kernel_quantizer(quantizer(&quantization, 0, self.profile)),
            quant_uv: kernel_quantizer(quantizer(&quantization, 1, self.profile)),
        };
        let frame_bytes = param_bytes(&frame);
        out.staging.write(0, frame_bytes)?;
        gpu.copy(batch, &out.staging, 0, &out.frame, 0, frame_bytes.len())?;
        let cells = partition.cells.size().min(out.grid.size());
        gpu.copy(batch, &partition.cells, 0, &out.grid, 0, cells)?;
        for plane in out
            .recon
            .planes
            .iter()
            .chain(&out.levels)
            .chain(&out.nonzero)
            .chain([&out.mvs])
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
}
