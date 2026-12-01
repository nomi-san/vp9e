//! Tile syntax (specification 6.4): a tile's superblocks in raster order, each superblock's
//! partition tree, and each block's mode info, bool-coded. Follows libvpx's `write_modes`,
//! `write_modes_sb` and `write_partition` (vp9/encoder/vp9_bitstream.c).
//!
//! Every context is read from the mode-info grid, which holds the decisions of each block in
//! every 8x8 cell the block covers:
//! - The block above is available from mi row 1 on, across tile rows; the block to the left from
//!   the tile's second mi column.
//! - A partition context bit comes from the width of the block above and the height of the block
//!   to the left. That is what libvpx's above and left partition arrays hold at that point: the
//!   above array is cleared once per frame, the left one at each superblock row of a tile, and
//!   each coded block overwrites the entries it covers.
//! - A transform block's token context counts the transform blocks above and to the left that
//!   have a nonzero level, read from the coefficient levels themselves. Skipped blocks and 4x4
//!   units past the frame's edge count as zero, which is what the specification's nonzero arrays
//!   and their masked reads give.

use core::ops::Range;

use crate::block::{BlockSize, Partition};
use crate::bool_coder::{BoolWriter, Prob};
use crate::compressed::TxMode;
use crate::frame::Levels;
use crate::header::{MAX_SEGMENTS, SegmentFeatures};
use crate::modes::{
    BlockInfo, INTRA_MODE_TREE, InterMode, IntraMode, PARTITION_TREE, Prediction, RefFrame,
    tx_type, write_tree,
};
use crate::probs::FrameContext;
use crate::tables::mode::{KF_PARTITION_PROBS, KF_UV_MODE_PROBS, KF_Y_MODE_PROBS};
use crate::tokens::{TokenContext, coef_probs, write_tokens};
use crate::{WriteError, check};

/// What every tile of a frame reads.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TileContext<'a> {
    /// The mode-info grid, `mi_rows` rows of `mi_cols` cells.
    pub(crate) grid: &'a [BlockInfo],
    pub(crate) mi_rows: usize,
    pub(crate) mi_cols: usize,
    pub(crate) key_frame: bool,
    pub(crate) probs: &'a FrameContext,
    /// Each segment's features, when segmentation is enabled.
    pub(crate) segments: Option<&'a [SegmentFeatures; MAX_SEGMENTS]>,
    pub(crate) tx_mode: TxMode,
    pub(crate) lossless: bool,
    /// The coefficient levels of each plane, when any block has residual.
    pub(crate) levels: Option<&'a [Levels<'a>; 3]>,
}

/// Writes the tile covering mi rows `rows` and mi columns `cols`.
pub(crate) fn write_tile(
    w: &mut BoolWriter<'_>,
    cx: &TileContext<'_>,
    rows: Range<usize>,
    cols: Range<usize>,
) -> Result<(), WriteError> {
    let mut tile = Tile {
        w,
        cx,
        col_start: cols.start,
    };
    for mi_row in rows.step_by(8) {
        for mi_col in cols.clone().step_by(8) {
            tile.write_partition(mi_row, mi_col, 3)?;
        }
    }
    Ok(())
}

/// `table[index]`, for an index bounded by the table's size.
fn entry<T>(table: &[T], index: usize) -> Result<&T, WriteError> {
    table
        .get(index)
        .ok_or(WriteError::Inconsistent("table index out of range"))
}

const EDGE: WriteError = WriteError::Inconsistent("a partition the frame edge does not allow");

struct Tile<'a, 'w> {
    w: &'a mut BoolWriter<'w>,
    cx: &'a TileContext<'a>,
    col_start: usize,
}

impl Tile<'_, '_> {
    fn cell(&self, mi_row: usize, mi_col: usize) -> Result<&BlockInfo, WriteError> {
        entry(self.cx.grid, mi_row * self.cx.mi_cols + mi_col)
    }

    fn above(&self, mi_row: usize, mi_col: usize) -> Result<Option<&BlockInfo>, WriteError> {
        if mi_row == 0 {
            return Ok(None);
        }
        self.cell(mi_row - 1, mi_col).map(Some)
    }

    fn left(&self, mi_row: usize, mi_col: usize) -> Result<Option<&BlockInfo>, WriteError> {
        if mi_col <= self.col_start {
            return Ok(None);
        }
        self.cell(mi_row, mi_col - 1).map(Some)
    }

    /// Codes the partition tree of the square at `level` (8x8 is 0, 64x64 is 3).
    fn write_partition(
        &mut self,
        mi_row: usize,
        mi_col: usize,
        level: u8,
    ) -> Result<(), WriteError> {
        if mi_row >= self.cx.mi_rows || mi_col >= self.cx.mi_cols {
            return Ok(());
        }
        let half = (1usize << level) >> 1;
        let partition = BlockSize::partition_to(level, self.cell(mi_row, mi_col)?.size);
        let has_rows = mi_row + half < self.cx.mi_rows;
        let has_cols = mi_col + half < self.cx.mi_cols;

        let above = self
            .above(mi_row, mi_col)?
            .map_or(0, |b| (b.size.partition_context().0 >> level) & 1);
        let left = self
            .left(mi_row, mi_col)?
            .map_or(0, |b| (b.size.partition_context().1 >> level) & 1);
        let ctx = usize::from(left * 2 + above) + usize::from(level) * 4;
        let probs: &[Prob; 3] = if self.cx.key_frame {
            entry(&KF_PARTITION_PROBS, ctx)?
        } else {
            entry(&self.cx.probs.partition, ctx)?
        };
        match (has_rows, has_cols) {
            (true, true) => write_tree(self.w, &PARTITION_TREE, probs, partition as u8),
            (false, true) => {
                check(
                    matches!(partition, Partition::Horz | Partition::Split),
                    EDGE,
                )?;
                self.w.write(partition == Partition::Split, probs[1]);
            }
            (true, false) => {
                check(
                    matches!(partition, Partition::Vert | Partition::Split),
                    EDGE,
                )?;
                self.w.write(partition == Partition::Split, probs[2]);
            }
            (false, false) => check(partition == Partition::Split, EDGE)?,
        }

        let part = BlockSize::part(level, partition);
        if level == 0 {
            // Every partition of an 8x8 is one block, with modes for its sub-blocks.
            return self.write_block(mi_row, mi_col, part);
        }
        match partition {
            Partition::None => self.write_block(mi_row, mi_col, part),
            Partition::Horz => {
                self.write_block(mi_row, mi_col, part)?;
                if has_rows {
                    self.write_block(mi_row + half, mi_col, part)?;
                }
                Ok(())
            }
            Partition::Vert => {
                self.write_block(mi_row, mi_col, part)?;
                if has_cols {
                    self.write_block(mi_row, mi_col + half, part)?;
                }
                Ok(())
            }
            Partition::Split => {
                for (row, col) in [
                    (mi_row, mi_col),
                    (mi_row, mi_col + half),
                    (mi_row + half, mi_col),
                    (mi_row + half, mi_col + half),
                ] {
                    self.write_partition(row, col, level - 1)?;
                }
                Ok(())
            }
        }
    }

    /// Codes the mode info of the block at `(mi_row, mi_col)`, which the partition tree says is
    /// of size `size`.
    fn write_block(
        &mut self,
        mi_row: usize,
        mi_col: usize,
        size: BlockSize,
    ) -> Result<(), WriteError> {
        let block = *self.cell(mi_row, mi_col)?;
        check(
            block.size == size,
            WriteError::Inconsistent("a block differs from its partition"),
        )?;
        check(
            size >= BlockSize::B8x8,
            WriteError::Unsupported("blocks smaller than 8x8"),
        )?;
        let features = match self.cx.segments {
            Some(segments) => *entry(segments, usize::from(block.segment_id))?,
            None => {
                check(
                    block.segment_id == 0,
                    WriteError::Inconsistent("a segment id without segmentation"),
                )?;
                SegmentFeatures::default()
            }
        };
        if self.cx.key_frame {
            self.write_intra_frame_block(mi_row, mi_col, &block, &features)
        } else {
            write_inter_frame_block(&block, &features)
        }
    }

    /// A block of a key frame (libvpx's `write_mb_modes_kf`): segment id, skip, transform size,
    /// then the luma and chroma modes.
    fn write_intra_frame_block(
        &mut self,
        mi_row: usize,
        mi_col: usize,
        block: &BlockInfo,
        features: &SegmentFeatures,
    ) -> Result<(), WriteError> {
        let Prediction::Intra { y, uv } = block.prediction else {
            return Err(WriteError::Inconsistent("inter prediction in a key frame"));
        };
        // Without a map update, the decoder gives every block of a key frame segment 0.
        check(
            block.segment_id == 0,
            WriteError::Inconsistent("a key frame's segment ids are not coded"),
        )?;
        let above = self.above(mi_row, mi_col)?.copied();
        let left = self.left(mi_row, mi_col)?.copied();
        if features.skip {
            check(
                block.skip,
                WriteError::Inconsistent("residual in a skip segment"),
            )?;
        } else {
            let ctx = usize::from(above.is_some_and(|b| b.skip))
                + usize::from(left.is_some_and(|b| b.skip));
            self.w.write(block.skip, *entry(&self.cx.probs.skip, ctx)?);
        }
        let above_mode = above.map_or(IntraMode::Dc, |b| b.context_mode());
        let left_mode = left.map_or(IntraMode::Dc, |b| b.context_mode());
        let y_probs = entry(
            entry(&KF_Y_MODE_PROBS, above_mode as usize)?,
            left_mode as usize,
        )?;
        write_tree(self.w, &INTRA_MODE_TREE, y_probs, y as u8);
        let uv_probs = entry(&KF_UV_MODE_PROBS, y as usize)?;
        write_tree(self.w, &INTRA_MODE_TREE, uv_probs, uv as u8);
        if !block.skip {
            self.write_residual(mi_row, mi_col, block)?;
        }
        Ok(())
    }

    /// The tokens of every transform block of the block that starts inside the frame, plane by
    /// plane, raster order within each (the specification's `residual`).
    fn write_residual(
        &mut self,
        mi_row: usize,
        mi_col: usize,
        block: &BlockInfo,
    ) -> Result<(), WriteError> {
        let levels = self.cx.levels.ok_or(WriteError::Inconsistent(
            "residual without coefficient levels",
        ))?;
        let luma_tx = self.cx.tx_mode.tx_size(block.size);
        let (width, height) = block.size.dimensions();
        let inter = matches!(block.prediction, Prediction::Inter { .. });
        for (plane, plane_levels) in levels.iter().enumerate() {
            let ss = usize::from(plane > 0);
            let size = if plane == 0 {
                luma_tx
            } else {
                block.size.uv_tx_size(luma_tx)
            };
            let n = size.width();
            let step = n / 4;
            let (w4, h4) = ((width as usize >> ss) / 4, (height as usize >> ss) / 4);
            let (base_x4, base_y4) = ((mi_col * 2) >> ss, (mi_row * 2) >> ss);
            let (max_x4, max_y4) = ((self.cx.mi_cols * 2) >> ss, (self.cx.mi_rows * 2) >> ss);
            let cx = TokenContext {
                size,
                tx_type: tx_type(plane, size, self.cx.lossless, block.prediction),
                probs: coef_probs(&self.cx.probs.coef, size, ss, inter)?,
                ctx: 0,
            };
            for y in (0..h4).step_by(step) {
                for x in (0..w4).step_by(step) {
                    let (x4, y4) = (base_x4 + x, base_y4 + y);
                    if x4 >= max_x4 || y4 >= max_y4 {
                        continue;
                    }
                    let mut tx_levels = [0i32; 32 * 32];
                    for (r, row) in tx_levels.chunks_exact_mut(n).take(n).enumerate() {
                        let start = (y4 * 4 + r) * plane_levels.stride + x4 * 4;
                        row.copy_from_slice(
                            plane_levels
                                .levels
                                .get(start..start + n)
                                .ok_or(WriteError::Inconsistent("coefficient levels too small"))?,
                        );
                    }
                    let cx = TokenContext {
                        ctx: self.nonzero_context(plane, x4, y4, step)?,
                        ..cx
                    };
                    let tx_levels = tx_levels
                        .get(..n * n)
                        .ok_or(WriteError::Inconsistent("transform size"))?;
                    write_tokens(self.w, &cx, tx_levels)?;
                }
            }
        }
        Ok(())
    }

    /// The token context of the transform block at 4x4 unit `(x4, y4)` of `plane`, `step` units
    /// wide: whether the transform blocks above and to the left have nonzero levels. Units past
    /// the frame's edge count as zero, as the specification's masked reads do.
    fn nonzero_context(
        &self,
        plane: usize,
        x4: usize,
        y4: usize,
        step: usize,
    ) -> Result<usize, WriteError> {
        let ss = usize::from(plane > 0);
        let (max_x4, max_y4) = ((self.cx.mi_cols * 2) >> ss, (self.cx.mi_rows * 2) >> ss);
        let tile_start4 = (self.col_start * 2) >> ss;
        let (mut above, mut left) = (false, false);
        for i in 0..step {
            if y4 > 0 && x4 + i < max_x4 {
                above |= self.nonzero(plane, x4 + i, y4 - 1)?;
            }
            if x4 > tile_start4 && y4 + i < max_y4 {
                left |= self.nonzero(plane, x4 - 1, y4 + i)?;
            }
        }
        Ok(usize::from(above) + usize::from(left))
    }

    /// Whether the transform block covering 4x4 unit `(x4, y4)` of `plane` has a nonzero level.
    /// Blocks are aligned to their own size and transform blocks to theirs within the block,
    /// which locates it from the unit alone.
    fn nonzero(&self, plane: usize, x4: usize, y4: usize) -> Result<bool, WriteError> {
        let ss = usize::from(plane > 0);
        let (mi_row, mi_col) = (y4 >> (1 - ss), x4 >> (1 - ss));
        let block = self.cell(mi_row, mi_col)?;
        let Some(levels) = self.cx.levels.filter(|_| !block.skip) else {
            return Ok(false);
        };
        let (bw, bh) = block.size.mi_dimensions();
        let (row0, col0) = (mi_row - mi_row % bh as usize, mi_col - mi_col % bw as usize);
        let luma_tx = self.cx.tx_mode.tx_size(block.size);
        let size = if plane == 0 {
            luma_tx
        } else {
            block.size.uv_tx_size(luma_tx)
        };
        let (n, step) = (size.width(), size.width() / 4);
        let (ox, oy) = ((col0 * 2) >> ss, (row0 * 2) >> ss);
        let (tx, ty) = (x4 - (x4 - ox) % step, y4 - (y4 - oy) % step);
        let plane_levels = entry(levels, plane)?;
        for r in 0..n {
            let start = (ty * 4 + r) * plane_levels.stride + tx * 4;
            let row = plane_levels
                .levels
                .get(start..start + n)
                .ok_or(WriteError::Inconsistent("coefficient levels too small"))?;
            if row.iter().any(|&l| l != 0) {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

/// A block of an inter frame. Only blocks whose segment implies every syntax element are
/// supported yet: a skip segment with a reference, which predicts with ZEROMV and codes nothing.
fn write_inter_frame_block(
    block: &BlockInfo,
    features: &SegmentFeatures,
) -> Result<(), WriteError> {
    let reference = match features.ref_frame {
        Some(1) => RefFrame::Last,
        Some(2) => RefFrame::Golden,
        Some(3) => RefFrame::AltRef,
        _ => return Err(WriteError::Unsupported("coded inter-frame block syntax")),
    };
    check(
        features.skip,
        WriteError::Unsupported("coded inter-frame block syntax"),
    )?;
    check(
        block.skip
            && block.prediction
                == (Prediction::Inter {
                    reference,
                    mode: InterMode::Zero,
                }),
        WriteError::Inconsistent("a block differs from what its segment implies"),
    )
}
