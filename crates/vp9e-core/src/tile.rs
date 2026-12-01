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

use core::ops::Range;

use crate::block::{BlockSize, Partition};
use crate::bool_coder::{BoolWriter, Prob};
use crate::header::{MAX_SEGMENTS, SegmentFeatures};
use crate::modes::{
    BlockInfo, INTRA_MODE_TREE, InterMode, IntraMode, PARTITION_TREE, Prediction, RefFrame,
    write_tree,
};
use crate::probs::FrameContext;
use crate::tables::mode::{KF_PARTITION_PROBS, KF_UV_MODE_PROBS, KF_Y_MODE_PROBS};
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
            check(block.skip, WriteError::Unsupported("residual"))?;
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
        Ok(())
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
