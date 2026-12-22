//! Tile syntax (specification 6.4): a tile's superblocks in raster order, each superblock's
//! partition tree, and each block's mode info, bool-coded. Follows libvpx's `write_modes`,
//! `write_modes_sb`, `write_partition`, `write_mb_modes_kf`, `pack_inter_mode_mvs` and
//! `write_ref_frames` (vp9/encoder/vp9_bitstream.c), with the contexts of
//! vp9/common/vp9_pred_common.h and vp9_pred_common.c.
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
//! - In inter frames, the skip, intra-or-inter, transform size and reference contexts come from
//!   the blocks above and to the left, and the motion vector candidates and the inter mode's
//!   context from motion vector prediction ([`crate::mvref`]) over the grid and the previous
//!   frame's grid.

use core::ops::Range;

use crate::block::{BlockSize, Partition};
use crate::compressed::TxMode;
use crate::frame::Levels;
use crate::header::{MAX_SEGMENTS, Profile, SegmentFeatures, SegmentMapUpdate};
use crate::modes::{
    BlockInfo, INTER_MODE_TREE, INTRA_MODE_TREE, InterMode, IntraMode, Mv, PARTITION_TREE,
    Prediction, RefFrame, SEGMENT_TREE, tx_type, write_tree, write_tree_at,
};
use crate::mv::write_mv;
use crate::mvref::{MvRefContext, find_mv_refs};
use crate::probs::{FrameContext, slot};
use crate::sink::Sink;
use crate::tables::mode::{KF_PARTITION_PROBS, KF_UV_MODE_PROBS, KF_Y_MODE_PROBS};
use crate::tokens::{TokenContext, write_tokens};
use crate::{WriteError, check};

/// What every tile of a frame reads.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TileContext<'a> {
    pub(crate) profile: Profile,
    /// The mode-info grid, `mi_rows` rows of `mi_cols` cells.
    pub(crate) grid: &'a [BlockInfo],
    pub(crate) mi_rows: usize,
    pub(crate) mi_cols: usize,
    pub(crate) key_frame: bool,
    /// The context the frame codes with, for the probabilities no header updates (inter frames'
    /// chroma modes); the rest come through the sink, by slot.
    pub(crate) probs: &'a FrameContext,
    /// Each segment's features, when segmentation is enabled.
    pub(crate) segments: Option<&'a [SegmentFeatures; MAX_SEGMENTS]>,
    /// How the blocks' segment ids are coded, when segmentation is enabled.
    pub(crate) segment_map: Option<SegmentMap<'a>>,
    pub(crate) tx_mode: TxMode,
    pub(crate) lossless: bool,
    /// The coefficient levels of each plane, when any block has residual.
    pub(crate) levels: Option<&'a [Levels<'a>; 3]>,
    /// The previous frame's grid, for motion vector prediction (see [`MvRefContext::prev`]).
    pub(crate) prev: Option<&'a [BlockInfo]>,
    /// `ref_frame_sign_bias`, indexed by reference.
    pub(crate) sign_bias: [bool; 4],
    pub(crate) allow_high_precision_mv: bool,
}

/// How a frame codes its blocks' segment ids (the specification's `intra_segment_id` and
/// `inter_segment_id`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct SegmentMap<'a> {
    /// The frame's map update; without one, key frames' ids are 0 and inter frames' are
    /// predicted.
    pub(crate) update: Option<SegmentMapUpdate>,
    /// The decoder's map from before the frame (the specification's `PrevSegmentIds`), one id
    /// per mode-info cell, from which inter frames predict; empty for key frames.
    pub(crate) prev: &'a [u8],
}

/// Writes the tile covering mi rows `rows` and mi columns `cols` into `w`, and each of its
/// superblocks' bits ([`Sink::position`]) into `bits`, raster order over the frame, where it has
/// room.
pub(crate) fn write_tile(
    w: &mut impl Sink,
    cx: &TileContext<'_>,
    rows: Range<usize>,
    cols: Range<usize>,
    bits: &mut [u32],
) -> Result<(), WriteError> {
    let sb_cols = cx.mi_cols.div_ceil(8);
    let mut tile = Tile {
        w,
        cx,
        col_start: cols.start,
        col_end: cols.end,
    };
    for mi_row in rows.step_by(8) {
        for mi_col in cols.clone().step_by(8) {
            let start = tile.w.position();
            tile.write_partition(mi_row, mi_col, 3)?;
            if let Some(slot) = bits.get_mut(mi_row / 8 * sb_cols + mi_col / 8) {
                *slot = u32::try_from(tile.w.position() - start).unwrap_or(u32::MAX);
            }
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

struct Tile<'a, S> {
    w: &'a mut S,
    cx: &'a TileContext<'a>,
    col_start: usize,
    col_end: usize,
}

impl<S: Sink> Tile<'_, S> {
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
        // Key frames code partitions with fixed probabilities, inter frames with the frame's.
        let fixed = if self.cx.key_frame {
            Some(entry(&KF_PARTITION_PROBS, ctx)?)
        } else {
            None
        };
        let first = slot::PARTITION + 3 * ctx;
        let code_node = |w: &mut S, node: usize, bit: bool| match fixed {
            Some(probs) => w.fixed(bit, probs.get(node).copied().unwrap_or(128)),
            None => w.slot(bit, first + node),
        };
        match (has_rows, has_cols) {
            (true, true) => match fixed {
                Some(probs) => write_tree(self.w, &PARTITION_TREE, probs, partition as u8),
                None => write_tree_at(self.w, &PARTITION_TREE, first, partition as u8),
            },
            (false, true) => {
                check(
                    matches!(partition, Partition::Horz | Partition::Split),
                    EDGE,
                )?;
                code_node(self.w, 1, partition == Partition::Split);
            }
            (true, false) => {
                check(
                    matches!(partition, Partition::Vert | Partition::Split),
                    EDGE,
                )?;
                code_node(self.w, 2, partition == Partition::Split);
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
        let tx_mode = self.cx.tx_mode;
        check(
            if codes_tx_size(tx_mode, &block) {
                block.tx_size <= size.max_tx_size()
            } else {
                block.tx_size == tx_mode.tx_size(size)
            },
            WriteError::Inconsistent("a transform size the frame's mode does not allow"),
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
        self.write_segment_id(mi_row, mi_col, &block)?;
        if self.cx.key_frame {
            self.write_intra_frame_block(mi_row, mi_col, &block, &features)
        } else {
            self.write_inter_frame_block(mi_row, mi_col, &block, &features)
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
            self.w.slot(block.skip, slot::SKIP + ctx);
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

    /// The block's segment id: on key frames, coded when the map is updated and otherwise 0; on
    /// inter frames, predicted from the decoder's previous map, coded against the prediction
    /// with temporal updates, and coded outright with plain ones (libvpx's `write_segment_id`
    /// and the `seg_id_predicted` flag). The flag is set exactly when the prediction holds.
    fn write_segment_id(
        &mut self,
        mi_row: usize,
        mi_col: usize,
        block: &BlockInfo,
    ) -> Result<(), WriteError> {
        let Some(map) = self.cx.segment_map else {
            return Ok(());
        };
        let id = block.segment_id;
        if self.cx.key_frame {
            return match map.update {
                Some(update) => {
                    write_tree(self.w, &SEGMENT_TREE, &update.tree_probs, id);
                    Ok(())
                }
                None => check(
                    id == 0,
                    WriteError::Inconsistent("a key frame's segment ids are not coded"),
                ),
            };
        }
        let predicted = self.predicted_segment(mi_row, mi_col, block.size)?;
        match map.update {
            None => check(
                id == predicted,
                WriteError::Inconsistent("a segment id the previous map does not predict"),
            ),
            Some(update) => {
                if let Some(pred_probs) = update.temporal {
                    let above = match mi_row {
                        0 => false,
                        _ => self.segment_predicted(mi_row - 1, mi_col)?,
                    };
                    let left =
                        mi_col > self.col_start && self.segment_predicted(mi_row, mi_col - 1)?;
                    let ctx = usize::from(above) + usize::from(left);
                    self.w.fixed(id == predicted, *entry(&pred_probs, ctx)?);
                    if id == predicted {
                        return Ok(());
                    }
                }
                write_tree(self.w, &SEGMENT_TREE, &update.tree_probs, id);
                Ok(())
            }
        }
    }

    /// The segment id the decoder's previous map predicts for the block of `size` at
    /// `(mi_row, mi_col)`: the smallest over the cells it covers inside the frame
    /// (`get_segment_id`).
    fn predicted_segment(
        &self,
        mi_row: usize,
        mi_col: usize,
        size: BlockSize,
    ) -> Result<u8, WriteError> {
        let prev = self.cx.segment_map.map_or(&[][..], |m| m.prev);
        let (w, h) = size.mi_dimensions();
        let rows = mi_row..(mi_row + h as usize).min(self.cx.mi_rows);
        let mut predicted = 7;
        for r in rows {
            for c in mi_col..(mi_col + w as usize).min(self.cx.mi_cols) {
                predicted = predicted.min(*entry(prev, r * self.cx.mi_cols + c)?);
            }
        }
        Ok(predicted)
    }

    /// Whether the block covering cell `(mi_row, mi_col)`, coded before, took its predicted
    /// segment id: the specification's `AboveSegPredContext` and `LeftSegPredContext`, which
    /// that block set. Blocks are aligned to their own size.
    fn segment_predicted(&self, mi_row: usize, mi_col: usize) -> Result<bool, WriteError> {
        let block = *self.cell(mi_row, mi_col)?;
        let (w, h) = block.size.mi_dimensions();
        let (row, col) = (mi_row - mi_row % h as usize, mi_col - mi_col % w as usize);
        Ok(block.segment_id == self.predicted_segment(row, col, block.size)?)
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
        let luma_tx = block.tx_size;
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
                profile: self.cx.profile,
                size,
                tx_type: tx_type(plane, size, self.cx.lossless, block.prediction),
                plane_type: ss,
                inter,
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
        let luma_tx = block.tx_size;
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

/// Whether a block codes its transform size: under `Select`, unless it is a skipped inter block
/// (libvpx's `read_tx_size`'s `allow_select`).
fn codes_tx_size(tx_mode: TxMode, block: &BlockInfo) -> bool {
    tx_mode == TxMode::Select && !(block.skip && block.reference() != RefFrame::Intra)
}

/// `is_inter`'s context: how many of the neighbors there are intra.
fn is_inter_context(above: Option<&BlockInfo>, left: Option<&BlockInfo>) -> usize {
    let intra = |b: &BlockInfo| b.reference() == RefFrame::Intra;
    match (above, left) {
        (Some(a), Some(l)) if intra(a) && intra(l) => 3,
        (Some(a), Some(l)) => usize::from(intra(a) || intra(l)),
        (Some(b), None) | (None, Some(b)) => 2 * usize::from(intra(b)),
        (None, None) => 0,
    }
}

/// `single_ref_p1`'s context. The specification's derivation also weighs compound neighbors;
/// the grid holds single references only, which reduces it to this.
fn single_ref_p1_context(above: Option<&BlockInfo>, left: Option<&BlockInfo>) -> usize {
    let intra = |b: &BlockInfo| b.reference() == RefFrame::Intra;
    let last = |b: &BlockInfo| usize::from(b.reference() == RefFrame::Last);
    match (above, left) {
        (Some(a), Some(l)) => match (intra(a), intra(l)) {
            (true, true) => 2,
            (false, true) => 4 * last(a),
            (true, false) => 4 * last(l),
            (false, false) => 2 * last(a) + 2 * last(l),
        },
        (Some(b), None) | (None, Some(b)) if intra(b) => 2,
        (Some(b), None) | (None, Some(b)) => 4 * last(b),
        (None, None) => 2,
    }
}

impl<S: Sink> Tile<'_, S> {
    /// A block of an inter frame (libvpx's `pack_inter_mode_mvs`): skip, intra or inter, then
    /// either the intra modes or the reference, the inter mode and the motion vector, then the
    /// residual. Segment features imply what they fix and it is not coded. Single references,
    /// LAST only, and frame-level interpolation filters.
    fn write_inter_frame_block(
        &mut self,
        mi_row: usize,
        mi_col: usize,
        block: &BlockInfo,
        features: &SegmentFeatures,
    ) -> Result<(), WriteError> {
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
            self.w.slot(block.skip, slot::SKIP + ctx);
        }
        let implied_reference = match features.ref_frame {
            Some(reference) => {
                check(
                    block.reference() as u8 == reference,
                    WriteError::Inconsistent("a block differs from what its segment implies"),
                )?;
                true
            }
            None => {
                let ctx = is_inter_context(above.as_ref(), left.as_ref());
                let inter = block.reference() != RefFrame::Intra;
                self.w.slot(inter, slot::IS_INTER + ctx);
                false
            }
        };
        if codes_tx_size(self.cx.tx_mode, block) {
            self.write_tx_size(block, above.as_ref(), left.as_ref());
        }
        match block.prediction {
            Prediction::Intra { y, uv } => {
                let y_first = slot::Y_MODE + 9 * block.size.size_group();
                write_tree_at(self.w, &INTRA_MODE_TREE, y_first, y as u8);
                let uv_probs = entry(&self.cx.probs.uv_mode, y as usize)?;
                write_tree(self.w, &INTRA_MODE_TREE, uv_probs, uv as u8);
            }
            Prediction::Inter {
                reference,
                mode,
                mv,
            } => {
                if !implied_reference {
                    check(
                        reference == RefFrame::Last,
                        WriteError::Unsupported("references other than LAST"),
                    )?;
                    let ctx = single_ref_p1_context(above.as_ref(), left.as_ref());
                    self.w.slot(false, slot::SINGLE_REF + 2 * ctx);
                }
                self.write_motion(mi_row, mi_col, block, features, reference, mode, mv)?;
            }
        }
        if !block.skip {
            self.write_residual(mi_row, mi_col, block)?;
        }
        Ok(())
    }

    /// The block's transform size (libvpx's `write_selected_tx_size`): a tree up to the largest
    /// its size allows, whose probabilities that largest and a context select: whether the sizes
    /// of the blocks above and to the left add up to more than it (`get_tx_size_context`), a
    /// skipped one counting as the largest, a missing one as the other.
    fn write_tx_size(
        &mut self,
        block: &BlockInfo,
        above: Option<&BlockInfo>,
        left: Option<&BlockInfo>,
    ) {
        let largest = block.size.max_tx_size() as usize;
        let size = |b: &BlockInfo| if b.skip { largest } else { b.tx_size as usize };
        let (above, left) = match (above.map(size), left.map(size)) {
            (Some(a), Some(l)) => (a, l),
            (Some(a), None) => (a, a),
            (None, Some(l)) => (l, l),
            (None, None) => (largest, largest),
        };
        let ctx = usize::from(above + left > largest);
        let first = match largest {
            1 => slot::TX + ctx,
            2 => slot::TX_16X16 + 2 * ctx,
            _ => slot::TX_32X32 + 3 * ctx,
        };
        let tx = block.tx_size as usize;
        self.w.slot(tx > 0, first);
        if tx > 0 && largest > 1 {
            self.w.slot(tx > 1, first + 1);
            if tx > 1 && largest > 2 {
                self.w.slot(tx > 2, first + 2);
            }
        }
    }

    /// The inter mode and, for NEWMV, the motion vector. Other modes imply their vectors, which
    /// the block's must equal.
    #[expect(
        clippy::too_many_arguments,
        reason = "one block's decisions, spelled out"
    )]
    fn write_motion(
        &mut self,
        mi_row: usize,
        mi_col: usize,
        block: &BlockInfo,
        features: &SegmentFeatures,
        reference: RefFrame,
        mode: InterMode,
        mv: Mv,
    ) -> Result<(), WriteError> {
        let cx = MvRefContext {
            grid: self.cx.grid,
            prev: self.cx.prev,
            mi_rows: self.cx.mi_rows,
            mi_cols: self.cx.mi_cols,
            tile_cols: self.col_start..self.col_end,
            sign_bias: self.cx.sign_bias,
            allow_high_precision_mv: self.cx.allow_high_precision_mv,
        };
        let refs = find_mv_refs(&cx, mi_row, mi_col, block.size, reference);
        if features.skip {
            check(
                mode == InterMode::Zero,
                WriteError::Inconsistent("a skip segment implies ZEROMV"),
            )?;
        } else {
            check(
                refs.mode_context < 7,
                WriteError::Inconsistent("an inter mode context above 6"),
            )?;
            let first = slot::INTER_MODE + 3 * refs.mode_context;
            write_tree_at(self.w, &INTER_MODE_TREE, first, mode as u8);
        }
        let implied = match mode {
            InterMode::Nearest => refs.nearest,
            InterMode::Near => refs.near,
            InterMode::Zero => Mv::ZERO,
            InterMode::New => {
                let limit = (1 << 14) - 1;
                check(
                    i32::from(mv.row).abs() <= limit && i32::from(mv.col).abs() <= limit,
                    WriteError::OutOfRange("motion vector"),
                )?;
                let diff = |a: i16, b: i16| {
                    i16::try_from(i32::from(a) - i32::from(b))
                        .map_err(|_| WriteError::OutOfRange("motion vector difference"))
                };
                let diff = Mv {
                    row: diff(mv.row, refs.nearest.row)?,
                    col: diff(mv.col, refs.nearest.col)?,
                };
                return write_mv(self.w, diff, refs.use_hp);
            }
        };
        check(
            mv == implied,
            WriteError::Inconsistent("a motion vector differs from what its mode implies"),
        )
    }
}
