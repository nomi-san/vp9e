//! Motion vector prediction (specification 6.5): the candidates a block's NEARESTMV, NEARMV and
//! NEWMV modes refer to, and the context its inter mode is coded with. The decoder derives them
//! from the blocks around the block and from the previous frame, so the encoder derives them the
//! same way. Follows libvpx's `find_mv_refs_idx` and `vp9_find_best_ref_mvs`
//! (vp9/common/vp9_mvref_common.c and vp9_mvref_common.h).
//!
//! Blocks of 8x8 and larger only, each with a single reference: what the mode-info grid holds.

use core::ops::Range;

use crate::block::BlockSize;
use crate::modes::{BlockInfo, Mv, RefFrame};
use crate::tables::mvref::{COUNTER_TO_CONTEXT, MODE_2_COUNTER, MV_REF_BLOCKS};

/// `MV_BORDER`: how far past the frame's edge, in eighths of a sample, a candidate may point.
const MV_BORDER: i32 = 128;
/// `(BORDERINPIXELS - INTERP_EXTEND) << 3`: the same for the vectors the modes take.
const MODE_BORDER: i32 = (160 - 4) << 3;
/// `COMPANDED_MVREF_THRESH`: vectors this many samples long or longer have no eighth-sample bit.
const COMPANDED_MVREF_THRESH: i32 = 8;

/// What motion vector prediction reads.
#[derive(Debug, Clone)]
pub struct MvRefContext<'a> {
    /// The frame's mode-info grid. Only cells of blocks coded before the current one are read:
    /// the candidate positions all lie above or to the left of it.
    pub grid: &'a [BlockInfo],
    /// The previous frame's grid, when the specification's `UsePrevFrameMvs` holds: the previous
    /// frame had this frame's size and was shown, and this frame is an inter frame without error
    /// resilience.
    pub prev: Option<&'a [BlockInfo]>,
    pub mi_rows: usize,
    pub mi_cols: usize,
    /// The mi columns of the block's tile: candidates are not looked for across its sides.
    pub tile_cols: Range<usize>,
    /// `ref_frame_sign_bias`, indexed by reference.
    pub sign_bias: [bool; 4],
    pub allow_high_precision_mv: bool,
}

/// What an inter block can predict with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MvRefs {
    /// NEARESTMV's vector, which a NEWMV vector is also coded relative to.
    pub nearest: Mv,
    /// NEARMV's vector.
    pub near: Mv,
    /// The context of the block's inter mode.
    pub mode_context: usize,
    /// Whether a NEWMV vector's difference codes eighth-sample bits: high precision is allowed
    /// and `nearest` is short. When it does not, the difference must be even.
    pub use_hp: bool,
}

type Wide = (i32, i32);

/// The candidate list being built: up to two distinct vectors, zero where none was found.
#[derive(Debug, Default)]
struct List {
    first: Option<Wide>,
    second: Option<Wide>,
}

impl List {
    /// `add_mv_ref_list`: a vector equal to the first is not added again.
    fn add(&mut self, mv: Wide) {
        match self.first {
            None => self.first = Some(mv),
            Some(first) if self.second.is_none() && mv != first => self.second = Some(mv),
            Some(_) => {}
        }
    }
}

fn wide(mv: Mv) -> Wide {
    (i32::from(mv.row), i32::from(mv.col))
}

fn narrow(value: i32) -> i16 {
    i16::try_from(value).unwrap_or(if value < 0 { i16::MIN } else { i16::MAX })
}

fn to_i32(value: usize) -> i32 {
    i32::try_from(value).unwrap_or(i32::MAX)
}

/// `use_mv_hp`: both components shorter than `COMPANDED_MVREF_THRESH` samples.
fn short((row, col): Wide) -> bool {
    (row.abs() >> 3) < COMPANDED_MVREF_THRESH && (col.abs() >> 3) < COMPANDED_MVREF_THRESH
}

impl MvRefContext<'_> {
    /// The block at `delta` (rows, columns) from `(mi_row, mi_col)`, if it lies in the frame's
    /// rows and the tile's columns (`is_inside`).
    fn candidate(&self, mi_row: usize, mi_col: usize, [dr, dc]: [i8; 2]) -> Option<&BlockInfo> {
        let row = mi_row.checked_add_signed(isize::from(dr))?;
        let col = mi_col.checked_add_signed(isize::from(dc))?;
        if row >= self.mi_rows || !self.tile_cols.contains(&col) {
            return None;
        }
        self.grid.get(row * self.mi_cols + col)
    }

    fn sign(&self, reference: RefFrame) -> bool {
        self.sign_bias
            .get(reference as usize)
            .copied()
            .unwrap_or(false)
    }

    /// `if_diff_ref_frame_add_mv`: a candidate predicting from another reference, its vector
    /// negated where the two references' sign biases differ.
    fn add_different(&self, list: &mut List, candidate: &BlockInfo, reference: RefFrame) {
        let theirs = candidate.reference();
        if theirs == RefFrame::Intra || theirs == reference {
            return;
        }
        let (row, col) = wide(candidate.mv());
        if self.sign(theirs) == self.sign(reference) {
            list.add((row, col));
        } else {
            list.add((-row, -col));
        }
    }

    /// `clamp_mv_row` and `clamp_mv_col`: keeps a vector within `border` of the frame's edges
    /// around the block.
    fn clamp(
        &self,
        (row, col): Wide,
        mi_row: usize,
        mi_col: usize,
        size: BlockSize,
        border: i32,
    ) -> Wide {
        let (bw, bh) = size.mi_dimensions();
        let edge = |mi: usize, count: usize, extent: u32| {
            let to_start = -to_i32(mi) * 64;
            let to_end = (to_i32(count) - to_i32(mi) - i32::try_from(extent).unwrap_or(8)) * 64;
            (to_start - border, to_end + border)
        };
        let (top, bottom) = edge(mi_row, self.mi_rows, bh);
        let (left, right) = edge(mi_col, self.mi_cols, bw);
        (row.clamp(top, bottom), col.clamp(left, right))
    }
}

/// `find_mv_refs` and `find_best_ref_mvs` for the block of `size` at `(mi_row, mi_col)`
/// predicting from `reference`.
pub fn find_mv_refs(
    cx: &MvRefContext<'_>,
    mi_row: usize,
    mi_col: usize,
    size: BlockSize,
    reference: RefFrame,
) -> MvRefs {
    // One table entry per block size.
    let search = MV_REF_BLOCKS
        .get(size as usize)
        .copied()
        .unwrap_or_default();
    let mut list = List::default();
    let mut different_ref_found = false;
    let mut context_counter = 0usize;
    for (i, &delta) in search.iter().enumerate() {
        if let Some(candidate) = cx.candidate(mi_row, mi_col, delta) {
            different_ref_found = true;
            // The nearest two positions also give the inter mode's context.
            if i < 2 {
                let weight = MODE_2_COUNTER.get(candidate.y_mode()).copied();
                context_counter += usize::from(weight.unwrap_or(0));
            }
            if candidate.reference() == reference {
                list.add(wide(candidate.mv()));
            }
        }
    }
    let previous = cx
        .prev
        .and_then(|prev| prev.get(mi_row * cx.mi_cols + mi_col));
    if let Some(candidate) = previous
        && candidate.reference() == reference
    {
        list.add(wide(candidate.mv()));
    }
    if different_ref_found {
        for &delta in &search {
            if let Some(candidate) = cx.candidate(mi_row, mi_col, delta) {
                cx.add_different(&mut list, candidate, reference);
            }
        }
    }
    if let Some(candidate) = previous {
        cx.add_different(&mut list, candidate, reference);
    }
    // The weights of two blocks never sum to more than 18.
    let mode_context = COUNTER_TO_CONTEXT.get(context_counter).copied();

    // find_best_ref_mvs: clamped near the frame, without the eighth-sample bit where the frame
    // or the vector's length rules it out, then clamped again.
    let best = [list.first, list.second].map(|mv| {
        let mv = mv.unwrap_or((0, 0));
        let (mut row, mut col) = cx.clamp(mv, mi_row, mi_col, size, MV_BORDER);
        if !cx.allow_high_precision_mv || !short((row, col)) {
            row -= row.signum() * (row & 1);
            col -= col.signum() * (col & 1);
        }
        let (row, col) = cx.clamp((row, col), mi_row, mi_col, size, MODE_BORDER);
        Mv {
            row: narrow(row),
            col: narrow(col),
        }
    });
    let [nearest, near] = best;
    MvRefs {
        nearest,
        near,
        mode_context: usize::from(mode_context.unwrap_or(0)),
        use_hp: cx.allow_high_precision_mv && short(wide(nearest)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::TxSize;
    use crate::modes::{InterMode, IntraMode, Prediction};
    use std::vec;

    fn inter(mode: InterMode, row: i16, col: i16) -> BlockInfo {
        BlockInfo {
            size: BlockSize::B16x16,
            skip: false,
            segment_id: 0,
            prediction: Prediction::Inter {
                reference: RefFrame::Last,
                mode,
                mv: Mv { row, col },
            },
            tx_size: TxSize::Tx16x16,
        }
    }

    fn intra() -> BlockInfo {
        BlockInfo {
            size: BlockSize::B16x16,
            skip: false,
            segment_id: 0,
            prediction: Prediction::Intra {
                y: IntraMode::Dc,
                uv: IntraMode::Dc,
            },
            tx_size: TxSize::Tx16x16,
        }
    }

    fn context<'a>(grid: &'a [BlockInfo], prev: Option<&'a [BlockInfo]>) -> MvRefContext<'a> {
        MvRefContext {
            grid,
            prev,
            mi_rows: 4,
            mi_cols: 4,
            tile_cols: 0..4,
            sign_bias: [false; 4],
            allow_high_precision_mv: true,
        }
    }

    #[test]
    fn the_nearest_neighbors_come_first_and_set_the_context() {
        // A 16x16 at (2, 2): above (1, 2) is NEWMV, left (2, 1) ZEROMV.
        let mut grid = vec![intra(); 16];
        grid[4 + 2] = inter(InterMode::New, 12, -7);
        grid[2 * 4 + 1] = inter(InterMode::Zero, 0, 0);
        let refs = find_mv_refs(
            &context(&grid, None),
            2,
            2,
            BlockSize::B16x16,
            RefFrame::Last,
        );
        assert_eq!(refs.nearest, Mv { row: 12, col: -7 });
        assert_eq!(refs.near, Mv::ZERO);
        // NEWMV weighs 1 and ZEROMV 3: NEW_PLUS_NON_INTRA.
        assert_eq!(refs.mode_context, 3);
        assert!(refs.use_hp);

        // Without high precision the eighth-sample bit goes, toward zero.
        let mut cx = context(&grid, None);
        cx.allow_high_precision_mv = false;
        let refs = find_mv_refs(&cx, 2, 2, BlockSize::B16x16, RefFrame::Last);
        assert_eq!(refs.nearest, Mv { row: 12, col: -6 });
        assert!(!refs.use_hp);
    }

    #[test]
    fn without_neighbors_the_previous_frame_and_zero_remain() {
        let grid = vec![intra(); 16];
        let mut prev = vec![intra(); 16];
        prev[0] = inter(InterMode::New, -40, 24);
        let refs = find_mv_refs(
            &context(&grid, Some(&prev)),
            0,
            0,
            BlockSize::B16x16,
            RefFrame::Last,
        );
        assert_eq!(refs.nearest, Mv { row: -40, col: 24 });
        assert_eq!(refs.near, Mv::ZERO);
        // No candidate is inside: the counter stays at zero, BOTH_PREDICTED.
        assert_eq!(refs.mode_context, 2);
        let refs = find_mv_refs(
            &context(&grid, None),
            0,
            0,
            BlockSize::B16x16,
            RefFrame::Last,
        );
        assert_eq!((refs.nearest, refs.near), (Mv::ZERO, Mv::ZERO));
    }

    #[test]
    fn candidates_are_clamped_near_the_frame() {
        // The block above an 8x8 at column 0 points 100 samples left: clamped to the block's
        // distance from the edge plus MV_BORDER, before the mode's own clamp.
        let mut grid = vec![intra(); 16];
        grid[0] = inter(InterMode::New, 0, -800);
        let refs = find_mv_refs(&context(&grid, None), 1, 0, BlockSize::B8x8, RefFrame::Last);
        assert_eq!(refs.nearest, Mv { row: 0, col: -128 });
    }
}
