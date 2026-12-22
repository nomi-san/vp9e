//! A minimal CPU encoder for tests: it codes key frames and inter frames whose partitions and
//! modes the caller decided, and reconstructs them exactly as a decoder does.

use std::ops::Range;

use vp9e_core::block::{BlockSize, Partition, TxSize, TxType};
use vp9e_core::compressed::TxMode;
use vp9e_core::frame::tile_offset;
use vp9e_core::header::{
    InterParams, InterpFilter, MAX_SEGMENTS, Profile, Quantization, Segmentation,
};
use vp9e_core::modes::{BlockInfo, InterMode, Mv, Prediction, RefFrame, tx_type};
use vp9e_core::mvref::{MvRefContext, find_mv_refs};
use vp9e_core::rate::Change;
use vp9e_core::tokens::{scan, token_symbols};

use crate::fdct::forward_transform;
use crate::inter::predict_inter;
use crate::intra::{Edges, PlaneMut, predict};
use crate::quant;
use crate::sample::Sample;
use crate::transform::reconstruct;

/// A 4:2:0 picture. Its planes extend to the frame size rounded up to 64 luma samples, so that
/// every transform block that starts inside the frame fits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Picture<S = u8> {
    /// The visible size in luma samples.
    pub width: usize,
    pub height: usize,
    pub planes: [Vec<S>; 3],
    /// The allocated width of each plane, which is also its stride.
    pub strides: [usize; 3],
}

impl<S: Sample> Picture<S> {
    /// A picture of `width` by `height` with every sample set to `value`.
    pub fn new(width: usize, height: usize, value: S) -> Self {
        let (w, h) = (width.next_multiple_of(64), height.next_multiple_of(64));
        Self {
            width,
            height,
            planes: [
                std::vec![value; w * h],
                std::vec![value; w * h / 4],
                std::vec![value; w * h / 4],
            ],
            strides: [w, w / 2, w / 2],
        }
    }

    /// The visible size of plane `p`.
    pub fn plane_size(&self, p: usize) -> (usize, usize) {
        if p == 0 {
            (self.width, self.height)
        } else {
            (self.width.div_ceil(2), self.height.div_ceil(2))
        }
    }

    /// The visible samples of plane `p`, row after row.
    pub fn visible(&self, p: usize) -> Vec<S> {
        let (w, h) = self.plane_size(p);
        (0..h)
            .flat_map(|row| {
                let start = row * self.strides[p];
                self.planes[p][start..start + w].iter().copied()
            })
            .collect()
    }

    /// The visible samples of plane `p`, row after row, as decoders write them ([`Sample::bytes`]).
    pub fn bytes(&self, p: usize) -> Vec<u8> {
        self.visible(p).into_iter().flat_map(S::bytes).collect()
    }

    /// The MD5 of the visible samples' bytes, Y, U and V one plane after another: the checksum a
    /// decoded frame is compared by.
    pub fn md5(&self) -> [u8; 16] {
        let mut md5 = crate::md5::Md5::new();
        for p in 0..3 {
            md5.update(&self.bytes(p));
        }
        md5.finish()
    }

    /// Fills the samples outside the visible area by repeating the last visible column and row,
    /// as encoders do with a source picture.
    pub fn extend_edges(&mut self) {
        for p in 0..3 {
            let (w, h) = self.plane_size(p);
            let stride = self.strides[p];
            let rows = self.planes[p].len() / stride;
            let samples = &mut self.planes[p];
            for row in 0..h {
                let last = samples[row * stride + w - 1];
                samples[row * stride + w..(row + 1) * stride].fill(last);
            }
            for row in h..rows {
                samples.copy_within((h - 1) * stride..h * stride, row * stride);
            }
        }
    }
}

/// How each 64x64 superblock of `source` compares with the previous frame, in raster order:
/// unchanged where its visible samples in every plane are `prev`'s, a picture of the same size,
/// and then settled where the previous frame's `prev_grid` skipped all its blocks or its source
/// has been unchanged for `settle_frames` frames in a row. `ages` holds each superblock's count of
/// unchanged frames, up to `settle_frames`, and is updated.
pub fn superblock_changes<S: Sample>(
    source: &Picture<S>,
    prev: &Picture<S>,
    prev_grid: &[BlockInfo],
    ages: &mut [u32],
    settle_frames: u32,
) -> Vec<Change> {
    let sb_cols = source.width.div_ceil(64);
    let superblocks = sb_cols * source.height.div_ceil(64);
    let mut unchanged = vec![true; superblocks];
    let mut settled = vec![true; superblocks];
    let mi_cols = source.width.div_ceil(8);
    for (i, block) in prev_grid.iter().enumerate() {
        if !block.skip {
            settled[i / mi_cols / 8 * sb_cols + i % mi_cols / 8] = false;
        }
    }
    for p in 0..3 {
        let (w, h) = source.plane_size(p);
        // Samples of a superblock per row and column of the plane.
        let span = if p == 0 { 64 } else { 32 };
        let stride = source.strides[p];
        for y in 0..h {
            for x in 0..w {
                if source.planes[p][y * stride + x] != prev.planes[p][y * stride + x] {
                    unchanged[y / span * sb_cols + x / span] = false;
                }
            }
        }
    }
    unchanged
        .iter()
        .zip(&settled)
        .zip(ages)
        .map(|((&unchanged, &settled), age)| {
            *age = if unchanged {
                (*age + 1).min(settle_frames)
            } else {
                0
            };
            if !unchanged {
                Change::Changed
            } else if settled || *age >= settle_frames {
                Change::Settled
            } else {
                Change::Unsettled
            }
        })
        .collect()
}

/// Each 64x64 superblock's sum of absolute differences between its visible luma samples and
/// `prev`'s, a picture of the same size, in raster order, rounded up to the scale of 8-bit samples:
/// what change detection gives scene detection (D156).
pub fn superblock_sads<S: Sample>(source: &Picture<S>, prev: &Picture<S>) -> Vec<u32> {
    let sb_cols = source.width.div_ceil(64);
    let mut sads = vec![0u32; sb_cols * source.height.div_ceil(64)];
    let stride = source.strides[0];
    for y in 0..source.height {
        for x in 0..source.width {
            let (a, b) = (
                source.planes[0][y * stride + x],
                prev.planes[0][y * stride + x],
            );
            sads[y / 64 * sb_cols + x / 64] += a.value().abs_diff(b.value());
        }
    }
    let scale = 1 << (S::BIT_DEPTH - 8);
    sads.into_iter().map(|sad| sad.div_ceil(scale)).collect()
}

/// Each 64x64 superblock's summed squared error between `source` and `recon`, pictures of the
/// same size, over its visible samples, of luma and of each chroma plane, in raster order: what
/// refining it codes, as the GPU prices it (D163).
pub fn superblock_residual_sse<S: Sample>(
    source: &Picture<S>,
    recon: &Picture<S>,
) -> Vec<[u32; 3]> {
    let sb_cols = source.width.div_ceil(64);
    let mut sse = vec![[0u32; 3]; sb_cols * source.height.div_ceil(64)];
    for (p, span) in [(0, 64), (1, 32), (2, 32)] {
        let (w, h) = source.plane_size(p);
        let stride = source.strides[p];
        for y in 0..h {
            for x in 0..w {
                let at = y * stride + x;
                let d = source.planes[p][at]
                    .value()
                    .abs_diff(recon.planes[p][at].value());
                sse[y / span * sb_cols + x / span][p] += d * d;
            }
        }
    }
    sse
}

/// Merges `grid`'s 16x16 blocks where one of their search vectors predicts them about as well as
/// their own, as the GPU's decided P frames do. A quadrant of a superblock whose four blocks are
/// 16x16 blocks, and whose lower and right halves start inside the frame (the bitstream codes it
/// whole only there), is predicted as one 32x32 block with each of its blocks' vectors, without the
/// eighth-sample bit (dropped toward zero) and then rounded to the nearest whole sample (halves
/// up), each block's quarter of the luma sum of absolute differences counted ([`quarter_sads`]);
/// it becomes one 32x32 block when the vector whose sums total least (the earliest of equals)
/// totals no more than the blocks' sums at their own vectors plus `penalty32`. A superblock whose
/// four quadrants merged becomes one 64x64 block likewise: at the quadrants' vectors, every
/// quadrant's sum as one 32x32 block, the least total against the quadrants' own plus
/// `penalty64`. `vectors` holds the search's vectors for the frame's 16x16 blocks in raster order;
/// predictions are `last`'s with `filter`, compared with `source`.
#[expect(
    clippy::too_many_arguments,
    reason = "the frame, its pictures and the rule's terms"
)]
pub fn merge_blocks<S: Sample>(
    grid: &mut [BlockInfo],
    layout: &Layout,
    source: &Picture<S>,
    last: &Picture<S>,
    vectors: &[Mv],
    filter: InterpFilter,
    penalty32: u32,
    penalty64: u32,
) {
    let (mi_rows, mi_cols) = (layout.mi_rows, layout.mi_cols);
    let whole = |v: i16| ((v - v.signum() * (v & 1) + 4) >> 3) << 3;
    let searched = |r: usize, c: usize| {
        let mv = vectors[r / 2 * mi_cols.div_ceil(2) + c / 2];
        Mv {
            row: whole(mv.row),
            col: whole(mv.col),
        }
    };
    let mut scratch = last.clone();
    let mut quarters = |r: usize, c: usize, mv: Mv| {
        quarter_sads(source, last, &mut scratch, layout, r, c, mv, filter)
    };
    for r0 in (0..mi_rows).step_by(8) {
        for c0 in (0..mi_cols).step_by(8) {
            let quadrants = [(r0, c0), (r0, c0 + 4), (r0 + 4, c0), (r0 + 4, c0 + 4)];
            // Each merged quadrant's vector and sum.
            let mut merged: [Option<(Mv, u32)>; 4] = [None; 4];
            for (k, &(r, c)) in quadrants.iter().enumerate() {
                let blocks = [(r, c), (r, c + 2), (r + 2, c), (r + 2, c + 2)];
                if r + 2 >= mi_rows
                    || c + 2 >= mi_cols
                    || blocks
                        .iter()
                        .any(|&(rr, cc)| grid[rr * mi_cols + cc].size != BlockSize::B16x16)
                {
                    continue;
                }
                let (mut own, mut best) = (0, None::<(Mv, u32)>);
                for (i, &(vr, vc)) in blocks.iter().enumerate() {
                    let v = searched(vr, vc);
                    if blocks[..i].iter().any(|&(er, ec)| searched(er, ec) == v) {
                        continue;
                    }
                    let sums = quarters(r, c, v);
                    for (&(rr, cc), s) in blocks.iter().zip(sums) {
                        if searched(rr, cc) == v {
                            own += s;
                        }
                    }
                    let sum = sums.iter().sum();
                    if best.is_none_or(|(_, b)| sum < b) {
                        best = Some((v, sum));
                    }
                }
                merged[k] = best.filter(|&(_, sum)| sum <= own + penalty32);
            }
            let whole = if let [Some(a), Some(b), Some(c), Some(d)] = merged {
                let quadrant = [a, b, c, d];
                let own: u32 = quadrant.iter().map(|q| q.1).sum();
                let mut best = u32::MAX;
                for (m, &(w, _)) in quadrant.iter().enumerate() {
                    if quadrant[..m].iter().any(|q| q.0 == w) {
                        continue;
                    }
                    let mut sum = 0;
                    for (&(r, c), &(v, s)) in quadrants.iter().zip(&quadrant) {
                        sum += if v == w {
                            s
                        } else {
                            quarters(r, c, w).iter().sum()
                        };
                    }
                    best = best.min(sum);
                }
                best <= own + penalty64
            } else {
                false
            };
            for (&(r, c), merged) in quadrants.iter().zip(merged) {
                if merged.is_none() {
                    continue;
                }
                for rr in r..(r + 4).min(mi_rows) {
                    for cell in &mut grid[rr * mi_cols + c..rr * mi_cols + (c + 4).min(mi_cols)] {
                        cell.size = if whole {
                            BlockSize::B64x64
                        } else {
                            BlockSize::B32x32
                        };
                    }
                }
            }
        }
    }
}

/// The luma sums of absolute differences between `source` and the prediction from `last` with
/// `mv` of the 32x32 block at (mi_row, mi_col), as [`predict_inter`] predicts it into `scratch`,
/// over each of its 16x16 quarters in raster order, past the frame's edge too.
#[expect(
    clippy::too_many_arguments,
    reason = "the pictures, the block and its prediction"
)]
fn quarter_sads<S: Sample>(
    source: &Picture<S>,
    last: &Picture<S>,
    scratch: &mut Picture<S>,
    layout: &Layout,
    mi_row: usize,
    mi_col: usize,
    mv: Mv,
    filter: InterpFilter,
) -> [u32; 4] {
    predict_inter(
        scratch,
        last,
        layout,
        mi_row,
        mi_col,
        BlockSize::B32x32,
        mv,
        filter,
    );
    let stride = source.strides[0];
    let mut sums = [0; 4];
    for y in 0..32 {
        for x in 0..32 {
            let at = (mi_row * 8 + y) * stride + mi_col * 8 + x;
            sums[y / 16 * 2 + x / 16] += source.planes[0][at]
                .value()
                .abs_diff(scratch.planes[0][at].value());
        }
    }
    sums
}

/// What the frame's blocks share.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    pub mi_rows: usize,
    pub mi_cols: usize,
    pub tile_cols_log2: u8,
    pub tx_mode: TxMode,
}

impl Layout {
    /// The layout of a `width` by `height` frame.
    pub fn new(width: usize, height: usize, tile_cols_log2: u8, tx_mode: TxMode) -> Self {
        Self {
            mi_rows: height.div_ceil(8),
            mi_cols: width.div_ceil(8),
            tile_cols_log2,
            tx_mode,
        }
    }
}

/// Where a block starts, and the mi columns of its tile: from `tile_start` up to `tile_end`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockAt {
    pub mi_row: usize,
    pub mi_col: usize,
    pub tile_start: usize,
    pub tile_end: usize,
}

/// The blocks of `grid` in decoding order.
///
/// Superblocks go row by row, and tile by tile within a row: every block's upper and left
/// neighbors come before it, which is all prediction depends on.
pub fn blocks_in_order(grid: &[BlockInfo], layout: &Layout) -> Vec<BlockAt> {
    let mut out = Vec::new();
    let tiles = 1usize << layout.tile_cols_log2;
    for sb_row in (0..layout.mi_rows).step_by(8) {
        for tile in 0..tiles {
            let start = tile_offset(tile, layout.mi_cols, layout.tile_cols_log2);
            let end = tile_offset(tile + 1, layout.mi_cols, layout.tile_cols_log2);
            for sb_col in (start..end).step_by(8) {
                partition_order(grid, layout, sb_row, sb_col, 3, start..end, &mut out);
            }
        }
    }
    out
}

fn partition_order(
    grid: &[BlockInfo],
    layout: &Layout,
    mi_row: usize,
    mi_col: usize,
    level: u8,
    tile: Range<usize>,
    out: &mut Vec<BlockAt>,
) {
    if mi_row >= layout.mi_rows || mi_col >= layout.mi_cols {
        return;
    }
    let half = (1usize << level) >> 1;
    let partition = BlockSize::partition_to(level, grid[mi_row * layout.mi_cols + mi_col].size);
    let mut push = |mi_row, mi_col| {
        out.push(BlockAt {
            mi_row,
            mi_col,
            tile_start: tile.start,
            tile_end: tile.end,
        });
    };
    if level == 0 {
        push(mi_row, mi_col);
        return;
    }
    match partition {
        Partition::None => push(mi_row, mi_col),
        Partition::Horz => {
            push(mi_row, mi_col);
            if mi_row + half < layout.mi_rows {
                push(mi_row + half, mi_col);
            }
        }
        Partition::Vert => {
            push(mi_row, mi_col);
            if mi_col + half < layout.mi_cols {
                push(mi_row, mi_col + half);
            }
        }
        Partition::Split => {
            for (r, c) in [
                (mi_row, mi_col),
                (mi_row, mi_col + half),
                (mi_row + half, mi_col),
                (mi_row + half, mi_col + half),
            ] {
                partition_order(grid, layout, r, c, level - 1, tile.clone(), out);
            }
        }
    }
}

/// One transform block of a block, as the residual syntax visits it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TxBlock {
    pub plane: usize,
    /// The top-left sample in the plane.
    pub x: usize,
    pub y: usize,
    pub size: TxSize,
    pub edges: Edges,
}

/// The transform blocks of the block at `(mi_row, mi_col)` that start inside the frame, in the
/// residual syntax's order: plane by plane, raster order within each.
pub fn tx_blocks(
    layout: &Layout,
    mi_row: usize,
    mi_col: usize,
    tile_start: usize,
    block: &BlockInfo,
) -> Vec<TxBlock> {
    let luma_tx = block.tx_size;
    let (width, height) = block.size.dimensions();
    let mut out = Vec::new();
    for plane in 0..3 {
        let ss = usize::from(plane > 0);
        let size = if plane == 0 {
            luma_tx
        } else {
            block.size.uv_tx_size(luma_tx)
        };
        let step = size.width() / 4;
        let num4x4w = (width as usize >> ss) / 4;
        let num4x4h = (height as usize >> ss) / 4;
        let (base_x, base_y) = ((mi_col * 8) >> ss, (mi_row * 8) >> ss);
        let (max_x, max_y) = ((layout.mi_cols * 8) >> ss, (layout.mi_rows * 8) >> ss);
        for y in (0..num4x4h).step_by(step) {
            for x in (0..num4x4w).step_by(step) {
                let (start_x, start_y) = (base_x + 4 * x, base_y + 4 * y);
                if start_x < max_x && start_y < max_y {
                    out.push(TxBlock {
                        plane,
                        x: start_x,
                        y: start_y,
                        size,
                        edges: Edges {
                            have_left: mi_col > tile_start || x > 0,
                            have_above: mi_row > 0 || y > 0,
                            not_on_right: x + step < num4x4w,
                        },
                    });
                }
            }
        }
    }
    out
}

/// Where a nonzero map word's token symbols start, above its end of block (see [`nonzero_maps`]).
pub const SYMBOLS_SHIFT: u32 = 11;

/// The nonzero maps the frame coding kernels write in a frame of `profile` for blocks `grid` with
/// levels `levels` (one value per sample, `strides` apart): per 4x4 unit of each plane, the word
/// of the transform block covering it, 0 where the block keeps no nonzero level, otherwise its end
/// of block in bits 0-10 and the bool symbols its tokens take ([`token_symbols`]) from bit
/// [`SYMBOLS_SHIFT`]. Units that no transform block starting inside the frame covers are
/// `uncovered`.
pub fn nonzero_maps(
    layout: &Layout,
    grid: &[BlockInfo],
    levels: &[Vec<i32>; 3],
    strides: [usize; 3],
    uncovered: u32,
    profile: Profile,
) -> [Vec<u32>; 3] {
    let mut maps: [Vec<u32>; 3] = std::array::from_fn(|p| vec![uncovered; levels[p].len() / 16]);
    for at in blocks_in_order(grid, layout) {
        let block = grid[at.mi_row * layout.mi_cols + at.mi_col];
        for tx in tx_blocks(layout, at.mi_row, at.mi_col, at.tile_start, &block) {
            let (n, stride) = (tx.size.width(), strides[tx.plane]);
            let plane = &levels[tx.plane];
            let block_levels: Vec<i32> = (0..n * n)
                .map(|k| plane[(tx.y + k / n) * stride + tx.x + k % n])
                .collect();
            // The GPU ignores lossless coding, which it never does.
            let tx_type = tx_type(tx.plane, tx.size, false, block.prediction);
            let order = scan(tx.size, tx_type).order;
            let eob = order
                .iter()
                .rposition(|&pos| block_levels[usize::from(pos)] != 0)
                .map_or(0, |c| c + 1);
            let word = if eob == 0 {
                0
            } else {
                let symbols = token_symbols(tx.size, tx_type, &block_levels, profile);
                u32::try_from(eob | (symbols << SYMBOLS_SHIFT)).unwrap_or(u32::MAX)
            };
            let units = n / 4;
            for k in 0..units * units {
                let unit = (tx.y / 4 + k / units) * (stride / 4) + tx.x / 4 + k % units;
                maps[tx.plane][unit] = word;
            }
        }
    }
    maps
}

/// Plane `plane` of `picture`, with the frame limits prediction reads within.
pub fn plane_mut<'a, S>(
    picture: &'a mut Picture<S>,
    layout: &Layout,
    plane: usize,
) -> PlaneMut<'a, S> {
    let ss = usize::from(plane > 0);
    PlaneMut {
        stride: picture.strides[plane],
        samples: &mut picture.planes[plane],
        max_x: ((layout.mi_cols * 8) >> ss) - 1,
        max_y: ((layout.mi_rows * 8) >> ss) - 1,
    }
}

/// Reconstructs a key frame of skipped blocks: prediction only, which is what a decoder outputs
/// for it.
pub fn predict_skipped_key_frame<S: Sample>(
    grid: &[BlockInfo],
    layout: &Layout,
    width: usize,
    height: usize,
) -> Picture<S> {
    let mut recon = Picture::new(width, height, S::default());
    for at in blocks_in_order(grid, layout) {
        let block = &grid[at.mi_row * layout.mi_cols + at.mi_col];
        let Prediction::Intra { y, uv } = block.prediction else {
            continue;
        };
        for tx in tx_blocks(layout, at.mi_row, at.mi_col, at.tile_start, block) {
            let mode = if tx.plane == 0 { y } else { uv };
            let mut plane = plane_mut(&mut recon, layout, tx.plane);
            predict(&mut plane, tx.x, tx.y, tx.edges, tx.size, mode);
        }
    }
    recon
}

/// A coded frame: what a decoder reconstructs, and the coefficient levels of each plane, laid out
/// like the reconstruction's samples.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodedFrame<S = u8> {
    pub recon: Picture<S>,
    pub levels: [Vec<i32>; 3],
}

/// Codes a key frame whose partitions and intra modes `grid` holds: every transform block is
/// predicted from the reconstruction so far, its residual transformed and quantized, and the
/// result reconstructed, in decoding order. A block left without a nonzero level is marked
/// skipped in `grid`.
pub fn encode_key_frame<S: Sample>(
    source: &Picture<S>,
    grid: &mut [BlockInfo],
    layout: &Layout,
    quantization: &Quantization,
) -> CodedFrame<S> {
    let mut coder = Coder::new(source, layout, quantization, &Segmentation::default());
    for at in blocks_in_order(grid, layout) {
        let mut block = grid[at.mi_row * layout.mi_cols + at.mi_col];
        block.skip = !coder.residual(&at, &block, true, None, false);
        fill(grid, layout, &at, block);
    }
    coder.finish()
}

/// Codes an inter frame whose partitions, references and modes `grid` holds, with the frame's
/// `params`. Inter blocks predict from `last`, LAST's picture; intra blocks are coded as in
/// [`encode_key_frame`].
///
/// Each inter block's motion vector is settled in decoding order, from the candidates motion
/// vector prediction ([`find_mv_refs`]) derives from the blocks coded before: NEARESTMV and
/// NEARMV take the candidates and ZEROMV zero, and NEWMV keeps the grid's vector, its
/// eighth-sample bit dropped toward zero where the candidates rule high precision out. The whole
/// block is predicted with it before its residual is coded. A block `grid` marks skipped keeps its
/// prediction, without residual. The settled vectors and the skip flags are written into `grid`,
/// and a skipped inter block's transform size: the one its frame's mode implies, the largest
/// under `Select`.
///
/// Each block's residual is quantized at its segment's quantizer under `segmentation`
/// ([`Quantization::of_segment`]). `prev_blocks` is the previous frame's grid where the
/// specification's `UsePrevFrameMvs` holds. A block whose cell holds levels in `tints`, empty for
/// none, codes these at its U and V transforms' DC in place of its residual. `unchanged`, by
/// superblock in raster order, empty where every one changed, tells those whose source is the
/// previous frame's, whose inter blocks keep libvpx's rounding ([`quant::inter_quantizer`]).
#[expect(
    clippy::too_many_arguments,
    reason = "the frame's pictures, blocks and header fields"
)]
pub fn encode_inter_frame<S: Sample>(
    source: &Picture<S>,
    grid: &mut [BlockInfo],
    layout: &Layout,
    quantization: &Quantization,
    segmentation: &Segmentation,
    params: &InterParams,
    last: &Picture<S>,
    prev_blocks: Option<&[BlockInfo]>,
    tints: &[[i32; 2]],
    unchanged: &[bool],
) -> CodedFrame<S> {
    let mut coder = Coder::new(source, layout, quantization, segmentation);
    let [last_ref, golden, altref] = params.refs.map(|r| r.sign_bias);
    let sb_cols = layout.mi_cols.div_ceil(8);
    for at in blocks_in_order(grid, layout) {
        let cell = at.mi_row * layout.mi_cols + at.mi_col;
        let mut block = grid[cell];
        if let Prediction::Inter {
            reference,
            mode,
            mv,
        } = block.prediction
        {
            let cx = MvRefContext {
                grid,
                prev: prev_blocks,
                mi_rows: layout.mi_rows,
                mi_cols: layout.mi_cols,
                tile_cols: at.tile_start..at.tile_end,
                sign_bias: [false, last_ref, golden, altref],
                allow_high_precision_mv: params.allow_high_precision_mv,
            };
            let refs = find_mv_refs(&cx, at.mi_row, at.mi_col, block.size, reference);
            let toward_zero = |v: i16| v - v.signum() * (v & 1);
            let mv = match mode {
                InterMode::Nearest => refs.nearest,
                InterMode::Near => refs.near,
                InterMode::Zero => Mv::ZERO,
                InterMode::New if refs.use_hp => mv,
                InterMode::New => Mv {
                    row: toward_zero(mv.row),
                    col: toward_zero(mv.col),
                },
            };
            block.prediction = Prediction::Inter {
                reference,
                mode,
                mv,
            };
            predict_inter(
                &mut coder.recon,
                last,
                layout,
                at.mi_row,
                at.mi_col,
                block.size,
                mv,
                params.interp_filter,
            );
        }
        let tint = tints.get(cell).copied().filter(|&tint| tint != [0, 0]);
        let still = unchanged
            .get(at.mi_row / 8 * sb_cols + at.mi_col / 8)
            .is_some_and(|&u| u);
        block.skip = !coder.residual(&at, &block, !block.skip, tint, still);
        if block.skip && block.reference() != RefFrame::Intra {
            block.tx_size = layout.tx_mode.tx_size(block.size);
        }
        fill(grid, layout, &at, block);
    }
    coder.finish()
}

/// By cell, the levels at U's and V's DC of the blocks whose average colour alone the GPU corrected,
/// as [`encode_inter_frame`] takes them: of a frame whose blocks it decided under `TX_MODE_SELECT`,
/// the inter blocks in larger transforms than the 8x8 ones it codes a residual in.
pub fn tints(
    grid: &[BlockInfo],
    layout: &Layout,
    levels: &[Vec<i32>; 3],
    strides: [usize; 3],
) -> Vec<[i32; 2]> {
    let mut tints = std::vec![[0; 2]; grid.len()];
    for at in blocks_in_order(grid, layout) {
        let cell = at.mi_row * layout.mi_cols + at.mi_col;
        let block = grid[cell];
        if layout.tx_mode == TxMode::Select
            && block.reference() != RefFrame::Intra
            && !block.skip
            && block.tx_size > TxSize::Tx8x8
        {
            tints[cell] = [1, 2].map(|p| levels[p][at.mi_row * 4 * strides[p] + at.mi_col * 4]);
        }
    }
    tints
}

/// Stores `block` in every cell of `grid` it covers.
fn fill(grid: &mut [BlockInfo], layout: &Layout, at: &BlockAt, block: BlockInfo) {
    let (w, h) = block.size.mi_dimensions();
    for r in at.mi_row..(at.mi_row + h as usize).min(layout.mi_rows) {
        for c in at.mi_col..(at.mi_col + w as usize).min(layout.mi_cols) {
            grid[r * layout.mi_cols + c] = block;
        }
    }
}

/// A frame being coded: its reconstruction so far and its coefficient levels.
struct Coder<'a, S> {
    source: &'a Picture<S>,
    layout: &'a Layout,
    lossless: bool,
    /// Each segment's planes' quantizers.
    quantizers: [[quant::Quantizer; 3]; MAX_SEGMENTS],
    recon: Picture<S>,
    levels: [Vec<i32>; 3],
}

impl<'a, S: Sample> Coder<'a, S> {
    fn new(
        source: &'a Picture<S>,
        layout: &'a Layout,
        quantization: &Quantization,
        segmentation: &Segmentation,
    ) -> Self {
        let mut id = 0;
        Self {
            source,
            layout,
            lossless: quantization.lossless(),
            quantizers: [(); MAX_SEGMENTS].map(|()| {
                let at = quantization.of_segment(segmentation, id);
                id += 1;
                [0, 1, 2].map(|plane| quant::quantizer(&at, plane, S::PROFILE))
            }),
            recon: Picture::new(source.width, source.height, S::default()),
            levels: [0, 1, 2].map(|p| std::vec![0i32; source.planes[p].len()]),
        }
    }

    /// Codes the residual of each transform block of `block` against its prediction, or with
    /// `code` false leaves the prediction alone: an intra block's is made transform block by
    /// transform block, as the decoder does, an inter block's is in place already. With `tint`,
    /// codes its levels at U's and V's DC instead. `unchanged`: the block's superblock's source is
    /// the previous frame's. Returns whether any level is nonzero.
    fn residual(
        &mut self,
        at: &BlockAt,
        block: &BlockInfo,
        code: bool,
        tint: Option<[i32; 2]>,
        unchanged: bool,
    ) -> bool {
        let source = self.source;
        let mut nonzero = false;
        for tx in tx_blocks(self.layout, at.mi_row, at.mi_col, at.tile_start, block) {
            let stride = source.strides[tx.plane];
            let n = tx.size.width();
            if let Prediction::Intra { y, uv } = block.prediction {
                let mode = if tx.plane == 0 { y } else { uv };
                predict(
                    &mut plane_mut(&mut self.recon, self.layout, tx.plane),
                    tx.x,
                    tx.y,
                    tx.edges,
                    tx.size,
                    mode,
                );
            }
            if !code {
                continue;
            }
            let mut residual = [0i32; 32 * 32];
            for r in 0..n {
                for c in 0..n {
                    let at = (tx.y + r) * stride + tx.x + c;
                    residual[r * n + c] = source.planes[tx.plane][at].value()
                        - self.recon.planes[tx.plane][at].value();
                }
            }
            let tx_type =
                vp9e_core::modes::tx_type(tx.plane, tx.size, self.lossless, block.prediction);
            let mut coefficients = [0i32; 32 * 32];
            forward_transform(
                &residual,
                n,
                tx.size,
                tx_type,
                self.lossless,
                &mut coefficients,
            );
            let mut block_levels = [0i32; 32 * 32];
            let block_levels = &mut block_levels[..n * n];
            let segment = self.quantizers[usize::from(block.segment_id)][tx.plane];
            let quantizer = &match block.prediction {
                Prediction::Inter { .. } => {
                    quant::inter_quantizer(segment, block.tx_size, unchanged, S::PROFILE)
                }
                Prediction::Intra { .. } => segment,
            };
            quant::quantize(
                &coefficients[..n * n],
                tx.size,
                quantizer,
                S::PROFILE,
                block_levels,
            );
            if let Some([u, v]) = tint {
                block_levels.fill(0);
                block_levels[0] = [0, u, v][tx.plane];
            }
            if block_levels.iter().all(|&l| l == 0) {
                continue;
            }
            let start = tx.y * stride + tx.x;
            reconstruct_conforming(
                block_levels,
                tx.size,
                tx_type,
                self.lossless,
                quantizer,
                &mut self.recon.planes[tx.plane][start..],
                stride,
            );
            if block_levels.iter().all(|&l| l == 0) {
                continue;
            }
            nonzero = true;
            for r in 0..n {
                let at = (tx.y + r) * stride + tx.x;
                self.levels[tx.plane][at..at + n]
                    .copy_from_slice(&block_levels[r * n..(r + 1) * n]);
            }
        }
        nonzero
    }

    fn finish(self) -> CodedFrame<S> {
        CodedFrame {
            recon: self.recon,
            levels: self.levels,
        }
    }
}

/// Adds a transform block's residual, reconstructed from `levels`, to its prediction in `dst`.
///
/// On sharp, high-contrast edges, coarse quantization can overshoot so far that the inverse
/// transform leaves the range the specification requires, 16 bits at 8 bits a sample, and decoders
/// then disagree. The levels are halved toward zero until they conform; all-zero levels always do.
/// Returns the number of halvings. The GPU encoder applies the same rule.
pub fn reconstruct_conforming<S: Sample>(
    levels: &mut [i32],
    size: TxSize,
    tx_type: TxType,
    lossless: bool,
    quantizer: &quant::Quantizer,
    dst: &mut [S],
    stride: usize,
) -> u32 {
    let [dc_q, ac_q] = quantizer.dequant;
    let mut halvings = 0;
    while reconstruct(levels, size, tx_type, lossless, dc_q, ac_q, dst, stride).is_err() {
        for level in levels.iter_mut() {
            *level /= 2;
        }
        halvings += 1;
    }
    halvings
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streams::{
        Rng, STREAM_TX_MODES, StreamConfig, TX_MODES, TestStream, high_level_stream, key_header,
        random_intra_grid, random_tiles, synthetic_picture, test_stream,
    };
    use vp9e_core::frame::Frame;
    use vp9e_core::header::{TileLayout, tile_cols_log2_range};
    use vp9e_core::probs::FrameContext;

    #[test]
    fn the_checksum_covers_the_visible_samples_only() {
        check_checksum::<u8>();
        check_checksum::<u16>();
        assert_eq!(Picture::new(1, 1, 0x0123_u16).bytes(0), [0x23, 0x01]);
    }

    fn check_checksum<S: Sample>() {
        let mut picture: Picture<S> = synthetic_picture(17, 9, &mut Rng::new(3));
        let visible: Vec<u8> = (0..3).flat_map(|p| picture.bytes(p)).collect();
        assert_eq!(picture.md5(), crate::md5::md5(&visible));
        let changed = |s: S| S::clip(i64::from(s.value() ^ 1));
        let last = picture.strides[2] - 1;
        picture.planes[2][last] = changed(picture.planes[2][last]);
        assert_eq!(picture.md5(), crate::md5::md5(&visible));
        picture.planes[2][0] = changed(picture.planes[2][0]);
        assert_ne!(picture.md5(), crate::md5::md5(&visible));
    }

    /// Decodes a stream of `S`'s bit depth with rusty_vp9 and returns the bytes of each frame's
    /// visible planes.
    fn decode<S: Sample>(frames: &[Vec<u8>]) -> Vec<[Vec<u8>; 3]> {
        let mut decoder = rusty_vp9::Vp9Decoder::new();
        frames
            .iter()
            .map(|data| {
                decoder.push(data, None).unwrap();
                let frame = decoder.next_frame().unwrap();
                assert_eq!(frame.bit_depth, S::BIT_DEPTH);
                let (w, h) = (frame.width as usize, frame.height as usize);
                let chroma = (w.div_ceil(2), h.div_ceil(2));
                let sizes = [(w, h), chroma, chroma];
                std::array::from_fn(|p| {
                    let (pw, ph) = sizes[p];
                    (0..ph)
                        .flat_map(|row| {
                            let start = row * frame.strides[p];
                            let end = start + pw * size_of::<S>();
                            frame.planes[p][start..end].iter().copied()
                        })
                        .collect()
                })
            })
            .collect()
    }

    /// Every frame of `stream` decodes to its picture.
    fn check_stream<S: Sample>(stream: &TestStream<S>, what: &str) {
        let decoded = decode::<S>(&stream.frames);
        assert_eq!(decoded.len(), stream.pictures.len(), "{what}");
        for (f, (decoded, picture)) in decoded.iter().zip(&stream.pictures).enumerate() {
            for (p, plane) in decoded.iter().enumerate() {
                assert!(
                    picture.bytes(p) == *plane,
                    "{what}: frame {f} plane {p} differs"
                );
            }
        }
    }

    const SIZES: [(usize, usize); 10] = [
        (1, 1),
        (8, 8),
        (17, 9),
        (64, 64),
        (65, 33),
        (130, 70),
        (64, 200),
        (352, 288),
        (520, 72),
        (1100, 40),
    ];

    #[test]
    fn skipped_key_frames_predict_what_the_decoder_outputs() {
        check_skipped_key_frames::<u8>();
        check_skipped_key_frames::<u16>();
    }

    fn check_skipped_key_frames<S: Sample>() {
        let mut rng = Rng::new(0x7072_6564);
        for (width, height) in SIZES {
            for tx_mode in TX_MODES {
                let tiles = random_tiles(width, &mut rng);
                let layout = Layout::new(width, height, tiles.log2_cols, tx_mode);
                let grid = random_intra_grid(&layout, &mut rng, true);
                let mut out = std::vec![0; 1 << 16];
                let mut header = key_header(width, height, tiles, 60);
                header.profile = S::PROFILE;
                let len = Frame {
                    header,
                    tx_mode,
                    probs: &FrameContext::DEFAULT,
                    updates: true,
                    blocks: &grid,
                    levels: None,
                    prev_blocks: None,
                    prev_segment_ids: None,
                }
                .write(&mut out)
                .unwrap();
                let stream = TestStream::<S> {
                    frames: std::vec![out[..len].to_vec()],
                    pictures: std::vec![predict_skipped_key_frame(&grid, &layout, width, height)],
                };
                check_stream(&stream, &format!("{width}x{height} {tx_mode:?} {tiles:?}"));
            }
        }
    }

    #[test]
    fn streams_with_residual_decode_to_the_reconstruction() {
        check_streams_with_residual::<u8>();
    }

    #[test]
    fn ten_bit_streams_with_residual_decode_to_the_reconstruction() {
        check_streams_with_residual::<u16>();
    }

    #[test]
    fn levels_only_ten_bits_have_decode_to_the_reconstruction() {
        check_stream(&high_level_stream().unwrap(), "levels past 14 bits");
    }

    fn check_streams_with_residual<S: Sample>() {
        let mut rng = Rng::new(0x7265_7369);
        for (width, height) in SIZES {
            for (i, base_q_idx) in [0u8, 1, 40, 120, 255].into_iter().enumerate() {
                // Every tile-column count the width allows, in turn; the rest at random.
                let (min, max) = tile_cols_log2_range(width as u32);
                let config = StreamConfig {
                    width,
                    height,
                    base_q_idx,
                    tx_mode: if base_q_idx == 0 {
                        TxMode::Only4x4
                    } else {
                        rng.pick(&STREAM_TX_MODES)
                    },
                    tiles: TileLayout {
                        log2_cols: min + (i as u8) % (max - min + 1),
                        log2_rows: rng.pick(&[0, 1, 2]),
                    },
                    inter_frames: 3,
                    seed: rng.next_u64(),
                };
                let stream: TestStream<S> = test_stream(&config).unwrap();
                check_stream(&stream, &format!("{config:?}"));
            }
        }
    }

    #[test]
    fn lossless_key_frames_reproduce_the_source() {
        check_lossless_key_frames::<u8>();
        check_lossless_key_frames::<u16>();
    }

    fn check_lossless_key_frames<S: Sample>() {
        let mut rng = Rng::new(0x6c6f_7373);
        for (width, height) in SIZES {
            let tiles = random_tiles(width, &mut rng);
            let layout = Layout::new(width, height, tiles.log2_cols, TxMode::Only4x4);
            let source: Picture<S> = synthetic_picture(width, height, &mut rng);
            let mut grid = random_intra_grid(&layout, &mut rng, false);
            let header = key_header(width, height, tiles, 0);
            let coded = encode_key_frame(&source, &mut grid, &layout, &header.quantization);
            for p in 0..3 {
                assert!(
                    coded.recon.visible(p) == source.visible(p),
                    "{width}x{height} plane {p}"
                );
            }
        }
    }

    #[test]
    fn levels_that_break_the_range_are_halved_until_they_conform() {
        check_halving::<u8>(100);
        check_halving::<u16>(114);
    }

    fn check_halving<S: Sample>(base_q_idx: u8) {
        use crate::fdct::forward_transform;
        use crate::quant::{quantize, quantizer};
        use vp9e_core::header::Quantization;
        // A full-scale vertical step through a 16x16 block: at some quantizers the coarse levels
        // overshoot past 8 + BitDepth bits inside the inverse transform.
        let n = 16;
        let full = S::clip(i64::MAX).value();
        let middle = S::clip(i64::from(full / 2 + 1));
        let residual: Vec<i32> = (0..n * n)
            .map(|i| if i % n < n / 2 { full } else { -full })
            .collect();
        let mut coefficients = std::vec![0i32; n * n];
        forward_transform(
            &residual,
            n,
            TxSize::Tx16x16,
            TxType::DctDct,
            false,
            &mut coefficients,
        );
        let q = quantizer(
            &Quantization {
                base_q_idx,
                delta_q_y_dc: 0,
                delta_q_uv_dc: 0,
                delta_q_uv_ac: 0,
            },
            0,
            S::PROFILE,
        );
        let mut levels = std::vec![0i32; n * n];
        quantize(&coefficients, TxSize::Tx16x16, &q, S::PROFILE, &mut levels);
        let mut dst = std::vec![middle; n * n];
        let [dc_q, ac_q] = q.dequant;
        assert!(
            reconstruct(
                &levels,
                TxSize::Tx16x16,
                TxType::DctDct,
                false,
                dc_q,
                ac_q,
                &mut dst,
                n
            )
            .is_err()
        );
        assert!(
            dst.iter().all(|&p| p == middle),
            "a refused block leaves the picture alone"
        );
        let halvings = reconstruct_conforming(
            &mut levels,
            TxSize::Tx16x16,
            TxType::DctDct,
            false,
            &q,
            &mut dst,
            n,
        );
        assert!(halvings >= 1);
        assert!(levels.iter().any(|&l| l != 0));
        let mut again = std::vec![middle; n * n];
        assert!(
            reconstruct(
                &levels,
                TxSize::Tx16x16,
                TxType::DctDct,
                false,
                dc_q,
                ac_q,
                &mut again,
                n
            )
            .is_ok()
        );
        assert!(again == dst);
    }
}
