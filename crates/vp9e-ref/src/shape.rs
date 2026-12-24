//! The shapes of a P frame's new content: what the GPU's ROUGH and SHAPE passes choose for the
//! intra blocks its mode decision left (`lib/shape.slang` in vp9e-kernels), step by step.
//!
//! Every square of 16x16 samples the blocks cover is first coded roughly, then weighed as one
//! block, as four 8x8 ones and, with the other three of its 32x32 area, as one 32x32 block, by the
//! squared error and an estimate of the rate of its residual in the modes DC, V, H and TM and in
//! 16x16, 8x8 and 4x4 transforms.

use vp9e_core::block::{BlockSize, TxSize};
use vp9e_core::bool_coder::Prob;
use vp9e_core::cost;
use vp9e_core::frame::tile_offset;
use vp9e_core::header::{Quantization, Segmentation};
use vp9e_core::modes::{BlockInfo, IntraMode, Prediction, tx_type};
use vp9e_core::probs::FrameContext;
use vp9e_core::tokens::token_symbols;

use crate::encoder::{Layout, Picture, reconstruct_conforming};
use crate::fdct::forward_transform;
use crate::intra::{Edges, PlaneMut, predict};
use crate::quant::{Quantizer, quantize, quantizer};
use crate::sample::Sample;

/// The modes the GPU predicts intra blocks by.
const MODES: [IntraMode; 4] = [IntraMode::Dc, IntraMode::V, IntraMode::H, IntraMode::Tm];

/// The rate of a token's bool symbol and of a transform block without levels, in 1/512 bits.
const SYMBOL_COST: u32 = 380;
const EMPTY_COST: u32 = 100;
/// What a block costs beside its modes and residual, and the partition of a square, one block or
/// four, of 16x16 samples and of 32x32.
const BLOCK_COST: u32 = 1280;
const PARTITION_COSTS: [[u32; 2]; 2] = [[400, 2400], [512, 512]];

/// The squared error, in sixty-fourths of a squared 8-bit sample until squares are added up, and
/// the rate of coding something in one way.
#[derive(Debug, Clone, Copy, Default)]
struct Weight {
    error: u32,
    rate: u32,
}

impl Weight {
    fn plus(self, other: Self) -> Self {
        Self {
            error: self.error + other.error,
            rate: self.rate + other.rate,
        }
    }
}

/// What a square costs in each of [`MODES`]: its luma in 16x16 transforms, each quarter's in 8x8
/// and in 4x4, its chroma in 8x8 and each quarter's in 4x4.
#[derive(Debug, Clone, Copy, Default)]
struct Weights {
    luma16: [Weight; 4],
    luma8: [[Weight; 4]; 4],
    luma4: [[Weight; 4]; 4],
    chroma8: [Weight; 4],
    chroma4: [[Weight; 4]; 4],
}

/// A choice for a block, and its cost.
#[derive(Debug, Clone, Copy)]
struct Choice {
    cost: i64,
    tx_size: TxSize,
    y: IntraMode,
    uv: IntraMode,
}

/// The square being shaped, whole: a weight for each transform size, 16x16 to 4x4, and mode, of
/// luma and of the chroma beside it.
type Whole = [([Weight; 4], [Weight; 4]); 3];

struct Shaper<'a, S> {
    source: &'a Picture<S>,
    quantizers: [Quantizer; 2],
    rdmult: i64,
    context: &'a FrameContext,
}

impl<S: Sample> Shaper<'_, S> {
    /// The residual of the transform block at (`x`, `y`) of a plane predicted by `mode` from
    /// `around`'s samples, and the prediction.
    fn residual(
        &self,
        around: &Picture<S>,
        plane: usize,
        (x, y): (usize, usize),
        size: TxSize,
        tile_start: usize,
        mode: IntraMode,
    ) -> (Vec<i32>, Vec<S>) {
        let n = size.width();
        let stride = around.strides[plane];
        let shift = if plane == 0 { 3 } else { 2 };
        // The block with the row above it and the column to its left, on its own.
        let (left, above) = (usize::from(x > 0), usize::from(y > 0));
        let across = n + left;
        let mut samples = vec![S::default(); across * (n + above)];
        for (r, row) in samples.chunks_mut(across).enumerate() {
            let from = (y - above + r) * stride + x - left;
            row.copy_from_slice(&around.planes[plane][from..from + across]);
        }
        let edges = Edges {
            have_left: x > tile_start << shift,
            have_above: y > 0,
            not_on_right: false,
        };
        predict(
            &mut PlaneMut {
                samples: &mut samples,
                stride: across,
                max_x: across - 1,
                max_y: n + above - 1,
            },
            left,
            above,
            edges,
            size,
            mode,
        );
        let mut residual = vec![0; n * n];
        let mut prediction = vec![S::default(); n * n];
        for r in 0..n {
            for c in 0..n {
                let guess = samples[(above + r) * across + left + c];
                let sample = self.source.planes[plane][(y + r) * stride + x + c];
                residual[r * n + c] = sample.value() - guess.value();
                prediction[r * n + c] = guess;
            }
        }
        (residual, prediction)
    }

    /// The coefficients and the levels of a residual predicted by `mode`.
    fn levels(
        &self,
        plane: usize,
        size: TxSize,
        mode: IntraMode,
        residual: &[i32],
    ) -> (Vec<i32>, Vec<i32>) {
        let n = size.width();
        let prediction = Prediction::Intra { y: mode, uv: mode };
        let mut coefficients = vec![0; n * n];
        let tx = tx_type(plane, size, false, prediction);
        forward_transform(residual, n, size, tx, false, &mut coefficients);
        let mut levels = vec![0; n * n];
        let q = &self.quantizers[usize::from(plane > 0)];
        quantize(&coefficients, size, q, S::PROFILE, &mut levels);
        (coefficients, levels)
    }

    /// What coding the transform block at (`x`, `y`) by `mode` costs.
    fn weigh(
        &self,
        around: &Picture<S>,
        plane: usize,
        at: (usize, usize),
        size: TxSize,
        tile_start: usize,
        mode: IntraMode,
    ) -> Weight {
        let (residual, _) = self.residual(around, plane, at, size, tile_start, mode);
        let (coefficients, levels) = self.levels(plane, size, mode, &residual);
        let q = &self.quantizers[usize::from(plane > 0)];
        let error = coefficients
            .iter()
            .zip(&levels)
            .enumerate()
            .map(|(k, (c, level))| {
                let off = c - level * q.dequant[usize::from(k > 0)];
                (off * off).unsigned_abs() >> (2 * (S::BIT_DEPTH - 8))
            })
            .sum();
        let prediction = Prediction::Intra { y: mode, uv: mode };
        let tx = tx_type(plane, size, false, prediction);
        let rate = if levels.iter().all(|&l| l == 0) {
            EMPTY_COST
        } else {
            let symbols = token_symbols(size, tx, &levels, S::PROFILE);
            u32::try_from(symbols).expect("few symbols") * SYMBOL_COST
        };
        Weight { error, rate }
    }

    /// Codes the square at cell (`row`, `col`) by `block`'s modes, predicting from `around`, into
    /// `rough`.
    fn code_roughly(
        &self,
        around: &Picture<S>,
        rough: &mut Picture<S>,
        (row, col): (usize, usize),
        tile_start: usize,
        block: &BlockInfo,
    ) {
        let Prediction::Intra { y, uv } = block.prediction else {
            unreachable!("an intra block");
        };
        for plane in 0..3 {
            let (size, mode, cell) = if plane == 0 {
                (TxSize::Tx16x16, y, 8)
            } else {
                (TxSize::Tx8x8, uv, 4)
            };
            let n = size.width();
            let (px, py) = (col * cell, row * cell);
            let (residual, mut samples) =
                self.residual(around, plane, (px, py), size, tile_start, mode);
            let (_, mut levels) = self.levels(plane, size, mode, &residual);
            let tx = tx_type(plane, size, false, Prediction::Intra { y: mode, uv: mode });
            let q = &self.quantizers[usize::from(plane > 0)];
            reconstruct_conforming(&mut levels, size, tx, false, q, &mut samples, n);
            let stride = rough.strides[plane];
            for (r, row) in samples.chunks(n).enumerate() {
                let to = (py + r) * stride + px;
                rough.planes[plane][to..to + n].copy_from_slice(row);
            }
        }
    }

    /// Weighs the square at cell (`row`, `col`) every way.
    fn weigh_square(
        &self,
        around: &Picture<S>,
        (row, col): (usize, usize),
        tile_start: usize,
    ) -> Weights {
        let mut w = Weights::default();
        let (x, y) = (col * 8, row * 8);
        for (m, mode) in MODES.into_iter().enumerate() {
            let weigh =
                |plane, x, y, size| self.weigh(around, plane, (x, y), size, tile_start, mode);
            w.luma16[m] = weigh(0, x, y, TxSize::Tx16x16);
            for plane in 1..3 {
                w.chroma8[m] = w.chroma8[m].plus(weigh(plane, x / 2, y / 2, TxSize::Tx8x8));
            }
            for k in 0..4 {
                let (r, c) = (row + k / 2, col + k % 2);
                w.luma8[k][m] = weigh(0, c * 8, r * 8, TxSize::Tx8x8);
                for i in 0..4 {
                    let (x, y) = (c * 8 + i % 2 * 4, r * 8 + i / 2 * 4);
                    w.luma4[k][m] = w.luma4[k][m].plus(weigh(0, x, y, TxSize::Tx4x4));
                }
                for plane in 1..3 {
                    let weight = weigh(plane, c * 4, r * 4, TxSize::Tx4x4);
                    w.chroma4[k][m] = w.chroma4[k][m].plus(weight);
                }
            }
        }
        w
    }

    /// A weight's cost with `more` 1/512 bits beside it, its error in 1 / 2^`scale` squared 8-bit
    /// samples.
    fn cost(&self, weight: Weight, scale: u32, more: u32) -> i64 {
        (i64::from(weight.error) << (20 + 2 * (S::BIT_DEPTH - 8) - scale))
            + i64::from(weight.rate + more) * self.rdmult
    }

    /// The least cost among `weights`, their errors' scale `scale`, each with its mode's cost from
    /// `probs`, and its place, the first of equals.
    fn least(&self, weights: [Weight; 4], scale: u32, probs: &[Prob; 9]) -> (i64, usize) {
        let costs = cost::intra_modes(probs);
        (0..4)
            .map(|m| (self.cost(weights[m], scale, costs[MODES[m] as usize]), m))
            .min()
            .expect("four modes")
    }

    fn least_chroma(&self, weights: [Weight; 4], scale: u32, y: usize) -> (i64, usize) {
        self.least(weights, scale, &self.context.uv_mode[MODES[y] as usize])
    }

    /// The least one block of size group `group` costs: in each transform size the least luma mode,
    /// then the least chroma mode beside it.
    fn best_whole(&self, whole: &Whole, group: usize) -> Choice {
        let sizes = [TxSize::Tx16x16, TxSize::Tx8x8, TxSize::Tx4x4];
        let choices = sizes
            .into_iter()
            .zip(whole)
            .map(|(tx_size, &(luma, chroma))| {
                let (y_cost, y) = self.least(luma, 0, &self.context.y_mode[group]);
                let (uv_cost, uv) = self.least_chroma(chroma, 0, y);
                Choice {
                    cost: y_cost + uv_cost,
                    tx_size,
                    y: MODES[y],
                    uv: MODES[uv],
                }
            });
        choices
            .reduce(|best, c| if c.cost < best.cost { c } else { best })
            .expect("three sizes")
    }

    /// The least quarter `k` costs as an 8x8 block: its luma's transform and mode, then its
    /// chroma's mode, whose transforms are 4x4 either way.
    fn best_quarter(&self, w: &Weights, k: usize) -> Choice {
        let probs = &self.context.y_mode[1];
        let large = self.least(w.luma8[k], 6, probs);
        let small = self.least(w.luma4[k], 6, probs);
        let ((y_cost, y), tx_size) = if small.0 < large.0 {
            (small, TxSize::Tx4x4)
        } else {
            (large, TxSize::Tx8x8)
        };
        let (uv_cost, uv) = self.least_chroma(w.chroma4[k], 6, y);
        Choice {
            cost: y_cost + uv_cost,
            tx_size,
            y: MODES[y],
            uv: MODES[uv],
        }
    }

    fn rate(&self, bits: u32) -> i64 {
        i64::from(bits) * self.rdmult
    }
}

fn set_shape(cell: &mut BlockInfo, size: BlockSize, choice: Choice) {
    cell.size = size;
    cell.tx_size = choice.tx_size;
    cell.prediction = Prediction::Intra {
        y: choice.y,
        uv: choice.uv,
    };
}

/// Gives the intra blocks of `grid`, an inter frame's blocks as its mode decision left them, the
/// shapes that cost least: their sizes, up to 32x32, transform sizes and modes. `recon` holds the
/// inter blocks' reconstruction, before the loop filter. The blocks are of 16x16 samples and
/// larger but in the squares the frame's edges cut, whose 8x8 intra blocks stay as they are.
pub fn shape_intra_blocks<S: Sample>(
    grid: &mut [BlockInfo],
    layout: &Layout,
    source: &Picture<S>,
    recon: &Picture<S>,
    quantization: &Quantization,
    segmentation: &Segmentation,
) {
    let (mi_rows, mi_cols) = (layout.mi_rows, layout.mi_cols);
    let labels = grid.to_vec();
    let intra =
        |r: usize, c: usize| matches!(labels[r * mi_cols + c].prediction, Prediction::Intra { .. });
    let tile_start = |c: usize| {
        (0..1usize << layout.tile_cols_log2)
            .map(|tile| tile_offset(tile, mi_cols, layout.tile_cols_log2))
            .filter(|&start| start <= c)
            .max()
            .unwrap_or(0)
    };
    let squares: Vec<(usize, usize)> = (0..mi_rows)
        .step_by(2)
        .flat_map(|r| (0..mi_cols).step_by(2).map(move |c| (r, c)))
        .filter(|&(r, c)| intra(r, c) && labels[r * mi_cols + c].size != BlockSize::B8x8)
        .collect();
    let context = &FrameContext::DEFAULT;
    let shaper = |r: usize, c: usize| {
        let at = quantization.of_segment(segmentation, labels[r * mi_cols + c].segment_id);
        Shaper {
            source,
            quantizers: [0, 1].map(|plane| quantizer(&at, plane, S::PROFILE)),
            rdmult: i64::from(cost::rdmult(at.base_q_idx, S::PROFILE)),
            context,
        }
    };
    // The source stands in for the reconstruction of all but the inter blocks.
    let mut around = source.clone();
    for plane in 0..3 {
        let (cell, stride) = (if plane == 0 { 8 } else { 4 }, around.strides[plane]);
        for (r, c) in (0..mi_rows).flat_map(|r| (0..mi_cols).map(move |c| (r, c))) {
            if intra(r, c) {
                continue;
            }
            for y in r * cell..(r + 1) * cell {
                let row = y * stride + c * cell..y * stride + (c + 1) * cell;
                around.planes[plane][row.clone()].copy_from_slice(&recon.planes[plane][row]);
            }
        }
    }
    let mut rough = recon.clone();
    for &(r, c) in &squares {
        let block = &labels[r * mi_cols + c];
        shaper(r, c).code_roughly(&around, &mut rough, (r, c), tile_start(c), block);
    }

    let mut areas = std::collections::BTreeMap::new();
    for &(r, c) in &squares {
        let s = shaper(r, c);
        let w = s.weigh_square(&rough, (r, c), tile_start(c));
        let sum = |quarters: &[[Weight; 4]; 4]| {
            quarters
                .iter()
                .fold([Weight::default(); 4], |all, quarter| {
                    [0, 1, 2, 3].map(|m| all[m].plus(quarter[m]))
                })
        };
        let squared = |weights: [Weight; 4]| {
            weights.map(|w| Weight {
                error: w.error >> 6,
                rate: w.rate,
            })
        };
        let whole: Whole = [
            (squared(w.luma16), squared(w.chroma8)),
            (squared(sum(&w.luma8)), squared(w.chroma8)),
            (squared(sum(&w.luma4)), squared(sum(&w.chroma4))),
        ];
        let quarters = [0, 1, 2, 3].map(|k| s.best_quarter(&w, k));
        let split = s.rate(4 * BLOCK_COST + PARTITION_COSTS[0][1])
            + quarters.iter().map(|q| q.cost).sum::<i64>();
        let one = s.best_whole(&whole, 2);
        let one_cost = one.cost + s.rate(BLOCK_COST + PARTITION_COSTS[0][0]);
        let splits = split < one_cost;
        for (k, &quarter) in quarters.iter().enumerate() {
            let cell = &mut grid[(r + k / 2) * mi_cols + c + k % 2];
            if splits {
                set_shape(cell, BlockSize::B8x8, quarter);
            } else {
                set_shape(cell, BlockSize::B16x16, one);
            }
        }
        let least = if splits { split } else { one_cost };
        areas
            .entry((r & !3, c & !3))
            .or_insert_with(Vec::new)
            .push((least, whole));
    }
    // An area whose four squares are all shaped may be one block instead.
    for ((r, c), squares) in areas {
        if squares.len() < 4 {
            continue;
        }
        let s = shaper(r, c);
        let mut whole: Whole = Default::default();
        for (_, square) in &squares {
            for (all, one) in whole.iter_mut().zip(square) {
                for m in 0..4 {
                    all.0[m] = all.0[m].plus(one.0[m]);
                    all.1[m] = all.1[m].plus(one.1[m]);
                }
            }
        }
        let one = s.best_whole(&whole, 3);
        let apart = squares.iter().map(|s| s.0).sum::<i64>() + s.rate(PARTITION_COSTS[1][1]);
        if apart >= one.cost + s.rate(BLOCK_COST + PARTITION_COSTS[1][0]) {
            for k in 0..16 {
                let cell = &mut grid[(r + k / 4) * mi_cols + c + k % 4];
                set_shape(cell, BlockSize::B32x32, one);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streams::Rng;
    use vp9e_core::compressed::TxMode;

    /// A frame of 64x64 samples whose blocks are 16x16 intra blocks by DC, shaped at a fine
    /// quantizer, which leaves the rough coding little error.
    fn shaped(luma: impl Fn(usize, usize) -> u8) -> Vec<BlockInfo> {
        let mut source: Picture = Picture::new(64, 64, 128);
        for (i, sample) in source.planes[0].iter_mut().enumerate() {
            *sample = luma(i % 64, i / 64);
        }
        let layout = Layout::new(64, 64, 0, TxMode::Select);
        let block = BlockInfo {
            size: BlockSize::B16x16,
            skip: false,
            segment_id: 0,
            prediction: Prediction::Intra {
                y: IntraMode::Dc,
                uv: IntraMode::Dc,
            },
            tx_size: TxSize::Tx8x8,
        };
        let mut grid = vec![block; 64];
        let quantization = Quantization {
            base_q_idx: 20,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
        };
        let recon = Picture::new(64, 64, 0);
        shape_intra_blocks(
            &mut grid,
            &layout,
            &source,
            &recon,
            &quantization,
            &Segmentation::default(),
        );
        grid
    }

    #[test]
    fn shapes_follow_the_content() {
        // Nothing to code but at the frame's corner: the fewest blocks and the largest transforms.
        let flat = shaped(|_, _| 128);
        assert!(
            flat.iter()
                .all(|b| b.size == BlockSize::B32x32 && b.tx_size == TxSize::Tx16x16),
            "{flat:?}"
        );
        // Columns, which the row above predicts: once it is there, by V, or by TM, which does as
        // well beside a column that changes nothing, in large blocks.
        let columns = shaped(|x, _| if x / 3 % 2 == 0 { 40 } else { 200 });
        assert!(
            columns[4 * 8..].iter().all(|b| b.size == BlockSize::B32x32
                && matches!(
                    b.prediction,
                    Prediction::Intra {
                        y: IntraMode::V | IntraMode::Tm,
                        ..
                    }
                )),
            "{columns:?}"
        );
        // Lone dark dots, two samples across, on a flat ground: transforms that hold little else.
        let mut rng = Rng::new(7);
        let dots: Vec<bool> = (0..16 * 16).map(|_| rng.below(6) == 0).collect();
        let dots = shaped(|x, y| {
            if dots[y / 4 * 16 + x / 4] && x % 4 < 2 && y % 4 < 2 {
                20
            } else {
                230
            }
        });
        let small = dots.iter().filter(|b| b.tx_size == TxSize::Tx4x4).count();
        assert!(small > 48, "{small} of 64 cells: {dots:?}");
    }
}
