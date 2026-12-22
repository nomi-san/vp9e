//! Intra prediction (specification 8.5.1), written from the specification's process: the edge
//! arrays from the reconstructed samples around the transform block, then the prediction of each
//! mode from them.

use vp9e_core::block::TxSize;
use vp9e_core::modes::IntraMode;

use crate::sample::Sample;

/// Which neighboring samples a transform block may read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Edges {
    /// Samples to the left are in the frame and in the tile.
    pub have_left: bool,
    /// Samples above are in the frame.
    pub have_above: bool,
    /// The transform block is not on the right edge of its block. Only 4x4 transforms then read
    /// the samples above and to the right.
    pub not_on_right: bool,
}

/// One plane of the frame being reconstructed, `stride` samples per row. It must hold every
/// transform block that starts inside the frame whole: the frame's size rounded up to 64 in
/// luma.
#[derive(Debug)]
pub struct PlaneMut<'a, S = u8> {
    pub samples: &'a mut [S],
    pub stride: usize,
    /// The last column and row of the mode-info-aligned frame in this plane: `(MiCols * 8 >>
    /// subsampling_x) - 1` and the same for rows.
    pub max_x: usize,
    pub max_y: usize,
}

fn sample<S: Sample>(value: u32) -> S {
    S::clip(i64::from(value))
}

fn round2<S: Sample>(x: u32, n: u32) -> S {
    sample((x + (1 << (n - 1))) >> n)
}

/// Predicts the transform block of size `tx_size` at `(x, y)` with `mode`, writing the
/// prediction into the plane.
#[expect(
    clippy::needless_range_loop,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the specification's index loops, with the above row indexed from -1"
)]
pub fn predict<S: Sample>(
    plane: &mut PlaneMut<'_, S>,
    x: usize,
    y: usize,
    edges: Edges,
    tx_size: TxSize,
    mode: IntraMode,
) {
    let log2 = tx_size.log2();
    let size = tx_size.width();
    let stride = plane.stride;
    let at = |s: &[S], row: usize, col: usize| s[row * stride + col].value() as u32;
    // Samples outside the frame or the tile are the middle of the range, or next to it.
    let middle = 1u32 << (S::BIT_DEPTH - 1);

    // aboveRow[-1..2 * size - 1] is held as above[0..=2 * size].
    let mut above = [0u32; 65];
    let mut left = [0u32; 32];
    let s = &*plane.samples;
    for i in 0..size {
        above[1 + i] = if edges.have_above {
            at(s, y - 1, plane.max_x.min(x + i))
        } else {
            middle - 1
        };
    }
    for i in size..2 * size {
        above[1 + i] = if edges.have_above && edges.not_on_right && tx_size == TxSize::Tx4x4 {
            at(s, y - 1, plane.max_x.min(x + i))
        } else {
            above[size]
        };
    }
    above[0] = match (edges.have_above, edges.have_left) {
        (true, true) => at(s, y - 1, plane.max_x.min(x - 1)),
        (true, false) => middle + 1,
        (false, _) => middle - 1,
    };
    for (i, l) in left.iter_mut().enumerate().take(size) {
        *l = if edges.have_left {
            at(s, plane.max_y.min(y + i), x - 1)
        } else {
            middle + 1
        };
    }
    // aboveRow[k] for k in -1..
    let a = |k: isize| above[(k + 1) as usize];

    let mut pred = [[S::default(); 32]; 32];
    match mode {
        IntraMode::V => {
            for row in pred.iter_mut().take(size) {
                for (j, p) in row.iter_mut().enumerate().take(size) {
                    *p = sample(above[1 + j]);
                }
            }
        }
        IntraMode::H => {
            for (i, row) in pred.iter_mut().enumerate().take(size) {
                row[..size].fill(sample(left[i]));
            }
        }
        IntraMode::D207 => {
            for j in 0..size {
                pred[size - 1][j] = sample(left[size - 1]);
            }
            for i in 0..size - 1 {
                pred[i][0] = round2(left[i] + left[i + 1], 1);
            }
            for i in 0..size.saturating_sub(2) {
                pred[i][1] = round2(left[i] + 2 * left[i + 1] + left[i + 2], 2);
            }
            pred[size - 2][1] = round2(left[size - 2] + 3 * left[size - 1], 2);
            for i in (0..=size - 2).rev() {
                for j in 2..size {
                    pred[i][j] = pred[i + 1][j - 2];
                }
            }
        }
        IntraMode::D45 => {
            for i in 0..size {
                for j in 0..size {
                    let k = (i + j) as isize;
                    pred[i][j] = if i + j + 2 < size * 2 {
                        round2(a(k) + a(k + 1) * 2 + a(k + 2), 2)
                    } else {
                        sample(a(2 * size as isize - 1))
                    };
                }
            }
        }
        IntraMode::D63 => {
            for i in 0..size {
                for j in 0..size {
                    let k = (i / 2 + j) as isize;
                    pred[i][j] = if i & 1 == 1 {
                        round2(a(k) + a(k + 1) * 2 + a(k + 2), 2)
                    } else {
                        round2(a(k) + a(k + 1), 1)
                    };
                }
            }
        }
        IntraMode::D117 => {
            for j in 0..size {
                let j = j as isize;
                pred[0][j as usize] = round2(a(j - 1) + a(j), 1);
            }
            pred[1][0] = round2(left[0] + 2 * a(-1) + a(0), 2);
            for j in 1..size {
                let k = j as isize;
                pred[1][j] = round2(a(k - 2) + 2 * a(k - 1) + a(k), 2);
            }
            pred[2][0] = round2(a(-1) + 2 * left[0] + left[1], 2);
            for i in 3..size {
                pred[i][0] = round2(left[i - 3] + 2 * left[i - 2] + left[i - 1], 2);
            }
            for i in 2..size {
                for j in 1..size {
                    pred[i][j] = pred[i - 2][j - 1];
                }
            }
        }
        IntraMode::D135 => {
            pred[0][0] = round2(left[0] + 2 * a(-1) + a(0), 2);
            for j in 1..size {
                let k = j as isize;
                pred[0][j] = round2(a(k - 2) + 2 * a(k - 1) + a(k), 2);
            }
            pred[1][0] = round2(a(-1) + 2 * left[0] + left[1], 2);
            for i in 2..size {
                pred[i][0] = round2(left[i - 2] + 2 * left[i - 1] + left[i], 2);
            }
            for i in 1..size {
                for j in 1..size {
                    pred[i][j] = pred[i - 1][j - 1];
                }
            }
        }
        IntraMode::D153 => {
            pred[0][0] = round2(left[0] + a(-1), 1);
            for i in 1..size {
                pred[i][0] = round2(left[i - 1] + left[i], 1);
            }
            pred[0][1] = round2(left[0] + 2 * a(-1) + a(0), 2);
            pred[1][1] = round2(a(-1) + 2 * left[0] + left[1], 2);
            for i in 2..size {
                pred[i][1] = round2(left[i - 2] + 2 * left[i - 1] + left[i], 2);
            }
            for j in 2..size {
                let k = j as isize;
                pred[0][j] = round2(a(k - 3) + 2 * a(k - 2) + a(k - 1), 2);
            }
            for i in 1..size {
                for j in 2..size {
                    pred[i][j] = pred[i - 1][j - 2];
                }
            }
        }
        IntraMode::Tm => {
            for i in 0..size {
                for j in 0..size {
                    pred[i][j] =
                        S::clip(i64::from(above[1 + j]) + i64::from(left[i]) - i64::from(above[0]));
                }
            }
        }
        IntraMode::Dc => {
            let sum_above: u32 = above[1..=size].iter().sum();
            let sum_left: u32 = left[..size].iter().sum();
            let value = match (edges.have_left, edges.have_above) {
                (true, true) => (sum_above + sum_left + size as u32) >> (log2 + 1),
                (true, false) => (sum_left + (1 << (log2 - 1))) >> log2,
                (false, true) => (sum_above + (1 << (log2 - 1))) >> log2,
                (false, false) => middle,
            };
            for row in pred.iter_mut().take(size) {
                row[..size].fill(sample(value));
            }
        }
    }
    for (i, row) in pred.iter().enumerate().take(size) {
        let start = (y + i) * stride + x;
        plane.samples[start..start + size].copy_from_slice(&row[..size]);
    }
}
