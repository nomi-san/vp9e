//! The loop filter (specification 8.8), written from the specification's process. After a frame
//! is reconstructed, the edges of its blocks and transform blocks are smoothed where the samples
//! on both sides differ little enough to be coding artefacts. The filtered frame is what a decoder
//! outputs, and what later frames predict from.
//!
//! Superblocks go in raster order, and within each, plane by plane, the vertical edges and then
//! the horizontal ones, edge after edge from the left or the top. The order matters: many samples
//! are filtered more than once.
//!
//! A skipped inter block's transform edges are left alone. libvpx's decoder also counts as skipped
//! an inter block of 8x8 or larger that codes no nonzero coefficient, which the specification does
//! not; the encoders mark a block skipped exactly when it has no nonzero level, so the two agree.

use vp9e_core::block::{BlockSize, TxSize};
use vp9e_core::header::{LoopFilter, SegmentData};
use vp9e_core::modes::{BlockInfo, InterMode, Prediction};

use crate::encoder::{Layout, Picture};

/// MAX_LOOP_FILTER.
const MAX_LEVEL: i32 = 63;

/// The decoder's loop filter adjustments by reference and by mode, which persist from frame to
/// frame: `setup_past_independence` sets them, and a frame's header may change them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Deltas {
    /// For intra, LAST, GOLDEN and ALTREF blocks.
    pub ref_deltas: [i8; 4],
    /// For ZEROMV and intra blocks, and for the other inter blocks.
    pub mode_deltas: [i8; 2],
}

impl Deltas {
    /// What `setup_past_independence` sets, as key frames do.
    pub const DEFAULT: Self = Self {
        ref_deltas: [1, 0, -1, -1],
        mode_deltas: [0, 0],
    };

    /// Takes the changes a frame's header makes.
    pub fn update(&mut self, lf: &LoopFilter) {
        let Some(changes) = lf.deltas else { return };
        for (delta, change) in self.ref_deltas.iter_mut().zip(changes.ref_deltas) {
            *delta = change.unwrap_or(*delta);
        }
        for (delta, change) in self.mode_deltas.iter_mut().zip(changes.mode_deltas) {
            *delta = change.unwrap_or(*delta);
        }
    }
}

/// The filter level of each segment, reference (intra, LAST, GOLDEN, ALTREF) and mode type (0
/// for intra modes and ZEROMV, 1 for the other inter modes): the specification's LvlLookup.
pub type Levels = [[[u8; 2]; 4]; 8];

/// The frame's [`Levels`] (8.8.1), from its header's loop filter, the adjustments in force after
/// that header ([`Deltas::update`]), and, when segmentation is on, the segment features in force.
/// A frame level of 0 turns the filter off, whatever the adjustments.
pub fn levels(lf: &LoopFilter, deltas: &Deltas, segments: Option<&SegmentData>) -> Levels {
    let mut out = [[[0u8; 2]; 4]; 8];
    if lf.level == 0 {
        return out;
    }
    let level = i32::from(lf.level);
    let shift = level >> 5;
    let clip = |v: i32| u8::try_from(v.clamp(0, MAX_LEVEL)).unwrap_or(0);
    for (segment, lookup) in out.iter_mut().enumerate() {
        let alt = segments.and_then(|s| Some((s.absolute, s.features[segment].alt_lf?)));
        let lvl_seg = match alt {
            Some((true, value)) => i32::from(value).clamp(0, MAX_LEVEL),
            Some((false, delta)) => (level + i32::from(delta)).clamp(0, MAX_LEVEL),
            None => level,
        };
        *lookup = [[clip(lvl_seg); 2]; 4];
        if lf.deltas.is_some() {
            let ref_delta = |r: usize| i32::from(deltas.ref_deltas[r]) << shift;
            lookup[0][0] = clip(lvl_seg + ref_delta(0));
            for (r, by_mode) in lookup.iter_mut().enumerate().skip(1) {
                for (m, lvl) in by_mode.iter_mut().enumerate() {
                    *lvl =
                        clip(lvl_seg + ref_delta(r) + (i32::from(deltas.mode_deltas[m]) << shift));
                }
            }
        }
    }
    out
}

/// Filters `picture`, the reconstruction of a frame of `grid`'s blocks, in place (8.8). The
/// blocks' transform sizes are the largest `layout`'s transform mode allows.
pub fn loop_filter(
    picture: &mut Picture,
    grid: &[BlockInfo],
    layout: &Layout,
    levels: &Levels,
    sharpness: u8,
) {
    for row in (0..layout.mi_rows).step_by(8) {
        for col in (0..layout.mi_cols).step_by(8) {
            for plane in 0..3 {
                for vertical in [true, false] {
                    let at = Superblock {
                        row,
                        col,
                        plane,
                        vertical,
                    };
                    filter_superblock(picture, grid, layout, levels, sharpness, &at);
                }
            }
        }
    }
}

/// One pass of 8.8.2: the edges of one direction in one plane of a superblock.
struct Superblock {
    row: usize,
    col: usize,
    plane: usize,
    /// Pass 0, the vertical edges, filtered across them horizontally; otherwise pass 1.
    vertical: bool,
}

fn filter_superblock(
    picture: &mut Picture,
    grid: &[BlockInfo],
    layout: &Layout,
    levels: &Levels,
    sharpness: u8,
    sb: &Superblock,
) {
    let (mi_rows, mi_cols) = (layout.mi_rows, layout.mi_cols);
    let (sub_x, sub_y) = if sb.plane == 0 { (0, 0) } else { (1, 1) };
    // `sub` across the edges; the edges are `edge_len` samples long.
    let (sub, edge_len) = if sb.vertical {
        (sub_x, 64 >> sub_y)
    } else {
        (sub_y, 64 >> sub_x)
    };
    for edge in 0..(16 >> sub) {
        for i in 0..edge_len {
            // Luma coordinates.
            let (x, y) = if sb.vertical {
                (sb.col * 8 + edge * (4 << sub_x), sb.row * 8 + (i << sub_y))
            } else {
                (sb.col * 8 + (i << sub_x), sb.row * 8 + edge * (4 << sub_y))
            };
            let on_screen = x < 8 * mi_cols
                && y < 8 * mi_rows
                && !(sb.vertical && x == 0)
                && !(!sb.vertical && y == 0);
            if !on_screen {
                continue;
            }
            let loop_col = ((x >> 3) >> sub_x) << sub_x;
            let loop_row = ((y >> 3) >> sub_y) << sub_y;
            let block = &grid[loop_row * mi_cols + loop_col];
            let tx = layout.tx_mode.tx_size(block.size);
            let tx_sz = if sb.plane > 0 {
                block.size.uv_tx_size(tx)
            } else {
                tx
            };
            let sb_size = if sub == 0 || block.size as u8 > BlockSize::B16x16 as u8 {
                block.size
            } else {
                BlockSize::B16x16
            };
            let (w8, h8) = sb_size.mi_dimensions();
            let is_block_edge = if sb.vertical {
                x % (8 * w8 as usize) == 0
            } else {
                y % (8 * h8 as usize) == 0
            };
            let is_tx_edge = if !sb.vertical
                && sub_x == 1
                && mi_cols % 2 == 1
                && edge % 2 == 1
                && x + 8 >= mi_cols * 8
            {
                false
            } else {
                edge % (1 << tx_sz as usize) == 0
            };
            let is_intra = matches!(block.prediction, Prediction::Intra { .. });
            let apply = is_block_edge || (is_tx_edge && (is_intra || !block.skip));
            let lvl = level_of(levels, block);
            if !apply || lvl == 0 {
                continue;
            }
            let size = filter_size(
                tx_sz,
                edge % 8 == 0,
                sb.vertical,
                x,
                y,
                sub_x,
                mi_rows,
                mi_cols,
            );
            let strength = Strength::new(lvl, sharpness);
            let stride = picture.strides[sb.plane];
            let line = Line {
                start: (y >> sub_y) * stride + (x >> sub_x),
                step: if sb.vertical { 1 } else { stride.cast_signed() },
            };
            filter_line(&mut picture.planes[sb.plane], &line, &strength, size);
        }
    }
}

/// The filter level of a block (8.8.4).
fn level_of(levels: &Levels, block: &BlockInfo) -> u8 {
    let (reference, mode_type) = match block.prediction {
        Prediction::Intra { .. } => (0, 0),
        // RefFrame numbers intra 0, LAST 1, GOLDEN 2 and ALTREF 3, as the levels do.
        Prediction::Inter {
            reference, mode, ..
        } => (reference as usize, usize::from(mode != InterMode::Zero)),
    };
    levels[usize::from(block.segment_id)][reference][mode_type]
}

/// The widest filter an edge may take (8.8.3): 4x4 transforms filter as 8x8 on 32-sample
/// boundaries, 32x32 as 16x16, and chroma's widest stays inside the frame.
#[expect(
    clippy::too_many_arguments,
    reason = "the specification's inputs, one for one"
)]
fn filter_size(
    tx_sz: TxSize,
    is32_edge: bool,
    vertical: bool,
    x: usize,
    y: usize,
    sub: usize,
    mi_rows: usize,
    mi_cols: usize,
) -> TxSize {
    let base = if tx_sz == TxSize::Tx4x4 && is32_edge {
        TxSize::Tx8x8
    } else {
        tx_sz.min(TxSize::Tx16x16)
    };
    let last = if vertical {
        x >> 3 == mi_cols - 1
    } else {
        y >> 3 == mi_rows - 1
    };
    if sub == 1 && base == TxSize::Tx16x16 && last {
        TxSize::Tx8x8
    } else {
        base
    }
}

/// How strongly an edge is filtered (8.8.4).
struct Strength {
    limit: i32,
    blimit: i32,
    thresh: i32,
}

impl Strength {
    fn new(lvl: u8, sharpness: u8) -> Self {
        let lvl = i32::from(lvl);
        let shift = match sharpness {
            0 => 0,
            1..=4 => 1,
            _ => 2,
        };
        let limit = if sharpness > 0 {
            (lvl >> shift).clamp(1, 9 - i32::from(sharpness))
        } else {
            (lvl >> shift).max(1)
        };
        Self {
            limit,
            blimit: 2 * (lvl + 2) + limit,
            thresh: lvl >> 4,
        }
    }
}

/// The samples across one point of an edge: q0 at `start`, then q1, q2... `step` apart, p0 one
/// step before q0.
struct Line {
    start: usize,
    step: isize,
}

impl Line {
    /// The index of q`k`, or of p`-k - 1` for negative `k`.
    fn at(&self, k: isize) -> usize {
        self.start
            .checked_add_signed(k * self.step)
            .expect("the filter stays inside the plane")
    }
}

/// 8.8.5: the masks, then the narrow filter, the wide filter over 8 or the wide filter over 16.
fn filter_line(samples: &mut [u8], line: &Line, strength: &Strength, size: TxSize) {
    let s = |k: isize| i32::from(samples[line.at(k)]);
    let (q0, q1, q2, q3) = (s(0), s(1), s(2), s(3));
    let (p0, p1, p2, p3) = (s(-1), s(-2), s(-3), s(-4));
    let hev = (p1 - p0).abs() > strength.thresh || (q1 - q0).abs() > strength.thresh;
    let limit = strength.limit;
    let filter = (p3 - p2).abs() <= limit
        && (p2 - p1).abs() <= limit
        && (p1 - p0).abs() <= limit
        && (q1 - q0).abs() <= limit
        && (q2 - q1).abs() <= limit
        && (q3 - q2).abs() <= limit
        && (p0 - q0).abs() * 2 + (p1 - q1).abs() / 2 <= strength.blimit;
    if !filter {
        return;
    }
    let near = |a: i32, b: i32| (a - b).abs() <= 1;
    let flat = size >= TxSize::Tx8x8
        && near(p1, p0)
        && near(q1, q0)
        && near(p2, p0)
        && near(q2, q0)
        && near(p3, p0)
        && near(q3, q0);
    let flat2 = size >= TxSize::Tx16x16 && (4..8).all(|k| near(s(-k - 1), p0) && near(s(k), q0));
    if size == TxSize::Tx4x4 || !flat {
        narrow(samples, line, hev);
    } else if size == TxSize::Tx8x8 || !flat2 {
        wide(samples, line, 3);
    } else {
        wide(samples, line, 4);
    }
}

/// filter4_clamp: a signed 8-bit value.
fn clamp4(v: i32) -> i32 {
    v.clamp(-128, 127)
}

/// 8.8.5.2: one or two samples each side.
fn narrow(samples: &mut [u8], line: &Line, hev: bool) {
    let s = |k: isize| i32::from(samples[line.at(k)]) - 128;
    let (ps1, ps0, qs0, qs1) = (s(-2), s(-1), s(0), s(1));
    let filter = if hev { clamp4(ps1 - qs1) } else { 0 };
    let filter = clamp4(filter + 3 * (qs0 - ps0));
    let filter1 = clamp4(filter + 4) >> 3;
    let filter2 = clamp4(filter + 3) >> 3;
    let mut set = |k: isize, v: i32| {
        samples[line.at(k)] = u8::try_from(clamp4(v) + 128).expect("a sample");
    };
    set(0, qs0 - filter1);
    set(-1, ps0 + filter2);
    if !hev {
        let filter = (filter1 + 1) >> 1;
        set(1, qs1 - filter);
        set(-2, ps1 + filter);
    }
}

/// 8.8.5.3: a low-pass filter over 2^`log2_size` taps, the samples past the outermost ones
/// repeating them.
fn wide(samples: &mut [u8], line: &Line, log2_size: u32) {
    let n: isize = (1 << (log2_size - 1)) - 1;
    let s = |k: isize| i32::from(samples[line.at(k)]);
    let filtered: Vec<i32> = (-n..n)
        .map(|i| {
            let t = s(i) + (-n..=n).map(|j| s((i + j).clamp(-(n + 1), n))).sum::<i32>();
            (t + (1 << (log2_size - 1))) >> log2_size
        })
        .collect();
    for (i, value) in (-n..n).zip(filtered) {
        samples[line.at(i)] = u8::try_from(value).expect("a sample");
    }
}
