//! Inter prediction (specification 8.5.2), written from the specification's process, for blocks
//! of 8x8 and larger predicting from one reference of the frame's own size: the motion vector
//! clamped near the frame, then a horizontal and a vertical pass of the 8-tap filter over the
//! reference, whose samples past its visible edges repeat the edge samples.

use vp9e_core::block::BlockSize;
use vp9e_core::header::InterpFilter;
use vp9e_core::modes::Mv;
use vp9e_core::tables::filter::SUBPEL_FILTERS;

use crate::encoder::{Layout, Picture};
use crate::sample::Sample;

/// `INTERP_EXTEND`: how far past a block, in samples, the filter taps reach.
const INTERP_EXTEND: isize = 4;

/// The eight taps of `kernel` applied to `samples`, rounded off by 7 bits (`Round2(sum, 7)`) and
/// clipped to a sample.
fn filtered<S: Sample>(kernel: &[i16; 8], samples: impl Fn(isize) -> i32) -> S {
    let sum: i32 = (0..8)
        .map(|t| i32::from(kernel[t]) * samples(t.cast_signed()))
        .sum();
    S::clip(i64::from((sum + 64) >> 7))
}

/// Predicts every plane of the block of `size` at `(mi_row, mi_col)` from `reference`,
/// displaced by `mv`, with the frame-level `filter` (not `Switchable`), writing the prediction
/// into `dst`.
///
/// The whole block is predicted, including any part past the frame's edge: intra blocks read the
/// frame being coded up to the edge of its last mode-info unit.
#[expect(
    clippy::too_many_arguments,
    reason = "the block, where it is, and how it predicts"
)]
pub fn predict_inter<S: Sample>(
    dst: &mut Picture<S>,
    reference: &Picture<S>,
    layout: &Layout,
    mi_row: usize,
    mi_col: usize,
    size: BlockSize,
    mv: Mv,
    filter: InterpFilter,
) {
    let kernels = &SUBPEL_FILTERS[filter as usize];
    let (bw, bh) = size.mi_dimensions();
    let (bw, bh) = (bw as usize, bh as usize);
    for plane in 0..3 {
        // 4:2:0: chroma is subsampled both ways.
        let s = usize::from(plane > 0);
        let (w, h) = ((bw * 8) >> s, (bh * 8) >> s);
        let (x, y) = ((mi_col * 8) >> s, (mi_row * 8) >> s);

        // 8.5.2.2: the vector in sixteenths of this plane's samples, kept within the block's own
        // size plus the filter's reach of the frame's edges.
        let clamp = |v: i16, mi: usize, mi_count: usize, extent: usize| {
            let to_start = (-(mi * 8 * 16).cast_signed()) >> s;
            let to_end =
                ((mi_count.cast_signed() - extent.cast_signed() - mi.cast_signed()) * 8 * 16) >> s;
            let spel_start = (INTERP_EXTEND + ((extent * 8) >> s).cast_signed()) << 4;
            let spel_end = spel_start - 16;
            ((2 * isize::from(v)) >> s).clamp(to_start - spel_start, to_end + spel_end)
        };
        // 8.5.2.3, for a reference of the frame's size: a step of one sample.
        let start_x = (x.cast_signed() << 4) + clamp(mv.col, mi_col, layout.mi_cols, bw);
        let start_y = (y.cast_signed() << 4) + clamp(mv.row, mi_row, layout.mi_rows, bh);

        // 8.5.2.4.
        let (ref_w, ref_h) = reference.plane_size(plane);
        let (last_x, last_y) = (ref_w.cast_signed() - 1, ref_h.cast_signed() - 1);
        let (src, src_stride) = (&reference.planes[plane], reference.strides[plane]);
        let sample = |row: isize, col: isize| {
            let at = row.clamp(0, last_y).unsigned_abs() * src_stride
                + col.clamp(0, last_x).unsigned_abs();
            src[at].value()
        };
        let kernel_x = &kernels[(start_x & 15).unsigned_abs()];
        let kernel_y = &kernels[(start_y & 15).unsigned_abs()];
        let (col0, row0) = ((start_x >> 4) - 3, (start_y >> 4) - 3);
        let mut intermediate = std::vec![S::default(); (h + 7) * w];
        for r in 0..h + 7 {
            for c in 0..w {
                let col = col0 + c.cast_signed();
                intermediate[r * w + c] =
                    filtered(kernel_x, |t| sample(row0 + r.cast_signed(), col + t));
            }
        }
        let dst_stride = dst.strides[plane];
        for r in 0..h {
            for c in 0..w {
                dst.planes[plane][(y + r) * dst_stride + x + c] = filtered(kernel_y, |t| {
                    intermediate[(r + t.unsigned_abs()) * w + c].value()
                });
            }
        }
    }
}

/// `picture` moved as a whole by `mv`: every 64x64 block of a new picture predicted from it with
/// `mv` and `filter`, its padding then edge-extended as a source's is. Content that comes from
/// inside the frame matches its source exactly, so the motion is known to the eighth of a sample.
pub fn translate<S: Sample>(picture: &Picture<S>, mv: Mv, filter: InterpFilter) -> Picture<S> {
    let layout = Layout::new(
        picture.width,
        picture.height,
        0,
        vp9e_core::compressed::TxMode::Allow32x32,
    );
    let mut out = Picture::new(picture.width, picture.height, S::default());
    for mi_row in (0..layout.mi_rows).step_by(8) {
        for mi_col in (0..layout.mi_cols).step_by(8) {
            predict_inter(
                &mut out,
                picture,
                &layout,
                mi_row,
                mi_col,
                BlockSize::B64x64,
                mv,
                filter,
            );
        }
    }
    out.extend_edges();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use vp9e_core::compressed::TxMode;

    fn picture(width: usize, height: usize) -> Picture {
        let mut p = Picture::new(width, height, 0);
        for plane in 0..3 {
            let (w, h) = p.plane_size(plane);
            for y in 0..h {
                for x in 0..w {
                    p.planes[plane][y * p.strides[plane] + x] = ((x * 7 + y * 13) % 251) as u8;
                }
            }
        }
        p
    }

    #[test]
    fn whole_sample_vectors_copy_the_reference() {
        let reference = picture(64, 64);
        let layout = Layout::new(64, 64, 0, TxMode::Allow32x32);
        let mut dst = Picture::new(64, 64, 0);
        // Two samples right and one down in luma, one right and a half down in chroma.
        let mv = Mv { row: 8, col: 16 };
        predict_inter(
            &mut dst,
            &reference,
            &layout,
            2,
            2,
            BlockSize::B16x16,
            mv,
            InterpFilter::Sharp,
        );
        for y in 16..32 {
            for x in 16..32 {
                assert_eq!(
                    dst.planes[0][y * 64 + x],
                    reference.planes[0][(y + 1) * 64 + x + 2]
                );
            }
        }
        for y in 8..16 {
            for x in 8..16 {
                assert_eq!(dst.planes[1][y * 32 + x], {
                    // Half a chroma sample down: the sharp filter's middle phase.
                    let k = &SUBPEL_FILTERS[InterpFilter::Sharp as usize][8];
                    let sum: i32 = (0..8)
                        .map(|t| {
                            i32::from(k[t])
                                * i32::from(reference.planes[1][(y + t - 3) * 32 + x + 1])
                        })
                        .sum();
                    u8::clip(i64::from((sum + 64) >> 7))
                });
            }
        }
    }

    #[test]
    fn samples_past_the_reference_repeat_its_edges() {
        // 20x12 visible: the block at the bottom-right reads past both edges.
        let reference = picture(20, 12);
        let layout = Layout::new(20, 12, 0, TxMode::Allow32x32);
        let mut dst = Picture::new(20, 12, 0);
        let mv = Mv { row: 40, col: 64 };
        predict_inter(
            &mut dst,
            &reference,
            &layout,
            0,
            2,
            BlockSize::B8x8,
            mv,
            InterpFilter::Regular,
        );
        // Luma (x, y) reads (x + 8, y + 5), clamped to (19, 11).
        for y in 0..8 {
            for x in 16..24 {
                let (rx, ry) = ((x + 8).min(19), (y + 5).min(11));
                assert_eq!(dst.planes[0][y * 64 + x], reference.planes[0][ry * 64 + rx]);
            }
        }
    }

    #[test]
    fn vectors_far_outside_predict_the_nearest_edge() {
        let reference = picture(40, 40);
        let layout = Layout::new(40, 40, 0, TxMode::Allow32x32);
        let (mut near, mut far) = (Picture::new(40, 40, 0), Picture::new(40, 40, 0));
        // 30 and 2000 samples to the left, a quarter sample down: every tap reads column 0, so
        // each row of the prediction is one value, the clamp or not.
        for (dst, col) in [(&mut near, -240), (&mut far, -16000)] {
            let mv = Mv { row: 2, col };
            predict_inter(
                dst,
                &reference,
                &layout,
                1,
                1,
                BlockSize::B16x16,
                mv,
                InterpFilter::Smooth,
            );
        }
        for y in 8..24 {
            let row = &near.planes[0][y * 64 + 8..y * 64 + 24];
            assert!(row.iter().all(|&s| s == row[0]), "row {y}");
        }
        assert!(near == far);
    }
}
