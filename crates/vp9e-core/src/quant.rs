//! The quantizer's parameters: the step sizes the decoder dequantizes with, and the encoder's
//! rounding offsets and reciprocals, with the rounding factors of libvpx v1.17.0's
//! `vp9_init_quantizer` (`vp9/encoder/vp9_quantize.c`; BSD licence, see `THIRD_PARTY_NOTICES`).
//! The CPU reference quantizer and the GPU kernels take the same values. Inter blocks round their
//! AC levels down further at coarse quantizers ([`inter_quantizer`]).

use crate::block::TxSize;
use crate::header::Quantization;
use crate::tables::quant::{AC_QLOOKUP, DC_QLOOKUP};

/// One plane's quantizer, each value for DC then AC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Quantizer {
    /// The step sizes (the specification's `dc_q` and `ac_q`).
    pub dequant: [i32; 2],
    /// Added to a coefficient's magnitude before it is scaled.
    pub round: [i32; 2],
    /// `2^16 / dequant`.
    pub quant: [i32; 2],
}

fn lookup(table: &[i16; 256], index: usize) -> i32 {
    table.get(index).map_or(0, |&step| i32::from(step))
}

/// The quantizer of a plane (0 luma, 1 and 2 chroma) at 8 bits, without segment adjustments.
pub fn quantizer(q: &Quantization, plane: usize) -> Quantizer {
    let index = |delta: i8| {
        usize::from(q.base_q_idx)
            .saturating_add_signed(isize::from(delta))
            .min(255)
    };
    let (dc_delta, ac_delta) = if plane == 0 {
        (q.delta_q_y_dc, 0)
    } else {
        (q.delta_q_uv_dc, q.delta_q_uv_ac)
    };
    let dequant = [
        lookup(&DC_QLOOKUP, index(dc_delta)),
        lookup(&AC_QLOOKUP, index(ac_delta)),
    ];
    // qrounding_factor_fp: 48 for DC and 42 for AC, 64 at index 0.
    let factor = |i: usize| match (q.base_q_idx, i) {
        (0, _) => 64,
        (_, 0) => 48,
        _ => 42,
    };
    let [dc, ac] = dequant;
    Quantizer {
        dequant,
        round: [(factor(0) * dc) >> 7, (factor(1) * ac) >> 7],
        quant: [(1 << 16) / dc.max(1), (1 << 16) / ac.max(1)],
    }
}

/// The rounding factor, in 128ths of the step, of the AC levels of an inter block's transforms at
/// coarse quantizers (D299-D305): libvpx's 42 starts a level of 1 at 0.67 of the step, 14 at 0.89, a
/// wider dead zone. Games took 5% fewer bits for the same quality at constant quantizers, 3.4% at
/// constant bitrates, with 9% better colour; 21 and 28 gained less. Blocks coded in 4x4 luma
/// transforms, those of few colours (text and interface), keep libvpx's rounding: screen content
/// lost 1-5% where they did not. So do the blocks of a superblock whose source is unchanged: their
/// refinement codes small corrections, which the dead zone drops (a still screen sharpened
/// 0.4-0.6 dB slower).
pub const INTER_AC_ROUND: i32 = 14;

/// The AC steps between which the inter blocks' rounding falls from libvpx's 42 to
/// [`INTER_AC_ROUND`], linearly: those of quantizer indices 40 and 100. At the finest quantizers a
/// constant bitrate codes desktop content with bits to spare, where a wider dead zone only drops
/// quality (D301: chroma 1.5-2 dB at 4-16 Mbps).
pub const INTER_ROUND_STEPS: [i32; 2] = [47, 112];

/// The inter blocks' rounding factor at AC step `step`.
fn inter_ac_factor(step: i32) -> i32 {
    let [fine, coarse] = INTER_ROUND_STEPS;
    if step <= fine {
        42
    } else if step >= coarse {
        INTER_AC_ROUND
    } else {
        42 - (42 - INTER_AC_ROUND) * (step - fine) / (coarse - fine)
    }
}

/// `q` as an inter block whose luma transforms are `luma` quantizes with it, in every plane, in a
/// superblock whose source is `unchanged` since the previous frame or not: AC at [`inter_ac_factor`]
/// of its step, but where they are 4x4 or it is unchanged. Index 0, whose rounding differs, is never
/// coded.
pub fn inter_quantizer(q: Quantizer, luma: TxSize, unchanged: bool) -> Quantizer {
    if luma == TxSize::Tx4x4 || unchanged {
        return q;
    }
    Quantizer {
        round: [
            q.round[0],
            (inter_ac_factor(q.dequant[1]) * q.dequant[1]) >> 7,
        ],
        ..q
    }
}

#[cfg(test)]
mod tests {
    use std::format;

    use super::*;

    /// Inter blocks round AC as libvpx does up to the AC step of index 40, at [`INTER_AC_ROUND`] from
    /// that of index 100, and between them never finer than libvpx, ever coarser with the step; blocks
    /// in 4x4 luma transforms or unchanged superblocks keep libvpx's rounding, and DC and the steps are
    /// kept. From index 100 a
    /// coefficient of 0.75 of the AC step, a level of 1 at libvpx's rounding, quantizes to 0 (as the
    /// CPU reference's quantizer does below 32x32).
    #[test]
    fn inter_blocks_round_ac_down_but_in_luma_4x4() {
        assert_eq!(INTER_ROUND_STEPS, [40, 100].map(|i| lookup(&AC_QLOOKUP, i)));
        let level = |q: &Quantizer| ((q.dequant[1] * 3 / 4 + q.round[1]) * q.quant[1]) >> 16;
        let sizes = [
            TxSize::Tx4x4,
            TxSize::Tx8x8,
            TxSize::Tx16x16,
            TxSize::Tx32x32,
        ];
        let mut last = 42;
        for base_q_idx in 1..=255u8 {
            let at = Quantization {
                base_q_idx,
                delta_q_y_dc: 0,
                delta_q_uv_dc: 0,
                delta_q_uv_ac: 0,
            };
            for plane in 0..3 {
                let q = quantizer(&at, plane);
                for (size, unchanged) in sizes.into_iter().flat_map(|s| [(s, false), (s, true)]) {
                    let inter = inter_quantizer(q, size, unchanged);
                    let kept = size == TxSize::Tx4x4 || unchanged;
                    let what =
                        format!("q {base_q_idx} plane {plane} luma {size:?} unchanged {unchanged}");
                    assert_eq!(
                        (inter.dequant, inter.quant, inter.round[0]),
                        (q.dequant, q.quant, q.round[0]),
                        "{what}"
                    );
                    assert!(inter.round[1] <= q.round[1], "{what}");
                    if kept || base_q_idx <= 40 {
                        assert_eq!(inter, q, "{what}");
                    } else if base_q_idx >= 100 {
                        assert_eq!((level(&q), level(&inter)), (1, 0), "{what}");
                    }
                }
            }
            let factor = inter_ac_factor(lookup(&AC_QLOOKUP, usize::from(base_q_idx)));
            assert!(factor <= last, "q {base_q_idx}: {factor} after {last}");
            last = factor;
        }
        assert_eq!(last, INTER_AC_ROUND);
    }
}
