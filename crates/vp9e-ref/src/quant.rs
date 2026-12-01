//! Quantization, ported from libvpx v1.17.0's realtime quantizer (`vp9_quantize_fp_c` and
//! `vp9_quantize_fp_32x32_c` in `vp9/encoder/vp9_quantize.c`, with the rounding and reciprocal
//! tables of `vp9_init_quantizer`; BSD licence, see `THIRD_PARTY_NOTICES`).

use vp9e_core::block::TxSize;
use vp9e_core::header::Quantization;
use vp9e_core::tables::quant::{AC_QLOOKUP, DC_QLOOKUP};

/// One plane's quantizer: the step sizes the decoder dequantizes with, and the encoder's rounding
/// offsets and reciprocals, each for DC then AC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Quantizer {
    pub dequant: [i32; 2],
    round: [i32; 2],
    quant: [i32; 2],
}

/// The quantizer of a plane at 8 bits, without segment adjustments.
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
        i32::from(DC_QLOOKUP[index(dc_delta)]),
        i32::from(AC_QLOOKUP[index(ac_delta)]),
    ];
    // qrounding_factor_fp: 48 for DC and 42 for AC, 64 at index 0.
    let factor = |i: usize| match (q.base_q_idx, i) {
        (0, _) => 64,
        (_, 0) => 48,
        _ => 42,
    };
    Quantizer {
        dequant,
        round: [0, 1].map(|i| (factor(i) * dequant[i]) >> 7),
        quant: [0, 1].map(|i| (1 << 16) / dequant[i]),
    }
}

/// Quantizes the `n0 * n0` coefficients of a transform block (raster order) into levels.
///
/// The decoder's 32x32 dequantization halves, so 32x32 levels are twice as fine, and
/// coefficients under a quarter step are dropped. The 16-bit clamp keeps every dequantized
/// value within the 16 bits the specification requires.
pub fn quantize(coefficients: &[i32], size: TxSize, q: &Quantizer, levels: &mut [i32]) {
    for (i, (level, &coeff)) in levels.iter_mut().zip(coefficients).enumerate() {
        let k = usize::from(i != 0);
        let abs = coeff.saturating_abs();
        let magnitude = if size == TxSize::Tx32x32 {
            if abs >= q.dequant[k] >> 2 {
                (abs.saturating_add((q.round[k] + 1) >> 1)
                    .clamp(-32768, 32767)
                    * q.quant[k])
                    >> 15
            } else {
                0
            }
        } else {
            (abs.saturating_add(q.round[k]).clamp(-32768, 32767) * q.quant[k]) >> 16
        };
        *level = if coeff < 0 { -magnitude } else { magnitude };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dequantized_levels_stay_within_16_bits_at_every_quantizer() {
        for base_q_idx in 0..=255u8 {
            let q = Quantization {
                base_q_idx,
                delta_q_y_dc: 0,
                delta_q_uv_dc: 0,
                delta_q_uv_ac: 0,
            };
            let quantizer = quantizer(&q, 0);
            for size in [TxSize::Tx4x4, TxSize::Tx32x32] {
                let denominator = if size == TxSize::Tx32x32 { 2 } else { 1 };
                let coefficients = [i32::MAX / 2, i32::MIN / 2, 1 << 20, -(1 << 20)];
                let mut levels = [0i32; 4];
                quantize(&coefficients, size, &quantizer, &mut levels);
                for (i, &level) in levels.iter().enumerate() {
                    let step = i64::from(quantizer.dequant[usize::from(i != 0)]);
                    let dequantized = i64::from(level) * step / denominator;
                    assert!(
                        (-32768..=32767).contains(&dequantized),
                        "q {base_q_idx} {size:?}: {level}"
                    );
                    assert!(level.unsigned_abs() <= vp9e_core::tokens::MAX_LEVEL);
                }
            }
        }
    }
}
