//! Quantization, ported from libvpx v1.17.0's realtime quantizer (`vp9_quantize_fp_c` and
//! `vp9_quantize_fp_32x32_c` in `vp9/encoder/vp9_quantize.c`; BSD licence, see
//! `THIRD_PARTY_NOTICES`). Its parameters come from `vp9e_core::quant`.

use vp9e_core::block::TxSize;
pub use vp9e_core::quant::{Quantizer, inter_quantizer, quantizer};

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
    use vp9e_core::header::Quantization;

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
