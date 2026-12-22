//! Quantization, ported from libvpx v1.17.0's realtime quantizer (`vp9_quantize_fp_c` and
//! `vp9_quantize_fp_32x32_c` in `vp9/encoder/vp9_quantize.c`; BSD licence, see
//! `THIRD_PARTY_NOTICES`). Its parameters come from `vp9e_core::quant`.

use vp9e_core::block::TxSize;
use vp9e_core::header::Profile;
pub use vp9e_core::quant::{Quantizer, inter_quantizer, quantizer};

/// Quantizes the `n0 * n0` coefficients of a transform block (raster order) of a frame of
/// `profile` into levels.
///
/// The decoder's 32x32 dequantization halves, so 32x32 levels are twice as fine, and
/// coefficients under a quarter step are dropped. At 8 bits the 16-bit clamp keeps every
/// dequantized value within the 16 bits the specification requires. At 10 bits libvpx has none
/// (`vp9_highbd_quantize_fp_c`), and what a residual gives stays within the 18 bits required there.
pub fn quantize(
    coefficients: &[i32],
    size: TxSize,
    q: &Quantizer,
    profile: Profile,
    levels: &mut [i32],
) {
    let limit = match profile {
        Profile::Zero => i64::from(i16::MAX),
        Profile::Two => i64::MAX,
    };
    for (i, (level, &coeff)) in levels.iter_mut().zip(coefficients).enumerate() {
        let k = usize::from(i != 0);
        let [dequant, round, quant] = [q.dequant[k], q.round[k], q.quant[k]].map(i64::from);
        let abs = i64::from(coeff).abs();
        let magnitude = if size == TxSize::Tx32x32 {
            if abs >= dequant >> 2 {
                ((abs + ((round + 1) >> 1)).min(limit) * quant) >> 15
            } else {
                0
            }
        } else {
            ((abs + round).min(limit) * quant) >> 16
        };
        let magnitude = i32::try_from(magnitude).unwrap_or(i32::MAX);
        *level = if coeff < 0 { -magnitude } else { magnitude };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fdct::forward_transform;
    use crate::sample::Sample;
    use vp9e_core::block::TxType;
    use vp9e_core::header::Quantization;
    use vp9e_core::tokens::max_level;

    /// The levels of `coefficients`, at every quantizer index, are levels the bitstream can carry,
    /// and dequantize to values of 8 + BitDepth bits.
    fn check_range(coefficients: &[i32], size: TxSize, profile: Profile) {
        let denominator = if size == TxSize::Tx32x32 { 2 } else { 1 };
        let limit = 1i64 << (7 + profile.bit_depth());
        let mut levels = vec![0i32; coefficients.len()];
        for base_q_idx in 0..=255u8 {
            let q = Quantization {
                base_q_idx,
                delta_q_y_dc: 0,
                delta_q_uv_dc: 0,
                delta_q_uv_ac: 0,
            };
            let quantizer = quantizer(&q, 0, profile);
            quantize(coefficients, size, &quantizer, profile, &mut levels);
            for (i, &level) in levels.iter().enumerate() {
                let step = i64::from(quantizer.dequant[usize::from(i != 0)]);
                let dequantized = i64::from(level) * step / denominator;
                let what = format!("{profile:?} q {base_q_idx} {size:?}: {level}");
                assert!((-limit..limit).contains(&dequantized), "{what}");
                assert!(level.unsigned_abs() <= max_level(profile), "{what}");
            }
        }
    }

    #[test]
    fn dequantized_levels_stay_within_16_bits_at_every_quantizer() {
        for size in [TxSize::Tx4x4, TxSize::Tx32x32] {
            let coefficients = [i32::MAX / 2, i32::MIN / 2, 1 << 20, -(1 << 20)];
            check_range(&coefficients, size, Profile::Zero);
        }
    }

    /// At 10 bits nothing clamps the levels, so this holds for the largest coefficients residuals
    /// give. A coefficient is largest for the residual that has its basis function's signs at full
    /// scale, and the largest of all are those of basis functions of one magnitude throughout: the
    /// DC's, and those half way up each axis, whose signs go + - - + + - - + and so on.
    #[test]
    fn ten_bit_residuals_dequantize_within_18_bits_without_a_clamp() {
        for size in [
            TxSize::Tx4x4,
            TxSize::Tx8x8,
            TxSize::Tx16x16,
            TxSize::Tx32x32,
        ] {
            let n = size.width();
            let half_way = |i: usize| if matches!(i % 4, 0 | 3) { 1 } else { -1 };
            for pattern in 0..8 {
                let residual: Vec<i32> = (0..n * n)
                    .map(|i| {
                        let across = if pattern & 1 == 0 { 1 } else { half_way(i % n) };
                        let down = if pattern & 2 == 0 { 1 } else { half_way(i / n) };
                        let sign = if pattern & 4 == 0 { 1 } else { -1 };
                        sign * across * down * i32::from(u16::clip(i64::MAX))
                    })
                    .collect();
                let mut coefficients = vec![0i32; n * n];
                forward_transform(&residual, n, size, TxType::DctDct, false, &mut coefficients);
                // The scaled orthonormal transform's largest value, but for its rounding.
                let largest = coefficients.iter().map(|c| c.abs()).max().unwrap();
                let bound = 1023 * [32, 64, 128, 128][size as usize];
                assert!(
                    (bound - 16..=bound).contains(&largest),
                    "{size:?} pattern {pattern}: {largest} for {bound}"
                );
                check_range(&coefficients, size, Profile::Two);
            }
        }
    }
}
