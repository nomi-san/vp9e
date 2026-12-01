//! The quantizer's parameters: the step sizes the decoder dequantizes with, and the encoder's
//! rounding offsets and reciprocals, with the rounding factors of libvpx v1.17.0's
//! `vp9_init_quantizer` (`vp9/encoder/vp9_quantize.c`; BSD licence, see `THIRD_PARTY_NOTICES`).
//! The CPU reference quantizer and the GPU kernels take the same values.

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
