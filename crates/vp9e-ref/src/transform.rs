//! Inverse transforms and reconstruction, written from the specification's processes (8.6.2,
//! 8.7) step by step: the butterfly network of each 1D transform acts on an array `T`, and the 2D
//! transform runs it on the rows, then on the columns.
//!
//! The specification requires every value stored into `T`, and every dequantized coefficient, to
//! fit in 8 + BitDepth bits. A stream that breaks the requirement decodes differently on
//! different decoders (libvpx truncates to 16 bits at 8 bits per sample), so the reference
//! reports it instead of computing past it.

use vp9e_core::block::{TxSize, TxType};

/// Coefficients whose inverse transform breaks the specification's range requirements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NonConformant;

/// `cos64_lookup`: round(16384 * cos(angle * pi / 64)) for angle 0..=32.
const COS64: [i64; 33] = [
    16384, 16364, 16305, 16207, 16069, 15893, 15679, 15426, 15137, 14811, 14449, 14053, 13623,
    13160, 12665, 12140, 11585, 11003, 10394, 9760, 9102, 8423, 7723, 7005, 6270, 5520, 4756, 3981,
    3196, 2404, 1606, 804, 0,
];

const SINPI_1_9: i64 = 5283;
const SINPI_2_9: i64 = 9929;
const SINPI_3_9: i64 = 13377;
const SINPI_4_9: i64 = 15212;

#[expect(clippy::cast_sign_loss, reason = "masked to 0..=127")]
fn cos64(angle: i64) -> i64 {
    let a = (angle & 127) as usize;
    match a {
        0..=32 => COS64[a],
        33..=64 => -COS64[64 - a],
        65..=96 => -COS64[a - 64],
        _ => COS64[128 - a],
    }
}

fn sin64(angle: i64) -> i64 {
    cos64(angle - 32)
}

fn round2(x: i64, n: u32) -> i64 {
    (x + (1 << (n - 1))) >> n
}

/// `Clip1` at 8 bits.
#[expect(clippy::cast_sign_loss, reason = "clamped to 0..=255")]
pub(crate) fn clip_pixel(value: i64) -> u8 {
    value.clamp(0, 255) as u8
}

/// The bit reversal of the low `bits` bits of `x`.
fn brev(bits: u32, x: usize) -> usize {
    (0..bits).fold(0, |t, i| t | (((x >> i) & 1) << (bits - 1 - i)))
}

/// The arrays of the 1D processes, and whether everything stored so far was in range.
struct Butterflies {
    t: [i64; 32],
    /// The ADSTs' higher-precision intermediate array.
    s: [i64; 32],
    /// The largest magnitude 8 + BitDepth bits hold.
    max: i64,
    conformant: bool,
}

impl Butterflies {
    fn new(bit_depth: u32) -> Self {
        Self {
            t: [0; 32],
            s: [0; 32],
            max: (1 << (7 + bit_depth)) - 1,
            conformant: true,
        }
    }

    fn check(&mut self, value: i64) {
        self.conformant &= (-self.max - 1..=self.max).contains(&value);
    }

    fn store(&mut self, i: usize, value: i64) {
        self.check(value);
        self.t[i] = value;
    }

    /// `B(a, b, angle, flip)`: a rotation, then the exchange of the two outputs when `flip`.
    fn b(&mut self, a: usize, b: usize, angle: i64, flip: bool) {
        let (ta, tb) = (self.t[a], self.t[b]);
        let x = round2(ta * cos64(angle) - tb * sin64(angle), 14);
        let y = round2(ta * sin64(angle) + tb * cos64(angle), 14);
        let (x, y) = if flip { (y, x) } else { (x, y) };
        self.store(a, x);
        self.store(b, y);
    }

    /// `H(a, b, flip)`: the sum and the difference.
    fn h(&mut self, a: usize, b: usize, flip: bool) {
        let (a, b) = if flip { (b, a) } else { (a, b) };
        let (x, y) = (self.t[a], self.t[b]);
        self.store(a, x + y);
        self.store(b, x - y);
    }

    /// `SB(a, b, angle, flip)`: a rotation into `S`, without rounding.
    fn sb(&mut self, a: usize, b: usize, angle: i64, flip: bool) {
        let (ta, tb) = (self.t[a], self.t[b]);
        let x = ta * cos64(angle) - tb * sin64(angle);
        let y = ta * sin64(angle) + tb * cos64(angle);
        let (x, y) = if flip { (y, x) } else { (x, y) };
        self.s[a] = x;
        self.s[b] = y;
    }

    /// `SH(a, b)`: the rounded sum and difference of two `S` values, back into `T`.
    fn sh(&mut self, a: usize, b: usize) {
        let (x, y) = (self.s[a], self.s[b]);
        self.store(a, round2(x + y, 14));
        self.store(b, round2(x - y, 14));
    }

    /// 8.7.1.2 and 8.7.1.3: the inverse DCT of length `1 << n`, permutation included.
    fn idct(&mut self, n: u32) {
        let copy = self.t;
        for i in 0..1 << n {
            self.t[i] = copy[brev(n, i)];
        }
        self.idct_permuted(n);
    }

    fn idct_permuted(&mut self, n: u32) {
        let n0 = 1usize << n;
        let n1 = n0 >> 1;
        let n2 = n0 >> 2;
        let n3 = n0 >> 3;
        let k = n as usize;
        if n == 2 {
            self.b(0, 1, 16, true);
        } else {
            self.idct_permuted(n - 1);
        }
        for i in 0..n2 {
            self.b(n1 + i, n0 - 1 - i, 32 - brev(5, n1 + i) as i64, false);
        }
        if n >= 3 {
            for i in 0..n3 {
                for j in 0..2 {
                    self.h(n1 + 4 * i + 2 * j, n1 + 1 + 4 * i + 2 * j, j == 1);
                }
            }
        }
        if n == 5 {
            for i in 0..2 {
                for j in 0..2 {
                    let angle = 28 - 16 * i as i64 + 56 * j as i64;
                    self.b(
                        n0 - k + 3 - n2 * j - 4 * i,
                        n1 + k - 4 + n2 * j + 4 * i,
                        angle,
                        true,
                    );
                }
            }
            for i in 0..2 {
                for j in 0..4 {
                    self.h(n1 + n3 * j + i, n1 + n2 - 5 + n3 * j - i, j & 1 == 1);
                }
            }
        }
        if n >= 4 {
            for i in 0..=usize::from(n == 5) {
                for j in 0..2 {
                    let angle = 24 + 48 * j as i64;
                    self.b(
                        n0 - k + 2 - i - n2 * j,
                        n1 + k - 3 + i + n2 * j,
                        angle,
                        true,
                    );
                }
            }
            for i in 0..=2 * k - 7 {
                for j in 0..2 {
                    self.h(n1 + n2 * j + i, n1 + n2 - 1 + n2 * j - i, j & 1 == 1);
                }
            }
        }
        if n >= 3 {
            for i in 0..n3 {
                self.b(n0 - n3 - 1 - i, n1 + n3 + i, 16, true);
            }
        }
        for i in 0..n1 {
            self.h(i, n0 - 1 - i, false);
        }
    }

    /// 8.7.1.6.
    fn iadst4(&mut self) {
        let t = self.t;
        let s0 = SINPI_1_9 * t[0];
        let s1 = SINPI_2_9 * t[0];
        let s2 = SINPI_3_9 * t[1];
        let s3 = SINPI_4_9 * t[2];
        let s4 = SINPI_1_9 * t[2];
        let s5 = SINPI_2_9 * t[3];
        let s6 = SINPI_4_9 * t[3];
        let v = t[0] - t[2] + t[3];
        self.check(v);
        let s7 = SINPI_3_9 * v;
        let x0 = s0 + s3 + s5;
        let x1 = s1 - s4 - s6;
        let x2 = s7;
        let x3 = s2;
        self.store(0, round2(x0 + x3, 14));
        self.store(1, round2(x1 + x3, 14));
        self.store(2, round2(x2, 14));
        self.store(3, round2(x0 + x1 - x3, 14));
    }

    /// 8.7.1.4.
    fn adst_input_permutation(&mut self, n: u32) {
        let n0 = 1usize << n;
        let copy = self.t;
        for i in 0..n0 / 2 {
            self.t[2 * i] = copy[n0 - 1 - 2 * i];
            self.t[2 * i + 1] = copy[2 * i];
        }
    }

    /// 8.7.1.5.
    fn adst_output_permutation(&mut self, n: u32) {
        let copy = self.t;
        for a in 0..2 {
            for b in 0..2 {
                for c in 0..2 {
                    if n == 4 {
                        for d in 0..2 {
                            self.t[8 * a + 4 * b + 2 * c + d] =
                                copy[8 * (d ^ c) + 4 * (c ^ b) + 2 * (b ^ a) + a];
                        }
                    } else {
                        self.t[4 * a + 2 * b + c] = copy[4 * (c ^ b) + 2 * (b ^ a) + a];
                    }
                }
            }
        }
    }

    /// 8.7.1.7.
    fn iadst8(&mut self) {
        self.adst_input_permutation(3);
        for i in 0..4 {
            self.sb(2 * i, 1 + 2 * i, 30 - 8 * i as i64, true);
        }
        for i in 0..4 {
            self.sh(i, 4 + i);
        }
        for i in 0..2 {
            self.sb(4 + 3 * i, 5 + i, 24 - 16 * i as i64, true);
        }
        for i in 0..2 {
            self.sh(4 + i, 6 + i);
        }
        for i in 0..2 {
            self.h(i, 2 + i, false);
        }
        for i in 0..2 {
            self.b(2 + 4 * i, 3 + 4 * i, 16, true);
        }
        self.adst_output_permutation(3);
        for i in 0..4 {
            self.t[1 + 2 * i] = -self.t[1 + 2 * i];
        }
    }

    /// 8.7.1.8.
    fn iadst16(&mut self) {
        self.adst_input_permutation(4);
        for i in 0..8 {
            self.sb(2 * i, 1 + 2 * i, 31 - 4 * i as i64, true);
        }
        for i in 0..8 {
            self.sh(i, 8 + i);
        }
        for i in 0..4 {
            self.sb(8 + 2 * i, 9 + 2 * i, 28 - 16 * i as i64, true);
        }
        for i in 0..4 {
            self.sh(8 + i, 12 + i);
        }
        for i in 0..4 {
            self.h(i, 4 + i, false);
        }
        for i in 0..2 {
            for j in 0..2 {
                self.sb(4 + 8 * i + 3 * j, 5 + 8 * i + j, 24 - 16 * j as i64, true);
            }
        }
        for i in 0..2 {
            for j in 0..2 {
                self.sh(4 + 8 * j + i, 6 + 8 * j + i);
            }
        }
        for i in 0..2 {
            for j in 0..2 {
                self.h(8 * j + i, 2 + 8 * j + i, false);
            }
        }
        for i in 0..2 {
            for j in 0..2 {
                self.b(
                    2 + 4 * j + 8 * i,
                    3 + 4 * j + 8 * i,
                    48 + 64 * (i ^ j) as i64,
                    false,
                );
            }
        }
        self.adst_output_permutation(4);
        for i in 0..2 {
            for j in 0..2 {
                self.t[1 + 12 * j + 2 * i] = -self.t[1 + 12 * j + 2 * i];
            }
        }
    }

    /// 8.7.1.9.
    fn iadst(&mut self, n: u32) {
        match n {
            2 => self.iadst4(),
            3 => self.iadst8(),
            _ => self.iadst16(),
        }
    }

    /// 8.7.1.10.
    fn iwht(&mut self, shift: u32) {
        let mut a = self.t[0] >> shift;
        let mut c = self.t[1] >> shift;
        let mut d = self.t[2] >> shift;
        let mut b = self.t[3] >> shift;
        a += c;
        d -= b;
        let e = (a - d) >> 1;
        b = e - b;
        c = e - c;
        a -= b;
        d += c;
        self.t[0] = a;
        self.t[1] = b;
        self.t[2] = c;
        self.t[3] = d;
    }

    /// One row or column: 8.7.2's choice of process.
    fn inverse_1d(&mut self, n: u32, adst: bool, lossless: bool, shift: u32) {
        if lossless {
            self.iwht(shift);
        } else if adst {
            self.iadst(n);
        } else {
            self.idct(n);
        }
    }
}

/// The 8.7.2 2D inverse transform of the `n0 * n0` dequantized coefficients in `block`, raster
/// order, in place.
pub fn inverse_transform_2d(
    block: &mut [i64],
    size: TxSize,
    tx_type: TxType,
    lossless: bool,
    bit_depth: u32,
) -> Result<(), NonConformant> {
    let n = size.log2();
    let n0 = size.width();
    let mut bf = Butterflies::new(bit_depth);
    for i in 0..n0 {
        bf.t[..n0].copy_from_slice(&block[i * n0..(i + 1) * n0]);
        bf.inverse_1d(n, tx_type.adst_rows(), lossless, 2);
        block[i * n0..(i + 1) * n0].copy_from_slice(&bf.t[..n0]);
    }
    for j in 0..n0 {
        for i in 0..n0 {
            bf.t[i] = block[i * n0 + j];
        }
        bf.inverse_1d(n, tx_type.adst_columns(), lossless, 0);
        for i in 0..n0 {
            block[i * n0 + j] = if lossless {
                bf.t[i]
            } else {
                round2(bf.t[i], (n + 2).min(6))
            };
        }
    }
    if bf.conformant {
        Ok(())
    } else {
        Err(NonConformant)
    }
}

/// The 8.6.2 reconstruct process: dequantizes `levels` (the `n0 * n0` coefficient levels of one
/// transform block in raster order) with `dc_q` and `ac_q`, inverse transforms them, and adds the
/// residual to the prediction in `dst`, rows `stride` apart, clipping to 8 bits. Levels that
/// break the specification's range requirements leave `dst` unchanged.
#[expect(
    clippy::too_many_arguments,
    reason = "the specification's inputs, one to one"
)]
pub fn reconstruct(
    levels: &[i32],
    size: TxSize,
    tx_type: TxType,
    lossless: bool,
    dc_q: i32,
    ac_q: i32,
    dst: &mut [u8],
    stride: usize,
) -> Result<(), NonConformant> {
    let n0 = size.width();
    let denominator = if size == TxSize::Tx32x32 { 2 } else { 1 };
    let max = (1i64 << 15) - 1;
    let mut conformant = true;
    let mut block = [0i64; 32 * 32];
    let block = &mut block[..n0 * n0];
    for (i, (d, &level)) in block.iter_mut().zip(levels).enumerate() {
        let q = if i == 0 { dc_q } else { ac_q };
        // `/` truncates toward zero, as the specification's division does.
        *d = i64::from(level) * i64::from(q) / denominator;
        conformant &= (-max - 1..=max).contains(d);
    }
    if !conformant {
        return Err(NonConformant);
    }
    inverse_transform_2d(block, size, tx_type, lossless, 8)?;
    for i in 0..n0 {
        for j in 0..n0 {
            let p = &mut dst[i * stride + j];
            *p = clip_pixel(i64::from(*p) + block[i * n0 + j]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streams::Rng;
    use std::f64::consts::PI;

    /// Runs one 1D inverse transform of length `1 << n` on `input`.
    fn inverse_1d(input: &[i64], n: u32, adst: bool) -> Vec<i64> {
        let mut bf = Butterflies::new(8);
        bf.t[..input.len()].copy_from_slice(input);
        bf.inverse_1d(n, adst, false, 0);
        assert!(bf.conformant);
        bf.t[..input.len()].to_vec()
    }

    /// Checks a 1D inverse transform against a float model over random inputs. Rounding at each
    /// butterfly stage makes the error grow with the length; an index or angle mistake makes it
    /// hundreds.
    fn check_against(n: u32, adst: bool, model: impl Fn(&[i64], usize) -> f64) {
        let mut rng = Rng::new(0x7472_616e + u64::from(n));
        let len = 1usize << n;
        let mut worst = 0f64;
        let mut total = 0f64;
        for _ in 0..2000 {
            let input: Vec<i64> = (0..len).map(|_| rng.below(1201) as i64 - 600).collect();
            let out = inverse_1d(&input, n, adst);
            for (i, &v) in out.iter().enumerate() {
                let e = (v as f64 - model(&input, i)).abs();
                worst = worst.max(e);
                total += e;
            }
        }
        let mean = total / (2000 * len) as f64;
        let n = f64::from(n);
        assert!(
            worst < 2.0 * (n - 1.0) && mean < 0.25 * n,
            "length {len}, adst {adst}: worst {worst}, mean {mean}"
        );
    }

    #[test]
    fn inverse_dct_matches_the_scaled_float_dct() {
        for n in 2..=5 {
            let len = 1usize << n;
            // sqrt(N / 2) times the orthonormal inverse DCT-II.
            let model = |x: &[i64], i: usize| {
                x.iter()
                    .enumerate()
                    .map(|(k, &v)| {
                        let scale = if k == 0 { 0.5f64.sqrt() } else { 1.0 };
                        v as f64
                            * scale
                            * (PI * (2 * i + 1) as f64 * k as f64 / (2 * len) as f64).cos()
                    })
                    .sum()
            };
            check_against(n, false, model);
        }
    }

    #[test]
    fn inverse_adst4_matches_the_scaled_float_dst_vii() {
        let model = |x: &[i64], i: usize| {
            x.iter()
                .enumerate()
                .map(|(k, &v)| {
                    v as f64
                        * (2.0 * 2f64.sqrt() / 3.0)
                        * (PI * (i + 1) as f64 * (2 * k + 1) as f64 / 9.0).sin()
                })
                .sum()
        };
        check_against(2, true, model);
    }

    #[test]
    fn inverse_adst8_and_16_match_the_float_dst_iv() {
        for n in 3..=4 {
            let len = 1usize << n;
            let model = |x: &[i64], i: usize| {
                x.iter()
                    .enumerate()
                    .map(|(k, &v)| {
                        v as f64
                            * (PI * (2 * i + 1) as f64 * (2 * k + 1) as f64 / (4 * len) as f64)
                                .sin()
                    })
                    .sum()
            };
            check_against(n, true, model);
        }
    }

    #[test]
    fn out_of_range_coefficients_are_reported() {
        let mut levels = [0i32; 16];
        levels[0] = 4000;
        let mut dst = [128u8; 16];
        // 4000 * 1336 does not fit in 16 bits.
        assert_eq!(
            reconstruct(
                &levels,
                TxSize::Tx4x4,
                TxType::DctDct,
                false,
                1336,
                1828,
                &mut dst,
                4
            ),
            Err(NonConformant)
        );
        levels[0] = 20;
        assert_eq!(
            reconstruct(
                &levels,
                TxSize::Tx4x4,
                TxType::DctDct,
                false,
                8,
                8,
                &mut dst,
                4
            ),
            Ok(())
        );
    }
}
