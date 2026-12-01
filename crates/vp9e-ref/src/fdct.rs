//! Forward transforms, ported from libvpx v1.17.0 (`vp9/encoder/vp9_dct.c` and
//! `vpx_dsp/fwd_txfm.c`; BSD licence, see `THIRD_PARTY_NOTICES`). The 1D transforms were
//! translated line by line; the 2D drivers follow `vp9_fht4x4_c`, `vp9_fht8x8_c`,
//! `vp9_fht16x16_c`, `vpx_fdct32x32_c` and `vp9_fwht4x4_c`.
//!
//! Forward transforms are the encoder's choice, not the bitstream's: these are libvpx's, scaled
//! so that the decoder's dequantized coefficients approximate them. Arithmetic is 64-bit, where
//! libvpx's is 32-bit; for 8-bit residuals no value comes near either limit, so the results are
//! the same.
// The translated functions keep libvpx's shape: every variable declared up front and assigned
// later, index loops, multiplications by negated constants, and indices such as `32 - 32`.
#![allow(
    unused_assignments,
    clippy::needless_range_loop,
    clippy::neg_multiply,
    clippy::identity_op,
    clippy::eq_op
)]

use vp9e_core::block::{TxSize, TxType};

const COSPI_1_64: i64 = 16364;
const COSPI_2_64: i64 = 16305;
const COSPI_3_64: i64 = 16207;
const COSPI_4_64: i64 = 16069;
const COSPI_5_64: i64 = 15893;
const COSPI_6_64: i64 = 15679;
const COSPI_7_64: i64 = 15426;
const COSPI_8_64: i64 = 15137;
const COSPI_9_64: i64 = 14811;
const COSPI_10_64: i64 = 14449;
const COSPI_11_64: i64 = 14053;
const COSPI_12_64: i64 = 13623;
const COSPI_13_64: i64 = 13160;
const COSPI_14_64: i64 = 12665;
const COSPI_15_64: i64 = 12140;
const COSPI_16_64: i64 = 11585;
const COSPI_17_64: i64 = 11003;
const COSPI_18_64: i64 = 10394;
const COSPI_19_64: i64 = 9760;
const COSPI_20_64: i64 = 9102;
const COSPI_21_64: i64 = 8423;
const COSPI_22_64: i64 = 7723;
const COSPI_23_64: i64 = 7005;
const COSPI_24_64: i64 = 6270;
const COSPI_25_64: i64 = 5520;
const COSPI_26_64: i64 = 4756;
const COSPI_27_64: i64 = 3981;
const COSPI_28_64: i64 = 3196;
const COSPI_29_64: i64 = 2404;
const COSPI_30_64: i64 = 1606;
const COSPI_31_64: i64 = 804;

const SINPI_1_9: i64 = 5283;
const SINPI_2_9: i64 = 9929;
const SINPI_3_9: i64 = 13377;
const SINPI_4_9: i64 = 15212;

/// `ROUND_POWER_OF_TWO(input, DCT_CONST_BITS)`.
fn fdct_round_shift(input: i64) -> i64 {
    (input + (1 << 13)) >> 14
}

fn dct_32_round(input: i64) -> i64 {
    fdct_round_shift(input)
}

fn half_round_shift(input: i64) -> i64 {
    (input + 1 + i64::from(input < 0)) >> 2
}

/// The forward transform of the `n0 * n0` residual block in `input`, rows `stride` apart, into
/// coefficients in raster order. Lossless blocks (4x4 only) use the Walsh-Hadamard transform.
pub fn forward_transform(
    input: &[i32],
    stride: usize,
    size: TxSize,
    tx_type: TxType,
    lossless: bool,
    output: &mut [i32],
) {
    let n = size.width();
    let mut out = [0i64; 32 * 32];
    let out = &mut out[..n * n];
    let sample = |row: usize, col: usize| i64::from(input[row * stride + col]);
    if lossless {
        fwht4x4(&sample, out);
    } else if size == TxSize::Tx32x32 {
        fdct32x32(&sample, out);
    } else {
        fht(&sample, n, tx_type, out);
    }
    for (o, &v) in output.iter_mut().zip(out.iter()) {
        *o = i32::try_from(v).unwrap_or(if v < 0 { i32::MIN } else { i32::MAX });
    }
}

type Transform1d = fn(&[i64], &mut [i64]);

/// `vp9_fht4x4_c`, `vp9_fht8x8_c` and `vp9_fht16x16_c`, whose DCT_DCT paths compute the same as
/// libvpx's separate `vpx_fdct*_c`.
fn fht(sample: &dyn Fn(usize, usize) -> i64, n: usize, tx_type: TxType, output: &mut [i64]) {
    let (dct, adst): (Transform1d, Transform1d) = match n {
        4 => (fdct4, fadst4),
        8 => (fdct8, fadst8),
        _ => (fdct16, fadst16),
    };
    let cols = if tx_type.adst_columns() { adst } else { dct };
    let rows = if tx_type.adst_rows() { adst } else { dct };
    let mut tmp = [0i64; 256];
    let mut temp_in = [0i64; 16];
    let mut temp_out = [0i64; 16];
    // Columns
    for i in 0..n {
        for j in 0..n {
            temp_in[j] = sample(j, i) * if n == 4 { 16 } else { 4 };
        }
        if n == 4 && i == 0 && temp_in[0] != 0 {
            temp_in[0] += 1;
        }
        cols(&temp_in[..n], &mut temp_out[..n]);
        for j in 0..n {
            tmp[j * n + i] = if n == 16 {
                (temp_out[j] + 1 + i64::from(temp_out[j] < 0)) >> 2
            } else {
                temp_out[j]
            };
        }
    }
    // Rows
    for i in 0..n {
        temp_in[..n].copy_from_slice(&tmp[i * n..(i + 1) * n]);
        rows(&temp_in[..n], &mut temp_out[..n]);
        for j in 0..n {
            output[j + i * n] = match n {
                4 => (temp_out[j] + 1) >> 2,
                8 => (temp_out[j] + i64::from(temp_out[j] < 0)) >> 1,
                _ => temp_out[j],
            };
        }
    }
}

/// `vpx_fdct32x32_c`.
fn fdct32x32(sample: &dyn Fn(usize, usize) -> i64, output: &mut [i64]) {
    let mut out = [0i64; 32 * 32];
    let mut temp_in = [0i64; 32];
    let mut temp_out = [0i64; 32];
    // Columns
    for i in 0..32 {
        for j in 0..32 {
            temp_in[j] = sample(j, i) * 4;
        }
        fdct32(&temp_in, &mut temp_out, false);
        for j in 0..32 {
            out[j * 32 + i] = (temp_out[j] + 1 + i64::from(temp_out[j] > 0)) >> 2;
        }
    }
    // Rows
    for i in 0..32 {
        temp_in.copy_from_slice(&out[i * 32..(i + 1) * 32]);
        fdct32(&temp_in, &mut temp_out, false);
        for j in 0..32 {
            output[j + i * 32] = (temp_out[j] + 1 + i64::from(temp_out[j] < 0)) >> 2;
        }
    }
}

/// `vp9_fwht4x4_c`: the 4-point Walsh-Hadamard transform, exactly inverted by the decoder's.
fn fwht4x4(sample: &dyn Fn(usize, usize) -> i64, output: &mut [i64]) {
    let mut tmp = [0i64; 16];
    for i in 0..4 {
        let mut a1 = sample(0, i);
        let mut b1 = sample(1, i);
        let mut c1 = sample(2, i);
        let mut d1 = sample(3, i);
        a1 += b1;
        d1 -= c1;
        let e1 = (a1 - d1) >> 1;
        b1 = e1 - b1;
        c1 = e1 - c1;
        a1 -= c1;
        d1 += b1;
        tmp[i] = a1;
        tmp[4 + i] = c1;
        tmp[8 + i] = d1;
        tmp[12 + i] = b1;
    }
    for i in 0..4 {
        let mut a1 = tmp[4 * i];
        let mut b1 = tmp[4 * i + 1];
        let mut c1 = tmp[4 * i + 2];
        let mut d1 = tmp[4 * i + 3];
        a1 += b1;
        d1 -= c1;
        let e1 = (a1 - d1) >> 1;
        b1 = e1 - b1;
        c1 = e1 - c1;
        a1 -= c1;
        d1 += b1;
        // UNIT_QUANT_FACTOR
        output[4 * i] = a1 * 4;
        output[4 * i + 1] = c1 * 4;
        output[4 * i + 2] = d1 * 4;
        output[4 * i + 3] = b1 * 4;
    }
}

// The 1D transforms, translated from libvpx.

fn fdct4(input: &[i64], output: &mut [i64]) {
    let mut step = [0i64; 4];
    let mut temp1: i64 = 0;
    let mut temp2: i64 = 0;

    step[0] = input[0] + input[3];
    step[1] = input[1] + input[2];
    step[2] = input[1] - input[2];
    step[3] = input[0] - input[3];

    temp1 = (step[0] + step[1]) * COSPI_16_64;
    temp2 = (step[0] - step[1]) * COSPI_16_64;
    output[0] = fdct_round_shift(temp1);
    output[2] = fdct_round_shift(temp2);
    temp1 = step[2] * COSPI_24_64 + step[3] * COSPI_8_64;
    temp2 = -step[2] * COSPI_8_64 + step[3] * COSPI_24_64;
    output[1] = fdct_round_shift(temp1);
    output[3] = fdct_round_shift(temp2);
}

fn fdct8(input: &[i64], output: &mut [i64]) {
    let mut s0: i64 = 0; // canbe16
    let mut s1: i64 = 0;
    let mut s2: i64 = 0;
    let mut s3: i64 = 0;
    let mut s4: i64 = 0;
    let mut s5: i64 = 0;
    let mut s6: i64 = 0;
    let mut s7: i64 = 0;
    let mut t0: i64 = 0; // needs32
    let mut t1: i64 = 0;
    let mut t2: i64 = 0;
    let mut t3: i64 = 0;
    let mut x0: i64 = 0; // canbe16
    let mut x1: i64 = 0;
    let mut x2: i64 = 0;
    let mut x3: i64 = 0;

    // stage 1
    s0 = input[0] + input[7];
    s1 = input[1] + input[6];
    s2 = input[2] + input[5];
    s3 = input[3] + input[4];
    s4 = input[3] - input[4];
    s5 = input[2] - input[5];
    s6 = input[1] - input[6];
    s7 = input[0] - input[7];

    // fdct4(step, step);
    x0 = s0 + s3;
    x1 = s1 + s2;
    x2 = s1 - s2;
    x3 = s0 - s3;
    t0 = (x0 + x1) * COSPI_16_64;
    t1 = (x0 - x1) * COSPI_16_64;
    t2 = x2 * COSPI_24_64 + x3 * COSPI_8_64;
    t3 = -x2 * COSPI_8_64 + x3 * COSPI_24_64;
    output[0] = fdct_round_shift(t0);
    output[2] = fdct_round_shift(t2);
    output[4] = fdct_round_shift(t1);
    output[6] = fdct_round_shift(t3);

    // Stage 2
    t0 = (s6 - s5) * COSPI_16_64;
    t1 = (s6 + s5) * COSPI_16_64;
    t2 = fdct_round_shift(t0);
    t3 = fdct_round_shift(t1);

    // Stage 3
    x0 = s4 + t2;
    x1 = s4 - t2;
    x2 = s7 - t3;
    x3 = s7 + t3;

    // Stage 4
    t0 = x0 * COSPI_28_64 + x3 * COSPI_4_64;
    t1 = x1 * COSPI_12_64 + x2 * COSPI_20_64;
    t2 = x2 * COSPI_12_64 + x1 * -COSPI_20_64;
    t3 = x3 * COSPI_28_64 + x0 * -COSPI_4_64;
    output[1] = fdct_round_shift(t0);
    output[3] = fdct_round_shift(t2);
    output[5] = fdct_round_shift(t1);
    output[7] = fdct_round_shift(t3);
}

fn fdct16(inp: &[i64], out: &mut [i64]) {
    let mut step1 = [0i64; 8]; // canbe16
    let mut step2 = [0i64; 8]; // canbe16
    let mut step3 = [0i64; 8]; // canbe16
    let mut input = [0i64; 8]; // canbe16
    let mut temp1: i64 = 0; // needs32
    let mut temp2: i64 = 0;

    // step 1
    input[0] = inp[0] + inp[15];
    input[1] = inp[1] + inp[14];
    input[2] = inp[2] + inp[13];
    input[3] = inp[3] + inp[12];
    input[4] = inp[4] + inp[11];
    input[5] = inp[5] + inp[10];
    input[6] = inp[6] + inp[9];
    input[7] = inp[7] + inp[8];

    step1[0] = inp[7] - inp[8];
    step1[1] = inp[6] - inp[9];
    step1[2] = inp[5] - inp[10];
    step1[3] = inp[4] - inp[11];
    step1[4] = inp[3] - inp[12];
    step1[5] = inp[2] - inp[13];
    step1[6] = inp[1] - inp[14];
    step1[7] = inp[0] - inp[15];

    // fdct8(step, step);
    {
        let mut s0: i64 = 0; // canbe16
        let mut s1: i64 = 0;
        let mut s2: i64 = 0;
        let mut s3: i64 = 0;
        let mut s4: i64 = 0;
        let mut s5: i64 = 0;
        let mut s6: i64 = 0;
        let mut s7: i64 = 0;
        let mut t0: i64 = 0; // needs32
        let mut t1: i64 = 0;
        let mut t2: i64 = 0;
        let mut t3: i64 = 0;
        let mut x0: i64 = 0; // canbe16
        let mut x1: i64 = 0;
        let mut x2: i64 = 0;
        let mut x3: i64 = 0;

        // stage 1
        s0 = input[0] + input[7];
        s1 = input[1] + input[6];
        s2 = input[2] + input[5];
        s3 = input[3] + input[4];
        s4 = input[3] - input[4];
        s5 = input[2] - input[5];
        s6 = input[1] - input[6];
        s7 = input[0] - input[7];

        // fdct4(step, step);
        x0 = s0 + s3;
        x1 = s1 + s2;
        x2 = s1 - s2;
        x3 = s0 - s3;
        t0 = (x0 + x1) * COSPI_16_64;
        t1 = (x0 - x1) * COSPI_16_64;
        t2 = x3 * COSPI_8_64 + x2 * COSPI_24_64;
        t3 = x3 * COSPI_24_64 - x2 * COSPI_8_64;
        out[0] = fdct_round_shift(t0);
        out[4] = fdct_round_shift(t2);
        out[8] = fdct_round_shift(t1);
        out[12] = fdct_round_shift(t3);

        // Stage 2
        t0 = (s6 - s5) * COSPI_16_64;
        t1 = (s6 + s5) * COSPI_16_64;
        t2 = fdct_round_shift(t0);
        t3 = fdct_round_shift(t1);

        // Stage 3
        x0 = s4 + t2;
        x1 = s4 - t2;
        x2 = s7 - t3;
        x3 = s7 + t3;

        // Stage 4
        t0 = x0 * COSPI_28_64 + x3 * COSPI_4_64;
        t1 = x1 * COSPI_12_64 + x2 * COSPI_20_64;
        t2 = x2 * COSPI_12_64 + x1 * -COSPI_20_64;
        t3 = x3 * COSPI_28_64 + x0 * -COSPI_4_64;
        out[2] = fdct_round_shift(t0);
        out[6] = fdct_round_shift(t2);
        out[10] = fdct_round_shift(t1);
        out[14] = fdct_round_shift(t3);
    }

    // step 2
    temp1 = (step1[5] - step1[2]) * COSPI_16_64;
    temp2 = (step1[4] - step1[3]) * COSPI_16_64;
    step2[2] = fdct_round_shift(temp1);
    step2[3] = fdct_round_shift(temp2);
    temp1 = (step1[4] + step1[3]) * COSPI_16_64;
    temp2 = (step1[5] + step1[2]) * COSPI_16_64;
    step2[4] = fdct_round_shift(temp1);
    step2[5] = fdct_round_shift(temp2);

    // step 3
    step3[0] = step1[0] + step2[3];
    step3[1] = step1[1] + step2[2];
    step3[2] = step1[1] - step2[2];
    step3[3] = step1[0] - step2[3];
    step3[4] = step1[7] - step2[4];
    step3[5] = step1[6] - step2[5];
    step3[6] = step1[6] + step2[5];
    step3[7] = step1[7] + step2[4];

    // step 4
    temp1 = step3[1] * -COSPI_8_64 + step3[6] * COSPI_24_64;
    temp2 = step3[2] * COSPI_24_64 + step3[5] * COSPI_8_64;
    step2[1] = fdct_round_shift(temp1);
    step2[2] = fdct_round_shift(temp2);
    temp1 = step3[2] * COSPI_8_64 - step3[5] * COSPI_24_64;
    temp2 = step3[1] * COSPI_24_64 + step3[6] * COSPI_8_64;
    step2[5] = fdct_round_shift(temp1);
    step2[6] = fdct_round_shift(temp2);

    // step 5
    step1[0] = step3[0] + step2[1];
    step1[1] = step3[0] - step2[1];
    step1[2] = step3[3] + step2[2];
    step1[3] = step3[3] - step2[2];
    step1[4] = step3[4] - step2[5];
    step1[5] = step3[4] + step2[5];
    step1[6] = step3[7] - step2[6];
    step1[7] = step3[7] + step2[6];

    // step 6
    temp1 = step1[0] * COSPI_30_64 + step1[7] * COSPI_2_64;
    temp2 = step1[1] * COSPI_14_64 + step1[6] * COSPI_18_64;
    out[1] = fdct_round_shift(temp1);
    out[9] = fdct_round_shift(temp2);

    temp1 = step1[2] * COSPI_22_64 + step1[5] * COSPI_10_64;
    temp2 = step1[3] * COSPI_6_64 + step1[4] * COSPI_26_64;
    out[5] = fdct_round_shift(temp1);
    out[13] = fdct_round_shift(temp2);

    temp1 = step1[3] * -COSPI_26_64 + step1[4] * COSPI_6_64;
    temp2 = step1[2] * -COSPI_10_64 + step1[5] * COSPI_22_64;
    out[3] = fdct_round_shift(temp1);
    out[11] = fdct_round_shift(temp2);

    temp1 = step1[1] * -COSPI_18_64 + step1[6] * COSPI_14_64;
    temp2 = step1[0] * -COSPI_2_64 + step1[7] * COSPI_30_64;
    out[7] = fdct_round_shift(temp1);
    out[15] = fdct_round_shift(temp2);
}

fn fadst4(input: &[i64], output: &mut [i64]) {
    let mut x0: i64 = 0;
    let mut x1: i64 = 0;
    let mut x2: i64 = 0;
    let mut x3: i64 = 0;
    let mut s0: i64 = 0;
    let mut s1: i64 = 0;
    let mut s2: i64 = 0;
    let mut s3: i64 = 0;
    let mut s4: i64 = 0;
    let mut s5: i64 = 0;
    let mut s6: i64 = 0;
    let mut s7: i64 = 0;

    x0 = input[0];
    x1 = input[1];
    x2 = input[2];
    x3 = input[3];

    if (x0 | x1 | x2 | x3) == 0 {
        output[..4].fill(0);
        return;
    }

    s0 = SINPI_1_9 * x0;
    s1 = SINPI_4_9 * x0;
    s2 = SINPI_2_9 * x1;
    s3 = SINPI_1_9 * x1;
    s4 = SINPI_3_9 * x2;
    s5 = SINPI_4_9 * x3;
    s6 = SINPI_2_9 * x3;
    s7 = x0 + x1 - x3;

    x0 = s0 + s2 + s5;
    x1 = SINPI_3_9 * s7;
    x2 = s1 - s3 + s6;
    x3 = s4;

    s0 = x0 + x3;
    s1 = x1;
    s2 = x2 - x3;
    s3 = x2 - x0 + x3;

    // 1-D transform scaling factor is sqrt(2).
    output[0] = fdct_round_shift(s0);
    output[1] = fdct_round_shift(s1);
    output[2] = fdct_round_shift(s2);
    output[3] = fdct_round_shift(s3);
}

fn fadst8(input: &[i64], output: &mut [i64]) {
    let mut s0: i64 = 0;
    let mut s1: i64 = 0;
    let mut s2: i64 = 0;
    let mut s3: i64 = 0;
    let mut s4: i64 = 0;
    let mut s5: i64 = 0;
    let mut s6: i64 = 0;
    let mut s7: i64 = 0;

    let mut x0: i64 = input[7];
    let mut x1: i64 = input[0];
    let mut x2: i64 = input[5];
    let mut x3: i64 = input[2];
    let mut x4: i64 = input[3];
    let mut x5: i64 = input[4];
    let mut x6: i64 = input[1];
    let mut x7: i64 = input[6];

    // stage 1
    s0 = COSPI_2_64 * x0 + COSPI_30_64 * x1;
    s1 = COSPI_30_64 * x0 - COSPI_2_64 * x1;
    s2 = COSPI_10_64 * x2 + COSPI_22_64 * x3;
    s3 = COSPI_22_64 * x2 - COSPI_10_64 * x3;
    s4 = COSPI_18_64 * x4 + COSPI_14_64 * x5;
    s5 = COSPI_14_64 * x4 - COSPI_18_64 * x5;
    s6 = COSPI_26_64 * x6 + COSPI_6_64 * x7;
    s7 = COSPI_6_64 * x6 - COSPI_26_64 * x7;

    x0 = fdct_round_shift(s0 + s4);
    x1 = fdct_round_shift(s1 + s5);
    x2 = fdct_round_shift(s2 + s6);
    x3 = fdct_round_shift(s3 + s7);
    x4 = fdct_round_shift(s0 - s4);
    x5 = fdct_round_shift(s1 - s5);
    x6 = fdct_round_shift(s2 - s6);
    x7 = fdct_round_shift(s3 - s7);

    // stage 2
    s0 = x0;
    s1 = x1;
    s2 = x2;
    s3 = x3;
    s4 = COSPI_8_64 * x4 + COSPI_24_64 * x5;
    s5 = COSPI_24_64 * x4 - COSPI_8_64 * x5;
    s6 = -COSPI_24_64 * x6 + COSPI_8_64 * x7;
    s7 = COSPI_8_64 * x6 + COSPI_24_64 * x7;

    x0 = s0 + s2;
    x1 = s1 + s3;
    x2 = s0 - s2;
    x3 = s1 - s3;
    x4 = fdct_round_shift(s4 + s6);
    x5 = fdct_round_shift(s5 + s7);
    x6 = fdct_round_shift(s4 - s6);
    x7 = fdct_round_shift(s5 - s7);

    // stage 3
    s2 = COSPI_16_64 * (x2 + x3);
    s3 = COSPI_16_64 * (x2 - x3);
    s6 = COSPI_16_64 * (x6 + x7);
    s7 = COSPI_16_64 * (x6 - x7);

    x2 = fdct_round_shift(s2);
    x3 = fdct_round_shift(s3);
    x6 = fdct_round_shift(s6);
    x7 = fdct_round_shift(s7);

    output[0] = x0;
    output[1] = -x4;
    output[2] = x6;
    output[3] = -x2;
    output[4] = x3;
    output[5] = -x7;
    output[6] = x5;
    output[7] = -x1;
}

fn fadst16(input: &[i64], output: &mut [i64]) {
    let mut s0: i64 = 0;
    let mut s1: i64 = 0;
    let mut s2: i64 = 0;
    let mut s3: i64 = 0;
    let mut s4: i64 = 0;
    let mut s5: i64 = 0;
    let mut s6: i64 = 0;
    let mut s7: i64 = 0;
    let mut s8: i64 = 0;
    let mut s9: i64 = 0;
    let mut s10: i64 = 0;
    let mut s11: i64 = 0;
    let mut s12: i64 = 0;
    let mut s13: i64 = 0;
    let mut s14: i64 = 0;
    let mut s15: i64 = 0;

    let mut x0: i64 = input[15];
    let mut x1: i64 = input[0];
    let mut x2: i64 = input[13];
    let mut x3: i64 = input[2];
    let mut x4: i64 = input[11];
    let mut x5: i64 = input[4];
    let mut x6: i64 = input[9];
    let mut x7: i64 = input[6];
    let mut x8: i64 = input[7];
    let mut x9: i64 = input[8];
    let mut x10: i64 = input[5];
    let mut x11: i64 = input[10];
    let mut x12: i64 = input[3];
    let mut x13: i64 = input[12];
    let mut x14: i64 = input[1];
    let mut x15: i64 = input[14];

    // stage 1
    s0 = x0 * COSPI_1_64 + x1 * COSPI_31_64;
    s1 = x0 * COSPI_31_64 - x1 * COSPI_1_64;
    s2 = x2 * COSPI_5_64 + x3 * COSPI_27_64;
    s3 = x2 * COSPI_27_64 - x3 * COSPI_5_64;
    s4 = x4 * COSPI_9_64 + x5 * COSPI_23_64;
    s5 = x4 * COSPI_23_64 - x5 * COSPI_9_64;
    s6 = x6 * COSPI_13_64 + x7 * COSPI_19_64;
    s7 = x6 * COSPI_19_64 - x7 * COSPI_13_64;
    s8 = x8 * COSPI_17_64 + x9 * COSPI_15_64;
    s9 = x8 * COSPI_15_64 - x9 * COSPI_17_64;
    s10 = x10 * COSPI_21_64 + x11 * COSPI_11_64;
    s11 = x10 * COSPI_11_64 - x11 * COSPI_21_64;
    s12 = x12 * COSPI_25_64 + x13 * COSPI_7_64;
    s13 = x12 * COSPI_7_64 - x13 * COSPI_25_64;
    s14 = x14 * COSPI_29_64 + x15 * COSPI_3_64;
    s15 = x14 * COSPI_3_64 - x15 * COSPI_29_64;

    x0 = fdct_round_shift(s0 + s8);
    x1 = fdct_round_shift(s1 + s9);
    x2 = fdct_round_shift(s2 + s10);
    x3 = fdct_round_shift(s3 + s11);
    x4 = fdct_round_shift(s4 + s12);
    x5 = fdct_round_shift(s5 + s13);
    x6 = fdct_round_shift(s6 + s14);
    x7 = fdct_round_shift(s7 + s15);
    x8 = fdct_round_shift(s0 - s8);
    x9 = fdct_round_shift(s1 - s9);
    x10 = fdct_round_shift(s2 - s10);
    x11 = fdct_round_shift(s3 - s11);
    x12 = fdct_round_shift(s4 - s12);
    x13 = fdct_round_shift(s5 - s13);
    x14 = fdct_round_shift(s6 - s14);
    x15 = fdct_round_shift(s7 - s15);

    // stage 2
    s0 = x0;
    s1 = x1;
    s2 = x2;
    s3 = x3;
    s4 = x4;
    s5 = x5;
    s6 = x6;
    s7 = x7;
    s8 = x8 * COSPI_4_64 + x9 * COSPI_28_64;
    s9 = x8 * COSPI_28_64 - x9 * COSPI_4_64;
    s10 = x10 * COSPI_20_64 + x11 * COSPI_12_64;
    s11 = x10 * COSPI_12_64 - x11 * COSPI_20_64;
    s12 = -x12 * COSPI_28_64 + x13 * COSPI_4_64;
    s13 = x12 * COSPI_4_64 + x13 * COSPI_28_64;
    s14 = -x14 * COSPI_12_64 + x15 * COSPI_20_64;
    s15 = x14 * COSPI_20_64 + x15 * COSPI_12_64;

    x0 = s0 + s4;
    x1 = s1 + s5;
    x2 = s2 + s6;
    x3 = s3 + s7;
    x4 = s0 - s4;
    x5 = s1 - s5;
    x6 = s2 - s6;
    x7 = s3 - s7;
    x8 = fdct_round_shift(s8 + s12);
    x9 = fdct_round_shift(s9 + s13);
    x10 = fdct_round_shift(s10 + s14);
    x11 = fdct_round_shift(s11 + s15);
    x12 = fdct_round_shift(s8 - s12);
    x13 = fdct_round_shift(s9 - s13);
    x14 = fdct_round_shift(s10 - s14);
    x15 = fdct_round_shift(s11 - s15);

    // stage 3
    s0 = x0;
    s1 = x1;
    s2 = x2;
    s3 = x3;
    s4 = x4 * COSPI_8_64 + x5 * COSPI_24_64;
    s5 = x4 * COSPI_24_64 - x5 * COSPI_8_64;
    s6 = -x6 * COSPI_24_64 + x7 * COSPI_8_64;
    s7 = x6 * COSPI_8_64 + x7 * COSPI_24_64;
    s8 = x8;
    s9 = x9;
    s10 = x10;
    s11 = x11;
    s12 = x12 * COSPI_8_64 + x13 * COSPI_24_64;
    s13 = x12 * COSPI_24_64 - x13 * COSPI_8_64;
    s14 = -x14 * COSPI_24_64 + x15 * COSPI_8_64;
    s15 = x14 * COSPI_8_64 + x15 * COSPI_24_64;

    x0 = s0 + s2;
    x1 = s1 + s3;
    x2 = s0 - s2;
    x3 = s1 - s3;
    x4 = fdct_round_shift(s4 + s6);
    x5 = fdct_round_shift(s5 + s7);
    x6 = fdct_round_shift(s4 - s6);
    x7 = fdct_round_shift(s5 - s7);
    x8 = s8 + s10;
    x9 = s9 + s11;
    x10 = s8 - s10;
    x11 = s9 - s11;
    x12 = fdct_round_shift(s12 + s14);
    x13 = fdct_round_shift(s13 + s15);
    x14 = fdct_round_shift(s12 - s14);
    x15 = fdct_round_shift(s13 - s15);

    // stage 4
    s2 = (-COSPI_16_64) * (x2 + x3);
    s3 = COSPI_16_64 * (x2 - x3);
    s6 = COSPI_16_64 * (x6 + x7);
    s7 = COSPI_16_64 * (-x6 + x7);
    s10 = COSPI_16_64 * (x10 + x11);
    s11 = COSPI_16_64 * (-x10 + x11);
    s14 = (-COSPI_16_64) * (x14 + x15);
    s15 = COSPI_16_64 * (x14 - x15);

    x2 = fdct_round_shift(s2);
    x3 = fdct_round_shift(s3);
    x6 = fdct_round_shift(s6);
    x7 = fdct_round_shift(s7);
    x10 = fdct_round_shift(s10);
    x11 = fdct_round_shift(s11);
    x14 = fdct_round_shift(s14);
    x15 = fdct_round_shift(s15);

    output[0] = x0;
    output[1] = -x8;
    output[2] = x12;
    output[3] = -x4;
    output[4] = x6;
    output[5] = x14;
    output[6] = x10;
    output[7] = x2;
    output[8] = x3;
    output[9] = x11;
    output[10] = x15;
    output[11] = x7;
    output[12] = x5;
    output[13] = -x13;
    output[14] = x9;
    output[15] = -x1;
}

fn fdct32(input: &[i64], output: &mut [i64], round: bool) {
    let mut step = [0i64; 32];
    // Stage 1
    step[0] = input[0] + input[32 - 1];
    step[1] = input[1] + input[32 - 2];
    step[2] = input[2] + input[32 - 3];
    step[3] = input[3] + input[32 - 4];
    step[4] = input[4] + input[32 - 5];
    step[5] = input[5] + input[32 - 6];
    step[6] = input[6] + input[32 - 7];
    step[7] = input[7] + input[32 - 8];
    step[8] = input[8] + input[32 - 9];
    step[9] = input[9] + input[32 - 10];
    step[10] = input[10] + input[32 - 11];
    step[11] = input[11] + input[32 - 12];
    step[12] = input[12] + input[32 - 13];
    step[13] = input[13] + input[32 - 14];
    step[14] = input[14] + input[32 - 15];
    step[15] = input[15] + input[32 - 16];
    step[16] = -input[16] + input[32 - 17];
    step[17] = -input[17] + input[32 - 18];
    step[18] = -input[18] + input[32 - 19];
    step[19] = -input[19] + input[32 - 20];
    step[20] = -input[20] + input[32 - 21];
    step[21] = -input[21] + input[32 - 22];
    step[22] = -input[22] + input[32 - 23];
    step[23] = -input[23] + input[32 - 24];
    step[24] = -input[24] + input[32 - 25];
    step[25] = -input[25] + input[32 - 26];
    step[26] = -input[26] + input[32 - 27];
    step[27] = -input[27] + input[32 - 28];
    step[28] = -input[28] + input[32 - 29];
    step[29] = -input[29] + input[32 - 30];
    step[30] = -input[30] + input[32 - 31];
    step[31] = -input[31] + input[32 - 32];

    // Stage 2
    output[0] = step[0] + step[16 - 1];
    output[1] = step[1] + step[16 - 2];
    output[2] = step[2] + step[16 - 3];
    output[3] = step[3] + step[16 - 4];
    output[4] = step[4] + step[16 - 5];
    output[5] = step[5] + step[16 - 6];
    output[6] = step[6] + step[16 - 7];
    output[7] = step[7] + step[16 - 8];
    output[8] = -step[8] + step[16 - 9];
    output[9] = -step[9] + step[16 - 10];
    output[10] = -step[10] + step[16 - 11];
    output[11] = -step[11] + step[16 - 12];
    output[12] = -step[12] + step[16 - 13];
    output[13] = -step[13] + step[16 - 14];
    output[14] = -step[14] + step[16 - 15];
    output[15] = -step[15] + step[16 - 16];

    output[16] = step[16];
    output[17] = step[17];
    output[18] = step[18];
    output[19] = step[19];

    output[20] = dct_32_round((-step[20] + step[27]) * COSPI_16_64);
    output[21] = dct_32_round((-step[21] + step[26]) * COSPI_16_64);
    output[22] = dct_32_round((-step[22] + step[25]) * COSPI_16_64);
    output[23] = dct_32_round((-step[23] + step[24]) * COSPI_16_64);

    output[24] = dct_32_round((step[24] + step[23]) * COSPI_16_64);
    output[25] = dct_32_round((step[25] + step[22]) * COSPI_16_64);
    output[26] = dct_32_round((step[26] + step[21]) * COSPI_16_64);
    output[27] = dct_32_round((step[27] + step[20]) * COSPI_16_64);

    output[28] = step[28];
    output[29] = step[29];
    output[30] = step[30];
    output[31] = step[31];

    // dump the magnitude by 4, hence the intermediate values are within
    // the range of 16 bits.
    if round {
        output[0] = half_round_shift(output[0]);
        output[1] = half_round_shift(output[1]);
        output[2] = half_round_shift(output[2]);
        output[3] = half_round_shift(output[3]);
        output[4] = half_round_shift(output[4]);
        output[5] = half_round_shift(output[5]);
        output[6] = half_round_shift(output[6]);
        output[7] = half_round_shift(output[7]);
        output[8] = half_round_shift(output[8]);
        output[9] = half_round_shift(output[9]);
        output[10] = half_round_shift(output[10]);
        output[11] = half_round_shift(output[11]);
        output[12] = half_round_shift(output[12]);
        output[13] = half_round_shift(output[13]);
        output[14] = half_round_shift(output[14]);
        output[15] = half_round_shift(output[15]);

        output[16] = half_round_shift(output[16]);
        output[17] = half_round_shift(output[17]);
        output[18] = half_round_shift(output[18]);
        output[19] = half_round_shift(output[19]);
        output[20] = half_round_shift(output[20]);
        output[21] = half_round_shift(output[21]);
        output[22] = half_round_shift(output[22]);
        output[23] = half_round_shift(output[23]);
        output[24] = half_round_shift(output[24]);
        output[25] = half_round_shift(output[25]);
        output[26] = half_round_shift(output[26]);
        output[27] = half_round_shift(output[27]);
        output[28] = half_round_shift(output[28]);
        output[29] = half_round_shift(output[29]);
        output[30] = half_round_shift(output[30]);
        output[31] = half_round_shift(output[31]);
    }

    // Stage 3
    step[0] = output[0] + output[8 - 1];
    step[1] = output[1] + output[8 - 2];
    step[2] = output[2] + output[8 - 3];
    step[3] = output[3] + output[8 - 4];
    step[4] = -output[4] + output[8 - 5];
    step[5] = -output[5] + output[8 - 6];
    step[6] = -output[6] + output[8 - 7];
    step[7] = -output[7] + output[8 - 8];
    step[8] = output[8];
    step[9] = output[9];
    step[10] = dct_32_round((-output[10] + output[13]) * COSPI_16_64);
    step[11] = dct_32_round((-output[11] + output[12]) * COSPI_16_64);
    step[12] = dct_32_round((output[12] + output[11]) * COSPI_16_64);
    step[13] = dct_32_round((output[13] + output[10]) * COSPI_16_64);
    step[14] = output[14];
    step[15] = output[15];

    step[16] = output[16] + output[23];
    step[17] = output[17] + output[22];
    step[18] = output[18] + output[21];
    step[19] = output[19] + output[20];
    step[20] = -output[20] + output[19];
    step[21] = -output[21] + output[18];
    step[22] = -output[22] + output[17];
    step[23] = -output[23] + output[16];
    step[24] = -output[24] + output[31];
    step[25] = -output[25] + output[30];
    step[26] = -output[26] + output[29];
    step[27] = -output[27] + output[28];
    step[28] = output[28] + output[27];
    step[29] = output[29] + output[26];
    step[30] = output[30] + output[25];
    step[31] = output[31] + output[24];

    // Stage 4
    output[0] = step[0] + step[3];
    output[1] = step[1] + step[2];
    output[2] = -step[2] + step[1];
    output[3] = -step[3] + step[0];
    output[4] = step[4];
    output[5] = dct_32_round((-step[5] + step[6]) * COSPI_16_64);
    output[6] = dct_32_round((step[6] + step[5]) * COSPI_16_64);
    output[7] = step[7];
    output[8] = step[8] + step[11];
    output[9] = step[9] + step[10];
    output[10] = -step[10] + step[9];
    output[11] = -step[11] + step[8];
    output[12] = -step[12] + step[15];
    output[13] = -step[13] + step[14];
    output[14] = step[14] + step[13];
    output[15] = step[15] + step[12];

    output[16] = step[16];
    output[17] = step[17];
    output[18] = dct_32_round(step[18] * -COSPI_8_64 + step[29] * COSPI_24_64);
    output[19] = dct_32_round(step[19] * -COSPI_8_64 + step[28] * COSPI_24_64);
    output[20] = dct_32_round(step[20] * -COSPI_24_64 + step[27] * -COSPI_8_64);
    output[21] = dct_32_round(step[21] * -COSPI_24_64 + step[26] * -COSPI_8_64);
    output[22] = step[22];
    output[23] = step[23];
    output[24] = step[24];
    output[25] = step[25];
    output[26] = dct_32_round(step[26] * COSPI_24_64 + step[21] * -COSPI_8_64);
    output[27] = dct_32_round(step[27] * COSPI_24_64 + step[20] * -COSPI_8_64);
    output[28] = dct_32_round(step[28] * COSPI_8_64 + step[19] * COSPI_24_64);
    output[29] = dct_32_round(step[29] * COSPI_8_64 + step[18] * COSPI_24_64);
    output[30] = step[30];
    output[31] = step[31];

    // Stage 5
    step[0] = dct_32_round((output[0] + output[1]) * COSPI_16_64);
    step[1] = dct_32_round((-output[1] + output[0]) * COSPI_16_64);
    step[2] = dct_32_round(output[2] * COSPI_24_64 + output[3] * COSPI_8_64);
    step[3] = dct_32_round(output[3] * COSPI_24_64 - output[2] * COSPI_8_64);
    step[4] = output[4] + output[5];
    step[5] = -output[5] + output[4];
    step[6] = -output[6] + output[7];
    step[7] = output[7] + output[6];
    step[8] = output[8];
    step[9] = dct_32_round(output[9] * -COSPI_8_64 + output[14] * COSPI_24_64);
    step[10] = dct_32_round(output[10] * -COSPI_24_64 + output[13] * -COSPI_8_64);
    step[11] = output[11];
    step[12] = output[12];
    step[13] = dct_32_round(output[13] * COSPI_24_64 + output[10] * -COSPI_8_64);
    step[14] = dct_32_round(output[14] * COSPI_8_64 + output[9] * COSPI_24_64);
    step[15] = output[15];

    step[16] = output[16] + output[19];
    step[17] = output[17] + output[18];
    step[18] = -output[18] + output[17];
    step[19] = -output[19] + output[16];
    step[20] = -output[20] + output[23];
    step[21] = -output[21] + output[22];
    step[22] = output[22] + output[21];
    step[23] = output[23] + output[20];
    step[24] = output[24] + output[27];
    step[25] = output[25] + output[26];
    step[26] = -output[26] + output[25];
    step[27] = -output[27] + output[24];
    step[28] = -output[28] + output[31];
    step[29] = -output[29] + output[30];
    step[30] = output[30] + output[29];
    step[31] = output[31] + output[28];

    // Stage 6
    output[0] = step[0];
    output[1] = step[1];
    output[2] = step[2];
    output[3] = step[3];
    output[4] = dct_32_round(step[4] * COSPI_28_64 + step[7] * COSPI_4_64);
    output[5] = dct_32_round(step[5] * COSPI_12_64 + step[6] * COSPI_20_64);
    output[6] = dct_32_round(step[6] * COSPI_12_64 + step[5] * -COSPI_20_64);
    output[7] = dct_32_round(step[7] * COSPI_28_64 + step[4] * -COSPI_4_64);
    output[8] = step[8] + step[9];
    output[9] = -step[9] + step[8];
    output[10] = -step[10] + step[11];
    output[11] = step[11] + step[10];
    output[12] = step[12] + step[13];
    output[13] = -step[13] + step[12];
    output[14] = -step[14] + step[15];
    output[15] = step[15] + step[14];

    output[16] = step[16];
    output[17] = dct_32_round(step[17] * -COSPI_4_64 + step[30] * COSPI_28_64);
    output[18] = dct_32_round(step[18] * -COSPI_28_64 + step[29] * -COSPI_4_64);
    output[19] = step[19];
    output[20] = step[20];
    output[21] = dct_32_round(step[21] * -COSPI_20_64 + step[26] * COSPI_12_64);
    output[22] = dct_32_round(step[22] * -COSPI_12_64 + step[25] * -COSPI_20_64);
    output[23] = step[23];
    output[24] = step[24];
    output[25] = dct_32_round(step[25] * COSPI_12_64 + step[22] * -COSPI_20_64);
    output[26] = dct_32_round(step[26] * COSPI_20_64 + step[21] * COSPI_12_64);
    output[27] = step[27];
    output[28] = step[28];
    output[29] = dct_32_round(step[29] * COSPI_28_64 + step[18] * -COSPI_4_64);
    output[30] = dct_32_round(step[30] * COSPI_4_64 + step[17] * COSPI_28_64);
    output[31] = step[31];

    // Stage 7
    step[0] = output[0];
    step[1] = output[1];
    step[2] = output[2];
    step[3] = output[3];
    step[4] = output[4];
    step[5] = output[5];
    step[6] = output[6];
    step[7] = output[7];
    step[8] = dct_32_round(output[8] * COSPI_30_64 + output[15] * COSPI_2_64);
    step[9] = dct_32_round(output[9] * COSPI_14_64 + output[14] * COSPI_18_64);
    step[10] = dct_32_round(output[10] * COSPI_22_64 + output[13] * COSPI_10_64);
    step[11] = dct_32_round(output[11] * COSPI_6_64 + output[12] * COSPI_26_64);
    step[12] = dct_32_round(output[12] * COSPI_6_64 + output[11] * -COSPI_26_64);
    step[13] = dct_32_round(output[13] * COSPI_22_64 + output[10] * -COSPI_10_64);
    step[14] = dct_32_round(output[14] * COSPI_14_64 + output[9] * -COSPI_18_64);
    step[15] = dct_32_round(output[15] * COSPI_30_64 + output[8] * -COSPI_2_64);

    step[16] = output[16] + output[17];
    step[17] = -output[17] + output[16];
    step[18] = -output[18] + output[19];
    step[19] = output[19] + output[18];
    step[20] = output[20] + output[21];
    step[21] = -output[21] + output[20];
    step[22] = -output[22] + output[23];
    step[23] = output[23] + output[22];
    step[24] = output[24] + output[25];
    step[25] = -output[25] + output[24];
    step[26] = -output[26] + output[27];
    step[27] = output[27] + output[26];
    step[28] = output[28] + output[29];
    step[29] = -output[29] + output[28];
    step[30] = -output[30] + output[31];
    step[31] = output[31] + output[30];

    // Final stage --- outputs indices are bit-reversed.
    output[0] = step[0];
    output[16] = step[1];
    output[8] = step[2];
    output[24] = step[3];
    output[4] = step[4];
    output[20] = step[5];
    output[12] = step[6];
    output[28] = step[7];
    output[2] = step[8];
    output[18] = step[9];
    output[10] = step[10];
    output[26] = step[11];
    output[6] = step[12];
    output[22] = step[13];
    output[14] = step[14];
    output[30] = step[15];

    output[1] = dct_32_round(step[16] * COSPI_31_64 + step[31] * COSPI_1_64);
    output[17] = dct_32_round(step[17] * COSPI_15_64 + step[30] * COSPI_17_64);
    output[9] = dct_32_round(step[18] * COSPI_23_64 + step[29] * COSPI_9_64);
    output[25] = dct_32_round(step[19] * COSPI_7_64 + step[28] * COSPI_25_64);
    output[5] = dct_32_round(step[20] * COSPI_27_64 + step[27] * COSPI_5_64);
    output[21] = dct_32_round(step[21] * COSPI_11_64 + step[26] * COSPI_21_64);
    output[13] = dct_32_round(step[22] * COSPI_19_64 + step[25] * COSPI_13_64);
    output[29] = dct_32_round(step[23] * COSPI_3_64 + step[24] * COSPI_29_64);
    output[3] = dct_32_round(step[24] * COSPI_3_64 + step[23] * -COSPI_29_64);
    output[19] = dct_32_round(step[25] * COSPI_19_64 + step[22] * -COSPI_13_64);
    output[11] = dct_32_round(step[26] * COSPI_11_64 + step[21] * -COSPI_21_64);
    output[27] = dct_32_round(step[27] * COSPI_27_64 + step[20] * -COSPI_5_64);
    output[7] = dct_32_round(step[28] * COSPI_7_64 + step[19] * -COSPI_25_64);
    output[23] = dct_32_round(step[29] * COSPI_23_64 + step[18] * -COSPI_9_64);
    output[15] = dct_32_round(step[30] * COSPI_15_64 + step[17] * -COSPI_17_64);
    output[31] = dct_32_round(step[31] * COSPI_31_64 + step[16] * -COSPI_1_64);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_rng::Rng;
    use crate::transform::inverse_transform_2d;

    const TYPES: [TxType; 4] = [
        TxType::DctDct,
        TxType::AdstDct,
        TxType::DctAdst,
        TxType::AdstAdst,
    ];

    /// The forward transform, then the specification's inverse, of random residuals; returns
    /// the largest error.
    fn round_trip(size: TxSize, tx_type: TxType, lossless: bool, rng: &mut Rng) -> i64 {
        let n = size.width();
        let mut worst = 0;
        for _ in 0..200 {
            let residual: Vec<i32> = (0..n * n).map(|_| rng.below(511) as i32 - 255).collect();
            let mut coefficients = std::vec![0i32; n * n];
            forward_transform(&residual, n, size, tx_type, lossless, &mut coefficients);
            let mut block: Vec<i64> = coefficients.iter().map(|&c| i64::from(c)).collect();
            inverse_transform_2d(&mut block, size, tx_type, lossless, 8).unwrap();
            for (r, b) in residual.iter().zip(&block) {
                worst = worst.max((i64::from(*r) - b).abs());
            }
        }
        worst
    }

    #[test]
    fn forward_then_inverse_returns_the_residual() {
        let mut rng = Rng::new(0x6664_6374);
        for size in [TxSize::Tx4x4, TxSize::Tx8x8, TxSize::Tx16x16] {
            for tx_type in TYPES {
                let worst = round_trip(size, tx_type, false, &mut rng);
                assert!(worst <= 1, "{size:?} {tx_type:?}: {worst}");
            }
        }
        let worst = round_trip(TxSize::Tx32x32, TxType::DctDct, false, &mut rng);
        assert!(worst <= 1, "32x32: {worst}");
    }

    #[test]
    fn the_walsh_hadamard_transform_is_lossless() {
        let mut rng = Rng::new(0x0077_6874);
        assert_eq!(round_trip(TxSize::Tx4x4, TxType::DctDct, true, &mut rng), 0);
    }
}
