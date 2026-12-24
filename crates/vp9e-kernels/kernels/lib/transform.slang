// Transforms for one transform block at a time, shared by a workgroup: the forward transforms
// ported from libvpx v1.17.0 (vp9/encoder/vp9_dct.c and vpx_dsp/fwd_txfm.c; BSD licence, see
// THIRD_PARTY_NOTICES), the 1D functions translated line by line, and the inverse transforms
// written from the VP9 specification's processes (8.7). They compute exactly what vp9e-ref's
// fdct and transform modules compute.
//
// Arithmetic is 32-bit, as in libvpx's 8-bit build: for 8-bit residuals, and for the dequantized
// coefficients of a conforming stream, no intermediate value needs more. At 10 bits (lib/depth) the
// inverse's sums of products do, and those of the forward 32x32's rows: they are kept in two parts
// (Wide). The other forward transforms' largest sum is 0.1% short of 2^31.
//
// The 2D functions work on `g_block`, `n * n` values in raster order. Every thread of the
// workgroup calls them; thread `i` transforms row `i`, then column `i`.
//
// The groupshared arrays' sizes, and the largest transform, are link-time constants: each kernel
// that imports this module imports lib/sizes32, lib/sizes16, lib/sizes8 or lib/sizes_decide, which
// give them. A kernel whose transforms are smaller holds less memory, so more of its workgroups fit
// at once.
module transform;

import depth;

typealias tran_high_t = int;
typealias tran_low_t = int;

// The values g_block and g_levels hold, and log2 of the largest transform's side: transforms
// larger than that are not computed.
public extern static const uint BLOCK_WORDS;
public extern static const uint LEVEL_WORDS;
public extern static const uint MAX_TX_LOG2;

public static groupshared int g_block[BLOCK_WORDS];
// Coefficient levels, for reconstruct_levels.
public static groupshared int g_levels[LEVEL_WORDS];
static groupshared uint g_conformant;
static groupshared uint g_nonzero;

static const int cospi_1_64 = 16364;
static const int cospi_2_64 = 16305;
static const int cospi_3_64 = 16207;
static const int cospi_4_64 = 16069;
static const int cospi_5_64 = 15893;
static const int cospi_6_64 = 15679;
static const int cospi_7_64 = 15426;
static const int cospi_8_64 = 15137;
static const int cospi_9_64 = 14811;
static const int cospi_10_64 = 14449;
static const int cospi_11_64 = 14053;
static const int cospi_12_64 = 13623;
static const int cospi_13_64 = 13160;
static const int cospi_14_64 = 12665;
static const int cospi_15_64 = 12140;
public static const int cospi_16_64 = 11585;
static const int cospi_17_64 = 11003;
static const int cospi_18_64 = 10394;
static const int cospi_19_64 = 9760;
static const int cospi_20_64 = 9102;
static const int cospi_21_64 = 8423;
static const int cospi_22_64 = 7723;
static const int cospi_23_64 = 7005;
static const int cospi_24_64 = 6270;
static const int cospi_25_64 = 5520;
static const int cospi_26_64 = 4756;
static const int cospi_27_64 = 3981;
static const int cospi_28_64 = 3196;
static const int cospi_29_64 = 2404;
static const int cospi_30_64 = 1606;
static const int cospi_31_64 = 804;

static const int sinpi_1_9 = 5283;
static const int sinpi_2_9 = 9929;
static const int sinpi_3_9 = 13377;
static const int sinpi_4_9 = 15212;

// The transform types: the first name is the vertical transform (columns), the second the
// horizontal one (rows).
public static const uint DCT_DCT = 0;
public static const uint ADST_DCT = 1;
public static const uint DCT_ADST = 2;
public static const uint ADST_ADST = 3;

int fdct_round_shift(int input)
{
    return (input + (1 << 13)) >> 14;
}

int dct_32_round(int input)
{
    return fdct_round_shift(input);
}

int half_round_shift(int input)
{
    return (input + 1 + int(input < 0)) >> 2;
}

// A sum of products of values of up to 21 bits by the transforms' constants, 2^7 high + low, each
// value having given its low 7 bits to `low`: neither part needs more than 32 bits. Not int64: an
// Arc A380's Vulkan driver has miscompiled 64-bit products shifted right by a constant.
struct Wide
{
    int high;
    int low;
};

Wide product(int a, int c)
{
    Wide w;
    w.high = (a >> 7) * c;
    w.low = (a & 127) * c;
    return w;
}

Wide plus(Wide a, Wide b)
{
    a.high += b.high;
    a.low += b.low;
    return a;
}

Wide minus(Wide a, Wide b)
{
    a.high -= b.high;
    a.low -= b.low;
    return a;
}

// The sum, 2^13 more, shifted right by 14: exact, as the part of `low` below 2^7 cannot carry.
int round14(Wide w)
{
    return (w.high + ((w.low + (1 << 13)) >> 7)) >> 7;
}

// dct_32_round(a * ca + b * cb) and dct_32_round(a * c). Macros, so that at 8 bits the expression
// is libvpx's.
#define dct_32_rotate(a, ca, b, cb) \
    (BIT_DEPTH > 8 ? round14(plus(product(a, ca), product(b, cb))) \
                   : dct_32_round((a) * (ca) + (b) * (cb)))
#define dct_32_scale(a, c) \
    (BIT_DEPTH > 8 ? round14(product(a, c)) : dct_32_round((a) * (c)))

// The 1D forward transforms, translated from libvpx.

void fdct4(int input[4], out int output[4])
{
  tran_high_t step[4];
  tran_high_t temp1, temp2;

  step[0] = input[0] + input[3];
  step[1] = input[1] + input[2];
  step[2] = input[1] - input[2];
  step[3] = input[0] - input[3];

  temp1 = (step[0] + step[1]) * cospi_16_64;
  temp2 = (step[0] - step[1]) * cospi_16_64;
  output[0] = fdct_round_shift(temp1);
  output[2] = fdct_round_shift(temp2);
  temp1 = step[2] * cospi_24_64 + step[3] * cospi_8_64;
  temp2 = -step[2] * cospi_8_64 + step[3] * cospi_24_64;
  output[1] = fdct_round_shift(temp1);
  output[3] = fdct_round_shift(temp2);
}

void fdct8(int input[8], out int output[8])
{
  tran_high_t s0, s1, s2, s3, s4, s5, s6, s7;  // canbe16
  tran_high_t t0, t1, t2, t3;                  // needs32
  tran_high_t x0, x1, x2, x3;                  // canbe16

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
  t0 = (x0 + x1) * cospi_16_64;
  t1 = (x0 - x1) * cospi_16_64;
  t2 = x2 * cospi_24_64 + x3 * cospi_8_64;
  t3 = -x2 * cospi_8_64 + x3 * cospi_24_64;
  output[0] = fdct_round_shift(t0);
  output[2] = fdct_round_shift(t2);
  output[4] = fdct_round_shift(t1);
  output[6] = fdct_round_shift(t3);

  // Stage 2
  t0 = (s6 - s5) * cospi_16_64;
  t1 = (s6 + s5) * cospi_16_64;
  t2 = fdct_round_shift(t0);
  t3 = fdct_round_shift(t1);

  // Stage 3
  x0 = s4 + t2;
  x1 = s4 - t2;
  x2 = s7 - t3;
  x3 = s7 + t3;

  // Stage 4
  t0 = x0 * cospi_28_64 + x3 * cospi_4_64;
  t1 = x1 * cospi_12_64 + x2 * cospi_20_64;
  t2 = x2 * cospi_12_64 + x1 * -cospi_20_64;
  t3 = x3 * cospi_28_64 + x0 * -cospi_4_64;
  output[1] = fdct_round_shift(t0);
  output[3] = fdct_round_shift(t2);
  output[5] = fdct_round_shift(t1);
  output[7] = fdct_round_shift(t3);
}

void fdct16(int inp[16], out int outp[16])
{
  tran_high_t step1[8];      // canbe16
  tran_high_t step2[8];      // canbe16
  tran_high_t step3[8];      // canbe16
  tran_high_t input[8];      // canbe16
  tran_high_t temp1, temp2;  // needs32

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
    tran_high_t s0, s1, s2, s3, s4, s5, s6, s7;  // canbe16
    tran_high_t t0, t1, t2, t3;                  // needs32
    tran_high_t x0, x1, x2, x3;                  // canbe16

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
    t0 = (x0 + x1) * cospi_16_64;
    t1 = (x0 - x1) * cospi_16_64;
    t2 = x3 * cospi_8_64 + x2 * cospi_24_64;
    t3 = x3 * cospi_24_64 - x2 * cospi_8_64;
    outp[0] = fdct_round_shift(t0);
    outp[4] = fdct_round_shift(t2);
    outp[8] = fdct_round_shift(t1);
    outp[12] = fdct_round_shift(t3);

    // Stage 2
    t0 = (s6 - s5) * cospi_16_64;
    t1 = (s6 + s5) * cospi_16_64;
    t2 = fdct_round_shift(t0);
    t3 = fdct_round_shift(t1);

    // Stage 3
    x0 = s4 + t2;
    x1 = s4 - t2;
    x2 = s7 - t3;
    x3 = s7 + t3;

    // Stage 4
    t0 = x0 * cospi_28_64 + x3 * cospi_4_64;
    t1 = x1 * cospi_12_64 + x2 * cospi_20_64;
    t2 = x2 * cospi_12_64 + x1 * -cospi_20_64;
    t3 = x3 * cospi_28_64 + x0 * -cospi_4_64;
    outp[2] = fdct_round_shift(t0);
    outp[6] = fdct_round_shift(t2);
    outp[10] = fdct_round_shift(t1);
    outp[14] = fdct_round_shift(t3);
  }

  // step 2
  temp1 = (step1[5] - step1[2]) * cospi_16_64;
  temp2 = (step1[4] - step1[3]) * cospi_16_64;
  step2[2] = fdct_round_shift(temp1);
  step2[3] = fdct_round_shift(temp2);
  temp1 = (step1[4] + step1[3]) * cospi_16_64;
  temp2 = (step1[5] + step1[2]) * cospi_16_64;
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
  temp1 = step3[1] * -cospi_8_64 + step3[6] * cospi_24_64;
  temp2 = step3[2] * cospi_24_64 + step3[5] * cospi_8_64;
  step2[1] = fdct_round_shift(temp1);
  step2[2] = fdct_round_shift(temp2);
  temp1 = step3[2] * cospi_8_64 - step3[5] * cospi_24_64;
  temp2 = step3[1] * cospi_24_64 + step3[6] * cospi_8_64;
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
  temp1 = step1[0] * cospi_30_64 + step1[7] * cospi_2_64;
  temp2 = step1[1] * cospi_14_64 + step1[6] * cospi_18_64;
  outp[1] = fdct_round_shift(temp1);
  outp[9] = fdct_round_shift(temp2);

  temp1 = step1[2] * cospi_22_64 + step1[5] * cospi_10_64;
  temp2 = step1[3] * cospi_6_64 + step1[4] * cospi_26_64;
  outp[5] = fdct_round_shift(temp1);
  outp[13] = fdct_round_shift(temp2);

  temp1 = step1[3] * -cospi_26_64 + step1[4] * cospi_6_64;
  temp2 = step1[2] * -cospi_10_64 + step1[5] * cospi_22_64;
  outp[3] = fdct_round_shift(temp1);
  outp[11] = fdct_round_shift(temp2);

  temp1 = step1[1] * -cospi_18_64 + step1[6] * cospi_14_64;
  temp2 = step1[0] * -cospi_2_64 + step1[7] * cospi_30_64;
  outp[7] = fdct_round_shift(temp1);
  outp[15] = fdct_round_shift(temp2);
}

void fadst4(int input[4], out int output[4])
{
  tran_high_t x0, x1, x2, x3;
  tran_high_t s0, s1, s2, s3, s4, s5, s6, s7;

  x0 = input[0];
  x1 = input[1];
  x2 = input[2];
  x3 = input[3];

  if ((x0 | x1 | x2 | x3) == 0) {
    output[0] = 0;
    output[1] = 0;
    output[2] = 0;
    output[3] = 0;
    return;
  }

  s0 = sinpi_1_9 * x0;
  s1 = sinpi_4_9 * x0;
  s2 = sinpi_2_9 * x1;
  s3 = sinpi_1_9 * x1;
  s4 = sinpi_3_9 * x2;
  s5 = sinpi_4_9 * x3;
  s6 = sinpi_2_9 * x3;
  s7 = x0 + x1 - x3;

  x0 = s0 + s2 + s5;
  x1 = sinpi_3_9 * s7;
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

void fadst8(int input[8], out int output[8])
{
  tran_high_t s0, s1, s2, s3, s4, s5, s6, s7;

  tran_high_t x0 = input[7];
  tran_high_t x1 = input[0];
  tran_high_t x2 = input[5];
  tran_high_t x3 = input[2];
  tran_high_t x4 = input[3];
  tran_high_t x5 = input[4];
  tran_high_t x6 = input[1];
  tran_high_t x7 = input[6];

  // stage 1
  s0 = cospi_2_64 * x0 + cospi_30_64 * x1;
  s1 = cospi_30_64 * x0 - cospi_2_64 * x1;
  s2 = cospi_10_64 * x2 + cospi_22_64 * x3;
  s3 = cospi_22_64 * x2 - cospi_10_64 * x3;
  s4 = cospi_18_64 * x4 + cospi_14_64 * x5;
  s5 = cospi_14_64 * x4 - cospi_18_64 * x5;
  s6 = cospi_26_64 * x6 + cospi_6_64 * x7;
  s7 = cospi_6_64 * x6 - cospi_26_64 * x7;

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
  s4 = cospi_8_64 * x4 + cospi_24_64 * x5;
  s5 = cospi_24_64 * x4 - cospi_8_64 * x5;
  s6 = -cospi_24_64 * x6 + cospi_8_64 * x7;
  s7 = cospi_8_64 * x6 + cospi_24_64 * x7;

  x0 = s0 + s2;
  x1 = s1 + s3;
  x2 = s0 - s2;
  x3 = s1 - s3;
  x4 = fdct_round_shift(s4 + s6);
  x5 = fdct_round_shift(s5 + s7);
  x6 = fdct_round_shift(s4 - s6);
  x7 = fdct_round_shift(s5 - s7);

  // stage 3
  s2 = cospi_16_64 * (x2 + x3);
  s3 = cospi_16_64 * (x2 - x3);
  s6 = cospi_16_64 * (x6 + x7);
  s7 = cospi_16_64 * (x6 - x7);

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

void fadst16(int input[16], out int output[16])
{
  tran_high_t s0, s1, s2, s3, s4, s5, s6, s7, s8;
  tran_high_t s9, s10, s11, s12, s13, s14, s15;

  tran_high_t x0 = input[15];
  tran_high_t x1 = input[0];
  tran_high_t x2 = input[13];
  tran_high_t x3 = input[2];
  tran_high_t x4 = input[11];
  tran_high_t x5 = input[4];
  tran_high_t x6 = input[9];
  tran_high_t x7 = input[6];
  tran_high_t x8 = input[7];
  tran_high_t x9 = input[8];
  tran_high_t x10 = input[5];
  tran_high_t x11 = input[10];
  tran_high_t x12 = input[3];
  tran_high_t x13 = input[12];
  tran_high_t x14 = input[1];
  tran_high_t x15 = input[14];

  // stage 1
  s0 = x0 * cospi_1_64 + x1 * cospi_31_64;
  s1 = x0 * cospi_31_64 - x1 * cospi_1_64;
  s2 = x2 * cospi_5_64 + x3 * cospi_27_64;
  s3 = x2 * cospi_27_64 - x3 * cospi_5_64;
  s4 = x4 * cospi_9_64 + x5 * cospi_23_64;
  s5 = x4 * cospi_23_64 - x5 * cospi_9_64;
  s6 = x6 * cospi_13_64 + x7 * cospi_19_64;
  s7 = x6 * cospi_19_64 - x7 * cospi_13_64;
  s8 = x8 * cospi_17_64 + x9 * cospi_15_64;
  s9 = x8 * cospi_15_64 - x9 * cospi_17_64;
  s10 = x10 * cospi_21_64 + x11 * cospi_11_64;
  s11 = x10 * cospi_11_64 - x11 * cospi_21_64;
  s12 = x12 * cospi_25_64 + x13 * cospi_7_64;
  s13 = x12 * cospi_7_64 - x13 * cospi_25_64;
  s14 = x14 * cospi_29_64 + x15 * cospi_3_64;
  s15 = x14 * cospi_3_64 - x15 * cospi_29_64;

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
  s8 = x8 * cospi_4_64 + x9 * cospi_28_64;
  s9 = x8 * cospi_28_64 - x9 * cospi_4_64;
  s10 = x10 * cospi_20_64 + x11 * cospi_12_64;
  s11 = x10 * cospi_12_64 - x11 * cospi_20_64;
  s12 = -x12 * cospi_28_64 + x13 * cospi_4_64;
  s13 = x12 * cospi_4_64 + x13 * cospi_28_64;
  s14 = -x14 * cospi_12_64 + x15 * cospi_20_64;
  s15 = x14 * cospi_20_64 + x15 * cospi_12_64;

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
  s4 = x4 * cospi_8_64 + x5 * cospi_24_64;
  s5 = x4 * cospi_24_64 - x5 * cospi_8_64;
  s6 = -x6 * cospi_24_64 + x7 * cospi_8_64;
  s7 = x6 * cospi_8_64 + x7 * cospi_24_64;
  s8 = x8;
  s9 = x9;
  s10 = x10;
  s11 = x11;
  s12 = x12 * cospi_8_64 + x13 * cospi_24_64;
  s13 = x12 * cospi_24_64 - x13 * cospi_8_64;
  s14 = -x14 * cospi_24_64 + x15 * cospi_8_64;
  s15 = x14 * cospi_8_64 + x15 * cospi_24_64;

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
  s2 = (-cospi_16_64) * (x2 + x3);
  s3 = cospi_16_64 * (x2 - x3);
  s6 = cospi_16_64 * (x6 + x7);
  s7 = cospi_16_64 * (-x6 + x7);
  s10 = cospi_16_64 * (x10 + x11);
  s11 = cospi_16_64 * (-x10 + x11);
  s14 = (-cospi_16_64) * (x14 + x15);
  s15 = cospi_16_64 * (x14 - x15);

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

void fdct32(int input[32], out int output[32], bool round)
{
  tran_high_t step[32];
  // Stage 1
  step[0] = input[0] + input[(32 - 1)];
  step[1] = input[1] + input[(32 - 2)];
  step[2] = input[2] + input[(32 - 3)];
  step[3] = input[3] + input[(32 - 4)];
  step[4] = input[4] + input[(32 - 5)];
  step[5] = input[5] + input[(32 - 6)];
  step[6] = input[6] + input[(32 - 7)];
  step[7] = input[7] + input[(32 - 8)];
  step[8] = input[8] + input[(32 - 9)];
  step[9] = input[9] + input[(32 - 10)];
  step[10] = input[10] + input[(32 - 11)];
  step[11] = input[11] + input[(32 - 12)];
  step[12] = input[12] + input[(32 - 13)];
  step[13] = input[13] + input[(32 - 14)];
  step[14] = input[14] + input[(32 - 15)];
  step[15] = input[15] + input[(32 - 16)];
  step[16] = -input[16] + input[(32 - 17)];
  step[17] = -input[17] + input[(32 - 18)];
  step[18] = -input[18] + input[(32 - 19)];
  step[19] = -input[19] + input[(32 - 20)];
  step[20] = -input[20] + input[(32 - 21)];
  step[21] = -input[21] + input[(32 - 22)];
  step[22] = -input[22] + input[(32 - 23)];
  step[23] = -input[23] + input[(32 - 24)];
  step[24] = -input[24] + input[(32 - 25)];
  step[25] = -input[25] + input[(32 - 26)];
  step[26] = -input[26] + input[(32 - 27)];
  step[27] = -input[27] + input[(32 - 28)];
  step[28] = -input[28] + input[(32 - 29)];
  step[29] = -input[29] + input[(32 - 30)];
  step[30] = -input[30] + input[(32 - 31)];
  step[31] = -input[31] + input[(32 - 32)];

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

  output[20] = dct_32_scale(-step[20] + step[27], cospi_16_64);
  output[21] = dct_32_scale(-step[21] + step[26], cospi_16_64);
  output[22] = dct_32_scale(-step[22] + step[25], cospi_16_64);
  output[23] = dct_32_scale(-step[23] + step[24], cospi_16_64);

  output[24] = dct_32_scale(step[24] + step[23], cospi_16_64);
  output[25] = dct_32_scale(step[25] + step[22], cospi_16_64);
  output[26] = dct_32_scale(step[26] + step[21], cospi_16_64);
  output[27] = dct_32_scale(step[27] + step[20], cospi_16_64);

  output[28] = step[28];
  output[29] = step[29];
  output[30] = step[30];
  output[31] = step[31];

  // dump the magnitude by 4, hence the intermediate values are within
  // the range of 16 bits.
  if (round) {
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
  step[0] = output[0] + output[(8 - 1)];
  step[1] = output[1] + output[(8 - 2)];
  step[2] = output[2] + output[(8 - 3)];
  step[3] = output[3] + output[(8 - 4)];
  step[4] = -output[4] + output[(8 - 5)];
  step[5] = -output[5] + output[(8 - 6)];
  step[6] = -output[6] + output[(8 - 7)];
  step[7] = -output[7] + output[(8 - 8)];
  step[8] = output[8];
  step[9] = output[9];
  step[10] = dct_32_scale(-output[10] + output[13], cospi_16_64);
  step[11] = dct_32_scale(-output[11] + output[12], cospi_16_64);
  step[12] = dct_32_scale(output[12] + output[11], cospi_16_64);
  step[13] = dct_32_scale(output[13] + output[10], cospi_16_64);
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
  output[5] = dct_32_scale(-step[5] + step[6], cospi_16_64);
  output[6] = dct_32_scale(step[6] + step[5], cospi_16_64);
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
  output[18] = dct_32_rotate(step[18], -cospi_8_64, step[29], cospi_24_64);
  output[19] = dct_32_rotate(step[19], -cospi_8_64, step[28], cospi_24_64);
  output[20] = dct_32_rotate(step[20], -cospi_24_64, step[27], -cospi_8_64);
  output[21] = dct_32_rotate(step[21], -cospi_24_64, step[26], -cospi_8_64);
  output[22] = step[22];
  output[23] = step[23];
  output[24] = step[24];
  output[25] = step[25];
  output[26] = dct_32_rotate(step[26], cospi_24_64, step[21], -cospi_8_64);
  output[27] = dct_32_rotate(step[27], cospi_24_64, step[20], -cospi_8_64);
  output[28] = dct_32_rotate(step[28], cospi_8_64, step[19], cospi_24_64);
  output[29] = dct_32_rotate(step[29], cospi_8_64, step[18], cospi_24_64);
  output[30] = step[30];
  output[31] = step[31];

  // Stage 5
  step[0] = dct_32_scale(output[0] + output[1], cospi_16_64);
  step[1] = dct_32_scale(-output[1] + output[0], cospi_16_64);
  step[2] = dct_32_rotate(output[2], cospi_24_64, output[3], cospi_8_64);
  step[3] = BIT_DEPTH > 8
      ? round14(minus(product(output[3], cospi_24_64), product(output[2], cospi_8_64)))
      : dct_32_round(output[3] * cospi_24_64 - output[2] * cospi_8_64);
  step[4] = output[4] + output[5];
  step[5] = -output[5] + output[4];
  step[6] = -output[6] + output[7];
  step[7] = output[7] + output[6];
  step[8] = output[8];
  step[9] = dct_32_rotate(output[9], -cospi_8_64, output[14], cospi_24_64);
  step[10] = dct_32_rotate(output[10], -cospi_24_64, output[13], -cospi_8_64);
  step[11] = output[11];
  step[12] = output[12];
  step[13] = dct_32_rotate(output[13], cospi_24_64, output[10], -cospi_8_64);
  step[14] = dct_32_rotate(output[14], cospi_8_64, output[9], cospi_24_64);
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
  output[4] = dct_32_rotate(step[4], cospi_28_64, step[7], cospi_4_64);
  output[5] = dct_32_rotate(step[5], cospi_12_64, step[6], cospi_20_64);
  output[6] = dct_32_rotate(step[6], cospi_12_64, step[5], -cospi_20_64);
  output[7] = dct_32_rotate(step[7], cospi_28_64, step[4], -cospi_4_64);
  output[8] = step[8] + step[9];
  output[9] = -step[9] + step[8];
  output[10] = -step[10] + step[11];
  output[11] = step[11] + step[10];
  output[12] = step[12] + step[13];
  output[13] = -step[13] + step[12];
  output[14] = -step[14] + step[15];
  output[15] = step[15] + step[14];

  output[16] = step[16];
  output[17] = dct_32_rotate(step[17], -cospi_4_64, step[30], cospi_28_64);
  output[18] = dct_32_rotate(step[18], -cospi_28_64, step[29], -cospi_4_64);
  output[19] = step[19];
  output[20] = step[20];
  output[21] = dct_32_rotate(step[21], -cospi_20_64, step[26], cospi_12_64);
  output[22] = dct_32_rotate(step[22], -cospi_12_64, step[25], -cospi_20_64);
  output[23] = step[23];
  output[24] = step[24];
  output[25] = dct_32_rotate(step[25], cospi_12_64, step[22], -cospi_20_64);
  output[26] = dct_32_rotate(step[26], cospi_20_64, step[21], cospi_12_64);
  output[27] = step[27];
  output[28] = step[28];
  output[29] = dct_32_rotate(step[29], cospi_28_64, step[18], -cospi_4_64);
  output[30] = dct_32_rotate(step[30], cospi_4_64, step[17], cospi_28_64);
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
  step[8] = dct_32_rotate(output[8], cospi_30_64, output[15], cospi_2_64);
  step[9] = dct_32_rotate(output[9], cospi_14_64, output[14], cospi_18_64);
  step[10] = dct_32_rotate(output[10], cospi_22_64, output[13], cospi_10_64);
  step[11] = dct_32_rotate(output[11], cospi_6_64, output[12], cospi_26_64);
  step[12] = dct_32_rotate(output[12], cospi_6_64, output[11], -cospi_26_64);
  step[13] = dct_32_rotate(output[13], cospi_22_64, output[10], -cospi_10_64);
  step[14] = dct_32_rotate(output[14], cospi_14_64, output[9], -cospi_18_64);
  step[15] = dct_32_rotate(output[15], cospi_30_64, output[8], -cospi_2_64);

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

  output[1] = dct_32_rotate(step[16], cospi_31_64, step[31], cospi_1_64);
  output[17] = dct_32_rotate(step[17], cospi_15_64, step[30], cospi_17_64);
  output[9] = dct_32_rotate(step[18], cospi_23_64, step[29], cospi_9_64);
  output[25] = dct_32_rotate(step[19], cospi_7_64, step[28], cospi_25_64);
  output[5] = dct_32_rotate(step[20], cospi_27_64, step[27], cospi_5_64);
  output[21] = dct_32_rotate(step[21], cospi_11_64, step[26], cospi_21_64);
  output[13] = dct_32_rotate(step[22], cospi_19_64, step[25], cospi_13_64);
  output[29] = dct_32_rotate(step[23], cospi_3_64, step[24], cospi_29_64);
  output[3] = dct_32_rotate(step[24], cospi_3_64, step[23], -cospi_29_64);
  output[19] = dct_32_rotate(step[25], cospi_19_64, step[22], -cospi_13_64);
  output[11] = dct_32_rotate(step[26], cospi_11_64, step[21], -cospi_21_64);
  output[27] = dct_32_rotate(step[27], cospi_27_64, step[20], -cospi_5_64);
  output[7] = dct_32_rotate(step[28], cospi_7_64, step[19], -cospi_25_64);
  output[23] = dct_32_rotate(step[29], cospi_23_64, step[18], -cospi_9_64);
  output[15] = dct_32_rotate(step[30], cospi_15_64, step[17], -cospi_17_64);
  output[31] = dct_32_rotate(step[31], cospi_31_64, step[16], -cospi_1_64);
}


// One column of the forward transform: libvpx's 1D function for the size and type.
//
// Here and in the inverse transforms, the size is a generic parameter and the loops unroll, so
// every array index is a constant and the arrays stay in registers. With the size a value known
// only at run time they went to local memory, which made the transforms a large part of every
// block's coding on CUDA and of every intra block's on both runtimes.
void forward_1d<let N : int>(bool adst, int input[32], out int output[32])
{
    output = input;
    if (N == 4)
    {
        int i4[4];
        int o4[4];
        [ForceUnroll]
        for (uint k = 0; k < 4; k++)
            i4[k] = input[k];
        if (adst)
            fadst4(i4, o4);
        else
            fdct4(i4, o4);
        [ForceUnroll]
        for (uint k = 0; k < 4; k++)
            output[k] = o4[k];
    }
    else if (N == 8)
    {
        int i8[8];
        int o8[8];
        [ForceUnroll]
        for (uint k = 0; k < 8; k++)
            i8[k] = input[k];
        if (adst)
            fadst8(i8, o8);
        else
            fdct8(i8, o8);
        [ForceUnroll]
        for (uint k = 0; k < 8; k++)
            output[k] = o8[k];
    }
    else if (N == 16)
    {
        int i16[16];
        int o16[16];
        [ForceUnroll]
        for (uint k = 0; k < 16; k++)
            i16[k] = input[k];
        if (adst)
            fadst16(i16, o16);
        else
            fdct16(i16, o16);
        [ForceUnroll]
        for (uint k = 0; k < 16; k++)
            output[k] = o16[k];
    }
    else
    {
        fdct32(input, output, false);
    }
}

// forward_2d for one size, N x N. Each pass works in place: thread i reads all of its column (then
// row) before it writes it, and no other thread touches it.
void forward_2d_n<let N : int>(uint thread, uint tx_type)
{
    uint n = uint(N);
    bool adst_columns = tx_type == ADST_DCT || tx_type == ADST_ADST;
    bool adst_rows = tx_type == DCT_ADST || tx_type == ADST_ADST;
    if (thread < n)
    {
        uint i = thread;
        int tin[32];
        int tout[32];
        [ForceUnroll]
        for (uint j = 0; j < 32; j++)
            tin[j] = j < n ? g_block[j * n + i] * (n == 4 ? 16 : 4) : 0;
        if (n == 4 && i == 0 && tin[0] != 0)
            tin[0] += 1;
        forward_1d<N>(adst_columns && n != 32, tin, tout);
        [ForceUnroll]
        for (uint j = 0; j < N; j++)
        {
            int t = tout[j];
            if (n == 16)
                t = (t + 1 + int(t < 0)) >> 2;
            else if (n == 32)
                t = (t + 1 + int(t > 0)) >> 2;
            g_block[j * n + i] = t;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (thread < n)
    {
        uint i = thread;
        int tin[32];
        int tout[32];
        [ForceUnroll]
        for (uint j = 0; j < 32; j++)
            tin[j] = j < n ? g_block[i * n + j] : 0;
        forward_1d<N>(adst_rows && n != 32, tin, tout);
        [ForceUnroll]
        for (uint j = 0; j < N; j++)
        {
            int t = tout[j];
            if (n == 4)
                t = (t + 1) >> 2;
            else if (n == 8)
                t = (t + int(t < 0)) >> 1;
            else if (n == 32)
                t = (t + 1 + int(t < 0)) >> 2;
            g_block[i * n + j] = t;
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

// The forward 2D transform of the residual in g_block into coefficients in g_block: libvpx's
// vp9_fht4x4_c, vp9_fht8x8_c and vp9_fht16x16_c (whose DCT_DCT paths compute the same as
// vpx_fdct*_c), and vpx_fdct32x32_c. 32x32 blocks are DCT only. `n` is the same in every thread.
public void forward_2d(uint thread, uint n, uint tx_type)
{
    if (n == 4)
        forward_2d_n<4>(thread, tx_type);
    else if (n == 8)
        forward_2d_n<8>(thread, tx_type);
    else if (n == 16 && MAX_TX_LOG2 >= 4)
        forward_2d_n<16>(thread, tx_type);
    else if (MAX_TX_LOG2 >= 5)
        forward_2d_n<32>(thread, tx_type);
}

// The inverse transforms: the specification's butterfly processes on an array T (8.7.1).

static const int COS64[33] = {
    16384, 16364, 16305, 16207, 16069, 15893, 15679, 15426, 15137, 14811, 14449, 14053, 13623,
    13160, 12665, 12140, 11585, 11003, 10394, 9760, 9102, 8423, 7723, 7005, 6270, 5520, 4756,
    3981, 3196, 2404, 1606, 804, 0,
};

int cos64(int angle)
{
    int a = angle & 127;
    if (a <= 32)
        return COS64[a];
    if (a <= 64)
        return -COS64[64 - a];
    if (a <= 96)
        return -COS64[a - 64];
    return COS64[128 - a];
}

int sin64(int angle)
{
    return cos64(angle - 32);
}

int round2(int x, uint n)
{
    return (x + (1 << (n - 1))) >> n;
}

uint brev<let BITS : int>(uint x)
{
    uint t = 0;
    [ForceUnroll]
    for (uint i = 0; i < BITS; i++)
        t |= ((x >> i) & 1) << (uint(BITS) - 1 - i);
    return t;
}

// The specification requires every value stored into T to fit in 8 bits more than a sample. `ok`
// turns false at the first that does not; the values computed after it are meaningless.
int checked(int value, inout bool ok)
{
    ok = ok && value >= -(128 << BIT_DEPTH) && value <= (128 << BIT_DEPTH) - 1;
    return value;
}

// B(a, b, angle, flip): a rotation, then the exchange of the outputs when `flip`.
void butterfly(inout int T[32], int a, int b, int angle, bool flip, inout bool ok)
{
    int x;
    int y;
    if (BIT_DEPTH > 8)
    {
        x = round14(minus(product(T[a], cos64(angle)), product(T[b], sin64(angle))));
        y = round14(plus(product(T[a], sin64(angle)), product(T[b], cos64(angle))));
    }
    else
    {
        x = round2(T[a] * cos64(angle) - T[b] * sin64(angle), 14);
        y = round2(T[a] * sin64(angle) + T[b] * cos64(angle), 14);
    }
    T[a] = checked(flip ? y : x, ok);
    T[b] = checked(flip ? x : y, ok);
}

// H(a, b, flip): the sum and the difference.
void hadamard(inout int T[32], int a, int b, bool flip, inout bool ok)
{
    int p = flip ? b : a;
    int q = flip ? a : b;
    int x = T[p];
    int y = T[q];
    T[p] = checked(x + y, ok);
    T[q] = checked(x - y, ok);
}

// SB(a, b, angle, flip): a rotation into S, without rounding; at 10 bits into W.
void butterfly_s(int T[32], inout int S[32], inout Wide W[16], int a, int b, int angle,
                 bool flip)
{
    if (BIT_DEPTH > 8)
    {
        Wide u = minus(product(T[a], cos64(angle)), product(T[b], sin64(angle)));
        Wide v = plus(product(T[a], sin64(angle)), product(T[b], cos64(angle)));
        W[a] = flip ? v : u;
        W[b] = flip ? u : v;
        return;
    }
    int x = T[a] * cos64(angle) - T[b] * sin64(angle);
    int y = T[a] * sin64(angle) + T[b] * cos64(angle);
    S[a] = flip ? y : x;
    S[b] = flip ? x : y;
}

// SH(a, b): the rounded sum and difference of two S values, at 10 bits W's, back into T.
void hadamard_s(inout int T[32], int S[32], Wide W[16], int a, int b, inout bool ok)
{
    if (BIT_DEPTH > 8)
    {
        T[a] = checked(round14(plus(W[a], W[b])), ok);
        T[b] = checked(round14(minus(W[a], W[b])), ok);
        return;
    }
    T[a] = checked(round2(S[a] + S[b], 14), ok);
    T[b] = checked(round2(S[a] - S[b], 14), ok);
}

// 8.7.1.3: one level `m` of the inverse DCT's recursion.
void idct_level<let M : int>(inout int T[32], inout bool ok)
{
    int m = M;
    int n0 = 1 << M;
    int n1 = n0 >> 1;
    int n2 = n0 >> 2;
    int n3 = n0 >> 3;
    if (m == 2)
        butterfly(T, 0, 1, 16, true, ok);
    [ForceUnroll]
    for (int i = 0; i < (1 << M) >> 2; i++)
        butterfly(T, n1 + i, n0 - 1 - i, 32 - int(brev<5>(uint(n1 + i))), false, ok);
    if (m >= 3)
    {
        [ForceUnroll]
        for (int i = 0; i < (1 << M) >> 3; i++)
            [ForceUnroll]
            for (int j = 0; j < 2; j++)
                hadamard(T, n1 + 4 * i + 2 * j, n1 + 1 + 4 * i + 2 * j, j == 1, ok);
    }
    if (m == 5)
    {
        [ForceUnroll]
        for (int i = 0; i < 2; i++)
            [ForceUnroll]
            for (int j = 0; j < 2; j++)
                butterfly(T, n0 - m + 3 - n2 * j - 4 * i, n1 + m - 4 + n2 * j + 4 * i,
                          28 - 16 * i + 56 * j, true, ok);
        [ForceUnroll]
        for (int i = 0; i < 2; i++)
            [ForceUnroll]
            for (int j = 0; j < 4; j++)
                hadamard(T, n1 + n3 * j + i, n1 + n2 - 5 + n3 * j - i, (j & 1) == 1, ok);
    }
    if (m >= 4)
    {
        [ForceUnroll]
        for (int i = 0; i <= int(M == 5); i++)
            [ForceUnroll]
            for (int j = 0; j < 2; j++)
                butterfly(T, n0 - m + 2 - i - n2 * j, n1 + m - 3 + i + n2 * j, 24 + 48 * j, true,
                          ok);
        [ForceUnroll]
        for (int i = 0; i <= 2 * M - 7; i++)
            [ForceUnroll]
            for (int j = 0; j < 2; j++)
                hadamard(T, n1 + n2 * j + i, n1 + n2 - 1 + n2 * j - i, (j & 1) == 1, ok);
    }
    if (m >= 3)
    {
        [ForceUnroll]
        for (int i = 0; i < (1 << M) >> 3; i++)
            butterfly(T, n0 - n3 - 1 - i, n1 + n3 + i, 16, true, ok);
    }
    [ForceUnroll]
    for (int i = 0; i < (1 << M) >> 1; i++)
        hadamard(T, i, n0 - 1 - i, false, ok);
}

// 8.7.1.2 and 8.7.1.3: the inverse DCT of length 1 << L. The specification's recursion runs
// level 2 first, then each larger level on the same array.
void idct<let L : int>(inout int T[32], inout bool ok)
{
    int copy[32] = T;
    [ForceUnroll]
    for (int i = 0; i < (1 << L); i++)
        T[i] = copy[brev<L>(uint(i))];
    idct_level<2>(T, ok);
    if (L >= 3)
        idct_level<3>(T, ok);
    if (L >= 4)
        idct_level<4>(T, ok);
    if (L >= 5)
        idct_level<5>(T, ok);
}

// 8.7.1.6.
void iadst4(inout int T[32], inout bool ok)
{
    if (BIT_DEPTH > 8)
    {
        // x0 to x3, as below.
        Wide w0 = plus(product(T[0], sinpi_1_9), product(T[2], sinpi_4_9));
        w0 = plus(w0, product(T[3], sinpi_2_9));
        Wide w1 = minus(product(T[0], sinpi_2_9), product(T[2], sinpi_1_9));
        w1 = minus(w1, product(T[3], sinpi_4_9));
        Wide w2 = product(checked(T[0] - T[2] + T[3], ok), sinpi_3_9);
        Wide w3 = product(T[1], sinpi_3_9);
        T[0] = checked(round14(plus(w0, w3)), ok);
        T[1] = checked(round14(plus(w1, w3)), ok);
        T[2] = checked(round14(w2), ok);
        T[3] = checked(round14(minus(plus(w0, w1), w3)), ok);
        return;
    }
    int s0 = sinpi_1_9 * T[0];
    int s1 = sinpi_2_9 * T[0];
    int s2 = sinpi_3_9 * T[1];
    int s3 = sinpi_4_9 * T[2];
    int s4 = sinpi_1_9 * T[2];
    int s5 = sinpi_2_9 * T[3];
    int s6 = sinpi_4_9 * T[3];
    int v = checked(T[0] - T[2] + T[3], ok);
    int s7 = sinpi_3_9 * v;
    int x0 = s0 + s3 + s5;
    int x1 = s1 - s4 - s6;
    int x2 = s7;
    int x3 = s2;
    T[0] = checked(round2(x0 + x3, 14), ok);
    T[1] = checked(round2(x1 + x3, 14), ok);
    T[2] = checked(round2(x2, 14), ok);
    T[3] = checked(round2(x0 + x1 - x3, 14), ok);
}

// 8.7.1.4.
void adst_input_permutation<let L : int>(inout int T[32])
{
    int n0 = 1 << L;
    int copy[32] = T;
    [ForceUnroll]
    for (int i = 0; i < (1 << L) / 2; i++)
    {
        T[2 * i] = copy[n0 - 1 - 2 * i];
        T[2 * i + 1] = copy[2 * i];
    }
}

// 8.7.1.5.
void adst_output_permutation<let L : int>(inout int T[32])
{
    int copy[32] = T;
    [ForceUnroll]
    for (int a = 0; a < 2; a++)
        [ForceUnroll]
        for (int b = 0; b < 2; b++)
            [ForceUnroll]
            for (int c = 0; c < 2; c++)
            {
                if (L == 4)
                {
                    [ForceUnroll]
                    for (int d = 0; d < 2; d++)
                        T[8 * a + 4 * b + 2 * c + d] = copy[8 * (d ^ c) + 4 * (c ^ b) + 2 * (b ^ a) + a];
                }
                else
                {
                    T[4 * a + 2 * b + c] = copy[4 * (c ^ b) + 2 * (b ^ a) + a];
                }
            }
}

// 8.7.1.7.
void iadst8(inout int T[32], inout bool ok)
{
    int S[32];
    Wide W[16];
    adst_input_permutation<3>(T);
    [ForceUnroll]
    for (int i = 0; i < 4; i++)
        butterfly_s(T, S, W, 2 * i, 1 + 2 * i, 30 - 8 * i, true);
    [ForceUnroll]
    for (int i = 0; i < 4; i++)
        hadamard_s(T, S, W, i, 4 + i, ok);
    [ForceUnroll]
    for (int i = 0; i < 2; i++)
        butterfly_s(T, S, W, 4 + 3 * i, 5 + i, 24 - 16 * i, true);
    [ForceUnroll]
    for (int i = 0; i < 2; i++)
        hadamard_s(T, S, W, 4 + i, 6 + i, ok);
    [ForceUnroll]
    for (int i = 0; i < 2; i++)
        hadamard(T, i, 2 + i, false, ok);
    [ForceUnroll]
    for (int i = 0; i < 2; i++)
        butterfly(T, 2 + 4 * i, 3 + 4 * i, 16, true, ok);
    adst_output_permutation<3>(T);
    [ForceUnroll]
    for (int i = 0; i < 4; i++)
        T[1 + 2 * i] = -T[1 + 2 * i];
}

// 8.7.1.8.
void iadst16(inout int T[32], inout bool ok)
{
    int S[32];
    Wide W[16];
    adst_input_permutation<4>(T);
    [ForceUnroll]
    for (int i = 0; i < 8; i++)
        butterfly_s(T, S, W, 2 * i, 1 + 2 * i, 31 - 4 * i, true);
    [ForceUnroll]
    for (int i = 0; i < 8; i++)
        hadamard_s(T, S, W, i, 8 + i, ok);
    [ForceUnroll]
    for (int i = 0; i < 4; i++)
        butterfly_s(T, S, W, 8 + 2 * i, 9 + 2 * i, 28 - 16 * i, true);
    [ForceUnroll]
    for (int i = 0; i < 4; i++)
        hadamard_s(T, S, W, 8 + i, 12 + i, ok);
    [ForceUnroll]
    for (int i = 0; i < 4; i++)
        hadamard(T, i, 4 + i, false, ok);
    [ForceUnroll]
    for (int i = 0; i < 2; i++)
        [ForceUnroll]
        for (int j = 0; j < 2; j++)
            butterfly_s(T, S, W, 4 + 8 * i + 3 * j, 5 + 8 * i + j, 24 - 16 * j, true);
    [ForceUnroll]
    for (int i = 0; i < 2; i++)
        [ForceUnroll]
        for (int j = 0; j < 2; j++)
            hadamard_s(T, S, W, 4 + 8 * j + i, 6 + 8 * j + i, ok);
    [ForceUnroll]
    for (int i = 0; i < 2; i++)
        [ForceUnroll]
        for (int j = 0; j < 2; j++)
            hadamard(T, 8 * j + i, 2 + 8 * j + i, false, ok);
    [ForceUnroll]
    for (int i = 0; i < 2; i++)
        [ForceUnroll]
        for (int j = 0; j < 2; j++)
            butterfly(T, 2 + 4 * j + 8 * i, 3 + 4 * j + 8 * i, 48 + 64 * (i ^ j), false, ok);
    adst_output_permutation<4>(T);
    [ForceUnroll]
    for (int i = 0; i < 2; i++)
        [ForceUnroll]
        for (int j = 0; j < 2; j++)
            T[1 + 12 * j + 2 * i] = -T[1 + 12 * j + 2 * i];
}

void inverse_1d<let L : int>(inout int T[32], bool adst, inout bool ok)
{
    if (!adst)
        idct<L>(T, ok);
    else if (L == 2)
        iadst4(T, ok);
    else if (L == 3)
        iadst8(T, ok);
    else
        iadst16(T, ok);
}

// inverse_2d for one size, 1 << L square.
bool inverse_2d_l<let L : int>(uint thread, uint tx_type)
{
    uint n = 1u << L;
    bool adst_rows = tx_type == DCT_ADST || tx_type == ADST_ADST;
    bool adst_columns = tx_type == ADST_DCT || tx_type == ADST_ADST;
    bool ok = true;
    if (thread == 0)
        g_conformant = 1;
    GroupMemoryBarrierWithGroupSync();
    if (thread < n)
    {
        int T[32];
        [ForceUnroll]
        for (uint j = 0; j < 32; j++)
            T[j] = j < n ? checked(g_block[thread * n + j], ok) : 0;
        inverse_1d<L>(T, adst_rows, ok);
        [ForceUnroll]
        for (uint j = 0; j < (1u << L); j++)
            g_block[thread * n + j] = T[j];
    }
    GroupMemoryBarrierWithGroupSync();
    if (thread < n)
    {
        int T[32];
        [ForceUnroll]
        for (uint i = 0; i < 32; i++)
            T[i] = i < n ? g_block[i * n + thread] : 0;
        inverse_1d<L>(T, adst_columns, ok);
        uint shift = min(6u, uint(L) + 2);
        [ForceUnroll]
        for (uint i = 0; i < (1u << L); i++)
            g_block[i * n + thread] = round2(T[i], shift);
    }
    if (!ok)
        g_conformant = 0;
    GroupMemoryBarrierWithGroupSync();
    bool conformant = g_conformant != 0;
    GroupMemoryBarrierWithGroupSync();
    return conformant;
}

// The 8.7.2 2D inverse transform of the dequantized coefficients in g_block into residuals in
// g_block, after the final rounding. `n_log2` is 2 for 4x4 up to 5 for 32x32, the same in every
// thread.
//
// Returns whether the block conforms: the coefficients and every value the transform stores fit
// in the bits the specification allows (`checked`). Where they do not, decoders disagree and
// g_block holds no meaningful residual; the caller halves the levels and tries again, as vp9e-ref's
// reconstruct_conforming does.
public bool inverse_2d(uint thread, int n_log2, uint tx_type)
{
    if (n_log2 == 2)
        return inverse_2d_l<2>(thread, tx_type);
    if (n_log2 == 3)
        return inverse_2d_l<3>(thread, tx_type);
    if (n_log2 == 4 && MAX_TX_LOG2 >= 4)
        return inverse_2d_l<4>(thread, tx_type);
    if (MAX_TX_LOG2 >= 5)
        return inverse_2d_l<5>(thread, tx_type);
    return false;
}

// Up to eight 4x4 blocks at once, for blocks coded in 4x4 transforms: block b's values in g_block
// from 16 b on, raster order, each transformed as forward_2d and inverse_2d transform one block:
// thread 4 b + i takes column i, then row i, of block b, `tx_type` being block b's type.

// forward_2d for eight 4x4 blocks, in place as forward_2d_n.
public void forward_4x4_batch(uint thread, uint tx_type)
{
    bool adst_columns = tx_type == ADST_DCT || tx_type == ADST_ADST;
    bool adst_rows = tx_type == DCT_ADST || tx_type == ADST_ADST;
    uint at = (thread / 4) * 16;
    uint i = thread % 4;
    {
        int tin[32];
        int tout[32];
        [ForceUnroll]
        for (uint j = 0; j < 32; j++)
            tin[j] = j < 4 ? g_block[at + j * 4 + i] * 16 : 0;
        if (i == 0 && tin[0] != 0)
            tin[0] += 1;
        forward_1d<4>(adst_columns, tin, tout);
        [ForceUnroll]
        for (uint j = 0; j < 4; j++)
            g_block[at + j * 4 + i] = tout[j];
    }
    GroupMemoryBarrierWithGroupSync();
    {
        int tin[32];
        int tout[32];
        [ForceUnroll]
        for (uint j = 0; j < 32; j++)
            tin[j] = j < 4 ? g_block[at + i * 4 + j] : 0;
        forward_1d<4>(adst_rows, tin, tout);
        [ForceUnroll]
        for (uint j = 0; j < 4; j++)
            g_block[at + i * 4 + j] = (tout[j] + 1) >> 2;
    }
    GroupMemoryBarrierWithGroupSync();
}

// forward_2d for four 8x8 blocks, in place likewise: block b's values from 64 b on, thread 8 b + i
// taking its column i, then its row i.
public void forward_8x8_batch(uint thread, uint tx_type)
{
    bool adst_columns = tx_type == ADST_DCT || tx_type == ADST_ADST;
    bool adst_rows = tx_type == DCT_ADST || tx_type == ADST_ADST;
    uint at = (thread / 8) * 64;
    uint i = thread % 8;
    {
        int tin[32];
        int tout[32];
        [ForceUnroll]
        for (uint j = 0; j < 32; j++)
            tin[j] = j < 8 ? g_block[at + j * 8 + i] * 4 : 0;
        forward_1d<8>(adst_columns, tin, tout);
        [ForceUnroll]
        for (uint j = 0; j < 8; j++)
            g_block[at + j * 8 + i] = tout[j];
    }
    GroupMemoryBarrierWithGroupSync();
    {
        int tin[32];
        int tout[32];
        [ForceUnroll]
        for (uint j = 0; j < 32; j++)
            tin[j] = j < 8 ? g_block[at + i * 8 + j] : 0;
        forward_1d<8>(adst_rows, tin, tout);
        [ForceUnroll]
        for (uint j = 0; j < 8; j++)
            g_block[at + i * 8 + j] = (tout[j] + int(tout[j] < 0)) >> 1;
    }
    GroupMemoryBarrierWithGroupSync();
}

static groupshared uint g_conformant8[8];

// inverse_2d for the 4x4 blocks whose bits are set in `blocks`: returns those of them that
// conform.
uint inverse_4x4_batch(uint thread, uint blocks, uint tx_type)
{
    bool adst_rows = tx_type == DCT_ADST || tx_type == ADST_ADST;
    bool adst_columns = tx_type == ADST_DCT || tx_type == ADST_ADST;
    if (thread < 8)
        g_conformant8[thread] = 1;
    GroupMemoryBarrierWithGroupSync();
    uint at = (thread / 4) * 16;
    uint i = thread % 4;
    bool mine = ((blocks >> (thread / 4)) & 1) != 0;
    bool ok = true;
    if (mine)
    {
        int T[32];
        [ForceUnroll]
        for (uint j = 0; j < 32; j++)
            T[j] = j < 4 ? checked(g_block[at + i * 4 + j], ok) : 0;
        inverse_1d<2>(T, adst_rows, ok);
        [ForceUnroll]
        for (uint j = 0; j < 4; j++)
            g_block[at + i * 4 + j] = T[j];
    }
    GroupMemoryBarrierWithGroupSync();
    if (mine)
    {
        int T[32];
        [ForceUnroll]
        for (uint j = 0; j < 32; j++)
            T[j] = j < 4 ? g_block[at + j * 4 + i] : 0;
        inverse_1d<2>(T, adst_columns, ok);
        [ForceUnroll]
        for (uint j = 0; j < 4; j++)
            g_block[at + j * 4 + i] = round2(T[j], 4);
        if (!ok)
            g_conformant8[thread / 4] = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    uint conformant = 0;
    for (uint b = 0; b < 8; b++)
        conformant |= g_conformant8[b] != 0 ? 1u << b : 0u;
    GroupMemoryBarrierWithGroupSync();
    return conformant & blocks;
}

// Quantization: libvpx's realtime quantizer (vp9_quantize_fp_c and vp9_quantize_fp_32x32_c, or
// vp9_highbd_quantize_fp_c and its 32x32), as vp9e-ref's quant module computes it. `k` selects DC
// (0) or AC (1).
public struct Quantizer
{
    public int dequant[2];
    public int round[2];
    public int quant[2];
};

// libvpx clamps a magnitude to 16 bits at 8 bits only. Without it nothing needs more than 32:
// 10-bit residuals give coefficients of up to 130,942, and `quant` is at most 7,281 (quantizer
// index 1), or 16,384 for DC with an index below the frame's.
int limited(int magnitude)
{
    return BIT_DEPTH > 8 ? magnitude : clamp(magnitude, -32768, 32767);
}

// DC's and AC's values are chosen by a constant index: `q.dequant[k]` indexed the arrays of the
// copy of `q` by a value, which put them in local memory (see forward_1d).
public int quantize(int coeff, bool is32, Quantizer q, uint k)
{
    int dequant = k == 0 ? q.dequant[0] : q.dequant[1];
    int round = k == 0 ? q.round[0] : q.round[1];
    int quant = k == 0 ? q.quant[0] : q.quant[1];
    int a = abs(coeff);
    int magnitude = 0;
    if (is32)
    {
        if (a >= (dequant >> 2))
            magnitude = (limited(a + ((round + 1) >> 1)) * quant) >> 15;
    }
    else
    {
        magnitude = (limited(a + round) * quant) >> 16;
    }
    return coeff < 0 ? -magnitude : magnitude;
}

// The decoder's dequantization (8.6.2): 32x32 coefficients are halved, truncating toward zero.
public int dequantize(int level, bool is32, Quantizer q, uint k)
{
    return level * (k == 0 ? q.dequant[0] : q.dequant[1]) / (is32 ? 2 : 1);
}

// Whether any of the block's levels in g_levels is nonzero.
public bool any_level(uint thread, uint size)
{
    if (thread == 0)
        g_nonzero = 0;
    GroupMemoryBarrierWithGroupSync();
    for (uint k = thread; k < size * size; k += 32)
        if (g_levels[k] != 0)
            g_nonzero = 1;
    GroupMemoryBarrierWithGroupSync();
    bool any = g_nonzero != 0;
    GroupMemoryBarrierWithGroupSync();
    return any;
}

// Reconstructs the residual of the levels in g_levels into g_block, as vp9e-ref's
// reconstruct_conforming does: levels that would take the inverse transform out of the range the
// specification requires (`checked`) are halved toward zero until they conform. After 15 halvings
// every level is zero, which always conforms. Returns the number of halvings; g_levels holds the
// final levels.
public uint reconstruct_levels(uint thread, int tx_log2, uint tx_type, Quantizer q)
{
    uint size = 1u << tx_log2;
    bool is32 = tx_log2 == 5;
    uint halvings = 0;
    for (; halvings < 16; halvings++)
    {
        for (uint k = thread; k < size * size; k += 32)
            g_block[k] = dequantize(g_levels[k], is32, q, k == 0 ? 0 : 1);
        GroupMemoryBarrierWithGroupSync();
        if (inverse_2d(thread, tx_log2, tx_type))
            break;
        for (uint k = thread; k < size * size; k += 32)
            g_levels[k] /= 2;
        GroupMemoryBarrierWithGroupSync();
    }
    return halvings;
}

// reconstruct_levels for the 4x4 blocks whose bits are set in `blocks`, laid out as
// forward_4x4_batch's, `q` and `tx_type` being thread 4 b + r's block's: each block's levels
// halved until it conforms, as reconstruct_levels halves one block's. Thread 4 b + r takes block
// b's row r.
public void reconstruct_levels_batch(uint thread, uint blocks, Quantizer q, uint tx_type)
{
    uint b = thread / 4;
    uint at = b * 16 + (thread % 4) * 4;
    uint pending = blocks;
    for (uint halvings = 0; halvings < 16 && pending != 0; halvings++)
    {
        bool mine = ((pending >> b) & 1) != 0;
        if (mine)
            for (uint i = 0; i < 4; i++)
                g_block[at + i] = dequantize(g_levels[at + i], false, q, at + i == b * 16 ? 0 : 1);
        GroupMemoryBarrierWithGroupSync();
        pending &= ~inverse_4x4_batch(thread, pending, tx_type);
        if (((pending >> b) & 1) != 0)
            for (uint i = 0; i < 4; i++)
                g_levels[at + i] /= 2;
        GroupMemoryBarrierWithGroupSync();
    }
}
