// One transform block of a frame being coded, shared by the frame coding kernels: the intra
// predictors the GPU uses, DC, V, H and TM, by the specification's edge rules (8.5.1), and the
// residual of a prediction: libvpx's forward transform and realtime quantizer, the
// specification's reconstruction, with levels that would break its 16-bit range halved until they
// conform. vp9e-ref's encoder computes exactly the same. For mode decision, residual_gain measures
// what coding a residual would gain and cost, without coding it.
//
// Samples are 8-bit, four to a 32-bit word. Every thread of a 32-thread workgroup calls these
// functions together.

import transform;

public static const uint DC_PRED = 0;
public static const uint V_PRED = 1;
public static const uint H_PRED = 2;
public static const uint TM_PRED = 9;

// The prediction of the transform block being coded, in raster order.
public static groupshared int g_pred[32 * 32];
// The edges of the block being predicted: above[-1] at index 0, then up to 64 samples.
static groupshared int g_above[65];
static groupshared int g_left[64];

// The 8-bit sample at (x, y) of a plane with `stride` samples per row.
public int sample(uint* plane, uint stride, uint x, uint y)
{
    return int((plane[y * (stride / 4) + x / 4] >> ((x % 4) * 8)) & 0xff);
}

// Loads the edges of a size x size square at (x, y) of a plane into g_above and g_left, by the
// specification's rules: 127 above and 129 to the left where there is nothing, positions past
// the mode-info-aligned frame clamped to its last column and row.
public void load_edges(uint* recon, uint stride, uint x, uint y, uint size, bool have_above,
                       bool have_left, uint max_x, uint max_y, uint t)
{
    for (uint i = t; i < size; i += 32)
    {
        g_above[1 + i] = have_above ? sample(recon, stride, min(max_x, x + i), y - 1) : 127;
        g_left[i] = have_left ? sample(recon, stride, x - 1, min(max_y, y + i)) : 129;
    }
    if (t == 0)
    {
        if (have_above && have_left)
            g_above[0] = sample(recon, stride, min(max_x, x - 1), y - 1);
        else
            g_above[0] = have_above ? 129 : 127;
    }
    GroupMemoryBarrierWithGroupSync();
}

// The DC value of a size x size square from the loaded edges (8.5.1).
public int dc_value(uint size, bool have_above, bool have_left)
{
    uint log2 = firstbithigh(size);
    int above = 0;
    int left = 0;
    for (uint i = 0; i < size; i++)
    {
        above += g_above[1 + i];
        left += g_left[i];
    }
    if (have_above && have_left)
        return (above + left + int(size)) >> (log2 + 1);
    if (have_left)
        return (left + (1 << (log2 - 1))) >> log2;
    if (have_above)
        return (above + (1 << (log2 - 1))) >> log2;
    return 128;
}

// The prediction of sample (i, j), row i, of a square from the loaded edges.
public int predict(uint mode, uint i, uint j, int dc)
{
    if (mode == V_PRED)
        return g_above[1 + j];
    if (mode == H_PRED)
        return g_left[i];
    if (mode == TM_PRED)
        return clamp(g_above[1 + j] + g_left[i] - g_above[0], 0, 255);
    return dc;
}

// The transform type of an intra block's transform block: chroma and 32x32 blocks use DCT_DCT,
// luma otherwise the type the mode implies.
public uint tx_type_of(uint plane, uint tx_log2, uint mode)
{
    if (plane > 0 || tx_log2 == 5)
        return DCT_DCT;
    if (mode == V_PRED)
        return ADST_DCT;
    if (mode == H_PRED)
        return DCT_ADST;
    if (mode == TM_PRED)
        return ADST_ADST;
    return DCT_DCT;
}

// Fills g_pred with the prediction of a size x size square by `mode` from the loaded edges.
public void predict_intra(uint mode, uint size, int dc, uint t)
{
    for (uint k = t; k < size * size; k += 32)
        g_pred[k] = predict(mode, k / size, k % size, dc);
}

// Fills g_pred with the size x size square at (x, y) of a plane: an inter block's prediction, which
// is made whole before its transform blocks are coded.
public void load_prediction(uint* plane, uint stride, uint x, uint y, uint size, uint t)
{
    for (uint k = t; k < size * size; k += 32)
        g_pred[k] = sample(plane, stride, x + k % size, y + k / size);
}

// Writes the prediction in g_pred as the reconstruction of the size x size square at (x, y): a
// skipped block has no residual.
public void store_prediction(uint* recon, uint stride, uint x, uint y, uint size, uint t)
{
    uint words = size / 4;
    for (uint k = t; k < size * words; k += 32)
    {
        uint i = k / words;
        uint w = k % words;
        uint packed = 0;
        for (uint b = 0; b < 4; b++)
            packed |= uint(g_pred[i * size + w * 4 + b]) << (b * 8);
        recon[(y + i) * (stride / 4) + x / 4 + w] = packed;
    }
    AllMemoryBarrierWithGroupSync();
}

// What coding a transform block's residual gains, and what it costs.
public struct Gain
{
    // The squared error it removes, on the coefficients against their dequantized levels, in
    // sixteenths of a squared sample: transforms to 16x16 scale by 8, 32x32 by 4.
    public int64_t error;
    // An estimate of its rate in 1/512 bits, libvpx's block_yrd's: four bits per unit of level,
    // one for the block, nothing if every level is zero.
    public int64_t rate;
};

static groupshared int64_t g_error[32];
static groupshared uint g_units[32];

// What coding the residual of the prediction in g_pred would gain for the size x size transform
// block at (x, y), as code_residual would code it; writes nothing.
public Gain residual_gain(uint* source, uint stride, Quantizer q, uint x, uint y, uint tx_log2,
                          uint tx_type, uint t)
{
    uint size = 1u << tx_log2;
    bool is32 = tx_log2 == 5;
    for (uint k = t; k < size * size; k += 32)
        g_block[k] = sample(source, stride, x + k % size, y + k / size) - g_pred[k];
    GroupMemoryBarrierWithGroupSync();

    forward_2d(t, size, tx_type);
    int64_t error = 0;
    uint units = 0;
    for (uint k = t; k < size * size; k += 32)
    {
        uint which = k == 0 ? 0 : 1;
        int level = quantize(g_block[k], is32, q, which);
        if (level != 0)
        {
            int64_t c = g_block[k];
            int64_t d = dequantize(level, is32, q, which);
            error += d * (2 * c - d);
            units += uint(abs(level));
        }
    }
    g_error[t] = error;
    g_units[t] = units;
    GroupMemoryBarrierWithGroupSync();
    Gain gain;
    gain.error = 0;
    int64_t total = 0;
    for (uint i = 0; i < 32; i++)
    {
        gain.error += g_error[i];
        total += g_units[i];
    }
    GroupMemoryBarrierWithGroupSync();
    gain.error >>= is32 ? 0 : 2;
    gain.rate = total == 0 ? 0 : total * 2048 + 512;
    return gain;
}

// Codes the residual of the prediction in g_pred, as predict_intra or load_prediction filled it,
// for the size x size transform block at (x, y) of a plane: transform, quantization and
// reconstruction. Writes the block's levels, its units of the nonzero map and its reconstruction.
// Returns whether it keeps a nonzero level.
public bool code_residual(uint* source, uint* recon, int* levels, uint* nonzero, uint stride,
                          Quantizer q, uint x, uint y, uint tx_log2, uint tx_type, uint t)
{
    uint size = 1u << tx_log2;
    bool is32 = tx_log2 == 5;
    for (uint k = t; k < size * size; k += 32)
    {
        uint i = k / size;
        uint j = k % size;
        g_block[k] = sample(source, stride, x + j, y + i) - g_pred[k];
    }
    GroupMemoryBarrierWithGroupSync();

    forward_2d(t, size, tx_type);
    for (uint k = t; k < size * size; k += 32)
        g_levels[k] = quantize(g_block[k], is32, q, k == 0 ? 0 : 1);
    GroupMemoryBarrierWithGroupSync();

    bool any = any_level(t, size);
    if (any)
    {
        reconstruct_levels(t, int(tx_log2), tx_type, q);
        any = any_level(t, size);
    }

    for (uint k = t; k < size * size; k += 32)
    {
        uint i = k / size;
        uint j = k % size;
        levels[(y + i) * stride + x + j] = any ? g_levels[k] : 0;
    }
    uint units = size / 4;
    for (uint k = t; k < units * units; k += 32)
        nonzero[(y / 4 + k / units) * (stride / 4) + x / 4 + k % units] = any ? 1 : 0;
    // Rows of 4-aligned transform blocks are whole words of the reconstruction.
    uint words = size / 4;
    for (uint k = t; k < size * words; k += 32)
    {
        uint i = k / words;
        uint w = k % words;
        uint packed = 0;
        for (uint b = 0; b < 4; b++)
        {
            uint at = i * size + w * 4 + b;
            int value = g_pred[at] + (any ? g_block[at] : 0);
            packed |= uint(clamp(value, 0, 255)) << (b * 8);
        }
        recon[(y + i) * (stride / 4) + x / 4 + w] = packed;
    }
    AllMemoryBarrierWithGroupSync();
    return any;
}
