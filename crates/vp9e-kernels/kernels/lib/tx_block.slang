// One transform block of a frame being coded, shared by the frame coding kernels: the intra
// predictors the GPU uses, DC, V, H and TM, by the specification's edge rules (8.5.1), and the
// residual of a prediction: libvpx's forward transform and realtime quantizer, the
// specification's reconstruction, with levels that would break its range halved until they
// conform. vp9e-ref's encoder computes exactly the same. For mode decision, residual_gain measures
// what coding a residual would gain and cost, without coding it.
//
// Samples are lib/depth's. Every thread of a 32-thread workgroup calls these functions together.

import depth;
import transform;
import tokens;

public static const uint DC_PRED = 0;
public static const uint V_PRED = 1;
public static const uint H_PRED = 2;
public static const uint TM_PRED = 9;

// The values g_pred holds, a link-time constant as lib/transform's sizes are.
public extern static const uint PRED_WORDS;

// The prediction of the transform block being coded, in raster order.
public static groupshared int g_pred[PRED_WORDS];
// The end of block being found, and the bool symbols of the block's tokens being counted.
static groupshared uint g_eob;
static groupshared uint g_symbols;

// The scans in the frame's table (Scans on the host): the inverse scans, then as many words of
// forward scans laid out alike.
static const uint FORWARD_SCANS = 2032;
// The edges of the block being predicted: above[-1] at index 0, then up to 64 samples.
static groupshared int g_above[65];
static groupshared int g_left[64];

// The middle of the samples' range, and the largest sample.
public static const int MIDDLE = 128 << DEPTH_SHIFT;
public static const int LARGEST = (256 << DEPTH_SHIFT) - 1;

// The sample at (x, y) of a plane with `stride` samples per row.
public int sample(uint* plane, uint stride, uint x, uint y)
{
    return int((plane[y * (stride / WORD_SAMPLES) + x / WORD_SAMPLES]
                >> ((x % WORD_SAMPLES) * SAMPLE_BITS)) & SAMPLE_MASK);
}

// The sample at (x, y), read atomically with SHARED: a coherent read of a word another
// workgroup of the same dispatch wrote (lib/inter_sb's INTRA pass), which a plain load can find
// stale in a cache that has not seen that write.
int edge_sample<let SHARED : bool>(uint* plane, uint stride, uint x, uint y)
{
    if (!SHARED)
        return sample(plane, stride, x, y);
    uint word;
    InterlockedOr(plane[y * (stride / WORD_SAMPLES) + x / WORD_SAMPLES], 0u, word);
    return int((word >> ((x % WORD_SAMPLES) * SAMPLE_BITS)) & SAMPLE_MASK);
}

void load_edges_of<let SHARED : bool>(uint* recon, uint stride, uint x, uint y, uint size,
                                      bool have_above, bool have_left, uint max_x, uint max_y,
                                      uint t)
{
    for (uint i = t; i < size; i += 32)
    {
        g_above[1 + i] =
            have_above ? edge_sample<SHARED>(recon, stride, min(max_x, x + i), y - 1) : MIDDLE - 1;
        g_left[i] =
            have_left ? edge_sample<SHARED>(recon, stride, x - 1, min(max_y, y + i)) : MIDDLE + 1;
    }
    if (t == 0)
    {
        if (have_above && have_left)
            g_above[0] = edge_sample<SHARED>(recon, stride, min(max_x, x - 1), y - 1);
        else
            g_above[0] = have_above ? MIDDLE + 1 : MIDDLE - 1;
    }
    GroupMemoryBarrierWithGroupSync();
}

// Loads the edges of a size x size square at (x, y) of a plane into g_above and g_left, by the
// specification's rules: 127 above and 129 to the left where there is nothing (at 10 bits 511 and
// 513), positions past the mode-info-aligned frame clamped to its last column and row.
public void load_edges(uint* recon, uint stride, uint x, uint y, uint size, bool have_above,
                       bool have_left, uint max_x, uint max_y, uint t)
{
    load_edges_of<false>(recon, stride, x, y, size, have_above, have_left, max_x, max_y, t);
}

// load_edges for edges that other workgroups of the same dispatch wrote, read coherently.
public void load_shared_edges(uint* recon, uint stride, uint x, uint y, uint size,
                              bool have_above, bool have_left, uint max_x, uint max_y, uint t)
{
    load_edges_of<true>(recon, stride, x, y, size, have_above, have_left, max_x, max_y, t);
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
    return MIDDLE;
}

// The prediction of sample (i, j), row i, of a square from the loaded edges.
public int predict(uint mode, uint i, uint j, int dc)
{
    if (mode == V_PRED)
        return g_above[1 + j];
    if (mode == H_PRED)
        return g_left[i];
    if (mode == TM_PRED)
        return clamp(g_above[1 + j] + g_left[i] - g_above[0], 0, LARGEST);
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
    // Each thread packs samples that other threads predicted (predict_intra): wait for them.
    // Where the workgroup runs as more than one hardware thread (an Arc A380), the threads drift
    // apart, and one packed what the previous block left in g_pred.
    GroupMemoryBarrierWithGroupSync();
    uint words = size / WORD_SAMPLES;
    for (uint k = t; k < size * words; k += 32)
    {
        uint i = k / words;
        uint w = k % words;
        uint packed = 0;
        for (uint b = 0; b < WORD_SAMPLES; b++)
            packed |= uint(g_pred[i * size + w * WORD_SAMPLES + b]) << (b * SAMPLE_BITS);
        recon[(y + i) * (stride / WORD_SAMPLES) + x / WORD_SAMPLES + w] = packed;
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
    // Eight times the residual's sum, as its DC coefficient gives it.
    public int sum;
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
    int sum = g_block[0] * int(is32 ? 64 : size);
    GroupMemoryBarrierWithGroupSync();
    gain.error >>= is32 ? 0 : 2;
    gain.rate = total == 0 ? 0 : total * 2048 + 512;
    gain.sum = sum;
    return gain;
}

// Up to eight 4x4 transform blocks at once, each coded as residual_gain and code_residual would
// code it on its own: an inter block's 8x8 square (slots 0-3), or an intra block's transform
// blocks on anti-diagonals of its three planes. Thread 4 b + r works on slot b's row r, and each
// thread passes its slot's plane (its pointers, stride and quantizer), the position of its block,
// whether the slot holds one (`active`) and the rest of its block's parameters. Slot b's
// prediction is in g_pred from 16 b on, raster order, and its values in g_block and g_levels
// likewise.

static groupshared uint g_units8[8];
static groupshared uint g_any8;
static groupshared uint g_eob8[8];
static groupshared uint g_symbols8[8];
// Each slot's edges: above-left at 0, then the four above; the four to the left.
static groupshared int g_above8[8 * 5];
static groupshared int g_left8[8 * 4];

// The words a row of four samples takes.
static const uint ROW_WORDS = 4 / WORD_SAMPLES;

// Word w of row r of the 4x4 block at (x, y) of a plane, its first sample in the low bits.
uint row_word(uint* plane, uint stride, uint x, uint y, uint r, uint w)
{
    return plane[(y + r) * (stride / WORD_SAMPLES) + x / WORD_SAMPLES + w];
}

// The prediction of the slot's block, an inter block's, into g_pred.
public void load_prediction_batch(uint* plane, uint stride, uint x, uint y, bool active, uint t)
{
    uint at = t * 4;
    if (active)
    {
        [ForceUnroll]
        for (uint w = 0; w < ROW_WORDS; w++)
        {
            uint word = row_word(plane, stride, x, y, t % 4, w);
            for (uint i = 0; i < WORD_SAMPLES; i++)
                g_pred[at + w * WORD_SAMPLES + i] = int((word >> (i * SAMPLE_BITS)) & SAMPLE_MASK);
        }
    }
}

// The slot's residual into g_block, 0 where the slot is empty (whose position may lie anywhere).
void load_batch_residual(uint* source, uint stride, uint x, uint y, bool active, uint t)
{
    uint at = t * 4;
    [ForceUnroll]
    for (uint w = 0; w < ROW_WORDS; w++)
    {
        uint word = 0;
        if (active)
            word = row_word(source, stride, x, y, t % 4, w);
        uint first = at + w * WORD_SAMPLES;
        for (uint i = 0; i < WORD_SAMPLES; i++)
            g_block[first + i] =
                active ? int((word >> (i * SAMPLE_BITS)) & SAMPLE_MASK) - g_pred[first + i] : 0;
    }
    GroupMemoryBarrierWithGroupSync();
}

// residual_gain of the slots' blocks in DCT_DCT, added together; writes nothing.
public Gain residual_gain_batch(uint* source, uint stride, Quantizer q, uint x, uint y,
                                bool active, uint t)
{
    load_batch_residual(source, stride, x, y, active, t);
    forward_4x4_batch(t, DCT_DCT);
    uint b = t / 4;
    uint at = t * 4;
    if (t < 8)
        g_units8[t] = 0;
    GroupMemoryBarrierWithGroupSync();
    int64_t error = 0;
    uint units = 0;
    for (uint i = 0; i < 4; i++)
    {
        uint which = at + i == b * 16 ? 0 : 1;
        int level = quantize(g_block[at + i], false, q, which);
        if (level != 0)
        {
            int64_t c = g_block[at + i];
            int64_t d = dequantize(level, false, q, which);
            error += d * (2 * c - d);
            units += uint(abs(level));
        }
    }
    g_error[t] = error;
    if (units != 0)
        InterlockedAdd(g_units8[b], units);
    GroupMemoryBarrierWithGroupSync();
    Gain gain;
    gain.error = 0;
    gain.rate = 0;
    gain.sum = 0;
    [ForceUnroll]
    for (uint s = 0; s < 8; s++)
    {
        gain.error += (g_error[4 * s] + g_error[4 * s + 1] + g_error[4 * s + 2] + g_error[4 * s + 3]) >> 2;
        uint slot_units = g_units8[s];
        gain.rate += slot_units == 0 ? 0 : int64_t(slot_units) * 2048 + 512;
        gain.sum += g_block[16 * s];
    }
    gain.sum *= 4;
    GroupMemoryBarrierWithGroupSync();
    return gain;
}

// code_residual of the slots' blocks, the slot's block of type `tx_type`: their levels, nonzero
// words and reconstruction. Returns whether any keeps a nonzero level.
public bool code_residual_batch(uint* source, uint* recon, int* levels, uint* nonzero,
                                uint* scans, uint stride, Quantizer q, uint x, uint y,
                                bool active, uint tx_type, uint t)
{
    load_batch_residual(source, stride, x, y, active, t);
    forward_4x4_batch(t, tx_type);
    uint b = t / 4;
    uint r = t % 4;
    uint at = t * 4;
    if (t < 8)
    {
        g_eob8[t] = 0;
        g_symbols8[t] = 0;
    }
    if (t == 0)
        g_any8 = 0;
    bool any_level = false;
    for (uint i = 0; i < 4; i++)
    {
        int level = quantize(g_block[at + i], false, q, at + i == b * 16 ? 0 : 1);
        g_levels[at + i] = level;
        any_level = any_level || level != 0;
    }
    GroupMemoryBarrierWithGroupSync();
    if (active && any_level)
        InterlockedOr(g_any8, 1u << b);
    GroupMemoryBarrierWithGroupSync();
    uint any = g_any8;
    if (any != 0)
    {
        reconstruct_levels_batch(t, any, q, tx_type);
        uint scan_at = inverse_scan_at(2, tx_type);
        uint* iscan = scans + scan_at;
        uint* scan = scans + FORWARD_SCANS + scan_at;
        uint eob = 0;
        if (((any >> b) & 1) != 0)
            for (uint i = 0; i < 4; i++)
                if (g_levels[at + i] != 0)
                    eob = max(eob, iscan[r * 4 + i] + 1);
        if (eob != 0)
            InterlockedMax(g_eob8[b], eob);
        GroupMemoryBarrierWithGroupSync();
        // As token_symbols counts each block's: thread 4 b + r its places 4 r to 4 r + 3.
        uint end = g_eob8[b];
        uint symbols = 0;
        for (uint i = 0; i < 4; i++)
        {
            uint c = r * 4 + i;
            if (c < end)
            {
                int level = g_levels[b * 16 + scan[c]];
                uint token = token_of(uint(abs(level)));
                bool flag = c == 0 || g_levels[b * 16 + scan[c - 1]] != 0;
                symbols += (flag ? 1 : 0) + TOKEN_LENGTH[token]
                         + (token >= 5 ? CAT_BITS[token - 5] : 0) + (level != 0 ? 1 : 0);
            }
        }
        if (symbols != 0)
            InterlockedAdd(g_symbols8[b], symbols);
        GroupMemoryBarrierWithGroupSync();
    }

    // Thread 4 b + r writes slot b's row r, levels and reconstruction, and with r = 0 its word.
    if (active)
    {
        uint eob = g_eob8[b];
        bool kept = eob != 0;
        [ForceUnroll]
        for (uint w = 0; w < ROW_WORDS; w++)
        {
            uint packed = 0;
            for (uint b = 0; b < WORD_SAMPLES; b++)
            {
                uint i = w * WORD_SAMPLES + b;
                levels[(y + r) * stride + x + i] = kept ? g_levels[at + i] : 0;
                int value = g_pred[at + i] + (kept ? g_block[at + i] : 0);
                packed |= uint(clamp(value, 0, LARGEST)) << (b * SAMPLE_BITS);
            }
            recon[(y + r) * (stride / WORD_SAMPLES) + x / WORD_SAMPLES + w] = packed;
        }
        if (r == 0)
            nonzero[(y / 4) * (stride / 4) + x / 4] =
                kept ? eob | ((g_symbols8[b] + (eob < 16 ? 1 : 0)) << SYMBOLS_SHIFT) : 0;
    }
    bool kept_any = false;
    for (uint s = 0; s < 8; s++)
        kept_any = kept_any || g_eob8[s] != 0;
    AllMemoryBarrierWithGroupSync();
    return kept_any;
}

// load_shared_edges for the slot's block, its edges from the reconstruction (other workgroups'
// too, read coherently): above with `have_above`, to the left with `have_left`.
public void load_shared_edges_batch(uint* recon, uint stride, uint x, uint y, bool active,
                                    bool have_above, bool have_left, uint max_x, uint max_y,
                                    uint t)
{
    uint b = t / 4;
    uint i = t % 4;
    if (active)
    {
        g_above8[b * 5 + 1 + i] =
            have_above ? edge_sample<true>(recon, stride, min(max_x, x + i), y - 1) : MIDDLE - 1;
        g_left8[b * 4 + i] =
            have_left ? edge_sample<true>(recon, stride, x - 1, min(max_y, y + i)) : MIDDLE + 1;
        if (i == 0)
        {
            if (have_above && have_left)
                g_above8[b * 5] = edge_sample<true>(recon, stride, min(max_x, x - 1), y - 1);
            else
                g_above8[b * 5] = have_above ? MIDDLE + 1 : MIDDLE - 1;
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

// predict_intra for the slot's block by `mode` from its loaded edges (dc_value and predict for a
// 4x4 square), into g_pred.
public void predict_intra_batch(uint mode, bool active, bool have_above, bool have_left, uint t)
{
    uint b = t / 4;
    uint r = t % 4;
    if (active)
    {
        int sum_above = 0;
        int sum_left = 0;
        for (uint j = 0; j < 4; j++)
        {
            sum_above += g_above8[b * 5 + 1 + j];
            sum_left += g_left8[b * 4 + j];
        }
        int dc = MIDDLE;
        if (have_above && have_left)
            dc = (sum_above + sum_left + 4) >> 3;
        else if (have_left)
            dc = (sum_left + 2) >> 2;
        else if (have_above)
            dc = (sum_above + 2) >> 2;
        for (uint j = 0; j < 4; j++)
        {
            int value = dc;
            if (mode == V_PRED)
                value = g_above8[b * 5 + 1 + j];
            else if (mode == H_PRED)
                value = g_left8[b * 4 + r];
            else if (mode == TM_PRED)
                value = clamp(g_above8[b * 5 + 1 + j] + g_left8[b * 4 + r] - g_above8[b * 5], 0,
                              LARGEST);
            g_pred[t * 4 + j] = value;
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

// store_prediction for the slot's block: a skipped block keeps its prediction.
public void store_prediction_batch(uint* recon, uint stride, uint x, uint y, bool active, uint t)
{
    if (active)
    {
        [ForceUnroll]
        for (uint w = 0; w < ROW_WORDS; w++)
        {
            uint packed = 0;
            for (uint i = 0; i < WORD_SAMPLES; i++)
                packed |= uint(g_pred[t * 4 + w * WORD_SAMPLES + i]) << (i * SAMPLE_BITS);
            recon[(y + t % 4) * (stride / WORD_SAMPLES) + x / WORD_SAMPLES + w] = packed;
        }
    }
    AllMemoryBarrierWithGroupSync();
}

// Where a transform block's inverse scan starts in the frame's table of scans: 4x4, 8x8 and 16x16
// in their default, column and row scans, then 32x32's default. A block takes the column scan for
// DCT_ADST, the row scan for ADST_DCT and the default otherwise. Its forward scan is
// FORWARD_SCANS words further.
public uint inverse_scan_at(uint tx_log2, uint tx_type)
{
    uint first = tx_log2 == 2 ? 0 : (tx_log2 == 3 ? 48 : (tx_log2 == 4 ? 240 : 1008));
    uint kind = tx_type == DCT_ADST ? 1 : (tx_type == ADST_DCT ? 2 : 0);
    return tx_log2 == 5 ? first : first + kind * (1u << (2 * tx_log2));
}

// The block's end of block: one past the last place in its scan of a nonzero level in g_levels, 0
// when every level is zero. `iscan` gives each raster position's place in the scan.
uint end_of_block(uint thread, uint size, uint* iscan)
{
    if (thread == 0)
        g_eob = 0;
    GroupMemoryBarrierWithGroupSync();
    uint eob = 0;
    for (uint k = thread; k < size * size; k += 32)
        if (g_levels[k] != 0)
            eob = max(eob, iscan[k] + 1);
    InterlockedMax(g_eob, eob);
    GroupMemoryBarrierWithGroupSync();
    uint result = g_eob;
    GroupMemoryBarrierWithGroupSync();
    return result;
}

// The bool symbols the tokens of the block in g_levels take (vp9e-core's token_symbols), given its
// end of block: for each place before it, the "more coefficients" flag unless the level before is
// zero, the token's path, a category's extra bits and the sign of a nonzero level; then one "no
// more coefficients" flag if the end of block falls short of the block's last place. `scan` gives
// each place's raster position.
uint token_symbols(uint thread, uint size, uint eob, uint* scan)
{
    if (thread == 0)
        g_symbols = 0;
    GroupMemoryBarrierWithGroupSync();
    uint symbols = 0;
    for (uint c = thread; c < eob; c += 32)
    {
        int level = g_levels[scan[c]];
        uint token = token_of(uint(abs(level)));
        bool flag = c == 0 || g_levels[scan[c - 1]] != 0;
        symbols += (flag ? 1 : 0) + TOKEN_LENGTH[token] + (token >= 5 ? CAT_BITS[token - 5] : 0)
                 + (level != 0 ? 1 : 0);
    }
    InterlockedAdd(g_symbols, symbols);
    GroupMemoryBarrierWithGroupSync();
    uint total = g_symbols + (eob < size * size ? 1 : 0);
    GroupMemoryBarrierWithGroupSync();
    return total;
}

// What the inverse DCT_DCT of a 16x16 or 32x32 block whose only coefficient is `dc` adds to every
// sample (8.7.2).
public int dc_residual(int dc)
{
    int row = (dc * cospi_16_64 + (1 << 13)) >> 14;
    return (((row * cospi_16_64 + (1 << 13)) >> 14) + (1 << 5)) >> 6;
}

// Codes a 16x16 or 32x32 transform block of DCT_DCT whose only level is `level`, at DC, over its
// prediction in `recon`: the level, its word in every unit of the nonzero map, and the
// reconstruction, `added` (dc_residual) more in every sample. The block's other levels must be
// zero already.
public void code_dc(uint* recon, int* levels, uint* nonzero, uint stride, uint x, uint y,
                    uint tx_log2, int level, int added, uint t)
{
    uint size = 1u << tx_log2;
    if (t == 0)
        levels[y * stride + x] = level;
    // "More coefficients", the token, its extra bits, the sign, and "no more coefficients".
    uint token = token_of(uint(abs(level)));
    uint symbols = 3 + TOKEN_LENGTH[token] + (token >= 5 ? CAT_BITS[token - 5] : 0);
    uint across = size / 4;
    for (uint k = t; k < across * across; k += 32)
        nonzero[(y / 4 + k / across) * (stride / 4) + x / 4 + k % across] =
            1 | (symbols << SYMBOLS_SHIFT);
    uint words = size / WORD_SAMPLES;
    for (uint k = t; k < size * words; k += 32)
    {
        uint at = (y + k / words) * (stride / WORD_SAMPLES) + x / WORD_SAMPLES + k % words;
        uint word = recon[at];
        uint packed = 0;
        for (uint b = 0; b < 32; b += SAMPLE_BITS)
            packed |= uint(clamp(int((word >> b) & SAMPLE_MASK) + added, 0, LARGEST)) << b;
        recon[at] = packed;
    }
}

// Codes the residual of the prediction in g_pred, as predict_intra or load_prediction filled it,
// for the size x size transform block at (x, y) of a plane: transform, quantization and
// reconstruction. Writes the block's levels, its units of the nonzero map, which hold its word
// (lib/tokens: 0 when it keeps no nonzero level, otherwise its end of block and its tokens' bool
// symbols), and its reconstruction. `scans` is the frame's table of scans. Returns whether it
// keeps a nonzero level.
public bool code_residual(uint* source, uint* recon, int* levels, uint* nonzero, uint* scans,
                          uint stride, Quantizer q, uint x, uint y, uint tx_log2, uint tx_type,
                          uint t)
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
    uint word = 0;
    if (any)
    {
        reconstruct_levels(t, int(tx_log2), tx_type, q);
        uint at = inverse_scan_at(tx_log2, tx_type);
        uint eob = end_of_block(t, size, scans + at);
        any = eob != 0;
        if (any)
            word = eob | (token_symbols(t, size, eob, scans + FORWARD_SCANS + at) << SYMBOLS_SHIFT);
    }

    for (uint k = t; k < size * size; k += 32)
    {
        uint i = k / size;
        uint j = k % size;
        levels[(y + i) * stride + x + j] = any ? g_levels[k] : 0;
    }
    uint units = size / 4;
    for (uint k = t; k < units * units; k += 32)
        nonzero[(y / 4 + k / units) * (stride / 4) + x / 4 + k % units] = word;
    // Rows of 4-aligned transform blocks are whole words of the reconstruction.
    uint words = size / WORD_SAMPLES;
    for (uint k = t; k < size * words; k += 32)
    {
        uint i = k / words;
        uint w = k % words;
        uint packed = 0;
        for (uint b = 0; b < WORD_SAMPLES; b++)
        {
            uint at = i * size + w * WORD_SAMPLES + b;
            int value = g_pred[at] + (any ? g_block[at] : 0);
            packed |= uint(clamp(value, 0, LARGEST)) << (b * SAMPLE_BITS);
        }
        recon[(y + i) * (stride / WORD_SAMPLES) + x / WORD_SAMPLES + w] = packed;
    }
    AllMemoryBarrierWithGroupSync();
    return any;
}
