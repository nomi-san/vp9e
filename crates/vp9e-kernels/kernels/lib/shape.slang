// The shapes of a P frame's new content: inter_sb's ROUGH and SHAPE passes (lib/inter_sb), which
// run on frames with `shape_intra`, and choose whether an area of new content is one 32x32 block,
// 16x16 blocks or 8x8 ones, by which modes they predict and in which transforms they code. CODE
// lists the squares of 16x16 samples its intra blocks cover (list_intra), all inside the frame; in
// both passes any number of workgroups take squares from the list, each weighed on its own, so that
// all of a frame's new content is weighed at once.
//
// ROUGH codes each square into the reconstruction by the modes CODE gave its block, luma in a
// 16x16 transform and chroma in 8x8, predicting from the source where the reconstruction beside it
// is not final. SHAPE then weighs each square's residual by its squared error and an estimate of
// its rate, in the modes DC, V, H and TM: whole in 16x16, 8x8 and 4x4 transforms, and as four 8x8
// blocks in 8x8 and 4x4. Its predictions read ROUGH's reconstruction, inside the square too, which
// carries about the noise the decoder's will: modes chosen on the source's edges lost most of the
// gain. The last square weighed of an aligned area of 32x32 samples whose four are listed chooses
// between them and one block. SHAPE writes its choices to the blocks' cells, for INTRA to code.

module shape;

import depth;
import transform;
import tx_block;
import tokens;
import mvref;
import inter_sb;

// A square's planes, each with the row above it and the column to its left: 17 x 17 samples of
// luma, then 9 x 9 of U and of V.
static const uint LUMA_WORDS = 17 * 17;
static const uint CHROMA_WORDS = 9 * 9;
static const uint SQUARE_WORDS = LUMA_WORDS + 2 * CHROMA_WORDS;
// The square's source, without the samples around it, and what its predictions read.
static groupshared int g_source[SQUARE_WORDS];
static groupshared int g_around[SQUARE_WORDS];

// What SHAPE weighs, each in the four modes: the square's luma in 16x16, each quarter's in 8x8 and
// in 4x4, the square's chroma in 8x8 and each quarter's in 4x4.
static const uint LUMA16 = 0;
static const uint LUMA8 = 4;
static const uint LUMA4 = 20;
static const uint CHROMA8 = 36;
static const uint CHROMA4 = 40;
static const uint WEIGHED = 56;
// Their squared errors, in sixty-fourths of a squared 8-bit sample, and rates, in 1/512 bits.
static groupshared uint g_errors[WEIGHED];
static groupshared uint g_rates[WEIGHED];
// The ends of the blocks of a step, then what the threads pass each other of a square's choice.
static groupshared uint g_ends[8];
static groupshared int64_t g_costs[4];
// A whole block's sums, as an area's are laid out (AREA_SUMS): errors in squared 8-bit samples.
static groupshared uint g_whole_errors[AREA_SUMS];
static groupshared uint g_whole_rates[AREA_SUMS];
static groupshared uint g_taken;

// The rate of a token's bool symbol, and of a transform block without levels, in 1/512 bits.
// Within a fifth either way, the choices are as good.
static const uint SYMBOL_COST = 380;
static const uint EMPTY_COST = 100;
// What a block costs beside its modes and residual, its skip flag, reference and transform size,
// and the partition of a 16x16 and of a 32x32 square, one block or four, whatever its context.
static const uint BLOCK_COST = 1280;
static const uint WHOLE16_COST = 400;
static const uint SPLIT16_COST = 2400;
static const uint WHOLE32_COST = 512;
static const uint SPLIT32_COST = 512;

static const uint NO_SQUARE = 0xffffffffu;

// A listed square: its first cell, and whether there are samples above it and to its left to
// predict from.
struct Square
{
    uint mi_row;
    uint mi_col;
    bool have_above;
    bool have_left;
};

Square square_at(InterFrame* f, uint at)
{
    Square s;
    s.mi_row = at / f.mi_cols;
    s.mi_col = at % f.mi_cols;
    s.have_above = s.mi_row > 0;
    s.have_left = s.mi_col > tile_start_at(s.mi_col, f.sb_cols, f.mi_cols, f.tile_cols_log2);
    return s;
}

// The modes, 0 to 3.
uint mode_at(uint m)
{
    return m == 3 ? TM_PRED : m;
}

// The word of the sample at (x, y) of a plane of the square, from (-1, -1).
uint word_of(uint plane, int x, int y)
{
    return plane == 0 ? uint((y + 1) * 17 + x + 1)
                      : LUMA_WORDS + (plane - 1) * CHROMA_WORDS + uint((y + 1) * 9 + x + 1);
}

// Loads the square's source, and what its predictions read, by load_edges' rules: for ROUGH the
// samples around it, the reconstruction's in inter blocks, where it is final, and the source's
// elsewhere; for SHAPE the reconstruction's, around the square and in it, as ROUGH left it.
void load_square<let ROUGH : bool>(InterFrame* f, Square s, uint t)
{
    uint* grid = f.grid;
    uint mi_cols = f.mi_cols;
    uint stride_y = f.stride_y;
    for (uint k = t; k < SQUARE_WORDS; k += 32)
    {
        uint plane = k < LUMA_WORDS ? 0 : 1 + (k - LUMA_WORDS) / CHROMA_WORDS;
        uint i = plane == 0 ? k : (k - LUMA_WORDS) % CHROMA_WORDS;
        uint across = plane == 0 ? 17 : 9;
        int x = int(i % across) - 1;
        int y = int(i / across) - 1;
        // The cells' samples across, as a shift.
        uint cell = plane == 0 ? 3 : 2;
        uint stride = stride_y >> (3 - cell);
        uint at_x = uint(int(s.mi_col << cell) + x);
        uint at_y = uint(int(s.mi_row << cell) + y);
        bool around = x < 0 || y < 0;
        if (!around)
            g_source[k] = sample(source_plane(f, plane), stride, at_x, at_y);
        if (around || !ROUGH)
        {
            int value;
            if (y < 0 && !s.have_above)
                value = MIDDLE - 1;
            else if (x < 0 && !s.have_left)
                value = MIDDLE + 1;
            else
            {
                bool coded = !ROUGH || is_inter(grid[(at_y >> cell) * mi_cols + (at_x >> cell)]);
                value = sample(coded ? recon_plane(f, plane) : source_plane(f, plane), stride, at_x,
                               at_y);
            }
            g_around[k] = value;
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

// The DC prediction of the N x N block at (x, y) of a plane (lib/tx_block's dc_value).
int dc_of<let N : int>(Square s, uint plane, int x, int y)
{
    int log2 = N == 16 ? 4 : (N == 8 ? 3 : 2);
    int above = 0;
    int left = 0;
    [ForceUnroll]
    for (int i = 0; i < N; i++)
    {
        above += g_around[word_of(plane, x + i, y - 1)];
        left += g_around[word_of(plane, x - 1, y + i)];
    }
    bool have_above = s.have_above || y > 0;
    bool have_left = s.have_left || x > 0;
    if (have_above && have_left)
        return (above + left + N) >> (log2 + 1);
    if (have_left)
        return (left + N / 2) >> log2;
    if (have_above)
        return (above + N / 2) >> log2;
    return MIDDLE;
}

// The prediction of a sample by `mode`: `over` lies above it, `beside` to its left, just outside
// its block, whose corner is `corner` and DC prediction `dc`.
int predicted(uint mode, int dc, int over, int beside, int corner)
{
    if (mode == V_PRED)
        return over;
    if (mode == H_PRED)
        return beside;
    if (mode == TM_PRED)
        return clamp(over + beside - corner, 0, LARGEST);
    return dc;
}

// Weighs a step's transform blocks, one of 16x16 samples, four of 8x8 or eight of 4x4, thread
// N b + r on row r of block b: the block at (x, y) of `plane` predicted by `mode`, for `weighed`,
// to whose sums it adds its squared error and rate.
void weigh<let N : int>(InterFrame* f, Quantizer q, Square s, uint plane, int x, int y, uint mode,
                        uint weighed, uint t)
{
    uint n = uint(N);
    uint b = t / n;
    uint r = t % n;
    uint at = b * n * n + r * n;
    uint tx_log2 = N == 16 ? 4 : (N == 8 ? 3 : 2);
    bool idle = N == 16 && t >= 16;
    if (!idle)
    {
        int dc = mode == DC_PRED ? dc_of<N>(s, plane, x, y) : 0;
        int beside = g_around[word_of(plane, x - 1, y + int(r))];
        int corner = g_around[word_of(plane, x - 1, y - 1)];
        [ForceUnroll]
        for (int j = 0; j < N; j++)
        {
            int over = g_around[word_of(plane, x + j, y - 1)];
            g_block[at + j] = g_source[word_of(plane, x + j, y + int(r))]
                            - predicted(mode, dc, over, beside, corner);
        }
    }
    if (t < 8)
        g_ends[t] = 0;
    GroupMemoryBarrierWithGroupSync();
    uint tx_type = tx_type_of(plane, tx_log2, mode);
    if (N == 4)
        forward_4x4_batch(t, tx_type);
    else if (N == 8)
        forward_8x8_batch(t, tx_type);
    else
        forward_2d(t, 16, tx_type);
    if (!idle)
    {
        uint* iscan = f.scans + inverse_scan_at(tx_log2, tx_type);
        uint error = 0;
        uint symbols = 0;
        uint end = 0;
        [ForceUnroll]
        for (uint j = 0; j < n; j++)
        {
            uint k = r * n + j;
            int c = g_block[at + j];
            int level = quantize(c, false, q, k == 0 ? 0 : 1);
            int off = c - dequantize(level, false, q, k == 0 ? 0 : 1);
            error += uint(off * off) >> (2 * DEPTH_SHIFT);
            if (level != 0)
            {
                uint token = token_of(uint(abs(level)));
                symbols += TOKEN_LENGTH[token] + (token >= 5 ? CAT_BITS[token - 5] : 0) + 1;
                end = max(end, iscan[k] + 1);
            }
        }
        InterlockedAdd(g_errors[weighed], error);
        if (end != 0)
        {
            InterlockedAdd(g_rates[weighed], symbols * SYMBOL_COST);
            InterlockedMax(g_ends[b], end);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (!idle && r == 0)
    {
        // What is left of lib/tx_block's token_symbols: one symbol for each place before the end,
        // the "more coefficients" flag of a nonzero level or the token of a zero, and the flag
        // that ends the block.
        uint end = g_ends[b];
        uint rate = end == 0 ? EMPTY_COST : (end + (end < n * n ? 1 : 0)) * SYMBOL_COST;
        InterlockedAdd(g_rates[weighed], rate);
    }
    GroupMemoryBarrierWithGroupSync();
}

// A squared error, in 1 / 2^scale squared 8-bit samples, plus a rate weighed by rdmult, the
// weight of a bit against a squared error in the frame's samples (vp9e-core's cost::rdmult).
int64_t cost_of(uint error, uint scale, uint rate, int64_t rdmult)
{
    return (int64_t(error) << (20 + 2 * DEPTH_SHIFT - scale)) + int64_t(rate) * rdmult;
}

int64_t weighed_cost(uint weighed, uint more, int64_t rdmult)
{
    return cost_of(g_errors[weighed], 6, g_rates[weighed] + more, rdmult);
}

// A block's least cost, and its cell's bits for it: its transform size and its modes.
struct Choice
{
    int64_t cost;
    uint bits;
};

// The least one block of size group `group` costs, from the sums in g_whole_errors and
// g_whole_rates: its transform size and luma mode, then its chroma mode.
Choice best_whole(ModeCosts* c, uint group, int64_t rdmult)
{
    Choice best;
    best.cost = 0;
    best.bits = 0;
    for (uint i = 0; i < 3; i++)
    {
        int64_t y_least = 0;
        uint y_mode = 0;
        for (uint m = 0; m < 4; m++)
        {
            uint k = i * 4 + m;
            uint rate = g_whole_rates[k] + c.y_mode[group][mode_at(m)];
            int64_t cost = cost_of(g_whole_errors[k], 0, rate, rdmult);
            if (m == 0 || cost < y_least)
            {
                y_least = cost;
                y_mode = mode_at(m);
            }
        }
        // Chroma's transforms fit luma's: 8x8 beside 16x16 and 8x8, 4x4 beside 4x4. A 32x32
        // block's 16x16 ones are taken to cost what 8x8 do.
        int64_t uv_least = 0;
        uint uv_mode = 0;
        for (uint m = 0; m < 4; m++)
        {
            uint k = (i == 2 ? 16 : 12) + m;
            uint rate = g_whole_rates[k] + c.uv_mode[y_mode][mode_at(m)];
            int64_t cost = cost_of(g_whole_errors[k], 0, rate, rdmult);
            if (m == 0 || cost < uv_least)
            {
                uv_least = cost;
                uv_mode = mode_at(m);
            }
        }
        if (i == 0 || y_least + uv_least < best.cost)
        {
            best.cost = y_least + uv_least;
            best.bits = ((2 - i) << 5) | (y_mode << 8) | (uv_mode << 12);
        }
    }
    return best;
}

// The least quarter `k` costs as an 8x8 block, likewise.
Choice best_quarter(ModeCosts* c, uint k, int64_t rdmult)
{
    Choice best;
    best.cost = 0;
    best.bits = 0;
    uint y_mode = 0;
    for (uint i = 0; i < 8; i++)
    {
        uint m = i % 4;
        int64_t cost = weighed_cost((i < 4 ? LUMA8 : LUMA4) + k * 4 + m, c.y_mode[1][mode_at(m)],
                                    rdmult);
        if (i == 0 || cost < best.cost)
        {
            best.cost = cost;
            best.bits = i < 4 ? 1u << 5 : 0u;
            y_mode = mode_at(m);
        }
    }
    int64_t uv_least = 0;
    uint uv_mode = 0;
    for (uint m = 0; m < 4; m++)
    {
        int64_t cost = weighed_cost(CHROMA4 + k * 4 + m, c.uv_mode[y_mode][mode_at(m)], rdmult);
        if (m == 0 || cost < uv_least)
        {
            uv_least = cost;
            uv_mode = mode_at(m);
        }
    }
    best.cost += uv_least;
    best.bits |= (y_mode << 8) | (uv_mode << 12);
    return best;
}

// Weighs the square in every mode and transform, into g_errors and g_rates.
void weigh_square(InterFrame* f, Square s, uint t)
{
    Quantizer quant_y = quant_at(f, 0, s.mi_row, s.mi_col);
    Quantizer quant_uv = quant_at(f, 1, s.mi_row, s.mi_col);
    for (uint k = t; k < WEIGHED; k += 32)
    {
        g_errors[k] = 0;
        g_rates[k] = 0;
    }
    for (uint m = 0; m < 4; m++)
        weigh<16>(f, quant_y, s, 0, 0, 0, mode_at(m), LUMA16 + m, t);
    for (uint step = 0; step < 6; step++)
    {
        // A mode's four quarters of luma, then two modes of U and V.
        bool luma = step < 4;
        uint b = t / 8;
        uint m = luma ? step : (step - 4) * 2 + b / 2;
        weigh<8>(f, luma ? quant_y : quant_uv, s, luma ? 0 : 1 + b % 2, luma ? int(b % 2) * 8 : 0,
                 luma ? int(b / 2) * 8 : 0, mode_at(m), luma ? LUMA8 + b * 4 + m : CHROMA8 + m, t);
    }
    for (uint step = 0; step < 12; step++)
    {
        // A mode's upper and lower halves of luma, then its U and V.
        uint m = step / 3;
        uint part = step % 3;
        bool luma = part < 2;
        uint b = t / 4;
        uint col = luma ? b % 4 : b % 2;
        uint row = luma ? part * 2 + b / 4 : (b / 2) % 2;
        // Two 4x4 blocks of luma across a quarter, one of chroma.
        uint quarter = luma ? row / 2 * 2 + col / 2 : row * 2 + col;
        weigh<4>(f, luma ? quant_y : quant_uv, s, luma ? 0 : 1 + b / 4, int(col) * 4, int(row) * 4,
                 mode_at(m), (luma ? LUMA4 : CHROMA4) + quarter * 4 + m, t);
    }
}

// Shapes the square listed at cell `at`.
void shape_square(InterFrame* f, uint at, uint t)
{
    Square s = square_at(f, at);
    load_square<false>(f, s, t);
    weigh_square(f, s, t);

    ModeCosts* c = f.costs;
    int64_t rdmult = refreshed(f, s.mi_row, s.mi_col) ? f.refresh.rdmult : f.rdmult;
    if (t < 4)
    {
        // Four blocks, by the threads.
        Choice quarter = best_quarter(c, t, rdmult);
        g_costs[t] = quarter.cost + int64_t(BLOCK_COST) * rdmult;
        g_ends[t] = quarter.bits;
    }
    if (t < AREA_SUMS)
    {
        // The quarters' sums added up, for the square as one block.
        uint which = t / 4;
        uint m = t % 4;
        uint error = 0;
        uint rate = 0;
        if (which == 0 || which == 3)
        {
            uint k = (which == 0 ? LUMA16 : CHROMA8) + m;
            error = g_errors[k];
            rate = g_rates[k];
        }
        else
        {
            uint first = which == 1 ? LUMA8 : (which == 2 ? LUMA4 : CHROMA4);
            [ForceUnroll]
            for (uint k = 0; k < 4; k++)
            {
                error += g_errors[first + k * 4 + m];
                rate += g_rates[first + k * 4 + m];
            }
        }
        g_whole_errors[t] = error >> 6;
        g_whole_rates[t] = rate;
    }
    GroupMemoryBarrierWithGroupSync();
    int64_t split = int64_t(SPLIT16_COST) * rdmult + g_costs[0] + g_costs[1] + g_costs[2]
                  + g_costs[3];
    Choice whole = best_whole(c, 2, rdmult);
    whole.cost += int64_t(BLOCK_COST + WHOLE16_COST) * rdmult;
    bool splits = split < whole.cost;
    int64_t least = splits ? split : whole.cost;
    uint segment = f.grid[at] & 0x70000;
    // BLOCK_8X8 is 3, BLOCK_16X16 6.
    uint cell = segment | (splits ? 3 | g_ends[t % 4] : 6 | whole.bits);
    GroupMemoryBarrierWithGroupSync();

    // Whether the area's four squares are listed: every block in it is 16x16 or larger.
    uint mi_cols = f.mi_cols;
    uint first = (s.mi_row & ~3u) * mi_cols + (s.mi_col & ~3u);
    bool area = (s.mi_row | 3) < f.mi_rows && (s.mi_col | 3) < mi_cols;
    if (area)
        area = !is_inter(f.grid[first]) && !is_inter(f.grid[first + 2])
            && !is_inter(f.grid[first + 2 * mi_cols]) && !is_inter(f.grid[first + 2 * mi_cols + 2]);
    if (!area)
    {
        if (t < 4)
            f.grid[at + t / 2 * mi_cols + t % 2] = cell;
        AllMemoryBarrierWithGroupSync();
        return;
    }
    // The square's cost and cells, and its part of the area's sums; then it is counted off.
    uint* choice = f.choices + at * CHOICE_WORDS;
    uint* sums = f.choices + (first + mi_cols) * CHOICE_WORDS;
    uint* left = f.choices + (first + 3 * mi_cols) * CHOICE_WORDS;
    if (t < 2)
        choice[t] = uint(least >> (32 * t));
    if (t < 4)
        choice[2 + t] = cell;
    if (t < AREA_SUMS)
    {
        InterlockedAdd(sums[t], g_whole_errors[t]);
        InterlockedAdd(sums[AREA_SUMS + t], g_whole_rates[t]);
    }
    AllMemoryBarrierWithGroupSync();
    if (t == 0)
    {
        // Release what this square left, and acquire what the others did.
        DeviceMemoryBarrier();
        uint before;
        InterlockedAdd(left[0], 0xffffffffu, before);
        DeviceMemoryBarrier();
        g_taken = before;
    }
    GroupMemoryBarrierWithGroupSync();
    bool last = g_taken == 1;
    GroupMemoryBarrierWithGroupSync();
    if (last)
        shape_area(f, first, segment, rdmult, t);
}

// Chooses between an area's four squares, all weighed, and one 32x32 block, from what the squares
// left in `choices`, read coherently; `first` is the area's first cell.
void shape_area(InterFrame* f, uint first, uint segment, int64_t rdmult, uint t)
{
    uint mi_cols = f.mi_cols;
    uint* choices = f.choices;
    uint* sums = choices + (first + mi_cols) * CHOICE_WORDS;
    if (t < AREA_SUMS)
    {
        uint error;
        uint rate;
        InterlockedOr(sums[t], 0u, error);
        InterlockedOr(sums[AREA_SUMS + t], 0u, rate);
        g_whole_errors[t] = error;
        g_whole_rates[t] = rate;
    }
    if (t < 8)
    {
        uint square = first + t / 4 * 2 * mi_cols + t / 2 % 2 * 2;
        uint word;
        InterlockedOr(choices[square * CHOICE_WORDS + t % 2], 0u, word);
        g_ends[t] = word;
    }
    GroupMemoryBarrierWithGroupSync();
    Choice whole = best_whole(f.costs, 3, rdmult);
    whole.cost += int64_t(BLOCK_COST + WHOLE32_COST) * rdmult;
    int64_t apart = int64_t(SPLIT32_COST) * rdmult;
    [ForceUnroll]
    for (uint k = 0; k < 4; k++)
        apart += (int64_t(g_ends[2 * k + 1]) << 32) | int64_t(g_ends[2 * k]);
    GroupMemoryBarrierWithGroupSync();
    if (t < 16)
    {
        uint r = t / 4;
        uint col = t % 4;
        // BLOCK_32X32 is 9.
        uint cell = segment | 9 | whole.bits;
        if (apart < whole.cost)
        {
            uint square = first + r / 2 * 2 * mi_cols + col / 2 * 2;
            InterlockedOr(choices[square * CHOICE_WORDS + 2 + r % 2 * 2 + col % 2], 0u, cell);
        }
        f.grid[first + r * mi_cols + col] = cell;
    }
    AllMemoryBarrierWithGroupSync();
}

// Codes a plane of the square, an N x N transform block, by `mode` into the reconstruction.
void code_roughly<let N : int>(InterFrame* f, Square s, uint plane, uint mode, uint t)
{
    uint n = uint(N);
    int tx_log2 = N == 16 ? 4 : 3;
    int dc = mode == DC_PRED ? dc_of<N>(s, plane, 0, 0) : 0;
    int corner = g_around[word_of(plane, -1, -1)];
    for (uint k = t; k < n * n; k += 32)
    {
        int i = int(k / n);
        int j = int(k % n);
        int guess = predicted(mode, dc, g_around[word_of(plane, j, -1)],
                              g_around[word_of(plane, -1, i)], corner);
        g_pred[k] = guess;
        g_block[k] = g_source[word_of(plane, j, i)] - guess;
    }
    GroupMemoryBarrierWithGroupSync();
    uint tx_type = tx_type_of(plane, tx_log2, mode);
    Quantizer q = quant_at(f, plane, s.mi_row, s.mi_col);
    forward_2d(t, n, tx_type);
    for (uint k = t; k < n * n; k += 32)
        g_levels[k] = quantize(g_block[k], false, q, k == 0 ? 0 : 1);
    GroupMemoryBarrierWithGroupSync();
    bool any = any_level(t, n);
    if (any)
        reconstruct_levels(t, tx_log2, tx_type, q);
    uint cell = plane == 0 ? 3 : 2;
    uint* recon = recon_plane(f, plane);
    uint stride = f.stride_y >> (3 - cell);
    uint words = n / WORD_SAMPLES;
    for (uint k = t; k < n * words; k += 32)
    {
        uint i = k / words;
        uint w = k % words;
        uint packed = 0;
        for (uint b = 0; b < WORD_SAMPLES; b++)
        {
            uint at = i * n + w * WORD_SAMPLES + b;
            int value = g_pred[at] + (any ? g_block[at] : 0);
            packed |= uint(clamp(value, 0, LARGEST)) << (b * SAMPLE_BITS);
        }
        uint x = (s.mi_col << cell) + w * WORD_SAMPLES;
        uint y = (s.mi_row << cell) + i;
        recon[y * (stride / WORD_SAMPLES) + x / WORD_SAMPLES] = packed;
    }
    GroupMemoryBarrierWithGroupSync();
}

// The first cell of the next listed square, or NO_SQUARE after the last; `counter` counts those a
// pass has taken.
uint next_square(InterFrame* f, uint counter, uint t)
{
    if (t == 0)
    {
        uint slot;
        InterlockedAdd(f.intra_counters[counter], 1u, slot);
        g_taken = slot < f.intra_counters[INTRA_TOTAL] ? f.intra_queue[slot] : NO_SQUARE;
    }
    GroupMemoryBarrierWithGroupSync();
    uint at = g_taken;
    GroupMemoryBarrierWithGroupSync();
    return at;
}

// The ROUGH pass (kernels/inter_sb_rough.slang), any number of 32-thread workgroups.
public void rough_squares(uint3 local, InterParams p)
{
    InterFrame* f = p.frame;
    uint t = local.x;
    for (;;)
    {
        uint at = next_square(f, INTRA_TAKEN, t);
        if (at == NO_SQUARE)
            return;
        uint cell = f.grid[at];
        Square s = square_at(f, at);
        load_square<true>(f, s, t);
        code_roughly<16>(f, s, 0, (cell >> 8) & 0xf, t);
        for (uint plane = 1; plane < 3; plane++)
            code_roughly<8>(f, s, plane, (cell >> 12) & 0xf, t);
    }
}

// The SHAPE pass (kernels/inter_sb_shape.slang), likewise.
public void shape_squares(uint3 local, InterParams p)
{
    InterFrame* f = p.frame;
    uint t = local.x;
    for (;;)
    {
        uint at = next_square(f, INTRA_FILLED, t);
        if (at == NO_SQUARE)
            return;
        shape_square(f, at, t);
    }
}
