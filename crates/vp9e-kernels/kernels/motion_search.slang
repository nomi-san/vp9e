// Motion search of 16x16 blocks against LAST, one 64-thread workgroup per block:
// - an exhaustive search over +-16 samples at a quarter of the size, with an 8x8 window around
//   the block, and over +-4 around the block's vector in the previous frame and around its
//   superblock's jump (motion_jumps) where those lie farther out;
// - refinements over +-2 samples at half size, then at full size, with the zero vector always
//   among the candidates;
// - half-, quarter- and, with high precision allowed, eighth-sample refinements with the frame's
//   interpolation filter, unless the full-size vector predicts the block exactly or the block's
//   source is screen-like.
// A fast preset searches less (D292): a smaller reach at quarter size, no windows beyond it, no
// half-size refinement, rings down to half samples or none.
// The cost is the sum of absolute differences. Ties go to the shorter vector, then to the earlier
// candidate, and sums are integers, so every runtime finds the same vector. With `use_statics`, the
// blocks of static superblocks are not searched: they get the zero vector and a cost of 0.
//
// The planes at full size hold lib/depth's samples, those of the pyramid 8-bit ones at either
// depth, four to a word: the quarter-size search's keys have room for no more. Samples past a
// plane's visible edges repeat the edge, as the decoder's prediction reads LAST.

import depth;
import tx_block;
import sizes32;
import mvref;

struct SearchFrame
{
    // The source and LAST at full, half and quarter size, the last two 8-bit (downsample).
    uint* source0;
    uint* source1;
    uint* source2;
    uint* last0;
    uint* last1;
    uint* last2;
    // The interpolation filters, [filter][sixteenth of a sample][tap].
    int* filters;
    // Per block in raster order: its vector, the row in the low 16 bits and the column in the high
    // 16, in eighths of a sample; and its sum of absolute differences.
    uint* vectors;
    uint* costs;
    // With use_statics: one word per superblock in raster order, bit 0 set where it is static.
    uint* statics;
    // With use_prev: the previous frame's mode-info cells and their vectors, a word each per 8x8
    // in raster order, mi_cols to a row (lib/mvref).
    uint* prev_grid;
    uint* prev_mvs;
    // Per superblock in raster order: its jump at a quarter of the size (motion_jumps).
    uint* jumps;
    // Samples per row, and the visible size, at each level.
    uint stride0;
    uint stride1;
    uint stride2;
    uint width0;
    uint height0;
    uint width1;
    uint height1;
    uint width2;
    uint height2;
    // 16x16 blocks across and down.
    uint blocks_wide;
    uint blocks_high;
    // Regular 0, smooth 1, sharp 2, bilinear 3.
    uint filter;
    uint allow_hp;
    uint use_statics;
    uint use_prev;
    uint mi_cols;
    // The preset's depth: the quarter-size search's reach around zero, 16 or 8; the finest step
    // the rings take, in eighths of a sample (1 as far as allow_hp lets them, 4 halves, 8 none);
    // whether the half-size refinement runs; whether the windows beyond the reach are searched.
    uint reach;
    uint finest;
    uint half_size;
    uint windows;
};

struct SearchParams
{
    SearchFrame* frame;
};

static groupshared uint g_key[64];
static groupshared uint g_sad[32];

// The sample at (x, y) of a plane, past its visible edges clamped to them.
int at(uint* plane, uint stride, int x, int y, uint width, uint height)
{
    return sample(plane, stride, uint(clamp(x, 0, int(width) - 1)), uint(clamp(y, 0, int(height) - 1)));
}

// `at` for a plane of the pyramid, of 8-bit samples.
int coarse(uint* plane, uint stride, int x, int y, uint width, uint height)
{
    uint cx = uint(clamp(x, 0, int(width) - 1));
    uint cy = uint(clamp(y, 0, int(height) - 1));
    return int((plane[cy * (stride / 4) + cx / 4] >> ((cx % 4) * 8)) & 0xff);
}

// The least of the workgroup's keys.
uint least(uint key, uint t)
{
    g_key[t] = key;
    GroupMemoryBarrierWithGroupSync();
    for (uint half = 32; half > 0; half >>= 1)
    {
        if (t < half)
            g_key[t] = min(g_key[t], g_key[t + half]);
        GroupMemoryBarrierWithGroupSync();
    }
    uint result = g_key[0];
    GroupMemoryBarrierWithGroupSync();
    return result;
}

void clear_sads(uint t)
{
    if (t < 32)
        g_sad[t] = 0;
    GroupMemoryBarrierWithGroupSync();
}

// Round2(sum, 7), clipped to a sample.
int filtered(int sum)
{
    return clamp((sum + 64) >> 7, 0, LARGEST);
}

// Samples the workgroup reads many times, one phase at a time:
// - the quarter-size search's: the 40x40 of LAST that its vectors reach (REACH), then the 8x8
//   window of the source (WINDOW), as `at` reads them;
// - the full-size refinement's: the 20x20 of LAST that its 25 candidates around the half-size
//   vector reach (FULL_REACH), then the block's own 16x16 of LAST for the zero vector, as `at`
//   reads them;
// - a ring's predictions of the block from LAST, by the specification's two passes of the 8-tap
//   filter: its candidates take three columns offsets and three row offsets, so the horizontal
//   pass runs once for each column offset, over every row a candidate's vertical pass reads (24 at
//   most: the candidates' first rows differ by one at most), 16 values a row (RINGS); then the
//   samples of LAST that the horizontal pass reads, as `at` reads them, SPAN to a row (the column
//   offsets' first taps differ by one at most).
static const uint REACH = 40;
static const uint WINDOW = REACH * REACH;
static const uint RINGS = 3 * 24 * 16;
static const uint SPAN = 24;
static const uint FULL_REACH = 20;
static const uint FULL_WINDOW = FULL_REACH * FULL_REACH;
// More than WINDOW + 64 and FULL_WINDOW + 256.
static groupshared int g_samples[RINGS + 24 * SPAN];

// The first of the rows the vertical pass of the 16x16 block whose top row is `y` reads for a
// vector's row component `v`, in eighths of a sample.
int first_row(int y, int v)
{
    return (((y << 4) + 2 * v) >> 4) - 3;
}

// The block's vector in the previous frame at a quarter of the size, rounded, as (column, row):
// that of its top-left 8x8 where the previous frame coded it inter, else zero.
int2 previous_vector(SearchFrame* f, uint bx, uint by)
{
    if (f.use_prev == 0)
        return int2(0, 0);
    uint cell = by * 2 * f.mi_cols + bx * 2;
    if (!is_inter(f.prev_grid[cell]))
        return int2(0, 0);
    // (row, column) in eighths of a sample, 32 to a sample at a quarter of the size.
    int2 mv = unpack_mv(f.prev_mvs[cell]);
    return int2((mv.y + 16) >> 5, (mv.x + 16) >> 5);
}

// The jump of the block's superblock at a quarter of the size, as (column, row); zero for none.
int2 jump_vector(SearchFrame* f, uint bx, uint by)
{
    int2 v = unpack_mv(f.jumps[(by / 4) * ((f.blocks_wide + 3) / 4) + bx / 4]);
    return int2(v.y, v.x);
}

// The least of `best` and the keys of every vector within +-4 of `centre` at a quarter of the
// size, candidates `first` to `first` + 80, their lengths held to 63, where `centre` lies beyond
// `reach` less 4, so the window reaches past the one around zero. The block's source at that
// size is at WINDOW in g_samples, as the quarter-size search leaves it; (wx, wy) is its first
// sample.
uint around(SearchFrame* f, int2 centre, int reach, uint first, int wx, int wy, uint best, uint t)
{
    if (max(abs(centre.x), abs(centre.y)) <= reach - 4)
        return best;
    GroupMemoryBarrierWithGroupSync();
    for (uint k = t; k < 16 * 16; k += 64)
        g_samples[k] = coarse(f.last2, f.stride2, wx + centre.x - 4 + int(k % 16),
                              wy + centre.y - 4 + int(k / 16), f.width2, f.height2);
    GroupMemoryBarrierWithGroupSync();
    for (uint i = t; i < 9 * 9; i += 64)
    {
        int2 d = centre + int2(int(i % 9) - 4, int(i / 9) - 4);
        uint at_first = (i / 9) * 16 + i % 9;
        uint sad = 0;
        [ForceUnroll]
        for (uint k = 0; k < 64; k++)
            sad += uint(abs(g_samples[WINDOW + k] - g_samples[at_first + (k / 8) * 16 + k % 8]));
        uint length = min(uint(abs(d.x) + abs(d.y)), 63u);
        best = min(best, (sad << 17) | (length << 11) | (first + i));
    }
    return best;
}

// The block's vector at a quarter of the size, as (column, row): every vector within +-R (16, or
// 8 for a fast preset), an 8x8 window around the block's 4x4, its samples and those of LAST that
// the vectors reach read once, where they lie in the window of +-16. Where the block's vector in
// the previous frame lies beyond that reach, every vector within +-4 of it too: sustained fast
// motion, a scroll or a camera turn, goes on near where it was (D266). And so around its
// superblock's jump, unless that is the same: a pane that jumps in a single frame (D267). Their
// candidates follow the window's in the keys; a fast preset leaves both out. The reach is a
// generic parameter so that the index arithmetic divides by constants: divided by the reach at
// run time, it cost the Radeon 780M and the Arc A380 1-2% of a frame (D294).
int2 quarter_search<let R : int>(SearchFrame* f, uint bx, uint by, uint t)
{
    const uint n = uint(2 * R + 1);
    const uint side = uint(8 + 2 * R);
    const uint skip = uint(16 - R);
    int wx = int(bx) * 4 - 2;
    int wy = int(by) * 4 - 2;
    for (uint k = t; k < side * side; k += 64)
    {
        uint at_k = skip == 0 ? k : (skip + k / side) * REACH + skip + k % side;
        g_samples[at_k] = coarse(f.last2, f.stride2, wx - R + int(k % side),
                                 wy - R + int(k / side), f.width2, f.height2);
    }
    g_samples[WINDOW + t] = coarse(f.source2, f.stride2, wx + int(t % 8), wy + int(t / 8),
                                   f.width2, f.height2);
    GroupMemoryBarrierWithGroupSync();
    uint best = 0xffffffffu;
    for (uint i = t; i < n * n; i += 64)
    {
        int dx = int(i % n) - R;
        int dy = int(i / n) - R;
        // The vector's sample of LAST for the window's first.
        uint first = uint(16 + dy) * REACH + uint(16 + dx);
        uint sad = 0;
        [ForceUnroll]
        for (uint k = 0; k < 64; k++)
            sad += uint(abs(g_samples[WINDOW + k] - g_samples[first + (k / 8) * REACH + k % 8]));
        uint length = uint(abs(dx) + abs(dy));
        best = min(best, (sad << 17) | (length << 11) | i);
    }
    int2 prev = f.windows != 0 ? previous_vector(f, bx, by) : int2(0, 0);
    int2 jump = f.windows != 0 ? jump_vector(f, bx, by) : int2(0, 0);
    best = around(f, prev, R, n * n, wx, wy, best, t);
    if (jump.x != prev.x || jump.y != prev.y)
        best = around(f, jump, R, n * n + 81, wx, wy, best, t);
    uint found = least(best, t) & 0x7ff;
    int2 v = int2(int(found % n) - R, int(found / n) - R);
    if (found >= n * n + 81)
        v = jump + int2(int((found - n * n - 81) % 9) - 4, int((found - n * n - 81) / 9) - 4);
    else if (found >= n * n)
        v = prev + int2(int((found - n * n) % 9) - 4, int((found - n * n) / 9) - 4);
    return v;
}

// The most distinct luma values, by their eight high bits, the source of an 8x8 cell holds where it
// is screen-like, as the coding kernels choose 4x4 transforms (lib/inter_sb's SCREEN_VALUES).
static const uint SCREEN_VALUES = 8;

// The luma values each of the block's four 8x8 cells holds, a 256-bit set each.
static groupshared uint g_values[4 * 8];

// Whether most of the block's 8x8 cells inside the frame are screen-like, as the coding kernels'
// screen_like (lib/inter_sb) counts them: their source holds at most SCREEN_VALUES distinct values.
// `source` holds thread t's four samples of the block, as the rings read them.
bool screen_like(int source[4], uint bx, uint by, uint width, uint height, uint t)
{
    if (t < 32)
        g_values[t] = 0;
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll]
    for (uint j = 0; j < 4; j++)
    {
        // The sample at (t % 16, t / 16 + 4 j), in cell (j / 2) * 2 + (t % 16) / 8.
        uint v = uint(source[j]) >> DEPTH_SHIFT;
        InterlockedOr(g_values[((j / 2) * 2 + (t % 16) / 8) * 8 + v / 32], 1u << (v % 32));
    }
    GroupMemoryBarrierWithGroupSync();
    uint cells = 0;
    uint screen = 0;
    [ForceUnroll]
    for (uint c = 0; c < 4; c++)
    {
        if (bx * 16 + (c % 2) * 8 < width && by * 16 + (c / 2) * 8 < height)
        {
            uint distinct = 0;
            [ForceUnroll]
            for (uint w = 0; w < 8; w++)
                distinct += countbits(g_values[c * 8 + w]);
            cells++;
            if (distinct <= SCREEN_VALUES)
                screen++;
        }
    }
    return screen * 2 > cells;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void motion_search(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID, uniform SearchParams p)
{
    // Read through the pointer at every use (see entropy_modes).
    SearchFrame* f = p.frame;
    uint t = local.x;
    uint bx = group.x % f.blocks_wide;
    uint by = group.x / f.blocks_wide;
    if (f.use_statics != 0 && (f.statics[(by / 4) * ((f.blocks_wide + 3) / 4) + bx / 4] & 1) != 0)
    {
        if (t == 0)
        {
            f.vectors[group.x] = 0;
            f.costs[group.x] = 0;
        }
        return;
    }

    // Quarter size, over +-16 or a fast preset's +-8. Every thread reads the same reach, so the
    // barriers stay in uniform control flow.
    int2 v;
    if (f.reach == 8)
        v = quarter_search<8>(f, bx, by, t);
    else
        v = quarter_search<16>(f, bx, by, t);
    uint best;
    uint found;

    // Half size: +-2 around it, the block's 8x8, one sample a thread. A fast preset leaves it
    // out, and refines at full size around the quarter-size vector. Every thread reads the same
    // flag, so the barriers stay in uniform control flow.
    int2 center = v * 2;
    if (f.half_size != 0)
    {
        clear_sads(t);
        {
            int x = int(bx) * 8 + int(t % 8);
            int y = int(by) * 8 + int(t / 8);
            int s = coarse(f.source1, f.stride1, x, y, f.width1, f.height1);
            for (uint c = 0; c < 25; c++)
            {
                int2 d = center + int2(int(c % 5) - 2, int(c / 5) - 2);
                InterlockedAdd(g_sad[c], uint(abs(s - coarse(f.last1, f.stride1, x + d.x, y + d.y,
                                                             f.width1, f.height1))));
            }
        }
        GroupMemoryBarrierWithGroupSync();
        best = 0xffffffffu;
        for (uint c = 0; c < 25; c++)
        {
            uint length = uint(abs(int(c % 5) - 2) + abs(int(c / 5) - 2));
            best = min(best, (g_sad[c] << 8) | (length << 5) | c);
        }
        found = best & 0x1f;
        v = center + int2(int(found % 5) - 2, int(found / 5) - 2);
        GroupMemoryBarrierWithGroupSync();
    }
    else
        v = center;

    // Full size: +-2 around it, and zero; the block's 16x16, four samples a thread. The samples of
    // LAST that the candidates reach come into groupshared memory first, each read once from global
    // memory rather than once for each candidate: the RX 9060 XT's search then takes 0.96 times as
    // long (D212).
    center = v * 2;
    clear_sads(t);
    int fx = int(bx) * 16 + center.x - 2;
    int fy = int(by) * 16 + center.y - 2;
    [ForceUnroll]
    for (uint j = 0; j < (FULL_WINDOW + 63) / 64; j++)
    {
        uint k = t + 64 * j;
        if (k < FULL_WINDOW)
            g_samples[k] = at(f.last0, f.stride0, fx + int(k % FULL_REACH),
                              fy + int(k / FULL_REACH), f.width0, f.height0);
    }
    [ForceUnroll]
    for (uint j = 0; j < 4; j++)
    {
        uint k = t + 64 * j;
        g_samples[FULL_WINDOW + k] = at(f.last0, f.stride0, int(bx) * 16 + int(k % 16),
                                        int(by) * 16 + int(k / 16), f.width0, f.height0);
    }
    GroupMemoryBarrierWithGroupSync();
    {
        uint sums[26];
        for (uint c = 0; c < 26; c++)
            sums[c] = 0;
        for (uint k = t; k < 256; k += 64)
        {
            int x = int(bx) * 16 + int(k % 16);
            int y = int(by) * 16 + int(k / 16);
            int s = at(f.source0, f.stride0, x, y, f.width0, f.height0);
            // The window's sample for candidate 0, (-2, -2) from the block's.
            uint first = (k / 16) * FULL_REACH + k % 16;
            for (uint c = 0; c < 25; c++)
                sums[c] += uint(abs(s - g_samples[first + (c / 5) * FULL_REACH + c % 5]));
            sums[25] += uint(abs(s - g_samples[FULL_WINDOW + k]));
        }
        for (uint c = 0; c < 26; c++)
            InterlockedAdd(g_sad[c], sums[c]);
    }
    GroupMemoryBarrierWithGroupSync();
    best = 0xffffffffu;
    for (uint c = 0; c < 26; c++)
    {
        int2 d = c < 25 ? center + int2(int(c % 5) - 2, int(c / 5) - 2) : int2(0, 0);
        uint length = min(255u, uint(abs(d.x) + abs(d.y)));
        best = min(best, (g_sad[c] << 13) | (length << 5) | c);
    }
    found = best & 0x1f;
    uint cost = best >> 13;
    v = found < 25 ? center + int2(int(found % 5) - 2, int(found / 5) - 2) : int2(0, 0);
    GroupMemoryBarrierWithGroupSync();

    // Fractions: rings of half, quarter and eighth samples around the best so far, which keeps
    // a tie. A ring's candidates are the 3x3 square of vectors `step` apart around it, its centre
    // left out, in order. The block's source samples, four a thread, are read once for every ring.
    int2 mv = v * 8;
    // A block its whole vector predicts exactly keeps it: a ring moves the vector only to a lower
    // cost, and none is lower than 0. So does every block where the preset keeps whole samples.
    // Every thread holds the same cost and flag, so all of them return.
    int finest = int(f.finest);
    if (cost == 0 || finest > 4)
    {
        if (t == 0)
        {
            uint block = by * f.blocks_wide + bx;
            f.vectors[block] = (uint(mv.y) & 0xffffu) | (uint(mv.x) << 16);
            f.costs[block] = cost;
        }
        return;
    }
    int source[4];
    [ForceUnroll]
    for (uint j = 0; j < 4; j++)
    {
        uint k = t + 64 * j;
        source[j] = at(f.source0, f.stride0, int(bx) * 16 + int(k % 16), int(by) * 16 + int(k / 16),
                       f.width0, f.height0);
    }
    // A screen-like block keeps its whole vector too: text, interface, flat areas and pixel art
    // gain nothing from fractions, which there fit LAST's coding noise, and their rings and the
    // 8-tap predictions they bring to the candidates' pricing took 0.1-0.4 ms of a P frame (D264).
    // Every thread finds the same, so all of them return.
    if (screen_like(source, bx, by, f.width0, f.height0, t))
    {
        if (t == 0)
        {
            uint block = by * f.blocks_wide + bx;
            f.vectors[block] = (uint(mv.y) & 0xffffu) | (uint(mv.x) << 16);
            f.costs[block] = cost;
        }
        return;
    }
    for (int step = 4; step >= finest; step /= 2)
    {
        if (step == 1 && f.allow_hp == 0)
            break;
        int top = first_row(int(by) * 16, mv.y - step);
        uint rows = uint(first_row(int(by) * 16, mv.y + step) - top) + 23;
        // The first column offset's first tap: the leftmost sample the horizontal pass reads.
        int left = ((((int(bx) * 16) << 4) + 2 * (mv.x - step)) >> 4) - 3;
        for (uint k = t; k < rows * SPAN; k += 64)
            g_samples[RINGS + k] = at(f.last0, f.stride0, left + int(k % SPAN), top + int(k / SPAN),
                                      f.width0, f.height0);
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll]
        for (uint column = 0; column < 3; column++)
        {
            int start_x = ((int(bx) * 16) << 4) + 2 * (mv.x + (int(column) - 1) * step);
            uint kernel_x = (f.filter * 16 + uint(start_x & 15)) * 8;
            // The taps sign-extended from 16 bits and the samples from 24: no value changes (taps
            // are -128 to 128, samples 0 to 1023 at most), but RDNA's compiler then multiplies them
            // with full-rate 24-bit multiply-adds, not quarter-rate 32-bit multiplies (D203).
            int taps[8];
            [ForceUnroll]
            for (uint j = 0; j < 8; j++)
                taps[j] = (f.filters[kernel_x + j] << 16) >> 16;
            uint shift = uint((start_x >> 4) - 3 - left);
            for (uint k = t; k < rows * 16; k += 64)
            {
                uint from = RINGS + (k / 16) * SPAN + shift + k % 16;
                int across = 0;
                [ForceUnroll]
                for (uint j = 0; j < 8; j++)
                    across += taps[j] * ((g_samples[from + j] << 8) >> 8);
                g_samples[column * rows * 16 + k] = filtered(across);
            }
        }
        clear_sads(t);
        uint sums[8];
        [ForceUnroll]
        for (uint c = 0; c < 8; c++)
            sums[c] = 0;
        [ForceUnroll]
        for (uint row = 0; row < 3; row++)
        {
            int v = mv.y + (int(row) - 1) * step;
            uint kernel_y = (f.filter * 16 + uint(((int(by) * 16 << 4) + 2 * v) & 15)) * 8;
            // Sign-extended as in the horizontal pass, for full-rate multiplies on RDNA.
            int taps[8];
            [ForceUnroll]
            for (uint tap = 0; tap < 8; tap++)
                taps[tap] = (f.filters[kernel_y + tap] << 16) >> 16;
            uint first = uint(first_row(int(by) * 16, v) - top);
            [ForceUnroll]
            for (uint column = 0; column < 3; column++)
            {
                if (row == 1 && column == 1)
                    continue;
                uint c = row * 3 + column < 4 ? row * 3 + column : row * 3 + column - 1;
                // Rolled: unrolled too, the RX 9060 XT's compiler kept the four samples' loads
                // live and gave the kernel 256 VGPRs and spills; rolled, 153 and none, and the
                // search runs 7-8% faster there (D195).
                [loop]
                for (uint j = 0; j < 4; j++)
                {
                    uint k = t + 64 * j;
                    uint at_row = column * rows * 16 + (first + k / 16) * 16 + k % 16;
                    int sum = 0;
                    [ForceUnroll]
                    for (uint tap = 0; tap < 8; tap++)
                        sum += taps[tap] * ((g_samples[at_row + tap * 16] << 8) >> 8);
                    sums[c] += uint(abs(source[j] - filtered(sum)));
                }
            }
        }
        [ForceUnroll]
        for (uint c = 0; c < 8; c++)
            InterlockedAdd(g_sad[c], sums[c]);
        GroupMemoryBarrierWithGroupSync();
        best = cost << 4;
        for (uint c = 0; c < 8; c++)
            best = min(best, (g_sad[c] << 4) | (c + 1));
        found = best & 0xf;
        cost = best >> 4;
        if (found > 0)
        {
            uint cell = found - 1 < 4 ? found - 1 : found;
            mv += int2(int(cell % 3) - 1, int(cell / 3) - 1) * step;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (t == 0)
    {
        uint block = by * f.blocks_wide + bx;
        f.vectors[block] = (uint(mv.y) & 0xffffu) | (uint(mv.x) << 16);
        f.costs[block] = cost;
    }
}
