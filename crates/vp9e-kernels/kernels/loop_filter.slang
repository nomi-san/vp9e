// The loop filter (specification 8.8) of a coded frame, in place. vp9e-ref's loopfilter computes
// exactly the same.
//
// The specification filters superblocks in raster order, and within each, plane by plane, the
// vertical edges and then the horizontal ones. A superblock's filters reach 8 samples into its
// left and upper neighbours; the corner of its upper neighbour that it filters is also filtered by
// the upper-right superblock's vertical edges. So a superblock follows its left and upper-right
// neighbours, and here superblocks go in diagonals of 2 row + column, a dispatch per diagonal.
// The superblocks of one diagonal touch samples 128 columns apart. No plane's filters touch
// another plane, so each superblock's three planes are filtered side by side, a workgroup each (the
// workgroup's y).
//
// Every edge point's level and filter size come from loop_filter_edges, which decides them for
// all the superblocks at once first; a superblock where none filters leaves its samples as they
// are and returns at once. The plane's superblock and the 8 rows above and 8 columns to its left
// come into groupshared memory. Each thread filters one row across the vertical edges, left to
// right, then, after a barrier, one column across the horizontal edges, top to bottom: a vertical
// edge's filter reads and writes only its own row, a horizontal edge's only its own column. Then
// the samples go back. Built for 8-bit and for 10-bit pictures (lib/depth).

import depth;
import filter;

// The threads of a workgroup. The first 64 filter; at 10 bits, whose region is twice the 32-bit
// words, 64 more help to move it, which took an RTX 5060 8 to 10% less time.
static const uint THREADS = BIT_DEPTH > 8 ? 128 : 64;
// The region: up to 8 + 64 rows of 8 + 64 samples.
static const uint REGION = 72;
// The most words of a region a thread moves, (72 / 4) x 72 over the workgroup's threads. A word is
// four samples side by side: at 10 bits FOUR_WORDS, two, 32-bit words, moved together, the other
// one in second[]. With a row and a column for each, an Arc A380 took 1.9 times the 8-bit time.
static const uint THREAD_WORDS = (REGION / 4 * REGION + THREADS - 1) / THREADS;
static const uint FOUR_WORDS = 4 / WORD_SAMPLES;
static groupshared int g_s[72 * 72];
// The superblock's decisions, lib/filter's bytes.
static groupshared uint g_edges[EDGE_WORDS - 1];

uint* plane_of(FilterFrame* f, uint plane)
{
    return plane == 0 ? f.recon_y : (plane == 1 ? f.recon_u : f.recon_v);
}

// The decision of an edge point of the superblock: its level in bits 0-5, its filter size above.
uint edge_point(uint plane, bool vertical, uint unit, uint edge)
{
    uint i = edge_byte(plane, vertical, unit, edge);
    return (g_edges[i >> 2] >> ((i & 3) * 8)) & 0xff;
}

// The middle of the samples' range.
static const int MIDDLE = 128 << DEPTH_SHIFT;

// filter4_clamp: a signed value of a sample's bits.
int clamp4(int v)
{
    return clamp(v, -MIDDLE, MIDDLE - 1);
}

// 8.8.5: the masks, then the narrow filter, or the wide filter over 8 or 16 samples, across the
// edge whose q0 is g_s[at], q1 `step` further, p0 `step` before. Each sample is a variable of its
// own and each wide output the specification's sum written out, its clamped taps counted: arrays
// indexed in loops went to local memory, where Vulkan on an RTX 5060 filtered three times slower
// than CUDA.
void filter_line(uint at, int step, uint lvl, uint sharpness, uint size)
{
    int l = int(lvl);
    uint shift = sharpness > 4 ? 2 : (sharpness > 0 ? 1 : 0);
    int limit = sharpness > 0 ? clamp(l >> shift, 1, 9 - int(sharpness)) : max(l >> shift, 1);
    int blimit = (2 * (l + 2) + limit) << DEPTH_SHIFT;
    int thresh = (l >> 4) << DEPTH_SHIFT;
    limit <<= DEPTH_SHIFT;
    // The most samples in a flat region differ.
    int near = 1 << DEPTH_SHIFT;

    int a = int(at);
    int q0 = g_s[a];
    int q1 = g_s[a + step];
    int q2 = g_s[a + 2 * step];
    int q3 = g_s[a + 3 * step];
    int p0 = g_s[a - step];
    int p1 = g_s[a - 2 * step];
    int p2 = g_s[a - 3 * step];
    int p3 = g_s[a - 4 * step];
    bool hev = abs(p1 - p0) > thresh || abs(q1 - q0) > thresh;
    bool filter = abs(p3 - p2) <= limit && abs(p2 - p1) <= limit && abs(p1 - p0) <= limit
                  && abs(q1 - q0) <= limit && abs(q2 - q1) <= limit && abs(q3 - q2) <= limit
                  && abs(p0 - q0) * 2 + abs(p1 - q1) / 2 <= blimit;
    if (!filter)
        return;
    bool flat = size >= 1 && abs(p1 - p0) <= near && abs(q1 - q0) <= near && abs(p2 - p0) <= near
                && abs(q2 - q0) <= near && abs(p3 - p0) <= near && abs(q3 - q0) <= near;

    if (!flat)
    {
        // 8.8.5.2.
        int ps1 = p1 - MIDDLE;
        int ps0 = p0 - MIDDLE;
        int qs0 = q0 - MIDDLE;
        int qs1 = q1 - MIDDLE;
        int f = hev ? clamp4(ps1 - qs1) : 0;
        f = clamp4(f + 3 * (qs0 - ps0));
        int filter1 = clamp4(f + 4) >> 3;
        int filter2 = clamp4(f + 3) >> 3;
        g_s[a] = clamp4(qs0 - filter1) + MIDDLE;
        g_s[a - step] = clamp4(ps0 + filter2) + MIDDLE;
        if (!hev)
        {
            int outer = (filter1 + 1) >> 1;
            g_s[a + step] = clamp4(qs1 - outer) + MIDDLE;
            g_s[a - 2 * step] = clamp4(ps1 + outer) + MIDDLE;
        }
        return;
    }

    // 8.8.5.3 over 16 samples, where the outer four on each side are flat too.
    if (size == 2)
    {
        int q4 = g_s[a + 4 * step];
        int q5 = g_s[a + 5 * step];
        int q6 = g_s[a + 6 * step];
        int q7 = g_s[a + 7 * step];
        int p4 = g_s[a - 5 * step];
        int p5 = g_s[a - 6 * step];
        int p6 = g_s[a - 7 * step];
        int p7 = g_s[a - 8 * step];
        if (abs(p4 - p0) <= near && abs(q4 - q0) <= near && abs(p5 - p0) <= near && abs(q5 - q0) <= near
            && abs(p6 - p0) <= near && abs(q6 - q0) <= near && abs(p7 - p0) <= near && abs(q7 - q0) <= near)
        {
            g_s[a - 7 * step] = (7 * p7 + 2 * p6 + p5 + p4 + p3 + p2 + p1 + p0 + q0 + 8) >> 4;
            g_s[a - 6 * step] = (6 * p7 + p6 + 2 * p5 + p4 + p3 + p2 + p1 + p0 + q0 + q1 + 8) >> 4;
            g_s[a - 5 * step] =
                (5 * p7 + p6 + p5 + 2 * p4 + p3 + p2 + p1 + p0 + q0 + q1 + q2 + 8) >> 4;
            g_s[a - 4 * step] =
                (4 * p7 + p6 + p5 + p4 + 2 * p3 + p2 + p1 + p0 + q0 + q1 + q2 + q3 + 8) >> 4;
            g_s[a - 3 * step] =
                (3 * p7 + p6 + p5 + p4 + p3 + 2 * p2 + p1 + p0 + q0 + q1 + q2 + q3 + q4 + 8) >> 4;
            g_s[a - 2 * step] = (2 * p7 + p6 + p5 + p4 + p3 + p2 + 2 * p1 + p0 + q0 + q1 + q2 + q3
                                 + q4 + q5 + 8) >> 4;
            g_s[a - step] = (p7 + p6 + p5 + p4 + p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + q3 + q4
                             + q5 + q6 + 8) >> 4;
            g_s[a] = (p6 + p5 + p4 + p3 + p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7
                      + 8) >> 4;
            g_s[a + step] = (p5 + p4 + p3 + p2 + p1 + p0 + q0 + 2 * q1 + q2 + q3 + q4 + q5 + q6
                             + 2 * q7 + 8) >> 4;
            g_s[a + 2 * step] =
                (p4 + p3 + p2 + p1 + p0 + q0 + q1 + 2 * q2 + q3 + q4 + q5 + q6 + 3 * q7 + 8) >> 4;
            g_s[a + 3 * step] =
                (p3 + p2 + p1 + p0 + q0 + q1 + q2 + 2 * q3 + q4 + q5 + q6 + 4 * q7 + 8) >> 4;
            g_s[a + 4 * step] =
                (p2 + p1 + p0 + q0 + q1 + q2 + q3 + 2 * q4 + q5 + q6 + 5 * q7 + 8) >> 4;
            g_s[a + 5 * step] = (p1 + p0 + q0 + q1 + q2 + q3 + q4 + 2 * q5 + q6 + 6 * q7 + 8) >> 4;
            g_s[a + 6 * step] = (p0 + q0 + q1 + q2 + q3 + q4 + q5 + 2 * q6 + 7 * q7 + 8) >> 4;
            return;
        }
    }

    // 8.8.5.3 over 8 samples.
    g_s[a - 3 * step] = (3 * p3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3;
    g_s[a - 2 * step] = (2 * p3 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3;
    g_s[a - step] = (p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3;
    g_s[a] = (p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3;
    g_s[a + step] = (p1 + p0 + q0 + 2 * q1 + q2 + 2 * q3 + 4) >> 3;
    g_s[a + 2 * step] = (p0 + q0 + q1 + 2 * q2 + 3 * q3 + 4) >> 3;
}

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void loop_filter(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID, uniform FilterParams p)
{
    // Read through the pointer at every use (see entropy_modes).
    FilterFrame* f = p.frame;
    uint t = local.x;
    // The diagonal's superblocks, from the first row whose column is in the frame.
    uint first_row = p.diagonal >= f.sb_cols ? (p.diagonal - f.sb_cols + 2) / 2 : 0;
    uint sb_row = first_row + group.x;
    uint sb_col = p.diagonal - 2 * sb_row;
    // The superblock's decisions; the region's barrier covers them.
    uint at = (sb_row * f.sb_cols + sb_col) * EDGE_WORDS;
    if (f.edges[at + EDGE_WORDS - 1] == 0)
        return;
    for (uint k = t; k < EDGE_WORDS - 1; k += THREADS)
        g_edges[k] = f.edges[at + k];

    uint plane = group.y;
    uint sub = plane > 0 ? 1 : 0;
    uint size = 64 >> sub;
    uint x0 = (sb_col * 64) >> sub;
    uint y0 = (sb_row * 64) >> sub;
    uint left = x0 > 0 ? 8 : 0;
    uint top = y0 > 0 ? 8 : 0;
    uint stride = f.stride_y >> sub;
    uint* samples = plane_of(f, plane);

    // The region, a word at a time: a thread's loads all first, then their samples, so that the
    // loads wait together rather than each for the one before, which took the RX 9060 XT 2.5 times
    // the RTX 5060's time (D208). Thread t moves words t, t + THREADS, ...: their rows and word
    // columns, `rows` and `columns`, step by THREADS words from one division, as a division a word
    // cost NVIDIA GPUs more than the batching saved (D209). Past the region's last word a thread
    // loads that word again and keeps nothing of it.
    uint words = (left + size) / 4;
    uint count = words * (top + size);
    uint rows[THREAD_WORDS];
    uint columns[THREAD_WORDS];
    rows[0] = t / words;
    columns[0] = t % words;
    [ForceUnroll]
    for (uint j = 1; j < THREAD_WORDS; j++)
    {
        uint c = columns[j - 1] + THREADS % words;
        uint carry = c >= words ? 1 : 0;
        columns[j] = c - carry * words;
        rows[j] = rows[j - 1] + THREADS / words + carry;
    }
    uint base = (y0 - top) * (stride / WORD_SAMPLES) + (x0 - left) / WORD_SAMPLES;
    uint loaded[THREAD_WORDS];
    uint second[THREAD_WORDS];
    [ForceUnroll]
    for (uint j = 0; j < THREAD_WORDS; j++)
    {
        bool inside = t + THREADS * j < count;
        uint r = inside ? rows[j] : top + size - 1;
        uint c = inside ? columns[j] : words - 1;
        loaded[j] = samples[base + r * (stride / WORD_SAMPLES) + c * FOUR_WORDS];
        if (FOUR_WORDS == 2)
            second[j] = samples[base + r * (stride / WORD_SAMPLES) + c * FOUR_WORDS + 1];
    }
    [ForceUnroll]
    for (uint j = 0; j < THREAD_WORDS; j++)
    {
        if (t + THREADS * j < count)
        {
            for (uint b = 0; b < 4; b++)
            {
                uint word = FOUR_WORDS == 1 || b < 2 ? loaded[j] : second[j];
                uint half = FOUR_WORDS == 1 ? b : b % 2;
                g_s[rows[j] * REGION + columns[j] * 4 + b] =
                    int((word >> (half * SAMPLE_BITS)) & SAMPLE_MASK);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Vertical edges: row t, left to right, in the superblock's 8x8 row `unit`.
    if (t < size)
    {
        uint unit = (t << sub) >> 3;
        for (uint edge = 0; edge < (16u >> sub); edge++)
        {
            uint e = edge_point(plane, true, unit, edge);
            if ((e & 63) > 0)
                filter_line((top + t) * REGION + left + edge * 4, 1, e & 63, f.sharpness, e >> 6);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Horizontal edges: column t, top to bottom, in the superblock's 8x8 column `unit`.
    if (t < size)
    {
        uint unit = (t << sub) >> 3;
        for (uint edge = 0; edge < (16u >> sub); edge++)
        {
            uint e = edge_point(plane, false, unit, edge);
            if ((e & 63) > 0)
                filter_line((top + edge * 4) * REGION + left + t, int(REGION), e & 63, f.sharpness,
                            e >> 6);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Back likewise: the samples all first, then the stores.
    uint packed[THREAD_WORDS];
    [ForceUnroll]
    for (uint j = 0; j < THREAD_WORDS; j++)
    {
        bool inside = t + THREADS * j < count;
        uint r = inside ? rows[j] : top + size - 1;
        uint c = inside ? columns[j] : words - 1;
        packed[j] = 0;
        for (uint b = 0; b < WORD_SAMPLES; b++)
            packed[j] |= uint(g_s[r * REGION + c * 4 + b]) << (b * SAMPLE_BITS);
    }
    [ForceUnroll]
    for (uint j = 0; FOUR_WORDS == 2 && j < THREAD_WORDS; j++)
    {
        bool inside = t + THREADS * j < count;
        uint r = inside ? rows[j] : top + size - 1;
        uint c = inside ? columns[j] : words - 1;
        second[j] = uint(g_s[r * REGION + c * 4 + 2]) | uint(g_s[r * REGION + c * 4 + 3]) << 16;
    }
    [ForceUnroll]
    for (uint j = 0; j < THREAD_WORDS; j++)
    {
        if (t + THREADS * j < count)
        {
            samples[base + rows[j] * (stride / WORD_SAMPLES) + columns[j] * FOUR_WORDS] = packed[j];
            if (FOUR_WORDS == 2)
                samples[base + rows[j] * (stride / WORD_SAMPLES) + columns[j] * FOUR_WORDS + 1] =
                    second[j];
        }
    }
}
