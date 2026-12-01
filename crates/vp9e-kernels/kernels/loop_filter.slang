// The loop filter (specification 8.8) of a coded frame, in place. vp9e-ref's loopfilter computes
// exactly the same.
//
// The specification filters superblocks in raster order, and within each, plane by plane, the
// vertical edges and then the horizontal ones. A superblock's filters reach 8 samples into its
// left and upper neighbours; the corner of its upper neighbour that it filters is also filtered by
// the upper-right superblock's vertical edges. So a superblock follows its left and upper-right
// neighbours, and here superblocks go in diagonals of 2 row + column, one 64-thread workgroup each,
// a dispatch per diagonal. The superblocks of one diagonal touch samples 128 columns apart.
//
// For each plane, the superblock and the 8 rows above and 8 columns to its left come into
// groupshared memory. Each thread filters one row across the vertical edges, left to right, then,
// after a barrier, one column across the horizontal edges, top to bottom: a vertical edge's
// filter reads and writes only its own row, a horizontal edge's only its own column. Then the
// samples go back.
//
// Mode-info cells are intra_sb's and inter_sb's: block size in bits 0-3, skip in bit 4, the luma
// mode in bits 8-11 (intra below 10, then NEARESTMV, NEARMV, ZEROMV, NEWMV). Inter blocks predict
// from LAST. Cells carry no segment: every block takes segment 0's levels.

struct FilterFrame
{
    // The reconstruction, 8-bit, four samples to a word.
    uint* recon_y;
    uint* recon_u;
    uint* recon_v;
    uint* grid;
    // In a struct of its own: Slang 2026.23 fails an internal assertion (structType) on reading
    // an array member of this struct, which also holds pointers, through its pointer.
    FilterLevels* levels;
    // Samples per luma row, a multiple of 64; chroma rows have half as many.
    uint stride_y;
    uint mi_rows;
    uint mi_cols;
    uint sb_cols;
    // ONLY_4X4 0 to ALLOW_32X32 3.
    uint tx_mode;
    uint sharpness;
};

// The filter level of each segment, reference (intra, LAST, GOLDEN, ALTREF) and mode type (0 for
// intra modes and ZEROMV, 1 for the other inter modes): LvlLookup.
struct FilterLevels
{
    uint lvl[8][4][2];
};

struct FilterParams
{
    FilterFrame* frame;
    // The diagonal of superblocks this dispatch filters: 2 row + column.
    uint diagonal;
    uint pad;
};

// Width and height in 8x8 units, the largest transform (TX_4X4 0 to TX_32X32 3), and the largest
// in 4:2:0 chroma, by block size BLOCK_4X4 0 to BLOCK_64X64 12.
static const uint W8[13] = { 1, 1, 1, 1, 1, 2, 2, 2, 4, 4, 4, 8, 8 };
static const uint H8[13] = { 1, 1, 1, 1, 2, 1, 2, 4, 2, 4, 8, 4, 8 };
static const uint MAX_TX[13] = { 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3 };
static const uint UV_MAX_TX[13] = { 0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3 };
static const uint BLOCK_16X16 = 6;
static const uint NEARESTMV = 10;
static const uint ZEROMV = 12;

// The region: up to 8 + 64 rows of 8 + 64 samples.
static const uint REGION = 72;
static groupshared int g_s[72 * 72];

uint* plane_of(FilterFrame* f, uint plane)
{
    return plane == 0 ? f.recon_y : (plane == 1 ? f.recon_u : f.recon_v);
}

// How one point of an edge is filtered (8.8.2 to 8.8.4); lvl 0 for not at all.
struct Edge
{
    uint lvl;
    // TX_4X4, TX_8X8 or TX_16X16: the narrow filter only, or the wide one over 8 or 16 too.
    uint size;
};

// The point of the edge `edge` of the superblock in `plane` at (x, y), in luma coordinates.
Edge edge_at(FilterFrame* f, uint plane, bool vertical, uint x, uint y, uint edge)
{
    Edge e;
    e.lvl = 0;
    e.size = 0;
    uint sub = plane > 0 ? 1 : 0;
    if (x >= 8 * f.mi_cols || y >= 8 * f.mi_rows || (vertical && x == 0) || (!vertical && y == 0))
        return e;
    uint loop_col = ((x >> 3) >> sub) << sub;
    uint loop_row = ((y >> 3) >> sub) << sub;
    uint cell = f.grid[loop_row * f.mi_cols + loop_col];
    uint size = cell & 0xf;
    uint tx = min(MAX_TX[size], f.tx_mode);
    uint tx_sz = plane == 0 ? tx : (size < 3 ? 0 : min(tx, UV_MAX_TX[size]));
    uint sb_size = sub == 0 ? size : max(size, BLOCK_16X16);
    bool block_edge = vertical ? x % (8 * W8[sb_size]) == 0 : y % (8 * H8[sb_size]) == 0;
    bool tx_edge = edge % (1u << tx_sz) == 0;
    // The horizontal boundary of a chroma block that crosses the right edge of an image of an odd
    // number of 8x8 columns.
    if (!vertical && sub == 1 && f.mi_cols % 2 == 1 && edge % 2 == 1 && x + 8 >= f.mi_cols * 8)
        tx_edge = false;
    bool skip = ((cell >> 4) & 1) != 0;
    uint y_mode = (cell >> 8) & 0xf;
    bool intra = y_mode < NEARESTMV;
    if (!block_edge && !(tx_edge && (intra || !skip)))
        return e;

    // 8.8.3: 4x4 transforms filter as 8x8 on 32-sample boundaries, 32x32 as 16x16, and chroma's
    // widest stays inside the frame.
    uint base = (tx_sz == 0 && edge % 8 == 0) ? 1 : min(tx_sz, 2u);
    bool last = vertical ? (x >> 3) == f.mi_cols - 1 : (y >> 3) == f.mi_rows - 1;
    e.size = (sub == 1 && base == 2 && last) ? 1 : base;
    uint mode_type = (!intra && y_mode != ZEROMV) ? 1 : 0;
    e.lvl = f.levels.lvl[0][intra ? 0 : 1][mode_type];
    return e;
}

// filter4_clamp: a signed 8-bit value.
int clamp4(int v)
{
    return clamp(v, -128, 127);
}

// 8.8.5: the masks, then the narrow filter, or the wide filter over 8 or 16 samples, across the
// edge whose q0 is g_s[at], q1 `step` further, p0 `step` before.
void filter_line(uint at, int step, uint lvl, uint sharpness, uint size)
{
    int l = int(lvl);
    uint shift = sharpness > 4 ? 2 : (sharpness > 0 ? 1 : 0);
    int limit = sharpness > 0 ? clamp(l >> shift, 1, 9 - int(sharpness)) : max(l >> shift, 1);
    int blimit = 2 * (l + 2) + limit;
    int thresh = l >> 4;

    int p[8];
    int q[8];
    uint reach = size == 2 ? 8 : 4;
    for (uint k = 0; k < reach; k++)
    {
        q[k] = g_s[int(at) + int(k) * step];
        p[k] = g_s[int(at) - int(k + 1) * step];
    }
    bool hev = abs(p[1] - p[0]) > thresh || abs(q[1] - q[0]) > thresh;
    bool filter = abs(p[3] - p[2]) <= limit && abs(p[2] - p[1]) <= limit && abs(p[1] - p[0]) <= limit
                  && abs(q[1] - q[0]) <= limit && abs(q[2] - q[1]) <= limit && abs(q[3] - q[2]) <= limit
                  && abs(p[0] - q[0]) * 2 + abs(p[1] - q[1]) / 2 <= blimit;
    if (!filter)
        return;
    bool flat = size >= 1;
    for (uint k = 1; k < 4; k++)
        flat = flat && abs(p[k] - p[0]) <= 1 && abs(q[k] - q[0]) <= 1;
    bool flat2 = size == 2;
    for (uint k = 4; k < 8 && size == 2; k++)
        flat2 = flat2 && abs(p[k] - p[0]) <= 1 && abs(q[k] - q[0]) <= 1;

    if (size == 0 || !flat)
    {
        // 8.8.5.2.
        int ps1 = p[1] - 128;
        int ps0 = p[0] - 128;
        int qs0 = q[0] - 128;
        int qs1 = q[1] - 128;
        int f = hev ? clamp4(ps1 - qs1) : 0;
        f = clamp4(f + 3 * (qs0 - ps0));
        int filter1 = clamp4(f + 4) >> 3;
        int filter2 = clamp4(f + 3) >> 3;
        g_s[int(at)] = clamp4(qs0 - filter1) + 128;
        g_s[int(at) - step] = clamp4(ps0 + filter2) + 128;
        if (!hev)
        {
            int outer = (filter1 + 1) >> 1;
            g_s[int(at) + step] = clamp4(qs1 - outer) + 128;
            g_s[int(at) - 2 * step] = clamp4(ps1 + outer) + 128;
        }
        return;
    }

    // 8.8.5.3: the samples from p(n) to q(n), index n + i for sample i, i from -(n + 1) to n.
    uint log2_size = (size == 1 || !flat2) ? 3 : 4;
    int n = (1 << (log2_size - 1)) - 1;
    int v[16];
    for (int i = -(n + 1); i <= n; i++)
        v[i + n + 1] = i < 0 ? p[-i - 1] : q[i];
    int out[14];
    for (int i = -n; i < n; i++)
    {
        int t = v[i + n + 1];
        for (int j = -n; j <= n; j++)
            t += v[clamp(i + j, -(n + 1), n) + n + 1];
        out[i + n] = (t + (1 << (log2_size - 1))) >> log2_size;
    }
    for (int i = -n; i < n; i++)
        g_s[int(at) + i * step] = out[i + n];
}

[shader("compute")]
[numthreads(64, 1, 1)]
void loop_filter(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID, uniform FilterParams p)
{
    // Read through the pointer at every use (see tile_entropy).
    FilterFrame* f = p.frame;
    uint t = local.x;
    // The diagonal's superblocks, from the first row whose column is in the frame.
    uint first_row = p.diagonal >= f.sb_cols ? (p.diagonal - f.sb_cols + 2) / 2 : 0;
    uint sb_row = first_row + group.x;
    uint sb_col = p.diagonal - 2 * sb_row;

    for (uint plane = 0; plane < 3; plane++)
    {
        uint sub = plane > 0 ? 1 : 0;
        uint size = 64 >> sub;
        uint x0 = (sb_col * 64) >> sub;
        uint y0 = (sb_row * 64) >> sub;
        uint left = x0 > 0 ? 8 : 0;
        uint top = y0 > 0 ? 8 : 0;
        uint stride = f.stride_y >> sub;
        uint* samples = plane_of(f, plane);

        // The region, a word at a time.
        uint words = (left + size) / 4;
        for (uint k = t; k < words * (top + size); k += 64)
        {
            uint r = k / words;
            uint c = (k % words) * 4;
            uint word = samples[(y0 - top + r) * (stride / 4) + (x0 - left + c) / 4];
            for (uint b = 0; b < 4; b++)
                g_s[r * REGION + c + b] = int((word >> (b * 8)) & 0xff);
        }
        GroupMemoryBarrierWithGroupSync();

        // Vertical edges: row t, left to right.
        if (t < size)
        {
            uint y = sb_row * 64 + (t << sub);
            for (uint edge = 0; edge < (16u >> sub); edge++)
            {
                uint x = sb_col * 64 + edge * (4u << sub);
                Edge e = edge_at(f, plane, true, x, y, edge);
                if (e.lvl > 0)
                    filter_line((top + t) * REGION + left + edge * 4, 1, e.lvl, f.sharpness, e.size);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // Horizontal edges: column t, top to bottom.
        if (t < size)
        {
            uint x = sb_col * 64 + (t << sub);
            for (uint edge = 0; edge < (16u >> sub); edge++)
            {
                uint y = sb_row * 64 + edge * (4u << sub);
                Edge e = edge_at(f, plane, false, x, y, edge);
                if (e.lvl > 0)
                    filter_line((top + edge * 4) * REGION + left + t, int(REGION), e.lvl, f.sharpness,
                                e.size);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        for (uint k = t; k < words * (top + size); k += 64)
        {
            uint r = k / words;
            uint c = (k % words) * 4;
            uint word = 0;
            for (uint b = 0; b < 4; b++)
                word |= uint(g_s[r * REGION + c + b]) << (b * 8);
            samples[(y0 - top + r) * (stride / 4) + (x0 - left + c) / 4] = word;
        }
        AllMemoryBarrierWithGroupSync();
    }
}
