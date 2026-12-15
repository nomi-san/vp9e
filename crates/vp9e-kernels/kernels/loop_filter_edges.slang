// The loop filter's decisions (specification 8.8.2 to 8.8.4) for every superblock of a coded
// frame at once, before loop_filter filters them in their order: each edge point's level and
// filter size, laid out as lib/filter says, and whether any of a superblock's points filters.
// vp9e-ref's loopfilter decides exactly the same. One 64-thread workgroup per superblock, in
// raster order.
//
// Mode-info cells are intra_sb's and inter_sb's: block size in bits 0-3, skip in bit 4, under
// TX_MODE_SELECT the luma transform size in bits 5-6, the luma mode in bits 8-11 (intra below 10,
// then NEARESTMV, NEARMV, ZEROMV, NEWMV), the segment id in bits 16-18. Inter blocks predict from
// LAST.

import filter;

// Width and height in 8x8 units, the largest transform (TX_4X4 0 to TX_32X32 3), and the largest
// in 4:2:0 chroma, by block size BLOCK_4X4 0 to BLOCK_64X64 12.
static const uint W8[13] = { 1, 1, 1, 1, 1, 2, 2, 2, 4, 4, 4, 8, 8 };
static const uint H8[13] = { 1, 1, 1, 1, 2, 1, 2, 4, 2, 4, 8, 4, 8 };
static const uint MAX_TX[13] = { 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3 };
static const uint UV_MAX_TX[13] = { 0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3 };
static const uint BLOCK_16X16 = 6;
static const uint NEARESTMV = 10;
static const uint ZEROMV = 12;
static const uint TX_MODE_SELECT = 4;

static groupshared uint g_any;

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
    bool skip = ((cell >> 4) & 1) != 0;
    uint y_mode = (cell >> 8) & 0xf;
    bool intra = y_mode < NEARESTMV;
    // A skipped inter block's transform is the largest its size allows under TX_MODE_SELECT too.
    uint tx = f.tx_mode == TX_MODE_SELECT && (intra || !skip) ? (cell >> 5) & 3
                                                               : min(MAX_TX[size], f.tx_mode);
    uint tx_sz = plane == 0 ? tx : (size < 3 ? 0 : min(tx, UV_MAX_TX[size]));
    uint sb_size = sub == 0 ? size : max(size, BLOCK_16X16);
    bool block_edge = vertical ? x % (8 * W8[sb_size]) == 0 : y % (8 * H8[sb_size]) == 0;
    bool tx_edge = edge % (1u << tx_sz) == 0;
    // The horizontal boundary of a chroma block that crosses the right edge of an image of an odd
    // number of 8x8 columns.
    if (!vertical && sub == 1 && f.mi_cols % 2 == 1 && edge % 2 == 1 && x + 8 >= f.mi_cols * 8)
        tx_edge = false;
    if (!block_edge && !(tx_edge && (intra || !skip)))
        return e;

    // 8.8.3: 4x4 transforms filter as 8x8 on 32-sample boundaries, 32x32 as 16x16, and chroma's
    // widest stays inside the frame.
    uint base = (tx_sz == 0 && edge % 8 == 0) ? 1 : min(tx_sz, 2u);
    bool last = vertical ? (x >> 3) == f.mi_cols - 1 : (y >> 3) == f.mi_rows - 1;
    e.size = (sub == 1 && base == 2 && last) ? 1 : base;
    uint mode_type = (!intra && y_mode != ZEROMV) ? 1 : 0;
    e.lvl = f.levels.lvl[(cell >> 16) & 7][intra ? 0 : 1][mode_type];
    return e;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void loop_filter_edges(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID,
                       uniform FilterParams p)
{
    // Read through the pointer at every use (see entropy_modes), but `edges`, used in the loop and
    // after it, is read before the loop (see lib/entropy's tile_of).
    FilterFrame* f = p.frame;
    uint t = local.x;
    uint sb_row = group.x / f.sb_cols;
    uint sb_col = group.x % f.sb_cols;
    uint* edges = f.edges + group.x * EDGE_WORDS;
    if (t == 0)
        g_any = 0;
    GroupMemoryBarrierWithGroupSync();

    // Four points a word. A point stands for its 8x8 unit's rows across a vertical edge, its
    // columns across a horizontal one: the first of them, as any decides alike.
    uint any = 0;
    for (uint w = t; w < EDGE_WORDS - 1; w += 64)
    {
        uint word = 0;
        for (uint b = 0; b < 4; b++)
        {
            uint i = w * 4 + b;
            uint plane = i < 256 ? 0 : 1;
            uint per_unit = plane == 0 ? 16 : 8;
            uint k = plane == 0 ? i : i - 256;
            bool vertical = k < 8 * per_unit;
            k = vertical ? k : k - 8 * per_unit;
            uint unit = k / per_unit;
            uint edge = k % per_unit;
            uint along = edge * (4u << plane);
            uint x = sb_col * 64 + (vertical ? along : unit * 8);
            uint y = sb_row * 64 + (vertical ? unit * 8 : along);
            Edge e = edge_at(f, plane, vertical, x, y, edge);
            any |= e.lvl;
            word |= (e.lvl | (e.size << 6)) << (b * 8);
        }
        edges[w] = word;
    }
    if (any != 0)
        InterlockedOr(g_any, 1u);
    GroupMemoryBarrierWithGroupSync();
    if (t == 0)
        edges[EDGE_WORDS - 1] = g_any;
}
