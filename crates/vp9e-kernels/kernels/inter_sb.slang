// Inter frame coding for the host's decisions, one superblock per workgroup, one anti-diagonal of
// superblocks per dispatch, as intra_sb codes key frames: motion vector candidates, like intra
// prediction's edges, lie only above and to the left.
//
// The host's mode-info grid gives each block's size and modes: square blocks of 8x8 and larger;
// intra blocks with luma and chroma modes among DC, V, H and TM; inter blocks, which predict from
// LAST, with NEARESTMV, NEARMV, ZEROMV or NEWMV, NEWMV's vector in the motion vector buffer. For
// each block in decoding order the kernel settles the vector the decoder will derive (lib/mvref):
// the candidates for NEARESTMV and NEARMV, zero for ZEROMV, and for NEWMV the given vector, its
// eighth-sample bit dropped toward zero where the candidates rule high precision out. It predicts
// an inter block whole, every plane, from LAST's picture with the frame's interpolation filter
// (the specification's 8.5.2), then codes the residual of every transform block in the residual
// syntax's order (lib/tx_block). An intra block's transform blocks are predicted one by one, as in
// intra_sb. vp9e-ref's encode_inter_frame computes exactly the same vectors, skip flags, levels
// and reconstruction.
//
// A block the host marks skipped keeps its prediction: it has no residual.
//
// With `decide` set, the kernel makes each block's decisions itself, keeping only its size from the
// host: the mode by the luma prediction's sum of absolute differences plus the rate of the choice
// times sad_per_bit, among ZEROMV, NEARESTMV and NEARMV with the vectors settled as above, NEWMV
// with the motion search's vector, and intra DC, V, H and TM; then, for an inter block, skip, where
// the residual's drop in squared error is not worth its estimated rate times rdmult (libvpx's
// realtime mode decision, vp9_pickmode.c). Its bit costs come from the frame's probabilities.
//
// With `use_statics` set, a static superblock's blocks are the largest squares the frame's edges
// allow, as the host's partitions make them, each with the host's static cell: they skip,
// predicting from LAST with the zero vector, and are never decided.
//
// Mode-info cells are intra_sb's, the luma mode numbered as lib/mvref describes. The kernel writes
// back every cell a block covers, with its skip flag, and its vector, zero for intra blocks.

import transform;
import tx_block;
import mvref;

// The cost of every choice the mode decision weighs, in 1/512 bits.
struct ModeCosts
{
    // [context][flag]
    uint skip[3][2];
    uint is_inter[4][2];
    // Predicting from LAST, by single_ref_p1's context.
    uint last[5];
    // [context][NEARESTMV, NEARMV, ZEROMV, NEWMV]
    uint inter_mode[7][4];
    // Intra luma modes by block size group, chroma modes by luma mode.
    uint y_mode[4][10];
    uint uv_mode[10][10];
    // Motion vector differences: the joint, then each component's, vertical first.
    uint mv_joint[4];
    uint mv_sign[2][2];
    uint mv_class[2][11];
    uint mv_class0[2][2];
    uint mv_bits[2][10][2];
    uint mv_class0_fp[2][2][4];
    uint mv_fp[2][4];
    uint mv_class0_hp[2][2];
    uint mv_hp[2][2];
};

struct InterFrame
{
    // The source, the reconstruction and LAST's picture: one 8-bit plane each.
    uint* source_y;
    uint* source_u;
    uint* source_v;
    uint* recon_y;
    uint* recon_u;
    uint* recon_v;
    uint* last_y;
    uint* last_u;
    uint* last_v;
    // The coefficient levels, one 32-bit value per sample position.
    int* levels_y;
    int* levels_u;
    int* levels_v;
    // One word per 4x4 unit, `stride / 4` units per row of each plane.
    uint* nonzero_y;
    uint* nonzero_u;
    uint* nonzero_v;
    // `mi_rows` rows of `mi_cols` cells and of motion vectors: the host's decisions, then the
    // coded blocks.
    uint* grid;
    uint* mvs;
    // The previous frame's cells and vectors, read when use_prev is set.
    uint* prev_grid;
    uint* prev_mvs;
    MvRefTables* mvref;
    // The interpolation filters, [filter][sixteenth of a sample][tap].
    int* filters;
    // With `decide`: the costs, and the motion search's vector for each 16x16 block in raster order.
    ModeCosts* costs;
    uint* searched;
    // With `use_statics`: one word per superblock in raster order, bit 0 set where it is static.
    uint* statics;
    // The inverse scans (lib/tx_block's inverse_scan_at).
    uint* iscans;
    // Samples per luma row, a multiple of 64; chroma rows have half as many.
    uint stride_y;
    uint mi_rows;
    uint mi_cols;
    uint sb_cols;
    uint tile_cols_log2;
    // ONLY_4X4 0 to ALLOW_32X32 3.
    uint tx_mode;
    // The visible size: LAST's samples past it repeat its edge samples.
    uint width;
    uint height;
    // Regular 0, smooth 1, sharp 2, bilinear 3.
    uint filter;
    uint allow_hp;
    uint use_prev;
    uint decide;
    // The rate's weight against distortion: per bit, in sums of absolute differences (libvpx's
    // sad_per_bit) and as libvpx's rdmult.
    uint sad_per_bit;
    uint rdmult;
    uint use_statics;
    // A static block's cell without its size: segment, skip and ZEROMV.
    uint static_cell;
    Quantizer quant_y;
    Quantizer quant_uv;
};

struct InterParams
{
    InterFrame* frame;
    // The anti-diagonal of superblocks this dispatch codes: row + column.
    uint diagonal;
    uint pad;
};

uint* source_plane(InterFrame* f, uint plane)
{
    return plane == 0 ? f.source_y : (plane == 1 ? f.source_u : f.source_v);
}

uint* recon_plane(InterFrame* f, uint plane)
{
    return plane == 0 ? f.recon_y : (plane == 1 ? f.recon_u : f.recon_v);
}

uint* last_plane(InterFrame* f, uint plane)
{
    return plane == 0 ? f.last_y : (plane == 1 ? f.last_u : f.last_v);
}

int* levels_plane(InterFrame* f, uint plane)
{
    return plane == 0 ? f.levels_y : (plane == 1 ? f.levels_u : f.levels_v);
}

uint* nonzero_plane(InterFrame* f, uint plane)
{
    return plane == 0 ? f.nonzero_y : (plane == 1 ? f.nonzero_u : f.nonzero_v);
}

// 8.5.2.2: a vector component in sixteenths of the plane's samples, kept within the block's own
// size plus the filter's reach of the frame's edges around the block, which starts `mi` 8x8 units
// into the frame's `count` and is `extent` units long. `s` is the plane's subsampling.
int clamp_component(int v, uint mi, uint count, uint extent, uint s)
{
    int to_start = (-int(mi * 8 * 16)) >> s;
    int to_end = ((int(count) - int(extent) - int(mi)) * 8 * 16) >> s;
    int spel_start = (4 + int((extent * 8) >> s)) << 4;
    int spel_end = spel_start - 16;
    return clamp((2 * v) >> s, to_start - spel_start, to_end + spel_end);
}

// Round2(sum, 7), clipped to a sample.
int filtered(int sum)
{
    return clamp((sum + 64) >> 7, 0, 255);
}

// Where a block's prediction from LAST with a vector reads, in one plane (8.5.2.3 for a reference
// of the frame's size: steps of one sample).
struct InterSource
{
    uint plane;
    // The first column and row the filter's taps read, and the filters' offsets in `filters`.
    int col0;
    int row0;
    uint kernel_x;
    uint kernel_y;
    // A whole-sample position, which every filter's phase 0 passes through.
    bool whole;
    // LAST's last visible column and row: samples past them repeat them.
    int last_x;
    int last_y;
};

InterSource inter_source(InterFrame* f, uint plane, uint mi_row, uint mi_col, uint mi_size, int2 mv)
{
    uint s = plane > 0 ? 1 : 0;
    int start_x = int(((mi_col * 8) >> s) << 4) + clamp_component(mv.y, mi_col, f.mi_cols, mi_size, s);
    int start_y = int(((mi_row * 8) >> s) << 4) + clamp_component(mv.x, mi_row, f.mi_rows, mi_size, s);
    InterSource src;
    src.plane = plane;
    src.col0 = (start_x >> 4) - 3;
    src.row0 = (start_y >> 4) - 3;
    src.kernel_x = (f.filter * 16 + uint(start_x & 15)) * 8;
    src.kernel_y = (f.filter * 16 + uint(start_y & 15)) * 8;
    src.whole = ((start_x | start_y) & 15) == 0;
    src.last_x = int((f.width + s) >> s) - 1;
    src.last_y = int((f.height + s) >> s) - 1;
    return src;
}

// The prediction of sample (c, r) of the block (8.5.2.4): eight rows of the horizontal pass, then
// the vertical pass over them.
int predict_sample(InterFrame* f, InterSource src, uint c, uint r)
{
    uint* last = last_plane(f, src.plane);
    uint stride = f.stride_y >> (src.plane > 0 ? 1 : 0);
    if (src.whole)
        return sample(last, stride, uint(clamp(src.col0 + 3 + int(c), 0, src.last_x)),
                      uint(clamp(src.row0 + 3 + int(r), 0, src.last_y)));
    int sum = 0;
    for (uint tap = 0; tap < 8; tap++)
    {
        uint row = uint(clamp(src.row0 + int(r + tap), 0, src.last_y));
        int across = 0;
        for (uint j = 0; j < 8; j++)
        {
            uint col = uint(clamp(src.col0 + int(c + j), 0, src.last_x));
            across += f.filters[src.kernel_x + j] * sample(last, stride, col, row);
        }
        sum += f.filters[src.kernel_y + tap] * filtered(across);
    }
    return filtered(sum);
}

// Predicts every plane of the inter block of mi_size x mi_size 8x8 units at (mi_row, mi_col) from
// LAST with `mv` (8.5.2), into whole words of the reconstruction, past the frame's edge too: intra
// blocks read the frame up to the edge of its last mode-info unit.
void predict_inter(InterFrame* f, uint mi_row, uint mi_col, uint mi_size, int2 mv, uint t)
{
    for (uint plane = 0; plane < 3; plane++)
    {
        uint s = plane > 0 ? 1 : 0;
        uint size = (mi_size * 8) >> s;
        uint x = (mi_col * 8) >> s;
        uint y = (mi_row * 8) >> s;
        uint stride = f.stride_y >> s;
        uint* recon = recon_plane(f, plane);
        InterSource src = inter_source(f, plane, mi_row, mi_col, mi_size, mv);
        // Each thread makes four samples, a word.
        uint words = size / 4;
        for (uint k = t; k < size * words; k += 32)
        {
            uint r = k / words;
            uint c = (k % words) * 4;
            uint packed = 0;
            for (uint i = 0; i < 4; i++)
                packed |= uint(predict_sample(f, src, c + i, r)) << (i * 8);
            recon[(y + r) * (stride / 4) + (x + c) / 4] = packed;
        }
    }
    AllMemoryBarrierWithGroupSync();
}

// A vector component without its eighth-sample bit, rounded toward zero.
int toward_zero(int v)
{
    return (v & 1) != 0 ? v + (v > 0 ? -1 : 1) : v;
}

// The size of a block from its mode-info cell, in 8x8 units, for the square sizes the host's
// partitions use.
uint square_mi(uint size)
{
    // BLOCK_8X8 3, BLOCK_16X16 6, BLOCK_32X32 9, BLOCK_64X64 12.
    return 1u << ((size - 3) / 3);
}

// The size of the static block covering cell (r, c): the largest square that the bitstream can
// code whole there, one whose top-left quarter ends inside the frame.
uint static_size(InterFrame* f, uint r, uint c)
{
    for (uint level = 3; level > 0; level--)
    {
        uint size = 1u << level;
        if (r - r % size + size / 2 < f.mi_rows && c - c % size + size / 2 < f.mi_cols)
            return 3 + 3 * level;
    }
    return 3;
}

// Block size group by block size (libvpx's size_group_lookup).
static const uint SIZE_GROUP[13] = { 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3 };
static const uint INTRA_MODES[4] = { DC_PRED, V_PRED, H_PRED, TM_PRED };

static groupshared uint g_sum;
static groupshared uint g_cost[4];

// The sum of every thread's `value`.
uint group_sum(uint value, uint t)
{
    if (t == 0)
        g_sum = 0;
    GroupMemoryBarrierWithGroupSync();
    InterlockedAdd(g_sum, value);
    GroupMemoryBarrierWithGroupSync();
    uint sum = g_sum;
    GroupMemoryBarrierWithGroupSync();
    return sum;
}

// The block's neighbours above and to the left, as the contexts of its mode info see them.
struct Neighbours
{
    bool has_above;
    bool has_left;
    uint above;
    uint left;
};

Neighbours neighbours(InterFrame* f, uint mi_row, uint mi_col, uint tile_start)
{
    Neighbours n;
    n.has_above = mi_row > 0;
    n.has_left = mi_col > tile_start;
    n.above = n.has_above ? f.grid[(mi_row - 1) * f.mi_cols + mi_col] : 0;
    n.left = n.has_left ? f.grid[mi_row * f.mi_cols + mi_col - 1] : 0;
    return n;
}

// The skip flag's context, as tile_entropy codes it.
uint skip_context(Neighbours n)
{
    return (n.has_above && (n.above & 0x10) != 0 ? 1 : 0)
           + (n.has_left && (n.left & 0x10) != 0 ? 1 : 0);
}

// The costs of the reference, intra in x and LAST in y, with the contexts tile_entropy codes them
// with: every inter neighbour predicts from LAST.
uint2 reference_costs(ModeCosts* c, Neighbours n)
{
    bool above_intra = !is_inter(n.above);
    bool left_intra = !is_inter(n.left);
    uint inter_ctx = 0;
    uint ref_ctx = 2;
    if (n.has_above && n.has_left)
    {
        inter_ctx = above_intra && left_intra ? 3 : (above_intra || left_intra ? 1 : 0);
        ref_ctx = above_intra && left_intra ? 2 : 4;
    }
    else if (n.has_above || n.has_left)
    {
        bool intra = n.has_above ? above_intra : left_intra;
        inter_ctx = intra ? 2 : 0;
        ref_ctx = intra ? 2 : 4;
    }
    return uint2(c.is_inter[inter_ctx][0], c.is_inter[inter_ctx][1] + c.last[ref_ctx]);
}

// The cost of a nonzero component of a motion vector difference, 0 vertical (libvpx's
// build_nmv_component_cost_table, for one value).
uint mv_component_cost(ModeCosts* c, uint comp, int v, bool use_hp)
{
    uint z = uint(abs(v)) - 1;
    uint cls = z < 16 ? 0 : min(firstbithigh(z >> 3), 10u);
    uint offset = z - (cls == 0 ? 0 : (2u << (cls + 2)));
    uint integer = offset >> 3;
    uint fraction = (offset >> 1) & 3;
    uint hp = offset & 1;
    uint cost = c.mv_sign[comp][v < 0 ? 1 : 0] + c.mv_class[comp][cls];
    if (cls == 0)
    {
        cost += c.mv_class0[comp][integer] + c.mv_class0_fp[comp][integer][fraction];
    }
    else
    {
        for (uint i = 0; i < cls; i++)
            cost += c.mv_bits[comp][i][(integer >> i) & 1];
        cost += c.mv_fp[comp][fraction];
    }
    if (use_hp)
        cost += cls == 0 ? c.mv_class0_hp[comp][hp] : c.mv_hp[comp][hp];
    return cost;
}

// The cost of a motion vector difference, (row, column).
uint mv_cost(ModeCosts* c, int2 diff, bool use_hp)
{
    uint joint = (diff.y != 0 ? 1 : 0) | (diff.x != 0 ? 2 : 0);
    uint cost = c.mv_joint[joint];
    if (diff.x != 0)
        cost += mv_component_cost(c, 0, diff.x, use_hp);
    if (diff.y != 0)
        cost += mv_component_cost(c, 1, diff.y, use_hp);
    return cost;
}

// The sum of absolute differences between the source's luma and its prediction from LAST with `mv`,
// as predict_inter makes it, over the block of mi_size x mi_size 8x8 units at (mi_row, mi_col).
uint inter_sad(InterFrame* f, uint mi_row, uint mi_col, uint mi_size, int2 mv, uint t)
{
    uint size = mi_size * 8;
    InterSource src = inter_source(f, 0, mi_row, mi_col, mi_size, mv);
    uint sad = 0;
    for (uint k = t; k < size * size; k += 32)
    {
        uint r = k / size;
        uint c = k % size;
        int s = sample(f.source_y, f.stride_y, mi_col * 8 + c, mi_row * 8 + r);
        sad += uint(abs(s - predict_sample(f, src, c, r)));
    }
    return group_sum(sad, t);
}

// Adds to g_cost[m] the sum of absolute differences between the source square at (x, y) of a
// plane and its prediction by INTRA_MODES[m] from the reconstruction's edges, for each m.
void add_intra_sads(InterFrame* f, uint plane, uint x, uint y, uint size, bool have_above,
                    bool have_left, uint t)
{
    uint s = plane > 0 ? 1 : 0;
    uint stride = f.stride_y >> s;
    load_edges(recon_plane(f, plane), stride, x, y, size, have_above, have_left,
               ((f.mi_cols * 8) >> s) - 1, ((f.mi_rows * 8) >> s) - 1, t);
    int dc = dc_value(size, have_above, have_left);
    uint sads[4] = { 0, 0, 0, 0 };
    for (uint k = t; k < size * size; k += 32)
    {
        uint i = k / size;
        uint j = k % size;
        int v = sample(source_plane(f, plane), stride, x + j, y + i);
        for (uint m = 0; m < 4; m++)
            sads[m] += uint(abs(v - predict(INTRA_MODES[m], i, j, dc)));
    }
    for (uint m = 0; m < 4; m++)
        InterlockedAdd(g_cost[m], sads[m]);
    GroupMemoryBarrierWithGroupSync();
}

// Zeroes g_cost once every thread has read it.
void clear_costs(uint t)
{
    GroupMemoryBarrierWithGroupSync();
    if (t < 4)
        g_cost[t] = 0;
    GroupMemoryBarrierWithGroupSync();
}

// `cost` plus `rate` weighed by sad_per_bit.
uint weigh(InterFrame* f, uint cost, uint rate)
{
    return cost + ((rate * f.sad_per_bit + 256) >> 9);
}

// Decides the block's modes, and NEWMV's vector, into its first cell and vector (see the top of
// the file). Ties go to the earlier of ZEROMV, NEARESTMV, NEARMV, NEWMV and intra.
void decide_block(InterFrame* f, uint mi_row, uint mi_col, uint mi_size, uint tile_start,
                  uint tile_end, uint t)
{
    ModeCosts* c = f.costs;
    uint at = mi_row * f.mi_cols + mi_col;
    uint size_code = f.grid[at] & 0xf;
    // The block's size and segment id stay.
    uint kept = f.grid[at] & 0x7000f;
    Neighbours n = neighbours(f, mi_row, mi_col, tile_start);
    uint2 reference = reference_costs(c, n);

    MvRefSource s;
    s.grid = f.grid;
    s.mvs = f.mvs;
    s.prev_grid = f.prev_grid;
    s.prev_mvs = f.prev_mvs;
    s.tables = f.mvref;
    s.mi_rows = f.mi_rows;
    s.mi_cols = f.mi_cols;
    s.use_prev = f.use_prev != 0;
    s.allow_hp = f.allow_hp != 0;
    MvRefs refs = find_mv_refs(s, mi_row, mi_col, size_code, tile_start, tile_end);
    int2 searched = unpack_mv(f.searched[(mi_row / 2) * ((f.mi_cols + 1) / 2) + mi_col / 2]);
    if (!refs.use_hp)
        searched = int2(toward_zero(searched.x), toward_zero(searched.y));

    uint modes[4] = { ZEROMV, NEARESTMV, NEARMV, NEWMV };
    int2 vectors[4] = { int2(0, 0), refs.nearest, refs.near, searched };
    uint sads[4] = { 0, 0, 0, 0 };
    uint best = 0;
    uint best_cost = 0xffffffffu;
    for (uint i = 0; i < 4; i++)
    {
        // A vector tried already keeps its sum.
        bool known = false;
        for (uint j = 0; j < i; j++)
        {
            if (!known && all(vectors[j] == vectors[i]))
            {
                sads[i] = sads[j];
                known = true;
            }
        }
        if (!known)
            sads[i] = inter_sad(f, mi_row, mi_col, mi_size, vectors[i], t);
        uint rate = reference.y + c.inter_mode[refs.mode_context][modes[i] - NEARESTMV];
        if (modes[i] == NEWMV)
            rate += mv_cost(c, vectors[i] - refs.nearest, refs.use_hp);
        uint cost = weigh(f, sads[i], rate);
        if (cost < best_cost)
        {
            best = i;
            best_cost = cost;
        }
    }
    uint cell = kept | (modes[best] << 8);
    int2 mv = vectors[best];

    // Intra: the luma mode, then, if intra wins, the chroma mode.
    uint size = mi_size * 8;
    clear_costs(t);
    add_intra_sads(f, 0, mi_col * 8, mi_row * 8, size, n.has_above, n.has_left, t);
    uint y_mode = DC_PRED;
    uint y_cost = 0xffffffffu;
    for (uint m = 0; m < 4; m++)
    {
        uint rate = reference.x + c.y_mode[SIZE_GROUP[size_code]][INTRA_MODES[m]];
        uint cost = weigh(f, g_cost[m], rate);
        if (cost < y_cost)
        {
            y_mode = INTRA_MODES[m];
            y_cost = cost;
        }
    }
    if (y_cost < best_cost)
    {
        clear_costs(t);
        for (uint plane = 1; plane < 3; plane++)
            add_intra_sads(f, plane, mi_col * 4, mi_row * 4, size / 2, n.has_above, n.has_left, t);
        uint uv_mode = DC_PRED;
        uint uv_cost = 0xffffffffu;
        for (uint m = 0; m < 4; m++)
        {
            uint cost = weigh(f, g_cost[m], c.uv_mode[y_mode][INTRA_MODES[m]]);
            if (cost < uv_cost)
            {
                uv_mode = INTRA_MODES[m];
                uv_cost = cost;
            }
        }
        cell = kept | (y_mode << 8) | (uv_mode << 12);
        mv = int2(0, 0);
    }

    GroupMemoryBarrierWithGroupSync();
    if (t == 0)
    {
        f.grid[at] = cell;
        f.mvs[at] = pack_mv(mv);
    }
    AllMemoryBarrierWithGroupSync();
}

// Whether the residual of the inter block whose prediction is in the reconstruction, over every
// plane, is worth coding: libvpx's RDCOST of coding it against that of skipping it, each with the
// skip flag's cost.
bool worth_coding(InterFrame* f, uint mi_row, uint mi_col, uint mi_size, uint luma_log2,
                  uint chroma_log2, uint skip_ctx, uint t)
{
    int64_t error = 0;
    int64_t rate = 0;
    for (uint plane = 0; plane < 3; plane++)
    {
        uint shift = plane == 0 ? 0 : 1;
        uint tx_log2 = plane == 0 ? luma_log2 : chroma_log2;
        uint step = 1u << tx_log2;
        uint extent = (mi_size * 8) >> shift;
        uint stride = f.stride_y >> shift;
        for (uint ty = 0; ty < extent; ty += step)
        {
            for (uint tx = 0; tx < extent; tx += step)
            {
                uint x = ((mi_col * 8) >> shift) + tx;
                uint y = ((mi_row * 8) >> shift) + ty;
                if (x >= (f.mi_cols * 8) >> shift || y >= (f.mi_rows * 8) >> shift)
                    continue;
                load_prediction(recon_plane(f, plane), stride, x, y, step, t);
                Gain g = residual_gain(source_plane(f, plane), stride,
                                       plane == 0 ? f.quant_y : f.quant_uv, x, y, tx_log2,
                                       DCT_DCT, t);
                error += g.error;
                rate += g.rate;
            }
        }
    }
    if (rate == 0)
        return false;
    int64_t rdmult = f.rdmult;
    int64_t coded = ((rate + f.costs.skip[skip_ctx][0]) * rdmult + 256) >> 9;
    int64_t skipped = (int64_t(f.costs.skip[skip_ctx][1]) * rdmult + 256) >> 9;
    return coded - skipped < (error << 7);
}

void code_block(InterFrame* f, uint mi_row, uint mi_col, uint mi_size, uint tile_start,
                uint tile_end, bool decide, uint t)
{
    if (decide)
        decide_block(f, mi_row, mi_col, mi_size, tile_start, tile_end, t);
    uint at = mi_row * f.mi_cols + mi_col;
    uint cell = f.grid[at];
    bool skip = (cell & 0x10) != 0;
    uint y_mode = (cell >> 8) & 0xf;
    uint uv_mode = (cell >> 12) & 0xf;
    bool inter = is_inter(cell);

    // The vector, settled as the decoder derives it, and the prediction of the whole block.
    int2 mv = int2(0, 0);
    if (inter)
    {
        MvRefSource s;
        s.grid = f.grid;
        s.mvs = f.mvs;
        s.prev_grid = f.prev_grid;
        s.prev_mvs = f.prev_mvs;
        s.tables = f.mvref;
        s.mi_rows = f.mi_rows;
        s.mi_cols = f.mi_cols;
        s.use_prev = f.use_prev != 0;
        s.allow_hp = f.allow_hp != 0;
        MvRefs refs = find_mv_refs(s, mi_row, mi_col, cell & 0xf, tile_start, tile_end);
        if (y_mode == NEARESTMV)
            mv = refs.nearest;
        else if (y_mode == NEARMV)
            mv = refs.near;
        else if (y_mode == NEWMV)
        {
            mv = unpack_mv(f.mvs[at]);
            if (!refs.use_hp)
                mv = int2(toward_zero(mv.x), toward_zero(mv.y));
        }
        predict_inter(f, mi_row, mi_col, mi_size, mv, t);
    }

    // Transform sizes: the largest the block and the transform mode allow; chroma's fits the
    // chroma block.
    uint size = mi_size * 8;
    uint luma_log2 = min(min(firstbithigh(size), 5u), f.tx_mode + 2);
    uint chroma_log2 = min(luma_log2, min(firstbithigh(size / 2), 5u));
    bool have_above = mi_row > 0;
    bool have_left = mi_col > tile_start;
    if (inter && decide)
    {
        uint skip_ctx = skip_context(neighbours(f, mi_row, mi_col, tile_start));
        skip = !worth_coding(f, mi_row, mi_col, mi_size, luma_log2, chroma_log2, skip_ctx, t);
    }

    bool nonzero = false;
    for (uint plane = 0; plane < 3; plane++)
    {
        uint shift = plane == 0 ? 0 : 1;
        uint tx_log2 = plane == 0 ? luma_log2 : chroma_log2;
        uint step = 1u << tx_log2;
        uint extent = size >> shift;
        uint base_x = (mi_col * 8) >> shift;
        uint base_y = (mi_row * 8) >> shift;
        uint limit_x = (f.mi_cols * 8) >> shift;
        uint limit_y = (f.mi_rows * 8) >> shift;
        uint stride = plane == 0 ? f.stride_y : f.stride_y / 2;
        uint* recon = recon_plane(f, plane);
        uint mode = plane == 0 ? y_mode : uv_mode;
        for (uint ty = 0; ty < extent; ty += step)
        {
            for (uint tx = 0; tx < extent; tx += step)
            {
                uint x = base_x + tx;
                uint y = base_y + ty;
                if (x >= limit_x || y >= limit_y)
                    continue;
                uint tx_type = DCT_DCT;
                if (inter)
                {
                    // A skipped inter block's prediction stands.
                    if (skip)
                        continue;
                    load_prediction(recon, stride, x, y, step, t);
                }
                else
                {
                    bool above = have_above || ty > 0;
                    bool left = have_left || tx > 0;
                    load_edges(recon, stride, x, y, step, above, left, limit_x - 1, limit_y - 1, t);
                    predict_intra(mode, step, dc_value(step, above, left), t);
                    if (skip)
                    {
                        store_prediction(recon, stride, x, y, step, t);
                        continue;
                    }
                    tx_type = tx_type_of(plane, tx_log2, mode);
                }
                bool any = code_residual(source_plane(f, plane), recon, levels_plane(f, plane),
                                         nonzero_plane(f, plane), f.iscans, stride,
                                         plane == 0 ? f.quant_y : f.quant_uv, x, y, tx_log2,
                                         tx_type, t);
                nonzero = nonzero || any;
            }
        }
    }

    // The block, into every cell it covers inside the frame, with its segment id.
    uint coded = (cell & 0x7000f) | (nonzero ? 0 : 0x10) | (y_mode << 8)
                 | ((inter ? 0 : uv_mode) << 12);
    for (uint k = t; k < mi_size * mi_size; k += 32)
    {
        uint r = mi_row + k / mi_size;
        uint c = mi_col + k % mi_size;
        if (r < f.mi_rows && c < f.mi_cols)
        {
            f.grid[r * f.mi_cols + c] = coded;
            f.mvs[r * f.mi_cols + c] = pack_mv(mv);
        }
    }
    AllMemoryBarrierWithGroupSync();
}

[shader("compute")]
[numthreads(32, 1, 1)]
void inter_sb(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID, uniform InterParams p)
{
    // Read through the pointer at every use (see tile_entropy).
    InterFrame* f = p.frame;
    uint t = local.x;
    uint first_row = p.diagonal >= f.sb_cols ? p.diagonal - (f.sb_cols - 1) : 0;
    uint sb_row = first_row + group.x;
    uint sb_col = p.diagonal - sb_row;

    // The mi columns of the superblock's tile (libvpx's get_tile_offset).
    uint tile_start = 0;
    uint tile_end = f.mi_cols;
    for (uint tile = 0; tile < (1u << f.tile_cols_log2); tile++)
    {
        uint start = min(((tile * f.sb_cols) >> f.tile_cols_log2) * 8, f.mi_cols);
        uint end = min((((tile + 1) * f.sb_cols) >> f.tile_cols_log2) * 8, f.mi_cols);
        if (start <= sb_col * 8 && sb_col * 8 < end)
        {
            tile_start = start;
            tile_end = end;
        }
    }

    // A static superblock's blocks, into its cells.
    bool fixed = f.use_statics != 0 && (f.statics[sb_row * f.sb_cols + sb_col] & 1) != 0;
    if (fixed)
    {
        for (uint k = t; k < 64; k += 32)
        {
            uint r = sb_row * 8 + k / 8;
            uint c = sb_col * 8 + k % 8;
            if (r < f.mi_rows && c < f.mi_cols)
            {
                f.grid[r * f.mi_cols + c] = static_size(f, r, c) | f.static_cell;
                f.mvs[r * f.mi_cols + c] = 0;
            }
        }
        AllMemoryBarrierWithGroupSync();
    }
    bool decide = f.decide != 0 && !fixed;

    // The superblock's cells in Z order: a block's first cell comes before every cell of the
    // blocks after it in decoding order.
    for (uint z = 0; z < 64; z++)
    {
        uint dc = (z & 1) | ((z >> 1) & 2) | ((z >> 2) & 4);
        uint dr = ((z >> 1) & 1) | ((z >> 2) & 2) | ((z >> 3) & 4);
        uint mi_row = sb_row * 8 + dr;
        uint mi_col = sb_col * 8 + dc;
        if (mi_row >= f.mi_rows || mi_col >= f.mi_cols)
            continue;
        uint mi_size = square_mi(f.grid[mi_row * f.mi_cols + mi_col] & 0xf);
        if (mi_row % mi_size == 0 && mi_col % mi_size == 0)
            code_block(f, mi_row, mi_col, mi_size, tile_start, tile_end, decide, t);
    }
}
