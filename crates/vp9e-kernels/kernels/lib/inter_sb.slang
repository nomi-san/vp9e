// Inter frame coding, one superblock per workgroup, in passes, each a kernel of its own
// (kernels/inter_sb_<pass>.slang, `run<PASS>`), which takes only the registers and groupshared
// memory its pass needs:
// - SETTLE, for the host's decisions: each block's vector as the decoder derives it, one
//   anti-diagonal of superblocks per dispatch, as motion vector candidates lie above and to the
//   left;
// - CANDIDATES, with `decide`, every superblock in one dispatch: each block's candidate vectors
//   weighed, and its vector started at zero;
// - CHOOSE, with `decide`, every superblock in one dispatch per round: half of the blocks choose
//   their vector, each round reading the round before's vectors from a copy;
// - CODE, every superblock in one dispatch: every inter block's prediction and residual, with
//   `decide` its skip flag and whether intra beats it; intra blocks only labelled;
// - READY, every superblock in one dispatch per round: the intra blocks whose neighbours above,
//   to the left and above left are coded, whose prediction reads their final reconstruction;
// - INTRA, one anti-diagonal per dispatch: the intra blocks READY left, in order; superblocks
//   without one return at once;
// - RELABEL, with `decide`, every superblock in one dispatch: each inter block takes the cheapest
//   mode that predicts with its vector from its final candidates.
//
// The host's mode-info grid gives each block's size and modes: square blocks of 8x8 and larger;
// intra blocks with luma and chroma modes among DC, V, H and TM; inter blocks, which predict from
// LAST, with NEARESTMV, NEARMV, ZEROMV or NEWMV, NEWMV's vector in the motion vector buffer. SETTLE
// gives each block the vector the decoder will derive (lib/mvref): the candidates for NEARESTMV
// and NEARMV, zero for ZEROMV, and for NEWMV the given vector, its eighth-sample bit dropped toward
// zero where the candidates rule high precision out. CODE predicts an inter block whole, every
// plane, from LAST's picture with the frame's interpolation filter (the specification's 8.5.2),
// then codes the residual of every transform block in the residual syntax's order (lib/tx_block).
// INTRA predicts an intra block's transform blocks one by one, as intra_sb does. vp9e-ref's
// encode_inter_frame computes exactly the same vectors, skip flags, levels and reconstruction.
//
// A block the host marks skipped keeps its prediction: it has no residual.
//
// With `decide` set, the kernel makes each block's decisions itself, keeping only its size from the
// host: its vector by the luma prediction's sum of absolute differences plus the rate of the
// choice times sad_per_bit, among zero, the motion search's vectors of the block and of its
// neighbours, and the previous frame's vector there, in rounds that let neighbours agree
// (start_block, choose_block); skip, where the residual's drop in squared error is not worth its
// estimated rate times rdmult; and, where the residual is worth coding, intra DC, V, H or TM
// instead if one costs less (decide_intra), as libvpx's realtime mode decision does
// (vp9_pickmode.c). Its bit costs come from the frame's probabilities.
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
    // A copy of mvs, which the CHOOSE pass reads while it rewrites mvs; and CHOICE_WORDS words
    // per cell (start_block, choose_block, the READY pass).
    uint* round_mvs;
    uint* choices;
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
    // The scans (lib/tx_block's inverse_scan_at).
    uint* scans;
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
    // For SETTLE and INTRA, the anti-diagonal of superblocks this dispatch codes: row + column;
    // for CHOOSE, the round from 0; for READY, the round from 1.
    uint diagonal;
    uint pad;
};

static const uint PASS_SETTLE = 0;
static const uint PASS_CODE = 1;
static const uint PASS_INTRA = 2;
static const uint PASS_RELABEL = 3;
static const uint PASS_CANDIDATES = 4;
static const uint PASS_CHOOSE = 5;
static const uint PASS_READY = 6;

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

// Sample (c, r) of a block's prediction at a whole-sample position, which every filter's phase 0
// passes through.
int whole_sample(InterFrame* f, InterSource src, uint c, uint r)
{
    return sample(last_plane(f, src.plane), f.stride_y >> (src.plane > 0 ? 1 : 0),
                  uint(clamp(src.col0 + 3 + int(c), 0, src.last_x)),
                  uint(clamp(src.row0 + 3 + int(r), 0, src.last_y)));
}

// Elsewhere a block's prediction (8.5.2.4) comes a tile of at most TILE_WIDTH x TILE_HEIGHT samples
// at a time: the horizontal pass of each row the tile's samples read, once, then the vertical pass
// from those rows. transform's g_block, free while a block is predicted, holds the rows.
static const uint TILE_WIDTH = 32;
static const uint TILE_HEIGHT = 16;

// The horizontal pass for the tile of width x height samples at (tx, ty) of the block whose
// prediction `src` describes: the 8-tap filter across, rounded and clipped as libvpx keeps it,
// on every row from three above the tile's first to four below its last, into g_block, `width`
// values a row.
void horizontal_pass(InterFrame* f, InterSource src, uint tx, uint ty, uint width, uint height,
                     uint t)
{
    uint* last = last_plane(f, src.plane);
    uint stride = f.stride_y >> (src.plane > 0 ? 1 : 0);
    for (uint k = t; k < (height + 7) * width; k += 32)
    {
        uint row = uint(clamp(src.row0 + int(ty + k / width), 0, src.last_y));
        uint c = tx + k % width;
        int across = 0;
        for (uint j = 0; j < 8; j++)
        {
            uint col = uint(clamp(src.col0 + int(c + j), 0, src.last_x));
            across += f.filters[src.kernel_x + j] * sample(last, stride, col, row);
        }
        g_block[k] = filtered(across);
    }
    GroupMemoryBarrierWithGroupSync();
}

// Sample (c, r) of the tile, `width` samples a row, whose horizontal pass is in g_block: the
// vertical pass.
int vertical_pass(InterFrame* f, InterSource src, uint c, uint r, uint width)
{
    int sum = 0;
    for (uint tap = 0; tap < 8; tap++)
        sum += f.filters[src.kernel_y + tap] * g_block[(r + tap) * width + c];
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
        if (src.whole)
        {
            uint words = size / 4;
            for (uint k = t; k < size * words; k += 32)
            {
                uint r = k / words;
                uint c = (k % words) * 4;
                uint packed = 0;
                for (uint i = 0; i < 4; i++)
                    packed |= uint(whole_sample(f, src, c + i, r)) << (i * 8);
                recon[(y + r) * (stride / 4) + (x + c) / 4] = packed;
            }
            continue;
        }
        uint width = min(size, TILE_WIDTH);
        uint height = min(size, TILE_HEIGHT);
        for (uint ty = 0; ty < size; ty += height)
        {
            for (uint tx = 0; tx < size; tx += width)
            {
                horizontal_pass(f, src, tx, ty, width, height, t);
                uint words = width / 4;
                for (uint k = t; k < height * words; k += 32)
                {
                    uint r = k / words;
                    uint c = (k % words) * 4;
                    uint packed = 0;
                    for (uint i = 0; i < 4; i++)
                        packed |= uint(vertical_pass(f, src, c + i, r, width)) << (i * 8);
                    recon[(y + ty + r) * (stride / 4) + (x + tx + c) / 4] = packed;
                }
                // The next tile's horizontal pass rewrites g_block.
                GroupMemoryBarrierWithGroupSync();
            }
        }
    }
    AllMemoryBarrierWithGroupSync();
}

// Zeroes the block's reconstruction in every plane, the words predict_inter writes: the INTRA pass
// rewrites every transform block of an intra block that starts inside the frame's mode-info units,
// and the samples past them stay zero.
void clear_block(InterFrame* f, uint mi_row, uint mi_col, uint mi_size, uint t)
{
    for (uint plane = 0; plane < 3; plane++)
    {
        uint s = plane > 0 ? 1 : 0;
        uint size = (mi_size * 8) >> s;
        uint x = (mi_col * 8) >> s;
        uint y = (mi_row * 8) >> s;
        uint stride = f.stride_y >> s;
        uint* recon = recon_plane(f, plane);
        uint words = size / 4;
        for (uint k = t; k < size * words; k += 32)
            recon[(y + k / words) * (stride / 4) + (x + (k % words) * 4) / 4] = 0;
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
    if (src.whole)
    {
        for (uint k = t; k < size * size; k += 32)
        {
            uint r = k / size;
            uint c = k % size;
            int s = sample(f.source_y, f.stride_y, mi_col * 8 + c, mi_row * 8 + r);
            sad += uint(abs(s - whole_sample(f, src, c, r)));
        }
        return group_sum(sad, t);
    }
    uint width = min(size, TILE_WIDTH);
    uint height = min(size, TILE_HEIGHT);
    for (uint ty = 0; ty < size; ty += height)
    {
        for (uint tx = 0; tx < size; tx += width)
        {
            horizontal_pass(f, src, tx, ty, width, height, t);
            for (uint k = t; k < width * height; k += 32)
            {
                uint r = k / width;
                uint c = k % width;
                int s = sample(f.source_y, f.stride_y, mi_col * 8 + tx + c, mi_row * 8 + ty + r);
                sad += uint(abs(s - vertical_pass(f, src, c, r, width)));
            }
            // The next tile's horizontal pass rewrites g_block.
            GroupMemoryBarrierWithGroupSync();
        }
    }
    return group_sum(sad, t);
}

// Adds to g_cost[m] the sum of absolute differences between the source square at (x, y) of a
// plane and its prediction by INTRA_MODES[m] from the edges of `edges`, the source's or the
// reconstruction's, for each m.
void add_intra_sads(InterFrame* f, uint* edges, uint plane, uint x, uint y, uint size,
                    bool have_above, bool have_left, uint t)
{
    uint s = plane > 0 ? 1 : 0;
    uint stride = f.stride_y >> s;
    load_edges(edges, stride, x, y, size, have_above, have_left,
               ((f.mi_cols * 8) >> s) - 1, ((f.mi_rows * 8) >> s) - 1, t);
    int dc = dc_value(size, have_above, have_left);
    uint sads[4] = { 0, 0, 0, 0 };
    for (uint k = t; k < size * size; k += 32)
    {
        uint i = k / size;
        uint j = k % size;
        int v = sample(source_plane(f, plane), stride, x + j, y + i);
        [ForceUnroll]
        for (uint m = 0; m < 4; m++)
            sads[m] += uint(abs(v - predict(INTRA_MODES[m], i, j, dc)));
    }
    [ForceUnroll]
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

// The motion search's vector for the 16x16 block holding 8x8 cell (r, c), without its eighth-sample
// bit: whether NEWMV may keep one depends on the final candidates, which a choice made side by
// side cannot know.
int2 searched_at(InterFrame* f, uint r, uint c)
{
    int2 mv = unpack_mv(f.searched[(r / 2) * ((f.mi_cols + 1) / 2) + c / 2]);
    return int2(toward_zero(mv.x), toward_zero(mv.y));
}

// Whether the neighbour at cell (r, c) of the block in superblock (sb_row, sb_col) skips, as far as
// is known while superblocks are coded side by side: in the same superblock, its final flag, as
// blocks are coded in decoding order; in a static superblock, yes; elsewhere, the previous frame's
// flag there, if there is a previous frame.
bool skips_known(InterFrame* f, uint r, uint c, uint sb_row, uint sb_col)
{
    uint at = r * f.mi_cols + c;
    if (r / 8 == sb_row && c / 8 == sb_col)
        return (f.grid[at] & 0x10) != 0;
    if (f.use_statics != 0 && (f.statics[(r / 8) * f.sb_cols + c / 8] & 1) != 0)
        return true;
    return f.use_prev != 0 && (f.prev_grid[at] & 0x10) != 0;
}

// The skip flag's context as the block's neighbours will give it (skips_known).
uint skip_context_known(InterFrame* f, uint mi_row, uint mi_col, uint tile_start)
{
    uint sb_row = mi_row / 8;
    uint sb_col = mi_col / 8;
    uint ctx = 0;
    if (mi_row > 0 && skips_known(f, mi_row - 1, mi_col, sb_row, sb_col))
        ctx++;
    if (mi_col > tile_start && skips_known(f, mi_row, mi_col - 1, sb_row, sb_col))
        ctx++;
    return ctx;
}

// Whether the source of the block's superblock is the same as the previous frame's.
bool source_unchanged(InterFrame* f, uint mi_row, uint mi_col)
{
    return f.use_statics != 0 && (f.statics[(mi_row / 8) * f.sb_cols + mi_col / 8] & 2) != 0;
}

// The block's neighbours for the costs of a choice made side by side: every inter neighbour
// predicts from LAST with a vector (NEARESTMV stands in for any inter mode).
Neighbours stand_in_neighbours(uint mi_row, uint mi_col, uint tile_start)
{
    Neighbours n;
    n.has_above = mi_row > 0;
    n.has_left = mi_col > tile_start;
    n.above = NEARESTMV << 8;
    n.left = NEARESTMV << 8;
    return n;
}

// The cheapest inter mode that predicts with `mv`, given the block's final candidates: under the
// default probabilities, which every frame codes with, NEARESTMV costs least in every inter mode
// context, then NEARMV, then ZEROMV (NEARMV costs 0.05 bits more where both neighbours are intra),
// and NEWMV adds the vector's difference.
uint cheapest_mode(int2 mv, MvRefs refs)
{
    if (all(mv == refs.nearest))
        return NEARESTMV;
    if (all(mv == refs.near))
        return NEARMV;
    return all(mv == 0) ? ZEROMV : NEWMV;
}

// A decided block's candidates for its vector, `CANDIDATES` of them: 0 zero; 1 and 2 the motion
// search's vectors of the 16x16 blocks above and to the left, where the frame's top and the tile's
// left edge allow; 3 the previous frame's final vector at the block, where it was inter and
// use_prev is set; 4 the block's own search vector; 5 and 6 the area's (area_vectors), where it
// has them. Neighbours' search vectors offer what the neighbours may choose, the area's what a
// block's own search may have missed, and the previous frame's what the area did.
static const uint CANDIDATES = 7;

// `choices` holds CHOICE_WORDS words per cell, from a decided block's first cell's: each
// candidate's luma sum of absolute differences, then the cost of the block's choice, then the
// area's two vectors (candidates 5 and 6, packed; 0 where there is none). In every cell of every
// block, CHOICE_CODED: for an intra block, the READY round that coded it, 0 until one does.
static const uint CHOICE_WORDS = 11;
static const uint CHOICE_COST = 7;
static const uint CHOICE_AREA = 8;
static const uint CHOICE_CODED = 10;

static groupshared uint g_area[2];

// The two vectors the motion search found most often, nonzero and at least twice each, among the
// 16x16 blocks of the 3x3 superblocks around superblock (sb_row, sb_col), with the eighth-sample
// bit dropped as searched_at drops it, into g_area, 0 where there is none (CANDIDATES pass): the
// area's motion, which a block can take where its own search and its neighbours' missed it, as a
// text line matches the next at a quarter of the size. Ties go to the earlier block in raster
// order. tx_block's g_pred, which the pass does not use otherwise, holds the vectors and their
// counts.
void area_vectors(InterFrame* f, uint sb_row, uint sb_col, uint t)
{
    uint wide = (f.mi_cols + 1) / 2;
    uint high = (f.mi_rows + 1) / 2;
    for (uint k = t; k < 144; k += 32)
    {
        int r = int(sb_row * 4 + k / 12) - 4;
        int c = int(sb_col * 4 + k % 12) - 4;
        int2 v = int2(0, 0);
        if (r >= 0 && c >= 0 && uint(r) < high && uint(c) < wide)
        {
            v = unpack_mv(f.searched[uint(r) * wide + uint(c)]);
            v = int2(toward_zero(v.x), toward_zero(v.y));
        }
        g_pred[k] = int(pack_mv(v));
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint k = t; k < 144; k += 32)
    {
        int count = 0;
        if (g_pred[k] != 0)
        {
            for (uint j = 0; j < 144; j++)
                count += g_pred[j] == g_pred[k] ? 1 : 0;
        }
        g_pred[144 + k] = count;
    }
    GroupMemoryBarrierWithGroupSync();
    if (t == 0)
    {
        int first = 0;
        int first_count = 1;
        for (uint k = 0; k < 144; k++)
        {
            if (g_pred[144 + k] > first_count)
            {
                first = g_pred[k];
                first_count = g_pred[144 + k];
            }
        }
        int second = 0;
        int second_count = 1;
        for (uint k = 0; k < 144; k++)
        {
            if (g_pred[k] != first && g_pred[144 + k] > second_count)
            {
                second = g_pred[k];
                second_count = g_pred[144 + k];
            }
        }
        g_area[0] = uint(first);
        g_area[1] = uint(second);
    }
    GroupMemoryBarrierWithGroupSync();
}

// Whether the block has candidate `i`.
bool has_candidate(InterFrame* f, uint i, uint mi_row, uint mi_col, uint tile_start)
{
    if (i == 1)
        return mi_row > 0;
    if (i == 2)
        return mi_col > tile_start;
    if (i == 3)
        return f.use_prev != 0 && is_inter(f.prev_grid[mi_row * f.mi_cols + mi_col]);
    if (i >= 5)
    {
        uint at = mi_row * f.mi_cols + mi_col;
        return f.choices[at * CHOICE_WORDS + CHOICE_AREA + i - 5] != 0;
    }
    return true;
}

// The block's candidate `i`, which it must have.
int2 candidate(InterFrame* f, uint i, uint mi_row, uint mi_col)
{
    if (i == 1)
        return searched_at(f, mi_row - 1, mi_col);
    if (i == 2)
        return searched_at(f, mi_row, mi_col - 1);
    if (i == 3)
    {
        int2 v = unpack_mv(f.prev_mvs[mi_row * f.mi_cols + mi_col]);
        return int2(toward_zero(v.x), toward_zero(v.y));
    }
    if (i == 4)
        return searched_at(f, mi_row, mi_col);
    if (i >= 5)
    {
        uint at = mi_row * f.mi_cols + mi_col;
        return unpack_mv(f.choices[at * CHOICE_WORDS + CHOICE_AREA + i - 5]);
    }
    return int2(0, 0);
}

// The cost of an inter choice of `mv`: the rate of the cheapest mode for it given the block's
// candidates `refs` (cheapest_mode), in the inter mode context of neighbours that predict with
// their nearest candidate, with the references' costs of neighbours that all predict from LAST,
// weighed by sad_per_bit, plus `sad`.
uint choice_cost(InterFrame* f, int2 mv, MvRefs refs, uint sad, uint mi_row, uint mi_col,
                 uint tile_start)
{
    ModeCosts* c = f.costs;
    uint context = f.mvref.counter_to_context[f.mvref.mode_2_counter[NEARESTMV] * 2];
    uint mode = cheapest_mode(mv, refs);
    uint rate = reference_costs(c, stand_in_neighbours(mi_row, mi_col, tile_start)).y
                + c.inter_mode[context][mode - NEARESTMV];
    if (mode == NEWMV)
        rate += mv_cost(c, mv - refs.nearest, false);
    return weigh(f, sad, rate);
}

// Starts a decided block's choice (CANDIDATES pass): its cells inter, its vector zero, where every
// choice starts, and in `choices` the area's vectors (g_area), the luma prediction's sum of
// absolute differences with each candidate, and the cost of zero as its neighbours' nearest
// candidate. Zero is where a still area's blocks agree, and where they stay unless their own
// prediction gains more than their vectors cost. A block of a superblock whose source has not
// changed weighs zero alone and keeps it: LAST holds what it showed, and any other vector would
// blur it; the skip choice decides whether to refine it, and intra may still beat it (CODE).
void start_block(InterFrame* f, uint mi_row, uint mi_col, uint mi_size, uint tile_start, uint t)
{
    uint at = mi_row * f.mi_cols + mi_col;
    // The block's size and segment id stay.
    uint kept = f.grid[at] & 0x7000f;
    GroupMemoryBarrierWithGroupSync();
    write_cells(f, mi_row, mi_col, mi_size, kept | (ZEROMV << 8), int2(0, 0), t);
    uint weighed = source_unchanged(f, mi_row, mi_col) ? 1 : CANDIDATES;
    if (t == 0)
    {
        f.choices[at * CHOICE_WORDS + CHOICE_AREA] = g_area[0];
        f.choices[at * CHOICE_WORDS + CHOICE_AREA + 1] = g_area[1];
    }
    AllMemoryBarrierWithGroupSync();
    uint sads[CANDIDATES] = { 0, 0, 0, 0, 0, 0, 0 };
    for (uint i = 0; i < weighed; i++)
    {
        if (!has_candidate(f, i, mi_row, mi_col, tile_start))
            continue;
        int2 v = candidate(f, i, mi_row, mi_col);
        // A vector tried already keeps its sum.
        bool known = false;
        for (uint j = 0; j < i; j++)
        {
            if (!known && has_candidate(f, j, mi_row, mi_col, tile_start)
                && all(candidate(f, j, mi_row, mi_col) == v))
            {
                sads[i] = sads[j];
                known = true;
            }
        }
        if (!known)
            sads[i] = inter_sad(f, mi_row, mi_col, mi_size, v, t);
    }
    MvRefs zero;
    zero.nearest = int2(0, 0);
    zero.near = int2(0, 0);
    zero.mode_context = 0;
    zero.use_hp = false;
    uint start = choice_cost(f, int2(0, 0), zero, sads[0], mi_row, mi_col, tile_start);
    if (t == 0)
    {
        for (uint i = 0; i < CANDIDATES; i++)
            f.choices[at * CHOICE_WORDS + i] = sads[i];
        f.choices[at * CHOICE_WORDS + CHOICE_COST] = start;
    }
    AllMemoryBarrierWithGroupSync();
}

// A round of the choice of decided blocks' vectors (CHOOSE pass), in which the blocks of one
// colour of a checkerboard of the blocks, by the round's parity, take the candidate whose sum of
// absolute differences (`choices`) plus rate costs least (choice_cost), the rate priced with the
// candidates the round before's vectors give the block (`round_mvs`), and keep its cost in
// `choices`. The neighbours above and to the left, which give a block its nearest
// candidates, are of the other colour and keep their vectors this round. Blocks read only the
// round before's vectors, so they choose side by side. A block takes a neighbour's vector where
// its prediction is as good: its own neighbours are offered it the next round. Ties go to the
// earlier candidate.
void choose_block(InterFrame* f, uint mi_row, uint mi_col, uint mi_size, uint tile_start,
                  uint tile_end, uint round, uint t)
{
    if (source_unchanged(f, mi_row, mi_col)
        || (((mi_row / mi_size) + (mi_col / mi_size)) & 1) != (round & 1))
        return;
    uint at = mi_row * f.mi_cols + mi_col;
    MvRefSource s;
    s.grid = f.grid;
    s.mvs = f.round_mvs;
    s.prev_grid = f.prev_grid;
    s.prev_mvs = f.prev_mvs;
    s.tables = f.mvref;
    s.mi_rows = f.mi_rows;
    s.mi_cols = f.mi_cols;
    s.use_prev = f.use_prev != 0;
    s.allow_hp = f.allow_hp != 0;
    MvRefs refs = find_mv_refs(s, mi_row, mi_col, f.grid[at] & 0xf, tile_start, tile_end);
    int2 best_mv = int2(0, 0);
    uint best_cost = 0xffffffffu;
    for (uint i = 0; i < CANDIDATES; i++)
    {
        if (!has_candidate(f, i, mi_row, mi_col, tile_start))
            continue;
        int2 v = candidate(f, i, mi_row, mi_col);
        uint cost = choice_cost(f, v, refs, f.choices[at * CHOICE_WORDS + i], mi_row, mi_col,
                                tile_start);
        if (cost < best_cost)
        {
            best_mv = v;
            best_cost = cost;
        }
    }
    for (uint k = t; k < mi_size * mi_size; k += 32)
    {
        uint r = mi_row + k / mi_size;
        uint col = mi_col + k % mi_size;
        if (r < f.mi_rows && col < f.mi_cols)
            f.mvs[r * f.mi_cols + col] = pack_mv(best_mv);
    }
    if (t == 0)
        f.choices[at * CHOICE_WORDS + CHOICE_COST] = best_cost;
    AllMemoryBarrierWithGroupSync();
}

// Whether intra beats the block's inter choice, of cost `inter_cost` (start_block, choose_block),
// and if so its modes, into its first cell (CODE pass): the luma mode by the luma prediction's sum
// of absolute differences plus its rate weighed by sad_per_bit, then the chroma mode. The
// reconstruction's edges are not final yet, so the source's stand in: they have no quantization
// error, which flatters intra, so CODE asks only of blocks whose residual is worth coding
// (libvpx's realtime mode decision tries intra only when the best inter mode does not skip). Ties
// go to inter.
bool decide_intra(InterFrame* f, uint mi_row, uint mi_col, uint mi_size, uint tile_start,
                  uint inter_cost, uint t)
{
    ModeCosts* c = f.costs;
    uint at = mi_row * f.mi_cols + mi_col;
    uint size_code = f.grid[at] & 0xf;
    uint kept = f.grid[at] & 0x7000f;
    Neighbours n = stand_in_neighbours(mi_row, mi_col, tile_start);
    uint2 reference = reference_costs(c, n);
    uint size = mi_size * 8;
    clear_costs(t);
    add_intra_sads(f, source_plane(f, 0), 0, mi_col * 8, mi_row * 8, size, n.has_above, n.has_left,
                   t);
    uint y_mode = DC_PRED;
    uint y_cost = 0xffffffffu;
    [ForceUnroll]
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
    if (y_cost >= inter_cost)
        return false;
    clear_costs(t);
    for (uint plane = 1; plane < 3; plane++)
        add_intra_sads(f, source_plane(f, plane), plane, mi_col * 4, mi_row * 4, size / 2,
                       n.has_above, n.has_left, t);
    uint uv_mode = DC_PRED;
    uint uv_cost = 0xffffffffu;
    [ForceUnroll]
    for (uint m = 0; m < 4; m++)
    {
        uint cost = weigh(f, g_cost[m], c.uv_mode[y_mode][INTRA_MODES[m]]);
        if (cost < uv_cost)
        {
            uv_mode = INTRA_MODES[m];
            uv_cost = cost;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (t == 0)
    {
        f.grid[at] = kept | (y_mode << 8) | (uv_mode << 12);
        f.mvs[at] = 0;
    }
    AllMemoryBarrierWithGroupSync();
    return true;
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

// The block's cell and vector, into every cell it covers inside the frame.
void write_cells(InterFrame* f, uint mi_row, uint mi_col, uint mi_size, uint cell, int2 mv, uint t)
{
    for (uint k = t; k < mi_size * mi_size; k += 32)
    {
        uint r = mi_row + k / mi_size;
        uint c = mi_col + k % mi_size;
        if (r < f.mi_rows && c < f.mi_cols)
        {
            f.grid[r * f.mi_cols + c] = cell;
            f.mvs[r * f.mi_cols + c] = pack_mv(mv);
        }
    }
    AllMemoryBarrierWithGroupSync();
}

// Transform sizes: the largest the block and the transform mode allow, luma in x and chroma in
// y, chroma's fitting the chroma block.
uint2 tx_sizes(InterFrame* f, uint mi_size)
{
    uint size = mi_size * 8;
    uint luma_log2 = min(min(firstbithigh(size), 5u), f.tx_mode + 2);
    return uint2(luma_log2, min(luma_log2, min(firstbithigh(size / 2), 5u)));
}

// Settles the vector of a block the host decided (SETTLE pass) as the decoder derives it, into
// every cell it covers: NEARESTMV's and NEARMV's from the final candidates, NEWMV's given vector
// without its eighth-sample bit where the candidates rule high precision out, ZEROMV's and an intra
// block's zero.
void settle_block(InterFrame* f, uint mi_row, uint mi_col, uint mi_size, uint tile_start,
                  uint tile_end, uint t)
{
    uint at = mi_row * f.mi_cols + mi_col;
    uint cell = f.grid[at];
    uint y_mode = (cell >> 8) & 0xf;
    int2 mv = int2(0, 0);
    if (is_inter(cell))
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
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint k = t; k < mi_size * mi_size; k += 32)
    {
        uint r = mi_row + k / mi_size;
        uint c = mi_col + k % mi_size;
        if (r < f.mi_rows && c < f.mi_cols)
            f.mvs[r * f.mi_cols + c] = pack_mv(mv);
    }
    AllMemoryBarrierWithGroupSync();
}

// Marks the block coded by READY round `round` (0: not coded), in every cell it covers inside the
// frame.
void mark_coded(InterFrame* f, uint mi_row, uint mi_col, uint mi_size, uint round, uint t)
{
    for (uint k = t; k < mi_size * mi_size; k += 32)
    {
        uint r = mi_row + k / mi_size;
        uint c = mi_col + k % mi_size;
        if (r < f.mi_rows && c < f.mi_cols)
            f.choices[(r * f.mi_cols + c) * CHOICE_WORDS + CHOICE_CODED] = round;
    }
    AllMemoryBarrierWithGroupSync();
}

// Whether the block of cell (r, c) was coded before READY round `round`: an inter block by CODE,
// an intra block by an earlier round.
bool coded_before(InterFrame* f, uint r, uint c, uint round)
{
    uint at = r * f.mi_cols + c;
    if (is_inter(f.grid[at]))
        return true;
    uint mark = f.choices[at * CHOICE_WORDS + CHOICE_CODED];
    return mark != 0 && mark < round;
}

// Whether the intra block can be coded in READY round `round`: every neighbour its prediction
// reads, above (the row its width spans), to the left (the column its height spans) and above
// left, coded before the round. Edges past the frame or the tile's left edge are not read.
bool ready(InterFrame* f, uint mi_row, uint mi_col, uint mi_size, uint tile_start, uint round)
{
    bool have_above = mi_row > 0;
    bool have_left = mi_col > tile_start;
    bool coded = true;
    for (uint k = 0; k < mi_size; k++)
    {
        if (have_above && mi_col + k < f.mi_cols && !coded_before(f, mi_row - 1, mi_col + k, round))
            coded = false;
        if (have_left && mi_row + k < f.mi_rows && !coded_before(f, mi_row + k, mi_col - 1, round))
            coded = false;
    }
    if (have_above && have_left && !coded_before(f, mi_row - 1, mi_col - 1, round))
        coded = false;
    return coded;
}

// Codes the block (CODE pass): an inter block's prediction from LAST with its vector (with
// `decide`, the one CHOOSE left); with `decide` the skip choice, and where the residual is worth
// coding, whether intra beats the vector's cost (decide_intra); an inter block's residual in every
// transform block in the residual syntax's order; then its cells. An intra block is only labelled, in every cell it covers: the INTRA pass
// codes it once its neighbours' reconstruction is final.
void code_block(InterFrame* f, uint mi_row, uint mi_col, uint mi_size, uint tile_start,
                bool decide, uint t)
{
    mark_coded(f, mi_row, mi_col, mi_size, 0, t);
    uint at = mi_row * f.mi_cols + mi_col;
    uint cell = f.grid[at];
    if (!is_inter(cell))
    {
        write_cells(f, mi_row, mi_col, mi_size, cell, int2(0, 0), t);
        return;
    }
    bool skip = (cell & 0x10) != 0;
    uint y_mode = (cell >> 8) & 0xf;
    int2 mv = unpack_mv(f.mvs[at]);
    predict_inter(f, mi_row, mi_col, mi_size, mv, t);

    uint2 tx = tx_sizes(f, mi_size);
    if (decide)
    {
        skip = !worth_coding(f, mi_row, mi_col, mi_size, tx.x, tx.y,
                             skip_context_known(f, mi_row, mi_col, tile_start), t);
        if (!skip
            && decide_intra(f, mi_row, mi_col, mi_size, tile_start,
                            f.choices[at * CHOICE_WORDS + CHOICE_COST], t))
        {
            clear_block(f, mi_row, mi_col, mi_size, t);
            write_cells(f, mi_row, mi_col, mi_size, f.grid[at], int2(0, 0), t);
            return;
        }
    }

    bool nonzero = false;
    for (uint plane = 0; plane < 3 && !skip; plane++)
    {
        uint shift = plane == 0 ? 0 : 1;
        uint tx_log2 = plane == 0 ? tx.x : tx.y;
        uint step = 1u << tx_log2;
        uint extent = (mi_size * 8) >> shift;
        uint base_x = (mi_col * 8) >> shift;
        uint base_y = (mi_row * 8) >> shift;
        uint stride = plane == 0 ? f.stride_y : f.stride_y / 2;
        uint* recon = recon_plane(f, plane);
        for (uint ty = 0; ty < extent; ty += step)
        {
            for (uint tx_x = 0; tx_x < extent; tx_x += step)
            {
                uint x = base_x + tx_x;
                uint y = base_y + ty;
                if (x >= (f.mi_cols * 8) >> shift || y >= (f.mi_rows * 8) >> shift)
                    continue;
                load_prediction(recon, stride, x, y, step, t);
                bool any = code_residual(source_plane(f, plane), recon, levels_plane(f, plane),
                                         nonzero_plane(f, plane), f.scans, stride,
                                         plane == 0 ? f.quant_y : f.quant_uv, x, y, tx_log2,
                                         DCT_DCT, t);
                nonzero = nonzero || any;
            }
        }
    }
    // A skipped inter block keeps its prediction.
    write_cells(f, mi_row, mi_col, mi_size, (cell & 0x7000f) | (nonzero ? 0 : 0x10) | (y_mode << 8),
                mv, t);
}

// Codes the intra block (INTRA pass): with `decide` its modes first, by the luma and then the
// chroma prediction's sum of absolute differences from the final reconstruction's edges plus the
// mode's rate (CODE weighed intra against the source's edges only to choose it over inter); then
// each transform block predicted from the final reconstruction's edges and coded, in the residual
// syntax's order; then its cells. A block the host marks skipped keeps its prediction.
void intra_block(InterFrame* f, uint mi_row, uint mi_col, uint mi_size, uint tile_start,
                 bool decide, uint t)
{
    uint at = mi_row * f.mi_cols + mi_col;
    uint cell = f.grid[at];
    bool skip = (cell & 0x10) != 0;
    uint y_mode = (cell >> 8) & 0xf;
    uint uv_mode = (cell >> 12) & 0xf;
    uint2 tx = tx_sizes(f, mi_size);
    bool have_above = mi_row > 0;
    bool have_left = mi_col > tile_start;
    if (decide)
    {
        ModeCosts* c = f.costs;
        uint size = mi_size * 8;
        clear_costs(t);
        add_intra_sads(f, recon_plane(f, 0), 0, mi_col * 8, mi_row * 8, size, have_above,
                       have_left, t);
        uint best = 0xffffffffu;
        [ForceUnroll]
        for (uint m = 0; m < 4; m++)
        {
            uint cost = weigh(f, g_cost[m], c.y_mode[SIZE_GROUP[cell & 0xf]][INTRA_MODES[m]]);
            if (cost < best)
            {
                y_mode = INTRA_MODES[m];
                best = cost;
            }
        }
        clear_costs(t);
        for (uint plane = 1; plane < 3; plane++)
            add_intra_sads(f, recon_plane(f, plane), plane, mi_col * 4, mi_row * 4, size / 2,
                           have_above, have_left, t);
        best = 0xffffffffu;
        [ForceUnroll]
        for (uint m = 0; m < 4; m++)
        {
            uint cost = weigh(f, g_cost[m], c.uv_mode[y_mode][INTRA_MODES[m]]);
            if (cost < best)
            {
                uv_mode = INTRA_MODES[m];
                best = cost;
            }
        }
    }
    bool nonzero = false;
    for (uint plane = 0; plane < 3; plane++)
    {
        uint shift = plane == 0 ? 0 : 1;
        uint tx_log2 = plane == 0 ? tx.x : tx.y;
        uint step = 1u << tx_log2;
        uint extent = (mi_size * 8) >> shift;
        uint base_x = (mi_col * 8) >> shift;
        uint base_y = (mi_row * 8) >> shift;
        uint limit_x = (f.mi_cols * 8) >> shift;
        uint limit_y = (f.mi_rows * 8) >> shift;
        uint stride = plane == 0 ? f.stride_y : f.stride_y / 2;
        uint* recon = recon_plane(f, plane);
        uint mode = plane == 0 ? y_mode : uv_mode;
        for (uint ty = 0; ty < extent; ty += step)
        {
            for (uint tx_x = 0; tx_x < extent; tx_x += step)
            {
                uint x = base_x + tx_x;
                uint y = base_y + ty;
                if (x >= limit_x || y >= limit_y)
                    continue;
                bool above = have_above || ty > 0;
                bool left = have_left || tx_x > 0;
                load_edges(recon, stride, x, y, step, above, left, limit_x - 1, limit_y - 1, t);
                predict_intra(mode, step, dc_value(step, above, left), t);
                if (skip)
                {
                    store_prediction(recon, stride, x, y, step, t);
                    continue;
                }
                bool any = code_residual(source_plane(f, plane), recon, levels_plane(f, plane),
                                         nonzero_plane(f, plane), f.scans, stride,
                                         plane == 0 ? f.quant_y : f.quant_uv, x, y, tx_log2,
                                         tx_type_of(plane, tx_log2, mode), t);
                nonzero = nonzero || any;
            }
        }
    }
    write_cells(f, mi_row, mi_col, mi_size,
                (cell & 0x7000f) | (nonzero ? 0 : 0x10) | (y_mode << 8) | (uv_mode << 12),
                int2(0, 0), t);
}

// Relabels a decided inter block (RELABEL pass) with the cheapest mode that predicts with its
// vector (cheapest_mode): the same prediction, for fewer bits. Candidates read the neighbours'
// vectors and whether they are inter, never their modes, so blocks relabel side by side.
void relabel_block(InterFrame* f, uint mi_row, uint mi_col, uint mi_size, uint tile_start,
                   uint tile_end, uint t)
{
    uint at = mi_row * f.mi_cols + mi_col;
    uint cell = f.grid[at];
    if (!is_inter(cell))
        return;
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
    uint mode = cheapest_mode(unpack_mv(f.mvs[at]), refs);
    if (mode == ((cell >> 8) & 0xf))
        return;
    for (uint k = t; k < mi_size * mi_size; k += 32)
    {
        uint r = mi_row + k / mi_size;
        uint c = mi_col + k % mi_size;
        if (r < f.mi_rows && c < f.mi_cols)
            f.grid[r * f.mi_cols + c] = (cell & ~0xf00u) | (mode << 8);
    }
}

// Whether the superblock holds an intra block READY has not coded (READY and INTRA passes), the
// same answer in every thread.
bool has_intra(InterFrame* f, uint sb_row, uint sb_col, uint t)
{
    uint found = 0;
    for (uint k = t; k < 64; k += 32)
    {
        uint r = sb_row * 8 + k / 8;
        uint c = sb_col * 8 + k % 8;
        uint at = r * f.mi_cols + c;
        if (r < f.mi_rows && c < f.mi_cols && !is_inter(f.grid[at])
            && f.choices[at * CHOICE_WORDS + CHOICE_CODED] == 0)
            found = 1;
    }
    return group_sum(found, t) != 0;
}

// The pass PASS for the workgroup `group`, of 32 threads (kernels/inter_sb_<pass>.slang).
void run<let PASS : uint>(uint3 group, uint3 local, InterParams p)
{
    // Read through the pointer at every use (see tile_entropy).
    InterFrame* f = p.frame;
    uint t = local.x;
    uint sb_row;
    uint sb_col;
    if (PASS == PASS_SETTLE || PASS == PASS_INTRA)
    {
        uint first_row = p.diagonal >= f.sb_cols ? p.diagonal - (f.sb_cols - 1) : 0;
        sb_row = first_row + group.x;
        sb_col = p.diagonal - sb_row;
    }
    else
    {
        sb_row = group.x / f.sb_cols;
        sb_col = group.x % f.sb_cols;
    }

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

    // A static superblock's blocks, into its cells, with zero vectors, before any neighbour reads
    // them as candidates: they skip, predicting from LAST, and have no vector to choose or relabel
    // nor intra block to code.
    bool fixed = f.use_statics != 0 && (f.statics[sb_row * f.sb_cols + sb_col] & 1) != 0;
    if (fixed)
    {
        if (PASS != PASS_SETTLE && PASS != PASS_CANDIDATES && PASS != PASS_CODE)
            return;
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
        if (PASS != PASS_CODE)
            return;
    }
    if ((PASS == PASS_READY || PASS == PASS_INTRA) && !has_intra(f, sb_row, sb_col, t))
        return;
    bool decide = f.decide != 0 && !fixed;
    if (PASS == PASS_CANDIDATES && decide)
        area_vectors(f, sb_row, sb_col, t);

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
        uint cell = f.grid[mi_row * f.mi_cols + mi_col];
        uint mi_size = square_mi(cell & 0xf);
        if (mi_row % mi_size != 0 || mi_col % mi_size != 0)
            continue;
        if (PASS == PASS_SETTLE)
            settle_block(f, mi_row, mi_col, mi_size, tile_start, tile_end, t);
        else if (PASS == PASS_CODE)
            code_block(f, mi_row, mi_col, mi_size, tile_start, decide, t);
        else if (PASS == PASS_READY || PASS == PASS_INTRA)
        {
            uint at = mi_row * f.mi_cols + mi_col;
            if (is_inter(cell) || f.choices[at * CHOICE_WORDS + CHOICE_CODED] != 0)
                continue;
            if (PASS == PASS_READY)
            {
                if (!ready(f, mi_row, mi_col, mi_size, tile_start, p.diagonal))
                    continue;
                intra_block(f, mi_row, mi_col, mi_size, tile_start, decide, t);
                mark_coded(f, mi_row, mi_col, mi_size, p.diagonal, t);
            }
            else
                intra_block(f, mi_row, mi_col, mi_size, tile_start, decide, t);
        }
        else if (!decide)
            continue;
        else if (PASS == PASS_CANDIDATES)
            start_block(f, mi_row, mi_col, mi_size, tile_start, t);
        else if (PASS == PASS_CHOOSE)
            choose_block(f, mi_row, mi_col, mi_size, tile_start, tile_end, p.diagonal, t);
        else
            relabel_block(f, mi_row, mi_col, mi_size, tile_start, tile_end, t);
    }
}
