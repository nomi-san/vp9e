// Inter frame coding in passes, each a kernel of its own (kernels/inter_sb_<pass>.slang), which
// takes only the registers and groupshared memory its pass needs; all but PREPARE and INTRA code
// one superblock per workgroup (`run<PASS>`):
// - SETTLE, for the host's decisions: each block's vector as the decoder derives it, one
//   anti-diagonal of superblocks per dispatch, as motion vector candidates lie above and to the
//   left;
// - CANDIDATES, with `decide`, every superblock in one dispatch: each block's candidate vectors
//   weighed, and its vector started at zero; it and PARTITION (partition_superblock), which only
//   weigh vectors, take lib/sizes_decide's small arrays;
// - CHOOSE, with `decide`, every superblock in one dispatch per round: half of the blocks choose
//   their vector, each round reading the round before's vectors from a copy;
// - CODE, every superblock in one dispatch: every inter block's prediction and residual, with
//   `decide` its skip flag and whether intra beats it; intra blocks only labelled; on frames that
//   decide their blocks under TX_MODE_SELECT, whose residuals take 4x4 and 8x8 transforms, a
//   kernel of its own with lib/sizes8's smaller arrays (inter_sb_code8x8), several times as many
//   at once;
// - ROUGH and SHAPE, on frames with `shape_intra`: the squares of the intra blocks, which CODE
//   lists there, weighed side by side as 32x32, 16x16 and 8x8 blocks in several transforms, and
//   the blocks' cells rewritten with what costs least (lib/shape);
// - PREPARE, a workgroup per superblock: each intra block's intra neighbours above, to the left
//   and above left, whose final reconstruction its prediction reads, counted, and the blocks
//   with none queued;
// - INTRA, a few hundred workgroups in one dispatch (intra_dataflow): each intra block coded once
//   its neighbours are, the workgroups taking the blocks from the queue in the order they became
//   ready and, a block done, counting down the blocks that read it and queueing those that reach
//   zero;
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
// estimated rate times rdmult, but for a correction of the block's average colour (code_tint);
// and, where the residual is worth coding, intra DC, V, H or TM instead if one costs less
// (decide_intra), as libvpx's realtime mode decision does (vp9_pickmode.c). Its bit costs come
// from the frame's probabilities. INTRA then chooses an intra block's modes again, by its final
// neighbours, but where SHAPE has chosen them.
//
// With `use_statics` set, a static superblock's blocks are the largest squares the frame's edges
// allow, as the host's partitions make them, each with the host's static cell: they skip,
// predicting from LAST with the zero vector, and are never decided.
//
// Mode-info cells are intra_sb's, the luma mode numbered as lib/mvref describes, and under
// TX_MODE_SELECT the luma transform size in bits 5-6. The kernel writes back every cell a block
// covers, with its skip flag and transform size, and its vector, zero for intra blocks.

import depth;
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

// The parameters of a refreshed superblock's quantizer (D137): the first words of the pick's
// second Picked.
struct RefreshRow
{
    Quantizer quant_y;
    Quantizer quant_uv;
    uint sad_per_bit;
    uint rdmult;
};

struct InterFrame
{
    // The source, the reconstruction and LAST's picture, one plane each (lib/depth).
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
    // per cell (start_block, choose_block; then list_intra).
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
    // With `use_statics`: one word per superblock in raster order, bit 0 set where it is static,
    // bit 2 where the frame refreshes it at the refresh row's quantizer (D137).
    uint* statics;
    // The scans (lib/tx_block's inverse_scan_at).
    uint* scans;
    // The intra blocks' order (PREPARE, INTRA): per cell, at an intra block's first, its intra
    // neighbours not yet coded; the blocks in the order they became ready, INTRA_EMPTY until
    // queued; and the INTRA_ counters, zero at the start. The last two list CODE's squares first.
    uint* intra_waits;
    uint* intra_queue;
    uint* intra_counters;
    // Samples per luma row, a multiple of 64; chroma rows have half as many.
    uint stride_y;
    uint mi_rows;
    uint mi_cols;
    uint sb_cols;
    uint tile_cols_log2;
    // ONLY_4X4 0 to ALLOW_32X32 3, or TX_MODE_SELECT 4: each block's luma transform size in its
    // cell's bits 5-6, 4x4 (0) to 32x32 (3).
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
    // With `decide`, where the PARTITION pass runs: the bits it takes a merge into a 32x32 block
    // and into a 64x64 block to save.
    uint merge32;
    uint merge64;
    Quantizer quant_y;
    Quantizer quant_uv;
    // The refreshed superblocks' quantizers, sad per bit and rdmult, or 0 where none is refreshed.
    RefreshRow* refresh;
    // With `decide` under TX_MODE_SELECT, whether CODE lists the intra blocks for ROUGH and SHAPE,
    // which choose their sizes, transforms and modes; the host's decisions are then 16x16 blocks,
    // 8x8 where the frame's edge would cut them.
    uint shape_intra;
    uint pad;
};

struct InterParams
{
    InterFrame* frame;
    // For SETTLE, the anti-diagonal of superblocks this dispatch codes: row + column; for
    // CHOOSE, the round from 0.
    uint diagonal;
    uint pad;
};

static const uint PASS_SETTLE = 0;
static const uint PASS_CODE = 1;
static const uint PASS_RELABEL = 3;
static const uint PASS_CANDIDATES = 4;
static const uint PASS_CHOOSE = 5;

// The intra blocks' counters (InterFrame::intra_counters): the queue's slots taken by INTRA's
// workgroups and filled, the status (nonzero if a wait ran out, 1, a block was queued twice, 2,
// the queue held a cell past the grid, 4, or a block was counted down past zero, 8: never,
// unless something is broken; the frame is then replaced, kernels/replace_frame.slang), and the
// intra blocks PREPARE counted. Before PREPARE, on frames with `shape_intra`, the queue is CODE's
// list of squares: the slots taken by ROUGH and by SHAPE, and the squares listed.
static const uint INTRA_TAKEN = 0;
static const uint INTRA_FILLED = 1;
static const uint INTRA_STATUS = 2;
static const uint INTRA_TOTAL = 3;
static const uint INTRA_EMPTY = 0xffffffffu;
// The most times a workgroup polls a queue slot before it gives up: no wait measured on NVIDIA,
// AMD or Intel GPUs came near it, while a wait that hangs still ends well before the operating
// system's 2 s watchdog.
static const uint INTRA_POLLS = 1u << 16;
// The refresh segment (D137), vp9e's statics::REFRESH_SEGMENT: the blocks of a superblock the
// frame refreshes, at the refresh row's quantizer.
static const uint REFRESH_SEGMENT = 2;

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
    return clamp((sum + 64) >> 7, 0, LARGEST);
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
// from those rows. transform's g_block, free while a block is predicted, holds the rows, which
// each kernel's size module (lib/sizes32, lib/sizes8, lib/sizes_decide) sizes for its TILE_WIDTH.
extern static const uint TILE_WIDTH;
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
        // Each thread makes a word of samples.
        if (src.whole)
        {
            uint words = size / WORD_SAMPLES;
            for (uint k = t; k < size * words; k += 32)
            {
                uint r = k / words;
                uint c = (k % words) * WORD_SAMPLES;
                uint packed = 0;
                for (uint i = 0; i < WORD_SAMPLES; i++)
                    packed |= uint(whole_sample(f, src, c + i, r)) << (i * SAMPLE_BITS);
                recon[(y + r) * (stride / WORD_SAMPLES) + (x + c) / WORD_SAMPLES] = packed;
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
                uint words = width / WORD_SAMPLES;
                for (uint k = t; k < height * words; k += 32)
                {
                    uint r = k / words;
                    uint c = (k % words) * WORD_SAMPLES;
                    uint packed = 0;
                    for (uint i = 0; i < WORD_SAMPLES; i++)
                        packed |= uint(vertical_pass(f, src, c + i, r, width)) << (i * SAMPLE_BITS);
                    recon[(y + ty + r) * (stride / WORD_SAMPLES) + (x + tx + c) / WORD_SAMPLES] =
                        packed;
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
        uint words = size / WORD_SAMPLES;
        for (uint k = t; k < size * words; k += 32)
            recon[(y + k / words) * (stride / WORD_SAMPLES)
                  + (x + (k % words) * WORD_SAMPLES) / WORD_SAMPLES] = 0;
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

// The costs of the reference, intra in x and LAST in y, with the contexts lib/entropy codes them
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
        // A thread's samples eight at a time, their loads all first (as quarter_sads); the block's
        // side is a power of two. Past the block's last sample a thread loads that one again and
        // sums nothing of it. This costs CANDIDATES 9 to 13% on the RTX 5060 under CUDA and saves
        // PARTITION's 32x32 sums more on the RX 9060 XT (D219).
        uint n = size * size;
        uint shift = firstbitlow(size);
        for (uint k0 = t; k0 < n; k0 += 32 * 8)
        {
            int s[8];
            int l[8];
            [ForceUnroll]
            for (uint j = 0; j < 8; j++)
            {
                uint k = min(k0 + 32 * j, n - 1);
                uint r = k >> shift;
                uint c = k & (size - 1);
                s[j] = sample(f.source_y, f.stride_y, mi_col * 8 + c, mi_row * 8 + r);
                l[j] = whole_sample(f, src, c, r);
            }
            [ForceUnroll]
            for (uint j = 0; j < 8; j++)
            {
                if (k0 + 32 * j < n)
                    sad += uint(abs(s[j] - l[j]));
            }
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

static groupshared uint g_quarters[4];

// The luma sums of absolute differences of the four 16x16 quarters, in raster order, of the 32x32
// block at (mi_row, mi_col) predicted from LAST with the whole-sample vector `mv` as one block, as
// inter_sad predicts it: LAST's samples, its edges repeated (whole_sample). The prediction's clamp
// keeps a whole-sample luma vector whole, as every bound it clamps to is a whole sample. A
// thread's samples lie in one column of the block, so in two of the quarters.
uint4 quarter_sads(InterFrame* f, uint mi_row, uint mi_col, int2 mv, uint t)
{
    InterSource src = inter_source(f, 0, mi_row, mi_col, 4, mv);
    // Sixteen rows at a time, their loads all first, so that they wait together rather than each
    // for the one before: on the RX 9060 XT a loop that waits on every load runs at a fraction of
    // the RTX 5060's speed (D208, D219).
    uint halves[2];
    [ForceUnroll]
    for (uint half = 0; half < 2; half++)
    {
        int s[16];
        int l[16];
        [ForceUnroll]
        for (uint j = 0; j < 16; j++)
        {
            uint r = half * 16 + j;
            s[j] = sample(f.source_y, f.stride_y, mi_col * 8 + t, mi_row * 8 + r);
            l[j] = whole_sample(f, src, t, r);
        }
        halves[half] = 0;
        [ForceUnroll]
        for (uint j = 0; j < 16; j++)
            halves[half] += uint(abs(s[j] - l[j]));
    }
    uint upper = halves[0];
    uint lower = halves[1];
    if (t < 4)
        g_quarters[t] = 0;
    GroupMemoryBarrierWithGroupSync();
    InterlockedAdd(g_quarters[t / 16], upper);
    InterlockedAdd(g_quarters[2 + t / 16], lower);
    GroupMemoryBarrierWithGroupSync();
    uint4 sums = uint4(g_quarters[0], g_quarters[1], g_quarters[2], g_quarters[3]);
    GroupMemoryBarrierWithGroupSync();
    return sums;
}

// Adds to g_cost[m] the sum of absolute differences between the source square at (x, y) of a
// plane and its prediction by INTRA_MODES[m] from the edges of `edges`, the source's or the
// reconstruction's, for each m. SHARED edges are read coherently: other workgroups of the same
// dispatch wrote them.
void add_intra_sads<let SHARED : bool>(InterFrame* f, uint* edges, uint plane, uint x, uint y,
                                       uint size, bool have_above, bool have_left, uint t)
{
    uint s = plane > 0 ? 1 : 0;
    uint stride = f.stride_y >> s;
    uint max_x = ((f.mi_cols * 8) >> s) - 1;
    uint max_y = ((f.mi_rows * 8) >> s) - 1;
    if (SHARED)
        load_shared_edges(edges, stride, x, y, size, have_above, have_left, max_x, max_y, t);
    else
        load_edges(edges, stride, x, y, size, have_above, have_left, max_x, max_y, t);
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

// Whether the block at 8x8 cell (mi_row, mi_col) is in a superblock the frame refreshes (D137):
// coded in the refresh segment, at the refresh row's quantizer, sad per bit and rdmult.
bool refreshed(InterFrame* f, uint mi_row, uint mi_col)
{
    return f.use_statics != 0 && (f.statics[(mi_row / 8) * f.sb_cols + mi_col / 8] & 4) != 0;
}

// The quantizer of `plane` for the block at 8x8 cell (mi_row, mi_col).
Quantizer quant_at(InterFrame* f, uint plane, uint mi_row, uint mi_col)
{
    if (refreshed(f, mi_row, mi_col))
        return plane == 0 ? f.refresh.quant_y : f.refresh.quant_uv;
    return plane == 0 ? f.quant_y : f.quant_uv;
}

// The sad_per_bit of the block at 8x8 cell (mi_row, mi_col).
uint sad_per_bit_at(InterFrame* f, uint mi_row, uint mi_col)
{
    return refreshed(f, mi_row, mi_col) ? f.refresh.sad_per_bit : f.sad_per_bit;
}

// `cost` plus `rate` weighed by `per_bit`, a block's sad_per_bit.
uint weighed(uint cost, uint rate, uint per_bit)
{
    return cost + ((rate * per_bit + 256) >> 9);
}

// `cost` plus `rate` weighed by the sad_per_bit of the block at 8x8 cell (mi_row, mi_col).
uint weigh(InterFrame* f, uint cost, uint rate, uint mi_row, uint mi_col)
{
    return weighed(cost, rate, sad_per_bit_at(f, mi_row, mi_col));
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

// The rounding of an inter block's AC levels at coarse quantizers, in 128ths of the step
// (vp9e_core::quant::INTER_AC_ROUND and INTER_ROUND_STEPS): libvpx's 42 up to the AC step of
// quantizer index 40 at 8 bits, INTER_AC_ROUND, a wider dead zone, from that of index 100, falling
// linearly between; at 10 bits, those steps on its samples' scale.
static const int INTER_AC_ROUND = 14;
static const int INTER_ROUND_FINE = 47 << DEPTH_SHIFT;
static const int INTER_ROUND_COARSE = 112 << DEPTH_SHIFT;

// The quantizer of `plane` of an inter block at 8x8 cell (mi_row, mi_col) whose luma transforms are
// of size `luma_log2`, as vp9e_core::quant::inter_quantizer gives it: AC rounds down further with
// the step, but where they are 4x4, as blocks of few colours take them, and in a superblock whose
// source is unchanged, whose refinement codes small corrections.
Quantizer inter_quant(InterFrame* f, uint plane, uint mi_row, uint mi_col, uint luma_log2)
{
    Quantizer q = quant_at(f, plane, mi_row, mi_col);
    int step = q.dequant[1];
    if (luma_log2 > 2 && step > INTER_ROUND_FINE && !source_unchanged(f, mi_row, mi_col))
    {
        int factor = step >= INTER_ROUND_COARSE
                         ? INTER_AC_ROUND
                         : 42 - (42 - INTER_AC_ROUND) * (step - INTER_ROUND_FINE)
                                    / (INTER_ROUND_COARSE - INTER_ROUND_FINE);
        q.round[1] = (factor * step) >> 7;
    }
    return q;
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
// area's two vectors (candidates 5 and 6, packed; 0 where there is none).
static const uint CHOICE_WORDS = 10;
static const uint CHOICE_COST = 7;
static const uint CHOICE_AREA = 8;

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

// The block's candidate `i`; for one it lacks (has_candidate), a vector read from inside the frame
// that it must not take.
int2 candidate(InterFrame* f, uint i, uint mi_row, uint mi_col)
{
    if (i == 1)
        return searched_at(f, max(mi_row, 1u) - 1, mi_col);
    if (i == 2)
        return searched_at(f, mi_row, max(mi_col, 1u) - 1);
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

// What the costs of a block's inter choices share (choice_cost): the inter mode context of
// neighbours that predict with their nearest candidate, the references' costs of neighbours that
// all predict from LAST, and the block's sad_per_bit.
struct ChoiceTerms
{
    uint context;
    uint reference;
    uint per_bit;
};

ChoiceTerms choice_terms(InterFrame* f, uint mi_row, uint mi_col, uint tile_start)
{
    ChoiceTerms terms;
    terms.context = f.mvref.counter_to_context[f.mvref.mode_2_counter[NEARESTMV] * 2];
    terms.reference = reference_costs(f.costs, stand_in_neighbours(mi_row, mi_col, tile_start)).y;
    terms.per_bit = sad_per_bit_at(f, mi_row, mi_col);
    return terms;
}

// The cost of an inter choice of `mv`: the rate of the cheapest mode for it given the block's
// candidates `refs` (cheapest_mode) and the block's `terms`, weighed by sad_per_bit, plus `sad`.
uint choice_cost(InterFrame* f, ChoiceTerms terms, int2 mv, MvRefs refs, uint sad)
{
    ModeCosts* c = f.costs;
    uint mode = cheapest_mode(mv, refs);
    uint rate = terms.reference + c.inter_mode[terms.context][mode - NEARESTMV];
    if (mode == NEWMV)
        rate += mv_cost(c, mv - refs.nearest, false);
    return weighed(sad, rate, terms.per_bit);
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
    // The block's size and segment id stay, but in a refreshed superblock, whose blocks take the
    // refresh segment (D137).
    uint kept = f.grid[at] & 0x7000f;
    if (refreshed(f, mi_row, mi_col))
        kept = (kept & 0xfu) | (REFRESH_SEGMENT << 16);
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
    uint start = choice_cost(f, choice_terms(f, mi_row, mi_col, tile_start), int2(0, 0), zero,
                             sads[0]);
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
// round before's vectors and their own choices, and write only their own cells, so they choose
// side by side, each on a thread of its own. A block takes a neighbour's vector where its
// prediction is as good: its own neighbours are offered it the next round. Ties go to the earlier
// candidate.
void choose_block(InterFrame* f, uint mi_row, uint mi_col, uint mi_size, uint tile_start,
                  uint tile_end, uint round)
{
    if (source_unchanged(f, mi_row, mi_col)
        || (((mi_row / mi_size) + (mi_col / mi_size)) & 1) != (round & 1))
        return;
    uint at = mi_row * f.mi_cols + mi_col;
    // The candidates, their sums and what their costs share are read first, then the candidates are
    // costed side by side: a thread's reads otherwise wait each on the one before (D225). A
    // candidate the block lacks is costed but not taken.
    ChoiceTerms terms = choice_terms(f, mi_row, mi_col, tile_start);
    bool has[CANDIDATES];
    int2 vectors[CANDIDATES];
    uint sads[CANDIDATES];
    [ForceUnroll]
    for (uint i = 0; i < CANDIDATES; i++)
    {
        has[i] = has_candidate(f, i, mi_row, mi_col, tile_start);
        vectors[i] = candidate(f, i, mi_row, mi_col);
        sads[i] = f.choices[at * CHOICE_WORDS + i];
    }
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
    [ForceUnroll]
    for (uint i = 0; i < CANDIDATES; i++)
    {
        uint cost = choice_cost(f, terms, vectors[i], refs, sads[i]);
        if (has[i] && cost < best_cost)
        {
            best_mv = vectors[i];
            best_cost = cost;
        }
    }
    for (uint k = 0; k < mi_size * mi_size; k++)
    {
        uint r = mi_row + k / mi_size;
        uint col = mi_col + k % mi_size;
        if (r < f.mi_rows && col < f.mi_cols)
            f.mvs[r * f.mi_cols + col] = pack_mv(best_mv);
    }
    f.choices[at * CHOICE_WORDS + CHOICE_COST] = best_cost;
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
    add_intra_sads<false>(f, source_plane(f, 0), 0, mi_col * 8, mi_row * 8, size, n.has_above,
                          n.has_left, t);
    uint y_mode = DC_PRED;
    uint y_cost = 0xffffffffu;
    [ForceUnroll]
    for (uint m = 0; m < 4; m++)
    {
        uint rate = reference.x + c.y_mode[SIZE_GROUP[size_code]][INTRA_MODES[m]];
        uint cost = weigh(f, g_cost[m], rate, mi_row, mi_col);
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
        add_intra_sads<false>(f, source_plane(f, plane), plane, mi_col * 4, mi_row * 4, size / 2,
                              n.has_above, n.has_left, t);
    uint uv_mode = DC_PRED;
    uint uv_cost = 0xffffffffu;
    [ForceUnroll]
    for (uint m = 0; m < 4; m++)
    {
        uint cost = weigh(f, g_cost[m], c.uv_mode[y_mode][INTRA_MODES[m]], mi_row, mi_col);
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

// What worth_coding finds of a block's residual.
struct Worth
{
    // Whether it is worth coding.
    bool coding;
    // Eight times its sum over the block in U and in V.
    int2 tint;
};

// Whether the residual of the inter block whose prediction is in the reconstruction, over every
// plane, is worth coding: libvpx's RDCOST of coding it against that of skipping it, each with the
// skip flag's cost.
Worth worth_coding(InterFrame* f, uint mi_row, uint mi_col, uint mi_size, uint luma_log2,
                   uint chroma_log2, uint skip_ctx, uint t)
{
    int64_t error = 0;
    int64_t rate = 0;
    Worth worth;
    worth.tint = int2(0, 0);
    for (uint plane = 0; plane < 3; plane++)
    {
        uint shift = plane == 0 ? 0 : 1;
        uint tx_log2 = plane == 0 ? luma_log2 : chroma_log2;
        uint extent = (mi_size * 8) >> shift;
        uint stride = f.stride_y >> shift;
        uint limit_x = (f.mi_cols * 8) >> shift;
        uint limit_y = (f.mi_rows * 8) >> shift;
        // 4x4 transforms four at a time, an 8x8 square, where the block's plane spans one.
        bool quad = tx_log2 == 2 && extent >= 8;
        uint step = quad ? 8 : 1u << tx_log2;
        for (uint ty = 0; ty < extent; ty += step)
        {
            for (uint tx = 0; tx < extent; tx += step)
            {
                uint x = ((mi_col * 8) >> shift) + tx;
                uint y = ((mi_row * 8) >> shift) + ty;
                if (x >= limit_x || y >= limit_y)
                    continue;
                Quantizer q = inter_quant(f, plane, mi_row, mi_col, luma_log2);
                Gain g;
                if (quad)
                {
                    uint3 slot = quad_slot(x, y, limit_x, limit_y, t);
                    load_prediction_batch(recon_plane(f, plane), stride, slot.x, slot.y,
                                          slot.z != 0, t);
                    g = residual_gain_batch(source_plane(f, plane), stride, q, slot.x, slot.y,
                                            slot.z != 0, t);
                }
                else
                {
                    load_prediction(recon_plane(f, plane), stride, x, y, step, t);
                    g = residual_gain(source_plane(f, plane), stride, q, x, y, tx_log2, DCT_DCT, t);
                }
                error += g.error;
                rate += g.rate;
                if (plane == 1)
                    worth.tint.x += g.sum;
                if (plane == 2)
                    worth.tint.y += g.sum;
            }
        }
    }
    int64_t rdmult = refreshed(f, mi_row, mi_col) ? f.refresh.rdmult : f.rdmult;
    int64_t coded = ((rate + f.costs.skip[skip_ctx][0]) * rdmult + 256) >> 9;
    int64_t skipped = (int64_t(f.costs.skip[skip_ctx][1]) * rdmult + 256) >> 9;
    worth.coding = rate != 0 && coded - skipped < (error << 7);
    return worth;
}

// Corrects the average colour of a block whose residual is not worth coding: a tint over a whole
// block lies below the quantizer in every small transform, and stays from frame to frame. The
// block takes its largest transform, with the DC level of one or both chroma planes, as `tint`
// (Worth) gives it, and no other: for blocks of 32x32 and 64x64 under TX_MODE_SELECT, whose chroma
// is one transform of 16x16 or 32x32. A level is coded where what it adds to every sample, a whole
// number and at fine quantizers often none, brings the average nearer: with a chroma sample's
// squared error counted four times, for the four pixels it colours, that is worth the level's bits
// by worth_coding's measure, but for the smallest gains. Returns whether there is such a level.
bool code_tint(InterFrame* f, uint mi_row, uint mi_col, uint chroma_log2, int2 tint, uint t)
{
    Quantizer q = quant_at(f, 1, mi_row, mi_col);
    bool is32 = chroma_log2 == 5;
    bool any = false;
    [ForceUnroll]
    for (uint plane = 1; plane < 3; plane++)
    {
        // The DC coefficient, 128 times the average.
        int dc = (plane == 1 ? tint.x : tint.y) / (is32 ? 64 : 16);
        int level = quantize(dc, is32, q, 0);
        int added = dc_residual(dequantize(level, is32, q, 0));
        if (added != 0 && abs(dc) > 64 * abs(added))
        {
            code_dc(recon_plane(f, plane), levels_plane(f, plane), nonzero_plane(f, plane),
                    f.stride_y / 2, mi_col * 4, mi_row * 4, chroma_log2, level, added, t);
            any = true;
        }
    }
    return any;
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
// y, chroma's fitting the chroma block. Under TX_MODE_SELECT, the size a block that skips takes.
uint2 tx_sizes(InterFrame* f, uint mi_size)
{
    uint size = mi_size * 8;
    uint luma_log2 = min(min(firstbithigh(size), 5u), f.tx_mode + 2);
    return uint2(luma_log2, min(luma_log2, min(firstbithigh(size / 2), 5u)));
}

// The transform mode whose blocks each code their size (lib/entropy).
static const uint TX_MODE_SELECT = 4;

// The most distinct luma values, by their eight high bits, the source of an 8x8 cell holds where it
// is screen-like: text and interface drawn on flat backgrounds, which code better in 4x4
// transforms, where natural images and video hold many more.
static const uint SCREEN_VALUES = 8;

static groupshared uint g_values[8 * 8];
static groupshared uint g_screen;

// Whether most of the block's 8x8 cells inside the frame are screen-like: their source's luma
// holds at most SCREEN_VALUES distinct values. Eight cells at a time, each a 256-bit set of the
// values it holds.
bool screen_like(InterFrame* f, uint mi_row, uint mi_col, uint mi_size, uint t)
{
    uint cols = min(mi_size, f.mi_cols - mi_col);
    uint cells = min(mi_size, f.mi_rows - mi_row) * cols;
    if (t == 0)
        g_screen = 0;
    for (uint first = 0; first < cells; first += 8)
    {
        for (uint k = t; k < 64; k += 32)
            g_values[k] = 0;
        GroupMemoryBarrierWithGroupSync();
        for (uint k = t; k < 8 * 64; k += 32)
        {
            uint i = first + k / 64;
            if (i < cells)
            {
                uint x = (mi_col + i % cols) * 8 + k % 8;
                uint y = (mi_row + i / cols) * 8 + (k / 8) % 8;
                uint v = uint(sample(f.source_y, f.stride_y, x, y)) >> DEPTH_SHIFT;
                InterlockedOr(g_values[(k / 64) * 8 + v / 32], 1u << (v % 32));
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (t < 8 && first + t < cells)
        {
            uint distinct = 0;
            for (uint w = 0; w < 8; w++)
                distinct += countbits(g_values[t * 8 + w]);
            if (distinct <= SCREEN_VALUES)
                InterlockedAdd(g_screen, 1u);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    bool screen = g_screen * 2 > cells;
    GroupMemoryBarrierWithGroupSync();
    return screen;
}

// Thread t's slot of the 8x8 square at (x, y) of a plane that a block's 4x4 transforms code at
// once (lib/tx_block's batches): slot b = t / 4 holds the block at (x + 4 (b % 2), y + 4 (b / 2))
// for b < 4, where it lies inside the plane's coded extent. Its position, and 1 if it holds one.
uint3 quad_slot(uint x, uint y, uint limit_x, uint limit_y, uint t)
{
    uint b = t / 4;
    uint sx = x + (b % 2) * 4;
    uint sy = y + (b / 2) * 4;
    return uint3(sx, sy, b < 4 && sx < limit_x && sy < limit_y ? 1 : 0);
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

// What SHAPE sums up over an aligned area of 32x32 samples, by mode: luma in 16x16, 8x8 and 4x4
// transforms, then chroma in 8x8 and 4x4. While its squares are weighed, `choices`, which CODE has
// read by then, holds the sums' errors, then their rates, from the area's second row of cells, the
// squares left from its fourth, and what each square chose from the square's first cell: its cost,
// two words, and its four cells.
static const uint AREA_SUMS = 20;
static groupshared uint g_listed;

// Lists the squares of 16x16 samples an intra block covers for ROUGH and SHAPE, each by its first
// cell, and starts the sums of their areas. The block lies inside the frame, as PARTITION merges
// whole 16x16 blocks alone.
void list_intra(InterFrame* f, uint mi_row, uint mi_col, uint mi_size, uint t)
{
    uint mi_rows = f.mi_rows;
    uint mi_cols = f.mi_cols;
    uint across = mi_size / 2;
    uint squares = across * across;
    if (t == 0)
    {
        uint slot;
        InterlockedAdd(f.intra_counters[INTRA_TOTAL], squares, slot);
        g_listed = slot;
    }
    GroupMemoryBarrierWithGroupSync();
    if (t < squares)
        f.intra_queue[g_listed + t] = (mi_row + t / across * 2) * mi_cols + mi_col + t % across * 2;
    uint* choices = f.choices;
    uint areas = max(mi_size / 4, 1);
    uint words = 2 * AREA_SUMS + 1;
    for (uint k = t; k < areas * areas * words; k += 32)
    {
        uint r = (mi_row & ~3u) + k / words / areas * 4;
        uint c = (mi_col & ~3u) + k / words % areas * 4;
        uint word = k % words;
        if (r + 3 < mi_rows && c + 3 < mi_cols)
        {
            if (word < 2 * AREA_SUMS)
                choices[((r + 1) * mi_cols + c) * CHOICE_WORDS + word] = 0;
            else
                choices[((r + 3) * mi_cols + c) * CHOICE_WORDS] = 4;
        }
    }
}

// Codes the block (CODE pass): an inter block's prediction from LAST with its vector (with
// `decide`, the one CHOOSE left); with `decide` the skip choice, where it skips the correction of
// its colour (code_tint), and where the residual is worth coding, whether intra beats the vector's
// cost (decide_intra); an inter block's residual in every transform block in the residual syntax's
// order; then its cells. An intra block is only labelled, in every cell it covers, and with
// `shape_intra` listed: the INTRA pass codes it once its neighbours' reconstruction is final.
void code_block(InterFrame* f, uint mi_row, uint mi_col, uint mi_size, uint tile_start,
                bool decide, uint t)
{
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

    // Under TX_MODE_SELECT the block's luma transform, where it codes a residual: with `decide`
    // 4x4 where it is screen-like and 8x8 elsewhere, otherwise its cell's; where it skips, the
    // largest (`largest`).
    uint2 largest = tx_sizes(f, mi_size);
    uint2 tx = largest;
    if (f.tx_mode == TX_MODE_SELECT)
    {
        uint luma = decide ? (screen_like(f, mi_row, mi_col, mi_size, t) ? 2 : 3)
                           : 2 + ((cell >> 5) & 3);
        tx = uint2(luma, min(luma, largest.y));
    }
    // No larger than the kernel's arrays hold: the host gives the 8x8 kernel only frames that
    // decide their blocks under TX_MODE_SELECT, whose residuals take 4x4 and 8x8 transforms.
    tx = min(tx, uint2(MAX_TX_LOG2, MAX_TX_LOG2));
    bool nonzero = false;
    if (decide)
    {
        Worth worth = worth_coding(f, mi_row, mi_col, mi_size, tx.x, tx.y,
                                   skip_context_known(f, mi_row, mi_col, tile_start), t);
        skip = !worth.coding;
        if (!skip
            && decide_intra(f, mi_row, mi_col, mi_size, tile_start,
                            f.choices[at * CHOICE_WORDS + CHOICE_COST], t))
        {
            clear_block(f, mi_row, mi_col, mi_size, t);
            uint label = f.grid[at];
            if (f.shape_intra != 0)
            {
                // An 8x8 block, at the frame's edge, keeps these modes and this transform.
                label |= (tx.x - 2) << 5;
                if (mi_size > 1)
                    list_intra(f, mi_row, mi_col, mi_size, t);
            }
            write_cells(f, mi_row, mi_col, mi_size, label, int2(0, 0), t);
            return;
        }
        if (skip && mi_size >= 4 && f.tx_mode == TX_MODE_SELECT
            && code_tint(f, mi_row, mi_col, largest.y, worth.tint, t))
        {
            nonzero = true;
            tx = largest;
        }
    }

    for (uint plane = 0; plane < 3 && !skip; plane++)
    {
        uint shift = plane == 0 ? 0 : 1;
        uint tx_log2 = plane == 0 ? tx.x : tx.y;
        uint extent = (mi_size * 8) >> shift;
        uint base_x = (mi_col * 8) >> shift;
        uint base_y = (mi_row * 8) >> shift;
        uint stride = plane == 0 ? f.stride_y : f.stride_y / 2;
        uint limit_x = (f.mi_cols * 8) >> shift;
        uint limit_y = (f.mi_rows * 8) >> shift;
        uint* recon = recon_plane(f, plane);
        // 4x4 transforms four at a time, as worth_coding weighs them.
        bool quad = tx_log2 == 2 && extent >= 8;
        uint step = quad ? 8 : 1u << tx_log2;
        for (uint ty = 0; ty < extent; ty += step)
        {
            for (uint tx_x = 0; tx_x < extent; tx_x += step)
            {
                uint x = base_x + tx_x;
                uint y = base_y + ty;
                if (x >= limit_x || y >= limit_y)
                    continue;
                Quantizer q = inter_quant(f, plane, mi_row, mi_col, tx.x);
                bool any;
                if (quad)
                {
                    uint3 slot = quad_slot(x, y, limit_x, limit_y, t);
                    load_prediction_batch(recon, stride, slot.x, slot.y, slot.z != 0, t);
                    any = code_residual_batch(source_plane(f, plane), recon, levels_plane(f, plane),
                                              nonzero_plane(f, plane), f.scans, stride, q, slot.x,
                                              slot.y, slot.z != 0, DCT_DCT, t);
                }
                else
                {
                    load_prediction(recon, stride, x, y, step, t);
                    any = code_residual(source_plane(f, plane), recon, levels_plane(f, plane),
                                        nonzero_plane(f, plane), f.scans, stride, q, x, y, tx_log2,
                                        DCT_DCT, t);
                }
                nonzero = nonzero || any;
            }
        }
    }
    // A skipped inter block keeps its prediction; under TX_MODE_SELECT it takes the largest
    // transform, which only the loop filter sees.
    uint tx_bits = f.tx_mode == TX_MODE_SELECT ? ((nonzero ? tx.x : largest.x) - 2) << 5 : 0;
    write_cells(f, mi_row, mi_col, mi_size,
                (cell & 0x7000f) | (nonzero ? 0 : 0x10) | tx_bits | (y_mode << 8), mv, t);
}

// The length of anti-diagonal d (d < 2 n - 1) of an n x n grid, and its first row.
uint diagonal_length(uint n, uint d)
{
    return d < n ? d + 1 : 2 * n - 1 - d;
}

uint diagonal_first_row(uint n, uint d)
{
    return d < n ? 0 : d - (n - 1);
}

// Codes an intra block whose transform blocks are all 4x4 along the anti-diagonals of its three
// planes, up to eight blocks a batch: each block's prediction (DC, V, H or TM) reads only the
// blocks to its left, above and above left in its plane, all on earlier diagonals, so step d codes
// the blocks on diagonal d of Y, then U, then V side by side, eight at a time, each as
// intra_block's loop codes it (lib/tx_block's batches, thread t in slot t / 4). Returns whether
// any keeps a nonzero level.
bool intra_diagonals(InterFrame* f, uint mi_row, uint mi_col, uint mi_size, uint y_mode,
                     uint uv_mode, bool have_above, bool have_left, bool skip, uint t)
{
    uint mi_rows = f.mi_rows;
    uint mi_cols = f.mi_cols;
    uint stride_y = f.stride_y;
    uint* scans = f.scans;
    Quantizer quant_y = quant_at(f, 0, mi_row, mi_col);
    Quantizer quant_uv = quant_at(f, 1, mi_row, mi_col);
    // Blocks across: luma's, and each chroma plane's.
    uint n = mi_size * 2;
    uint nc = mi_size;
    bool nonzero = false;
    for (uint d = 0; d < 2 * n - 1; d++)
    {
        uint luma = diagonal_length(n, d);
        uint chroma = d < 2 * nc - 1 ? diagonal_length(nc, d) : 0;
        uint blocks = luma + 2 * chroma;
        for (uint first = 0; first < blocks; first += 8)
        {
            // This thread's slot: the step's block i, luma's first, then U's, then V's. A slot
            // past the step's blocks holds none, its position meaningless.
            uint i = first + t / 4;
            uint plane = i < luma ? 0 : (i < luma + chroma ? 1 : 2);
            uint k = plane == 0 ? i : (plane == 1 ? i - luma : i - luma - chroma);
            uint row = diagonal_first_row(plane == 0 ? n : nc, d) + k;
            uint col = d - row;
            uint shift = plane == 0 ? 0 : 1;
            uint x = ((mi_col * 8) >> shift) + col * 4;
            uint y = ((mi_row * 8) >> shift) + row * 4;
            uint limit_x = (mi_cols * 8) >> shift;
            uint limit_y = (mi_rows * 8) >> shift;
            bool active = i < blocks && x < limit_x && y < limit_y;
            uint stride = plane == 0 ? stride_y : stride_y / 2;
            uint* recon = recon_plane(f, plane);
            uint mode = plane == 0 ? y_mode : uv_mode;
            bool above = have_above || row > 0;
            bool left = have_left || col > 0;
            load_shared_edges_batch(recon, stride, x, y, active, above, left, limit_x - 1,
                                    limit_y - 1, t);
            predict_intra_batch(mode, active, above, left, t);
            if (skip)
            {
                store_prediction_batch(recon, stride, x, y, active, t);
                continue;
            }
            bool any = code_residual_batch(source_plane(f, plane), recon, levels_plane(f, plane),
                                           nonzero_plane(f, plane), scans, stride,
                                           plane == 0 ? quant_y : quant_uv, x, y, active,
                                           tx_type_of(plane, 2, mode), t);
            nonzero = nonzero || any;
        }
    }
    return nonzero;
}

// Codes the intra block (INTRA pass): with `decide` its modes first, by the luma and then the
// chroma prediction's sum of absolute differences from the final reconstruction's edges plus the
// mode's rate (CODE weighed intra against the source's edges only to choose it over inter), or
// with `shape_intra` its cell's modes and transform; then each transform block predicted from the
// final reconstruction's edges and coded, in the residual syntax's order, or for a block in 4x4
// transforms along anti-diagonals (intra_diagonals); then its cells. A block the host marks
// skipped keeps its prediction.
void intra_block(InterFrame* f, uint mi_row, uint mi_col, uint mi_size, uint tile_start,
                 bool decide, uint t)
{
    uint at = mi_row * f.mi_cols + mi_col;
    uint cell = f.grid[at];
    bool skip = (cell & 0x10) != 0;
    uint y_mode = (cell >> 8) & 0xf;
    uint uv_mode = (cell >> 12) & 0xf;
    // What SHAPE chose stays.
    decide = decide && f.shape_intra == 0;
    // Under TX_MODE_SELECT, with `decide` 4x4 where the block is screen-like, as inter blocks
    // take them, and the largest up to 8x8 elsewhere; otherwise its cell's.
    uint2 tx = tx_sizes(f, mi_size);
    if (f.tx_mode == TX_MODE_SELECT)
    {
        uint luma = decide ? (screen_like(f, mi_row, mi_col, mi_size, t) ? 2u : min(tx.x, 3u))
                           : 2 + ((cell >> 5) & 3);
        tx = uint2(luma, min(luma, tx.y));
    }
    bool have_above = mi_row > 0;
    bool have_left = mi_col > tile_start;
    if (decide)
    {
        ModeCosts* c = f.costs;
        uint size = mi_size * 8;
        clear_costs(t);
        add_intra_sads<true>(f, recon_plane(f, 0), 0, mi_col * 8, mi_row * 8, size, have_above,
                             have_left, t);
        uint best = 0xffffffffu;
        [ForceUnroll]
        for (uint m = 0; m < 4; m++)
        {
            uint cost = weigh(f, g_cost[m], c.y_mode[SIZE_GROUP[cell & 0xf]][INTRA_MODES[m]], mi_row,
                              mi_col);
            if (cost < best)
            {
                y_mode = INTRA_MODES[m];
                best = cost;
            }
        }
        clear_costs(t);
        for (uint plane = 1; plane < 3; plane++)
            add_intra_sads<true>(f, recon_plane(f, plane), plane, mi_col * 4, mi_row * 4,
                                 size / 2, have_above, have_left, t);
        best = 0xffffffffu;
        [ForceUnroll]
        for (uint m = 0; m < 4; m++)
        {
            uint cost = weigh(f, g_cost[m], c.uv_mode[y_mode][INTRA_MODES[m]], mi_row, mi_col);
            if (cost < best)
            {
                uv_mode = INTRA_MODES[m];
                best = cost;
            }
        }
    }
    bool nonzero = false;
    if (tx.x == 2)
        nonzero = intra_diagonals(f, mi_row, mi_col, mi_size, y_mode, uv_mode, have_above,
                                  have_left, skip, t);
    for (uint plane = 0; plane < 3 && tx.x != 2; plane++)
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
                load_shared_edges(recon, stride, x, y, step, above, left, limit_x - 1,
                                  limit_y - 1, t);
                predict_intra(mode, step, dc_value(step, above, left), t);
                if (skip)
                {
                    store_prediction(recon, stride, x, y, step, t);
                    continue;
                }
                bool any = code_residual(source_plane(f, plane), recon, levels_plane(f, plane),
                                         nonzero_plane(f, plane), f.scans, stride,
                                         quant_at(f, plane, mi_row, mi_col), x, y, tx_log2,
                                         tx_type_of(plane, tx_log2, mode), t);
                nonzero = nonzero || any;
            }
        }
    }
    // An intra block codes its transform size whether or not it skips.
    uint tx_bits = f.tx_mode == TX_MODE_SELECT ? (tx.x - 2) << 5 : 0;
    write_cells(f, mi_row, mi_col, mi_size,
                (cell & 0x7000f) | (nonzero ? 0 : 0x10) | tx_bits | (y_mode << 8) | (uv_mode << 12),
                int2(0, 0), t);
}

// Relabels a decided inter block (RELABEL pass) with the cheapest mode that predicts with its
// vector (cheapest_mode): the same prediction, for fewer bits. Candidates read the neighbours'
// vectors and whether they are inter, never their modes, so blocks relabel side by side. Every
// thread reads the block's first cell before any rewrites it: the threads drift apart over a
// superblock's blocks (their loops' trip counts differ), and one that read the new mode would
// return and leave its cells the old one, which later blocks' mode contexts would read where
// decoders read the block's.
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
    GroupMemoryBarrierWithGroupSync();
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

static groupshared uint g_quadrant_mv[4];
static groupshared uint g_quadrant_sum[4];
// A merged quadrant's sum not taken: its blocks share one vector.
static const uint NOT_SUMMED = 0xffffffffu;

// The motion search's vector for the 16x16 block holding cell (r, c) as PARTITION prices it:
// searched_at's, rounded to the nearest whole sample (halves up), whose predictions take no filter.
int2 priced_at(InterFrame* f, uint r, uint c)
{
    return ((searched_at(f, r, c) + 4) >> 3) << 3;
}

// The PARTITION pass (kernels/inter_sb_partition.slang), a workgroup per superblock, before
// CANDIDATES on decided frames that merge blocks: a changed superblock's 16x16 blocks merged where
// one vector predicts them about as well as each one's own does. A quadrant whose four blocks are
// 16x16 blocks of the host's grid, and whose lower and right halves start inside the frame (the
// bitstream codes it whole only then), is predicted as one 32x32 block (quarter_sads) with each of
// its blocks' vectors as priced_at gives them, each block's quarter sum counted; it becomes one
// 32x32 block when the vector whose sums total least (the earliest of equals) totals no more than
// the blocks' sums at their own vectors plus merge32 bits, weighed by sad_per_bit as CANDIDATES
// weighs rate. A superblock whose four quadrants merged becomes one 64x64 block likewise: at each
// quadrant's vector, every quadrant's sum as one 32x32 block, against the quadrants' own plus
// merge64 bits. Blocks or quadrants that share one vector merge without a sum, as theirs equals
// their own; a quadrant's sum is taken when the superblock needs it. Static superblocks, whose
// blocks CANDIDATES writes, are left as they are. Every decision comes from group sums, so the
// workgroup takes it as one.
void partition_superblock(uint3 group, uint3 local, InterParams p)
{
    // Read through the pointer at every use (see entropy_modes).
    InterFrame* f = p.frame;
    uint t = local.x;
    uint sb_cols = f.sb_cols;
    uint mi_rows = f.mi_rows;
    uint mi_cols = f.mi_cols;
    uint r0 = (group.x / sb_cols) * 8;
    uint c0 = (group.x % sb_cols) * 8;
    if (f.use_statics != 0 && (f.statics[group.x] & 1) != 0)
        return;
    uint per_bit = f.use_statics != 0 && (f.statics[group.x] & 4) != 0 ? f.refresh.sad_per_bit
                                                                         : f.sad_per_bit;
    uint penalty32 = f.merge32 * per_bit;
    uint penalty64 = f.merge64 * per_bit;
    uint merged = 0;
    for (uint k = 0; k < 4; k++)
    {
        uint r = r0 + (k / 2) * 4;
        uint c = c0 + (k % 2) * 4;
        if (r + 2 >= mi_rows || c + 2 >= mi_cols)
            continue;
        bool sizes = true;
        for (uint j = 0; j < 4; j++)
            sizes = sizes && (f.grid[(r + (j / 2) * 2) * mi_cols + c + (j % 2) * 2] & 0xf) == 6;
        if (!sizes)
            continue;
        int2 first = priced_at(f, r, c);
        bool one = true;
        for (uint j = 1; j < 4; j++)
            one = one && all(priced_at(f, r + (j / 2) * 2, c + (j % 2) * 2) == first);
        uint own = 0;
        uint best = 0xffffffffu;
        int2 best_mv = first;
        if (!one)
        {
            for (uint i = 0; i < 4; i++)
            {
                int2 v = priced_at(f, r + (i / 2) * 2, c + (i % 2) * 2);
                bool tried = false;
                for (uint e = 0; e < i; e++)
                    tried = tried || all(priced_at(f, r + (e / 2) * 2, c + (e % 2) * 2) == v);
                if (tried)
                    continue;
                uint4 quarters = quarter_sads(f, r, c, v, t);
                uint sum = 0;
                [ForceUnroll]
                for (uint j = 0; j < 4; j++)
                {
                    sum += quarters[j];
                    if (all(priced_at(f, r + (j / 2) * 2, c + (j % 2) * 2) == v))
                        own += quarters[j];
                }
                if (sum < best)
                {
                    best = sum;
                    best_mv = v;
                }
            }
        }
        if (one || best <= own + penalty32)
        {
            merged |= 1u << k;
            if (t == 0)
            {
                g_quadrant_mv[k] = pack_mv(best_mv);
                g_quadrant_sum[k] = one ? NOT_SUMMED : best;
            }
        }
    }
    if (merged == 0)
        return;
    GroupMemoryBarrierWithGroupSync();
    bool merge64 = false;
    if (merged == 0xf)
    {
        uint w0 = g_quadrant_mv[0];
        merge64 = g_quadrant_mv[1] == w0 && g_quadrant_mv[2] == w0 && g_quadrant_mv[3] == w0;
        if (!merge64)
        {
            for (uint k = 0; k < 4; k++)
            {
                if (g_quadrant_sum[k] == NOT_SUMMED)
                {
                    uint sum = inter_sad(f, r0 + (k / 2) * 4, c0 + (k % 2) * 4, 4,
                                         unpack_mv(g_quadrant_mv[k]), t);
                    GroupMemoryBarrierWithGroupSync();
                    if (t == 0)
                        g_quadrant_sum[k] = sum;
                    GroupMemoryBarrierWithGroupSync();
                }
            }
            uint own = g_quadrant_sum[0] + g_quadrant_sum[1] + g_quadrant_sum[2] + g_quadrant_sum[3];
            uint best = 0xffffffffu;
            for (uint m = 0; m < 4; m++)
            {
                uint w = g_quadrant_mv[m];
                bool tried = false;
                for (uint e = 0; e < m; e++)
                    tried = tried || g_quadrant_mv[e] == w;
                if (tried)
                    continue;
                uint sum = 0;
                for (uint k = 0; k < 4; k++)
                {
                    if (g_quadrant_mv[k] == w)
                        sum += g_quadrant_sum[k];
                    else
                        sum += inter_sad(f, r0 + (k / 2) * 4, c0 + (k % 2) * 4, 4, unpack_mv(w), t);
                }
                best = min(best, sum);
            }
            merge64 = best <= own + penalty64;
        }
    }
    for (uint k = t; k < 64; k += 32)
    {
        uint r = r0 + k / 8;
        uint c = c0 + k % 8;
        uint quadrant = ((k / 8) / 4) * 2 + (k % 8) / 4;
        if (r >= mi_rows || c >= mi_cols || ((merged >> quadrant) & 1) == 0)
            continue;
        uint at = r * mi_cols + c;
        f.grid[at] = (f.grid[at] & ~0xfu) | (merge64 ? 12u : 9u);
    }
}

// The first mi column of the tile that holds mi column `col` (libvpx's get_tile_offset).
uint tile_start_at(uint col, uint sb_cols, uint mi_cols, uint tile_cols_log2)
{
    uint start = 0;
    for (uint tile = 1; tile < (1u << tile_cols_log2); tile++)
    {
        uint s = min(((tile * sb_cols) >> tile_cols_log2) * 8, mi_cols);
        if (s <= col)
            start = s;
    }
    return start;
}

// The PREPARE pass (kernels/inter_sb_prepare.slang), a 64-thread workgroup per superblock, a
// thread per cell: at each intra block's first cell, the intra blocks whose final reconstruction
// its prediction reads, each counted once: those above it (the row its width spans), to its left
// (the column its height spans, unless it starts its tile) and above left. INTRA codes every
// intra block, so none is coded yet. The blocks with none are queued, and every one counted.
// The fields are read into locals before any loop (see lib/entropy's tile_of).
void prepare_intra(uint3 group, uint3 local, InterParams p)
{
    InterFrame* f = p.frame;
    uint* grid = f.grid;
    uint mi_rows = f.mi_rows;
    uint mi_cols = f.mi_cols;
    uint sb_cols = f.sb_cols;
    uint tile_cols_log2 = f.tile_cols_log2;
    uint* waits = f.intra_waits;
    uint* queue = f.intra_queue;
    uint* counters = f.intra_counters;
    uint r = (group.x / sb_cols) * 8 + local.x / 8;
    uint c = (group.x % sb_cols) * 8 + local.x % 8;
    if (r >= mi_rows || c >= mi_cols)
        return;
    uint cell = grid[r * mi_cols + c];
    uint size = square_mi(cell & 0xf);
    if (is_inter(cell) || r % size != 0 || c % size != 0)
        return;
    bool above = r > 0;
    bool left = c > tile_start_at(c, sb_cols, mi_cols, tile_cols_log2);
    uint count = 0;
    if (above)
    {
        // Each block above from the first of its columns over this one.
        uint end = min(c + size, mi_cols);
        for (uint k = c; k < end;)
        {
            uint other = grid[(r - 1) * mi_cols + k];
            uint s = square_mi(other & 0xf);
            if (!is_inter(other))
                count++;
            k = k - k % s + s;
        }
    }
    if (left)
    {
        uint end = min(r + size, mi_rows);
        for (uint k = r; k < end;)
        {
            uint other = grid[k * mi_cols + c - 1];
            uint s = square_mi(other & 0xf);
            if (!is_inter(other))
                count++;
            k = k - k % s + s;
        }
    }
    if (above && left)
    {
        // Above left, unless that block reaches over this one's column or row, counted there.
        uint other = grid[(r - 1) * mi_cols + c - 1];
        uint s = square_mi(other & 0xf);
        bool counted = (c - 1) - (c - 1) % s + s > c || (r - 1) - (r - 1) % s + s > r;
        if (!is_inter(other) && !counted)
            count++;
    }
    waits[r * mi_cols + c] = count;
    InterlockedAdd(counters[INTRA_TOTAL], 1u);
    if (count == 0)
    {
        uint fill;
        InterlockedAdd(counters[INTRA_FILLED], 1u, fill);
        uint previous;
        InterlockedExchange(queue[fill], r * mi_cols + c, previous);
    }
}

// Counts the intra block at cell `at` down, a neighbour of it coded; queues it if that was the
// last, after a fence, so that what every neighbour released comes with it. A block counted down
// more often than PREPARE counted, or queued twice (never), sets the status instead, and is not
// written past the queue.
void count_down(uint* waits, uint* queue, uint* counters, uint at, uint total)
{
    uint before;
    InterlockedAdd(waits[at], 0xffffffffu, before);
    if (before == 0)
        InterlockedOr(counters[INTRA_STATUS], 8u);
    if (before != 1)
        return;
    DeviceMemoryBarrier();
    uint fill;
    InterlockedAdd(counters[INTRA_FILLED], 1u, fill);
    if (fill < total)
    {
        uint previous;
        InterlockedExchange(queue[fill], at, previous);
    }
    else
        InterlockedOr(counters[INTRA_STATUS], 2u);
}

// Counts down the intra blocks that read the coded intra block at (r, c) of `size`: those below
// it, those to its right if it does not end its tile, and the one whose above-left neighbour it
// is, each once, as prepare_intra counted them.
void release_intra(uint* grid, uint* waits, uint* queue, uint* counters, uint r, uint c, uint size,
                   uint mi_rows, uint mi_cols, uint sb_cols, uint tile_cols_log2, uint total)
{
    uint below = r + size;
    uint right = c + size;
    if (below < mi_rows)
    {
        // A block below starts on that row: one starting above it would overlap this one.
        uint end = min(right, mi_cols);
        for (uint k = c; k < end;)
        {
            uint other = grid[below * mi_cols + k];
            uint s = square_mi(other & 0xf);
            uint first = k - k % s;
            if (!is_inter(other))
                count_down(waits, queue, counters, below * mi_cols + first, total);
            k = first + s;
        }
    }
    if (right < mi_cols && tile_start_at(right, sb_cols, mi_cols, tile_cols_log2) != right)
    {
        uint end = min(below, mi_rows);
        for (uint k = r; k < end;)
        {
            uint other = grid[k * mi_cols + right];
            uint s = square_mi(other & 0xf);
            uint first = k - k % s;
            if (!is_inter(other))
                count_down(waits, queue, counters, first * mi_cols + right, total);
            k = first + s;
        }
        if (below < mi_rows)
        {
            uint other = grid[below * mi_cols + right];
            uint s = square_mi(other & 0xf);
            if (!is_inter(other) && below % s == 0 && right % s == 0)
                count_down(waits, queue, counters, below * mi_cols + right, total);
        }
    }
}

static groupshared uint g_intra_block;
static groupshared uint g_intra_stop;

// The INTRA pass (kernels/inter_sb_intra.slang), any number of 32-thread workgroups: each takes
// the next slot of the queue PREPARE started and waits for it to be filled, then codes that
// block (intra_block), whose neighbours are coded, and counts down the blocks that read it. The
// fences make a block's reconstruction visible to the workgroups that code those blocks. A wait
// that runs out (never: a block's neighbours are always coded by then) sets the status, and
// every workgroup then stops; PREPARE's counted blocks are all taken when none is left.
void intra_dataflow(uint3 local, InterParams p)
{
    InterFrame* f = p.frame;
    uint t = local.x;
    uint* grid = f.grid;
    uint mi_rows = f.mi_rows;
    uint mi_cols = f.mi_cols;
    uint sb_cols = f.sb_cols;
    uint tile_cols_log2 = f.tile_cols_log2;
    uint* waits = f.intra_waits;
    uint* queue = f.intra_queue;
    uint* counters = f.intra_counters;
    bool decide = f.decide != 0;
    uint total = counters[INTRA_TOTAL];
    for (;;)
    {
        if (t == 0)
        {
            uint slot;
            InterlockedAdd(counters[INTRA_TAKEN], 1u, slot);
            uint at = INTRA_EMPTY;
            uint stop = slot >= total ? 1u : 0u;
            for (uint n = 0; stop == 0; n++)
            {
                InterlockedOr(queue[slot], 0u, at);
                if (at != INTRA_EMPTY)
                    break;
                if ((n & 255) == 255)
                {
                    uint status;
                    InterlockedOr(counters[INTRA_STATUS], 0u, status);
                    if (status != 0 || n >= INTRA_POLLS)
                    {
                        InterlockedOr(counters[INTRA_STATUS], 1u);
                        stop = 1;
                    }
                }
            }
            if (stop == 0 && at >= mi_rows * mi_cols)
            {
                InterlockedOr(counters[INTRA_STATUS], 4u);
                stop = 1;
            }
            // Acquire: the block's neighbours' reconstruction, released before they counted it
            // down.
            DeviceMemoryBarrier();
            g_intra_block = at;
            g_intra_stop = stop;
        }
        AllMemoryBarrierWithGroupSync();
        if (g_intra_stop != 0)
            return;
        uint at = g_intra_block;
        uint mi_row = at / mi_cols;
        uint mi_col = at % mi_cols;
        uint mi_size = square_mi(grid[at] & 0xf);
        uint tile_start = tile_start_at(mi_col, sb_cols, mi_cols, tile_cols_log2);
        intra_block(f, mi_row, mi_col, mi_size, tile_start, decide, t);
        AllMemoryBarrierWithGroupSync();
        if (t == 0)
        {
            // Release: the block's reconstruction, before the blocks that read it count down.
            DeviceMemoryBarrier();
            release_intra(grid, waits, queue, counters, mi_row, mi_col, mi_size, mi_rows, mi_cols,
                          sb_cols, tile_cols_log2, total);
        }
    }
}

// The pass PASS for the workgroup `group`, of 32 threads (kernels/inter_sb_<pass>.slang).
void run<let PASS : uint>(uint3 group, uint3 local, InterParams p)
{
    // Read through the pointer at every use (see entropy_modes).
    InterFrame* f = p.frame;
    uint t = local.x;
    uint sb_row;
    uint sb_col;
    if (PASS == PASS_SETTLE)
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
    bool decide = f.decide != 0 && !fixed;
    if (PASS == PASS_CANDIDATES && decide)
        area_vectors(f, sb_row, sb_col, t);

    // CHOOSE: a thread a block (choose_block), each thread two neighbouring cells in Z order, so
    // that every 16x16 block has a thread of its own.
    if (PASS == PASS_CHOOSE)
    {
        for (uint z = 2 * t; z < 2 * t + 2 && decide; z++)
        {
            uint dc = (z & 1) | ((z >> 1) & 2) | ((z >> 2) & 4);
            uint dr = ((z >> 1) & 1) | ((z >> 2) & 2) | ((z >> 3) & 4);
            uint mi_row = sb_row * 8 + dr;
            uint mi_col = sb_col * 8 + dc;
            if (mi_row >= f.mi_rows || mi_col >= f.mi_cols)
                continue;
            uint mi_size = square_mi(f.grid[mi_row * f.mi_cols + mi_col] & 0xf);
            if (mi_row % mi_size == 0 && mi_col % mi_size == 0)
                choose_block(f, mi_row, mi_col, mi_size, tile_start, tile_end, p.diagonal);
        }
        return;
    }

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
        else if (!decide)
            continue;
        else if (PASS == PASS_CANDIDATES)
            start_block(f, mi_row, mi_col, mi_size, tile_start, t);
        else
            relabel_block(f, mi_row, mi_col, mi_size, tile_start, tile_end, t);
    }
}
