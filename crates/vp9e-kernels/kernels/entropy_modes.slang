// The superblocks of the entropy coder's parallel path, a workgroup each (lib/entropy): first
// counting the bool symbols each takes and the jobs its transform blocks' tokens make; then, once
// entropy_scan has placed them, writing its partition and mode info symbols where they go and
// listing the jobs, with where their tokens go, for entropy_tokens: a job a transform block. The
// jobs' token contexts are entropy_tokens' to find, so a transform block costs the walk one read:
// its nonzero word.
//
// One thread walks a superblock, each read waiting on the one before, so the workgroup first copies
// what the walk reads into groupshared memory (Staged), where a read waits a fraction as long.

import entropy;
import tokens;

struct ModesParams
{
    EntropyFrame* frame;
    // 0 to count, 1 to write.
    uint write;
    uint pad;
};

static const uint LANES = 32;
// The frame's cells and vectors from REACH rows above the superblock and REACH columns to its left,
// as far as motion vector candidates reach (lib/mvref), to its far sides.
static const uint REACH = 3;
static const uint SPAN = 8 + REACH;
groupshared uint g_cells[SPAN * SPAN];
groupshared uint g_mvs[SPAN * SPAN];
// The previous frame's segment ids, four bits each, over 16 by 16 cells from 8 above the
// superblock and 8 to its left: segment prediction reads a block's cells and those of the blocks
// above and to its left, which lie in the superblocks above and to the left.
groupshared uint g_prev_segments[16 * 16 / 8];
// The previous frame's cells and vectors over the superblock.
groupshared uint g_prev_cells[64];
groupshared uint g_prev_mvs[64];
// The superblock's nonzero words: its 16 by 16 luma units, then each chroma plane's 8 by 8.
groupshared uint g_nonzero[256 + 2 * 64];
// MvRefTables: each block size's search offsets, the row in the low 16 bits; then mode_2_counter
// and counter_to_context.
groupshared uint g_search[13 * 8];
groupshared uint g_weights[14 + 19];

// What the walk of the superblock at 8x8 cell (sb_row, sb_col) reads, from the groupshared copies;
// past them, which the walk never reaches, from the frame's buffers.
struct Staged : IModeInfo
{
    FrameInfo frame;
    uint sb_row;
    uint sb_col;
    // Per segment, whether it skips (a bit) and the reference it fixes (4 bits); the prediction's
    // probabilities and the tree's, a byte each; the tree's second node's for ids 0 to 3.
    uint skips;
    uint refs;
    uint pred_probs;
    uint tree_low;
    uint tree_high;
    uint second;

    uint cell(uint row, uint col)
    {
        uint r = row + REACH - sb_row;
        uint c = col + REACH - sb_col;
        if (r < SPAN && c < SPAN)
            return g_cells[r * SPAN + c];
        return frame.cell(row, col);
    }
    uint mv(uint row, uint col)
    {
        uint r = row + REACH - sb_row;
        uint c = col + REACH - sb_col;
        if (r < SPAN && c < SPAN)
            return g_mvs[r * SPAN + c];
        return frame.mv(row, col);
    }
    uint prev_cell(uint row, uint col)
    {
        uint r = row - sb_row;
        uint c = col - sb_col;
        if (r < 8 && c < 8)
            return g_prev_cells[r * 8 + c];
        return frame.prev_cell(row, col);
    }
    uint prev_mv(uint row, uint col)
    {
        uint r = row - sb_row;
        uint c = col - sb_col;
        if (r < 8 && c < 8)
            return g_prev_mvs[r * 8 + c];
        return frame.prev_mv(row, col);
    }
    int2 search(uint size, uint i)
    {
        uint v = g_search[size * 8 + i];
        return int2(int(v << 16) >> 16, int(v) >> 16);
    }
    uint mode_2_counter(uint mode) { return g_weights[mode]; }
    uint counter_to_context(uint counter) { return g_weights[14 + counter]; }
    uint prev_segment(uint row, uint col)
    {
        uint r = row + 8 - sb_row;
        uint c = col + 8 - sb_col;
        if (r < 16 && c < 16)
            return (g_prev_segments[r * 2 + c / 8] >> (4 * (c % 8))) & 7;
        return frame.prev_segment(row, col);
    }
    uint rows() { return frame.rows(); }
    uint cols() { return frame.cols(); }
    bool inter_frame() { return frame.inter_frame(); }
    uint tx_mode() { return frame.tx_mode(); }
    bool use_prev() { return frame.use_prev(); }
    bool allow_hp() { return frame.allow_hp(); }
    bool segment_skips(uint me) { return ((skips >> segment_of(me)) & 1) != 0; }
    uint segment_reference(uint me) { return (refs >> (4 * segment_of(me))) & 0xf; }
    bool codes_segments() { return frame.codes_segments(); }
    bool predicts_segments() { return frame.predicts_segments(); }
    uint pred_prob(uint ctx) { return (pred_probs >> (8 * ctx)) & 0xff; }
    uint tree_prob(uint node)
    {
        return ((node < 4 ? tree_low : tree_high) >> (8 * (node & 3))) & 0xff;
    }
    uint second_prob() { return second; }
};

// Copies what the walk of the superblock at 8x8 cell (sb_row, sb_col) reads, each lane a share.
Staged stage(EntropyFrame* f, FrameInfo frame, uint sb_row, uint sb_col, uint lane)
{
    // The fields are read before the loops: where Slang reads one in a loop and again after it,
    // through the address it took in the loop, AMD's Vulkan driver has read 0 after the loop.
    uint mi_rows = frame.rows();
    uint mi_cols = frame.cols();
    bool inter = frame.inter_frame();
    bool predicts = frame.codes_segments() && frame.predicts_segments();
    bool prev = inter && frame.use_prev();
    uint* nz_y = f.nonzero_y;
    uint* nz_u = f.nonzero_u;
    uint* nz_v = f.nonzero_v;
    uint units_y = f.stride_y / 4;
    Segments* segments = f.segments;
    uint enabled = segments.enabled;
    uint map_prob = segments.map_prob;
    uint* refresh = f.refresh;

    Staged g;
    g.frame = frame;
    g.sb_row = sb_row;
    g.sb_col = sb_col;
    g.skips = 0;
    g.refs = 0;
    g.pred_probs = 0;
    g.tree_low = 0;
    g.tree_high = 0;
    [ForceUnroll]
    for (uint i = 0; i < 8; i++)
    {
        g.skips |= (enabled != 0 && segments.skip[i] != 0 ? 1u : 0u) << i;
        g.refs |= (enabled != 0 ? segments.ref_frame[i] : NO_REFERENCE) << (4 * i);
    }
    [ForceUnroll]
    for (uint i = 0; i < 3; i++)
        g.pred_probs |= segments.pred_probs[i] << (8 * i);
    [ForceUnroll]
    for (uint i = 0; i < 4; i++)
        g.tree_low |= segments.tree_probs[i] << (8 * i);
    [ForceUnroll]
    for (uint i = 4; i < 7; i++)
        g.tree_high |= segments.tree_probs[i] << (8 * (i - 4));
    g.second = map_prob != 0 ? refresh[1] : segments.tree_probs[1];

    for (uint i = lane; i < SPAN * SPAN; i += LANES)
    {
        // Rows and columns before the frame's wrap past its end.
        uint row = sb_row + i / SPAN - REACH;
        uint col = sb_col + i % SPAN - REACH;
        if (row < mi_rows && col < mi_cols)
        {
            g_cells[i] = frame.cell(row, col);
            if (inter)
                g_mvs[i] = frame.mv(row, col);
        }
    }
    if (predicts)
    {
        for (uint w = lane; w < 32; w += LANES)
        {
            uint row = sb_row + w / 2 - 8;
            uint word = 0;
            [ForceUnroll]
            for (uint k = 0; k < 8; k++)
            {
                uint col = sb_col + (w % 2) * 8 + k - 8;
                if (row < mi_rows && col < mi_cols)
                    word |= frame.prev_segment(row, col) << (4 * k);
            }
            g_prev_segments[w] = word;
        }
    }
    if (prev)
    {
        for (uint i = lane; i < 64; i += LANES)
        {
            uint row = sb_row + i / 8;
            uint col = sb_col + i % 8;
            if (row < mi_rows && col < mi_cols)
            {
                g_prev_cells[i] = frame.prev_cell(row, col);
                g_prev_mvs[i] = frame.prev_mv(row, col);
            }
        }
    }
    for (uint i = lane; i < 256; i += LANES)
    {
        uint x4 = sb_col * 2 + i % 16;
        uint y4 = sb_row * 2 + i / 16;
        if (x4 < mi_cols * 2 && y4 < mi_rows * 2)
            g_nonzero[i] = nz_y[y4 * units_y + x4];
    }
    for (uint i = lane; i < 128; i += LANES)
    {
        uint x4 = sb_col + i % 8;
        uint y4 = sb_row + (i % 64) / 8;
        if (x4 < mi_cols && y4 < mi_rows)
            g_nonzero[256 + i] = (i < 64 ? nz_u : nz_v)[y4 * (units_y / 2) + x4];
    }
    if (inter)
    {
        for (uint i = lane; i < 13 * 8; i += LANES)
        {
            int2 o = frame.search(i / 8, i % 8);
            g_search[i] = (uint(o.x) & 0xffffu) | (uint(o.y) << 16);
        }
        // Two loops: from one loop whose lanes chose between the two tables, Intel Arc's Vulkan
        // compiler stored wrong weights.
        for (uint i = lane; i < 14; i += LANES)
            g_weights[i] = frame.mode_2_counter(i);
        for (uint i = lane; i < 19; i += LANES)
            g_weights[14 + i] = frame.counter_to_context(i);
    }
    return g;
}

// Where a superblock's symbols go: counted, or written in place two a word, its transform blocks'
// tokens counted from the staged nonzero words and listed. Each block's tokens start on a whole
// word, so that no word has two writers. The buffers' pointers are read from the frame once: read
// at each use, they cost the walk dependent loads for every transform block. (AMD's Vulkan driver
// loses stores through pointers taken from a copy of the whole frame struct; it keeps them through
// pointers read one at a time through the frame's pointer, as here.)
struct Sink : ICoder
{
    EntropyFrame* f;
    // The next symbol, and the next job.
    uint at;
    uint job;
    // The first half of the word being filled, while `at` is odd.
    uint half;
    bool write;
    // The superblock's first 4x4 luma unit, and the symbol and job buffers.
    uint sb_x4;
    uint sb_y4;
    uint* symbols;
    uint* jobs;

    [mutating] void put(bool bit, uint prob)
    {
        uint symbol = (prob << 1) | (bit ? 1 : 0);
        if (write)
        {
            if ((at & 1) == 0)
                half = symbol;
            else
                symbols[at / 2] = half | (symbol << 16);
        }
        at++;
    }

    // Ends the word being filled with a skip.
    [mutating] void align()
    {
        if ((at & 1) != 0)
        {
            if (write)
                symbols[at / 2] = half;
            at++;
        }
    }

    [mutating] void tokens(EntropyFrame* f, uint plane, uint x4, uint y4, uint tx, uint tx_type,
                           uint tile_start, uint inter)
    {
        align();
        uint word = plane == 0
                        ? g_nonzero[(y4 - sb_y4) * 16 + x4 - sb_x4]
                        : g_nonzero[256 + (plane - 1) * 64 + (y4 - sb_y4 / 2) * 8 + x4 - sb_x4 / 2];
        if (write)
        {
            jobs[3 * job] = at;
            jobs[3 * job + 1] = x4 | (y4 << 16);
            jobs[3 * job + 2] = plane | (tx << 2) | (tx_type << 4) | (inter << 6);
        }
        job++;
        // A transform block that keeps no nonzero level codes one symbol: its end. The token
        // writer ends each block's tokens on a whole word.
        uint count = word == 0 ? 1 : word >> SYMBOLS_SHIFT;
        at += (count + 1) & ~1u;
    }
};

[shader("compute")]
[numthreads(LANES, 1, 1)]
void entropy_modes(uint3 group: SV_GroupID, uint3 thread: SV_GroupThreadID,
                   uniform ModesParams params)
{
    // Read through the pointer at every use: AMD's Vulkan driver loses stores through a pointer
    // taken from a copy of the struct once anything has been stored.
    EntropyFrame* f = params.frame;
    bool write = params.write != 0;
    // tile_entropy codes a frame whose symbols do not fit.
    if (write && f.layout[1] == 0)
        return;
    FrameInfo frame = frame_info(f);
    uint sb_cols = (frame.cols() + 7) / 8;
    uint sb_rows = (frame.rows() + 7) / 8;
    if (group.x >= sb_cols * sb_rows)
        return;
    uint mi_row = (group.x / sb_cols) * 8;
    uint mi_col = (group.x % sb_cols) * 8;
    Staged g = stage(f, frame, mi_row, mi_col, thread.x);
    GroupMemoryBarrierWithGroupSync();
    if (thread.x != 0)
        return;
    uint4 b = tile_bounds(f, tile_of(f, mi_row, mi_col));
    uint order = superblock_order(f, mi_row, mi_col);
    Sink s;
    s.f = f;
    s.write = write;
    s.at = write ? f.firsts[2 * order] : 0;
    s.job = write ? f.firsts[2 * order + 1] : 0;
    s.sb_x4 = mi_col * 2;
    s.sb_y4 = mi_row * 2;
    s.symbols = f.symbols;
    s.jobs = f.jobs;
    write_superblock(s, g, f, mi_row, mi_col, b.z, b.w);
    s.align();
    if (!write)
    {
        f.counts[2 * order] = s.at;
        f.counts[2 * order + 1] = s.job;
    }
}
