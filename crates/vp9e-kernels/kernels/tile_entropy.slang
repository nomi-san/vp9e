// Entropy coding of a frame's tiles, one thread per tile: the partition trees, each block's mode
// info, and each transform block's tokens, bool-coded into the tile's slot. A port of vp9e-core's
// tile writer (tile.rs, tokens.rs and mv.rs), whose output it must equal byte for byte, with the
// bool encoder of libvpx's vpx_dsp/bitwriter.h and vpx_dsp/bitwriter.c.
//
// Every context is read from data, not from running state: partition, skip, mode and reference
// contexts from the mode-info grid, motion vector candidates from the grid's and the previous
// frame's vectors (lib/mvref), token contexts from the nonzero map the frame coding kernels write.
// So every tile is coded independently, tile rows included, although VP9's above contexts cross
// them.
//
// Key frames, and inter frames whose inter blocks predict from LAST, in the cells of lib/mvref.

import mvref;

struct EntropyTables
{
    // Scans and their context neighbors, by transform size; for 4x4 to 16x16 the default scan,
    // the column scan (DCT_ADST) and the row scan (ADST_DCT).
    uint scan4[3][16];
    uint scan8[3][64];
    uint scan16[3][256];
    uint scan32[1024];
    uint neighbors4[3][34];
    uint neighbors8[3][130];
    uint neighbors16[3][514];
    uint neighbors32[2050];
    uint band4[16];
    uint band8plus[1024];
    uint pareto[255][8];
    // DCT_VAL_CATEGORY1 to 6, one after the other: 1, 2, 3, 4, 5 and 14 probabilities.
    uint cat_probs[29];
    uint energy_class[12];
    uint kf_y_mode[10][10][9];
    uint kf_uv_mode[10][9];
    uint kf_partition[16][3];
};

struct EntropyProbs
{
    // [transform size][plane type][inter][band][context][node]
    uint coef[4][2][2][6][6][3];
    uint skip[3];
    uint pad;
    // Inter frames only.
    uint partition[16][3];
    // Intra luma modes by block size group, chroma modes by luma mode.
    uint y_mode[4][9];
    uint uv_mode[10][9];
    uint is_inter[4];
    uint single_ref[5][2];
    uint inter_mode[7][3];
    // Motion vectors: the joint, then each component's, vertical first.
    uint mv_joints[3];
    uint mv_sign[2];
    uint mv_classes[2][10];
    uint mv_class0[2];
    uint mv_bits[2][10];
    uint mv_class0_fp[2][2][3];
    uint mv_fp[2][3];
    uint mv_class0_hp[2];
    uint mv_hp[2];
};

// The frame's segmentation: whether it is on, its map update, and what each segment fixes. A
// cell's segment id is in its bits 16-18. The previous frame's cells must hold the decoder's
// segment map, from which an inter frame's ids are predicted: they do when every frame with
// segmentation updates the map and, once one has, every later frame up to the next key frame has
// segmentation.
struct Segments
{
    uint enabled;
    uint update_map;
    // The map update predicts ids from the previous map.
    uint temporal;
    uint pad;
    uint tree_probs[7];
    uint pred_probs[3];
    // Per segment: whether its blocks skip, and their reference, 0 intra or 1 LAST, or 4 where
    // the segment does not fix it.
    uint skip[8];
    uint ref_frame[8];
};

struct EntropyFrame
{
    uint* grid;
    // Each cell's motion vector, and the previous frame's cells and vectors, read when use_prev
    // is set.
    uint* mvs;
    uint* prev_grid;
    uint* prev_mvs;
    int* levels_y;
    int* levels_u;
    int* levels_v;
    uint* nonzero_y;
    uint* nonzero_u;
    uint* nonzero_v;
    EntropyTables* tables;
    EntropyProbs* probs;
    MvRefTables* mvref;
    Segments* segments;
    // `capacity` bytes per tile, tile after tile in raster order.
    uint* output;
    // Each tile's size in bytes, or 0xffffffff where its slot overflowed.
    uint* sizes;
    // Each superblock's kind after the quantizer choice, raster order over the frame: 0 changed,
    // 2 unchanged and coded (refined), 3 static. Read for an inter frame when has_map is set;
    // otherwise every superblock counts as changed.
    uint* statics;
    // Per tile, two words: the bits of its changed superblocks, and of its refined ones.
    uint* parts;
    // With has_map, per superblock: its history (D48): the bits of its last fresh or refinement
    // coding, 24 of them at most, above the quantizer index it refined from, 0 for fresh. Set for
    // the superblocks the frame codes, from their last quantizer before it and after it.
    uint* history;
    uint* saved_q;
    uint* last_q;
    // Samples per luma row of the level planes, a multiple of 64.
    uint stride_y;
    uint mi_rows;
    uint mi_cols;
    uint tile_cols_log2;
    uint tile_rows_log2;
    // ONLY_4X4 0 to ALLOW_32X32 3.
    uint tx_mode;
    uint capacity;
    // Nonzero for an inter frame, and its motion vector precision.
    uint inter;
    uint allow_hp;
    uint use_prev;
    uint has_map;
    uint pad;
};

struct EntropyParams
{
    EntropyFrame* frame;
};

// INTRA_MODE, TOKEN and MV_CLASS trees: per leaf, the code length, bit i of the code, and the node
// of bit i in 4-bit fields; generated from the trees in vp9e-core's modes.rs and tokens.rs.
static const uint INTRA_MODE_LENGTH[10] = { 1, 3, 5, 5, 6, 6, 7, 7, 6, 2 };
static const uint INTRA_MODE_BITS[10] = { 0x0, 0x3, 0x7, 0xf, 0x17, 0x37, 0x3f, 0x7f, 0x1f, 0x1 };
static const uint INTRA_MODE_NODES[10] = { 0x0, 0x210, 0x43210, 0x63210, 0x543210, 0x543210,
                                           0x8763210, 0x8763210, 0x763210, 0x10 };
static const uint TOKEN_LENGTH[11] = { 1, 2, 4, 5, 5, 5, 5, 6, 6, 6, 6 };
static const uint TOKEN_BITS[11] = { 0x0, 0x1, 0x3, 0xb, 0x1b, 0x7, 0x17, 0xf, 0x2f, 0x1f, 0x3f };
static const uint TOKEN_NODES[11] = { 0x0, 0x10, 0x3210, 0x43210, 0x43210, 0x65210, 0x65210,
                                      0x875210, 0x875210, 0x975210, 0x975210 };
static const uint MV_CLASS_LENGTH[11] = { 1, 2, 4, 4, 5, 5, 5, 7, 7, 7, 7 };
static const uint MV_CLASS_BITS[11] = { 0x0, 0x1, 0x3, 0xb, 0x7, 0x17, 0xf, 0x1f, 0x5f, 0x3f, 0x7f };
static const uint MV_CLASS_NODES[11] = { 0x0, 0x10, 0x3210, 0x3210, 0x54210, 0x54210, 0x64210,
                                         0x8764210, 0x8764210, 0x9764210, 0x9764210 };

static const uint CAT_BASE[6] = { 5, 7, 11, 19, 35, 67 };
static const uint CAT_OFFSET[6] = { 0, 1, 3, 6, 10, 15 };
static const uint CAT_BITS[6] = { 1, 2, 3, 4, 5, 14 };

// Block sizes, in libvpx's order, in pixels, and the group whose probabilities code an intra
// block's luma mode in an inter frame.
static const uint BLOCK_WIDTH[13] = { 4, 4, 8, 8, 8, 16, 16, 16, 32, 32, 32, 64, 64 };
static const uint BLOCK_HEIGHT[13] = { 4, 8, 4, 8, 16, 8, 16, 32, 16, 32, 64, 32, 64 };
static const uint SIZE_GROUP[13] = { 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3 };

// The energy class of the token coded at each position of the current transform block. In
// workgroup memory: for a thread-local array this size, CUDA would reserve as much local memory
// for every thread the GPU can run at once, a hundred megabytes and more, for as long as the
// context lives.
groupshared uint g_cache[1024];

static const uint NONE = 0;
static const uint HORZ = 1;
static const uint VERT = 2;
static const uint SPLIT = 3;

// libvpx's vpx_writer, writing bytes into 32-bit words.
struct BoolWriter
{
    uint* buf;
    uint capacity;
    uint pos;
    uint low;
    uint range;
    uint bits;
    bool overflow;

    uint get(uint i)
    {
        return (buf[i / 4] >> ((i % 4) * 8)) & 0xff;
    }

    void set(uint i, uint value)
    {
        uint shift = (i % 4) * 8;
        buf[i / 4] = (buf[i / 4] & ~(0xffu << shift)) | (value << shift);
    }

    [mutating] void push(uint value)
    {
        if (overflow)
            return;
        if (pos >= capacity)
        {
            overflow = true;
            return;
        }
        set(pos, value);
        pos++;
    }

    [mutating] void carry()
    {
        if (overflow)
            return;
        int i = int(pos) - 1;
        while (i >= 0 && get(uint(i)) == 0xff)
        {
            set(uint(i), 0);
            i--;
        }
        if (i >= 0)
            set(uint(i), get(uint(i)) + 1);
    }

    [mutating] void write(bool bit, uint prob)
    {
        uint split = 1 + (((range - 1) * prob) >> 8);
        uint lo = bit ? low + split : low;
        uint rg = bit ? range - split : split;
        uint shift = 7 - firstbithigh(rg);
        rg <<= shift;
        uint total = bits + shift;
        if (total >= 24)
        {
            uint offset = 24 - bits;
            if (((lo << (offset - 1)) & 0x80000000u) != 0)
                carry();
            push((lo >> bits) & 0xff);
            lo <<= offset;
            lo &= 0xffffff;
            lo <<= total - 24;
            bits = total - 8;
        }
        else
        {
            lo <<= shift;
            bits = total;
        }
        low = lo;
        range = rg;
    }

    // Codes the leaf of a tree from its code table, with node probabilities from `probs`.
    [mutating] void write_path(uint length, uint code, uint nodes, uint probs[10])
    {
        for (uint i = 0; i < length; i++)
            write(((code >> i) & 1) != 0, probs[(nodes >> (4 * i)) & 0xf]);
    }

    [mutating] uint finish()
    {
        for (uint i = 0; i < 32; i++)
            write(false, 128);
        if (pos > 0 && (get(pos - 1) & 0xe0) == 0xc0)
            push(0);
        return pos;
    }
};

uint tile_offset(uint index, uint count, uint log2)
{
    return min(((index * ((count + 7) / 8)) >> log2) * 8, count);
}

uint cell(EntropyFrame* f, uint mi_row, uint mi_col)
{
    return f.grid[mi_row * f.mi_cols + mi_col];
}

uint block_size(uint c) { return c & 0xf; }
bool block_skip(uint c) { return ((c >> 4) & 1) != 0; }
uint y_mode(uint c) { return (c >> 8) & 0xf; }
uint uv_mode(uint c) { return (c >> 12) & 0xf; }
uint segment_of(uint c) { return (c >> 16) & 7; }

// Width and height in 8x8 units by block size, BLOCK_4X4 0 to BLOCK_64X64 12.
static const uint W8[13] = { 1, 1, 1, 1, 1, 2, 2, 2, 4, 4, 4, 8, 8 };
static const uint H8[13] = { 1, 1, 1, 1, 2, 1, 2, 4, 2, 4, 8, 4, 8 };
static const uint NO_REFERENCE = 4;

// The segment id the previous map predicts for the block of `size` at (mi_row, mi_col): the
// smallest over the cells it covers inside the frame (vp9e-core's predicted_segment).
uint predicted_segment(EntropyFrame* f, uint mi_row, uint mi_col, uint size)
{
    uint seg = 7;
    for (uint r = mi_row; r < min(mi_row + H8[size], f.mi_rows); r++)
    {
        for (uint c = mi_col; c < min(mi_col + W8[size], f.mi_cols); c++)
            seg = min(seg, segment_of(f.prev_grid[r * f.mi_cols + c]));
    }
    return seg;
}

// Whether the block covering (mi_row, mi_col), coded before, took its predicted id. Blocks are
// aligned to their own size.
bool segment_predicted(EntropyFrame* f, uint mi_row, uint mi_col)
{
    uint c = cell(f, mi_row, mi_col);
    uint size = block_size(c);
    uint row = mi_row - mi_row % H8[size];
    uint col = mi_col - mi_col % W8[size];
    return segment_of(c) == predicted_segment(f, row, col, size);
}

// A segment id by the segment tree: three bits, high first.
void write_segment_tree(inout BoolWriter w, Segments* s, uint id)
{
    w.write((id >> 2) != 0, s.tree_probs[0]);
    w.write(((id >> 1) & 1) != 0, s.tree_probs[1 + (id >> 2)]);
    w.write((id & 1) != 0, s.tree_probs[3 + (id >> 1)]);
}

// The block's segment id (vp9e-core's write_segment_id): on key frames by the tree under a map
// update; on inter frames by the tree, or against the prediction with a temporal update, and not
// at all without an update.
void write_segment_id(inout BoolWriter w, EntropyFrame* f, uint mi_row, uint mi_col,
                      uint tile_start, uint me)
{
    Segments* s = f.segments;
    if (s.enabled == 0 || s.update_map == 0)
        return;
    uint id = segment_of(me);
    if (f.inter != 0 && s.temporal != 0)
    {
        uint predicted = predicted_segment(f, mi_row, mi_col, block_size(me));
        bool above = mi_row > 0 && segment_predicted(f, mi_row - 1, mi_col);
        bool left = mi_col > tile_start && segment_predicted(f, mi_row, mi_col - 1);
        w.write(id == predicted, s.pred_probs[(above ? 1 : 0) + (left ? 1 : 0)]);
        if (id == predicted)
            return;
    }
    write_segment_tree(w, s, id);
}

// Whether the block's segment makes it skip.
bool segment_skips(EntropyFrame* f, uint me)
{
    return f.segments.enabled != 0 && f.segments.skip[segment_of(me)] != 0;
}

// The reference the block's segment fixes, or NO_REFERENCE.
uint segment_reference(EntropyFrame* f, uint me)
{
    return f.segments.enabled != 0 ? f.segments.ref_frame[segment_of(me)] : NO_REFERENCE;
}

// The partition of the square at `level` that yields a block of `size` (partition_to).
uint partition_of(uint level, uint size)
{
    if (size == 3 + 3 * level)
        return NONE;
    if (size == 2 + 3 * level)
        return HORZ;
    if (size == 1 + 3 * level)
        return VERT;
    return SPLIT;
}

// The above and left partition-context bytes of a block size: one bit per square level, set for
// every level larger than the block.
uint above_context_of(uint size)
{
    return (15u << firstbithigh(BLOCK_WIDTH[size] / 4)) & 15;
}

uint left_context_of(uint size)
{
    return (15u << firstbithigh(BLOCK_HEIGHT[size] / 4)) & 15;
}

int* levels_of(EntropyFrame* f, uint plane)
{
    return plane == 0 ? f.levels_y : (plane == 1 ? f.levels_u : f.levels_v);
}

uint* nonzero_of(EntropyFrame* f, uint plane)
{
    return plane == 0 ? f.nonzero_y : (plane == 1 ? f.nonzero_u : f.nonzero_v);
}

// The largest transform of a block size, as a size index from 4x4 (0) to 32x32 (3).
uint max_tx(uint size)
{
    uint m = min(BLOCK_WIDTH[size], BLOCK_HEIGHT[size]);
    return min(firstbithigh(m) - 2, 3u);
}

uint tx_type_of(uint plane, uint tx, uint mode)
{
    // By y_mode: DC 0, V 1, H 2, D45 3, D135 4, D117 5, D153 6, D207 7, D63 8, TM 9, then the
    // inter modes, which use DCT_DCT.
    static const uint MODE_TX_TYPE[14] = { 0, 1, 2, 0, 3, 1, 2, 2, 1, 3, 0, 0, 0, 0 };
    if (plane > 0 || tx == 3)
        return 0;
    return MODE_TX_TYPE[mode];
}

uint token_of(uint magnitude)
{
    if (magnitude <= 4)
        return magnitude;
    if (magnitude <= 6)
        return 5;
    if (magnitude <= 10)
        return 6;
    if (magnitude <= 18)
        return 7;
    if (magnitude <= 34)
        return 8;
    if (magnitude <= 66)
        return 9;
    return 10;
}

// The tokens of one transform block (vp9e-core's write_tokens), with the probabilities of intra
// or inter blocks; returns whether any level is nonzero.
bool write_tokens(inout BoolWriter w, EntropyFrame* f, uint plane, uint x, uint y, uint tx,
                  uint tx_type, uint ctx0, uint inter)
{
    EntropyTables* t = f.tables;
    uint n = 4u << tx;
    uint count = n * n;
    uint stride = plane == 0 ? f.stride_y : f.stride_y / 2;
    int* levels = levels_of(f, plane);
    // The default scan for DCT_DCT and ADST_ADST, the row scan for ADST_DCT, the column scan for
    // DCT_ADST.
    uint kind = tx_type == 1 ? 2 : (tx_type == 2 ? 1 : 0);

    uint eob = 0;
    for (uint c = 0; c < count; c++)
    {
        uint pos = tx == 0 ? t.scan4[kind][c] : (tx == 1 ? t.scan8[kind][c] : (tx == 2 ? t.scan16[kind][c] : t.scan32[c]));
        if (levels[(y + pos / n) * stride + x + pos % n] != 0)
            eob = c + 1;
    }

    // A context reads only positions earlier in the scan, which are set.
    for (uint i = 0; i < count; i++)
        g_cache[i] = 0;
    bool check_eob = true;
    uint ptype = plane > 0 ? 1 : 0;
    for (uint c = 0; c <= min(eob, count - 1); c++)
    {
        uint pos = tx == 0 ? t.scan4[kind][c] : (tx == 1 ? t.scan8[kind][c] : (tx == 2 ? t.scan16[kind][c] : t.scan32[c]));
        uint band = tx == 0 ? t.band4[c] : t.band8plus[c];
        uint ctx = ctx0;
        if (c > 0)
        {
            uint a = tx == 0 ? t.neighbors4[kind][2 * c] : (tx == 1 ? t.neighbors8[kind][2 * c] : (tx == 2 ? t.neighbors16[kind][2 * c] : t.neighbors32[2 * c]));
            uint b = tx == 0 ? t.neighbors4[kind][2 * c + 1] : (tx == 1 ? t.neighbors8[kind][2 * c + 1] : (tx == 2 ? t.neighbors16[kind][2 * c + 1] : t.neighbors32[2 * c + 1]));
            ctx = (1 + g_cache[a] + g_cache[b]) >> 1;
        }
        uint p0 = f.probs.coef[tx][ptype][inter][band][ctx][0];
        uint p1 = f.probs.coef[tx][ptype][inter][band][ctx][1];
        uint p2 = f.probs.coef[tx][ptype][inter][band][ctx][2];
        if (c == eob)
        {
            w.write(false, p0);
            break;
        }
        if (check_eob)
            w.write(true, p0);
        int level = levels[(y + pos / n) * stride + x + pos % n];
        uint magnitude = uint(abs(level));
        uint token = token_of(magnitude);
        uint probs[10];
        probs[0] = p1;
        probs[1] = p2;
        for (uint k = 0; k < 8; k++)
            probs[2 + k] = t.pareto[p2 - 1][k];
        w.write_path(TOKEN_LENGTH[token], TOKEN_BITS[token], TOKEN_NODES[token], probs);
        g_cache[pos] = t.energy_class[token];
        if (token == 0)
        {
            check_eob = false;
            continue;
        }
        if (token >= 5)
        {
            uint cat = token - 5;
            uint extra = magnitude - CAT_BASE[cat];
            uint bits = CAT_BITS[cat];
            for (uint e = 0; e < bits; e++)
                w.write(((extra >> (bits - 1 - e)) & 1) != 0, t.cat_probs[CAT_OFFSET[cat] + e]);
        }
        w.write(level < 0, 128);
        check_eob = true;
    }
    return eob > 0;
}

// The token context of a transform block at 4x4 unit (x4, y4) of a plane, `step` units wide:
// whether the transform blocks above and to the left keep a nonzero level. Units past the frame's
// edge count as zero.
uint nonzero_context(EntropyFrame* f, uint plane, uint x4, uint y4, uint step, uint tile_start)
{
    uint ss = plane > 0 ? 1 : 0;
    uint max_x4 = (f.mi_cols * 2) >> ss;
    uint max_y4 = (f.mi_rows * 2) >> ss;
    uint units = (plane == 0 ? f.stride_y : f.stride_y / 2) / 4;
    uint tile_start4 = (tile_start * 2) >> ss;
    uint* nonzero = nonzero_of(f, plane);
    bool above = false;
    bool left = false;
    for (uint i = 0; i < step; i++)
    {
        if (y4 > 0 && x4 + i < max_x4)
            above = above || nonzero[(y4 - 1) * units + x4 + i] != 0;
        if (x4 > tile_start4 && y4 + i < max_y4)
            left = left || nonzero[(y4 + i) * units + x4 - 1] != 0;
    }
    return (above ? 1 : 0) + (left ? 1 : 0);
}

// The tokens of every transform block of the block in cell `me` that starts inside the frame,
// plane by plane, raster order within each (vp9e-core's write_residual).
void write_residual(inout BoolWriter w, EntropyFrame* f, uint mi_row, uint mi_col, uint tile_start,
                    uint me)
{
    uint size = block_size(me);
    uint y = y_mode(me);
    uint uv = uv_mode(me);
    uint inter = is_inter(me) ? 1 : 0;
    uint luma_tx = min(max_tx(size), f.tx_mode);
    for (uint plane = 0; plane < 3; plane++)
    {
        uint ss = plane > 0 ? 1 : 0;
        uint tx = luma_tx;
        if (plane > 0)
        {
            uint w4 = BLOCK_WIDTH[size];
            uint h4 = BLOCK_HEIGHT[size];
            tx = (w4 < 8 || h4 < 8) ? 0 : min(luma_tx, min(firstbithigh(min(w4, h4) / 2) - 2, 3u));
        }
        uint step = 1u << tx;
        uint w4 = (BLOCK_WIDTH[size] >> ss) / 4;
        uint h4 = (BLOCK_HEIGHT[size] >> ss) / 4;
        uint base_x4 = (mi_col * 2) >> ss;
        uint base_y4 = (mi_row * 2) >> ss;
        uint max_x4 = (f.mi_cols * 2) >> ss;
        uint max_y4 = (f.mi_rows * 2) >> ss;
        uint tx_type = tx_type_of(plane, tx, plane == 0 ? y : uv);
        for (uint dy = 0; dy < h4; dy += step)
        {
            for (uint dx = 0; dx < w4; dx += step)
            {
                uint x4 = base_x4 + dx;
                uint y4 = base_y4 + dy;
                if (x4 >= max_x4 || y4 >= max_y4)
                    continue;
                uint ctx0 = nonzero_context(f, plane, x4, y4, step, tile_start);
                write_tokens(w, f, plane, x4 * 4, y4 * 4, tx, tx_type, ctx0, inter);
            }
        }
    }
}

// An intra mode with a row of nine probabilities.
void write_intra_mode(inout BoolWriter w, uint mode, uint probs[10])
{
    w.write_path(INTRA_MODE_LENGTH[mode], INTRA_MODE_BITS[mode], INTRA_MODE_NODES[mode], probs);
}

// One block of a key frame (vp9e-core's write_intra_frame_block).
void write_intra_frame_block(inout BoolWriter w, EntropyFrame* f, uint mi_row, uint mi_col,
                             uint tile_start)
{
    EntropyTables* t = f.tables;
    uint me = cell(f, mi_row, mi_col);
    bool has_above = mi_row > 0;
    bool has_left = mi_col > tile_start;
    uint above = has_above ? cell(f, mi_row - 1, mi_col) : 0;
    uint left = has_left ? cell(f, mi_row, mi_col - 1) : 0;

    write_segment_id(w, f, mi_row, mi_col, tile_start, me);
    uint ctx = (has_above && block_skip(above) ? 1 : 0) + (has_left && block_skip(left) ? 1 : 0);
    if (!segment_skips(f, me))
        w.write(block_skip(me), f.probs.skip[ctx]);

    uint above_mode = has_above ? y_mode(above) : 0;
    uint left_mode = has_left ? y_mode(left) : 0;
    uint y = y_mode(me);
    uint probs[10];
    for (uint k = 0; k < 9; k++)
        probs[k] = t.kf_y_mode[above_mode][left_mode][k];
    probs[9] = 128;
    write_intra_mode(w, y, probs);
    for (uint k = 0; k < 9; k++)
        probs[k] = t.kf_uv_mode[y][k];
    write_intra_mode(w, uv_mode(me), probs);

    if (!block_skip(me))
        write_residual(w, f, mi_row, mi_col, tile_start, me);
}

// A three-node tree whose leaves are 0, 10, 110 and 111: the motion vector joints and
// fractional bits.
void write_three(inout BoolWriter w, uint leaf, uint p0, uint p1, uint p2)
{
    w.write(leaf != 0, p0);
    if (leaf != 0)
    {
        w.write(leaf != 1, p1);
        if (leaf != 1)
            w.write(leaf == 3, p2);
    }
}

// One nonzero component of a motion vector difference (vp9e-core's mv.rs): sign, magnitude
// class, integer bits, fractional bits and, with use_hp, the eighth-sample bit.
void write_mv_component(inout BoolWriter w, EntropyFrame* f, uint comp, int value, bool use_hp)
{
    EntropyProbs* p = f.probs;
    uint z = uint(abs(value)) - 1;
    // Class 0 covers 0..16, class c from 2 << (c + 2), up to class 10.
    uint c = 0;
    for (uint k = 1; k <= 10; k++)
        if (z >= (2u << (k + 2)))
            c = k;
    uint offset = z - (c == 0 ? 0 : (2u << (c + 2)));
    uint integer = offset >> 3;
    uint fraction = (offset >> 1) & 3;
    uint hp = offset & 1;
    w.write(value < 0, p.mv_sign[comp]);
    uint probs[10];
    for (uint k = 0; k < 10; k++)
        probs[k] = p.mv_classes[comp][k];
    w.write_path(MV_CLASS_LENGTH[c], MV_CLASS_BITS[c], MV_CLASS_NODES[c], probs);
    if (c == 0)
    {
        w.write(integer == 1, p.mv_class0[comp]);
        write_three(w, fraction, p.mv_class0_fp[comp][integer][0], p.mv_class0_fp[comp][integer][1],
                    p.mv_class0_fp[comp][integer][2]);
    }
    else
    {
        for (uint i = 0; i < c; i++)
            w.write(((integer >> i) & 1) != 0, p.mv_bits[comp][i]);
        write_three(w, fraction, p.mv_fp[comp][0], p.mv_fp[comp][1], p.mv_fp[comp][2]);
    }
    if (use_hp)
        w.write(hp == 1, c == 0 ? p.mv_class0_hp[comp] : p.mv_hp[comp]);
}

// One block of an inter frame (vp9e-core's write_inter_frame_block and write_motion): skip,
// intra or inter, then the intra modes, or the reference, the inter mode and NEWMV's difference.
void write_inter_frame_block(inout BoolWriter w, EntropyFrame* f, uint mi_row, uint mi_col,
                             uint tile_start, uint tile_end)
{
    EntropyProbs* p = f.probs;
    uint me = cell(f, mi_row, mi_col);
    bool has_above = mi_row > 0;
    bool has_left = mi_col > tile_start;
    uint above = has_above ? cell(f, mi_row - 1, mi_col) : 0;
    uint left = has_left ? cell(f, mi_row, mi_col - 1) : 0;

    write_segment_id(w, f, mi_row, mi_col, tile_start, me);
    uint ctx = (has_above && block_skip(above) ? 1 : 0) + (has_left && block_skip(left) ? 1 : 0);
    if (!segment_skips(f, me))
        w.write(block_skip(me), p.skip[ctx]);

    // is_inter's context: how many of the neighbors there are intra.
    bool above_intra = !is_inter(above);
    bool left_intra = !is_inter(left);
    uint inter_ctx = 0;
    if (has_above && has_left)
        inter_ctx = above_intra && left_intra ? 3 : (above_intra || left_intra ? 1 : 0);
    else if (has_above || has_left)
        inter_ctx = (has_above ? above_intra : left_intra) ? 2 : 0;
    bool inter = is_inter(me);
    // A segment that fixes the reference implies it.
    bool implied_reference = segment_reference(f, me) != NO_REFERENCE;
    if (!implied_reference)
        w.write(inter, p.is_inter[inter_ctx]);

    uint size = block_size(me);
    if (!inter)
    {
        uint y = y_mode(me);
        uint probs[10];
        for (uint k = 0; k < 9; k++)
            probs[k] = p.y_mode[SIZE_GROUP[size]][k];
        probs[9] = 128;
        write_intra_mode(w, y, probs);
        for (uint k = 0; k < 9; k++)
            probs[k] = p.uv_mode[y][k];
        write_intra_mode(w, uv_mode(me), probs);
    }
    else
    {
        // single_ref_p1's context, every inter neighbor predicting from LAST; then LAST.
        uint above_last = is_inter(above) ? 1 : 0;
        uint left_last = is_inter(left) ? 1 : 0;
        uint ref_ctx = 2;
        if (has_above && has_left)
        {
            if (above_intra && left_intra)
                ref_ctx = 2;
            else if (left_intra)
                ref_ctx = 4 * above_last;
            else if (above_intra)
                ref_ctx = 4 * left_last;
            else
                ref_ctx = 2 * above_last + 2 * left_last;
        }
        else if (has_above || has_left)
        {
            bool intra = has_above ? above_intra : left_intra;
            ref_ctx = intra ? 2 : 4 * (has_above ? above_last : left_last);
        }
        if (!implied_reference)
            w.write(false, p.single_ref[ref_ctx][0]);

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
        MvRefs refs = find_mv_refs(s, mi_row, mi_col, size, tile_start, tile_end);
        // The inter mode tree, ZEROMV first: ZEROMV 0, NEARESTMV 10, NEARMV 110, NEWMV 111.
        uint mode = y_mode(me);
        uint m0 = p.inter_mode[refs.mode_context][0];
        uint m1 = p.inter_mode[refs.mode_context][1];
        uint m2 = p.inter_mode[refs.mode_context][2];
        // A skip segment implies ZEROMV.
        if (!segment_skips(f, me))
        {
            w.write(mode != ZEROMV, m0);
            if (mode != ZEROMV)
            {
                w.write(mode != NEARESTMV, m1);
                if (mode != NEARESTMV)
                    w.write(mode == NEWMV, m2);
            }
        }
        if (mode == NEWMV)
        {
            int2 diff = unpack_mv(f.mvs[mi_row * f.mi_cols + mi_col]) - refs.nearest;
            write_three(w, (diff.y != 0 ? 1 : 0) | (diff.x != 0 ? 2 : 0), p.mv_joints[0],
                        p.mv_joints[1], p.mv_joints[2]);
            if (diff.x != 0)
                write_mv_component(w, f, 0, diff.x, refs.use_hp);
            if (diff.y != 0)
                write_mv_component(w, f, 1, diff.y, refs.use_hp);
        }
    }

    if (!block_skip(me))
        write_residual(w, f, mi_row, mi_col, tile_start, me);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void tile_entropy(uint3 group: SV_GroupID, uniform EntropyParams params)
{
    // Read through the pointer at every use: AMD's Vulkan driver loses stores through a pointer
    // taken from a copy of the struct once anything has been stored.
    EntropyFrame* f = params.frame;
    uint tile = group.x;
    uint tile_row = tile >> f.tile_cols_log2;
    uint tile_col = tile & ((1u << f.tile_cols_log2) - 1);
    uint row_start = tile_offset(tile_row, f.mi_rows, f.tile_rows_log2);
    uint row_end = tile_offset(tile_row + 1, f.mi_rows, f.tile_rows_log2);
    uint col_start = tile_offset(tile_col, f.mi_cols, f.tile_cols_log2);
    uint col_end = tile_offset(tile_col + 1, f.mi_cols, f.tile_cols_log2);

    BoolWriter w;
    w.buf = f.output + tile * (f.capacity / 4);
    w.capacity = f.capacity;
    w.pos = 0;
    w.low = 0;
    w.range = 255;
    w.bits = 0;
    w.overflow = false;
    // The marker bit every decoder checks.
    w.write(false, 128);

    // Each superblock's bits are the bits its symbols shifted into the coder: the difference of
    // the coder's positions, bytes written times 8 plus the bits waiting in the interval.
    uint sb_cols = (f.mi_cols + 7) / 8;
    uint changed = 0;
    uint refined = 0;
    for (uint sb_row = row_start; sb_row < row_end; sb_row += 8)
    {
        for (uint sb_col = col_start; sb_col < col_end; sb_col += 8)
        {
            uint start = w.pos * 8 + w.bits;
            // The partition tree, depth first: children pushed last to first.
            uint stack[16];
            uint top = 0;
            stack[top++] = (3u << 28) | (sb_row << 14) | sb_col;
            while (top > 0)
            {
                uint node = stack[--top];
                uint level = node >> 28;
                uint r = (node >> 14) & 0x3fff;
                uint c = node & 0x3fff;
                if (r >= f.mi_rows || c >= f.mi_cols)
                    continue;
                uint half = (1u << level) >> 1;
                uint partition = partition_of(level, block_size(cell(f, r, c)));
                bool has_rows = r + half < f.mi_rows;
                bool has_cols = c + half < f.mi_cols;
                uint above = r > 0 ? (above_context_of(block_size(cell(f, r - 1, c))) >> level) & 1 : 0;
                uint left = c > col_start ? (left_context_of(block_size(cell(f, r, c - 1))) >> level) & 1 : 0;
                uint ctx = left * 2 + above + level * 4;
                // Inter frames take the frame context's partition probabilities, key frames
                // their own.
                uint p0 = f.inter != 0 ? f.probs.partition[ctx][0] : f.tables.kf_partition[ctx][0];
                uint p1 = f.inter != 0 ? f.probs.partition[ctx][1] : f.tables.kf_partition[ctx][1];
                uint p2 = f.inter != 0 ? f.probs.partition[ctx][2] : f.tables.kf_partition[ctx][2];
                if (has_rows && has_cols)
                {
                    w.write(partition != NONE, p0);
                    if (partition != NONE)
                    {
                        w.write(partition != HORZ, p1);
                        if (partition != HORZ)
                            w.write(partition == SPLIT, p2);
                    }
                }
                else if (has_cols)
                {
                    w.write(partition == SPLIT, p1);
                }
                else if (has_rows)
                {
                    w.write(partition == SPLIT, p2);
                }
                uint blocks = 0;
                uint second = 0;
                if (level == 0 || partition == NONE)
                {
                    blocks = 1;
                }
                else if (partition == HORZ)
                {
                    blocks = has_rows ? 2 : 1;
                    second = ((r + half) << 14) | c;
                }
                else if (partition == VERT)
                {
                    blocks = has_cols ? 2 : 1;
                    second = (r << 14) | (c + half);
                }
                else
                {
                    uint child = (level - 1) << 28;
                    stack[top++] = child | ((r + half) << 14) | (c + half);
                    stack[top++] = child | ((r + half) << 14) | c;
                    stack[top++] = child | (r << 14) | (c + half);
                    stack[top++] = child | (r << 14) | c;
                }
                for (uint b = 0; b < blocks; b++)
                {
                    uint br = b == 0 ? r : (second >> 14);
                    uint bc = b == 0 ? c : (second & 0x3fff);
                    if (f.inter != 0)
                        write_inter_frame_block(w, f, br, bc, col_start, col_end);
                    else
                        write_intra_frame_block(w, f, br, bc, col_start);
                }
            }
            uint bits = w.pos * 8 + w.bits - start;
            uint sb = (sb_row / 8) * sb_cols + sb_col / 8;
            uint kind = f.has_map != 0 && f.inter != 0 ? f.statics[sb] : 0;
            if (kind == 0)
                changed += bits;
            else if (kind == 2)
                refined += bits;
            if (f.has_map != 0)
            {
                // Fresh content, or a refinement from a coarser quantizer; settling keeps it.
                uint history = min(bits, 0xffffffu) << 8;
                if (kind == 0)
                    f.history[sb] = history;
                else if (kind == 2 && f.saved_q[sb] > f.last_q[sb])
                    f.history[sb] = history | f.saved_q[sb];
            }
        }
    }
    uint size = w.finish();
    f.sizes[tile] = w.overflow ? 0xffffffffu : size;
    f.parts[tile * 2] = changed;
    f.parts[tile * 2 + 1] = refined;
}
