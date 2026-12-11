// The syntax of a frame's tiles, shared by the entropy kernels: the partition trees, each block's
// mode info, and each transform block's tokens, as bool symbols, generic over where the symbols
// go (ISymbols, ICoder): libvpx's bool encoder (vpx_dsp/bitwriter.h and bitwriter.c), a buffer of
// symbols, or a count of them. A port of vp9e-core's tile writer (tile.rs, tokens.rs and mv.rs),
// whose output the coded symbols must equal byte for byte.
//
// Every context is read from data, not from running state: partition, skip, mode and reference
// contexts from the mode-info grid, motion vector candidates from the grid's and the previous
// frame's vectors (lib/mvref), token contexts from the levels and the nonzero map the frame coding
// kernels write, which also holds each transform block's end of block and symbol count
// (lib/tokens). So every tile, and every superblock and transform block within it, can be coded on
// its own, tile rows included, although VP9's above contexts cross them.
//
// Key frames, and inter frames whose inter blocks predict from LAST, in the cells of lib/mvref.

import mvref;
import tokens;

public struct EntropyTables
{
    // Scans and their context neighbors, by transform size; for 4x4 to 16x16 the default scan,
    // the column scan (DCT_ADST) and the row scan (ADST_DCT).
    public uint scan4[3][16];
    public uint scan8[3][64];
    public uint scan16[3][256];
    public uint scan32[1024];
    public uint neighbors4[3][34];
    public uint neighbors8[3][130];
    public uint neighbors16[3][514];
    public uint neighbors32[2050];
    public uint band4[16];
    public uint band8plus[1024];
    public uint pareto[255][8];
    // DCT_VAL_CATEGORY1 to 6, one after the other: 1, 2, 3, 4, 5 and 14 probabilities.
    public uint cat_probs[29];
    public uint energy_class[12];
    public uint kf_y_mode[10][10][9];
    public uint kf_uv_mode[10][9];
    public uint kf_partition[16][3];
    // Inter frames' chroma modes by luma mode, which no header updates.
    public uint uv_mode[10][9];
};

// The slots of the probabilities a frame's compressed header can update, and of each coefficient
// context's Pareto tail (vp9e-core's probs::slot, numbered alike). A symbol coded with one of
// them carries SLOT_CODE + its slot where a probability would go: the frame's table
// (EntropyFrame.probs) holds the probability, and the coders look it up (BoolWriter, entropy_spec)
// once entropy_count has counted the symbols and entropy_choose has filled the table.
public static const uint SLOT_CODE = 256;
// Coefficients, COEF_NODES per context, [tx size][plane type][is inter][band][context]: node 0
// says whether more coefficients follow, 1 whether the token is zero, 2 whether it is one (the
// pivot), 3 to 10 the rest of the token tree (the tail).
public static const uint COEF_NODES = 11;
public static const uint SLOT_SKIP = 4 * 2 * 2 * 6 * 6 * COEF_NODES;
public static const uint SLOT_IS_INTER = SLOT_SKIP + 3;
public static const uint SLOT_SINGLE_REF = SLOT_IS_INTER + 4;
public static const uint SLOT_INTER_MODE = SLOT_SINGLE_REF + 5 * 2;
public static const uint SLOT_Y_MODE = SLOT_INTER_MODE + 7 * 3;
public static const uint SLOT_PARTITION = SLOT_Y_MODE + 4 * 9;
public static const uint SLOT_MV_JOINTS = SLOT_PARTITION + 16 * 3;
// Each motion vector component's, vertical first, MV_COMPONENT apart, at these offsets.
public static const uint SLOT_MV = SLOT_MV_JOINTS + 3;
public static const uint MV_COMPONENT = 33;
public static const uint MV_SIGN = 0;
public static const uint MV_CLASSES = 1;
public static const uint MV_CLASS0 = 11;
public static const uint MV_BITS = 12;
public static const uint MV_CLASS0_FP = 22;
public static const uint MV_FP = 28;
public static const uint MV_CLASS0_HP = 31;
public static const uint MV_HP = 32;
// Transform sizes under TX_MODE_SELECT, the compressed header's order: blocks whose largest is
// 8x8, then 16x16, then 32x32, each [context][node] (1, 2 and 3 nodes).
public static const uint SLOT_TX = SLOT_MV + 2 * MV_COMPONENT;
public static const uint SLOT_TX_16X16 = SLOT_TX + 2;
public static const uint SLOT_TX_32X32 = SLOT_TX_16X16 + 4;
public static const uint SLOTS = SLOT_TX_32X32 + 6;

// The transform mode whose blocks each code their size, up to 32x32: a block's luma size is in
// its cell's bits 5-6, 4x4 (0) to 32x32 (3), but a skipped inter block's, which is the largest
// its size allows.
public static const uint TX_MODE_SELECT = 4;

// The code of a coefficient context's node 0.
public uint coef_code(uint tx, uint plane, uint inter, uint band, uint ctx)
{
    return SLOT_CODE + ((((tx * 2 + plane) * 2 + inter) * 6 + band) * 6 + ctx) * COEF_NODES;
}

// The frame's segmentation: whether it is on, its map update, and what each segment fixes. A
// cell's segment id is in its bits 16-18. The previous frame's cells must hold the decoder's
// segment map, from which an inter frame's ids are predicted: they do when every frame with
// segmentation updates the map and, once one has, every later frame up to the next key frame has
// segmentation.
public struct Segments
{
    public uint enabled;
    public uint update_map;
    // The map update predicts ids from the previous map.
    public uint temporal;
    // Nonzero: the tree's probability for ids 0 to 3 being 2 or 3 is the second of the static
    // map's refresh words (EntropyFrame::refresh), which the frame's quantizer choice wrote
    // (D137), rather than tree_probs[1].
    public uint map_prob;
    public uint tree_probs[7];
    public uint pred_probs[3];
    // Per segment: whether its blocks skip, and their reference, 0 intra or 1 LAST, or 4 where
    // the segment does not fix it.
    public uint skip[8];
    public uint ref_frame[8];
};

public struct EntropyFrame
{
    public uint* grid;
    // Each cell's motion vector, and the previous frame's cells and vectors, read when use_prev
    // is set.
    public uint* mvs;
    public uint* prev_grid;
    public uint* prev_mvs;
    public int* levels_y;
    public int* levels_u;
    public int* levels_v;
    public uint* nonzero_y;
    public uint* nonzero_u;
    public uint* nonzero_v;
    public EntropyTables* tables;
    // The frame's probabilities, a word per slot (SLOTS of them): its updated ones once
    // entropy_choose has run.
    public uint* probs;
    public MvRefTables* mvref;
    public Segments* segments;
    // `capacity` bytes per tile, tile after tile in raster order.
    public uint* output;
    // Each tile's size in bytes, or 0xffffffff where its slot overflowed.
    public uint* sizes;
    // Each superblock's kind after the quantizer choice, raster order over the frame: 0 changed,
    // 2 unchanged and coded (refined), 3 static, and bit 2 set where a changed one is refreshed
    // (D137). Read for an inter frame when has_map is set; otherwise every superblock counts as
    // changed.
    public uint* statics;
    // Per tile, two words: the bits of its changed superblocks, refreshed ones among them, and of
    // its refined ones.
    public uint* parts;
    // With has_map, per superblock: its history (D48): the bits of its last fresh or refinement
    // coding, 24 of them at most, above the quantizer index it refined from, 0 for fresh. Set for
    // the superblocks the frame codes, from their last quantizer before it and after it.
    public uint* history;
    public uint* saved_q;
    public uint* last_q;
    // The parallel path (entropy_modes, entropy_scan, entropy_tokens, then the bool coder of
    // lib/coder): the frame's bool symbols, `symbol_capacity` of them, two a word, the first in
    // the low half, each (prob << 1) | bit, prob a slot's code until entropy_spec looks it up,
    // or 0 where a writer pads its run to whole words, which
    // no other writer then shares; per superblock in tile order (superblock_order), two words of
    // counts, its symbols and its transform blocks, and two of firsts, where they start; three
    // words per transform block, the token writer's jobs; the frame's layout: its symbols, 1 where
    // they and its digits fit and the parallel path codes it, 0 where tile_entropy does, its jobs,
    // then lib/coder's LAYOUT_ words.
    public uint* symbols;
    public uint* counts;
    public uint* firsts;
    public uint* jobs;
    public uint* layout;
    // The bool coder (lib/coder): per tile, TILE_WORDS words of layout; per chunk of
    // `chunk_words` symbol words, and per group of `group_chunks` chunks, RANGES words of spec;
    // per group, its start range and position; per superblock in tile order, the position of its
    // first symbol; and the tiles' digits, a word per byte, `digit_capacity` of them, which
    // gather_tiles clears after each frame.
    public uint* tile_layout;
    public uint* spec;
    public uint* group_spec;
    public uint* group_starts;
    public uint* sb_starts;
    public uint* digits;
    // Samples per luma row of the level planes, a multiple of 64.
    public uint stride_y;
    public uint mi_rows;
    public uint mi_cols;
    public uint tile_cols_log2;
    public uint tile_rows_log2;
    // ONLY_4X4 0 to ALLOW_32X32 3, or TX_MODE_SELECT 4.
    public uint tx_mode;
    public uint capacity;
    // Nonzero for an inter frame, and its motion vector precision.
    public uint inter;
    public uint allow_hp;
    public uint use_prev;
    public uint has_map;
    public uint symbol_capacity;
    public uint chunk_words;
    public uint group_chunks;
    public uint digit_capacity;
    // The chunks and groups the bool coder's buffers have room for.
    public uint chunk_capacity;
    public uint group_capacity;
    public uint pad;
    // With Segments::map_prob: the static map's refresh words, the second the segment tree's
    // probability 1 the frame's quantizer choice made (D137).
    public uint* refresh;
};

// INTRA_MODE and MV_CLASS trees: per leaf, the code length, bit i of the code, and the node of bit
// i in 4-bit fields; generated from the trees in vp9e-core's modes.rs and mv.rs (the TOKEN tree's
// are in lib/tokens).
static const uint INTRA_MODE_LENGTH[10] = { 1, 3, 5, 5, 6, 6, 7, 7, 6, 2 };
static const uint INTRA_MODE_BITS[10] = { 0x0, 0x3, 0x7, 0xf, 0x17, 0x37, 0x3f, 0x7f, 0x1f, 0x1 };
static const uint INTRA_MODE_NODES[10] = { 0x0, 0x210, 0x43210, 0x63210, 0x543210, 0x543210,
                                           0x8763210, 0x8763210, 0x763210, 0x10 };
static const uint MV_CLASS_LENGTH[11] = { 1, 2, 4, 4, 5, 5, 5, 7, 7, 7, 7 };
static const uint MV_CLASS_BITS[11] = { 0x0, 0x1, 0x3, 0xb, 0x7, 0x17, 0xf, 0x1f, 0x5f, 0x3f, 0x7f };
static const uint MV_CLASS_NODES[11] = { 0x0, 0x10, 0x3210, 0x3210, 0x54210, 0x54210, 0x64210,
                                         0x8764210, 0x8764210, 0x9764210, 0x9764210 };

// Block sizes, in libvpx's order, in pixels, and the group whose probabilities code an intra
// block's luma mode in an inter frame.
static const uint BLOCK_WIDTH[13] = { 4, 4, 8, 8, 8, 16, 16, 16, 32, 32, 32, 64, 64 };
static const uint BLOCK_HEIGHT[13] = { 4, 8, 4, 8, 16, 8, 16, 32, 16, 32, 64, 32, 64 };
static const uint SIZE_GROUP[13] = { 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3 };

static const uint NONE = 0;
static const uint HORZ = 1;
static const uint VERT = 2;
static const uint SPLIT = 3;

// Where the syntax's bool symbols go: a bool coder, a buffer of them, or a count.
public interface ISymbols
{
    [mutating] void put(bool bit, uint prob);
}

// What codes a superblock: its bool symbols, and the tokens of each transform block it reaches,
// whose symbols come next, at 4x4 unit (x4, y4) of the plane, in the tile whose 8x8 columns start
// at `tile_start` (which bounds the block's token context: nonzero_context).
public interface ICoder : ISymbols
{
    [mutating] void tokens(EntropyFrame* f, uint plane, uint x4, uint y4, uint tx, uint tx_type,
                           uint tile_start, uint inter);
}

// The leaf of a tree from its code table, with node probabilities from `probs`.
void put_path<W : ISymbols>(inout W w, uint length, uint code, uint nodes, uint probs[10])
{
    for (uint i = 0; i < length; i++)
        w.put(((code >> i) & 1) != 0, probs[(nodes >> (4 * i)) & 0xf]);
}

// The leaf of a tree from its code table, node n coded with slot code `first + n`.
void put_path_at<W : ISymbols>(inout W w, uint length, uint code, uint nodes, uint first)
{
    for (uint i = 0; i < length; i++)
        w.put(((code >> i) & 1) != 0, first + ((nodes >> (4 * i)) & 0xf));
}

// libvpx's vpx_writer, writing bytes into 32-bit words, a slot's code looked up in `table`.
// Tokens it writes in place.
public struct BoolWriter : ICoder
{
    public uint* buf;
    public uint* table;
    public uint capacity;
    public uint pos;
    public uint low;
    public uint range;
    public uint bits;
    public bool overflow;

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

    [mutating] public void put(bool bit, uint code)
    {
        uint prob = code >= SLOT_CODE ? table[code - SLOT_CODE] : code;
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

    [mutating] public void tokens(EntropyFrame* f, uint plane, uint x4, uint y4, uint tx,
                                  uint tx_type, uint tile_start, uint inter)
    {
        uint ctx0 = nonzero_context(f, plane, x4, y4, 1u << tx, tile_start);
        write_tokens(this, f, plane, x4, y4, tx, tx_type, ctx0, inter);
    }

    // The bits coded so far: bytes written times 8 plus the bits waiting in the interval.
    public uint position()
    {
        return pos * 8 + bits;
    }

    [mutating] public uint finish()
    {
        for (uint i = 0; i < 32; i++)
            put(false, 128);
        return close();
    }

    // What finish does after its 32 zero bits, for a caller that coded them itself: the padding
    // that keeps the last byte from reading as a superframe index marker, and the length.
    [mutating] public uint close()
    {
        if (pos > 0 && (get(pos - 1) & 0xe0) == 0xc0)
            push(0);
        return pos;
    }
};

public uint tile_offset(uint index, uint count, uint log2)
{
    return min(((index * ((count + 7) / 8)) >> log2) * 8, count);
}

uint block_size(uint c) { return c & 0xf; }
bool block_skip(uint c) { return ((c >> 4) & 1) != 0; }
uint y_mode(uint c) { return (c >> 8) & 0xf; }
uint uv_mode(uint c) { return (c >> 12) & 0xf; }
public uint segment_of(uint c) { return (c >> 16) & 7; }

// Width and height in 8x8 units by block size, BLOCK_4X4 0 to BLOCK_64X64 12.
static const uint W8[13] = { 1, 1, 1, 1, 1, 2, 2, 2, 4, 4, 4, 8, 8 };
static const uint H8[13] = { 1, 1, 1, 1, 2, 1, 2, 4, 2, 4, 8, 4, 8 };
public static const uint NO_REFERENCE = 4;

// What the walk reads but the probability tables (EntropyTables): the frame's cells and vectors
// and the candidates' tables (IMvGrid), the previous frame's segment ids, the frame's scalars and
// its segmentation; from the frame's buffers (FrameInfo), or from a copy of what a superblock reads
// (entropy_modes).
public interface IModeInfo : IMvGrid
{
    uint prev_segment(uint row, uint col);
    uint rows();
    uint cols();
    bool inter_frame();
    uint tx_mode();
    bool use_prev();
    bool allow_hp();
    // Whether the block in cell `me` skips by its segment, and the reference its segment fixes,
    // or NO_REFERENCE.
    bool segment_skips(uint me);
    uint segment_reference(uint me);
    // Whether blocks code their segment ids, and whether against the previous map's.
    bool codes_segments();
    bool predicts_segments();
    // The prediction's probabilities by context, the tree's by node, and the tree's second node's
    // for ids 0 to 3, which a static map's refresh word can replace (D137).
    uint pred_prob(uint ctx);
    uint tree_prob(uint node);
    uint second_prob();
}

// IModeInfo from the frame's buffers, their pointers and the frame's scalars read once, one at a
// time through the frame's pointer. (AMD's Vulkan driver loses stores through pointers taken from
// a copy of the whole frame struct; nothing is stored through these.)
public struct FrameInfo : IModeInfo
{
    uint* grid;
    uint* mvs;
    uint* prev_grid;
    uint* prev_mvs;
    MvRefTables* mvref;
    Segments* segments;
    uint* refresh;
    uint mi_rows;
    uint mi_cols;
    uint inter;
    uint tx;
    uint prev;
    uint hp;
    uint seg_enabled;
    uint seg_update;
    uint seg_temporal;
    uint seg_map_prob;

    public uint cell(uint row, uint col) { return grid[row * mi_cols + col]; }
    public uint mv(uint row, uint col) { return mvs[row * mi_cols + col]; }
    public uint prev_cell(uint row, uint col) { return prev_grid[row * mi_cols + col]; }
    public uint prev_mv(uint row, uint col) { return prev_mvs[row * mi_cols + col]; }
    public int2 search(uint size, uint i)
    {
        return int2(mvref.search[size][i][0], mvref.search[size][i][1]);
    }
    public uint mode_2_counter(uint mode) { return mvref.mode_2_counter[mode]; }
    public uint counter_to_context(uint counter) { return mvref.counter_to_context[counter]; }
    public uint prev_segment(uint row, uint col)
    {
        return segment_of(prev_grid[row * mi_cols + col]);
    }
    public uint rows() { return mi_rows; }
    public uint cols() { return mi_cols; }
    public bool inter_frame() { return inter != 0; }
    public uint tx_mode() { return tx; }
    public bool use_prev() { return prev != 0; }
    public bool allow_hp() { return hp != 0; }
    public bool segment_skips(uint me)
    {
        return seg_enabled != 0 && segments.skip[segment_of(me)] != 0;
    }
    public uint segment_reference(uint me)
    {
        return seg_enabled != 0 ? segments.ref_frame[segment_of(me)] : NO_REFERENCE;
    }
    public bool codes_segments() { return seg_enabled != 0 && seg_update != 0; }
    public bool predicts_segments() { return inter != 0 && seg_temporal != 0; }
    public uint pred_prob(uint ctx) { return segments.pred_probs[ctx]; }
    public uint tree_prob(uint node) { return segments.tree_probs[node]; }
    public uint second_prob() { return seg_map_prob != 0 ? refresh[1] : segments.tree_probs[1]; }
};

// The frame's FrameInfo.
public FrameInfo frame_info(EntropyFrame* f)
{
    FrameInfo g;
    g.grid = f.grid;
    g.mvs = f.mvs;
    g.prev_grid = f.prev_grid;
    g.prev_mvs = f.prev_mvs;
    g.mvref = f.mvref;
    g.segments = f.segments;
    g.refresh = f.refresh;
    g.mi_rows = f.mi_rows;
    g.mi_cols = f.mi_cols;
    g.inter = f.inter;
    g.tx = f.tx_mode;
    g.prev = f.use_prev;
    g.hp = f.allow_hp;
    g.seg_enabled = f.segments.enabled;
    g.seg_update = f.segments.update_map;
    g.seg_temporal = f.segments.temporal;
    g.seg_map_prob = f.segments.map_prob;
    return g;
}

// The segment id the previous map predicts for the block of `size` at (mi_row, mi_col): the
// smallest over the cells it covers inside the frame (vp9e-core's predicted_segment).
uint predicted_segment<G : IModeInfo>(G g, uint mi_row, uint mi_col, uint size)
{
    uint rows = g.rows();
    uint cols = g.cols();
    uint seg = 7;
    for (uint r = mi_row; r < min(mi_row + H8[size], rows); r++)
    {
        for (uint c = mi_col; c < min(mi_col + W8[size], cols); c++)
            seg = min(seg, g.prev_segment(r, c));
    }
    return seg;
}

// Whether the block covering (mi_row, mi_col), coded before, took its predicted id. Blocks are
// aligned to their own size.
bool segment_predicted<G : IModeInfo>(G g, uint mi_row, uint mi_col)
{
    uint c = g.cell(mi_row, mi_col);
    uint size = block_size(c);
    uint row = mi_row - mi_row % H8[size];
    uint col = mi_col - mi_col % W8[size];
    return segment_of(c) == predicted_segment(g, row, col, size);
}

// A segment id by the segment tree: three bits, high first.
void write_segment_tree<W : ISymbols, G : IModeInfo>(inout W w, G g, uint id)
{
    w.put((id >> 2) != 0, g.tree_prob(0));
    w.put(((id >> 1) & 1) != 0, (id >> 2) == 0 ? g.second_prob() : g.tree_prob(2));
    w.put((id & 1) != 0, g.tree_prob(3 + (id >> 1)));
}

// The block's segment id (vp9e-core's write_segment_id): on key frames by the tree under a map
// update; on inter frames by the tree, or against the prediction with a temporal update, and not
// at all without an update.
void write_segment_id<W : ISymbols, G : IModeInfo>(inout W w, G g, uint mi_row, uint mi_col,
                                                   uint tile_start, uint me)
{
    if (!g.codes_segments())
        return;
    uint id = segment_of(me);
    if (g.predicts_segments())
    {
        uint predicted = predicted_segment(g, mi_row, mi_col, block_size(me));
        bool above = mi_row > 0 && segment_predicted(g, mi_row - 1, mi_col);
        bool left = mi_col > tile_start && segment_predicted(g, mi_row, mi_col - 1);
        w.put(id == predicted, g.pred_prob((above ? 1 : 0) + (left ? 1 : 0)));
        if (id == predicted)
            return;
    }
    write_segment_tree(w, g, id);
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

public uint* nonzero_of(EntropyFrame* f, uint plane)
{
    return plane == 0 ? f.nonzero_y : (plane == 1 ? f.nonzero_u : f.nonzero_v);
}

// The largest transform of a block size, as a size index from 4x4 (0) to 32x32 (3).
uint max_tx(uint size)
{
    uint m = min(BLOCK_WIDTH[size], BLOCK_HEIGHT[size]);
    return min(firstbithigh(m) - 2, 3u);
}

// The luma transform size of the block in cell `c`, 4x4 (0) to 32x32 (3): under TX_MODE_SELECT
// its cell's, or the largest its size allows where it is an inter block that skips (libvpx's
// read_tx_size); otherwise the largest its size and the mode allow.
uint luma_tx_of(uint tx_mode, uint c)
{
    uint size = block_size(c);
    if (tx_mode == TX_MODE_SELECT)
        return is_inter(c) && block_skip(c) ? max_tx(size) : (c >> 5) & 3;
    return min(max_tx(size), tx_mode);
}

// A block's transform size under TX_MODE_SELECT (libvpx's write_selected_tx_size), with the
// context of get_tx_size_context: a neighbour that skips counts as the block's largest, and a
// missing one as the other.
void write_tx_size<W : ISymbols>(inout W w, uint me, uint above, uint left, bool has_above,
                                 bool has_left)
{
    uint largest = max_tx(block_size(me));
    uint above_ctx = has_above && !block_skip(above) ? (above >> 5) & 3 : largest;
    uint left_ctx = has_left && !block_skip(left) ? (left >> 5) & 3 : largest;
    if (!has_left)
        left_ctx = above_ctx;
    if (!has_above)
        above_ctx = left_ctx;
    uint ctx = above_ctx + left_ctx > largest ? 1 : 0;
    uint first = largest == 1 ? SLOT_TX + ctx
                              : (largest == 2 ? SLOT_TX_16X16 + 2 * ctx : SLOT_TX_32X32 + 3 * ctx);
    uint tx = (me >> 5) & 3;
    w.put(tx != 0, SLOT_CODE + first);
    if (tx != 0 && largest >= 2)
    {
        w.put(tx != 1, SLOT_CODE + first + 1);
        if (tx != 1 && largest >= 3)
            w.put(tx != 2, SLOT_CODE + first + 2);
    }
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

// The energy class of a level's token, which the contexts of later places read.
uint energy_of(EntropyTables* t, int level)
{
    return t.energy_class[token_of(uint(abs(level)))];
}

// The tokens of the transform block at 4x4 unit (x4, y4) of a plane (vp9e-core's write_tokens),
// with the probabilities of intra or inter blocks; returns whether any level is nonzero. A context
// reads the energy classes of two places earlier in the scan, which this block has coded: of
// their levels' tokens.
public bool write_tokens<W : ISymbols>(inout W w, EntropyFrame* f, uint plane, uint x4, uint y4,
                                      uint tx, uint tx_type, uint ctx0, uint inter)
{
    EntropyTables* t = f.tables;
    uint x = x4 * 4;
    uint y = y4 * 4;
    uint n = 4u << tx;
    uint count = n * n;
    uint stride = plane == 0 ? f.stride_y : f.stride_y / 2;
    int* levels = levels_of(f, plane);
    // The default scan for DCT_DCT and ADST_ADST, the row scan for ADST_DCT, the column scan for
    // DCT_ADST.
    uint kind = tx_type == 1 ? 2 : (tx_type == 2 ? 1 : 0);

    // The frame coding kernels keep the block's end of block in its units of the nonzero map.
    uint eob = nonzero_of(f, plane)[(y / 4) * (stride / 4) + x / 4] & EOB_MASK;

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
            ctx = (1 + energy_of(t, levels[(y + a / n) * stride + x + a % n])
                   + energy_of(t, levels[(y + b / n) * stride + x + b % n])) >> 1;
        }
        uint code = coef_code(tx, ptype, inter, band, ctx);
        if (c == eob)
        {
            w.put(false, code);
            break;
        }
        if (check_eob)
            w.put(true, code);
        int level = levels[(y + pos / n) * stride + x + pos % n];
        uint magnitude = uint(abs(level));
        uint token = token_of(magnitude);
        // The token tree's nodes are the context's from node 1 on: zero, one, then the tail.
        put_path_at(w, TOKEN_LENGTH[token], TOKEN_BITS[token], TOKEN_NODES[token], code + 1);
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
                w.put(((extra >> (bits - 1 - e)) & 1) != 0, t.cat_probs[CAT_OFFSET[cat] + e]);
        }
        w.put(level < 0, 128);
        check_eob = true;
    }
    return eob > 0;
}

// The token context of a transform block at 4x4 unit (x4, y4) of a plane, `step` units wide:
// whether the transform blocks above and to the left keep a nonzero level. Units past the frame's
// edge count as zero.
public uint nonzero_context(EntropyFrame* f, uint plane, uint x4, uint y4, uint step, uint tile_start)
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
void write_residual<C : ICoder, G : IModeInfo>(inout C w, G g, EntropyFrame* f, uint mi_row,
                                               uint mi_col, uint tile_start, uint me)
{
    uint size = block_size(me);
    uint y = y_mode(me);
    uint uv = uv_mode(me);
    uint inter = is_inter(me) ? 1 : 0;
    uint luma_tx = luma_tx_of(g.tx_mode(), me);
    uint mi_rows = g.rows();
    uint mi_cols = g.cols();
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
        uint max_x4 = (mi_cols * 2) >> ss;
        uint max_y4 = (mi_rows * 2) >> ss;
        uint tx_type = tx_type_of(plane, tx, plane == 0 ? y : uv);
        for (uint dy = 0; dy < h4; dy += step)
        {
            for (uint dx = 0; dx < w4; dx += step)
            {
                uint x4 = base_x4 + dx;
                uint y4 = base_y4 + dy;
                if (x4 >= max_x4 || y4 >= max_y4)
                    continue;
                w.tokens(f, plane, x4, y4, tx, tx_type, tile_start, inter);
            }
        }
    }
}

// An intra mode with a row of nine probabilities.
void write_intra_mode<W : ISymbols>(inout W w, uint mode, uint probs[10])
{
    put_path(w, INTRA_MODE_LENGTH[mode], INTRA_MODE_BITS[mode], INTRA_MODE_NODES[mode], probs);
}

// One block of a key frame (vp9e-core's write_intra_frame_block).
void write_intra_frame_block<W : ISymbols, G : IModeInfo>(inout W w, G g, EntropyFrame* f,
                                                          uint mi_row, uint mi_col, uint tile_start)
{
    EntropyTables* t = f.tables;
    uint me = g.cell(mi_row, mi_col);
    bool has_above = mi_row > 0;
    bool has_left = mi_col > tile_start;
    uint above = has_above ? g.cell(mi_row - 1, mi_col) : 0;
    uint left = has_left ? g.cell(mi_row, mi_col - 1) : 0;

    write_segment_id(w, g, mi_row, mi_col, tile_start, me);
    uint ctx = (has_above && block_skip(above) ? 1 : 0) + (has_left && block_skip(left) ? 1 : 0);
    if (!g.segment_skips(me))
        w.put(block_skip(me), SLOT_CODE + SLOT_SKIP + ctx);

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

}

// A three-node tree whose leaves are 0, 10, 110 and 111: the motion vector joints and
// fractional bits.
void write_three<W : ISymbols>(inout W w, uint leaf, uint p0, uint p1, uint p2)
{
    w.put(leaf != 0, p0);
    if (leaf != 0)
    {
        w.put(leaf != 1, p1);
        if (leaf != 1)
            w.put(leaf == 3, p2);
    }
}

// One nonzero component of a motion vector difference (vp9e-core's mv.rs): sign, magnitude
// class, integer bits, fractional bits and, with use_hp, the eighth-sample bit.
void write_mv_component<W : ISymbols>(inout W w, EntropyFrame* f, uint comp, int value, bool use_hp)
{
    uint at = SLOT_CODE + SLOT_MV + comp * MV_COMPONENT;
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
    w.put(value < 0, at + MV_SIGN);
    put_path_at(w, MV_CLASS_LENGTH[c], MV_CLASS_BITS[c], MV_CLASS_NODES[c], at + MV_CLASSES);
    if (c == 0)
    {
        w.put(integer == 1, at + MV_CLASS0);
        uint fp = at + MV_CLASS0_FP + 3 * integer;
        write_three(w, fraction, fp, fp + 1, fp + 2);
    }
    else
    {
        for (uint i = 0; i < c; i++)
            w.put(((integer >> i) & 1) != 0, at + MV_BITS + i);
        write_three(w, fraction, at + MV_FP, at + MV_FP + 1, at + MV_FP + 2);
    }
    if (use_hp)
        w.put(hp == 1, at + (c == 0 ? MV_CLASS0_HP : MV_HP));
}

// One block of an inter frame (vp9e-core's write_inter_frame_block and write_motion): skip,
// intra or inter, then the intra modes, or the reference, the inter mode and NEWMV's difference.
void write_inter_frame_block<W : ISymbols, G : IModeInfo>(inout W w, G g, EntropyFrame* f,
                                                          uint mi_row, uint mi_col,
                                                          uint tile_start, uint tile_end)
{
    uint me = g.cell(mi_row, mi_col);
    bool has_above = mi_row > 0;
    bool has_left = mi_col > tile_start;
    uint above = has_above ? g.cell(mi_row - 1, mi_col) : 0;
    uint left = has_left ? g.cell(mi_row, mi_col - 1) : 0;

    write_segment_id(w, g, mi_row, mi_col, tile_start, me);
    uint ctx = (has_above && block_skip(above) ? 1 : 0) + (has_left && block_skip(left) ? 1 : 0);
    if (!g.segment_skips(me))
        w.put(block_skip(me), SLOT_CODE + SLOT_SKIP + ctx);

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
    bool implied_reference = g.segment_reference(me) != NO_REFERENCE;
    if (!implied_reference)
        w.put(inter, SLOT_CODE + SLOT_IS_INTER + inter_ctx);
    // libvpx's read_tx_size: blocks of 8x8 and larger, which every block here is, but inter
    // blocks that skip.
    if (g.tx_mode() == TX_MODE_SELECT && (!inter || !block_skip(me)))
        write_tx_size(w, me, above, left, has_above, has_left);

    uint size = block_size(me);
    if (!inter)
    {
        uint y = y_mode(me);
        put_path_at(w, INTRA_MODE_LENGTH[y], INTRA_MODE_BITS[y], INTRA_MODE_NODES[y],
                    SLOT_CODE + SLOT_Y_MODE + 9 * SIZE_GROUP[size]);
        uint probs[10];
        for (uint k = 0; k < 9; k++)
            probs[k] = f.tables.uv_mode[y][k];
        probs[9] = 128;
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
            w.put(false, SLOT_CODE + SLOT_SINGLE_REF + 2 * ref_ctx);

        MvRefs refs = find_mv_refs_in(g, g.rows(), g.cols(), g.use_prev(), g.allow_hp(), mi_row,
                                      mi_col, size, tile_start, tile_end);
        // The inter mode tree, ZEROMV first: ZEROMV 0, NEARESTMV 10, NEARMV 110, NEWMV 111.
        uint mode = y_mode(me);
        uint m0 = SLOT_CODE + SLOT_INTER_MODE + 3 * refs.mode_context;
        uint m1 = m0 + 1;
        uint m2 = m0 + 2;
        // A skip segment implies ZEROMV.
        if (!g.segment_skips(me))
        {
            w.put(mode != ZEROMV, m0);
            if (mode != ZEROMV)
            {
                w.put(mode != NEARESTMV, m1);
                if (mode != NEARESTMV)
                    w.put(mode == NEWMV, m2);
            }
        }
        if (mode == NEWMV)
        {
            int2 diff = unpack_mv(g.mv(mi_row, mi_col)) - refs.nearest;
            uint joints = SLOT_CODE + SLOT_MV_JOINTS;
            write_three(w, (diff.y != 0 ? 1 : 0) | (diff.x != 0 ? 2 : 0), joints, joints + 1,
                        joints + 2);
            if (diff.x != 0)
                write_mv_component(w, f, 0, diff.x, refs.use_hp);
            if (diff.y != 0)
                write_mv_component(w, f, 1, diff.y, refs.use_hp);
        }
    }

}


// One block (vp9e-core's write_block): its mode info and, unless it skips, its residual.
void write_block<C : ICoder, G : IModeInfo>(inout C w, G g, EntropyFrame* f, uint mi_row,
                                            uint mi_col, uint tile_start, uint tile_end)
{
    uint me = g.cell(mi_row, mi_col);
    if (g.inter_frame())
        write_inter_frame_block(w, g, f, mi_row, mi_col, tile_start, tile_end);
    else
        write_intra_frame_block(w, g, f, mi_row, mi_col, tile_start);
    if (!block_skip(me))
        write_residual(w, g, f, mi_row, mi_col, tile_start, me);
}

// The superblock at 8x8 cell (sb_row, sb_col) of a tile that spans columns [col_start, col_end):
// its partition tree, depth first, and each block's mode info and residual (vp9e-core's
// write_partition), its cells read through `g`.
public void write_superblock<C : ICoder, G : IModeInfo>(inout C w, G g, EntropyFrame* f,
                                                        uint sb_row, uint sb_col, uint col_start,
                                                        uint col_end)
{
    uint mi_rows = g.rows();
    uint mi_cols = g.cols();
    bool inter = g.inter_frame();
    // The partition tree, depth first in Z order, walked from node to node without a stack: a
    // split node's first child comes next; after any other node, its next sibling, or its
    // parent's, and so on up. A node at `level` spans 1 << level cells.
    uint level = 3;
    uint r = sb_row;
    uint c = sb_col;
    while (true)
    {
        bool split = false;
        // Nodes past the frame's edges code nothing.
        if (r < mi_rows && c < mi_cols)
        {
            uint half = (1u << level) >> 1;
            uint partition = partition_of(level, block_size(g.cell(r, c)));
            bool has_rows = r + half < mi_rows;
            bool has_cols = c + half < mi_cols;
            uint above = r > 0 ? (above_context_of(block_size(g.cell(r - 1, c))) >> level) & 1
                               : 0;
            uint left = c > col_start
                            ? (left_context_of(block_size(g.cell(r, c - 1))) >> level) & 1
                            : 0;
            uint ctx = left * 2 + above + level * 4;
            // Inter frames take the frame's partition probabilities, key frames their own.
            uint first = SLOT_CODE + SLOT_PARTITION + 3 * ctx;
            uint p0 = inter ? first : f.tables.kf_partition[ctx][0];
            uint p1 = inter ? first + 1 : f.tables.kf_partition[ctx][1];
            uint p2 = inter ? first + 2 : f.tables.kf_partition[ctx][2];
            if (has_rows && has_cols)
            {
                w.put(partition != NONE, p0);
                if (partition != NONE)
                {
                    w.put(partition != HORZ, p1);
                    if (partition != HORZ)
                        w.put(partition == SPLIT, p2);
                }
            }
            else if (has_cols)
            {
                w.put(partition == SPLIT, p1);
            }
            else if (has_rows)
            {
                w.put(partition == SPLIT, p2);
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
                split = true;
            }
            for (uint b = 0; b < blocks; b++)
            {
                uint br = b == 0 ? r : (second >> 14);
                uint bc = b == 0 ? c : (second & 0x3fff);
                write_block(w, g, f, br, bc, col_start, col_end);
            }
        }
        if (split)
        {
            level--;
            continue;
        }
        // The next sibling, right and then down and back left; after the fourth, the parent's.
        while (level < 3)
        {
            uint size = 1u << level;
            if ((c & size) == 0)
            {
                c += size;
                break;
            }
            c -= size;
            if ((r & size) == 0)
            {
                r += size;
                break;
            }
            r -= size;
            level++;
        }
        if (level == 3)
            break;
    }
}

// The 8x8 cells a tile spans: rows [x, y), columns [z, w).
public uint4 tile_bounds(EntropyFrame* f, uint tile)
{
    uint tile_row = tile >> f.tile_cols_log2;
    uint tile_col = tile & ((1u << f.tile_cols_log2) - 1);
    return uint4(tile_offset(tile_row, f.mi_rows, f.tile_rows_log2),
                 tile_offset(tile_row + 1, f.mi_rows, f.tile_rows_log2),
                 tile_offset(tile_col, f.mi_cols, f.tile_cols_log2),
                 tile_offset(tile_col + 1, f.mi_cols, f.tile_cols_log2));
}

// The tile of the superblock at 8x8 cell (mi_row, mi_col): the last tile row and column starting
// at or before it, as empty tiles start where the next one does.
public uint tile_of(EntropyFrame* f, uint mi_row, uint mi_col)
{
    // The fields are read before the loops: where Slang reads one in a loop and again after it,
    // through the address it took in the loop, AMD's Vulkan driver has read 0 after the loop.
    uint rows_log2 = f.tile_rows_log2;
    uint cols_log2 = f.tile_cols_log2;
    uint mi_rows = f.mi_rows;
    uint mi_cols = f.mi_cols;
    uint tile_row = 0;
    while (tile_row + 1 < (1u << rows_log2) && tile_offset(tile_row + 1, mi_rows, rows_log2) <= mi_row)
        tile_row++;
    uint tile_col = 0;
    while (tile_col + 1 < (1u << cols_log2) && tile_offset(tile_col + 1, mi_cols, cols_log2) <= mi_col)
        tile_col++;
    return (tile_row << cols_log2) | tile_col;
}

// The place of the superblock at 8x8 cell (mi_row, mi_col) in the frame's tile order: tile after
// tile, raster order within each, as the tiles' bytes follow one another.
public uint superblock_order(EntropyFrame* f, uint mi_row, uint mi_col)
{
    uint4 b = tile_bounds(f, tile_of(f, mi_row, mi_col));
    uint sb_cols = (f.mi_cols + 7) / 8;
    uint rows = (b.y - b.x + 7) / 8;
    uint cols = (b.w - b.z + 7) / 8;
    // The tile rows above, the tiles to the left in this row, then raster order in this tile.
    return (b.x / 8) * sb_cols + rows * (b.z / 8) + ((mi_row - b.x) / 8) * cols + (mi_col - b.z) / 8;
}

// A coded superblock's `bits`, in raster order `sb`: its share of the tile's bits of changed and
// of refined superblocks and, with a static map, its history (D47, D48).
public void account(EntropyFrame* f, uint sb, uint bits, inout uint changed, inout uint refined)
{
    uint kind = account_history(f, sb, bits);
    if (kind == 0)
        changed += bits;
    else if (kind == 2)
        refined += bits;
}

// With a static map, the history of a coded superblock's `bits`, in raster order `sb`. Returns
// its kind: 0 changed, 2 refined, whose bits the tile's parts take, or 3 static.
public uint account_history(EntropyFrame* f, uint sb, uint bits)
{
    // Bit 2, a refreshed superblock (D137), counts as changed: fresh content.
    uint kind = (f.has_map != 0 && f.inter != 0 ? f.statics[sb] : 0) & 3;
    if (f.has_map != 0)
    {
        // Fresh content, or a refinement from a coarser quantizer; settling keeps it.
        uint history = min(bits, 0xffffffu) << 8;
        if (kind == 0)
            f.history[sb] = history;
        else if (kind == 2 && f.saved_q[sb] > f.last_q[sb])
            f.history[sb] = history | f.saved_q[sb];
    }
    return kind;
}
