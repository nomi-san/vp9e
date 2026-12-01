// Entropy coding of a key frame's tiles, one thread per tile: the partition trees, each block's
// skip flag and intra modes, and each transform block's tokens, bool-coded into the tile's slot.
// A port of vp9e-core's tile writer (tile.rs and tokens.rs), whose output it must equal byte for
// byte, with the bool encoder of libvpx's vpx_dsp/bitwriter.h and vpx_dsp/bitwriter.c.
//
// Every context is read from data, not from running state: partition, skip and mode contexts
// from the mode-info grid, token contexts from the nonzero map the intra kernel writes. So every
// tile is coded independently, tile rows included, although VP9's above contexts cross them.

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
};

struct EntropyParams
{
    uint* grid;
    int* levels_y;
    int* levels_u;
    int* levels_v;
    uint* nonzero_y;
    uint* nonzero_u;
    uint* nonzero_v;
    EntropyTables* tables;
    EntropyProbs* probs;
    // `capacity` bytes per tile, tile after tile in raster order.
    uint* output;
    // Each tile's size in bytes, or 0xffffffff where its slot overflowed.
    uint* sizes;
    // Samples per luma row of the level planes, a multiple of 64.
    uint stride_y;
    uint mi_rows;
    uint mi_cols;
    uint tile_cols_log2;
    uint tile_rows_log2;
    // ONLY_4X4 0 to ALLOW_32X32 3.
    uint tx_mode;
    uint capacity;
    uint pad;
};

// INTRA_MODE and TOKEN trees: per leaf, the code length, bit i of the code, and the node of bit
// i in 4-bit fields; generated from the trees in vp9e-core's modes.rs and tokens.rs.
static const uint INTRA_MODE_LENGTH[10] = { 1, 3, 5, 5, 6, 6, 7, 7, 6, 2 };
static const uint INTRA_MODE_BITS[10] = { 0x0, 0x3, 0x7, 0xf, 0x17, 0x37, 0x3f, 0x7f, 0x1f, 0x1 };
static const uint INTRA_MODE_NODES[10] = { 0x0, 0x210, 0x43210, 0x63210, 0x543210, 0x543210,
                                           0x8763210, 0x8763210, 0x763210, 0x10 };
static const uint TOKEN_LENGTH[11] = { 1, 2, 4, 5, 5, 5, 5, 6, 6, 6, 6 };
static const uint TOKEN_BITS[11] = { 0x0, 0x1, 0x3, 0xb, 0x1b, 0x7, 0x17, 0xf, 0x2f, 0x1f, 0x3f };
static const uint TOKEN_NODES[11] = { 0x0, 0x10, 0x3210, 0x43210, 0x43210, 0x65210, 0x65210,
                                      0x875210, 0x875210, 0x975210, 0x975210 };

static const uint CAT_BASE[6] = { 5, 7, 11, 19, 35, 67 };
static const uint CAT_OFFSET[6] = { 0, 1, 3, 6, 10, 15 };
static const uint CAT_BITS[6] = { 1, 2, 3, 4, 5, 14 };

// Block sizes, in libvpx's order, in pixels.
static const uint BLOCK_WIDTH[13] = { 4, 4, 8, 8, 8, 16, 16, 16, 32, 32, 32, 64, 64 };
static const uint BLOCK_HEIGHT[13] = { 4, 8, 4, 8, 16, 8, 16, 32, 16, 32, 64, 32, 64 };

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

uint cell(EntropyParams p, uint mi_row, uint mi_col)
{
    return p.grid[mi_row * p.mi_cols + mi_col];
}

uint block_size(uint c) { return c & 0xf; }
bool block_skip(uint c) { return ((c >> 4) & 1) != 0; }
uint y_mode(uint c) { return (c >> 8) & 0xf; }
uint uv_mode(uint c) { return (c >> 12) & 0xf; }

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

int* levels_of(EntropyParams p, uint plane)
{
    return plane == 0 ? p.levels_y : (plane == 1 ? p.levels_u : p.levels_v);
}

uint* nonzero_of(EntropyParams p, uint plane)
{
    return plane == 0 ? p.nonzero_y : (plane == 1 ? p.nonzero_u : p.nonzero_v);
}

// The largest transform of a block size, as a size index from 4x4 (0) to 32x32 (3).
uint max_tx(uint size)
{
    uint m = min(BLOCK_WIDTH[size], BLOCK_HEIGHT[size]);
    return min(firstbithigh(m) - 2, 3u);
}

uint tx_type_of(uint plane, uint tx, uint mode)
{
    // DC 0, V 1, H 2, D45 3, D135 4, D117 5, D153 6, D207 7, D63 8, TM 9.
    static const uint MODE_TX_TYPE[10] = { 0, 1, 2, 0, 3, 1, 2, 2, 1, 3 };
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

// The tokens of one transform block (vp9e-core's write_tokens); returns whether any level is
// nonzero.
bool write_tokens(inout BoolWriter w, EntropyParams p, uint plane, uint x, uint y, uint tx, uint tx_type,
                  uint ctx0)
{
    EntropyTables* t = p.tables;
    uint n = 4u << tx;
    uint count = n * n;
    uint stride = plane == 0 ? p.stride_y : p.stride_y / 2;
    int* levels = levels_of(p, plane);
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
        uint p0 = p.probs.coef[tx][ptype][0][band][ctx][0];
        uint p1 = p.probs.coef[tx][ptype][0][band][ctx][1];
        uint p2 = p.probs.coef[tx][ptype][0][band][ctx][2];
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
uint nonzero_context(EntropyParams p, uint plane, uint x4, uint y4, uint step, uint tile_start)
{
    uint ss = plane > 0 ? 1 : 0;
    uint max_x4 = (p.mi_cols * 2) >> ss;
    uint max_y4 = (p.mi_rows * 2) >> ss;
    uint units = (plane == 0 ? p.stride_y : p.stride_y / 2) / 4;
    uint tile_start4 = (tile_start * 2) >> ss;
    uint* nonzero = nonzero_of(p, plane);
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

// One block of a key frame (vp9e-core's write_intra_frame_block and write_residual).
void write_block(inout BoolWriter w, EntropyParams p, uint mi_row, uint mi_col, uint tile_start)
{
    EntropyTables* t = p.tables;
    uint me = cell(p, mi_row, mi_col);
    bool has_above = mi_row > 0;
    bool has_left = mi_col > tile_start;
    uint above = has_above ? cell(p, mi_row - 1, mi_col) : 0;
    uint left = has_left ? cell(p, mi_row, mi_col - 1) : 0;

    uint ctx = (has_above && block_skip(above) ? 1 : 0) + (has_left && block_skip(left) ? 1 : 0);
    w.write(block_skip(me), p.probs.skip[ctx]);

    uint above_mode = has_above ? y_mode(above) : 0;
    uint left_mode = has_left ? y_mode(left) : 0;
    uint y = y_mode(me);
    uint uv = uv_mode(me);
    uint probs[10];
    for (uint k = 0; k < 9; k++)
        probs[k] = t.kf_y_mode[above_mode][left_mode][k];
    probs[9] = 128;
    w.write_path(INTRA_MODE_LENGTH[y], INTRA_MODE_BITS[y], INTRA_MODE_NODES[y], probs);
    for (uint k = 0; k < 9; k++)
        probs[k] = t.kf_uv_mode[y][k];
    w.write_path(INTRA_MODE_LENGTH[uv], INTRA_MODE_BITS[uv], INTRA_MODE_NODES[uv], probs);

    if (block_skip(me))
        return;
    uint size = block_size(me);
    uint luma_tx = min(max_tx(size), p.tx_mode);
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
        uint max_x4 = (p.mi_cols * 2) >> ss;
        uint max_y4 = (p.mi_rows * 2) >> ss;
        uint tx_type = tx_type_of(plane, tx, plane == 0 ? y : uv);
        for (uint dy = 0; dy < h4; dy += step)
        {
            for (uint dx = 0; dx < w4; dx += step)
            {
                uint x4 = base_x4 + dx;
                uint y4 = base_y4 + dy;
                if (x4 >= max_x4 || y4 >= max_y4)
                    continue;
                uint ctx0 = nonzero_context(p, plane, x4, y4, step, tile_start);
                write_tokens(w, p, plane, x4 * 4, y4 * 4, tx, tx_type, ctx0);
            }
        }
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
void tile_entropy(uint3 group: SV_GroupID, uniform EntropyParams p)
{
    uint tile = group.x;
    uint tile_row = tile >> p.tile_cols_log2;
    uint tile_col = tile & ((1u << p.tile_cols_log2) - 1);
    uint row_start = tile_offset(tile_row, p.mi_rows, p.tile_rows_log2);
    uint row_end = tile_offset(tile_row + 1, p.mi_rows, p.tile_rows_log2);
    uint col_start = tile_offset(tile_col, p.mi_cols, p.tile_cols_log2);
    uint col_end = tile_offset(tile_col + 1, p.mi_cols, p.tile_cols_log2);

    BoolWriter w;
    w.buf = p.output + tile * (p.capacity / 4);
    w.capacity = p.capacity;
    w.pos = 0;
    w.low = 0;
    w.range = 255;
    w.bits = 0;
    w.overflow = false;
    // The marker bit every decoder checks.
    w.write(false, 128);

    for (uint sb_row = row_start; sb_row < row_end; sb_row += 8)
    {
        for (uint sb_col = col_start; sb_col < col_end; sb_col += 8)
        {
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
                if (r >= p.mi_rows || c >= p.mi_cols)
                    continue;
                uint half = (1u << level) >> 1;
                uint partition = partition_of(level, block_size(cell(p, r, c)));
                bool has_rows = r + half < p.mi_rows;
                bool has_cols = c + half < p.mi_cols;
                uint above = r > 0 ? (above_context_of(block_size(cell(p, r - 1, c))) >> level) & 1 : 0;
                uint left = c > col_start ? (left_context_of(block_size(cell(p, r, c - 1))) >> level) & 1 : 0;
                uint ctx = left * 2 + above + level * 4;
                uint p0 = p.tables.kf_partition[ctx][0];
                uint p1 = p.tables.kf_partition[ctx][1];
                uint p2 = p.tables.kf_partition[ctx][2];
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
                if (level == 0 || partition == NONE)
                {
                    write_block(w, p, r, c, col_start);
                }
                else if (partition == HORZ)
                {
                    write_block(w, p, r, c, col_start);
                    if (has_rows)
                        write_block(w, p, r + half, c, col_start);
                }
                else if (partition == VERT)
                {
                    write_block(w, p, r, c, col_start);
                    if (has_cols)
                        write_block(w, p, r, c + half, col_start);
                }
                else
                {
                    uint child = (level - 1) << 28;
                    stack[top++] = child | ((r + half) << 14) | (c + half);
                    stack[top++] = child | ((r + half) << 14) | c;
                    stack[top++] = child | (r << 14) | (c + half);
                    stack[top++] = child | (r << 14) | c;
                }
            }
        }
    }
    uint size = w.finish();
    p.sizes[tile] = w.overflow ? 0xffffffffu : size;
}
