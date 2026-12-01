// Intra coding of a key frame, one superblock per workgroup. A dispatch codes one anti-diagonal of
// superblocks: every superblock's upper and left neighbours belong to earlier diagonals, which is
// all intra prediction reads, so the frame is coded in wavefront order.
//
// The partition is the host's: each block's size is in the mode-info grid. For each block the
// kernel picks the luma mode and the chroma mode among DC, V, H and TM by the sum of absolute
// differences of predicting the whole block from its edges, then codes every transform block in
// the residual syntax's order: the specification's intra prediction (8.5.1), libvpx's forward
// transform and realtime quantizer, the specification's reconstruction, with levels that would
// break its 16-bit range halved until they conform. vp9e-ref's encode_key_frame, given the modes
// chosen here, computes exactly the same levels and reconstruction.
//
// Samples are 8-bit, four to a 32-bit word. Mode-info cells are 32-bit words: block size in bits
// 0-3 (the host's), skip in bit 4, the luma mode in bits 8-11 and the chroma mode in bits 12-15.
//
// For the entropy coder, the kernel also writes a nonzero map: one 32-bit word per 4x4 unit of
// each plane, set where the transform block covering the unit keeps a nonzero level. That is what
// a transform block's token context reads, so the coder needs no context state of its own.

import transform;

struct IntraFrame
{
    // The source, padded and edge-extended, and the reconstruction: one 8-bit plane each.
    uint* source_y;
    uint* source_u;
    uint* source_v;
    uint* recon_y;
    uint* recon_u;
    uint* recon_v;
    // The coefficient levels, one 32-bit value per sample position.
    int* levels_y;
    int* levels_u;
    int* levels_v;
    // One word per 4x4 unit, `stride / 4` units per row of each plane.
    uint* nonzero_y;
    uint* nonzero_u;
    uint* nonzero_v;
    // `mi_rows` rows of `mi_cols` cells.
    uint* grid;
    // Samples per luma row, a multiple of 64; chroma rows have half as many.
    uint stride_y;
    uint mi_rows;
    uint mi_cols;
    uint sb_cols;
    uint tile_cols_log2;
    // ONLY_4X4 0 to ALLOW_32X32 3.
    uint tx_mode;
    Quantizer quant_y;
    Quantizer quant_uv;
};

struct IntraParams
{
    IntraFrame* frame;
    // The anti-diagonal of superblocks this dispatch codes: row + column.
    uint diagonal;
    uint pad;
};

static const uint DC_PRED = 0;
static const uint V_PRED = 1;
static const uint H_PRED = 2;
static const uint TM_PRED = 9;

static groupshared int g_pred[32 * 32];
// The edges of the block being predicted: above[-1] at index 0, then up to 64 samples.
static groupshared int g_above[65];
static groupshared int g_left[64];
static groupshared uint g_cost[8];

uint* source_plane(IntraFrame f, uint plane)
{
    return plane == 0 ? f.source_y : (plane == 1 ? f.source_u : f.source_v);
}

uint* recon_plane(IntraFrame f, uint plane)
{
    return plane == 0 ? f.recon_y : (plane == 1 ? f.recon_u : f.recon_v);
}

int* levels_plane(IntraFrame f, uint plane)
{
    return plane == 0 ? f.levels_y : (plane == 1 ? f.levels_u : f.levels_v);
}

uint* nonzero_plane(IntraFrame f, uint plane)
{
    return plane == 0 ? f.nonzero_y : (plane == 1 ? f.nonzero_u : f.nonzero_v);
}

// The 8-bit sample at (x, y) of a plane with `stride` samples per row.
int sample(uint* plane, uint stride, uint x, uint y)
{
    return int((plane[y * (stride / 4) + x / 4] >> ((x % 4) * 8)) & 0xff);
}

// Loads the edges of a size x size square at (x, y) of a plane into g_above and g_left, by the
// specification's rules: 127 above and 129 to the left where there is nothing, positions past
// the mode-info-aligned frame clamped to its last column and row.
void load_edges(uint* recon, uint stride, uint x, uint y, uint size, bool have_above, bool have_left,
                uint max_x, uint max_y, uint t)
{
    for (uint i = t; i < size; i += 32)
    {
        g_above[1 + i] = have_above ? sample(recon, stride, min(max_x, x + i), y - 1) : 127;
        g_left[i] = have_left ? sample(recon, stride, x - 1, min(max_y, y + i)) : 129;
    }
    if (t == 0)
    {
        if (have_above && have_left)
            g_above[0] = sample(recon, stride, min(max_x, x - 1), y - 1);
        else
            g_above[0] = have_above ? 129 : 127;
    }
    GroupMemoryBarrierWithGroupSync();
}

// The DC value of a size x size square from the loaded edges (8.5.1).
int dc_value(uint size, bool have_above, bool have_left)
{
    uint log2 = firstbithigh(size);
    int above = 0;
    int left = 0;
    for (uint i = 0; i < size; i++)
    {
        above += g_above[1 + i];
        left += g_left[i];
    }
    if (have_above && have_left)
        return (above + left + int(size)) >> (log2 + 1);
    if (have_left)
        return (left + (1 << (log2 - 1))) >> log2;
    if (have_above)
        return (above + (1 << (log2 - 1))) >> log2;
    return 128;
}

// The prediction of sample (i, j), row i, of a square from the loaded edges.
int predict(uint mode, uint i, uint j, int dc)
{
    if (mode == V_PRED)
        return g_above[1 + j];
    if (mode == H_PRED)
        return g_left[i];
    if (mode == TM_PRED)
        return clamp(g_above[1 + j] + g_left[i] - g_above[0], 0, 255);
    return dc;
}

static const uint MODES[4] = { DC_PRED, V_PRED, H_PRED, TM_PRED };

// Adds to g_cost[m] the sum of absolute differences between the source square at (x, y) and its
// prediction by MODES[m], for each m.
void add_costs(IntraFrame f, uint plane, uint x, uint y, uint size, bool have_above, bool have_left,
               uint max_x, uint max_y, uint t)
{
    uint stride = plane == 0 ? f.stride_y : f.stride_y / 2;
    load_edges(recon_plane(f, plane), stride, x, y, size, have_above, have_left, max_x, max_y, t);
    int dc = dc_value(size, have_above, have_left);
    uint cost[4] = { 0, 0, 0, 0 };
    for (uint k = t; k < size * size; k += 32)
    {
        uint i = k / size;
        uint j = k % size;
        int s = sample(source_plane(f, plane), stride, x + j, y + i);
        for (uint m = 0; m < 4; m++)
            cost[m] += uint(abs(s - predict(MODES[m], i, j, dc)));
    }
    for (uint m = 0; m < 4; m++)
        InterlockedAdd(g_cost[m], cost[m]);
    GroupMemoryBarrierWithGroupSync();
}

// The mode with the lowest cost; ties go to the earlier mode.
uint best_mode()
{
    uint best = 0;
    for (uint m = 1; m < 4; m++)
        if (g_cost[m] < g_cost[best])
            best = m;
    return MODES[best];
}

// Zeroes the costs once every thread has read the previous ones.
void clear_costs(uint t)
{
    GroupMemoryBarrierWithGroupSync();
    if (t < 8)
        g_cost[t] = 0;
    GroupMemoryBarrierWithGroupSync();
}

uint tx_type_of(uint plane, uint tx_log2, uint mode)
{
    if (plane > 0 || tx_log2 == 5)
        return DCT_DCT;
    if (mode == V_PRED)
        return ADST_DCT;
    if (mode == H_PRED)
        return DCT_ADST;
    if (mode == TM_PRED)
        return ADST_ADST;
    return DCT_DCT;
}

// Codes one transform block: prediction, residual, transform, quantization and reconstruction.
// Returns whether it keeps a nonzero level.
bool code_tx_block(IntraFrame f, uint plane, uint x, uint y, uint tx_log2, uint mode, bool have_above,
                   bool have_left, uint max_x, uint max_y, uint t)
{
    uint size = 1u << tx_log2;
    uint stride = plane == 0 ? f.stride_y : f.stride_y / 2;
    uint* recon = recon_plane(f, plane);
    uint* source = source_plane(f, plane);
    Quantizer q = plane == 0 ? f.quant_y : f.quant_uv;
    bool is32 = tx_log2 == 5;
    uint tx_type = tx_type_of(plane, tx_log2, mode);

    load_edges(recon, stride, x, y, size, have_above, have_left, max_x, max_y, t);
    int dc = dc_value(size, have_above, have_left);
    for (uint k = t; k < size * size; k += 32)
    {
        uint i = k / size;
        uint j = k % size;
        int p = predict(mode, i, j, dc);
        g_pred[k] = p;
        g_block[k] = sample(source, stride, x + j, y + i) - p;
    }
    GroupMemoryBarrierWithGroupSync();

    forward_2d(t, size, tx_type);
    for (uint k = t; k < size * size; k += 32)
        g_levels[k] = quantize(g_block[k], is32, q, k == 0 ? 0 : 1);
    GroupMemoryBarrierWithGroupSync();

    bool any = any_level(t, size);
    if (any)
    {
        reconstruct_levels(t, int(tx_log2), tx_type, q);
        any = any_level(t, size);
    }

    int* levels = levels_plane(f, plane);
    for (uint k = t; k < size * size; k += 32)
    {
        uint i = k / size;
        uint j = k % size;
        levels[(y + i) * stride + x + j] = any ? g_levels[k] : 0;
    }
    uint* nonzero = nonzero_plane(f, plane);
    uint units = size / 4;
    for (uint k = t; k < units * units; k += 32)
        nonzero[(y / 4 + k / units) * (stride / 4) + x / 4 + k % units] = any ? 1 : 0;
    // Rows of 4-aligned transform blocks are whole words of the reconstruction.
    uint words = size / 4;
    for (uint k = t; k < size * words; k += 32)
    {
        uint i = k / words;
        uint w = k % words;
        uint packed = 0;
        for (uint b = 0; b < 4; b++)
        {
            uint at = i * size + w * 4 + b;
            int value = g_pred[at] + (any ? g_block[at] : 0);
            packed |= uint(clamp(value, 0, 255)) << (b * 8);
        }
        recon[(y + i) * (stride / 4) + x / 4 + w] = packed;
    }
    AllMemoryBarrierWithGroupSync();
    return any;
}

// The size of a block from its mode-info cell, in 8x8 units, and its largest transform as a
// base-2 logarithm, for the square sizes the host's partitions use.
uint square_mi(uint size)
{
    // BLOCK_8X8 3, BLOCK_16X16 6, BLOCK_32X32 9, BLOCK_64X64 12.
    return 1u << ((size - 3) / 3);
}

void code_block(IntraFrame f, uint mi_row, uint mi_col, uint mi_size, uint tile_start, uint t)
{
    uint size = mi_size * 8;
    bool have_above = mi_row > 0;
    bool have_left = mi_col > tile_start;

    // Modes: luma from the luma plane, chroma from both chroma planes.
    clear_costs(t);
    add_costs(f, 0, mi_col * 8, mi_row * 8, size, have_above, have_left, f.mi_cols * 8 - 1,
              f.mi_rows * 8 - 1, t);
    uint y_mode = best_mode();
    clear_costs(t);
    for (uint plane = 1; plane < 3; plane++)
        add_costs(f, plane, mi_col * 4, mi_row * 4, size / 2, have_above, have_left,
                  f.mi_cols * 4 - 1, f.mi_rows * 4 - 1, t);
    uint uv_mode = best_mode();

    // Transform sizes: the largest the block and the transform mode allow; chroma's fits the
    // chroma block.
    uint luma_log2 = min(min(firstbithigh(size), 5u), f.tx_mode + 2);
    uint chroma_log2 = min(luma_log2, min(firstbithigh(size / 2), 5u));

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
        for (uint ty = 0; ty < extent; ty += step)
        {
            for (uint tx = 0; tx < extent; tx += step)
            {
                uint x = base_x + tx;
                uint y = base_y + ty;
                if (x < limit_x && y < limit_y)
                {
                    bool any = code_tx_block(f, plane, x, y, tx_log2, plane == 0 ? y_mode : uv_mode,
                                             have_above || ty > 0, have_left || tx > 0, limit_x - 1,
                                             limit_y - 1, t);
                    nonzero = nonzero || any;
                }
            }
        }
    }

    // The block's decisions, into every cell it covers inside the frame.
    for (uint k = t; k < mi_size * mi_size; k += 32)
    {
        uint r = mi_row + k / mi_size;
        uint c = mi_col + k % mi_size;
        if (r < f.mi_rows && c < f.mi_cols)
        {
            uint at = r * f.mi_cols + c;
            uint cell = f.grid[at] & 0xf;
            f.grid[at] = cell | (nonzero ? 0 : 0x10) | (y_mode << 8) | (uv_mode << 12);
        }
    }
    AllMemoryBarrierWithGroupSync();
}

[shader("compute")]
[numthreads(32, 1, 1)]
void intra_sb(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID, uniform IntraParams p)
{
    IntraFrame f = p.frame[0];
    uint t = local.x;
    uint first_row = p.diagonal >= f.sb_cols ? p.diagonal - (f.sb_cols - 1) : 0;
    uint sb_row = first_row + group.x;
    uint sb_col = p.diagonal - sb_row;

    // The first mi column of the superblock's tile (libvpx's get_tile_offset).
    uint tile_start = 0;
    for (uint tile = 0; tile < (1u << f.tile_cols_log2); tile++)
    {
        uint start = min(((tile * f.sb_cols) >> f.tile_cols_log2) * 8, f.mi_cols);
        if (start <= sb_col * 8)
            tile_start = start;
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
        uint mi_size = square_mi(f.grid[mi_row * f.mi_cols + mi_col] & 0xf);
        if (mi_row % mi_size == 0 && mi_col % mi_size == 0)
            code_block(f, mi_row, mi_col, mi_size, tile_start, t);
    }
}
