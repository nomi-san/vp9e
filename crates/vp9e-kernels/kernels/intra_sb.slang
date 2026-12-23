// Intra coding of a key frame, in squares of 16x16 luma samples. A square is one 16x16 block, or
// 8x8 blocks where it reaches past the frame's edge, each in its largest transforms. One workgroup
// codes a square's luma and another its chroma: neither reads what the other writes.
//
// A dispatch codes one anti-diagonal of squares of every tile column at once. The squares above, to
// the left and above left, all that intra prediction reads, belong to earlier diagonals of the tile
// column: nothing is predicted across a tile column's left edge.
//
// For each block the kernel picks the luma mode and the chroma mode among DC, V, H and TM by the
// sum of absolute differences of predicting the whole block from its edges, then codes its
// transform blocks (lib/tx_block). vp9e-ref's encode_key_frame, given the modes chosen here,
// computes exactly the same levels and reconstruction.
//
// Built for 8-bit and for 10-bit pictures (lib/depth). Mode-info cells are 32-bit words: block size
// in bits 0-3, skip in bit 4, the luma mode in bits 8-11 and the chroma mode in bits 12-15; the
// segment id, in bits 16-18, is 0: key frames here have no segmentation.
//
// For the entropy coder, the kernel also writes a nonzero map: one 32-bit word per 4x4 unit of
// each plane, the word of the transform block covering the unit (lib/tokens), 0 where it keeps no
// nonzero level. That is what a transform block's token context reads, so the coder needs no
// context state of its own, where its tokens end, and how many bool symbols they take.

import transform;
import tx_block;
import sizes16;

struct IntraFrame
{
    // The source, padded and edge-extended, and the reconstruction, a plane each.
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
    // `mi_rows` rows of `mi_cols` cells, each marked as skipped (bit 4) and nothing else before.
    uint* grid;
    // The scans (lib/tx_block's inverse_scan_at).
    uint* scans;
    // Samples per luma row, a multiple of 64; chroma rows have half as many.
    uint stride_y;
    uint mi_rows;
    uint mi_cols;
    uint tile_cols_log2;
    Quantizer quant_y;
    Quantizer quant_uv;
};

struct IntraParams
{
    IntraFrame* frame;
    // The anti-diagonal of squares this dispatch codes, row + column in the tile column, and its
    // first row.
    uint step;
    uint first_row;
};

static groupshared uint g_cost[8];

uint* source_plane(IntraFrame* f, uint plane)
{
    return plane == 0 ? f.source_y : (plane == 1 ? f.source_u : f.source_v);
}

uint* recon_plane(IntraFrame* f, uint plane)
{
    return plane == 0 ? f.recon_y : (plane == 1 ? f.recon_u : f.recon_v);
}

int* levels_plane(IntraFrame* f, uint plane)
{
    return plane == 0 ? f.levels_y : (plane == 1 ? f.levels_u : f.levels_v);
}

uint* nonzero_plane(IntraFrame* f, uint plane)
{
    return plane == 0 ? f.nonzero_y : (plane == 1 ? f.nonzero_u : f.nonzero_v);
}

static const uint MODES[4] = { DC_PRED, V_PRED, H_PRED, TM_PRED };

// Adds to g_cost[m] the sum of absolute differences between the source square at (x, y) and its
// prediction by MODES[m], for each m.
void add_costs(IntraFrame* f, uint plane, uint x, uint y, uint size, bool have_above, bool have_left,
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
        [ForceUnroll]
        for (uint m = 0; m < 4; m++)
            cost[m] += uint(abs(s - predict(MODES[m], i, j, dc)));
    }
    [ForceUnroll]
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

// Codes one transform block: intra prediction, then its residual. Returns whether it keeps a
// nonzero level.
bool code_tx_block(IntraFrame* f, uint plane, uint x, uint y, uint tx_log2, uint mode, bool have_above,
                   bool have_left, uint max_x, uint max_y, uint t)
{
    uint size = 1u << tx_log2;
    uint stride = plane == 0 ? f.stride_y : f.stride_y / 2;
    uint* recon = recon_plane(f, plane);
    load_edges(recon, stride, x, y, size, have_above, have_left, max_x, max_y, t);
    predict_intra(mode, size, dc_value(size, have_above, have_left), t);
    return code_residual(source_plane(f, plane), recon, levels_plane(f, plane),
                         nonzero_plane(f, plane), f.scans, stride,
                         plane == 0 ? f.quant_y : f.quant_uv, x, y, tx_log2,
                         tx_type_of(plane, tx_log2, mode), t);
}

// Codes the luma, or with `CHROMA` both chroma planes, of the block of MI by MI mode-info cells at
// (mi_row, mi_col): decides its mode, one for both chroma planes, and codes its transform blocks.
void code_block<let MI : int, let CHROMA : bool>(IntraFrame* f, uint mi_row, uint mi_col,
                                                 uint tile_start, uint t)
{
    uint size = uint(MI) * (CHROMA ? 4 : 8);
    uint x = mi_col * (CHROMA ? 4 : 8);
    uint y = mi_row * (CHROMA ? 4 : 8);
    uint max_x = f.mi_cols * (CHROMA ? 4 : 8) - 1;
    uint max_y = f.mi_rows * (CHROMA ? 4 : 8) - 1;
    bool have_above = mi_row > 0;
    bool have_left = mi_col > tile_start;
    uint first_plane = CHROMA ? 1 : 0;
    uint last_plane = CHROMA ? 2 : 0;

    clear_costs(t);
    for (uint plane = first_plane; plane <= last_plane; plane++)
        add_costs(f, plane, x, y, size, have_above, have_left, max_x, max_y, t);
    uint mode = best_mode();

    uint tx_log2 = (MI == 2 ? 4 : 3) - (CHROMA ? 1 : 0);
    bool nonzero = false;
    for (uint plane = first_plane; plane <= last_plane; plane++)
    {
        bool any = code_tx_block(f, plane, x, y, tx_log2, mode, have_above, have_left, max_x, max_y,
                                 t);
        nonzero = nonzero || any;
    }

    // The block's cells: the luma's workgroup gives the size and the luma mode, the chroma's the
    // chroma mode, and either clears the skip flag if it keeps a nonzero level.
    if (t < uint(MI * MI))
    {
        uint at = (mi_row + t / uint(MI)) * f.mi_cols + mi_col + t % uint(MI);
        InterlockedOr(f.grid[at], CHROMA ? mode << 12 : (mode << 8) | (MI == 2 ? 6 : 3));
        if (nonzero)
            InterlockedAnd(f.grid[at], ~0x10u);
    }
}

// Codes the luma or the chroma of the 16x16 square at (mi_row, mi_col).
void code_square<let CHROMA : bool>(IntraFrame* f, uint mi_row, uint mi_col, uint tile_start,
                                    uint t)
{
    uint mi_rows = f.mi_rows;
    uint mi_cols = f.mi_cols;
    // The bitstream cannot code a 16x16 block of which half lies outside the frame.
    if (mi_row + 1 < mi_rows && mi_col + 1 < mi_cols)
    {
        code_block<2, CHROMA>(f, mi_row, mi_col, tile_start, t);
        return;
    }
    for (uint i = 0; i < 4; i++)
    {
        uint r = mi_row + i / 2;
        uint c = mi_col + i % 2;
        if (r < mi_rows && c < mi_cols)
            code_block<1, CHROMA>(f, r, c, tile_start, t);
    }
}

// group.x is the square's row from the step's first, group.y its tile column; group.z 0 codes its
// luma, 1 its chroma.
[shader("compute")]
[numthreads(32, 1, 1)]
void intra_sb(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID, uniform IntraParams p)
{
    // Read through the pointer at every use (see entropy_modes).
    IntraFrame* f = p.frame;
    uint t = local.x;
    // The mode-info columns of the tile column (libvpx's get_tile_offset).
    uint sb_cols = (f.mi_cols + 7) / 8;
    uint tile_start = ((group.y * sb_cols) >> f.tile_cols_log2) * 8;
    uint tile_end = min((((group.y + 1) * sb_cols) >> f.tile_cols_log2) * 8, f.mi_cols);
    uint row = p.first_row + group.x;
    uint mi_col = tile_start + (p.step - row) * 2;
    if (mi_col >= tile_end)
        return;
    if (group.z == 0)
        code_square<false>(f, row * 2, mi_col, tile_start, t);
    else
        code_square<true>(f, row * 2, mi_col, tile_start, t);
}
