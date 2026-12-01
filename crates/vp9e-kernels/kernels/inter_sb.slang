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
// Mode-info cells are intra_sb's, the luma mode numbered as lib/mvref describes. The kernel writes
// back every cell a block covers, with its skip flag, and its vector, zero for intra blocks.

import transform;
import tx_block;
import mvref;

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
    uint pad;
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
        uint stride = plane == 0 ? f.stride_y : f.stride_y / 2;
        uint* last = last_plane(f, plane);
        uint* recon = recon_plane(f, plane);
        // 8.5.2.3 for a reference of the frame's size: steps of one sample.
        int start_x = int(x << 4) + clamp_component(mv.y, mi_col, f.mi_cols, mi_size, s);
        int start_y = int(y << 4) + clamp_component(mv.x, mi_row, f.mi_rows, mi_size, s);
        int last_x = int((f.width + s) >> s) - 1;
        int last_y = int((f.height + s) >> s) - 1;
        uint kernel_x = (f.filter * 16 + uint(start_x & 15)) * 8;
        uint kernel_y = (f.filter * 16 + uint(start_y & 15)) * 8;
        int col0 = (start_x >> 4) - 3;
        int row0 = (start_y >> 4) - 3;
        // 8.5.2.4: each thread makes four samples, a word, each from eight rows of the
        // horizontal pass.
        uint words = size / 4;
        for (uint k = t; k < size * words; k += 32)
        {
            uint r = k / words;
            uint c = (k % words) * 4;
            int sums[4] = { 0, 0, 0, 0 };
            for (uint tap = 0; tap < 8; tap++)
            {
                uint row = uint(clamp(row0 + int(r + tap), 0, last_y));
                for (uint i = 0; i < 4; i++)
                {
                    int across = 0;
                    for (uint j = 0; j < 8; j++)
                    {
                        uint col = uint(clamp(col0 + int(c + i + j), 0, last_x));
                        across += f.filters[kernel_x + j] * sample(last, stride, col, row);
                    }
                    sums[i] += f.filters[kernel_y + tap] * filtered(across);
                }
            }
            uint packed = 0;
            for (uint i = 0; i < 4; i++)
                packed |= uint(filtered(sums[i])) << (i * 8);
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

void code_block(InterFrame* f, uint mi_row, uint mi_col, uint mi_size, uint tile_start,
                uint tile_end, uint t)
{
    uint at = mi_row * f.mi_cols + mi_col;
    uint cell = f.grid[at];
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
                    load_prediction(recon, stride, x, y, step, t);
                }
                else
                {
                    bool above = have_above || ty > 0;
                    bool left = have_left || tx > 0;
                    load_edges(recon, stride, x, y, step, above, left, limit_x - 1, limit_y - 1, t);
                    predict_intra(mode, step, dc_value(step, above, left), t);
                    tx_type = tx_type_of(plane, tx_log2, mode);
                }
                bool any = code_residual(source_plane(f, plane), recon, levels_plane(f, plane),
                                         nonzero_plane(f, plane), stride,
                                         plane == 0 ? f.quant_y : f.quant_uv, x, y, tx_log2,
                                         tx_type, t);
                nonzero = nonzero || any;
            }
        }
    }

    // The block, into every cell it covers inside the frame.
    uint coded = (cell & 0xf) | (nonzero ? 0 : 0x10) | (y_mode << 8) | ((inter ? 0 : uv_mode) << 12);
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
            code_block(f, mi_row, mi_col, mi_size, tile_start, tile_end, t);
    }
}
