// Motion vector prediction (specification 6.5) for blocks of 8x8 and larger in a grid whose inter
// blocks all predict from LAST: the port of vp9e-core's mvref.rs, which follows libvpx's
// find_mv_refs_idx and vp9_find_best_ref_mvs (vp9/common/vp9_mvref_common.c and
// vp9_mvref_common.h; BSD licence, see THIRD_PARTY_NOTICES). With one reference, no candidate
// predicts from another, so the candidates that would, and their sign-bias rule, never arise.
//
// Mode-info cells hold the block size in bits 0-3 and the luma mode in bits 8-11, numbered as the
// specification's y_mode: the intra modes 0 to 9, then the inter modes below. Motion vectors take
// one word per cell: the row in the low 16 bits and the column in the high 16, in eighths of a
// sample.

public static const uint NEARESTMV = 10;
public static const uint NEARMV = 11;
public static const uint ZEROMV = 12;
public static const uint NEWMV = 13;

// VP9's tables for it, from vp9e-core (vp9_mvref_common.h).
public struct MvRefTables
{
    // Per block size, the (row, column) offsets of the eight candidate positions.
    public int search[13][8][2];
    // Each y_mode's weight in the inter mode's context.
    public uint mode_2_counter[14];
    public uint counter_to_context[19];
};

// What prediction reads.
public struct MvRefSource
{
    public uint* grid;
    public uint* mvs;
    // The previous frame's cells and vectors, read when use_prev is set: the specification's
    // UsePrevFrameMvs.
    public uint* prev_grid;
    public uint* prev_mvs;
    public MvRefTables* tables;
    public uint mi_rows;
    public uint mi_cols;
    public bool use_prev;
    public bool allow_hp;
};

// What an inter block can predict with.
public struct MvRefs
{
    // NEARESTMV's vector, which a NEWMV vector is also coded relative to, and NEARMV's.
    public int2 nearest;
    public int2 near;
    // The context of the block's inter mode.
    public uint mode_context;
    // Whether a NEWMV vector's difference codes eighth-sample bits.
    public bool use_hp;
};

public bool is_inter(uint cell)
{
    return ((cell >> 8) & 0xf) >= NEARESTMV;
}

// (row, column).
public int2 unpack_mv(uint word)
{
    return int2(int(word << 16) >> 16, int(word) >> 16);
}

public uint pack_mv(int2 mv)
{
    return (uint(mv.x) & 0xffffu) | (uint(mv.y) << 16);
}

// MV_BORDER, and (BORDERINPIXELS - INTERP_EXTEND) << 3: in eighths of a sample, how far past the
// frame's edge a candidate may point, and a mode's vector.
static const int MV_BORDER = 128;
static const int MODE_BORDER = (160 - 4) << 3;

// Each block size's width and height in 8x8 units, at least one: 1, 1, 1, 1, 1, 2, 2, 2, 4, 4,
// 4, 8, 8 and 1, 1, 1, 1, 2, 1, 2, 4, 2, 4, 8, 4, 8, held as their log2, two bits a size from the
// lowest. Shifts of a constant, not arrays: AMD's Vulkan compiler took about 2.5 GB and 3 s for
// every lookup in a constant array indexed by the size, 10 GB and 13 s for the inter coder's
// SETTLE and RELABEL kernels.
static const uint MI_WIDTH_LOG2 = 0x3ea5400u;
static const uint MI_HEIGHT_LOG2 = 0x3b99100u;

uint mi_extent(uint log2s, uint size)
{
    return 1u << ((log2s >> (2 * size)) & 3);
}

// add_mv_ref_list: up to two vectors, a vector equal to the first not listed again.
void add(inout int2 list[2], inout uint count, int2 mv)
{
    if (count == 0)
    {
        list[0] = mv;
        count = 1;
    }
    else if (count == 1 && (mv.x != list[0].x || mv.y != list[0].y))
    {
        list[1] = mv;
        count = 2;
    }
}

// clamp_mv_row and clamp_mv_col: a component kept within `border` of the frame's edges around the
// block, which starts `mi` 8x8 units into the frame's `count` and is `extent` units long.
int clamp_component(int v, uint mi, uint count, uint extent, int border)
{
    int low = -int(mi) * 64 - border;
    int high = (int(count) - int(mi) - int(extent)) * 64 + border;
    return v < low ? low : (v > high ? high : v);
}

int2 clamp_mv(int2 mv, uint mi_row, uint mi_col, uint size, MvRefSource s, int border)
{
    return int2(clamp_component(mv.x, mi_row, s.mi_rows, mi_extent(MI_HEIGHT_LOG2, size), border),
                clamp_component(mv.y, mi_col, s.mi_cols, mi_extent(MI_WIDTH_LOG2, size), border));
}

// use_mv_hp: both components shorter than COMPANDED_MVREF_THRESH, 8 samples.
bool short_mv(int2 mv)
{
    return (abs(mv.x) >> 3) < 8 && (abs(mv.y) >> 3) < 8;
}

// find_mv_refs and find_best_ref_mvs for the block of `size` at (mi_row, mi_col), in the tile whose
// mi columns run from tile_start up to tile_end: candidates are not looked for across its sides.
public MvRefs find_mv_refs(MvRefSource s, uint mi_row, uint mi_col, uint size, uint tile_start,
                           uint tile_end)
{
    int2 list[2] = { int2(0, 0), int2(0, 0) };
    uint count = 0;
    uint counter = 0;
    for (uint i = 0; i < 8; i++)
    {
        int row = int(mi_row) + s.tables.search[size][i][0];
        int col = int(mi_col) + s.tables.search[size][i][1];
        if (row < 0 || row >= int(s.mi_rows) || col < int(tile_start) || col >= int(tile_end))
            continue;
        uint at = uint(row) * s.mi_cols + uint(col);
        uint cell = s.grid[at];
        // The nearest two positions also weigh the inter mode's context.
        if (i < 2)
            counter += s.tables.mode_2_counter[(cell >> 8) & 0xf];
        if (is_inter(cell))
            add(list, count, unpack_mv(s.mvs[at]));
    }
    if (s.use_prev)
    {
        uint at = mi_row * s.mi_cols + mi_col;
        if (is_inter(s.prev_grid[at]))
            add(list, count, unpack_mv(s.prev_mvs[at]));
    }

    // find_best_ref_mvs: clamped near the frame, without the eighth-sample bit where the frame
    // or the vector's length rules it out, then clamped again.
    for (uint j = 0; j < 2; j++)
    {
        int2 mv = clamp_mv(list[j], mi_row, mi_col, size, s, MV_BORDER);
        if (!s.allow_hp || !short_mv(mv))
        {
            if ((mv.x & 1) != 0)
                mv.x += mv.x > 0 ? -1 : 1;
            if ((mv.y & 1) != 0)
                mv.y += mv.y > 0 ? -1 : 1;
        }
        list[j] = clamp_mv(mv, mi_row, mi_col, size, s, MODE_BORDER);
    }
    MvRefs refs;
    refs.nearest = list[0];
    refs.near = list[1];
    refs.mode_context = s.tables.counter_to_context[counter];
    refs.use_hp = s.allow_hp && short_mv(list[0]);
    return refs;
}
