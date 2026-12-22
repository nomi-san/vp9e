// The loop filter's frame (specification 8.8), shared by loop_filter_edges, which decides every
// edge point's filter for all of a frame's superblocks at once, and loop_filter, which then
// filters the superblocks in their order.
//
// `edges` holds EDGE_WORDS words a superblock, superblocks in raster order: 384 bytes, one for
// each edge point of each 8x8 unit (edge_byte), then a word that is nonzero where any of them
// filters. A byte is the point's level in bits 0-5, 0 for no filter, and its filter size in bits
// 6-7: TX_4X4 for the narrow filter only, TX_8X8 or TX_16X16 for the wide one over 8 or 16
// samples too. Every row of an 8x8 unit across a vertical edge, and every column across a
// horizontal one, is filtered alike; U and V alike too.
module filter;

public struct FilterFrame
{
    // The reconstruction, WORD_SAMPLES samples to a word (lib/depth.slang).
    public uint* recon_y;
    public uint* recon_u;
    public uint* recon_v;
    public uint* grid;
    // In a struct of its own: Slang 2026.23 fails an internal assertion (structType) on reading
    // an array member of this struct, which also holds pointers, through its pointer.
    public FilterLevels* levels;
    public uint* edges;
    // Samples per luma row, a multiple of 64; chroma rows have half as many.
    public uint stride_y;
    public uint mi_rows;
    public uint mi_cols;
    public uint sb_cols;
    // ONLY_4X4 0 to ALLOW_32X32 3, or TX_MODE_SELECT 4: each block's size in its cell.
    public uint tx_mode;
    public uint sharpness;
};

// The filter level of each segment, reference (intra, LAST, GOLDEN, ALTREF) and mode type (0 for
// intra modes and ZEROMV, 1 for the other inter modes): LvlLookup.
public struct FilterLevels
{
    public uint lvl[8][4][2];
};

public struct FilterParams
{
    public FilterFrame* frame;
    // loop_filter's: the diagonal of superblocks this dispatch filters, 2 row + column.
    public uint diagonal;
    public uint pad;
};

public static const uint EDGE_WORDS = 97;

// The byte of an edge point in a superblock's decisions: in luma (plane 0) or chroma, across a
// vertical edge or a horizontal one, in the superblock's 8x8 row (for a vertical edge) or column
// `unit`, on its edge `edge`, counted in steps of 4 samples of the plane.
public uint edge_byte(uint plane, bool vertical, uint unit, uint edge)
{
    if (plane == 0)
        return (vertical ? 0 : 128) + unit * 16 + edge;
    return (vertical ? 256 : 320) + unit * 8 + edge;
}
