// The parallel bool coder's bytes (lib/coder), a thread per word of a tile's slot: each byte from
// its digit and the next two's high bytes, which bring it to at most 257, and the carry the bytes
// after it pass on, from past those of 255 at the first other; the padding byte and the tile's
// size. Then a thread per superblock: its bits, between the starts entropy_contribute found,
// into its tile's parts, and its history. A frame there was no room to code has no bytes; its
// superblocks' bits are estimated from their symbols, as the rate control learns from its size
// all the same.

import entropy;
import coder;

struct OutputParams
{
    EntropyFrame* frame;
    // The threads dispatched, which take the frame's words of output, then its superblocks, in
    // turn.
    uint threads;
    uint pad;
};

// Bits per bool symbol, in fifths: key frames of 1080p desktops and games at quantizer indices 10
// to 80, whose symbols are three to six a luma sample, take 0.75 to 0.81.
static const uint SYMBOL_FIFTHS = 4;

// Byte `j` of the tile whose digits start at `digits`, before the carry from the bytes after it:
// two passes of each digit's high byte into the one before, at most 257.
uint byte_at(EntropyFrame* f, uint digits, uint j)
{
    uint a = f.digits[digits + j];
    uint b = f.digits[digits + j + 1];
    uint c = f.digits[digits + j + 2];
    return (((a & 0xff) + (b >> 8)) & 0xff) + (((b & 0xff) + (c >> 8)) >> 8);
}

// The carry into byte j - 1 from bytes j to `length` - 1: bytes of 255 pass on the carry they
// take, any other decides it.
uint carry_from(EntropyFrame* f, uint digits, uint length, uint j)
{
    for (; j < length; j++)
    {
        uint x = byte_at(f, digits, j);
        if (x != 255)
            return x >> 8;
    }
    return 0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void entropy_output(uint3 id: SV_DispatchThreadID, uniform OutputParams params)
{
    EntropyFrame* f = params.frame;
    bool coded = f.layout[1] != 0;
    uint words = coded ? f.layout[LAYOUT_OUTPUT] : 0;
    for (uint i = id.x; i < words; i += params.threads)
    {
        uint tile = tile_holding(f, TILE_FIRST_OUTPUT, i);
        uint w = i - tile_field(f, tile, TILE_FIRST_OUTPUT);
        uint length = tile_field(f, tile, TILE_LENGTH);
        uint digits = tile_field(f, tile, TILE_FIRST_DIGIT);
        // The word's bytes, last first; those past the tile's are 0, the padding byte among them.
        uint carry = carry_from(f, digits, length, 4 * w + 4);
        uint word = 0;
        for (uint k = 4; k > 0; k--)
        {
            uint j = 4 * w + k - 1;
            if (j < length)
            {
                uint x = byte_at(f, digits, j) + carry;
                word |= (x & 0xff) << (8 * (k - 1));
                carry = x >> 8;
            }
        }
        // The word holding the last byte sizes the tile: with a padding byte after a last byte
        // that looks like a superframe index's marker (vpx_stop_encode).
        if (w == (length - 1) / 4)
        {
            uint last = (word >> (8 * ((length - 1) % 4))) & 0xff;
            uint size = length + ((last & 0xe0) == 0xc0 ? 1 : 0);
            f.sizes[tile] = size > f.capacity ? 0xffffffffu : size;
        }
        if (4 * w < f.capacity)
            f.output[tile * (f.capacity / 4) + w] = word;
    }
    uint sb_cols = (f.mi_cols + 7) / 8;
    uint superblocks = sb_cols * ((f.mi_rows + 7) / 8);
    for (uint sb = id.x; sb < superblocks; sb += params.threads)
    {
        uint mi_row = (sb / sb_cols) * 8;
        uint mi_col = (sb % sb_cols) * 8;
        uint tile = tile_of(f, mi_row, mi_col);
        uint4 b = tile_bounds(f, tile);
        uint order = superblock_order(f, mi_row, mi_col);
        // A tile's last superblock ends where its symbols do.
        bool last = mi_row + 8 >= b.y && mi_col + 8 >= b.w;
        uint end = last ? tile_field(f, tile, TILE_END) : f.sb_starts[order + 1];
        uint bits = coded ? end - f.sb_starts[order] : f.counts[2 * order] * SYMBOL_FIFTHS / 5;
        uint kind = account_history(f, sb, bits);
        if (kind == 0)
            InterlockedAdd(f.parts[2 * tile], bits);
        else if (kind == 2)
            InterlockedAdd(f.parts[2 * tile + 1], bits);
    }
}
