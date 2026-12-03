// The parallel bool coder's contributions, a thread per chunk (lib/coder): its start, from its
// group's through the specs of the chunks before it in the group; then its symbols coded again
// from there, each coded 1 adding its split into the tile's digits at the bits its position says;
// and the position where each superblock that starts in the chunk starts.

import entropy;
import coder;

struct ContributeParams
{
    EntropyFrame* frame;
    // The threads dispatched, which take the frame's chunks in turn.
    uint threads;
    uint pad;
};

// One symbol from `range` at `position`; one coded 1 adds its split, its top bit at bit
// `position` of the tile: the high byte of split << (8 - position % 8) into the digit of byte
// position / 8, the low byte into the next. Nothing is added at or past `limit`, the end of the
// tile's digits, which a correct walk never reaches.
void contribute(EntropyFrame* f, uint digits, uint limit, inout uint range, inout uint position,
                uint symbol)
{
    uint at = position;
    uint split = advance(range, position, symbol);
    if ((symbol & 1) == 0)
        return;
    uint value = split << (8 - (at & 7));
    uint digit = digits + at / 8;
    if ((value >> 8) != 0 && digit < limit)
        InterlockedAdd(f.digits[digit], value >> 8);
    if ((value & 0xff) != 0 && digit + 1 < limit)
        InterlockedAdd(f.digits[digit + 1], value & 0xff);
}

// The first superblock in tile order whose symbols start at or after symbol word `word`.
uint superblock_from(EntropyFrame* f, uint word, uint superblocks)
{
    uint low = 0;
    uint high = superblocks;
    while (low < high)
    {
        uint middle = (low + high) / 2;
        if (f.firsts[2 * middle] / 2 < word)
            low = middle + 1;
        else
            high = middle;
    }
    return low;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void entropy_contribute(uint3 id: SV_DispatchThreadID, uniform ContributeParams params)
{
    EntropyFrame* f = params.frame;
    if (f.layout[1] == 0)
        return;
    uint superblocks = ((f.mi_cols + 7) / 8) * ((f.mi_rows + 7) / 8);
    for (uint chunk = id.x; chunk < f.layout[LAYOUT_CHUNKS]; chunk += params.threads)
    {
        uint tile = tile_holding(f, TILE_FIRST_CHUNK, chunk);
        uint local = chunk - tile_field(f, tile, TILE_FIRST_CHUNK);
        uint group = tile_field(f, tile, TILE_FIRST_GROUP) + local / f.group_chunks;
        uint range = f.group_starts[2 * group];
        uint position = f.group_starts[2 * group + 1];
        for (uint c = chunk - local % f.group_chunks; c < chunk; c++)
            follow(f.spec, c, range, position);
        uint2 words = chunk_words(f, tile, chunk);
        uint digits = tile_field(f, tile, TILE_FIRST_DIGIT);
        uint limit = min(digits + tile_field(f, tile, TILE_LENGTH) + 2, f.digit_capacity);
        // Every superblock codes a symbol, so its run starts at a word of its own.
        uint sb = superblock_from(f, words.x, superblocks);
        for (uint w = words.x; w < words.y; w++)
        {
            for (; sb < superblocks && f.firsts[2 * sb] / 2 == w; sb++)
                f.sb_starts[sb] = position;
            uint pair = f.symbols[w];
            contribute(f, digits, limit, range, position, pair & 0xffff);
            if ((pair >> 16) != 0)
                contribute(f, digits, limit, range, position, pair >> 16);
        }
    }
}
