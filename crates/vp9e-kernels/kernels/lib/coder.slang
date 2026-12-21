// The entropy coder's parallel bool coder, shared by entropy_spec, entropy_spec4, entropy_group,
// entropy_walk, entropy_contribute and entropy_output: libvpx's bool encoder (lib/entropy's
// BoolWriter) run over a tile's symbols side by side, into the same bytes.
//
// After each symbol the encoder's range is 128 to 255, and its position, the bits it has shifted
// out, moves by a count that depends only on the range before and the symbol. So a tile's symbol
// words, from its marker bit on (range 128, position 0), are cut into chunks of `chunk_words`
// words, and each chunk is run once from every start range (entropy_spec, entropy_spec4: the runs
// merge once they reach the same range, lib/spec.slangh); groups of `group_chunks` chunks compose
// their chunks' runs (entropy_group), and a thread per tile follows its groups from the real start
// (entropy_walk), to the end of the stop symbols, which gives the tile's length. Each chunk then
// finds its own start and runs again, each symbol coded 1 adding its split into the tile's digits,
// a 32-bit word per byte, at the bits its position says (entropy_contribute); every byte then takes
// the carries of the digits after it (entropy_output). A run through a chunk moves the position by
// at most 7 bits a symbol; a byte's digit stays below 2^17, as the splits added at one position sum
// below the range.

import entropy;

// Per tile, TILE_WORDS words of the frame's tile_layout. entropy_scan writes where the tile's
// symbol words, chunks and groups start in the frame's, and how many it has; entropy_walk its
// length in bytes before the padding byte, where its digits and its words of output start in the
// frame's, and its position after its last symbol.
public static const uint TILE_WORDS = 10;
public static const uint TILE_FIRST_WORD = 0;
public static const uint TILE_WORD_COUNT = 1;
public static const uint TILE_FIRST_CHUNK = 2;
public static const uint TILE_CHUNKS = 3;
public static const uint TILE_FIRST_GROUP = 4;
public static const uint TILE_GROUPS = 5;
public static const uint TILE_LENGTH = 6;
public static const uint TILE_FIRST_DIGIT = 7;
public static const uint TILE_FIRST_OUTPUT = 8;
public static const uint TILE_END = 9;

// The frame's layout words after entropy_scan's first three: its chunks and groups, which
// entropy_scan counts; the digits it uses, 0 where they do not fit, and its words of
// output, which entropy_walk counts.
public static const uint LAYOUT_CHUNKS = 3;
public static const uint LAYOUT_GROUPS = 4;
public static const uint LAYOUT_DIGITS = 5;
public static const uint LAYOUT_OUTPUT = 6;

// The start ranges, 128 to 255: a chunk's or a group's spec holds a word for each, the range a
// run from it ends with and the bits it moves the position by, (bits << 8) | range.
public static const uint RANGES = 128;

public uint tile_count(EntropyFrame* f)
{
    return 1u << (f.tile_cols_log2 + f.tile_rows_log2);
}

public uint tile_field(EntropyFrame* f, uint tile, uint field)
{
    return f.tile_layout[tile * TILE_WORDS + field];
}

// The tile holding the `index`th chunk, group or output word, `first` the field where each tile's
// start: the last tile starting at or before it, as an empty tile starts where the next one does.
public uint tile_holding(EntropyFrame* f, uint first, uint index)
{
    uint low = 0;
    uint high = tile_count(f) - 1;
    while (low < high)
    {
        uint middle = (low + high + 1) / 2;
        if (tile_field(f, middle, first) <= index)
            low = middle;
        else
            high = middle - 1;
    }
    return low;
}

// The symbol words of `chunk`, of `tile`: the first, and the one after the last.
public uint2 chunk_words(EntropyFrame* f, uint tile, uint chunk)
{
    uint start = tile_field(f, tile, TILE_FIRST_WORD);
    uint first = start + (chunk - tile_field(f, tile, TILE_FIRST_CHUNK)) * f.chunk_words;
    return uint2(first, min(first + f.chunk_words, start + tile_field(f, tile, TILE_WORD_COUNT)));
}

// The chunks of `group`, of `tile`: the first, and the one after the last.
public uint2 group_chunks(EntropyFrame* f, uint tile, uint group)
{
    uint start = tile_field(f, tile, TILE_FIRST_CHUNK);
    uint first = start + (group - tile_field(f, tile, TILE_FIRST_GROUP)) * f.group_chunks;
    return uint2(first, min(first + f.group_chunks, start + tile_field(f, tile, TILE_CHUNKS)));
}

// One symbol, (prob << 1) | bit, coded from `range` (BoolWriter.put): the range after it,
// renormalized, and the position moved by the shift. Returns its split, which a symbol coded 1
// adds to the encoder's low value at the position before it.
public uint advance(inout uint range, inout uint position, uint symbol)
{
    uint split = 1 + (((range - 1) * (symbol >> 1)) >> 8);
    uint next = (symbol & 1) != 0 ? range - split : split;
    uint shift = 7 - firstbithigh(next);
    range = next << shift;
    position += shift;
    return split;
}

// A run from `range` through the chunk or group whose spec is `entry` of `specs`.
public void follow(uint* specs, uint entry, inout uint range, inout uint position)
{
    uint spec = specs[entry * RANGES + range - RANGES];
    position += spec >> 8;
    range = spec & 0xff;
}
