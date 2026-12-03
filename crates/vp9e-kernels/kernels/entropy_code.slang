// The tiles of the entropy coder's parallel path, one thread each: its superblocks' bool symbols,
// which entropy_modes and entropy_tokens wrote, bool-coded in order into the tile's slot, as
// tile_entropy codes them as they come.

import entropy;

struct CodeParams
{
    EntropyFrame* frame;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void entropy_code(uint3 group: SV_GroupID, uniform CodeParams params)
{
    // Read through the pointer at every use: AMD's Vulkan driver loses stores through a pointer
    // taken from a copy of the struct once anything has been stored.
    EntropyFrame* f = params.frame;
    if (f.layout[1] == 0)
        return;
    uint tile = group.x;
    uint4 b = tile_bounds(f, tile);

    BoolWriter w;
    w.buf = f.output + tile * (f.capacity / 4);
    w.capacity = f.capacity;
    w.pos = 0;
    w.low = 0;
    w.range = 255;
    w.bits = 0;
    w.overflow = false;
    // The marker bit every decoder checks.
    w.put(false, 128);

    uint sb_cols = (f.mi_cols + 7) / 8;
    uint changed = 0;
    uint refined = 0;
    for (uint sb_row = b.x; sb_row < b.y; sb_row += 8)
    {
        for (uint sb_col = b.z; sb_col < b.w; sb_col += 8)
        {
            // The superblock's words: two symbols each, the first in the low half. Runs start on
            // whole words, so only a high half can be a 0 that pads one.
            uint order = superblock_order(f, sb_row, sb_col);
            uint first = f.firsts[2 * order] / 2;
            uint end = first + f.counts[2 * order] / 2;
            uint start = w.position();
            for (uint i = first; i < end; i++)
            {
                uint pair = f.symbols[i];
                uint low = pair & 0xffff;
                uint high = pair >> 16;
                w.put((low & 1) != 0, low >> 1);
                if (high != 0)
                    w.put((high & 1) != 0, high >> 1);
            }
            account(f, (sb_row / 8) * sb_cols + sb_col / 8, w.position() - start, changed, refined);
        }
    }
    uint size = w.finish();
    f.sizes[tile] = w.overflow ? 0xffffffffu : size;
    f.parts[tile * 2] = changed;
    f.parts[tile * 2 + 1] = refined;
}
