// Gathers the coded tiles from their slots into one buffer, laid out as the frame carries them:
// each tile but the last preceded by its size as a 4-byte big-endian integer. The buffer is
// normally host memory, so the result needs no further copy. The host cannot know the length
// when it dispatches, so each thread makes every `threads`th 32-bit word of the output. The
// length goes into `length`; a frame whose tiles take more than `limit` bytes less its compressed
// header's, whose length entropy_contribute put in the fourth word of `length`, or whose tile
// overflowed its slot, or that there was no room to code, is not gathered, and its length goes in
// with the top bit set: the overflowing tile counted at its slot's capacity, the frame there was
// no room for at its parts' bits, which entropy_output estimated. The two words after the length
// take the bits of the frame's changed superblocks and of its refined ones, summed over the tiles'
// `parts`, gathered or not. It also clears the parallel bool coder's digits that the frame used,
// for the next frame (lib/coder).

struct GatherParams
{
    // `capacity` bytes per tile.
    uint* slots;
    uint* sizes;
    uint* out;
    uint* length;
    // Per tile, the bits of its changed superblocks and of its refined ones.
    uint* parts;
    // The entropy coder's layout: its second word is whether there was room for the frame, its
    // sixth the digits the frame used (lib/coder's LAYOUT_DIGITS).
    uint* layout;
    uint* digits;
    uint tiles;
    uint capacity;
    // The threads dispatched.
    uint threads;
    // The most bytes the compressed header and the tiles may take.
    uint limit;
};

uint slot_byte(GatherParams p, uint tile, uint i)
{
    uint at = tile * (p.capacity / 4) + i / 4;
    return (p.slots[at] >> ((i % 4) * 8)) & 0xff;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gather_tiles(uint3 id: SV_DispatchThreadID, uniform GatherParams p)
{
    uint total = 0;
    bool overflow = false;
    for (uint t = 0; t < p.tiles; t++)
    {
        uint size = p.sizes[t];
        overflow = overflow || size == 0xffffffffu;
        total += (t + 1 < p.tiles ? 4 : 0) + (size == 0xffffffffu ? p.capacity : size);
    }
    bool coded = p.layout[1] != 0;
    bool over = !coded || overflow || total + p.length[3] > p.limit;
    for (uint i = id.x; i < p.layout[5]; i += p.threads)
        p.digits[i] = 0;
    if (id.x == 0)
    {
        uint changed = 0;
        uint refined = 0;
        for (uint t = 0; t < p.tiles; t++)
        {
            changed += p.parts[t * 2];
            refined += p.parts[t * 2 + 1];
        }
        uint bytes = coded ? total : (changed + refined) / 8;
        p.length[0] = over ? 0x80000000u | min(bytes, 0x7fffffffu) : bytes;
        p.length[1] = changed;
        p.length[2] = refined;
    }
    if (over)
        return;

    for (uint i = id.x; i * 4 < total; i += p.threads)
    {
        uint word = 0;
        for (uint b = 0; b < 4; b++)
        {
            uint pos = i * 4 + b;
            if (pos >= total)
                break;
            // Find the tile, or the size before it, that holds byte `pos`.
            uint start = 0;
            uint value = 0;
            for (uint t = 0; t < p.tiles; t++)
            {
                uint marker = t + 1 < p.tiles ? 4 : 0;
                uint size = p.sizes[t];
                if (pos < start + marker)
                {
                    value = (size >> (8 * (3 - (pos - start)))) & 0xff;
                    break;
                }
                if (pos < start + marker + size)
                {
                    value = slot_byte(p, t, pos - start - marker);
                    break;
                }
                start += marker + size;
            }
            word |= value << (8 * b);
        }
        p.out[i] = word;
    }
}
