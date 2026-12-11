// Entropy coding of a frame's tiles, one thread per tile: the partition trees, each block's mode
// info, and each transform block's tokens (lib/entropy), bool-coded into the tile's slot as they
// come. For the frames whose symbols (entropy_scan), or coded bytes (entropy_walk), the parallel
// path has no room for.

import entropy;

struct EntropyParams
{
    EntropyFrame* frame;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void tile_entropy(uint3 group: SV_GroupID, uniform EntropyParams params)
{
    // Read through the pointer at every use: AMD's Vulkan driver loses stores through a pointer
    // taken from a copy of the struct once anything has been stored.
    EntropyFrame* f = params.frame;
    if (f.layout[1] != 0)
        return;
    uint tile = group.x;
    uint4 b = tile_bounds(f, tile);

    BoolWriter w;
    w.buf = f.output + tile * (f.capacity / 4);
    w.table = f.probs;
    w.capacity = f.capacity;
    w.pos = 0;
    w.low = 0;
    w.range = 255;
    w.bits = 0;
    w.overflow = false;
    // The marker bit every decoder checks.
    w.put(false, 128);

    // Each superblock's bits are the bits its symbols shifted into the coder: the difference of
    // the coder's positions, bytes written times 8 plus the bits waiting in the interval.
    uint sb_cols = (f.mi_cols + 7) / 8;
    uint changed = 0;
    uint refined = 0;
    FrameInfo info = frame_info(f);
    for (uint sb_row = b.x; sb_row < b.y; sb_row += 8)
    {
        for (uint sb_col = b.z; sb_col < b.w; sb_col += 8)
        {
            uint start = w.position();
            write_superblock(w, info, f, sb_row, sb_col, b.z, b.w);
            account(f, (sb_row / 8) * sb_cols + sb_col / 8, w.position() - start, changed, refined);
        }
    }
    uint size = w.finish();
    f.sizes[tile] = w.overflow ? 0xffffffffu : size;
    f.parts[tile * 2] = changed;
    f.parts[tile * 2 + 1] = refined;
}
