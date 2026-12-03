// The superblocks of the entropy coder's parallel path, one thread each (lib/entropy): first
// counting the bool symbols each takes and the transform blocks whose tokens it codes; then, once
// entropy_scan has placed them, writing its partition and mode info symbols where they go and
// listing each transform block, with where its tokens go, as a job for entropy_tokens.

import entropy;
import tokens;

struct ModesParams
{
    EntropyFrame* frame;
    // 0 to count, 1 to write.
    uint write;
    uint pad;
};

// Where a superblock's symbols go: counted, or written in place two a word, its transform blocks'
// tokens counted from the nonzero map and listed. Runs start on whole words, so that no word has
// two writers. The buffers are read through the frame's pointer at each store: AMD's Vulkan
// driver loses stores through pointers copied out of a struct.
struct Sink : ICoder
{
    EntropyFrame* f;
    // The next symbol, and the next job.
    uint at;
    uint job;
    // The first half of the word being filled, while `at` is odd.
    uint half;
    bool write;

    [mutating] void put(bool bit, uint prob)
    {
        uint symbol = (prob << 1) | (bit ? 1 : 0);
        if (write)
        {
            if ((at & 1) == 0)
                half = symbol;
            else
                f.symbols[at / 2] = half | (symbol << 16);
        }
        at++;
    }

    // Ends the word being filled with a skip.
    [mutating] void align()
    {
        if ((at & 1) != 0)
        {
            if (write)
                f.symbols[at / 2] = half;
            at++;
        }
    }

    [mutating] void tokens(EntropyFrame* f, uint plane, uint x4, uint y4, uint tx, uint tx_type,
                           uint ctx0, uint inter)
    {
        align();
        uint units = (plane == 0 ? f.stride_y : f.stride_y / 2) / 4;
        uint word = nonzero_of(f, plane)[y4 * units + x4];
        if (write)
        {
            f.jobs[3 * job] = at;
            f.jobs[3 * job + 1] = x4 | (y4 << 16);
            f.jobs[3 * job + 2] = plane | (tx << 2) | (tx_type << 4) | (inter << 6) | (ctx0 << 7);
        }
        // A transform block that keeps no nonzero level codes one symbol: its end. The token
        // writer ends its run on a whole word.
        uint symbols = word == 0 ? 1 : word >> SYMBOLS_SHIFT;
        at += (symbols + 1) & ~1u;
        job++;
    }
};

[shader("compute")]
[numthreads(64, 1, 1)]
void entropy_modes(uint3 id: SV_DispatchThreadID, uniform ModesParams params)
{
    // Read through the pointer at every use: AMD's Vulkan driver loses stores through a pointer
    // taken from a copy of the struct once anything has been stored.
    EntropyFrame* f = params.frame;
    uint sb_cols = (f.mi_cols + 7) / 8;
    uint sb_rows = (f.mi_rows + 7) / 8;
    if (id.x >= sb_cols * sb_rows)
        return;
    bool write = params.write != 0;
    // tile_entropy codes a frame whose symbols do not fit.
    if (write && f.layout[1] == 0)
        return;
    uint mi_row = (id.x / sb_cols) * 8;
    uint mi_col = (id.x % sb_cols) * 8;
    uint4 b = tile_bounds(f, tile_of(f, mi_row, mi_col));
    uint order = superblock_order(f, mi_row, mi_col);
    Sink s;
    s.f = f;
    s.write = write;
    s.at = write ? f.firsts[2 * order] : 0;
    s.job = write ? f.firsts[2 * order + 1] : 0;
    write_superblock(s, f, mi_row, mi_col, b.z, b.w);
    s.align();
    if (!write)
    {
        f.counts[2 * order] = s.at;
        f.counts[2 * order + 1] = s.job;
    }
}
