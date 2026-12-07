// The tokens of the entropy coder's parallel path, one thread per job that entropy_modes listed: a
// transform block, or a run of up to four 4x4 transform blocks along a row, each block's bool
// symbols (lib/entropy's write_tokens) from a whole word on, where entropy_modes placed them, with
// the token context the nonzero map gives it.

import entropy;

struct TokensParams
{
    EntropyFrame* frame;
};

// Symbols written one after another into the frame's buffer, two a word, from a whole word on.
// The buffer is read through the frame's pointer at each store: AMD's Vulkan driver loses stores
// through pointers copied out of a struct.
struct Symbols : ISymbols
{
    EntropyFrame* f;
    uint at;
    // The first half of the word being filled, while `at` is odd.
    uint half;

    [mutating] void put(bool bit, uint prob)
    {
        uint symbol = (prob << 1) | (bit ? 1 : 0);
        if ((at & 1) == 0)
            half = symbol;
        else
            f.symbols[at / 2] = half | (symbol << 16);
        at++;
    }

    // Ends the word being filled with a skip.
    [mutating] void finish()
    {
        if ((at & 1) != 0)
            f.symbols[at / 2] = half;
    }
};

[shader("compute")]
[numthreads(64, 1, 1)]
void entropy_tokens(uint3 id: SV_DispatchThreadID, uniform TokensParams params)
{
    EntropyFrame* f = params.frame;
    if (f.layout[1] == 0 || id.x >= f.layout[2])
        return;
    uint at = f.jobs[3 * id.x];
    uint position = f.jobs[3 * id.x + 1];
    uint info = f.jobs[3 * id.x + 2];
    uint plane = info & 3;
    uint tx = (info >> 2) & 3;
    uint x4 = position & 0xffff;
    uint y4 = position >> 16;
    // The tile of the blocks, whose left edge bounds their contexts.
    uint ss = plane > 0 ? 1 : 0;
    uint tile_start = tile_bounds(f, tile_of(f, (y4 << ss) / 2, (x4 << ss) / 2)).z;
    Symbols s;
    s.f = f;
    s.at = at;
    uint blocks = ((info >> 7) & 3) + 1;
    for (uint k = 0; k < blocks; k++)
    {
        uint ctx0 = nonzero_context(f, plane, x4 + k, y4, 1u << tx, tile_start);
        write_tokens(s, f, plane, x4 + k, y4, tx, (info >> 4) & 3, ctx0, (info >> 6) & 1);
        s.finish();
        s.at = (s.at + 1) & ~1u;
    }
}
