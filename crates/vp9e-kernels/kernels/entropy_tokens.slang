// The tokens of the entropy coder's parallel path, one thread per transform block that entropy_modes
// listed: its bool symbols (lib/entropy's write_tokens), written where entropy_modes placed them.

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
    Symbols s;
    s.f = f;
    s.at = at;
    write_tokens(s, f, info & 3, position & 0xffff, position >> 16, (info >> 2) & 3,
                 (info >> 4) & 3, (info >> 7) & 3, (info >> 6) & 1);
    s.finish();
}
