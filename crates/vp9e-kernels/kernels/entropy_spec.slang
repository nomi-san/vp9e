// The parallel bool coder's chunks, a workgroup each (lib/coder): the range and the bits a run
// through the chunk's symbols ends with, from each start range, a thread each. Reading the
// chunk's words, it looks each symbol's slot code up in the frame's table (lib/entropy), and
// writes the words back so, for entropy_contribute.

import entropy;
import coder;

struct SpecParams
{
    EntropyFrame* frame;
    // The workgroups dispatched, which take the frame's chunks in turn.
    uint groups;
    uint pad;
};

// The chunk's words, at most RANGES of them.
groupshared uint g_words[RANGES];

// A symbol, (code << 1) | bit, as the coder codes it: a slot's code replaced by its probability.
uint looked_up(EntropyFrame* f, uint symbol)
{
    uint code = symbol >> 1;
    return code >= SLOT_CODE ? (f.probs[code - SLOT_CODE] << 1) | (symbol & 1) : symbol;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void entropy_spec(uint3 group: SV_GroupID, uint3 thread: SV_GroupThreadID, uniform SpecParams params)
{
    EntropyFrame* f = params.frame;
    if (f.layout[1] == 0)
        return;
    uint t = thread.x;
    for (uint chunk = group.x; chunk < f.layout[LAYOUT_CHUNKS]; chunk += params.groups)
    {
        uint2 words = chunk_words(f, tile_holding(f, TILE_FIRST_CHUNK, chunk), chunk);
        // Once the last chunk's words are read, this one's, a thread each.
        GroupMemoryBarrierWithGroupSync();
        if (words.x + t < words.y)
        {
            uint pair = f.symbols[words.x + t];
            uint coded = looked_up(f, pair & 0xffff) | (looked_up(f, pair >> 16) << 16);
            g_words[t] = coded;
            if (coded != pair)
                f.symbols[words.x + t] = coded;
        }
        GroupMemoryBarrierWithGroupSync();
        uint range = RANGES + t;
        uint position = 0;
        for (uint i = 0; i < words.y - words.x; i++)
        {
            uint pair = g_words[i];
            advance(range, position, pair & 0xffff);
            // Only a high half can be a 0 that pads a run.
            if ((pair >> 16) != 0)
                advance(range, position, pair >> 16);
        }
        f.spec[chunk * RANGES + t] = (position << 8) | range;
    }
}
