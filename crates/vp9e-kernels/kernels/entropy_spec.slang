// The parallel bool coder's chunks, a workgroup each (lib/coder): the range and the bits a run
// through the chunk's symbols ends with, from each start range, a thread each.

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
            g_words[t] = f.symbols[words.x + t];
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
