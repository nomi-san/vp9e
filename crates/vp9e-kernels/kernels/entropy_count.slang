// The entropy coder's counts, on the parallel path: how often the frame's symbols code a 0 and a 1
// with each probability its compressed header can update, read from their slot codes
// (lib/entropy), for entropy_choose. Workgroups take chunks of symbol words in turn and count them
// in a groupshared histogram, two 16-bit counts a slot, which they add into the frame's counts,
// two words a slot, before a count could wrap. Symbols with fixed probabilities, and the padding,
// are not counted.

import entropy;

struct CountParams
{
    EntropyFrame* frame;
    // Per slot, the symbols coded 0, then those coded 1; zero before the frame (entropy_choose
    // clears what it reads).
    uint* counts;
    // The workgroups dispatched, which take the chunks in turn.
    uint groups;
    uint pad;
};

static const uint THREADS = 256;
// Symbol words a workgroup takes at a time, and the chunks it counts between flushes: fewer than
// 65536 symbols, so that no 16-bit count wraps.
static const uint CHUNK_WORDS = 4096;
static const uint FLUSH_CHUNKS = 7;

// Per slot, the 0s in the low half, the 1s in the high.
static groupshared uint g_counts[SLOTS];

void count(uint symbol)
{
    uint code = symbol >> 1;
    if (code >= SLOT_CODE)
        InterlockedAdd(g_counts[code - SLOT_CODE], (symbol & 1) != 0 ? 0x10000u : 1u);
}

// Adds the histogram into the frame's counts and clears it.
void flush(uint* counts, uint t)
{
    GroupMemoryBarrierWithGroupSync();
    for (uint s = t; s < SLOTS; s += THREADS)
    {
        uint c = g_counts[s];
        if ((c & 0xffff) != 0)
            InterlockedAdd(counts[2 * s], c & 0xffff);
        if ((c >> 16) != 0)
            InterlockedAdd(counts[2 * s + 1], c >> 16);
        g_counts[s] = 0;
    }
    GroupMemoryBarrierWithGroupSync();
}

[shader("compute")]
[numthreads(256, 1, 1)]
void entropy_count(uint3 group: SV_GroupID, uint3 thread: SV_GroupThreadID,
                   uniform CountParams params)
{
    EntropyFrame* f = params.frame;
    // tile_entropy codes a frame whose symbols do not fit, with no counts.
    if (f.layout[1] == 0)
        return;
    uint words = (f.layout[0] + 1) / 2;
    // Workgroups past the frame's symbols have nothing to count.
    if (group.x * CHUNK_WORDS >= words)
        return;
    uint t = thread.x;
    for (uint s = t; s < SLOTS; s += THREADS)
        g_counts[s] = 0;
    GroupMemoryBarrierWithGroupSync();
    uint pending = 0;
    for (uint chunk = group.x; chunk * CHUNK_WORDS < words; chunk += params.groups)
    {
        uint end = min((chunk + 1) * CHUNK_WORDS, words);
        for (uint w = chunk * CHUNK_WORDS + t; w < end; w += THREADS)
        {
            uint pair = f.symbols[w];
            count(pair & 0xffff);
            count(pair >> 16);
        }
        pending++;
        if (pending == FLUSH_CHUNKS)
        {
            flush(params.counts, t);
            pending = 0;
        }
    }
    flush(params.counts, t);
}
