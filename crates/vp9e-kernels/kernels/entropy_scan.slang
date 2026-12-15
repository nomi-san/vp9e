// The entropy coder's layout, one workgroup: where each superblock's symbols and jobs start in
// tile order (exclusive prefix sums of entropy_modes' counts), the frame's totals, and whether its
// symbols fit, as a frame whose do not is not coded; and each tile's symbol words, chunks and
// groups, and the frame's, for the bool coder (lib/coder). Nor is a frame whose tiles' words,
// chunks or groups would pass the room for them: the bool coder's loops run over these counts,
// and no error in them may take it past its buffers.

import entropy;
import coder;

struct ScanParams
{
    EntropyFrame* frame;
};

static const uint THREADS = 256;

groupshared uint g_symbols[THREADS];
groupshared uint g_jobs[THREADS];
groupshared uint g_total;
groupshared uint g_chunks[THREADS];
groupshared uint g_groups[THREADS];
groupshared uint g_ends[THREADS];

// The symbols before superblock `order` in tile order, the superblocks in runs of `run`: its
// run's start, then the run's superblocks before it.
uint symbols_before(EntropyFrame* f, uint order, uint run)
{
    uint k = order / run;
    if (k >= THREADS)
        return g_total;
    uint symbols = g_symbols[k];
    for (uint i = k * run; i < order; i++)
        symbols += f.counts[2 * i];
    return symbols;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void entropy_scan(uint3 thread: SV_GroupThreadID, uniform ScanParams params)
{
    EntropyFrame* f = params.frame;
    uint t = thread.x;
    uint superblocks = ((f.mi_cols + 7) / 8) * ((f.mi_rows + 7) / 8);
    // Each thread a run of superblocks: their sums, then the runs' starts, then each one's.
    uint run = (superblocks + THREADS - 1) / THREADS;
    uint first = min(t * run, superblocks);
    uint last = min(first + run, superblocks);
    uint symbols = 0;
    uint jobs = 0;
    for (uint i = first; i < last; i++)
    {
        symbols += f.counts[2 * i];
        jobs += f.counts[2 * i + 1];
    }
    g_symbols[t] = symbols;
    g_jobs[t] = jobs;
    GroupMemoryBarrierWithGroupSync();
    if (t == 0)
    {
        uint total_symbols = 0;
        uint total_jobs = 0;
        for (uint k = 0; k < THREADS; k++)
        {
            uint s = g_symbols[k];
            uint j = g_jobs[k];
            g_symbols[k] = total_symbols;
            g_jobs[k] = total_jobs;
            total_symbols += s;
            total_jobs += j;
        }
        g_total = total_symbols;
        f.layout[0] = total_symbols;
        f.layout[1] = total_symbols <= f.symbol_capacity ? 1 : 0;
        f.layout[2] = total_jobs;
        // No digits until entropy_walk finds that they fit.
        f.layout[LAYOUT_DIGITS] = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    symbols = g_symbols[t];
    jobs = g_jobs[t];
    for (uint i = first; i < last; i++)
    {
        f.firsts[2 * i] = symbols;
        f.firsts[2 * i + 1] = jobs;
        symbols += f.counts[2 * i];
        jobs += f.counts[2 * i + 1];
    }

    // A thread per tile (VP9 has 256 at most): its symbol words, from its first superblock's to
    // the next tile's, in chunks and groups; then where each tile's start.
    uint chunks = 0;
    uint groups = 0;
    uint end = 0;
    if (t < tile_count(f))
    {
        uint4 b = tile_bounds(f, t);
        uint rows = (b.y - b.x + 7) / 8;
        uint cols = (b.w - b.z + 7) / 8;
        uint start = (b.x / 8) * ((f.mi_cols + 7) / 8) + rows * (b.z / 8);
        uint begin = symbols_before(f, start, run);
        uint words = (symbols_before(f, start + rows * cols, run) - begin) / 2;
        chunks = (words + f.chunk_words - 1) / f.chunk_words;
        groups = (chunks + f.group_chunks - 1) / f.group_chunks;
        end = begin / 2 + words;
        f.tile_layout[t * TILE_WORDS + TILE_FIRST_WORD] = begin / 2;
        f.tile_layout[t * TILE_WORDS + TILE_WORD_COUNT] = words;
        f.tile_layout[t * TILE_WORDS + TILE_CHUNKS] = chunks;
        f.tile_layout[t * TILE_WORDS + TILE_GROUPS] = groups;
        // entropy_output's sums.
        f.parts[2 * t] = 0;
        f.parts[2 * t + 1] = 0;
    }
    g_chunks[t] = chunks;
    g_groups[t] = groups;
    g_ends[t] = end;
    GroupMemoryBarrierWithGroupSync();
    if (t == 0)
    {
        uint total_chunks = 0;
        uint total_groups = 0;
        uint last_word = 0;
        for (uint k = 0; k < THREADS; k++)
        {
            uint c = g_chunks[k];
            uint g = g_groups[k];
            g_chunks[k] = total_chunks;
            g_groups[k] = total_groups;
            total_chunks += c;
            total_groups += g;
            last_word = max(last_word, g_ends[k]);
        }
        f.layout[LAYOUT_CHUNKS] = total_chunks;
        f.layout[LAYOUT_GROUPS] = total_groups;
        if (last_word > f.symbol_capacity / 2 || total_chunks > f.chunk_capacity
            || total_groups > f.group_capacity)
            f.layout[1] = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    if (t < tile_count(f))
    {
        f.tile_layout[t * TILE_WORDS + TILE_FIRST_CHUNK] = g_chunks[t];
        f.tile_layout[t * TILE_WORDS + TILE_FIRST_GROUP] = g_groups[t];
    }
}
