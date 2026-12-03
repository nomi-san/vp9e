// The layout of the entropy coder's parallel path, one workgroup: where each superblock's symbols
// and jobs start in tile order (exclusive prefix sums of entropy_modes' counts), the frame's
// totals, and whether its symbols fit, which picks the path that codes it.

import entropy;

struct ScanParams
{
    EntropyFrame* frame;
};

static const uint THREADS = 256;

groupshared uint g_symbols[THREADS];
groupshared uint g_jobs[THREADS];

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
        f.layout[0] = total_symbols;
        f.layout[1] = total_symbols <= f.symbol_capacity ? 1 : 0;
        f.layout[2] = total_jobs;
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
}
