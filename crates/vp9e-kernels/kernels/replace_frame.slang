// The state behind a frame that came out over the size cap, put back as it was before the frame
// (D39): the frame is replaced, a P frame by a frame that shows LAST again, a key frame by a flat
// grey key frame, and whatever later frames read of it must be what the decoder has instead.
// When the gather marked the frame, every range is copied, word by word, or filled with a value;
// otherwise nothing happens. An inter frame whose intra blocks went wrong (the inter coder's
// status, set only if one of its waits ran out or its counts disagree: never) is marked here
// and replaced alike.
//
// One 256-thread workgroup: the copy is slow, a few megabytes, and taken only for a frame that
// overflows; the common case reads one word and returns.

// A range of words to restore: copied from `from`, or, when `fill` is not 0, filled with it.
struct Range
{
    uint* from;
    uint* to;
    uint words;
    uint fill;
};

struct ReplaceParams
{
    // The gather's length word, in host memory: the top bit marks a frame over the cap.
    uint* length;
    Range* ranges;
    // With `check_status`, the inter coder's status word (lib/inter_sb's INTRA_STATUS).
    uint* status;
    uint count;
    uint check_status;
};

static groupshared uint g_over;

[shader("compute")]
[numthreads(256, 1, 1)]
void replace_frame(uint3 local: SV_GroupThreadID, uniform ReplaceParams p)
{
    uint t = local.x;
    if (t == 0)
    {
        uint length = p.length[0];
        if (length >> 31 == 0 && p.check_status != 0 && p.status[0] != 0)
        {
            // Marked as over the cap, for the host as for this kernel.
            length |= 0x80000000u;
            p.length[0] = length;
        }
        g_over = length >> 31;
    }
    GroupMemoryBarrierWithGroupSync();
    if (g_over == 0)
        return;
    for (uint r = 0; r < p.count; r++)
    {
        uint* to = p.ranges[r].to;
        uint fill = p.ranges[r].fill;
        uint words = p.ranges[r].words;
        if (fill != 0)
        {
            for (uint i = t; i < words; i += 256)
                to[i] = fill;
        }
        else
        {
            uint* from = p.ranges[r].from;
            for (uint i = t; i < words; i += 256)
                to[i] = from[i];
        }
    }
}
