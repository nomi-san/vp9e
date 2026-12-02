// The state behind a frame that came out over the size cap, put back as it was before the frame
// (D39): the frame is replaced, a P frame by a frame that shows LAST again, a key frame by a flat
// grey key frame, and whatever later frames read of it must be what the decoder has instead.
// When the gather marked the frame, every range is copied, word by word, or filled with a value;
// otherwise nothing happens.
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
    uint count;
    uint pad;
};

static groupshared uint g_over;

[shader("compute")]
[numthreads(256, 1, 1)]
void replace_frame(uint3 local: SV_GroupThreadID, uniform ReplaceParams p)
{
    uint t = local.x;
    if (t == 0)
        g_over = p.length[0] >> 31;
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
