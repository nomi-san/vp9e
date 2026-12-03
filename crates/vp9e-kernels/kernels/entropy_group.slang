// The parallel bool coder's groups of chunks, a workgroup each (lib/coder): the range and the bits
// a run through the group's chunks ends with, from each start range, a thread each, from the
// chunks' specs.

import entropy;
import coder;

struct GroupParams
{
    EntropyFrame* frame;
    // The workgroups dispatched, which take the frame's groups in turn.
    uint groups;
    uint pad;
};

[shader("compute")]
[numthreads(128, 1, 1)]
void entropy_group(uint3 group: SV_GroupID, uint3 thread: SV_GroupThreadID, uniform GroupParams params)
{
    EntropyFrame* f = params.frame;
    if (f.layout[1] == 0)
        return;
    for (uint g = group.x; g < f.layout[LAYOUT_GROUPS]; g += params.groups)
    {
        uint2 chunks = group_chunks(f, tile_holding(f, TILE_FIRST_GROUP, g), g);
        uint range = RANGES + thread.x;
        uint position = 0;
        for (uint chunk = chunks.x; chunk < chunks.y; chunk++)
            follow(f.spec, chunk, range, position);
        f.group_spec[g * RANGES + thread.x] = (position << 8) | range;
    }
}
