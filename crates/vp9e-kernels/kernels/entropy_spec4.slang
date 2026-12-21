// The parallel bool coder's chunks, four a workgroup, run from every start range
// (lib/spec.slangh): the layout for AMD's GPUs.

#define SPEC_CHUNKS 4
#include "spec.slangh"

[shader("compute")]
[numthreads(128, 1, 1)]
void entropy_spec4(uint3 group: SV_GroupID, uint3 thread: SV_GroupThreadID,
                   uniform SpecParams params)
{
    spec_run(group, thread, params);
}
