// The parallel bool coder's chunks, one a workgroup, run from every start range (lib/spec.slangh):
// the layout for NVIDIA's and Intel's GPUs.

#define SPEC_CHUNKS 1
#include "spec.slangh"

[shader("compute")]
[numthreads(128, 1, 1)]
void entropy_spec(uint3 group: SV_GroupID, uint3 thread: SV_GroupThreadID, uniform SpecParams params)
{
    spec_run(group, thread, params);
}
