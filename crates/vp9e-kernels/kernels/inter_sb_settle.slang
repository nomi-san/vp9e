// inter_sb's SETTLE pass (lib/inter_sb.slang): the vectors of the host's decisions, an anti-
// diagonal of superblocks a dispatch.

import inter_sb;
import sizes32;

[shader("compute")]
[numthreads(32, 1, 1)]
void inter_sb_settle(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID, uniform InterParams p)
{
    run<PASS_SETTLE>(group, local, p);
}
