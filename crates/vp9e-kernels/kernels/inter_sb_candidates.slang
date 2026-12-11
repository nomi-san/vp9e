// inter_sb's CANDIDATES pass (lib/inter_sb.slang): decided blocks' candidate vectors weighed,
// every superblock in one dispatch.

import inter_sb;
import sizes_decide;

[shader("compute")]
[numthreads(32, 1, 1)]
void inter_sb_candidates(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID,
                         uniform InterParams p)
{
    run<PASS_CANDIDATES>(group, local, p);
}
