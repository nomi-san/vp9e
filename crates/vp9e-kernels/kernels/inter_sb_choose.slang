// inter_sb's CHOOSE pass (lib/inter_sb.slang): a round of decided blocks choosing their vectors,
// every superblock in one dispatch.

import inter_sb;
import sizes32;

[shader("compute")]
[numthreads(32, 1, 1)]
void inter_sb_choose(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID, uniform InterParams p)
{
    run<PASS_CHOOSE>(group, local, p);
}
