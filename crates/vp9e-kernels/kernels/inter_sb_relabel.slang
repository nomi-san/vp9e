// inter_sb's RELABEL pass (lib/inter_sb.slang): decided inter blocks relabelled, every
// superblock in one dispatch.

import inter_sb;
import sizes32;

[shader("compute")]
[numthreads(32, 1, 1)]
void inter_sb_relabel(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID, uniform InterParams p)
{
    run<PASS_RELABEL>(group, local, p);
}
