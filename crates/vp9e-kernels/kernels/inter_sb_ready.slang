// inter_sb's READY pass (lib/inter_sb.slang): a round of the intra blocks whose neighbours are
// coded, every superblock in one dispatch.

import inter_sb;

[shader("compute")]
[numthreads(32, 1, 1)]
void inter_sb_ready(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID, uniform InterParams p)
{
    run<PASS_READY>(group, local, p);
}
