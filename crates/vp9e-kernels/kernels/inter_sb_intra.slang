// inter_sb's INTRA pass (lib/inter_sb.slang): the intra blocks READY left, an anti-diagonal of
// superblocks a dispatch.

import inter_sb;

[shader("compute")]
[numthreads(32, 1, 1)]
void inter_sb_intra(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID, uniform InterParams p)
{
    run<PASS_INTRA>(group, local, p);
}
