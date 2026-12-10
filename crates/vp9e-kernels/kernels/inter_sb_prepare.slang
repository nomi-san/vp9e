// inter_sb's PREPARE pass (lib/inter_sb.slang): each intra block's intra neighbours counted, the
// blocks with none queued for INTRA, a workgroup per superblock.

import inter_sb;
import sizes32;

[shader("compute")]
[numthreads(64, 1, 1)]
void inter_sb_prepare(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID,
                      uniform InterParams p)
{
    prepare_intra(group, local, p);
}
