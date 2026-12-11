// inter_sb's PARTITION pass (lib/inter_sb.slang): a changed superblock's 16x16 blocks merged into
// 32x32 and 64x64 blocks where one vector predicts them about as well as their own, a workgroup per
// superblock.

import inter_sb;
import sizes_decide;

[shader("compute")]
[numthreads(32, 1, 1)]
void inter_sb_partition(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID,
                        uniform InterParams p)
{
    partition_superblock(group, local, p);
}
