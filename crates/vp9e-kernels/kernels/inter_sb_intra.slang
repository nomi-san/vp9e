// inter_sb's INTRA pass (lib/inter_sb.slang): every intra block, each once its neighbours are
// coded, by workgroups that take the blocks from PREPARE's queue as they become ready.

import inter_sb;
import sizes32;

[shader("compute")]
[numthreads(32, 1, 1)]
void inter_sb_intra(uint3 local: SV_GroupThreadID, uniform InterParams p)
{
    intra_dataflow(local, p);
}
