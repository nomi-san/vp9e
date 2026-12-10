// inter_sb's CODE pass (lib/inter_sb.slang): every superblock's inter blocks coded in one
// dispatch.

import inter_sb;
import sizes32;

[shader("compute")]
[numthreads(32, 1, 1)]
void inter_sb_code(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID, uniform InterParams p)
{
    run<PASS_CODE>(group, local, p);
}
