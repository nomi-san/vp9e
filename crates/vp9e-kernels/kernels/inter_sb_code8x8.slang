// inter_sb's CODE pass (lib/inter_sb.slang) for frames whose residuals take transforms of at most
// 8x8: P frames that decide their blocks under TX_MODE_SELECT. The same code as inter_sb_code with
// lib/sizes8's smaller groupshared arrays, so about three times as many superblocks are coded at
// once.

import inter_sb;
import sizes8;

[shader("compute")]
[numthreads(32, 1, 1)]
void inter_sb_code8x8(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID, uniform InterParams p)
{
    run<PASS_CODE>(group, local, p);
}
