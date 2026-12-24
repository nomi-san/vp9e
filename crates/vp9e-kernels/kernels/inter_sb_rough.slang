// inter_sb's ROUGH pass (lib/shape.slang): the squares of new intra blocks coded roughly, side by
// side, for SHAPE to predict from.

import inter_sb;
import shape;
import sizes16;

[shader("compute")]
[numthreads(32, 1, 1)]
void inter_sb_rough(uint3 local: SV_GroupThreadID, uniform InterParams p)
{
    rough_squares(local, p);
}
