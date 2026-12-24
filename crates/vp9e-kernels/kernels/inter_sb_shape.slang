// inter_sb's SHAPE pass (lib/shape.slang): the sizes, transforms and modes of new intra blocks,
// chosen side by side.

import inter_sb;
import shape;
import sizes16;

[shader("compute")]
[numthreads(32, 1, 1)]
void inter_sb_shape(uint3 local: SV_GroupThreadID, uniform InterParams p)
{
    shape_squares(local, p);
}
