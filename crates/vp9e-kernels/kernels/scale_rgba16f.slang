// scRGB in half floats scaled down into R10G10B10A2 (lib/scale_hdr).

import hdr;
import scale_hdr;

struct Rgba16f : ILight
{
    static uint3 light(ScaleHdrParams p, uint x, uint y)
    {
        return rgba16f_light(p.input, p.in_pitch, x, y);
    }
};

[shader("compute")]
[numthreads(8, 8, 1)]
void scale_rgba16f(uint3 id: SV_DispatchThreadID, uniform ScaleHdrParams p)
{
    scale<Rgba16f>(id.xy, p);
}
