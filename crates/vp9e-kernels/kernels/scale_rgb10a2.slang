// R10G10B10A2 scaled down into R10G10B10A2 (lib/scale_hdr).

import hdr;
import scale_hdr;

struct Rgb10a2 : ILight
{
    static uint3 light(ScaleHdrParams p, uint x, uint y)
    {
        uint3 c = codes(p.input[y * p.in_pitch + x]);
        return uint3(p.lights[c.x], p.lights[c.y], p.lights[c.z]);
    }
};

[shader("compute")]
[numthreads(8, 8, 1)]
void scale_rgb10a2(uint3 id: SV_DispatchThreadID, uniform ScaleHdrParams p)
{
    scale<Rgb10a2>(id.xy, p);
}
