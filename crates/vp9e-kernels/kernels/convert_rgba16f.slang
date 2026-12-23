// scRGB in half floats (R16G16B16A16_FLOAT: linear light in BT.709's primaries, 1.0 at 80 nits), an
// HDR desktop's format, to the encoder's source picture (lib/convert_hdr).

import hdr;
import convert_hdr;

struct Rgba16f : IPixel
{
    static uint3 signals(ConvertHdrParams p, uint x, uint y)
    {
        return signals_of(p.signals, rgba16f_light(p.input, p.pitch, x, y));
    }
};

[shader("compute")]
[numthreads(16, 8, 1)]
void convert_rgba16f(uint3 id: SV_DispatchThreadID, uniform ConvertHdrParams p)
{
    convert<Rgba16f>(id.xy, p);
}
