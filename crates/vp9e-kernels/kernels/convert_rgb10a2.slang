// HDR10's R10G10B10A2 (PQ in BT.2020's primaries, full range) to the encoder's source picture
// (lib/convert_hdr).

import hdr;
import convert_hdr;

struct Rgb10a2 : IPixel
{
    // The pixel's 10-bit codes stretched to 16 bits, 1023 to 65535.
    static uint3 signals(ConvertHdrParams p, uint x, uint y)
    {
        uint3 c = codes(p.input[y * p.pitch + x]);
        return c << 6 | c >> 4;
    }
};

[shader("compute")]
[numthreads(16, 8, 1)]
void convert_rgb10a2(uint3 id: SV_DispatchThreadID, uniform ConvertHdrParams p)
{
    convert<Rgb10a2>(id.xy, p);
}
