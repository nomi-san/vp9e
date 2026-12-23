// HDR pictures of one pixel format scaled down by area averaging (lib/area) into R10G10B10A2, PQ in
// BT.2020's primaries (lib/hdr), as vp9e-ref's hdr module scales them. The mean is of light, as an
// eye or a camera would take it: PQ's signals are not proportional to it, and the mean of a white
// and a black pixel's signals has 8% of their light. It is rounded along each input row first, then
// down the column of row means. One thread makes one pixel.
module scale_hdr;

import area;
import hdr;

public struct ScaleHdrParams
{
    // The input picture, rows `in_pitch` words apart, and the output, rows `out_pitch` words apart.
    public uint* input;
    public uint* output;
    // vp9e-core's PQ_SIGNALS and PQ_LIGHTS.
    public uint* signals;
    public uint* lights;
    public uint in_width;
    public uint in_height;
    public uint in_pitch;
    public uint width;
    public uint height;
    public uint out_pitch;
};

public interface ILight
{
    // The light in BT.2020's primaries of the pixel at (x, y).
    public static uint3 light(ScaleHdrParams p, uint x, uint y);
};

// The mean of light from the sums of its high and its low 16 bits, whose weights sum to `n`, at
// most 2^16: a division of 47 bits in two steps.
uint3 mean(uint3 hi, uint3 lo, uint n)
{
    lo += n / 2;
    hi += lo >> 16;
    uint3 quotient = hi / n;
    return (quotient << 16) + ((hi - quotient * n) << 16 | lo & 0xffff) / n;
}

public void scale<L: ILight>(uint2 id, ScaleHdrParams p)
{
    if (id.x >= p.width || id.y >= p.height)
        return;
    Axis sx = axis(p.in_width, p.width);
    Axis sy = axis(p.in_height, p.height);
    uint2 cols = covered(sx, id.x);
    uint2 rows = covered(sy, id.y);
    uint3 hi = 0;
    uint3 lo = 0;
    for (uint row = rows.x; row < rows.y; row++)
    {
        uint3 line_hi = 0;
        uint3 line_lo = 0;
        for (uint col = cols.x; col < cols.y; col++)
        {
            uint w = weight(sx, id.x, col);
            uint3 light = L.light(p, col, row);
            line_hi += w * (light >> 16);
            line_lo += w * (light & 0xffff);
        }
        uint w = weight(sy, id.y, row);
        uint3 light = mean(line_hi, line_lo, sx.n);
        hi += w * (light >> 16);
        lo += w * (light & 0xffff);
    }
    uint3 c = (signals_of(p.signals, mean(hi, lo, sy.n)) * 1023 + (1 << 15)) >> 16;
    p.output[id.y * p.out_pitch + id.x] = c.x | c.y << 10 | c.z << 20;
}
