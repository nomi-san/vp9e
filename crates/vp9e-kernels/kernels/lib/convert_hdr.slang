// HDR pictures of one pixel format to the encoder's planar 4:2:0 source picture of 10-bit samples,
// in BT.2020 with PQ and limited range (lib/hdr), as vp9e-ref's hdr module converts them. Each
// chroma sample averages the four pixels it covers.
//
// One thread makes 4x2 luma samples and the 2 chroma samples under them, so every store is a whole
// 32-bit word of two samples. The planes are padded to 64 luma samples by repeating the last
// visible column and row, chroma at its own resolution: a 2x2 block past the picture reads the
// last one's four pixels, the outer of which, held to the picture, are the luma repeated.
module convert_hdr;

import hdr;

public struct ConvertHdrParams
{
    // The visible picture: `pitch` words per row.
    public uint* input;
    // vp9e-core's PQ_SIGNALS.
    public uint* signals;
    // The planes: `y_stride` words per luma row, `uv_stride` words per chroma row, `rows` luma
    // rows and half as many chroma rows.
    public uint* y;
    public uint* u;
    public uint* v;
    public uint width;
    public uint height;
    public uint pitch;
    public uint y_stride;
    public uint uv_stride;
    public uint rows;
};

public interface IPixel
{
    // The signals of the pixel at (x, y), inside the picture.
    public static uint3 signals(ConvertHdrParams p, uint x, uint y);
};

public void convert<P: IPixel>(uint2 id, ConvertHdrParams p)
{
    if (id.x * 2 >= p.y_stride || id.y * 2 >= p.rows)
        return;
    uint last_x = (p.width + 1) / 2 - 1;
    uint last_y = (p.height + 1) / 2 - 1;
    bool below = id.y > last_y;
    uint u = 0;
    uint v = 0;
    [ForceUnroll]
    for (uint i = 0; i < 2; i++)
    {
        uint block = id.x * 2 + i;
        bool right = block > last_x;
        uint2 corner = 2 * uint2(min(block, last_x), min(id.y, last_y));
        uint3 s[4];
        [ForceUnroll]
        for (uint k = 0; k < 4; k++)
            s[k] = P.signals(p, min(corner.x + k % 2, p.width - 1),
                             min(corner.y + k / 2, p.height - 1));
        uint y1 = luma(s[1]);
        uint y3 = luma(s[3]);
        uint top = (right ? y1 : luma(s[0])) | y1 << 16;
        uint bottom = (right ? y3 : luma(s[2])) | y3 << 16;
        uint at = id.y * 2 * p.y_stride + block;
        p.y[at] = below ? bottom : top;
        p.y[at + p.y_stride] = bottom;
        uint3 sum = s[0] + s[1] + s[2] + s[3];
        u |= chroma_u(sum) << (i * 16);
        v |= chroma_v(sum) << (i * 16);
    }
    p.u[id.y * p.uv_stride + id.x] = u;
    p.v[id.y * p.uv_stride + id.x] = v;
}
