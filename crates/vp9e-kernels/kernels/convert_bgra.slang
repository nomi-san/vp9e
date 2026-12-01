// BGRA8 to the encoder's planar 4:2:0 source picture, BT.709 limited range, in the same integer
// fixed point as the CPU reference (vp9e-ref's color module), so every backend agrees bit for bit.
//
// The planes are padded to 64 luma samples by repeating the last visible column and row: every
// sample reads clamped coordinates, and chroma clamps at chroma resolution first. Each chroma
// sample averages the four pixels it covers.
//
// One thread makes 8x2 luma samples and the 4 chroma samples under them, so every store is a whole
// 32-bit word: two luma words per row, one word in each chroma plane.

import color;

struct ConvertBgraParams
{
    // The visible picture, BGRA8: `pitch` words per row.
    uint* bgra;
    // The planes: `y_stride` words per luma row, `uv_stride` words per chroma row, `rows` luma
    // rows and half as many chroma rows.
    uint* y;
    uint* u;
    uint* v;
    uint width;
    uint height;
    uint pitch;
    uint y_stride;
    uint uv_stride;
    uint rows;
};

// Red, green and blue of the pixel at clamped (x, y). A BGRA8 pixel read as a little-endian word
// is B | G << 8 | R << 16 | A << 24.
int3 rgb(ConvertBgraParams p, uint x, uint y)
{
    uint pixel = p.bgra[min(y, p.height - 1) * p.pitch + min(x, p.width - 1)];
    return int3(int((pixel >> 16) & 0xff), int((pixel >> 8) & 0xff), int(pixel & 0xff));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void convert_bgra(uint3 id: SV_DispatchThreadID, uniform ConvertBgraParams p)
{
    uint group = id.x;
    uint chroma_row = id.y;
    if (group * 2 >= p.y_stride || chroma_row * 2 >= p.rows)
        return;

    for (uint dy = 0; dy < 2; dy++)
    {
        uint y = chroma_row * 2 + dy;
        for (uint w = 0; w < 2; w++)
        {
            uint word = 0;
            for (uint i = 0; i < 4; i++)
                word |= luma(rgb(p, group * 8 + w * 4 + i, y)) << (i * 8);
            p.y[y * p.y_stride + group * 2 + w] = word;
        }
    }

    uint last_x = (p.width + 1) / 2 - 1;
    uint cy = min(chroma_row, (p.height + 1) / 2 - 1) * 2;
    uint u = 0;
    uint v = 0;
    for (uint i = 0; i < 4; i++)
    {
        uint cx = min(group * 4 + i, last_x) * 2;
        int3 sum = rgb(p, cx, cy) + rgb(p, cx + 1, cy) + rgb(p, cx, cy + 1) + rgb(p, cx + 1, cy + 1);
        u |= chroma_u(sum) << (i * 8);
        v |= chroma_v(sum) << (i * 8);
    }
    p.u[chroma_row * p.uv_stride + group] = u;
    p.v[chroma_row * p.uv_stride + group] = v;
}
