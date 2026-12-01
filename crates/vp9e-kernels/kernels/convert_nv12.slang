// NV12 to the encoder's planar 4:2:0 source picture: the luma plane copied, the interleaved
// chroma split into U and V, and every plane padded to 64 luma samples by repeating the last
// visible column and row, as vp9e-ref's color module does.
//
// One thread makes 8x2 luma samples and the 4 chroma samples under them, so every store is a whole
// 32-bit word.

struct ConvertNv12Params
{
    // The visible picture: luma `luma_pitch` words per row, interleaved U and V `uv_pitch` words
    // per row.
    uint* luma;
    uint* uv;
    // The planes, as in ConvertBgraParams.
    uint* y;
    uint* u;
    uint* v;
    uint width;
    uint height;
    uint luma_pitch;
    uint uv_pitch;
    uint y_stride;
    uint uv_stride;
    uint rows;
    uint pad;
};

// The byte at `index` of a row of words.
uint byte_at(uint* row, uint index)
{
    return (row[index / 4] >> ((index % 4) * 8)) & 0xff;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void convert_nv12(uint3 id: SV_DispatchThreadID, uniform ConvertNv12Params p)
{
    uint group = id.x;
    uint chroma_row = id.y;
    if (group * 2 >= p.y_stride || chroma_row * 2 >= p.rows)
        return;

    for (uint dy = 0; dy < 2; dy++)
    {
        uint y = chroma_row * 2 + dy;
        uint* row = p.luma + min(y, p.height - 1) * p.luma_pitch;
        for (uint w = 0; w < 2; w++)
        {
            uint word = 0;
            for (uint i = 0; i < 4; i++)
                word |= byte_at(row, min(group * 8 + w * 4 + i, p.width - 1)) << (i * 8);
            p.y[y * p.y_stride + group * 2 + w] = word;
        }
    }

    uint last_x = (p.width + 1) / 2 - 1;
    uint* row = p.uv + min(chroma_row, (p.height + 1) / 2 - 1) * p.uv_pitch;
    uint u = 0;
    uint v = 0;
    for (uint i = 0; i < 4; i++)
    {
        uint cx = min(group * 4 + i, last_x) * 2;
        u |= byte_at(row, cx) << (i * 8);
        v |= byte_at(row, cx + 1) << (i * 8);
    }
    p.u[chroma_row * p.uv_stride + group] = u;
    p.v[chroma_row * p.uv_stride + group] = v;
}
