// P010 to the encoder's planar 4:2:0 source picture of 10-bit samples: the luma plane copied, the
// interleaved chroma split into U and V, and every plane padded to 64 luma samples by repeating
// the last visible column and row, as vp9e-ref's color module does. A P010 sample is the top 10
// bits of a 16-bit half; the planes keep it in the low 10 (lib/depth).
//
// One thread makes 8x2 luma samples and the 4 chroma samples under them, so every store is a whole
// 32-bit word, and it reads each word it needs of the picture once.

struct ConvertP010Params
{
    // The visible picture: luma `luma_pitch` words per row, interleaved U and V `uv_pitch` words
    // per row.
    uint* luma;
    uint* uv;
    // The planes, as in ConvertBgraParams, two samples to a word.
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

// Both samples of a P010 word, each in the low bits of its half.
uint samples(uint word)
{
    return (word >> 6) & 0x03ff03ff;
}

// Samples x and x + 1 of a luma row, x even, as a word of a plane; `last`, the row's last sample,
// stands for those past it.
uint luma_word(uint* row, uint x, uint last)
{
    uint word = samples(row[min(x, last) / 2]);
    if (x < last)
        return word;
    uint s = last % 2 == 0 ? word & 0xffff : word >> 16;
    return s | s << 16;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void convert_p010(uint3 id: SV_DispatchThreadID, uniform ConvertP010Params p)
{
    uint group = id.x;
    uint chroma_row = id.y;
    if (group * 4 >= p.y_stride || chroma_row * 2 >= p.rows)
        return;

    [ForceUnroll]
    for (uint dy = 0; dy < 2; dy++)
    {
        uint y = chroma_row * 2 + dy;
        uint* row = p.luma + min(y, p.height - 1) * p.luma_pitch;
        [ForceUnroll]
        for (uint w = 0; w < 4; w++)
            p.y[y * p.y_stride + group * 4 + w] = luma_word(row, group * 8 + w * 2, p.width - 1);
    }

    // A chroma sample's U and V share a word of the picture.
    uint last = (p.width + 1) / 2 - 1;
    uint* row = p.uv + min(chroma_row, (p.height + 1) / 2 - 1) * p.uv_pitch;
    [ForceUnroll]
    for (uint w = 0; w < 2; w++)
    {
        uint cx = group * 4 + w * 2;
        uint a = samples(row[min(cx, last)]);
        uint b = samples(row[min(cx + 1, last)]);
        p.u[chroma_row * p.uv_stride + group * 2 + w] = (a & 0xffff) | b << 16;
        p.v[chroma_row * p.uv_stride + group * 2 + w] = a >> 16 | (b & 0xffff0000);
    }
}
