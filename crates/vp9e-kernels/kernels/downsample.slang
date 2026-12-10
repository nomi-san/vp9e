// A plane at half size for motion search's pyramid: each sample the rounded mean of a 2x2 square
// of the input's, squares past the input's visible edges taking its last column and row. One
// thread per four output samples, a 32-bit word.

import tx_block;
import sizes32;

struct DownsampleParams
{
    uint* input;
    uint* output;
    // Samples per row, a multiple of 4, and the visible size, of each plane.
    uint in_stride;
    uint in_width;
    uint in_height;
    uint out_stride;
    uint out_width;
    uint out_height;
};

[shader("compute")]
[numthreads(64, 1, 1)]
void downsample(uint3 id: SV_DispatchThreadID, uniform DownsampleParams p)
{
    uint words = p.out_stride / 4;
    if (id.x >= words * p.out_height)
        return;
    uint y = id.x / words;
    uint x0 = (id.x % words) * 4;
    uint top = min(2 * y, p.in_height - 1);
    uint bottom = min(2 * y + 1, p.in_height - 1);
    uint packed = 0;
    for (uint i = 0; i < 4; i++)
    {
        uint left = min(2 * (x0 + i), p.in_width - 1);
        uint right = min(2 * (x0 + i) + 1, p.in_width - 1);
        int sum = sample(p.input, p.in_stride, left, top) + sample(p.input, p.in_stride, right, top)
                  + sample(p.input, p.in_stride, left, bottom)
                  + sample(p.input, p.in_stride, right, bottom);
        packed |= uint((sum + 2) >> 2) << (i * 8);
    }
    p.output[id.x] = packed;
}
