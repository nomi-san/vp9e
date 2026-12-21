// A plane scaled down by area averaging, as vp9e-ref's color::scale_down does it: from `in_width`
// by `in_height` samples of `channels` interleaved bytes (BGRA8's 4, NV12's luma 1 and chroma 2) to
// `width` by `height`, each output sample the mean of the input over the area it covers, rounded
// along each input row first, then down the column of row means.
//
// Along an axis scaled from n samples to m, output sample i covers [i n, (i + 1) n) in units of
// 1 / m of an input sample, so input sample j weighs the overlap of [j m, (j + 1) m) with that
// span; the weights sum to n. Each axis's n and m are divided by their greatest common divisor
// first, which keeps every product within 32 bits.
//
// One thread makes one 32-bit word of the output: 4 / channels samples.

struct ScaleDownParams
{
    // The input plane, rows `in_pitch` words apart, and the output plane, rows `out_pitch` words
    // apart.
    uint* input;
    uint* output;
    uint in_width;
    uint in_height;
    uint in_pitch;
    uint width;
    uint height;
    uint out_pitch;
    // Bytes per sample: 1, 2 or 4.
    uint channels;
    // Keeps the size a multiple of 8 without implicit padding.
    uint pad;
};

// An axis scaled from `n` samples to `m`, both divided by their greatest common divisor.
struct Axis
{
    uint n;
    uint m;
};

Axis axis(uint n, uint m)
{
    uint a = n;
    uint b = m;
    while (b != 0)
    {
        uint r = a % b;
        a = b;
        b = r;
    }
    Axis s;
    s.n = n / a;
    s.m = m / a;
    return s;
}

// The input samples output sample `i` covers: the first, and one past the last.
uint2 covered(Axis s, uint i)
{
    uint start = i * s.n;
    return uint2(start / s.m, (start + s.n - 1) / s.m + 1);
}

// The weight of input sample `j` in output sample `i`.
uint weight(Axis s, uint i, uint j)
{
    uint start = i * s.n;
    return min((j + 1) * s.m, start + s.n) - max(j * s.m, start);
}

// Output sample (x, y): its channels' means in the low bytes, the rest past them.
uint sample(ScaleDownParams p, Axis sx, Axis sy, uint x, uint y)
{
    uint2 cols = covered(sx, x);
    uint2 rows = covered(sy, y);
    uint4 sum = 0;
    for (uint row = rows.x; row < rows.y; row++)
    {
        uint4 line = 0;
        for (uint col = cols.x; col < cols.y; col++)
        {
            uint index = col * p.channels;
            uint bytes = p.input[row * p.in_pitch + index / 4] >> ((index % 4) * 8);
            line += weight(sx, x, col)
                    * (uint4(bytes, bytes >> 8, bytes >> 16, bytes >> 24) & 0xff);
        }
        sum += weight(sy, y, row) * ((line + sx.n / 2) / sx.n);
    }
    uint4 mean = (sum + sy.n / 2) / sy.n;
    return mean.x | mean.y << 8 | mean.z << 16 | mean.w << 24;
}

[shader("compute")]
[numthreads(32, 2, 1)]
void scale_down(uint3 id: SV_DispatchThreadID, uniform ScaleDownParams p)
{
    uint samples = 4 / p.channels;
    uint first = id.x * samples;
    uint y = id.y;
    if (first >= p.width || y >= p.height)
        return;
    Axis sx = axis(p.in_width, p.width);
    Axis sy = axis(p.in_height, p.height);
    uint mask = p.channels == 4 ? 0xffffffff : (1 << (p.channels * 8)) - 1;
    uint word = 0;
    for (uint s = 0; s < samples && first + s < p.width; s++)
        word |= (sample(p, sx, sy, first + s, y) & mask) << (s * p.channels * 8);
    p.output[y * p.out_pitch + id.x] = word;
}
