// The summed squared error of each superblock's residual against the previous frame's
// reconstruction, of its luma and of each chroma plane over their visible samples: what refining
// it codes, which the quantizer choice's price of a refinement models (rate_pick, D163). Only for
// the superblocks a refinement may price, those whose source is unchanged (static_sb) and that
// were last coded coarser than `floor`; zeros for the others. One 64-thread workgroup per
// superblock: thread t takes its luma row t, and its chroma row t % 32, of U for the first 32
// threads and of V for the others.
//
// Planes hold lib/depth's samples; the source and the reconstruction share the layout. The errors
// of 10-bit samples are on their scale, sixteen times that of 8-bit ones; a superblock's largest
// sum, 4096 times 1023 squared, still fits 32 bits.

import depth;

struct ResidualParams
{
    uint* source_y;
    uint* source_u;
    uint* source_v;
    uint* recon_y;
    uint* recon_u;
    uint* recon_v;
    // Per superblock in raster order: bit 1 set where its source is unchanged, from change
    // detection; and the quantizer index it was last coded at.
    uint* statics;
    uint* last_q;
    // Out: three words per superblock in raster order, luma, U and V.
    uint* sse;
    // Samples per luma row, a multiple of 64; chroma rows have half as many.
    uint stride_y;
    // The visible size in luma samples.
    uint width;
    uint height;
    uint sb_cols;
    // The finest quantizer index a refinement reaches.
    uint floor;
    uint pad;
};

static groupshared uint g_sse[3];
static groupshared uint g_skip;

// Sixteen words, from word `first`, of a row's `count` samples (a multiple of 4, at most 64) from
// (x, y) of planes `a` and `b`, every word loaded before any is used, so that the loads wait
// together rather than each for the one before (D208, D222). A word past `count`, or wholly at or
// past column `width`, is the row's first word again, which visible_mask leaves out: no load leaves
// the visible row.
struct RowWords
{
    uint a[16];
    uint b[16];
};

RowWords load_row(uint* a, uint* b, uint stride, uint x, uint y, uint first, uint count,
                  uint width)
{
    RowWords w;
    // 10-bit rows sixteen bytes at a time: loaded a word at a time, they took the Radeon 780M 3.5
    // times as long (D333). A row's samples are allocated to a multiple of 64 (chroma's of 32), so
    // those past `width` may be read, and are left out as above.
    if (BIT_DEPTH > 8)
    {
        uint4* from_a = (uint4*)a;
        uint4* from_b = (uint4*)b;
        const uint span = 4 * WORD_SAMPLES;
        [ForceUnroll]
        for (uint j = 0; j < 16; j += 4)
        {
            uint x0 = x + WORD_SAMPLES * (first + j);
            uint at = (y * stride + (WORD_SAMPLES * (first + j) < count && x0 < width ? x0 : x))
                      / span;
            uint4 four_a = from_a[at];
            uint4 four_b = from_b[at];
            [ForceUnroll]
            for (uint i = 0; i < 4; i++)
            {
                w.a[j + i] = four_a[i];
                w.b[j + i] = four_b[i];
            }
        }
        return w;
    }
    [ForceUnroll]
    for (uint j = 0; j < 16; j++)
    {
        uint x0 = x + WORD_SAMPLES * (first + j);
        uint at = (y * stride + (WORD_SAMPLES * (first + j) < count && x0 < width ? x0 : x))
                  / WORD_SAMPLES;
        w.a[j] = a[at];
        w.b[j] = b[at];
    }
    return w;
}

// The bits of word j of a row from x whose samples are among its `count` and short of `width`.
uint visible_mask(uint x, uint j, uint count, uint width)
{
    uint x0 = x + WORD_SAMPLES * j;
    if (WORD_SAMPLES * j >= count || x0 >= width)
        return 0;
    return x0 + WORD_SAMPLES <= width ? 0xffffffffu : (1u << ((width - x0) * SAMPLE_BITS)) - 1;
}

// The summed squared differences between the `count` samples from (x, y) of planes `a` and `b`,
// leaving out samples at or past column `width`.
uint row_sse(uint* a, uint* b, uint stride, uint x, uint y, uint count, uint width)
{
    uint sum = 0;
    [ForceUnroll]
    for (uint first = 0; first < 64 / WORD_SAMPLES; first += 16)
    {
        RowWords w = load_row(a, b, stride, x, y, first, count, width);
        [ForceUnroll]
        for (uint j = 0; j < 16; j++)
        {
            uint visible = visible_mask(x, first + j, count, width);
            uint wa = w.a[j] & visible;
            uint wb = w.b[j] & visible;
            for (uint shift = 0; shift < 32; shift += SAMPLE_BITS)
            {
                int d = int((wa >> shift) & SAMPLE_MASK) - int((wb >> shift) & SAMPLE_MASK);
                sum += uint(d * d);
            }
        }
    }
    return sum;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void residual_sse(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID, uniform ResidualParams p)
{
    uint t = local.x;
    uint sb_row = group.x / p.sb_cols;
    uint sb_col = group.x % p.sb_cols;
    if (t == 0)
    {
        g_sse[0] = 0;
        g_sse[1] = 0;
        g_sse[2] = 0;
        g_skip = (p.statics[group.x] & 2) == 0 || p.last_q[group.x] <= p.floor ? 1u : 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    if (g_skip == 0)
    {
        uint y = sb_row * 64 + t;
        if (y < p.height)
        {
            uint sum = row_sse(p.source_y, p.recon_y, p.stride_y, sb_col * 64, y, 64, p.width);
            InterlockedAdd(g_sse[0], sum);
        }
        uint chroma_y = sb_row * 32 + t % 32;
        if (chroma_y < (p.height + 1) / 2)
        {
            uint stride = p.stride_y / 2;
            uint width = (p.width + 1) / 2;
            uint x = sb_col * 32;
            uint sum = t < 32 ? row_sse(p.source_u, p.recon_u, stride, x, chroma_y, 32, width)
                : row_sse(p.source_v, p.recon_v, stride, x, chroma_y, 32, width);
            InterlockedAdd(g_sse[t < 32 ? 1 : 2], sum);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (t < 3)
        p.sse[3 * group.x + t] = g_sse[t];
}
