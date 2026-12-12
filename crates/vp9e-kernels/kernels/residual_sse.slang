// The summed squared error of each superblock's residual against the previous frame's
// reconstruction, of its luma and of each chroma plane over their visible samples: what refining
// it codes, which the quantizer choice's price of a refinement models (rate_pick, D163). Only for
// the superblocks a refinement may price, those whose source is unchanged (static_sb) and that
// were last coded coarser than `floor`; zeros for the others. One 64-thread workgroup per
// superblock: thread t takes its luma row t, and its chroma row t % 32, of U for the first 32
// threads and of V for the others.
//
// Planes are 8-bit, four samples to a word; the source and the reconstruction share the layout.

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

// A row's `count` samples (a multiple of 4, at most 64) from (x, y) of planes `a` and `b`, four
// to a word, every word loaded before any is used, so that the loads wait together rather than
// each for the one before (D208, D222). A word past `count`, or wholly at or past column `width`,
// is the row's first word again, which visible_mask leaves out: no load leaves the visible row.
struct RowWords
{
    uint a[16];
    uint b[16];
};

RowWords load_row(uint* a, uint* b, uint stride, uint x, uint y, uint count, uint width)
{
    RowWords w;
    [ForceUnroll]
    for (uint j = 0; j < 16; j++)
    {
        uint x0 = x + 4 * j;
        uint at = (y * stride + (4 * j < count && x0 < width ? x0 : x)) / 4;
        w.a[j] = a[at];
        w.b[j] = b[at];
    }
    return w;
}

// The bits of word j of a row from x whose samples are among its `count` and short of `width`.
uint visible_mask(uint x, uint j, uint count, uint width)
{
    uint x0 = x + 4 * j;
    if (4 * j >= count || x0 >= width)
        return 0;
    return x0 + 4 <= width ? 0xffffffffu : (1u << ((width - x0) * 8)) - 1;
}

// The summed squared differences between the `count` samples from (x, y) of planes `a` and `b`,
// leaving out samples at or past column `width`.
uint row_sse(uint* a, uint* b, uint stride, uint x, uint y, uint count, uint width)
{
    RowWords w = load_row(a, b, stride, x, y, count, width);
    uint sum = 0;
    [ForceUnroll]
    for (uint j = 0; j < 16; j++)
    {
        uint visible = visible_mask(x, j, count, width);
        uint wa = w.a[j] & visible;
        uint wb = w.b[j] & visible;
        for (uint shift = 0; shift < 32; shift += 8)
        {
            int d = int((wa >> shift) & 0xff) - int((wb >> shift) & 0xff);
            sum += uint(d * d);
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
