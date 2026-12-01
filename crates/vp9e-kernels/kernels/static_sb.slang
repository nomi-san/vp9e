// Change detection: whether each 64x64 superblock's source is the previous frame's source, sample
// for sample, over the visible frame and in every plane. Such a superblock is static. One 64-thread
// workgroup per superblock: thread t compares the superblock's luma row t, and its chroma row
// t % 32, of U for the first 32 threads and of V for the others.
//
// Planes are 8-bit, four samples to a word. Samples past the visible edges are not compared.

struct StaticParams
{
    uint* source_y;
    uint* source_u;
    uint* source_v;
    uint* prev_y;
    uint* prev_u;
    uint* prev_v;
    // Per superblock in raster order: 1 where it is static, 0 where it changed.
    uint* statics;
    // Samples per luma row, a multiple of 64; chroma rows have half as many.
    uint stride_y;
    // The visible size in luma samples.
    uint width;
    uint height;
    uint sb_cols;
};

static groupshared uint g_changed;

// Whether any of the `count` samples from (x, y) differs between planes `a` and `b`, leaving out
// samples at or past column `width`.
bool row_differs(uint* a, uint* b, uint stride, uint x, uint y, uint count, uint width)
{
    uint differ = 0;
    for (uint i = 0; i < count; i += 4)
    {
        uint x0 = x + i;
        if (x0 >= width)
            break;
        uint at = (y * stride + x0) / 4;
        uint visible = x0 + 4 <= width ? 0xffffffffu : (1u << ((width - x0) * 8)) - 1;
        differ |= (a[at] ^ b[at]) & visible;
    }
    return differ != 0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void static_sb(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID, uniform StaticParams p)
{
    uint t = local.x;
    uint sb_row = group.x / p.sb_cols;
    uint sb_col = group.x % p.sb_cols;
    if (t == 0)
        g_changed = 0;
    GroupMemoryBarrierWithGroupSync();

    bool changed = false;
    uint y = sb_row * 64 + t;
    if (y < p.height)
        changed = row_differs(p.source_y, p.prev_y, p.stride_y, sb_col * 64, y, 64, p.width);
    uint chroma_y = sb_row * 32 + t % 32;
    if (chroma_y < (p.height + 1) / 2)
    {
        uint stride = p.stride_y / 2;
        uint width = (p.width + 1) / 2;
        bool differs = t < 32
            ? row_differs(p.source_u, p.prev_u, stride, sb_col * 32, chroma_y, 32, width)
            : row_differs(p.source_v, p.prev_v, stride, sb_col * 32, chroma_y, 32, width);
        changed = changed || differs;
    }
    if (changed)
        InterlockedOr(g_changed, 1u);
    GroupMemoryBarrierWithGroupSync();
    if (t == 0)
        p.statics[group.x] = g_changed == 0 ? 1 : 0;
}
