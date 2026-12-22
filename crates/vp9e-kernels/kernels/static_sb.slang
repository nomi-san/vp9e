// Change detection: which superblocks' source is the previous frame's source, sample for sample,
// over the visible frame and in every plane, and of those which have settled, or waited long
// enough. Settled: every block of theirs was skipped in the previous frame, which coded no residual
// for them. Long enough: their source has been unchanged for `settle_frames` frames in a row, which
// `ages` counts per superblock, up to `settle_frames`. A settled superblock is static unless the
// frame's quantizer choice, which rewrites bit 0, refines it (rate_pick). And each superblock's sum
// of absolute differences between its luma and the previous frame's, which the quantizer choice's
// scene detection reads (D156). One 64-thread workgroup per superblock: thread t compares the
// superblock's luma row t, and its chroma row t % 32, of U for the first 32 threads and of V for
// the others, and reads its cell t of the previous frame.
//
// Planes hold lib/depth's samples. Samples past the visible edges are not compared. Mode-info cells
// hold skip in bit 4.

import depth;

struct StaticParams
{
    uint* source_y;
    uint* source_u;
    uint* source_v;
    uint* prev_y;
    uint* prev_u;
    uint* prev_v;
    // The previous frame's cells, `mi_cols` to a row.
    uint* prev_grid;
    // Per superblock in raster order: bit 1 set where its source is unchanged, and bit 0 where it
    // is also settled; and how many frames in a row its source has been unchanged, up to
    // settle_frames, which the kernel updates, keeping the counts it found in `saved` for a frame
    // that is replaced and rolled back.
    uint* statics;
    uint* ages;
    uint* saved;
    // Samples per luma row, a multiple of 64; chroma rows have half as many.
    uint stride_y;
    // The visible size in luma samples.
    uint width;
    uint height;
    uint sb_cols;
    uint mi_rows;
    uint mi_cols;
    uint settle_frames;
    uint pad;
    // Out: per superblock, the sum of absolute differences between its visible luma samples and
    // the previous frame's, on the scale of 8-bit samples.
    uint* sads;
};

static groupshared uint g_changed;
static groupshared uint g_unsettled;
static groupshared uint g_sad;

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

// Whether any of the `count` samples from (x, y) differs between planes `a` and `b`, leaving out
// samples at or past column `width`.
bool row_differs(uint* a, uint* b, uint stride, uint x, uint y, uint count, uint width)
{
    uint differ = 0;
    [ForceUnroll]
    for (uint first = 0; first < 64 / WORD_SAMPLES; first += 16)
    {
        RowWords w = load_row(a, b, stride, x, y, first, count, width);
        [ForceUnroll]
        for (uint j = 0; j < 16; j++)
            differ |= (w.a[j] ^ w.b[j]) & visible_mask(x, first + j, count, width);
    }
    return differ != 0;
}

// The sum of absolute differences between the `count` samples from (x, y) of planes `a` and `b`,
// leaving out samples at or past column `width`: zero exactly where row_differs finds none.
uint row_sad(uint* a, uint* b, uint stride, uint x, uint y, uint count, uint width)
{
    uint sad = 0;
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
                uint sa = (wa >> shift) & SAMPLE_MASK;
                uint sb = (wb >> shift) & SAMPLE_MASK;
                sad += sa > sb ? sa - sb : sb - sa;
            }
        }
    }
    return sad;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void static_sb(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID, uniform StaticParams p)
{
    uint t = local.x;
    uint sb_row = group.x / p.sb_cols;
    uint sb_col = group.x % p.sb_cols;
    if (t == 0)
    {
        g_changed = 0;
        g_unsettled = 0;
        g_sad = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    bool changed = false;
    uint y = sb_row * 64 + t;
    if (y < p.height)
    {
        uint sad = row_sad(p.source_y, p.prev_y, p.stride_y, sb_col * 64, y, 64, p.width);
        changed = sad != 0;
        if (changed)
            InterlockedAdd(g_sad, sad);
    }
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
    uint r = sb_row * 8 + t / 8;
    uint c = sb_col * 8 + t % 8;
    if (r < p.mi_rows && c < p.mi_cols && (p.prev_grid[r * p.mi_cols + c] & 0x10) == 0)
        InterlockedOr(g_unsettled, 1u);
    GroupMemoryBarrierWithGroupSync();
    if (t == 0)
    {
        p.saved[group.x] = p.ages[group.x];
        uint age = g_changed != 0 ? 0 : min(p.ages[group.x] + 1, p.settle_frames);
        p.ages[group.x] = age;
        bool settled = g_unsettled == 0 || age >= p.settle_frames;
        p.statics[group.x] = g_changed != 0 ? 0 : (settled ? 3 : 2);
        // Rounded up to 8-bit samples' scale: zero exactly where nothing differs.
        p.sads[group.x] = BIT_DEPTH > 8 ? (g_sad + 3) >> DEPTH_SHIFT : g_sad;
    }
}
