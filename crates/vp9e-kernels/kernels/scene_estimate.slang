// A scene change's size before it is coded, for rate_pick (D269, D270): the frame's histogram of
// the magnitudes of its blocks' transform coefficients. Each 8x8 block of the three planes that
// lies inside the frame takes the cheaper, by the sum of magnitudes, of two unnormalized 8x8
// Hadamard transforms: of its source, the DC coefficient left out (the block coded afresh), and of
// its difference from LAST (predicted unmoved); its coefficients go into BINS bins, four an octave
// (vp9e::estimate::bin). rate_pick weighs the histogram by each quantizer's weights to bound the
// frame's size there (vp9e_core::rate::change_q).
//
// Only a scene change is measured: each workgroup runs rate_pick's detection
// (vp9e_core::rate::detect_scene) on change detection's sums and the running average, which
// rate_pick moves only after, and returns at once for any other frame. A superblock whose source
// is unchanged, which the frame leaves static, adds nothing. One 64-thread workgroup per
// superblock in raster order: a thread per luma block, then threads 0-15 for U's blocks and for
// V's; the workgroup's histogram is added into the frame's, which rate_pick zeroes once it has
// read it.
//
// Planes hold lib/depth's samples. The histogram's magnitudes are on the scale of 8-bit ones.

import depth;
import tx_block;
import sizes32;

struct EstimateParams
{
    // The source's planes and LAST's, Y, U and V, of one size.
    uint* source_y;
    uint* source_u;
    uint* source_v;
    uint* last_y;
    uint* last_u;
    uint* last_v;
    // Per superblock in raster order: bit 1 set where its source is unchanged, from change
    // detection; and the sum of absolute differences of its luma from the previous frame's.
    uint* statics;
    uint* sads;
    // One word: scene detection's running average, as rate_pick finds it.
    uint* scene;
    // BINS words, zero before the frame: on a scene change, each superblock's histogram added in.
    uint* histogram;
    // Samples per row of luma and of chroma; the luma's visible size.
    uint stride_y;
    uint stride_uv;
    uint width;
    uint height;
    uint sb_cols;
    uint sb_count;
    // Scene detection (vp9e_core::rate::Scene): only 2 detects.
    uint scene_mode;
    uint pad;
};

// vp9e_core::rate's ESTIMATE_BINS, SCENE_MIN_SAD and SCENE_RATIO.
static const uint BINS = 52;
static const uint64_t SCENE_MIN_SAD = 20000;
static const uint64_t SCENE_RATIO = 8;

static groupshared uint64_t g_sums[64];
static groupshared uint g_samples;
static groupshared uint g_zero;
static groupshared uint g_hist[BINS];

typealias Block = int[64];

// The unnormalized 8x8 Hadamard transform of x: butterflies along rows, then columns. Only the
// coefficients' magnitudes matter here, not their order; x[0] ends as the sum of all 64, the DC
// coefficient.
Block hadamard8(Block x)
{
    [ForceUnroll]
    for (uint pass = 0; pass < 2; pass++)
    {
        [ForceUnroll]
        for (uint line = 0; line < 8; line++)
        {
            [ForceUnroll]
            for (uint stage = 0; stage < 3; stage++)
            {
                [ForceUnroll]
                for (uint i = 0; i < 8; i++)
                {
                    uint len = 1u << stage;
                    if ((i & len) == 0)
                    {
                        uint a = pass == 0 ? line * 8 + i : i * 8 + line;
                        uint b = pass == 0 ? line * 8 + i + len : (i + len) * 8 + line;
                        int u = x[a];
                        int v = x[b];
                        x[a] = u + v;
                        x[b] = u - v;
                    }
                }
            }
        }
    }
    return x;
}

// A magnitude's bin: itself below 4, then four bins an octave (vp9e::estimate::bin).
uint bin(uint v)
{
    if (v < 4)
        return v;
    uint e = firstbithigh(v);
    return 4 * (e - 1) + ((v >> (e - 2)) & 3);
}

// The block of a plane at (x0, y0), where it lies inside the plane's `width` by `height`: its
// coefficients into the histogram.
void estimate_block(uint* source, uint* last, uint stride, uint x0, uint y0, uint width,
                    uint height)
{
    if (x0 + 8 > width || y0 + 8 > height)
        return;
    // Predicted unmoved: the difference's transform, all 64 coefficients.
    Block r;
    [ForceUnroll]
    for (uint k = 0; k < 64; k++)
        r[k] = sample(source, stride, x0 + k % 8, y0 + k / 8)
               - sample(last, stride, x0 + k % 8, y0 + k / 8);
    r = hadamard8(r);
    uint inter = 0;
    [ForceUnroll]
    for (uint k = 0; k < 64; k++)
        inter += uint(abs(r[k]));
    // Coded afresh: the source's transform but its DC coefficient.
    Block s;
    [ForceUnroll]
    for (uint k = 0; k < 64; k++)
        s[k] = sample(source, stride, x0 + k % 8, y0 + k / 8);
    s = hadamard8(s);
    s[0] = 0;
    uint intra = 0;
    [ForceUnroll]
    for (uint k = 0; k < 64; k++)
        intra += uint(abs(s[k]));
    [ForceUnroll]
    for (uint k = 0; k < 64; k++)
    {
        uint v = uint(abs(inter < intra ? r[k] : s[k]));
        if (BIT_DEPTH > 8)
            v = (v + 2) >> DEPTH_SHIFT;
        if (v != 0)
            InterlockedAdd(g_hist[bin(v)], 1u);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void scene_estimate(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID,
                    uniform EstimateParams p)
{
    uint t = local.x;
    if (p.scene_mode != 2)
        return;
    if (t == 0)
    {
        g_samples = 0;
        g_zero = 0;
    }
    if (t < BINS)
        g_hist[t] = 0;
    GroupMemoryBarrierWithGroupSync();

    // rate_pick's detection: the superblocks off the border on a checkerboard, their mean against
    // the running average, and those unchanged.
    uint sb_cols = p.sb_cols;
    uint sb_rows = p.sb_count / sb_cols;
    uint64_t sum = 0;
    uint samples = 0;
    uint zero = 0;
    for (uint i = t; i < p.sb_count; i += 64)
    {
        uint row = i / sb_cols;
        uint col = i % sb_cols;
        if (row > 0 && col > 0 && row + 1 < sb_rows && col + 1 < sb_cols && (row & 1) == (col & 1))
        {
            uint sad = p.sads[i];
            sum += sad;
            samples++;
            if (sad == 0)
                zero++;
        }
    }
    g_sums[t] = sum;
    InterlockedAdd(g_samples, samples);
    InterlockedAdd(g_zero, zero);
    GroupMemoryBarrierWithGroupSync();
    for (uint half = 32; half > 0; half >>= 1)
    {
        if (t < half)
            g_sums[t] += g_sums[t + half];
        GroupMemoryBarrierWithGroupSync();
    }
    uint64_t count = g_samples;
    uint64_t mean = count > 0 ? g_sums[0] / count : 0;
    uint64_t average = p.scene[0];
    if (!(mean > max(SCENE_MIN_SAD, average * SCENE_RATIO) && g_zero < (g_samples >> 2)))
        return;

    uint sb = group.x;
    if ((p.statics[sb] & 2) == 0)
    {
        uint sx = sb % sb_cols;
        uint sy = sb / sb_cols;
        uint cw = (p.width + 1) / 2;
        uint ch = (p.height + 1) / 2;
        estimate_block(p.source_y, p.last_y, p.stride_y, sx * 64 + (t % 8) * 8,
                       sy * 64 + (t / 8) * 8, p.width, p.height);
        // U's blocks, then V's, each in a statement of its own: lanes choosing between buffers in
        // one read wrong values on the Arc A380 (D188).
        uint cx = sx * 32 + (t % 4) * 8;
        uint cy = sy * 32 + (t / 4) * 8;
        if (t < 16)
            estimate_block(p.source_u, p.last_u, p.stride_uv, cx, cy, cw, ch);
        if (t < 16)
            estimate_block(p.source_v, p.last_v, p.stride_uv, cx, cy, cw, ch);
    }
    GroupMemoryBarrierWithGroupSync();
    if (t < BINS && g_hist[t] != 0)
        InterlockedAdd(p.histogram[t], g_hist[t]);
}
