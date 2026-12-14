// Each changed superblock's jump, for motion_search: of the moves straight up, down, left or right
// by 13 to 64 samples at a quarter of the size (to 256 at full size; 63 down and right), the one
// whose sum of absolute differences predicts the superblock's 16x16 there from LAST best, ties to
// the shorter, where that sum is under half of every such move's of at most 12, not moving among
// them: those the search finds around zero. A pane of text or a list jumps in a single frame
// farther than the search reaches, and no vector of the previous frame foresees it; the
// superblock's blocks then also search around its jump (D267). Far moves that only beat near ones
// took scrolls and pans, which the search follows near zero, to far matches that cost more bits
// than they saved; a pane's jump takes well under half. One 256-thread workgroup per superblock in
// raster order, a thread per move; with `use_statics`, static superblocks get none.
//
// Planes are 8-bit, four samples to a word. Samples past a plane's visible edges repeat the edge,
// as the decoder's prediction reads LAST.

import tx_block;
import sizes32;

struct JumpParams
{
    // The source and LAST at a quarter of the size.
    uint* source;
    uint* last;
    // With use_statics: one word per superblock in raster order, bit 0 set where it is static.
    uint* statics;
    // Per superblock in raster order: its jump at a quarter of the size, the row in the low 16 bits
    // and the column in the high 16; 0 for none.
    uint* jumps;
    // Samples per row, a multiple of 4, and the visible size, at a quarter of the size.
    uint stride;
    uint width;
    uint height;
    // Superblocks across.
    uint sb_cols;
    uint use_statics;
    uint pad;
};

// The superblock's 16x16 at a quarter of the size; LAST's columns over the 64 rows above it to the
// 64 below it, rows padded to 17 so threads reading rows a move apart use different banks (at 16,
// every thread of a warp read one of two banks); LAST's rows from 64 columns left of it to 64 right
// of it, 144 a row.
static const uint FAR = 64;
static const uint SPAN = 16 + 2 * FAR;
static const uint PITCH = 17;
static groupshared int g_source[16 * 16];
static groupshared int g_column[SPAN * PITCH];
static groupshared int g_row[16 * SPAN];
static groupshared uint g_key[256];

// The sample at (x, y) of a plane, past its visible edges clamped to them.
int at(uint* plane, uint stride, int x, int y, uint width, uint height)
{
    return sample(plane, stride, uint(clamp(x, 0, int(width) - 1)), uint(clamp(y, 0, int(height) - 1)));
}

// The least of the workgroup's keys.
uint least(uint key, uint t)
{
    g_key[t] = key;
    GroupMemoryBarrierWithGroupSync();
    for (uint half = 128; half > 0; half >>= 1)
    {
        if (t < half)
            g_key[t] = min(g_key[t], g_key[t + half]);
        GroupMemoryBarrierWithGroupSync();
    }
    uint result = g_key[0];
    GroupMemoryBarrierWithGroupSync();
    return result;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void motion_jumps(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID, uniform JumpParams p)
{
    uint t = local.x;
    if (p.use_statics != 0 && (p.statics[group.x] & 1) != 0)
    {
        if (t == 0)
            p.jumps[group.x] = 0;
        return;
    }
    int qx = int(group.x % p.sb_cols) * 16;
    int qy = int(group.x / p.sb_cols) * 16;
    g_source[t] = at(p.source, p.stride, qx + int(t % 16), qy + int(t / 16), p.width, p.height);
    for (uint k = t; k < SPAN * 16; k += 256)
    {
        g_column[(k / 16) * PITCH + k % 16] = at(p.last, p.stride, qx + int(k % 16),
                                                 qy - int(FAR) + int(k / 16), p.width, p.height);
        g_row[k] = at(p.last, p.stride, qx - int(FAR) + int(k % SPAN), qy + int(k / SPAN), p.width,
                      p.height);
    }
    GroupMemoryBarrierWithGroupSync();

    // Thread t: a move of t - 64 rows for t below 128, else of t - 192 columns; its key orders it by
    // its sum, then its length, then t. Rows and columns take separate loops, a whole warp each:
    // lanes choosing between two arrays in one loop read wrong values on the Arc A380 (D188). Four
    // sums, so loads overlap.
    uint i = t % 128;
    uint sums[4] = { 0, 0, 0, 0 };
    if (t < 128)
    {
        for (uint k = 0; k < 16 * 16; k += 4)
        {
            [ForceUnroll]
            for (uint j = 0; j < 4; j++)
                sums[j] += uint(abs(g_source[k + j] - g_column[((k + j) / 16 + i) * PITCH + (k + j) % 16]));
        }
    }
    else
    {
        for (uint k = 0; k < 16 * 16; k += 4)
        {
            [ForceUnroll]
            for (uint j = 0; j < 4; j++)
                sums[j] += uint(abs(g_source[k + j] - g_row[((k + j) / 16) * SPAN + (k + j) % 16 + i]));
        }
    }
    uint sad = sums[0] + sums[1] + sums[2] + sums[3];
    uint d = uint(abs(int(i) - int(FAR)));
    uint key = (sad << 16) | (d << 9) | t;
    uint near = least(d <= 12 ? key : 0xffffffffu, t);
    uint far = least(d > 12 ? key : 0xffffffffu, t);
    if (t == 0)
    {
        uint c = far & 0x1ff;
        int move = int(c % 128) - int(FAR);
        uint jump = 0;
        if ((far >> 16) * 2 < (near >> 16))
            jump = c < 128 ? uint(move) & 0xffffu : uint(move) << 16;
        p.jumps[group.x] = jump;
    }
}
