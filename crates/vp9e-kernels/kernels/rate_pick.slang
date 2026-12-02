// A P frame's quantizer, chosen once the frame's static superblocks are known (D38): the last
// step of libvpx's one-pass CBR, vp9_rc_regulate_q and adjust_q_cbr, over the macroblocks the
// frame codes, then the size cap, as vp9e_core::rate::pick_q takes them on the CPU, integer for
// integer. The host gives the frame's target, bounds and bits per macroblock at each quantizer
// index; the kernel counts the macroblocks of the superblocks that are not static, chooses the
// quantizer, copies what depends on it from the session's table for the frame's coding and filter
// kernels, and writes it and its loop filter level into the frame's header.
//
// One 256-thread workgroup: the threads count the superblocks' macroblocks between them and sum
// them in a fixed order, and thread 0 chooses.

// What a frame's pick reads, from a buffer.
struct PickFrame
{
    // Per superblock in raster order: 1 where it is static.
    uint* statics;
    // Bits per macroblock at each quantizer index, scaled by 2^9: 256 of them.
    int* bits_per_mb;
    // What depends on the quantizer, PICKED_WORDS words for each index: the inter kernel's
    // quantizers, sad per bit and rdmult, the loop filter level, and the filter levels.
    uint* table;
    // Out: this frame's PICKED_WORDS words.
    uint* picked;
    // Out, in host memory: the quantizer index, then the macroblocks coded.
    uint* result;
    // The frame's headers, in host memory, from byte `header_byte`.
    uint* header;
    // The frame's target, and the largest size its prediction may reach: half the cap. Bits.
    int64_t target;
    int64_t limit;
    // Nonzero: the quantizer is `fixed_q`, but for the cap.
    uint fixed;
    uint fixed_q;
    // The quantizers regulation searches, best to worst.
    uint best;
    uint worst;
    // 0: no window; 1: the quantizer stays in window_low..window_high; 2: the same, or halfway
    // past the high end after an overshoot.
    uint window;
    uint window_low;
    uint window_high;
    // The quantizers a bitrate may choose.
    uint range_low;
    uint range_high;
    // Nonzero: the target is at the largest a frame may have, and the quantizer may pass `worst`.
    uint beyond_worst;
    // Where the headers start in `header`, and where the loop filter level (6 bits) and the
    // quantizer index (8 bits) sit in them, in bits from that start.
    uint header_byte;
    uint lf_bit;
    uint q_bit;
    uint mi_rows;
    uint mi_cols;
    uint sb_cols;
    uint sb_count;
    uint pad;
};

struct PickParams
{
    PickFrame* frame;
};

static const uint PICKED_WORDS = 80;
// The word of a table entry that holds the loop filter level.
static const uint LF_LEVEL_WORD = 14;
// libvpx's FRAME_OVERHEAD_BITS and BPER_MB_NORMBITS.
static const int64_t OVERHEAD_BITS = 200;
static const uint MB_BITS = 9;
static const int64_t INT_MAX = 0x7fffffff;

static groupshared uint g_mbs[256];
static groupshared uint g_q;

// The predicted bits of `coded` macroblocks at quantizer index `q` (vp9_estimate_bits_at_q).
int64_t predicted(PickFrame* f, uint q, uint coded)
{
    int64_t per_mb = max(int64_t(f.bits_per_mb[q]), int64_t(0));
    return max((per_mb * int64_t(coded)) >> MB_BITS, OVERHEAD_BITS);
}

uint pick(PickFrame* f, uint coded)
{
    uint q;
    if (f.fixed != 0)
    {
        q = f.fixed_q;
    }
    else if (coded == 0)
    {
        // Nothing coded: the quantizer changes no bits, and the worst disturbs nothing.
        q = f.worst;
    }
    else
    {
        uint64_t target = f.target > 0 ? uint64_t(f.target) : uint64_t(0);
        int64_t per_mb = int64_t(min((target << MB_BITS) / uint64_t(coded), uint64_t(INT_MAX)));
        q = f.worst;
        int64_t last_error = INT_MAX;
        for (uint i = f.best; i <= f.worst; i++)
        {
            int64_t at = int64_t(f.bits_per_mb[i]);
            int64_t diff = clamp(per_mb - at, -INT_MAX, INT_MAX);
            if (at <= per_mb)
            {
                q = diff <= last_error ? i : (i == 0 ? 0 : i - 1);
                break;
            }
            last_error = -diff;
        }
        if (f.window != 0)
        {
            uint clamped = clamp(q, f.window_low, f.window_high);
            q = f.window == 2 && q > clamped ? (q + clamped) >> 1 : clamped;
        }
        q = clamp(q, f.range_low, f.range_high);
        if (q > f.worst && f.beyond_worst == 0)
            q = f.worst;
    }
    while (q < 255 && predicted(f, q, coded) > f.limit)
        q++;
    return q;
}

// Writes the low `bits` bits of `value`, most significant first, from bit `at` of the bytes that
// `words` holds four to a word.
void write_bits(uint* words, uint at, uint bits, uint value)
{
    for (uint i = 0; i < bits; i++)
    {
        uint bit = at + i;
        uint byte = bit / 8;
        uint mask = 1u << ((byte % 4) * 8 + 7 - bit % 8);
        if (((value >> (bits - 1 - i)) & 1) != 0)
            words[byte / 4] |= mask;
        else
            words[byte / 4] &= ~mask;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void rate_pick(uint3 local: SV_GroupThreadID, uniform PickParams p)
{
    PickFrame* f = p.frame;
    uint t = local.x;
    // libvpx's macroblocks: 16x16 blocks of the 8x8 grid, rounded up, 16 to a superblock at most.
    uint mbs = 0;
    for (uint i = t; i < f.sb_count; i += 256)
    {
        if (f.statics[i] == 0)
        {
            uint col = i % f.sb_cols;
            uint row = i / f.sb_cols;
            uint cols = min(8u, f.mi_cols - col * 8);
            uint rows = min(8u, f.mi_rows - row * 8);
            mbs += ((cols + 1) / 2) * ((rows + 1) / 2);
        }
    }
    g_mbs[t] = mbs;
    GroupMemoryBarrierWithGroupSync();
    for (uint half = 128; half > 0; half /= 2)
    {
        if (t < half)
            g_mbs[t] += g_mbs[t + half];
        GroupMemoryBarrierWithGroupSync();
    }
    if (t == 0)
    {
        uint coded = g_mbs[0];
        uint q = pick(f, coded);
        g_q = q;
        f.result[0] = q;
        f.result[1] = coded;
        uint start = f.header_byte * 8;
        write_bits(f.header, start + f.lf_bit, 6, f.table[q * PICKED_WORDS + LF_LEVEL_WORD]);
        write_bits(f.header, start + f.q_bit, 8, q);
    }
    GroupMemoryBarrierWithGroupSync();
    if (t < PICKED_WORDS)
        f.picked[t] = f.table[g_q * PICKED_WORDS + t];
}
