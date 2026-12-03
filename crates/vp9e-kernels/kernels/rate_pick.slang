// A P frame's quantizer and the superblocks it codes, chosen once change detection has
// classified them (D38, D41, D45), as vp9e_core::rate::pick_frame chooses them on the CPU, integer
// for integer:
//
// - Changed superblocks are coded. So is an unchanged one last coded at a coarser quantizer than
//   the frame's, which the frame refines, or at the frame's own if it has not settled; the others
//   stay static.
// - At a constant quantizer the frame codes every such superblock, its quantizer raised only by
//   the size cap.
// - Under a bitrate the changed macroblocks take the last step of libvpx's one-pass CBR
//   (vp9_rc_regulate_q and adjust_q_cbr over them, then the size cap), and the target they leave
//   refines. A frame with nothing changed refines at the quantizer with twice the bits per
//   macroblock of the coarsest superblock left, down to the session's minimum, or, when its
//   target cannot pay for one whole superblock of that step, at the finest quantizer it can.
// - Refinement goes coarsest last quantizer first, then the unsettled superblocks at the frame's
//   quantizer, in raster order within each, while the total fits, priced at its own correction
//   factor (D47). A refined superblock costs its bits from its last quantizer to the frame's plus
//   `recode_bits` a macroblock; an unsettled one at its own quantizer costs as fresh content.
//
// The kernel then copies what depends on the quantizer from the session's table for the frame's
// coding and filter kernels, writes the quantizer and its loop filter level into the frame's
// header, marks the superblocks the frame leaves static, and sets the last quantizer of those it
// codes.
//
// One 256-thread workgroup. Each thread takes a contiguous run of superblocks, so raster order is
// the order of the threads, then of each run; every sum is of integers, the same in any order.

// What a frame's pick reads, from a buffer.
struct PickFrame
{
    // Per superblock in raster order: bit 1 set where its source is unchanged, and bit 0 where it
    // has also settled, from change detection. The kernel rewrites bit 0: set where the frame
    // leaves the superblock static.
    uint* statics;
    // Per superblock: the quantizer index it was last coded at, which the kernel sets for those
    // the frame codes, keeping the values it found in `saved_q` for a frame that is replaced.
    uint* last_q;
    uint* saved_q;
    // Bits per macroblock at each quantizer index, scaled by 2^9: 256 of them. Then the same for
    // refinement, at its own correction factor.
    int* bits_per_mb;
    int* refine_bits_per_mb;
    // What depends on the quantizer, PICKED_WORDS words for each index: the inter kernel's
    // quantizers, sad per bit and rdmult, the loop filter level, and the filter levels.
    uint* table;
    // Out: this frame's PICKED_WORDS words.
    uint* picked;
    // Out, in host memory: the quantizer index; the changed macroblocks; the refinement's bits
    // that scale with its factor, in 256ths of a macroblock of refinement at the quantizer; the
    // unchanged superblocks the frame codes; the superblocks left with something to gain; the
    // macroblocks refined from a coarser quantizer.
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
    // What re-coding a macroblock costs before any residual, scaled by 2^9.
    uint recode_bits;
    // Where the headers start in `header`, and where the loop filter level (6 bits) and the
    // quantizer index (8 bits) sit in them, in bits from that start.
    uint header_byte;
    uint lf_bit;
    uint q_bit;
    uint mi_rows;
    uint mi_cols;
    uint sb_cols;
    uint sb_count;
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
// No rank: a superblock the frame does not refine, or no rank the frame takes only part of.
static const uint NONE = 256;

// A thread's sums, then the scan of the partial rank's macroblocks.
static groupshared uint g_mbs[256];
// Macroblocks of the unchanged superblocks by the quantizer each was last coded at, and of the
// unsettled ones.
static groupshared uint g_unchanged[256];
static groupshared uint g_unsettled[256];
// One more than the coarsest last quantizer above the floor; 0 for none.
static groupshared uint g_coarsest;
// At a constant quantizer: what coding everything it may at each quantizer costs, scaled by 2^9.
static groupshared int64_t g_everything[256];
static groupshared uint g_q;
static groupshared uint g_partial;
static groupshared uint g_allowed;
// The refinement of the ranks taken whole: its bits that scale with its factor, scaled by 2^9,
// and the macroblocks refined from a coarser quantizer.
static groupshared int64_t g_scaled;
static groupshared uint g_recoded;
static groupshared uint g_partial_mbs;
static groupshared uint g_refined;
static groupshared uint g_pending;

// libvpx's macroblocks of superblock i: 16x16 blocks of the 8x8 grid, rounded up.
uint superblock_mbs(PickFrame* f, uint i)
{
    uint col = i % f.sb_cols;
    uint row = i / f.sb_cols;
    uint cols = min(8u, f.mi_cols - col * 8);
    uint rows = min(8u, f.mi_rows - row * 8);
    return ((cols + 1) / 2) * ((rows + 1) / 2);
}

int64_t per_mb(PickFrame* f, uint q)
{
    return max(int64_t(f.bits_per_mb[q]), int64_t(0));
}

int64_t refine_per_mb(PickFrame* f, uint q)
{
    return max(int64_t(f.refine_bits_per_mb[q]), int64_t(0));
}

// A macroblock's refinement from quantizer `last` to `q`, scaled by 2^9: the bits between the two,
// which scale with the refinement factor, then those and the re-coding overhead.
int64_t scaled(PickFrame* f, uint q, uint last)
{
    return max(refine_per_mb(f, q) - refine_per_mb(f, last), int64_t(0));
}

int64_t refine(PickFrame* f, uint q, uint last)
{
    return scaled(f, q, last) + int64_t(f.recode_bits);
}

// The predicted bits of `coded` changed macroblocks at quantizer index `q`
// (vp9_estimate_bits_at_q).
int64_t predicted(PickFrame* f, uint q, uint coded)
{
    return max((per_mb(f, q) * int64_t(coded)) >> MB_BITS, OVERHEAD_BITS);
}

// The quantizer of `coded` changed macroblocks under a bitrate: vp9e_core::rate::pick_q.
uint regulate(PickFrame* f, uint coded)
{
    uint64_t target = f.target > 0 ? uint64_t(f.target) : uint64_t(0);
    int64_t per_target = int64_t(min((target << MB_BITS) / uint64_t(coded), uint64_t(INT_MAX)));
    uint q = f.worst;
    int64_t last_error = INT_MAX;
    for (uint i = f.best; i <= f.worst; i++)
    {
        int64_t at = int64_t(f.bits_per_mb[i]);
        int64_t diff = clamp(per_target - at, -INT_MAX, INT_MAX);
        if (at <= per_target)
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
    while (q < 255 && predicted(f, q, coded) > f.limit)
        q++;
    return q;
}

// The quantizer a frame with nothing changed refines to from `last`, the coarsest last quantizer
// above `floor`: the first below it with twice its bits per macroblock of refinement, or `floor`.
uint refinement_q(PickFrame* f, uint last, uint floor)
{
    int64_t goal = refine_per_mb(f, last) * 2;
    uint q = last;
    while (q > floor)
    {
        q--;
        if (refine_per_mb(f, q) >= goal)
            return q;
    }
    return floor;
}

// The rank of an unchanged superblock among those a frame at `q` may refine, coarsest last
// quantizer first and the unsettled ones at `q` last; NONE where the frame cannot gain from it.
uint rank_of(uint kind, uint last, uint q)
{
    if (last > q)
        return 255 - last;
    if (last == q && (kind & 1) == 0)
        return 255 - q;
    return NONE;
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
    uint run = (f.sb_count + 255) / 256;
    uint first = min(t * run, f.sb_count);
    uint end = min(first + run, f.sb_count);
    uint floor = f.fixed != 0 ? f.fixed_q : f.range_low;
    g_unchanged[t] = 0;
    g_unsettled[t] = 0;
    if (t == 0)
    {
        g_coarsest = 0;
        g_partial_mbs = 0;
        g_refined = 0;
        g_pending = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    uint changed = 0;
    for (uint i = first; i < end; i++)
    {
        uint kind = f.statics[i];
        uint mbs = superblock_mbs(f, i);
        if ((kind & 2) == 0)
        {
            changed += mbs;
            continue;
        }
        uint last = f.last_q[i];
        InterlockedAdd(g_unchanged[last], mbs);
        if ((kind & 1) == 0)
            InterlockedAdd(g_unsettled[last], mbs);
        if (last > floor)
            InterlockedMax(g_coarsest, last + 1);
    }
    g_mbs[t] = changed;
    GroupMemoryBarrierWithGroupSync();
    for (uint half = 128; half > 0; half /= 2)
    {
        if (t < half)
            g_mbs[t] += g_mbs[t + half];
        GroupMemoryBarrierWithGroupSync();
    }
    uint changed_mbs = g_mbs[0];
    if (f.fixed != 0)
    {
        int64_t bits = per_mb(f, t) * int64_t(changed_mbs);
        for (uint last = t + 1; last < 256; last++)
            bits += refine(f, t, last) * int64_t(g_unchanged[last]);
        g_everything[t] = bits + refine_per_mb(f, t) * int64_t(g_unsettled[t]);
    }
    GroupMemoryBarrierWithGroupSync();

    if (t == 0)
    {
        uint q;
        int64_t budget = 0;
        bool unlimited = f.fixed != 0;
        if (unlimited)
        {
            q = f.fixed_q;
            while (q < 255 && max(g_everything[q] >> MB_BITS, OVERHEAD_BITS) > f.limit)
                q++;
        }
        else
        {
            int64_t room = min(f.target, f.limit) * int64_t(1 << MB_BITS);
            if (changed_mbs > 0)
            {
                q = regulate(f, changed_mbs);
                budget = room - per_mb(f, q) * int64_t(changed_mbs);
            }
            else
            {
                bool unsettled = false;
                for (uint i = 0; i < 256; i++)
                    unsettled = unsettled || g_unsettled[i] != 0;
                if (g_coarsest != 0)
                {
                    uint last = g_coarsest - 1;
                    q = min(refinement_q(f, last, floor), f.range_high);
                    // A step too large for the target refines nothing, then or ever after.
                    if (refine(f, q, last) * 16 > room)
                    {
                        uint end = min(last, f.range_high + 1);
                        for (uint step = q + 1; step < end; step++)
                        {
                            if (refine(f, step, last) * 16 <= room)
                            {
                                q = step;
                                break;
                            }
                        }
                    }
                }
                else
                {
                    q = unsettled ? floor : f.worst;
                }
                budget = room;
            }
        }
        // The ranks the frame takes whole, then the one it takes in part, if any.
        uint top = 255 - q;
        int64_t spent = 0;
        int64_t scaled_bits = 0;
        uint recoded = 0;
        uint partial = NONE;
        uint allowed = 0;
        for (uint rank = 0; rank <= top; rank++)
        {
            uint mbs = rank < top ? g_unchanged[255 - rank] : g_unsettled[q];
            int64_t scaled_per_mb = rank < top ? scaled(f, q, 255 - rank) : refine_per_mb(f, q);
            int64_t cost_per_mb = scaled_per_mb + (rank < top ? int64_t(f.recode_bits) : 0);
            int64_t cost = cost_per_mb * int64_t(mbs);
            if (!unlimited && spent + cost > budget)
            {
                partial = rank;
                int64_t left = max(budget - spent, int64_t(0)) / max(cost_per_mb, int64_t(1));
                allowed = uint(min(left, int64_t(0xffffffff)));
                break;
            }
            spent += cost;
            scaled_bits += scaled_per_mb * int64_t(mbs);
            if (rank < top)
                recoded += mbs;
        }
        g_q = q;
        g_partial = partial;
        g_allowed = allowed;
        g_scaled = scaled_bits;
        g_recoded = recoded;
    }
    GroupMemoryBarrierWithGroupSync();

    uint q = g_q;
    uint partial = g_partial;
    // The partial rank's macroblocks in this thread's run, and those of the runs before it.
    uint mine = 0;
    if (partial != NONE)
    {
        for (uint i = first; i < end; i++)
        {
            uint kind = f.statics[i];
            if ((kind & 2) != 0 && rank_of(kind, f.last_q[i], q) == partial)
                mine += superblock_mbs(f, i);
        }
    }
    g_mbs[t] = mine;
    GroupMemoryBarrierWithGroupSync();
    for (uint offset = 1; offset < 256; offset *= 2)
    {
        uint add = t >= offset ? g_mbs[t - offset] : 0;
        GroupMemoryBarrierWithGroupSync();
        g_mbs[t] += add;
        GroupMemoryBarrierWithGroupSync();
    }
    uint prefix = g_mbs[t] - mine;

    uint refined = 0;
    uint pending = 0;
    uint partial_mbs = 0;
    for (uint i = first; i < end; i++)
    {
        uint kind = f.statics[i];
        uint last = f.last_q[i];
        bool code = true;
        if ((kind & 2) != 0)
        {
            uint rank = rank_of(kind, last, q);
            if (rank == NONE || rank > partial)
            {
                code = false;
            }
            else if (rank == partial)
            {
                uint mbs = superblock_mbs(f, i);
                code = prefix + mbs <= g_allowed;
                prefix += mbs;
                if (code)
                    partial_mbs += mbs;
            }
            if (code)
                refined++;
        }
        uint after = code ? q : last;
        f.saved_q[i] = last;
        f.last_q[i] = after;
        f.statics[i] = (kind & 2) | (code ? 0u : 1u);
        if (code || after > floor)
            pending++;
    }
    InterlockedAdd(g_refined, refined);
    InterlockedAdd(g_pending, pending);
    InterlockedAdd(g_partial_mbs, partial_mbs);
    GroupMemoryBarrierWithGroupSync();

    if (t == 0)
    {
        int64_t scaled_bits = g_scaled;
        uint recoded = g_recoded;
        if (partial != NONE)
        {
            bool refined_from_coarser = partial < 255 - q;
            int64_t scaled_per_mb =
                refined_from_coarser ? scaled(f, q, 255 - partial) : refine_per_mb(f, q);
            scaled_bits += scaled_per_mb * int64_t(g_partial_mbs);
            if (refined_from_coarser)
                recoded += g_partial_mbs;
        }
        int64_t at = refine_per_mb(f, q);
        int64_t effective = at > 0 ? (scaled_bits * 256) / at : int64_t(0);
        f.result[0] = q;
        f.result[1] = changed_mbs;
        f.result[2] = uint(min(effective, int64_t(0xffffffff)));
        f.result[3] = g_refined;
        f.result[4] = g_pending;
        f.result[5] = recoded;
        uint start = f.header_byte * 8;
        write_bits(f.header, start + f.lf_bit, 6, f.table[q * PICKED_WORDS + LF_LEVEL_WORD]);
        write_bits(f.header, start + f.q_bit, 8, q);
    }
    GroupMemoryBarrierWithGroupSync();
    if (t < PICKED_WORDS)
        f.picked[t] = f.table[g_q * PICKED_WORDS + t];
}
