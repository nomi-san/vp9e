// A P frame's quantizer and the superblocks it codes, chosen once change detection has
// classified them (D38, D41, D45, D48, D97), as vp9e_core::rate::pick_frame chooses them on the
// CPU, integer for integer:
//
// - Changed superblocks are coded. So is an unchanged one last coded at a coarser quantizer than
//   the frame's, which the frame refines, or at the frame's own if it has not settled; the others
//   stay static.
// - At a constant quantizer the frame codes every such superblock, its quantizer raised only by
//   the size cap.
// - Under a bitrate the changed macroblocks take the last step of libvpx's one-pass CBR
//   (vp9_rc_regulate_q and adjust_q_cbr over them, then the size cap), and the target they leave
//   refines. While unchanged superblocks wait above the floor, the changed macroblocks' target
//   is the frame's less refinement's demand at their quantizer, every superblock the frame may
//   refine at its price, at most three quarters of it; found twice from the quantizer the whole
//   target gives. A frame with nothing changed refines at the quantizer with twice the bits per
//   macroblock of the coarsest superblock left, down to the session's minimum, or, when its
//   target cannot pay for the superblock it would refine first, at the finest quantizer it can.
//   So does a frame whose changed macroblocks are under 1% of the frame's
//   (vp9e_core::rate::few_changed, D169): their prediction at the quantizer comes off the target
//   first, and the quantizer rises, at most to the range's high end, until they fit it.
// - Refinement goes coarsest last quantizer first, then the unsettled superblocks at the frame's
//   quantizer, in raster order within each, while the total fits. Each superblock is priced from
//   its own last fresh or refinement coding (its history): those bits less the re-coding, times
//   the model's ratio of the step to that coding's step, at least half a fresh coding's for a
//   refinement, or an eighth of them to settle at its own quantizer; at the refinement factor,
//   and for a refinement no less than vp9e_core::rate::residual_price, libvpx's Laplacian model
//   of the residual it codes against the previous reconstruction, from residual_sse (D163); then
//   the re-coding of its macroblocks.
//
// - Under a bitrate, a frame whose changed macroblocks are at least three quarters of the frame's
//   refreshes moved content as libvpx's cyclic refresh does (D137): from where the last frame's
//   scan stopped, wrapping around, each changed superblock last coded coarser than the refresh
//   quantizer, until the quota of 8x8 blocks is taken or the scan is back at its start.
// - Before all this, scene detection (D156), vp9e_core::rate::detect_scene: the mean of change
//   detection's sums over the superblocks off the frame's border on a checkerboard against the
//   running average, which it moves. A frame that finds a scene change is picked as
//   vp9e_core::rate::Pick::scene_change describes, at the quantizer vp9e_core::rate::change_q
//   gives (D270): the finest of the range at which scene_estimate's histogram, weighed by the
//   quantizer's bounds, fits the target, the configured worst where none does. Regulation
//   searches that quantizer alone, without the window, and a frame with nothing changed takes it
//   as its worst.
//
// The kernel then copies what depends on the quantizer from the session's table for the frame's
// coding and filter kernels, and that of the refresh quantizer after it, marks the superblocks the
// frame leaves static and those it refreshes, and sets the last quantizer of those it codes. At
// the range's coarsest quantizer a bit weighs what the host says instead, more the further the
// link is behind (D290, vp9e_core::rate::Weights).
//
// One 256-thread workgroup. Each thread takes a contiguous run of superblocks, so raster order is
// the order of the threads, then of each run; every sum is of integers, the same in any order.

// What a frame's pick reads, from a buffer.
struct PickFrame
{
    // Per superblock in raster order: bit 1 set where its source is unchanged, and bit 0 where it
    // has also settled, from change detection. The kernel rewrites bit 0: set where the frame
    // leaves the superblock static; and sets bit 2 where it refreshes it.
    uint* statics;
    // Per superblock: the quantizer index it was last coded at, which the kernel sets for those
    // the frame codes, keeping the values it found in `saved_q` for a frame that is replaced.
    uint* last_q;
    uint* saved_q;
    // Per superblock: its history (D48), the bits of its last fresh or refinement coding above the
    // quantizer index it refined from, 0 for fresh; kept in `saved_history` for a frame that is
    // replaced.
    uint* history;
    uint* saved_history;
    // Bits per macroblock at each quantizer index, scaled by 2^9: 256 of them.
    int* bits_per_mb;
    // What depends on the quantizer, PICKED_WORDS words for each index: the inter kernel's
    // quantizers, sad per bit and rdmult, the refresh quantizer, the loop filter level, and the
    // filter levels.
    uint* table;
    // Out: this frame's PICKED_WORDS words, then those of its refresh quantizer.
    uint* picked;
    // Out, in host memory: the quantizer index; the changed macroblocks; the refinement's bits
    // before the refinement factor; the unchanged superblocks the frame codes; the superblocks
    // left with something to gain; the macroblocks of the unchanged superblocks it codes; the
    // macroblocks it refreshes, their quantizer (the frame's for none), and the superblock the
    // next frame's refresh starts from; 1 for a scene change; and the residual model's price of
    // the refined superblocks it decides, whose bits the third word leaves out.
    uint* result;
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
    // The quantizers a bitrate may choose; 0, which no frame takes, at a constant quantizer.
    uint range_low;
    uint range_high;
    // Nonzero: the target is at the largest a frame may have, and the quantizer may pass `worst`.
    uint beyond_worst;
    // What re-coding a macroblock costs before any residual, scaled by 2^9.
    uint recode_bits;
    uint mi_rows;
    uint mi_cols;
    uint sb_cols;
    uint sb_count;
    // The refinement factor, 16.16.
    uint refinement_scale;
    // The static map's refresh words (D137): the superblock the refresh's scan starts from, kept
    // from frame to frame; out, the frame's segment tree probability 1 (REFRESH_TREE_PROB where it
    // refreshes, PLAIN_TREE_PROB where not); and out, where this frame's scan started, for a frame
    // that is coded again (D279). And the refresh's quota of 8x8 blocks, 0 for none.
    uint* refresh;
    uint refresh_cells;
    // Scene detection (D156): 0 none, 1 the running average only, 2 the average and the detection
    // (vp9e_core::rate::Scene).
    uint scene_mode;
    // Per superblock: the sum of absolute differences of its luma from the previous frame's, from
    // change detection. And the running average of the frame's sampled sums, a word the kernel
    // moves, keeping the value it found in `saved_scene` for a frame that is replaced.
    uint* sads;
    uint* scene;
    uint* saved_scene;
    // Per superblock: three words, its residual's squared error, luma, U and V, from residual_sse
    // (D163). And the residual model's tables: 104 rates, 104 normalized squares, then each
    // quantizer index's step (vp9e_core::rate's RESIDUAL_RATE_Q10, RESIDUAL_XSQ_Q10 and
    // residual_step).
    uint* sse;
    uint* residual;
    // On a scene change (D270): BINS words, scene_estimate's histogram of the frame's
    // coefficients' magnitudes, which the kernel zeroes once it has read them; and BINS weights for
    // each quantizer index, the bits each bin's coefficient may take there, scaled by 2^8
    // (vp9e::estimate::bound_weights).
    uint* histogram;
    uint* bounds;
    // What a bit weighs at range_high, in place of the table's words (D290).
    uint coarsest_sad_per_bit;
    uint coarsest_rdmult;
};

struct PickParams
{
    PickFrame* frame;
};

static const uint PICKED_WORDS = 80;
// The words of a table entry that hold what a bit weighs there (Picked::sad_per_bit and rdmult),
// and its refresh quantizer (Picked::refresh_q).
static const uint SAD_WORD = 12;
static const uint RDMULT_WORD = 13;
static const uint REFRESH_WORD = 14;
// The segment tree's probability that a block's id is 0 or 1 rather than 2 or 3, in a frame that
// refreshes and in one that does not: vp9e's statics::REFRESH_TREE_PROB and PLAIN_TREE_PROB.
static const uint REFRESH_TREE_PROB = 192;
static const uint PLAIN_TREE_PROB = 254;
// libvpx's FRAME_OVERHEAD_BITS and BPER_MB_NORMBITS.
static const int64_t OVERHEAD_BITS = 200;
static const uint MB_BITS = 9;
static const int64_t INT_MAX = 0x7fffffff;
// The most bits one superblock's refinement is priced at, before the factor and after it: a
// rank's sum over the 8,160 superblocks of an 8K frame fits 32 bits.
static const uint MAX_SB_BITS = (1u << 18) - 1;
// No rank: a superblock the frame does not refine, or no rank the frame takes only part of.
static const uint NONE = 256;
// The most of a P frame's target, in quarters, that refinement's demand takes from its changed
// macroblocks: vp9e_core::rate's RESERVE_QUARTERS (D97).
static const int64_t RESERVE_QUARTERS = 3;
// The residual model's weight in a refinement's price, 16.16, and its largest normalized square:
// vp9e_core::rate's RESIDUAL_WEIGHT and the model's bound (D163).
static const uint RESIDUAL_WEIGHT = 27525;
static const uint64_t RESIDUAL_MAX_XSQ_Q10 = 245727;
// What a scene change's mean sum must exceed, and its multiple of the running average:
// vp9e_core::rate's SCENE_MIN_SAD and SCENE_RATIO (D156).
static const uint64_t SCENE_MIN_SAD = 20000;
static const uint64_t SCENE_RATIO = 8;
// The bins of scene_estimate's histogram: vp9e_core::rate's ESTIMATE_BINS.
static const uint BINS = 52;

// A thread's sums, then the scan of the partial rank's costs.
static groupshared uint g_mbs[256];
// Each rank's cost, in bits.
static groupshared uint g_ranks[256];
// One more than the coarsest last quantizer above the floor; 0 for none.
static groupshared uint g_coarsest;
// Nonzero where an unchanged superblock has not settled.
static groupshared uint g_unsettled;
// The first superblock in raster order at the coarsest last quantizer; sb_count for none.
static groupshared uint g_first;
// At a constant quantizer: the refinement the frame would code at the quantizer tried, bits.
static groupshared uint g_sum;
static groupshared uint g_done;
static groupshared uint g_q;
// What refinement may spend, in bits.
static groupshared int64_t g_budget;
static groupshared uint g_partial;
static groupshared uint g_allowed;
static groupshared uint g_refined;
static groupshared uint g_pending;
static groupshared uint g_refinement;
static groupshared uint g_recoded;
// The residual model's price of the refined superblocks it decides (D163).
static groupshared uint g_model;
// The refresh quantizer, the frame's for none.
static groupshared uint g_rq;
// Scene detection: the sampled superblocks' sums, each thread's and then reduced; the samples, and
// those unchanged; nonzero where the frame is a scene change.
static groupshared uint64_t g_sads[256];
static groupshared uint g_samples;
static groupshared uint g_zero;
static groupshared uint g_scene;
// A scene change's histogram over the frame, and its quantizer (D270).
static groupshared uint64_t g_total[BINS];
static groupshared uint g_scene_q;

// libvpx's macroblocks of superblock i: 16x16 blocks of the 8x8 grid, rounded up.
uint superblock_mbs(PickFrame* f, uint i)
{
    uint col = i % f.sb_cols;
    uint row = i / f.sb_cols;
    uint cols = min(8u, f.mi_cols - col * 8);
    uint rows = min(8u, f.mi_rows - row * 8);
    return ((cols + 1) / 2) * ((rows + 1) / 2);
}

// The 8x8 blocks of superblock i inside the frame.
uint superblock_cells(PickFrame* f, uint i)
{
    uint col = i % f.sb_cols;
    uint row = i / f.sb_cols;
    return min(8u, f.mi_cols - col * 8) * min(8u, f.mi_rows - row * 8);
}

int64_t per_mb(PickFrame* f, uint q)
{
    return max(int64_t(f.bits_per_mb[q]), int64_t(0));
}

// libvpx's model_rd_norm: the rate of normalized square `xsq`, Q10 bits a sample.
uint residual_rate_norm(PickFrame* f, uint xsq)
{
    uint* tables = f.residual;
    uint tmp = (xsq >> 2) + 8;
    uint k = firstbithigh(tmp) - 3;
    uint xq = (k << 3) + ((tmp >> k) & 7);
    int a = int(((xsq - tables[104 + xq]) << 10) >> (2 + k));
    int b = 1024 - a;
    return uint((int(tables[xq]) * b + int(tables[xq + 1]) * a) >> 10);
}

// libvpx's vp9_model_rd_from_var_lapndz: the rate of squared error `sse` over 2^n_log2 samples at
// quantizer step `qstep`, in 1/512 bits. Under 2^29: a rate is at most 2^16 Q10 bits a sample.
uint residual_rate(PickFrame* f, uint sse, uint n_log2, uint qstep)
{
    if (sse == 0)
        return 0;
    uint64_t num = (uint64_t(qstep * qstep) << (n_log2 + 10)) + uint64_t(sse >> 1);
    uint64_t xsq = min(num / uint64_t(sse), RESIDUAL_MAX_XSQ_Q10);
    return ((residual_rate_norm(f, uint(xsq)) << n_log2) + 1) >> 1;
}

// Superblock i's residual model at quantizer index `q`, in bits: its luma over its cells x 64
// samples and each chroma plane over cells x 16: vp9e_core::rate::residual_bits.
uint residual_bits(PickFrame* f, uint i, uint q)
{
    uint qstep = f.residual[208 + q];
    uint* sse = f.sse;
    uint cells = superblock_cells(f, i);
    uint luma = firstbithigh(cells * 64);
    uint chroma = firstbithigh(cells * 16);
    uint rate = residual_rate(f, sse[3 * i], luma, qstep)
        + residual_rate(f, sse[3 * i + 1], chroma, qstep)
        + residual_rate(f, sse[3 * i + 2], chroma, qstep);
    return rate / 512;
}

// The least superblock i's refinement to `q` costs, outside the refinement factor: its residual
// model at RESIDUAL_WEIGHT, at most MAX_SB_BITS; nothing to settle at its own quantizer:
// vp9e_core::rate::residual_price. The product shifted right by 16 is put together from 16-bit
// halves in 32 bits (see refinement_cost); the weight is under 2^16.
uint residual_price(PickFrame* f, uint i, uint q)
{
    if (f.last_q[i] <= q)
        return 0;
    uint bits = residual_bits(f, i, q);
    uint price = (bits >> 16) * RESIDUAL_WEIGHT + (((bits & 0xffff) * RESIDUAL_WEIGHT) >> 16);
    return min(price, MAX_SB_BITS);
}

// What re-coding `mbs` macroblocks costs before any residual, in bits.
uint recode(PickFrame* f, uint mbs)
{
    return mbs * (f.recode_bits >> MB_BITS);
}

// Superblock i's refinement at quantizer `q`, in bits, before the refinement factor and the
// re-coding: vp9e_core::rate::refinement_bits.
uint refinement_bits(PickFrame* f, uint i, uint q)
{
    uint word = f.history[i];
    uint bits = word >> 8;
    uint from = word & 0xff;
    uint last = f.last_q[i];
    uint overhead = recode(f, superblock_mbs(f, i));
    int64_t net = int64_t(bits > overhead ? bits - overhead : 0u);
    int64_t priced;
    if (last > q)
    {
        int64_t step = max(per_mb(f, q) - per_mb(f, last), int64_t(0));
        int64_t before = from == 0 ? per_mb(f, last)
            : max(per_mb(f, last) - per_mb(f, from), per_mb(f, last) / 2);
        priced = before > 0 ? net * step / before : net;
    }
    else
    {
        priced = net / 8;
    }
    return uint(clamp(priced, int64_t(0), int64_t(MAX_SB_BITS)));
}

// A refinement's `bits` at the refinement factor, at most MAX_SB_BITS. The product shifted right
// by 16 is put together from 16-bit halves in 32 bits: Intel's Arc Vulkan driver, in some places
// in this kernel and not in others, computes it in 64 bits with bits 16 to 31 of the result set
// once the product passes 2^32. `bits` is at most MAX_SB_BITS, so a scale's high half times it
// either stays under MAX_SB_BITS or makes the result MAX_SB_BITS.
uint scaled_refinement(PickFrame* f, uint bits)
{
    uint high = f.refinement_scale >> 16;
    uint low = f.refinement_scale & 0xffff;
    uint scaled = MAX_SB_BITS;
    if (high == 0 || bits <= MAX_SB_BITS / high)
        scaled = min(bits * high + (bits >> 16) * low + (((bits & 0xffff) * low) >> 16), MAX_SB_BITS);
    return scaled;
}

// What the frame predicts superblock i's refinement to `q` of `bits` (its refinement_bits)
// costs: at the refinement factor, or its residual_price where that is more, and the re-coding:
// vp9e_core::rate::refinement_cost.
uint refinement_cost(PickFrame* f, uint i, uint bits, uint q)
{
    uint modelled = residual_price(f, i, q);
    return max(scaled_refinement(f, bits), modelled) + recode(f, superblock_mbs(f, i));
}

// The predicted bits of `coded` changed macroblocks at quantizer index `q`
// (vp9_estimate_bits_at_q).
int64_t predicted(PickFrame* f, uint q, uint coded)
{
    return max((per_mb(f, q) * int64_t(coded)) >> MB_BITS, OVERHEAD_BITS);
}

// The quantizer of `coded` changed macroblocks under a bitrate, for a target of `goal` bits:
// vp9e_core::rate::pick_q. A scene change searches its own quantizer alone, `scene_q`, without the
// window.
uint regulate(PickFrame* f, uint coded, int64_t goal, bool scene, uint scene_q)
{
    uint best = scene ? scene_q : f.best;
    uint worst = scene ? scene_q : f.worst;
    uint window = scene ? 0u : f.window;
    uint64_t target = goal > 0 ? uint64_t(goal) : uint64_t(0);
    int64_t per_target = int64_t(min((target << MB_BITS) / uint64_t(coded), uint64_t(INT_MAX)));
    uint q = worst;
    int64_t last_error = INT_MAX;
    for (uint i = best; i <= worst; i++)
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
    if (window != 0)
    {
        uint clamped = clamp(q, f.window_low, f.window_high);
        q = window == 2 && q > clamped ? (q + clamped) >> 1 : clamped;
    }
    q = clamp(q, f.range_low, f.range_high);
    if (q > worst && f.beyond_worst == 0)
        q = worst;
    while (q < 255 && predicted(f, q, coded) > f.limit)
        q++;
    return q;
}

// Whether the changed macroblocks, of the frame's (libvpx's count), are too few to regulate: some,
// but under 1% (vp9e_core::rate::few_changed, D169).
bool few_changed(PickFrame* f, uint changed)
{
    uint mbs = ((f.mi_rows + 1) >> 1) * ((f.mi_cols + 1) >> 1);
    return changed > 0 && changed * 100 < mbs;
}

// What refinement may spend at `q`, in bits: the room less the changed macroblocks' prediction.
int64_t budget_at(PickFrame* f, int64_t room, uint changed, uint q)
{
    return max(room - per_mb(f, q) * int64_t(changed), int64_t(0)) >> MB_BITS;
}

// The quantizer a frame with nothing changed refines to from `last`, the coarsest last quantizer
// above `floor`: the first below it with twice its bits per macroblock, or `floor`.
uint refinement_q(PickFrame* f, uint last, uint floor)
{
    int64_t goal = per_mb(f, last) * 2;
    uint q = last;
    while (q > floor)
    {
        q--;
        if (per_mb(f, q) >= goal)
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
    g_ranks[t] = 0;
    if (t == 0)
    {
        g_coarsest = 0;
        g_unsettled = 0;
        g_first = f.sb_count;
        g_sum = 0;
        g_refined = 0;
        g_pending = 0;
        g_refinement = 0;
        g_recoded = 0;
        g_model = 0;
        g_samples = 0;
        g_zero = 0;
        g_scene = 0;
        g_scene_q = f.range_high;
        f.saved_scene[0] = f.scene[0];
    }
    GroupMemoryBarrierWithGroupSync();

    uint changed = 0;
    for (uint i = first; i < end; i++)
    {
        uint kind = f.statics[i];
        if ((kind & 2) == 0)
        {
            changed += superblock_mbs(f, i);
            continue;
        }
        uint last = f.last_q[i];
        if ((kind & 1) == 0)
            InterlockedOr(g_unsettled, 1u);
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
    // Too few changed macroblocks to regulate: the frame is planned as one with none (D169).
    bool few = few_changed(f, changed_mbs);
    // The superblock refinement would take first.
    if (g_coarsest != 0)
    {
        for (uint i = first; i < end; i++)
        {
            if ((f.statics[i] & 2) != 0 && f.last_q[i] == g_coarsest - 1)
            {
                InterlockedMin(g_first, i);
                break;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Scene detection: the sampled superblocks' sums, then thread 0's decision. Fields are read
    // into locals before the loop (Radeon's Vulkan compiler).
    if (f.scene_mode != 0)
    {
        uint* sads = f.sads;
        uint sb_cols = f.sb_cols;
        uint sb_rows = f.sb_count / sb_cols;
        uint64_t sum = 0;
        uint samples = 0;
        uint zero = 0;
        for (uint i = first; i < end; i++)
        {
            uint row = i / sb_cols;
            uint col = i % sb_cols;
            if (row > 0 && col > 0 && row + 1 < sb_rows && col + 1 < sb_cols
                && (row & 1) == (col & 1))
            {
                uint sad = sads[i];
                sum += sad;
                samples++;
                if (sad == 0)
                    zero++;
            }
        }
        g_sads[t] = sum;
        InterlockedAdd(g_samples, samples);
        InterlockedAdd(g_zero, zero);
        GroupMemoryBarrierWithGroupSync();
        for (uint half = 128; half > 0; half /= 2)
        {
            if (t < half)
                g_sads[t] += g_sads[t + half];
            GroupMemoryBarrierWithGroupSync();
        }
        if (t == 0)
        {
            uint64_t count = g_samples;
            uint64_t mean = count > 0 ? g_sads[0] / count : 0;
            uint64_t average = f.scene[0];
            g_scene = f.scene_mode == 2 && mean > max(SCENE_MIN_SAD, average * SCENE_RATIO)
                && g_zero < (g_samples >> 2) ? 1u : 0u;
            f.scene[0] = uint((3 * average + mean) >> 2);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // A scene change's quantizer (D270, vp9e_core::rate::change_q): the frame's histogram, a bin a
    // thread, zeroed for the next scene change once read; then a quantizer index a thread, the
    // finest of the range whose bound fits the target.
    if (g_scene != 0)
    {
        uint* histogram = f.histogram;
        if (t < BINS)
        {
            g_total[t] = histogram[t];
            histogram[t] = 0;
        }
        GroupMemoryBarrierWithGroupSync();
        uint* bounds = f.bounds;
        uint64_t bound = 0;
        for (uint b = 0; b < BINS; b++)
            bound += g_total[b] * uint64_t(bounds[t * BINS + b]);
        if (t >= f.range_low && t <= f.range_high && int64_t(bound >> 8) <= f.target)
            InterlockedMin(g_scene_q, t);
        GroupMemoryBarrierWithGroupSync();
    }

    if (f.fixed != 0)
    {
        // A constant quantizer, raised while everything the frame may code passes half the cap.
        uint q = f.fixed_q;
        for (;;)
        {
            uint mine = 0;
            for (uint i = first; i < end; i++)
            {
                uint kind = f.statics[i];
                if ((kind & 2) != 0 && rank_of(kind, f.last_q[i], q) != NONE)
                    mine += refinement_cost(f, i, refinement_bits(f, i, q), q);
            }
            InterlockedAdd(g_sum, mine);
            GroupMemoryBarrierWithGroupSync();
            if (t == 0)
            {
                int64_t total = per_mb(f, q) * int64_t(changed_mbs) + (int64_t(g_sum) << MB_BITS);
                g_done = q < 255 && max(total >> MB_BITS, OVERHEAD_BITS) > f.limit ? 0u : 1u;
                g_sum = 0;
            }
            GroupMemoryBarrierWithGroupSync();
            if (g_done != 0)
                break;
            q++;
        }
        if (t == 0)
            g_q = q;
    }
    else
    {
        // While unchanged superblocks wait above the floor, the changed macroblocks take their
        // quantizer from the target less refinement's demand at it, at most three quarters of the
        // target; twice, from the quantizer the whole target gives (D97).
        int64_t whole = max(f.target, int64_t(0));
        if (t == 0)
            g_q = changed_mbs > 0 && !few
                ? regulate(f, changed_mbs, whole, g_scene != 0, g_scene_q)
                : 0u;
        GroupMemoryBarrierWithGroupSync();
        if (changed_mbs > 0 && !few && g_coarsest != 0)
        {
            for (uint pass = 0; pass < 2; pass++)
            {
                uint at = g_q;
                uint mine = 0;
                for (uint i = first; i < end; i++)
                {
                    uint kind = f.statics[i];
                    if ((kind & 2) != 0 && rank_of(kind, f.last_q[i], at) != NONE)
                        mine += refinement_cost(f, i, refinement_bits(f, i, at), at);
                }
                InterlockedAdd(g_sum, mine);
                GroupMemoryBarrierWithGroupSync();
                if (t == 0)
                {
                    int64_t demand = min(whole * RESERVE_QUARTERS / 4, int64_t(g_sum));
                    g_q = regulate(f, changed_mbs, whole - demand, g_scene != 0, g_scene_q);
                    g_sum = 0;
                }
                GroupMemoryBarrierWithGroupSync();
            }
        }
    }
    if (f.fixed == 0 && t == 0)
    {
        int64_t room = min(f.target, f.limit) * int64_t(1 << MB_BITS);
        uint q;
        int64_t budget;
        if (changed_mbs > 0 && !few)
        {
            q = g_q;
            budget = max(room - per_mb(f, q) * int64_t(changed_mbs), int64_t(0)) >> MB_BITS;
        }
        else
        {
            // A few changed macroblocks' prediction comes off the budget first (D169).
            if (g_coarsest != 0)
            {
                uint last = g_coarsest - 1;
                q = min(refinement_q(f, last, floor), f.range_high);
                // A step too large for the target refines nothing, then or ever after.
                uint i = g_first;
                if (int64_t(refinement_cost(f, i, refinement_bits(f, i, q), q))
                    > budget_at(f, room, changed_mbs, q))
                {
                    uint end = min(last, f.range_high + 1);
                    for (uint step = q + 1; step < end; step++)
                    {
                        uint cost = refinement_cost(f, i, refinement_bits(f, i, step), step);
                        if (int64_t(cost) <= budget_at(f, room, changed_mbs, step))
                        {
                            q = step;
                            break;
                        }
                    }
                }
            }
            else
            {
                q = g_unsettled != 0 ? floor : (g_scene != 0 ? g_scene_q : f.worst);
            }
            // And they fit the room themselves, so that small motion stays regulated.
            uint high = f.range_high;
            int* bits = f.bits_per_mb;
            while (q < high && max(int64_t(bits[q]), int64_t(0)) * int64_t(changed_mbs) > room)
                q++;
            budget = budget_at(f, room, changed_mbs, q);
        }
        g_q = q;
        g_budget = budget;
    }
    GroupMemoryBarrierWithGroupSync();

    // Each rank's cost at the quantizer.
    uint q = g_q;
    for (uint i = first; i < end; i++)
    {
        uint kind = f.statics[i];
        if ((kind & 2) == 0)
            continue;
        uint rank = rank_of(kind, f.last_q[i], q);
        if (rank != NONE)
            InterlockedAdd(g_ranks[rank], refinement_cost(f, i, refinement_bits(f, i, q), q));
    }
    GroupMemoryBarrierWithGroupSync();

    // The ranks the frame takes whole, then the one it takes in part, if any.
    if (t == 0)
    {
        uint partial = NONE;
        uint allowed = 0;
        if (f.fixed == 0)
        {
            int64_t spent = 0;
            for (uint rank = 0; rank <= 255 - q; rank++)
            {
                int64_t sum = int64_t(g_ranks[rank]);
                if (spent + sum > g_budget)
                {
                    partial = rank;
                    allowed = uint(g_budget - spent);
                    break;
                }
                spent += sum;
            }
        }
        g_partial = partial;
        g_allowed = allowed;
    }
    GroupMemoryBarrierWithGroupSync();

    uint partial = g_partial;
    // The partial rank's costs in this thread's run, and those of the runs before it.
    uint mine = 0;
    if (partial != NONE)
    {
        for (uint i = first; i < end; i++)
        {
            uint kind = f.statics[i];
            if ((kind & 2) != 0 && rank_of(kind, f.last_q[i], q) == partial)
                mine += refinement_cost(f, i, refinement_bits(f, i, q), q);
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
    uint refinement = 0;
    uint recoded = 0;
    uint model = 0;
    for (uint i = first; i < end; i++)
    {
        uint kind = f.statics[i];
        uint last = f.last_q[i];
        bool code = true;
        if ((kind & 2) != 0)
        {
            uint rank = rank_of(kind, last, q);
            uint bits = rank == NONE ? 0u : refinement_bits(f, i, q);
            if (rank == NONE || rank > partial)
            {
                code = false;
            }
            else if (rank == partial)
            {
                uint cost = refinement_cost(f, i, bits, q);
                code = prefix + cost <= g_allowed;
                prefix += cost;
            }
            if (code)
            {
                refined++;
                // The history's part and the residual model's apart (D163).
                uint modelled = residual_price(f, i, q);
                if (scaled_refinement(f, bits) >= modelled)
                    refinement += bits;
                else
                    model += modelled;
                recoded += superblock_mbs(f, i);
            }
        }
        uint after = code ? q : last;
        f.saved_q[i] = last;
        f.last_q[i] = after;
        f.saved_history[i] = f.history[i];
        f.statics[i] = (kind & 2) | (code ? 0u : 1u);
        if (code || after > floor)
            pending++;
    }
    InterlockedAdd(g_refined, refined);
    InterlockedAdd(g_pending, pending);
    InterlockedAdd(g_refinement, refinement);
    InterlockedAdd(g_recoded, recoded);
    InterlockedAdd(g_model, model);
    // Thread 0's refresh reads every thread's statics and saved quantizers.
    AllMemoryBarrierWithGroupSync();

    if (t == 0)
    {
        // The refresh of moved content (D137), by libvpx's cyclic refresh: in a frame that changes
        // at least three quarters of its macroblocks, from where the last frame's scan stopped,
        // each changed superblock last coded coarser than the refresh quantizer, whole, until the
        // quota of 8x8 blocks is taken or the scan is back at its start. Fields are read into
        // locals before the loop (Radeon's Vulkan compiler).
        uint* words = f.refresh;
        uint quota = f.refresh_cells;
        uint count = f.sb_count;
        uint stored = words[0];
        words[2] = stored;
        uint frame_mbs = ((f.mi_cols + 1) / 2) * ((f.mi_rows + 1) / 2);
        uint rq = min(f.table[q * PICKED_WORDS + REFRESH_WORD], 255u);
        uint mbs = 0;
        uint next = stored;
        if (f.fixed == 0 && changed_mbs > 0 && changed_mbs * 4 >= frame_mbs * 3 && quota != 0
            && rq < q)
        {
            uint start = stored < count ? stored : 0;
            uint i = start;
            uint taken = 0;
            do
            {
                if ((f.statics[i] & 2) == 0 && f.saved_q[i] > rq)
                {
                    f.statics[i] = f.statics[i] | 4u;
                    f.last_q[i] = rq;
                    taken += superblock_cells(f, i);
                    mbs += superblock_mbs(f, i);
                }
                i = i + 1 == count ? 0 : i + 1;
            } while (taken < quota && i != start);
            next = i;
            words[0] = next;
        }
        words[1] = mbs > 0 ? REFRESH_TREE_PROB : PLAIN_TREE_PROB;
        g_rq = mbs > 0 ? rq : q;
        f.result[0] = q;
        f.result[1] = changed_mbs;
        f.result[2] = g_refinement;
        f.result[3] = g_refined;
        f.result[4] = g_pending;
        f.result[5] = g_recoded;
        f.result[6] = mbs;
        f.result[7] = g_rq;
        f.result[8] = next;
        f.result[9] = g_scene;
        f.result[10] = g_model;
    }
    GroupMemoryBarrierWithGroupSync();
    if (t < PICKED_WORDS)
    {
        uint word = f.table[g_q * PICKED_WORDS + t];
        if (g_q == f.range_high)
        {
            if (t == SAD_WORD)
                word = f.coarsest_sad_per_bit;
            if (t == RDMULT_WORD)
                word = f.coarsest_rdmult;
        }
        f.picked[t] = word;
        f.picked[PICKED_WORDS + t] = f.table[g_rq * PICKED_WORDS + t];
    }
}
