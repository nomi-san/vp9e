// A frame's forward probability updates (vp9e-core's updates.rs, whose choice entropy_choose must
// equal exactly, and compressed.rs, whose bytes lib/header_coding must): libvpx's rules, in
// 32-bit integers, ported from vp9/encoder/vp9_subexp.c, update_coef_probs_common's two-loop rule
// (vp9/encoder/vp9_bitstream.c) and update_mv (vp9/encoder/vp9_encodemv.c). The counts one
// decision reads are shifted right together until they total at most 2^18, which keeps costs, in
// 1/512 bits, within 2^30.

import entropy;

// libvpx's tables: each probability's cost (vp9_prob_cost), the bits of each delta (update_bits)
// and the delta each recentred distance is coded as (map_table).
public struct UpdateTables
{
    public uint prob_cost[256];
    public uint update_bits[255];
    public uint map_table[254];
    public uint pad;
};

// The probability of the flag before each probability the header may update.
public static const uint UPDATE_FLAG = 252;

// The coefficient probabilities of a transform size the header may update: two plane types, two
// predictions, three contexts in band 0 and six in the others, three nodes each; and all the
// size's slots, tails and band 0's unused contexts included.
public static const uint MODEL_NODES = 2 * 2 * (3 + 5 * 6) * 3;
public static const uint SIZE_SLOTS = 2 * 2 * 6 * 6 * COEF_NODES;

// The slot of model node `i` of transform size `tx`, in the header's order: plane type,
// prediction, band, context, node.
public uint model_slot(uint tx, uint i)
{
    uint k = i / 3;
    uint plane = k / 66;
    uint inter = (k / 33) & 1;
    uint bc = k % 33;
    uint band = bc < 3 ? 0 : 1 + (bc - 3) / 6;
    uint ctx = bc < 3 ? bc : (bc - 3) % 6;
    return coef_code(tx, plane, inter, band, ctx) - SLOT_CODE + i % 3;
}

// What n.x zeros and n.y ones coded with `p` cost (libvpx's cost_branch256).
uint branch(UpdateTables* c, uint2 n, uint p)
{
    return n.x * c.prob_cost[p] + n.y * c.prob_cost[256 - p];
}

// What an update's flag costs beyond a kept one's.
uint flag_cost(UpdateTables* c)
{
    return c.prob_cost[256 - UPDATE_FLAG] - c.prob_cost[UPDATE_FLAG];
}

uint recenter(uint v, uint m)
{
    if (v > (m << 1))
        return v;
    if (v >= m)
        return (v - m) << 1;
    return ((m - v) << 1) - 1;
}

// libvpx's remap_prob: the delta the header codes for an update from `old_p` to `new_p`.
public uint remap(UpdateTables* c, uint new_p, uint old_p)
{
    uint v = max(new_p, 1) - 1;
    uint m = max(old_p, 1) - 1;
    uint distance = (m << 1) <= 255 ? recenter(v, m) : recenter(254 - v, 254 - m);
    return distance >= 1 ? c.map_table[distance - 1] : 0;
}

// The header cost of updating `old_p` to `new_p` beyond keeping it.
uint update_cost(UpdateTables* c, uint new_p, uint old_p)
{
    return (c.update_bits[remap(c, new_p, old_p)] << 9) + flag_cost(c);
}

// The shift that brings counts totalling `total` within 2^18.
uint shift_for(uint total)
{
    uint shift = 0;
    while ((total >> shift) > (1u << 18))
        shift++;
    return shift;
}

// libvpx's get_binary_prob.
uint binary_prob(uint2 n)
{
    uint total = n.x + n.y;
    if (total == 0)
        return 128;
    return clamp((n.x * 256 + total / 2) / total, 1u, 255u);
}

// Whether a probability whose symbols cost `old_cost` is worth searching: more than an update's
// flag and its shortest delta cost.
bool worth_searching(UpdateTables* c, uint old_cost)
{
    return old_cost > flag_cost(c) + (5u << 9);
}

// libvpx's vp9_prob_diff_update_savings_search on counts `n`: the probability that saves the most
// over `old_p` and the saving, or `old_p` and 0.
public uint2 search(UpdateTables* c, uint2 n, uint old_p)
{
    n = n >> shift_for(n.x + n.y);
    uint old_cost = branch(c, n, old_p);
    uint2 best = uint2(old_p, 0);
    if (!worth_searching(c, old_cost))
        return best;
    uint from = binary_prob(n);
    for (uint p = from; p != old_p; p = from > old_p ? p - 1 : p + 1)
    {
        uint cost = branch(c, n, p) + update_cost(c, p, old_p);
        if (old_cost > cost && old_cost - cost > best.y)
            best = uint2(p, old_cost - cost);
    }
    return best;
}

// The cost of a coefficient context's pivot at `p` and its tail at the Pareto row `p` selects,
// the counts of nodes 2 to 10 from `counts` at slot `pivot` on, shifted right by `shift`.
uint pivot_cost(UpdateTables* c, EntropyTables* t, uint* counts, uint pivot, uint shift, uint p)
{
    uint cost = branch(c, uint2(counts[2 * pivot], counts[2 * pivot + 1]) >> shift, p);
    for (uint k = 0; k < 8; k++)
    {
        uint s = pivot + 1 + k;
        cost += branch(c, uint2(counts[2 * s], counts[2 * s + 1]) >> shift, t.pareto[p - 1][k]);
    }
    return cost;
}

// libvpx's vp9_prob_diff_update_savings_search_model at step 1, for the pivot in slot `pivot`.
public uint2 search_pivot(UpdateTables* c, EntropyTables* t, uint* counts, uint pivot, uint old_p)
{
    uint total = 0;
    for (uint k = 0; k < 9; k++)
        total += counts[2 * (pivot + k)] + counts[2 * (pivot + k) + 1];
    uint shift = shift_for(total);
    uint old_cost = pivot_cost(c, t, counts, pivot, shift, old_p);
    uint2 best = uint2(old_p, 0);
    if (!worth_searching(c, old_cost))
        return best;
    uint from = binary_prob(uint2(counts[2 * pivot], counts[2 * pivot + 1]) >> shift);
    for (uint p = from; p != old_p; p = from > old_p ? p - 1 : p + 1)
    {
        uint cost = pivot_cost(c, t, counts, pivot, shift, p) + update_cost(c, p, old_p);
        if (old_cost > cost && old_cost - cost > best.y)
            best = uint2(p, old_cost - cost);
    }
    return best;
}

// libvpx's update_mv: the counts' own probability, made odd, where updating to it saves more than
// the flag and its 7 bits; otherwise `old_p`.
public uint search_mv(UpdateTables* c, uint2 n, uint old_p)
{
    n = n >> shift_for(n.x + n.y);
    uint new_p = binary_prob(n) | 1;
    uint keep = branch(c, n, old_p) + c.prob_cost[UPDATE_FLAG];
    uint update = branch(c, n, new_p) + c.prob_cost[256 - UPDATE_FLAG] + (7u << 9);
    return keep > update ? new_p : old_p;
}
