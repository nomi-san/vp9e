// The frame's forward probability updates, from entropy_count's counts (lib/updates, the port of
// vp9e-core's updates.rs, whose choice this equals). Five workgroups: four for the coefficients,
// a transform size each, which takes its updates only where together they save more than the
// flags of all its probabilities cost; and one for skip and, on inter frames, the inter modes,
// intra or inter, the references, the luma modes, the partitions and the motion vectors, and
// under TX_MODE_SELECT the transform sizes. Each
// writes its slots of the frame's table, the defaults where nothing pays and the coefficient tails
// from their pivots, and clears the counts it read. A frame the parallel path does not code has no
// counts, so its table is the defaults.

import entropy;
import updates;

struct ChooseParams
{
    EntropyFrame* frame;
    // Per slot, the symbols coded 0 and 1.
    uint* counts;
    // The probabilities every frame starts from, a word per slot.
    uint* defaults;
    UpdateTables* tables;
};

static const uint THREADS = 512;

// The model node a coefficient workgroup's thread `t` chooses: the pivots, whose search prices
// the Pareto tail too, on threads of their own, so that a warp waits for one kind of search.
uint model_node(uint t)
{
    uint contexts = MODEL_NODES / 3;
    if (t < contexts)
        return 3 * t + 2;
    uint k = t - contexts;
    return 3 * (k / 2) + k % 2;
}

// Each model node's choice, and whether any saves and what they save together.
static groupshared uint g_chosen[MODEL_NODES];
static groupshared uint g_any;
static groupshared uint g_saved;

// The kernel's work, `params` taken by value: Slang 2026.23 aborts (an internal error,
// slang-ir.cpp's structType assert) compiling a function that indexes an array through a struct
// pointer read straight from the entry point's uniform parameters.
void choose(ChooseParams params, uint group, uint t)
{
    EntropyFrame* f = params.frame;
    UpdateTables* c = params.tables;
    EntropyTables* tables = f.tables;
    if (group < 4)
    {
        uint tx = group;
        // The frame's header carries the coefficients of its transform sizes only.
        bool carried = tx <= f.tx_mode;
        if (t == 0)
        {
            g_any = 0;
            g_saved = 0;
        }
        GroupMemoryBarrierWithGroupSync();
        if (t < MODEL_NODES)
        {
            uint i = model_node(t);
            uint s = model_slot(tx, i);
            uint old_p = params.defaults[s];
            uint2 best = uint2(old_p, 0);
            if (carried)
            {
                if (i % 3 == 2)
                    best = search_pivot(c, tables, params.counts, s, old_p);
                else
                    best = search(c, uint2(params.counts[2 * s], params.counts[2 * s + 1]), old_p);
            }
            g_chosen[i] = best.x;
            if (best.y > 0)
            {
                InterlockedOr(g_any, 1u);
                InterlockedAdd(g_saved, min(best.y, 0xffffu));
            }
        }
        GroupMemoryBarrierWithGroupSync();
        bool take = g_any != 0 && g_saved >= MODEL_NODES * c.prob_cost[UPDATE_FLAG];
        // Every slot of the size: a model node chosen or kept, a tail from its pivot, band 0's
        // unused contexts as they are.
        uint first = coef_code(tx, 0, 0, 0, 0) - SLOT_CODE;
        for (uint i = t; i < SIZE_SLOTS; i += THREADS)
        {
            uint s = first + i;
            uint context = i / COEF_NODES;
            uint node = i % COEF_NODES;
            uint band = (context / 6) % 6;
            uint ctx = context % 6;
            uint p = params.defaults[s];
            if (take && !(band == 0 && ctx >= 3))
            {
                // The context's index among the model's: band 0 has three, the others six.
                uint pt = context / 36;
                uint model = pt * 33 + (band == 0 ? ctx : 3 + (band - 1) * 6 + ctx);
                uint pivot = g_chosen[model * 3 + 2];
                p = node < 3 ? g_chosen[model * 3 + node] : tables.pareto[pivot - 1][node - 3];
            }
            f.probs[s] = p;
            params.counts[2 * s] = 0;
            params.counts[2 * s + 1] = 0;
        }
        return;
    }
    // Skip, then the rest, each slot a thread.
    uint s = SLOT_SKIP + t;
    if (s >= SLOTS)
        return;
    uint old_p = params.defaults[s];
    uint p = old_p;
    bool tx = s >= SLOT_TX;
    bool mv = s >= SLOT_MV_JOINTS && !tx;
    bool hp = mv && s >= SLOT_MV && (s - SLOT_MV) % MV_COMPONENT >= MV_CLASS0_HP;
    bool carried = tx ? f.tx_mode == TX_MODE_SELECT
                      : s < SLOT_IS_INTER || (f.inter != 0 && (!hp || f.allow_hp != 0));
    if (carried)
    {
        uint2 n = uint2(params.counts[2 * s], params.counts[2 * s + 1]);
        p = mv ? search_mv(c, n, old_p) : search(c, n, old_p).x;
    }
    f.probs[s] = p;
    params.counts[2 * s] = 0;
    params.counts[2 * s + 1] = 0;
}

[shader("compute")]
[numthreads(512, 1, 1)]
void entropy_choose(uint3 group: SV_GroupID, uint3 thread: SV_GroupThreadID,
                    uniform ChooseParams params)
{
    choose(params, group.x, thread.x);
}
