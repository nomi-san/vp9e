// The frame's compressed header (vp9e-core's CompressedHeader::write, whose bytes these equal, for
// the frames vp9e codes: no per-block filters, single references), from the
// frame's table against the defaults (lib/updates). The workgroup describes every probability
// the header may update, each its bool symbols in a word of groupshared memory, and finds the
// transform sizes whose coefficient probabilities change; then one thread walks the syntax and
// codes the symbols into a scratch, copies the bytes into host memory to end where the tiles
// start, and writes their length into the gathered words, then whether the frame's symbols were
// counted (the parallel path's layout said they fit, so the probabilities may have been updated).
// The host then writes the uncompressed header before the bytes.
//
// The syntax is a list of segments, each a run of probabilities or a literal, walked by one loop
// that codes every symbol with one call of the bool coder: the Radeon's compiler took 34 GB, then
// 3.5 GB, compiling the syntax with that code inlined at each of its places.

import entropy;
import updates;

struct HeaderParams
{
    EntropyFrame* frame;
    // The probabilities every frame starts from, a word per slot.
    uint* defaults;
    UpdateTables* tables;
    // Device memory: `scratch_bytes` for the header's bytes.
    uint* scratch;
    // In host memory: `room` bytes, a multiple of 4, that end where the tiles start; and two
    // words, for the header's length and for whether the frame's symbols were counted.
    uint* out;
    uint* length;
    uint scratch_bytes;
    uint room;
    // Nonzero for a lossless frame, which codes no transform mode; and for an inter frame whose
    // references' sign biases differ, which says it predicts from single references.
    uint lossless;
    uint compound_allowed;
};

static const uint THREADS = 256;

// The probabilities the header may update, each an entry: the coefficients' model nodes, per
// transform size in the header's order, then every slot from skip on.
static const uint ENTRIES = 4 * MODEL_NODES + SLOTS - SLOT_SKIP;

// Each entry's symbols, a unit: their count in the upper half, their bits in the lower, the first
// coded the lowest; the first is its update flag.
static groupshared uint g_units[ENTRIES];
// A bit per transform size whose coefficient probabilities change.
static groupshared uint g_any;

uint unit(uint count, uint bits)
{
    return (count << 16) | bits;
}

// The symbols of an update from `old_p` to `coded`: the flag, then a vector probability's upper 7
// bits, or any other's subexponential delta (vp9e-core's write_delta): up to three 1s, a 0 below
// the last range, then 4, 4, 5 or 7 bits, or 8 for the upper half of the last; values most
// significant bit first.
uint update_unit(UpdateTables* c, uint coded, uint old_p, bool mv)
{
    uint count = 1;
    uint bits = 1;
    uint value = coded >> 1;
    uint length = 7;
    if (!mv)
    {
        uint delta = remap(c, coded, old_p);
        uint ones = delta < 16 ? 0 : (delta < 32 ? 1 : (delta < 64 ? 2 : 3));
        uint v = delta - 64;
        value = delta < 16 ? delta : (delta < 32 ? delta - 16 : (delta < 64 ? delta - 32
                : (v < 65 ? v : ((65 + ((v - 65) >> 1)) << 1) | ((v - 65) & 1))));
        length = delta < 32 ? 4 : (delta < 64 ? 5 : (v < 65 ? 7 : 8));
        // The 1s, then the 0, whose bit stays clear.
        bits |= ((1u << ones) - 1) << 1;
        count += ones + (ones < 3 ? 1 : 0);
    }
    [loop]
    for (uint b = 0; b < length; b++)
        bits |= ((value >> (length - 1 - b)) & 1) << (count + b);
    return unit(count + length, bits);
}

// What a segment's entries are: a literal, `first`, a unit of symbols coded with probability 128;
// probabilities, at slots from `first`; or coefficient probabilities, the model nodes of
// transform size `first`, in the header's order.
static const uint LITERAL = 0;
static const uint SLOTS_FROM = 1;
static const uint COEF = 2;

struct Segment
{
    uint kind;
    uint first;
    uint length;
};

Segment segment(uint kind, uint first, uint length)
{
    Segment g;
    g.kind = kind;
    g.first = first;
    g.length = length;
    return g;
}

static const uint SEGMENTS = 26;

// Segment `k` of the header: the marker bit, the transform mode (ALLOW_32X32 3, then a bit for
// TX_MODE_SELECT) and under TX_MODE_SELECT the transform size probabilities; per transform size
// of the mode, whether any of its coefficient probabilities change (`any`, a bit per size), then
// each; skip; on inter frames the inter modes, intra or inter, single references, the luma modes
// and partitions, and the motion vectors: joints, per component sign, classes, class 0 and bits,
// per component class 0 fractions and fractions, per component the high-precision bits; and the
// 32 zeros that end a bool-coded segment.
Segment header_segment(uint k, HeaderParams p, uint any)
{
    EntropyFrame* f = p.frame;
    uint coded = p.lossless == 0 ? 1 : 0;
    if (k == 0)
        return segment(LITERAL, unit(1, 0), 1);
    uint mode = min(f.tx_mode, 3u);
    bool select = f.tx_mode == TX_MODE_SELECT;
    if (k == 1)
        return segment(LITERAL, unit(2, ((mode >> 1) & 1) | ((mode & 1) << 1)), coded);
    if (k == 2)
        return segment(LITERAL, unit(1, select ? 1 : 0), mode == 3 ? coded : 0);
    if (k == 3)
        return segment(SLOTS_FROM, SLOT_TX, select ? SLOTS - SLOT_TX : 0);
    if (k < 12)
    {
        uint tx = (k - 4) / 2;
        uint carried = tx <= f.tx_mode ? 1 : 0;
        uint changes = (any >> tx) & 1;
        if ((k - 4) % 2 == 0)
            return segment(LITERAL, unit(1, changes), carried);
        return segment(COEF, tx, carried * changes * MODEL_NODES);
    }
    if (k == 12)
        return segment(SLOTS_FROM, SLOT_SKIP, SLOT_IS_INTER - SLOT_SKIP);
    if (k == SEGMENTS - 1)
        return segment(LITERAL, unit(16, 0), 2);
    if (f.inter == 0)
        return segment(LITERAL, 0, 0);
    uint mv0 = SLOT_MV;
    uint mv1 = SLOT_MV + MV_COMPONENT;
    uint hp = f.allow_hp != 0 ? MV_COMPONENT - MV_CLASS0_HP : 0;
    switch (k)
    {
    case 13:
        return segment(SLOTS_FROM, SLOT_INTER_MODE, SLOT_Y_MODE - SLOT_INTER_MODE);
    case 14:
        return segment(SLOTS_FROM, SLOT_IS_INTER, SLOT_SINGLE_REF - SLOT_IS_INTER);
    case 15:
        return segment(LITERAL, unit(1, 0), p.compound_allowed != 0 ? 1 : 0);
    case 16:
        return segment(SLOTS_FROM, SLOT_SINGLE_REF, SLOT_INTER_MODE - SLOT_SINGLE_REF);
    case 17:
        return segment(SLOTS_FROM, SLOT_Y_MODE, SLOT_MV_JOINTS - SLOT_Y_MODE);
    case 18:
        return segment(SLOTS_FROM, SLOT_MV_JOINTS, SLOT_MV - SLOT_MV_JOINTS);
    case 19:
        return segment(SLOTS_FROM, mv0 + MV_SIGN, MV_CLASS0_FP - MV_SIGN);
    case 20:
        return segment(SLOTS_FROM, mv1 + MV_SIGN, MV_CLASS0_FP - MV_SIGN);
    case 21:
        return segment(SLOTS_FROM, mv0 + MV_CLASS0_FP, MV_CLASS0_HP - MV_CLASS0_FP);
    case 22:
        return segment(SLOTS_FROM, mv1 + MV_CLASS0_FP, MV_CLASS0_HP - MV_CLASS0_FP);
    case 23:
        return segment(SLOTS_FROM, mv0 + MV_CLASS0_HP, hp);
    case 24:
        return segment(SLOTS_FROM, mv1 + MV_CLASS0_HP, hp);
    default:
        return segment(LITERAL, 0, 0);
    }
}

// The kernel's work, `p` taken by value: Slang 2026.23 aborts (an internal error, slang-ir.cpp's
// structType assert) compiling a function that indexes an array through a struct pointer read
// straight from the entry point's uniform parameters.
void header(HeaderParams p, uint t)
{
    EntropyFrame* f = p.frame;
    if (t == 0)
        g_any = 0;
    GroupMemoryBarrierWithGroupSync();
    for (uint j = t; j < ENTRIES; j += THREADS)
    {
        bool coef = j < 4 * MODEL_NODES;
        uint tx = j / MODEL_NODES;
        // Sizes past the frame's transform mode are not in its header.
        if (coef && tx > f.tx_mode)
            continue;
        uint slot = coef ? model_slot(tx, j % MODEL_NODES) : SLOT_SKIP + j - 4 * MODEL_NODES;
        uint coded = f.probs[slot];
        uint old_p = p.defaults[slot];
        uint u = unit(1, 0);
        if (coded != old_p)
        {
            if (coef)
                InterlockedOr(g_any, 1u << tx);
            u = update_unit(p.tables, coded, old_p, slot >= SLOT_MV_JOINTS && slot < SLOT_TX);
        }
        g_units[j] = u;
    }
    GroupMemoryBarrierWithGroupSync();
    if (t != 0)
        return;

    BoolWriter w;
    w.buf = p.scratch;
    w.table = f.probs;
    w.capacity = p.scratch_bytes;
    w.pos = 0;
    w.low = 0;
    w.range = 255;
    w.bits = 0;
    w.overflow = false;
    uint any = g_any;
    [loop]
    for (uint k = 0; k < SEGMENTS; k++)
    {
        Segment g = header_segment(k, p, any);
        // A probability's first symbol is its update flag.
        uint first = g.kind == LITERAL ? 128 : UPDATE_FLAG;
        [loop]
        for (uint e = 0; e < g.length; e++)
        {
            uint u = g.first;
            if (g.kind == COEF)
                u = g_units[g.first * MODEL_NODES + e];
            else if (g.kind == SLOTS_FROM)
                u = g_units[4 * MODEL_NODES + g.first + e - SLOT_SKIP];
            [loop]
            for (uint i = 0; i < (u >> 16); i++)
                w.put(((u >> i) & 1) != 0, i == 0 ? first : 128);
        }
    }
    uint length = w.close();
    // The header's bytes end at the room's end, whole words, the first word's leading bytes the
    // uncompressed header's, which the host writes over.
    uint start = p.room - min(length, p.room);
    [loop]
    for (uint word = start / 4; word < p.room / 4; word++)
    {
        uint value = 0;
        for (uint b = 0; b < 4; b++)
        {
            uint at = word * 4 + b;
            if (at >= start)
                value |= ((p.scratch[(at - start) / 4] >> (((at - start) % 4) * 8)) & 0xff) << (b * 8);
        }
        p.out[word] = value;
    }
    p.length[0] = length;
    p.length[1] = f.layout[1];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void entropy_header(uint3 thread: SV_GroupThreadID, uniform HeaderParams p)
{
    header(p, thread.x);
}
