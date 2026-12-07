// The frame's compressed header (vp9e-core's CompressedHeader::write, whose bytes these equal, for
// the frames vp9e codes: no per-block filters, single references): its symbols, which
// entropy_header stages, a unit per probability the header may update, into device memory; and
// their coding, walked by one thread of a workgroup that entropy_contribute runs beside its own,
// copied by the whole workgroup into host memory to end where the tiles start.
//
// The syntax is a list of segments, each a run of probabilities or a literal, walked by one loop
// that codes every symbol with one call of the bool coder: the Radeon's compiler took 34 GB, then
// 3.5 GB, compiling the syntax with that code inlined at each of its places.

module header_coding;

import entropy;
import updates;

// The probabilities the header may update, each an entry: the coefficients' model nodes, per
// transform size in the header's order, then every slot from skip on.
public static const uint HEADER_ENTRIES = 4 * MODEL_NODES + SLOTS - SLOT_SKIP;

// Each entry's symbols, a unit: their count in the upper half, their bits in the lower, the first
// coded the lowest; the first is its update flag.
public uint unit(uint count, uint bits)
{
    return (count << 16) | bits;
}

// What the header's coding takes. In host memory: `room` bytes, a multiple of 4, that end where
// the tiles start; and two words, for the header's length and for whether the frame's symbols
// were counted (the parallel path's layout said they fit, so the probabilities may have been
// updated).
public struct HeaderWalk
{
    public EntropyFrame* frame;
    // Device memory: `scratch_bytes` for the header's bytes.
    public uint* scratch;
    public uint* out;
    public uint* length;
    public uint scratch_bytes;
    public uint room;
    // Nonzero for a lossless frame, which codes no transform mode; and for an inter frame whose
    // references' sign biases differ, which says it predicts from single references.
    public uint lossless;
    public uint compound_allowed;
};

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
Segment header_segment(uint k, HeaderWalk p, uint any)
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

static groupshared uint g_header_units[HEADER_ENTRIES];
static groupshared uint g_header_any;
static groupshared uint g_header_counted;
static groupshared uint g_header_length;

// The header's coding by a workgroup of `threads`, `t` this thread, `p` taken by value (Slang
// 2026.23 aborts compiling a function that indexes an array through a struct pointer read straight
// from the entry point's uniform parameters): the staged units, HEADER_ENTRIES words, then the
// transform sizes whose coefficient probabilities change, a bit each, then whether the frame's
// symbols were counted, into groupshared memory; one thread walks the syntax and codes the symbols
// into the scratch; then every thread copies the bytes into host memory, and the first writes
// their length, then whether the symbols were counted.
public void walk_header(HeaderWalk p, uint* units, uint threads, uint t)
{
    for (uint j = t; j < HEADER_ENTRIES; j += threads)
        g_header_units[j] = units[j];
    if (t == 0)
    {
        g_header_any = units[HEADER_ENTRIES];
        g_header_counted = units[HEADER_ENTRIES + 1];
    }
    GroupMemoryBarrierWithGroupSync();
    if (t == 0)
    {
        BoolWriter w;
        w.buf = p.scratch;
        w.table = p.frame.probs;
        w.capacity = p.scratch_bytes;
        w.pos = 0;
        w.low = 0;
        w.range = 255;
        w.bits = 0;
        w.overflow = false;
        uint any = g_header_any;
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
                    u = g_header_units[g.first * MODEL_NODES + e];
                else if (g.kind == SLOTS_FROM)
                    u = g_header_units[4 * MODEL_NODES + g.first + e - SLOT_SKIP];
                [loop]
                for (uint i = 0; i < (u >> 16); i++)
                    w.put(((u >> i) & 1) != 0, i == 0 ? first : 128);
            }
        }
        g_header_length = w.close();
    }
    AllMemoryBarrierWithGroupSync();
    // The header's bytes end at the room's end, whole words, the first word's leading bytes the
    // uncompressed header's, which the host writes over.
    uint length = g_header_length;
    uint start = p.room - min(length, p.room);
    for (uint word = start / 4 + t; word < p.room / 4; word += threads)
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
    if (t == 0)
    {
        p.length[0] = length;
        p.length[1] = g_header_counted;
    }
}
