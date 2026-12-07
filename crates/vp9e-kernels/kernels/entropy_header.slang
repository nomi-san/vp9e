// The frame's compressed header (lib/header_coding), staged from the frame's table against the
// defaults (lib/updates): the workgroup describes every probability the header may update, each
// its bool symbols in a word, finds the transform sizes whose coefficient probabilities change,
// and leaves both in device memory, with whether the frame's symbols were counted (the parallel
// path's layout said they fit, so the probabilities may have been updated; WALK may yet send the
// tiles to the serial path), where entropy_contribute's last workgroup codes them beside the
// tiles' contributions.

import entropy;
import updates;
import header_coding;

struct HeaderParams
{
    EntropyFrame* frame;
    // The probabilities every frame starts from, a word per slot.
    uint* defaults;
    UpdateTables* tables;
    // Device memory: HEADER_ENTRIES + 2 words, each probability's unit, then a bit per transform
    // size whose coefficient probabilities change, then whether the frame's symbols were counted.
    uint* units;
};

static const uint THREADS = 256;

static groupshared uint g_units[HEADER_ENTRIES];
// A bit per transform size whose coefficient probabilities change.
static groupshared uint g_any;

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

// The kernel's work, `p` taken by value: Slang 2026.23 aborts (an internal error, slang-ir.cpp's
// structType assert) compiling a function that indexes an array through a struct pointer read
// straight from the entry point's uniform parameters.
void header(HeaderParams p, uint t)
{
    EntropyFrame* f = p.frame;
    if (t == 0)
        g_any = 0;
    GroupMemoryBarrierWithGroupSync();
    for (uint j = t; j < HEADER_ENTRIES; j += THREADS)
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
    for (uint j = t; j < HEADER_ENTRIES; j += THREADS)
        p.units[j] = g_units[j];
    if (t == 0)
    {
        p.units[HEADER_ENTRIES] = g_any;
        p.units[HEADER_ENTRIES + 1] = f.layout[1];
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void entropy_header(uint3 thread: SV_GroupThreadID, uniform HeaderParams p)
{
    header(p, thread.x);
}
