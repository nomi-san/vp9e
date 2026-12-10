// Tests the transform module against vp9e-ref: each workgroup transforms one block of `input`
// into `output`, forward from residuals, or back from coefficient levels with reconstruct_levels.
// The inverse also stores the final levels into `input` and the number of halvings into
// `halvings`.
//
// The quantizer comes from a buffer, as intra_sb's does: parameters hold scalars and addresses
// only (see vp9e-kernels' KernelParams).

import transform;
import sizes32;

struct TestTransformParams
{
    int* input;
    int* output;
    uint* halvings;
    Quantizer* quantizer;
    uint n_log2;
    uint tx_type;
    uint inverse;
    uint pad;
};

[shader("compute")]
[numthreads(32, 1, 1)]
void test_transform(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID, uniform TestTransformParams p)
{
    uint n = 1u << p.n_log2;
    uint size = n * n;
    uint base = group.x * size;
    uint t = local.x;
    for (uint i = t; i < size; i += 32)
    {
        g_block[i] = p.input[base + i];
        g_levels[i] = p.input[base + i];
    }
    GroupMemoryBarrierWithGroupSync();
    if (p.inverse != 0)
    {
        uint halvings = reconstruct_levels(t, int(p.n_log2), p.tx_type, *p.quantizer);
        if (t == 0)
            p.halvings[group.x] = halvings;
        for (uint i = t; i < size; i += 32)
            p.input[base + i] = g_levels[i];
    }
    else
    {
        forward_2d(t, n, p.tx_type);
    }
    for (uint i = t; i < size; i += 32)
        p.output[base + i] = g_block[i];
}
