// The toolchain and runtime smoke test: a deterministic integer hash per element, written in
// place. Both runtimes must produce exactly the CPU reference's output, which checks the compiled
// SPIR-V and PTX, the parameter passing (one struct of device pointers and scalars, the binding
// model every kernel uses) and 64-bit integer arithmetic on each GPU.

struct SmokeParams
{
    // Device address of `count` 32-bit words, read and overwritten.
    uint* data;
    uint count;
    uint seed;
};

[shader("compute")]
[numthreads(64, 1, 1)]
void smoke(uint3 id: SV_DispatchThreadID, uniform SmokeParams params)
{
    uint i = id.x;
    if (i >= params.count)
        return;

    // The splitmix64 finalizer: 64-bit multiplies and shifts, exact on every backend.
    uint64_t x = (uint64_t(params.data[i]) << 32) | uint64_t(i ^ params.seed);
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    params.data[i] = uint(x) ^ uint(x >> 32);
}
