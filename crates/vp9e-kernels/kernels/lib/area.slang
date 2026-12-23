// Area averaging along one axis: which input samples an output sample covers, and how much of each,
// as vp9e-ref's color module has it.
//
// Along an axis scaled from n samples to m, output sample i covers [i n, (i + 1) n) in units of
// 1 / m of an input sample, so input sample j weighs the overlap of [j m, (j + 1) m) with that
// span; the weights sum to n. Each axis's n and m are divided by their greatest common divisor
// first, which keeps every product within 32 bits.
module area;

// An axis scaled from `n` samples to `m`, both divided by their greatest common divisor.
public struct Axis
{
    public uint n;
    public uint m;
};

public Axis axis(uint n, uint m)
{
    uint a = n;
    uint b = m;
    while (b != 0)
    {
        uint r = a % b;
        a = b;
        b = r;
    }
    Axis s;
    s.n = n / a;
    s.m = m / a;
    return s;
}

// The input samples output sample `i` covers: the first, and one past the last.
public uint2 covered(Axis s, uint i)
{
    uint start = i * s.n;
    return uint2(start / s.m, (start + s.n - 1) / s.m + 1);
}

// The weight of input sample `j` in output sample `i`.
public uint weight(Axis s, uint i, uint j)
{
    uint start = i * s.n;
    return min((j + 1) * s.m, start + s.n) - max(j * s.m, start);
}
