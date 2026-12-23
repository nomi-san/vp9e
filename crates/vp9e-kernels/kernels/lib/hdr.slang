// The colours of HDR pictures in 32-bit integers, as vp9e-ref's hdr module has them, so that every
// backend agrees bit for bit where floating point's powers would not.
//
// Light is linear, in units of 2^-24 of scRGB's 80 nits, the smallest step of a half float, up to
// PQ's 10,000 nits: 31 bits. A signal is PQ's (SMPTE ST 2084) in 16 bits, full range.
module hdr;

static const uint MOST = 125 << 24;

// The light of a half float, exact but held to 10,000 nits either way: a colour outside BT.709 has
// a negative component. A NaN has none.
int light_of(uint h)
{
    uint exponent = (h >> 10) & 31;
    uint mantissa = h & 1023;
    uint light = exponent == 0 ? mantissa : (1024 + mantissa) << (min(exponent, 21) - 1);
    light = exponent > 21 ? MOST : min(light, MOST);
    light = exponent == 31 && mantissa != 0 ? 0 : light;
    return (h >> 15) != 0 ? -int(light) : int(light);
}

// One component in BT.2020's primaries of light `v` in BT.709's: `row` is its row of the matrix
// (BT.2087) in 16 bits, which weighs the light's high and low halves apart to stay within 32. What
// a colour lacks outside BT.2020 is zero.
uint component(int3 row, int3 v)
{
    int3 hi = v >> 16;
    uint3 lo = uint3(v) & 0xffff;
    int high = row.x * hi.x + row.y * hi.y + row.z * hi.z;
    uint low = uint(row.x) * lo.x + uint(row.y) * lo.y + uint(row.z) * lo.z;
    return uint(max(high + int((low + (1 << 15)) >> 16), 0));
}

// The light in BT.2020's primaries of pixel (x, y) of an scRGB picture, four half floats a pixel and
// rows `pitch` words apart, an even number. The pointer is cast before it is offset: offset first,
// Intel's Vulkan driver steps along the row by words, not by pixels.
public uint3 rgba16f_light(uint* input, uint pitch, uint x, uint y)
{
    uint2 pixel = ((uint2*)input)[y * (pitch / 2) + x];
    uint3 h = uint3(pixel.x & 0xffff, pixel.x >> 16, pixel.y & 0xffff);
    int3 v = int3(light_of(h.x), light_of(h.y), light_of(h.z));
    return uint3(component(int3(41118, 21580, 2838), v), component(int3(4528, 60263, 745), v),
                 component(int3(1074, 5768, 58694), v));
}

// The signal of `light` along the intervals of `signals`, vp9e-core's PQ_SIGNALS: a unit each
// below 64, then 32 an octave.
uint signal(uint* signals, uint light)
{
    uint shift = light < 64 ? 0 : firstbithigh(light) - 5;
    uint i = shift == 0 ? light : 32 + (shift << 5) + ((light >> shift) & 31);
    uint rest = light & ((1u << shift) - 1);
    uint part = shift > 16 ? rest >> (shift - 16) : rest << (16 - shift);
    uint interval = signals[i];
    return (interval & 0xffff) + (((interval >> 16) * part + (1 << 15)) >> 16);
}

public uint3 signals_of(uint* signals, uint3 light)
{
    return uint3(signal(signals, light.x), signal(signals, light.y), signal(signals, light.z));
}

// The three 10-bit codes of an R10G10B10A2 pixel.
public uint3 codes(uint pixel)
{
    return uint3(pixel, pixel >> 10, pixel >> 20) & 1023;
}

// The 10-bit luma, limited range, of a pixel's signals.
public uint luma(uint3 s)
{
    return 64 + ((14728 * s.x + 38012 * s.y + 3325 * s.z + (1u << 21)) >> 22);
}

// The 10-bit chroma of a block from the sums of its four pixels' signals. Each set of weights sums
// to zero, so every grey is exactly 512.
public uint chroma_u(uint3 sum)
{
    int3 s = int3(sum);
    return uint(512 + ((3584 * s.z - 1001 * s.x - 2583 * s.y + (1 << 20)) >> 21));
}

public uint chroma_v(uint3 sum)
{
    int3 s = int3(sum);
    return uint(512 + ((3584 * s.x - 3296 * s.y - 288 * s.z + (1 << 20)) >> 21));
}
