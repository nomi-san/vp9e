// The parallel bool coder's tiles, a thread each in one workgroup (lib/coder): from the tile's
// start, after its marker bit, each group's start through the groups' specs; the position after
// its last symbol and after the 32 stop symbols, and so its length; where its digits and its
// words of output start; and whether the frame's digits fit, which picks the path that codes it:
// tile_entropy codes a frame whose digits do not.

import entropy;
import coder;

struct WalkParams
{
    EntropyFrame* frame;
};

static const uint THREADS = 256;

groupshared uint g_digits[THREADS];
groupshared uint g_output[THREADS];

[shader("compute")]
[numthreads(256, 1, 1)]
void entropy_walk(uint3 thread: SV_GroupThreadID, uniform WalkParams params)
{
    EntropyFrame* f = params.frame;
    if (f.layout[1] == 0)
        return;
    uint t = thread.x;
    // VP9 has 256 tiles at most.
    uint digits = 0;
    uint output = 0;
    if (t < tile_count(f))
    {
        uint range = RANGES;
        uint position = 0;
        uint first = tile_field(f, t, TILE_FIRST_GROUP);
        for (uint g = first; g < first + tile_field(f, t, TILE_GROUPS); g++)
        {
            f.group_starts[2 * g] = range;
            f.group_starts[2 * g + 1] = position;
            follow(f.group_spec, g, range, position);
        }
        f.tile_layout[t * TILE_WORDS + TILE_END] = position;
        // The stop symbols, 32 zeros at probability 128 (BoolWriter.finish), move the position
        // past 24, after which the encoder writes a byte for every 8 bits.
        for (uint i = 0; i < 32; i++)
            advance(range, position, 128 << 1);
        uint length = (position - 24) / 8 + 1;
        f.tile_layout[t * TILE_WORDS + TILE_LENGTH] = length;
        // A digit per byte and two after the last, which its carries read; and its bytes with the
        // padding byte, in words.
        digits = length + 2;
        output = length / 4 + 1;
        f.parts[2 * t] = 0;
        f.parts[2 * t + 1] = 0;
    }
    g_digits[t] = digits;
    g_output[t] = output;
    GroupMemoryBarrierWithGroupSync();
    if (t == 0)
    {
        uint total_digits = 0;
        uint total_output = 0;
        for (uint k = 0; k < THREADS; k++)
        {
            uint d = g_digits[k];
            uint o = g_output[k];
            g_digits[k] = total_digits;
            g_output[k] = total_output;
            total_digits += d;
            total_output += o;
        }
        bool fits = total_digits <= f.digit_capacity;
        f.layout[1] = fits ? 1 : 0;
        f.layout[LAYOUT_DIGITS] = fits ? total_digits : 0;
        f.layout[LAYOUT_OUTPUT] = total_output;
    }
    GroupMemoryBarrierWithGroupSync();
    if (t < tile_count(f))
    {
        f.tile_layout[t * TILE_WORDS + TILE_FIRST_DIGIT] = g_digits[t];
        f.tile_layout[t * TILE_WORDS + TILE_FIRST_OUTPUT] = g_output[t];
    }
}
