// BT.709 limited range in 16-bit fixed point, the constants of vp9e-ref's color module.
module color;

// Luma of one pixel: the weights are scaled to the 219 codes of limited range.
public uint luma(int3 c)
{
    int sum = 11966 * c.x + 40254 * c.y + 4064 * c.z;
    return uint(clamp((sum + (16 << 16) + (1 << 15)) >> 16, 0, 255));
}

// Chroma of a block from the sums of its four pixels' red, green and blue. Each set of weights
// sums to zero, so every gray is exactly 128.
public uint chroma_u(int3 sum)
{
    int s = -6596 * sum.x - 22188 * sum.y + 28784 * sum.z;
    return uint(clamp((s + (128 << 18) + (1 << 17)) >> 18, 0, 255));
}

public uint chroma_v(int3 sum)
{
    int s = 28784 * sum.x - 26145 * sum.y - 2639 * sum.z;
    return uint(clamp((s + (128 << 18) + (1 << 17)) >> 18, 0, 255));
}
