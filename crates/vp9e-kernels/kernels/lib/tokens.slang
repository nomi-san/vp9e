// Coefficient tokens (specification 9.3), shared by the frame coding kernels, which count each
// transform block's bool symbols, and the entropy coder, which codes them: each level's token,
// the token tree's codes, the categories' extra bits, and the word a transform block keeps in the
// nonzero map.

import depth;

// The word of a transform block in the nonzero map: 0 when the block keeps no nonzero level,
// otherwise its end of block in the bits of EOB_MASK and, from bit SYMBOLS_SHIFT, the bool
// symbols its tokens take (vp9e-core's token_symbols).
public static const uint EOB_MASK = 0x7ff;
public static const uint SYMBOLS_SHIFT = 11;

// The TOKEN tree: per leaf, the code length, bit i of the code, and the node of bit i in 4-bit
// fields; generated from the tree in vp9e-core's tokens.rs.
public static const uint TOKEN_LENGTH[11] = { 1, 2, 4, 5, 5, 5, 5, 6, 6, 6, 6 };
public static const uint TOKEN_BITS[11] = { 0x0, 0x1, 0x3, 0xb, 0x1b, 0x7, 0x17, 0xf, 0x2f, 0x1f, 0x3f };
public static const uint TOKEN_NODES[11] = { 0x0, 0x10, 0x3210, 0x43210, 0x43210, 0x65210, 0x65210,
                                             0x875210, 0x875210, 0x975210, 0x975210 };

// DCT_VAL_CATEGORY1 to 6: the smallest magnitude, where the extra bits' probabilities start in
// the tables, and how many extra bits there are: category 6 has two more at 10 bits, the first,
// which the tables leave out (lib/entropy's write_tokens).
public static const uint CAT_BASE[6] = { 5, 7, 11, 19, 35, 67 };
public static const uint CAT_OFFSET[6] = { 0, 1, 3, 6, 10, 15 };
public static const uint CAT_BITS[6] = { 1, 2, 3, 4, 5, BIT_DEPTH > 8 ? 16 : 14 };

public uint token_of(uint magnitude)
{
    if (magnitude <= 4)
        return magnitude;
    if (magnitude <= 6)
        return 5;
    if (magnitude <= 10)
        return 6;
    if (magnitude <= 18)
        return 7;
    if (magnitude <= 34)
        return 8;
    if (magnitude <= 66)
        return 9;
    return 10;
}
