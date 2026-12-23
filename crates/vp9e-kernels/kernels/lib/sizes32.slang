// The groupshared sizes of a kernel whose transforms go up to 32x32: the link-time constants
// lib/transform, lib/tx_block and lib/inter_sb declare. Every kernel that imports one of those
// modules imports this, lib/sizes16, lib/sizes8 or lib/sizes_decide.

module sizes32;

// g_block and g_levels (lib/transform) and g_pred (lib/tx_block) hold a 32x32 transform block.
export static const uint BLOCK_WORDS = 32 * 32;
export static const uint LEVEL_WORDS = 32 * 32;
export static const uint PRED_WORDS = 32 * 32;
export static const uint MAX_TX_LOG2 = 5;
// Inter prediction's tiles (lib/inter_sb) are 32 samples wide: the 16 + 7 rows of a tile's
// horizontal pass fit g_block.
export static const uint TILE_WIDTH = 32;
