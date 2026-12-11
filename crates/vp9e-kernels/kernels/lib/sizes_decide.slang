// The groupshared sizes of the inter coder's decision passes, CANDIDATES and PARTITION (lib/sizes32
// describes the constants): they weigh vectors by predicting blocks, in tiles 16 samples wide, and
// code no transform. A third of lib/sizes32's memory or less, so several times as many of their
// workgroups fit at once.

module sizes_decide;

// g_block holds the 16 + 7 rows of 16 a tile's horizontal pass makes.
export static const uint TILE_WIDTH = 16;
export static const uint BLOCK_WORDS = (16 + 7) * 16;
// g_pred holds CANDIDATES' 12x12 area of search vectors and their counts (area_vectors).
export static const uint PRED_WORDS = 2 * 12 * 12;
// Neither pass transforms: g_levels goes unused, and no transform is computed.
export static const uint LEVEL_WORDS = 8 * 16;
export static const uint MAX_TX_LOG2 = 3;
