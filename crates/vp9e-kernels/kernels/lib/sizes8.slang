// The groupshared sizes of a kernel whose transforms go up to 8x8 (lib/sizes32 describes the
// constants): the inter coder's CODE pass on frames that decide their blocks under
// TX_MODE_SELECT, whose residuals take 4x4 and 8x8 transforms. About a quarter of lib/sizes32's
// memory, so several times as many of its workgroups fit at once.

module sizes8;

// Inter prediction's tiles are 16 samples wide, so g_block holds the 16 + 7 rows of 16 a tile's
// horizontal pass makes, more than an 8x8 block or eight 4x4 blocks need.
export static const uint TILE_WIDTH = 16;
export static const uint BLOCK_WORDS = (16 + 7) * 16;
// g_levels and g_pred: eight 4x4 blocks (lib/tx_block's batches), or one 8x8.
export static const uint LEVEL_WORDS = 8 * 16;
export static const uint PRED_WORDS = 8 * 16;
export static const uint MAX_TX_LOG2 = 3;
