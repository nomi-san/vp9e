// The groupshared sizes of a kernel whose transforms go up to 16x16 (lib/sizes32 describes the
// constants): the intra coder of key frames. A quarter of lib/sizes32's memory, so several times as
// many of its workgroups fit at once.

module sizes16;

export static const uint BLOCK_WORDS = 16 * 16;
export static const uint LEVEL_WORDS = 16 * 16;
export static const uint PRED_WORDS = 16 * 16;
export static const uint MAX_TX_LOG2 = 4;
