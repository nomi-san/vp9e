// The bit depth of the pictures a kernel reads and writes, and how their samples lie in memory: four
// 8-bit samples to a 32-bit word, or two 10-bit ones, each in the low bits of a 16-bit half. A
// link-time constant: 8, but in the variants scripts/build-kernels.sh links lib/depth10 into.
//
// At either depth a row of four samples that starts at a multiple of four is whole words, so
// workgroups that write blocks side by side never write the same word.

module depth;

public extern static const uint BIT_DEPTH = 8;

public static const uint WORD_SAMPLES = BIT_DEPTH > 8 ? 2 : 4;
public static const uint SAMPLE_BITS = 32 / WORD_SAMPLES;
public static const uint SAMPLE_MASK = (1u << SAMPLE_BITS) - 1;

// How far the specification shifts left what it gives for 8-bit samples.
public static const uint DEPTH_SHIFT = BIT_DEPTH - 8;
