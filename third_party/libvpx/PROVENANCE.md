# libvpx

The reference VP9 implementation. vp9e ports parts of it and transcribes its tables; this
directory carries the notices that the licence requires to travel with that material, plus the
upstream sources that the table generator reads.

| | |
|---|---|
| Upstream | https://chromium.googlesource.com/webm/libvpx (mirror: https://github.com/webmproject/libvpx) |
| Tag | `v1.17.0` |
| Commit | `6df3ec34557879fff673706f4a1d9fbd0f3a6f0e` (2026-08-20) |
| Licence | BSD-3-Clause (`LICENSE`), with Google's patent grant (`PATENTS`) |

`LICENSE`, `PATENTS` and `AUTHORS` are byte-identical to that tag. Files under `source/`, when
present, are too, at their upstream paths. Do not edit them; to move the pin, replace them from
upstream and regenerate what derives from them.

## Vendored sources

`source/vp9/common/` holds `vp9_entropy.c`, `vp9_entropymode.c`, `vp9_entropymv.c`, `vp9_scan.c`
and `vp9_quant_common.c`, unmodified. Nothing compiles them: `scripts/gen-vp9-tables.py` reads
their table initializers.

## What derives from this

- `crates/vp9e-core/src/bool_coder.rs`: the bool encoder, ported from `vpx_dsp/bitwriter.h` and
  `vpx_dsp/bitwriter.c`.
- `crates/vp9e-core/src/tables/*.rs`: the default probabilities, the token model, the scans and
  their neighbors, and the quantizer steps, generated from `source/` by
  `scripts/gen-vp9-tables.py`.
- `crates/vp9e-core/src/block.rs`: the subsize, partition-context and largest-transform lookups
  of `vp9/common/vp9_common_data.c`.
- `crates/vp9e-core/src/modes.rs`: the intra mode and partition trees of
  `vp9/common/vp9_entropymode.c`, and the mode-to-transform-type map of
  `vp9/common/vp9_blockd.h`.
- `crates/vp9e-core/src/tile.rs`: the partition walk and the key-frame block syntax follow
  `write_modes`, `write_modes_sb`, `write_partition` and `write_mb_modes_kf` in
  `vp9/encoder/vp9_bitstream.c`.
- `crates/vp9e-core/src/tokens.rs`: token coding follows `tokenize_b`
  (`vp9/encoder/vp9_tokenize.c`) and `pack_mb_tokens` (`vp9/encoder/vp9_bitstream.c`).
- `crates/vp9e-ref/src/fdct.rs`: the forward transforms, ported from `vp9/encoder/vp9_dct.c` and
  `vpx_dsp/fwd_txfm.c`.
- `crates/vp9e-core/src/quant.rs`: the quantizer's rounding factors, from `vp9_init_quantizer`
  (`vp9/encoder/vp9_quantize.c`).
- `crates/vp9e-ref/src/quant.rs`: the realtime quantizer, ported from `vp9_quantize_fp_c` and
  `vp9_quantize_fp_32x32_c` (`vp9/encoder/vp9_quantize.c`).
- `crates/vp9e-kernels/kernels/lib/transform.slang`: the forward transforms, ported from
  `vp9/encoder/vp9_dct.c` and `vpx_dsp/fwd_txfm.c`, and the realtime quantizer.
- `crates/vp9e-kernels/kernels/tile_entropy.slang`: the bool encoder, ported from
  `vpx_dsp/bitwriter.h` and `vpx_dsp/bitwriter.c`, and the tile syntax of `tile.rs` and
  `tokens.rs` above.

Each ported file says so at its top, naming the upstream files it follows.
