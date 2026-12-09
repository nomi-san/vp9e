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

`source/vp9/common/` holds `vp9_entropy.c`, `vp9_entropymode.c`, `vp9_entropymv.c`, `vp9_scan.c`,
`vp9_quant_common.c`, `vp9_filter.c` and `vp9_mvref_common.h`, unmodified. Nothing compiles them:
`scripts/gen-vp9-tables.py` reads their table initializers.

## What derives from this

- `crates/vp9e-core/src/bool_coder.rs`: the bool encoder, ported from `vpx_dsp/bitwriter.h` and
  `vpx_dsp/bitwriter.c`.
- `crates/vp9e-core/src/tables/*.rs`: the default probabilities, the token model, the scans and
  their neighbors, the quantizer steps, the interpolation filters, and the motion vector
  candidate positions and mode-context maps, generated from `source/` by
  `scripts/gen-vp9-tables.py`.
- `crates/vp9e-core/src/block.rs`: the subsize, partition-context and largest-transform lookups
  of `vp9/common/vp9_common_data.c`.
- `crates/vp9e-core/src/modes.rs`: the intra mode, inter mode and partition trees of
  `vp9/common/vp9_entropymode.c`, the motion vector trees of `vp9/common/vp9_entropymv.c`, and
  the mode-to-transform-type map of `vp9/common/vp9_blockd.h`.
- `crates/vp9e-core/src/tile.rs`: the partition walk and the block syntax follow `write_modes`,
  `write_modes_sb`, `write_partition`, `write_mb_modes_kf`, `pack_inter_mode_mvs` and
  `write_ref_frames` in `vp9/encoder/vp9_bitstream.c`; the intra-or-inter and reference contexts
  follow `get_intra_inter_context` (`vp9/common/vp9_pred_common.h`) and
  `vp9_get_pred_context_single_ref_p1` (`vp9/common/vp9_pred_common.c`).
- `crates/vp9e-core/src/mvref.rs`: motion vector prediction follows `find_mv_refs_idx` and
  `vp9_find_best_ref_mvs` (`vp9/common/vp9_mvref_common.c` and `vp9_mvref_common.h`).
- `crates/vp9e-core/src/mv.rs`: motion vector coding follows `vp9_encode_mv` and
  `encode_mv_component` (`vp9/encoder/vp9_encodemv.c`).
- `crates/vp9e-core/src/tokens.rs`: token coding follows `tokenize_b`
  (`vp9/encoder/vp9_tokenize.c`) and `pack_mb_tokens` (`vp9/encoder/vp9_bitstream.c`).
- `crates/vp9e-core/src/updates.rs`: the forward probability updates, ported from
  `vp9/encoder/vp9_subexp.c` (the savings searches, `remap_prob`, `update_bits`, the delta's
  subexponential code), `update_coef_probs_common` (`vp9/encoder/vp9_bitstream.c`, its two-loop
  rule) and `update_mv` (`vp9/encoder/vp9_encodemv.c`); `crates/vp9e-core/src/compressed.rs`
  writes them in `write_compressed_header`'s order.
- `crates/vp9e-kernels/kernels/lib/updates.slang`, `entropy_choose.slang` and
  `entropy_header.slang`: the port of `updates.rs` and `compressed.rs` above.
- `crates/vp9e-ref/src/fdct.rs`: the forward transforms, ported from `vp9/encoder/vp9_dct.c` and
  `vpx_dsp/fwd_txfm.c`.
- `crates/vp9e-core/src/quant.rs`: the quantizer's rounding factors, from `vp9_init_quantizer`
  (`vp9/encoder/vp9_quantize.c`).
- `crates/vp9e-ref/src/quant.rs`: the realtime quantizer, ported from `vp9_quantize_fp_c` and
  `vp9_quantize_fp_32x32_c` (`vp9/encoder/vp9_quantize.c`).
- `crates/vp9e-kernels/kernels/lib/transform.slang`: the forward transforms, ported from
  `vp9/encoder/vp9_dct.c` and `vpx_dsp/fwd_txfm.c`, and the realtime quantizer.
- `crates/vp9e-kernels/kernels/tile_entropy.slang`: the bool encoder, ported from
  `vpx_dsp/bitwriter.h` and `vpx_dsp/bitwriter.c`, and the tile syntax of `tile.rs`, `tokens.rs`
  and `mv.rs` above.
- `crates/vp9e-kernels/kernels/lib/mvref.slang`: motion vector prediction, the port of `mvref.rs`
  above.
- `crates/vp9e-core/src/rate.rs`: the one-pass CBR rate control, ported from
  `vp9/encoder/vp9_ratectrl.c` (the minimum quantizer tables, bits per macroblock, targets,
  quantizer bounds and regulation, and the post-encode update), `adjust_frame_rate` in
  `vp9/encoder/vp9_encoder.c`, `vp9_cyclic_refresh_limit_q` in
  `vp9/encoder/vp9_aq_cyclicrefresh.c`, and the Laplacian rate model
  `vp9_model_rd_from_var_lapndz` with its tables in `vp9/encoder/vp9_rd.c`.
- `crates/vp9e-kernels/kernels/rate_pick.slang`: `vp9_rc_regulate_q` and `adjust_q_cbr`
  (`vp9/encoder/vp9_ratectrl.c`) and `vp9_model_rd_from_var_lapndz` (`vp9/encoder/vp9_rd.c`),
  the port of `rate.rs`'s `pick_q` and `residual_price` above.

Each ported file says so at its top, naming the upstream files it follows.
