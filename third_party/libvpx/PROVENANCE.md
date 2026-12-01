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

## What derives from this

- `crates/vp9e-core/src/bool_coder.rs`: the bool encoder, ported from `vpx_dsp/bitwriter.h` and
  `vpx_dsp/bitwriter.c`.

Each ported file says so at its top, naming the upstream files it follows.
