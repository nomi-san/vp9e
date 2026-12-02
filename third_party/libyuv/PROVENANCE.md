# libyuv

Chromium's YUV conversion library. Firefox converts the pictures its WebCodecs VP9 decoder hands
out to RGB with it, so vp9e ports that one conversion to check Firefox's pictures bit for bit.

| | |
|---|---|
| Upstream | https://chromium.googlesource.com/libyuv/libyuv |
| Version | 1989 (`include/libyuv/version.h`) |
| Commit | `8aca34a98df00659add505a4997f83c8475a19fb` (2026-12-02) |
| Licence | BSD-3-Clause (`LICENSE`) |

`LICENSE` is byte-identical to that commit. Do not edit it; to move the pin, replace it from
upstream and check the port against the new `source/row_common.cc`.

## What derives from this

- `crates/vp9e-cli/src/libyuv.rs`: the BT.709 limited-range YUV to RGB conversion, ported from
  `YuvPixel` and `kYuvH709Constants` in `source/row_common.cc`, the C path without
  `LIBYUV_UNLIMITED_DATA`.

The ported file says so at its top.
