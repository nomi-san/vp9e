# nvcodec headers

Unmodified upstream copy. Do not edit any file under `include/`; to change the pin, replace the
whole directory from upstream and regenerate the bindings.

| | |
|---|---|
| Upstream | https://github.com/FFmpeg/nv-codec-headers |
| Tag | `n11.0.10.3` |
| Commit | `625b3199e94db49e3bb0dc797fc4cffbf7115d81` (2023-09-28) |
| Video Codec SDK | 11.0.10 |
| Minimum driver | Windows 456.71, Linux 455.28 |

The five headers and `README` are byte-identical to that tag, fetched from the tag itself and
compared by SHA-256 when they were added. `.gitattributes` keeps git from converting their line
endings.

## Licensing

Each header carries its own permission notice, which is what makes redistribution here possible;
there is no separate licence file upstream. `nvEncodeAPI.h`, `dynlink_cuviddec.h` and
`dynlink_nvcuvid.h` are NVIDIA's, 2010-2020. `dynlink_cuda.h` and `dynlink_loader.h` belong to
the upstream project. All five grant use, copy, modification and redistribution on the condition
that the notice travels with the file, which it does.

`dynlink_cuda.h` is why NVIDIA's own `cuda.h` is not needed here: it declares the driver API's
types and entry points as function typedefs, under a licence that allows redistribution, which
`cuda.h`'s does not.

## Why this version, and not the newest

**Every encoder struct carries a version stamp built from the header it was compiled against**,
and compatibility is one-way: a newer driver accepts an older stamp, an older driver rejects a
newer one with an invalid-version status on every call. So the header a binary is built against
silently sets its **minimum driver version**.

The encoder uses one NVENC feature, motion-estimation-only mode, which this header already has
(`NvEncRunMotionEstimationOnly`, `NV_ENC_CAPS_SUPPORT_MEONLY_MODE`). Nothing newer is needed, so
the pin stays where it keeps the driver floor lowest. **Raise it only for a feature we call**, and
record the new floor here.

The CUDA side has no such stamp: entry points are resolved by name at run time, and functions this
header lacks (priority streams, graphs, green contexts) are declared by hand beside their use.

## What is generated from this

`scripts/gen-nvidia-bindings.sh` generates `crates/vp9e-sys/src/ffi/windows/{cuda,nvenc,
nvenc_guids,nvenc_versions}.rs`: types and constants only, committed so that no build machine
needs a C toolchain. The decode headers are vendored because they are part of the upstream unit;
nothing generates from them.
