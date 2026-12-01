#!/usr/bin/env bash
# Compile every kernel in crates/vp9e-kernels/kernels/ to SPIR-V for Vulkan and PTX for CUDA, into
# crates/vp9e-kernels/compiled/. The outputs are committed, so building the crate needs neither
# Slang nor the CUDA toolkit. Run after editing any kernel and commit sources and outputs together.
#
#   bash scripts/build-kernels.sh
#
# Needs the pinned Slang (fetched on first use by scripts/fetch-slang.sh), spirv-val from the
# Vulkan SDK, and CUDA_PATH naming a CUDA toolkit: Slang produces PTX through its NVRTC.
#
# **One entry point per file, named after the file**: kernels/smoke.slang defines `smoke`, and
# both outputs keep that name. Shared code goes in modules under kernels/lib/, which kernels import
# and which are not compiled on their own.

set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
src="$root/crates/vp9e-kernels/kernels"
out="$root/crates/vp9e-kernels/compiled"

slangc="$(bash "$root/scripts/fetch-slang.sh" | tail -n 1)"
[ -n "${CUDA_PATH:-}" ] || { echo "build-kernels: CUDA_PATH is not set" >&2; exit 1; }
if [ -n "${VULKAN_SDK:-}" ]; then
    spirv_val="$(cygpath -u "$VULKAN_SDK")/Bin/spirv-val"
else
    spirv_val=spirv-val
fi

mkdir -p "$out"
for kernel in "$src"/*.slang; do
    name="$(basename "$kernel" .slang)"
    # SPIR-V 1.5 with physical storage buffer pointers: every kernel takes its buffers as device
    # addresses in one push-constant struct, the same struct CUDA receives as its parameter.
    "$slangc" "$kernel" -I "$src/lib" -entry "$name" -stage compute -O2 \
        -target spirv -profile spirv_1_5 -fvk-use-entrypoint-name \
        -o "$out/$name.spv"
    "$spirv_val" --target-env vulkan1.3 "$out/$name.spv"
    "$slangc" "$kernel" -I "$src/lib" -entry "$name" -stage compute -O2 \
        -target ptx \
        -o "$out/$name.ptx"
    echo "built $name"
done
