#!/usr/bin/env bash
# Compile every kernel in crates/vp9e-kernels/kernels/ to SPIR-V for Vulkan and PTX for CUDA, into
# crates/vp9e-kernels/compiled/. The outputs are committed, so building the crate needs neither
# Slang nor the CUDA toolkit. Run after editing any kernel and commit sources and outputs together.
#
#   bash scripts/build-kernels.sh
#
# Needs the pinned Slang and NVRTC, fetched on first use by scripts/fetch-slang.sh and
# scripts/fetch-nvrtc.sh, and spirv-val from the Vulkan SDK. PTX targets sm_50 with CUDA 12.0's
# NVRTC, whose PTX ISA 8.0 sets the CUDA backend's driver floor (the R525 line); an installed CUDA
# toolkit, whatever its version, is not used.
#
# **One entry point per file, named after the file**: kernels/smoke.slang defines `smoke`, and
# both outputs keep that name. Shared code goes in modules under kernels/lib/, which kernels import
# and which are not compiled on their own.
#
# Kernels read and write 8-bit pictures (lib/depth). Those in `ten_bit` below are compiled a second
# time for 10-bit ones, with lib/depth10 linked in, as NAME_10, the entry point's name unchanged.

set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
src="$root/crates/vp9e-kernels/kernels"
out="$root/crates/vp9e-kernels/compiled"

slangc="$(bash "$root/scripts/fetch-slang.sh" | tail -n 1)"
nvrtc="$(bash "$root/scripts/fetch-nvrtc.sh" | tail -n 1)"
if [ -n "${VULKAN_SDK:-}" ]; then
    spirv_val="$(cygpath -u "$VULKAN_SDK")/Bin/spirv-val"
else
    spirv_val=spirv-val
fi

mkdir -p "$out"

ten_bit=(downsample entropy_tokens inter_sb_candidates inter_sb_code inter_sb_code8x8 inter_sb_intra
    inter_sb_partition inter_sb_rough inter_sb_shape intra_sb loop_filter motion_search residual_sse
    scene_estimate static_sb test_transform)

# compile NAME OUTPUT [MODULE...]: kernels/NAME.slang to OUTPUT.spv and OUTPUT.ptx, the modules
# linked in.
compile() {
    local name="$1" output="$out/$2"
    shift 2
    # SPIR-V 1.5 with physical storage buffer pointers: every kernel takes its buffers as device
    # addresses in one push-constant struct, the same struct CUDA receives as its parameter.
    # Warning 31010 says arrays sized by link-time constants (lib/sizes32, lib/sizes8, lib/depth)
    # are a work in progress for the reflection API, which nothing here uses.
    "$slangc" "$src/$name.slang" "$@" -I "$src/lib" -entry "$name" -stage compute -O2 \
        -target spirv -profile spirv_1_5 -fvk-use-entrypoint-name -warnings-disable 31010 \
        -o "$output.spv"
    "$spirv_val" --target-env vulkan1.3 "$output.spv"
    # Warning 41012 says a workgroup barrier "upgrades" the profile to cuda_sm_6_0. It is Slang's
    # capability bookkeeping only: NVRTC still compiles for compute_50, the barrier is
    # `bar.sync`, which sm_50 has, and a test checks that every PTX module targets sm_50.
    "$slangc" "$src/$name.slang" "$@" -I "$src/lib" -entry "$name" -stage compute -O2 \
        -target ptx -capability cuda_sm_5_0 -nvrtc-path "$nvrtc" -warnings-disable 41012,31010 \
        -o "$output.ptx"
    echo "built $(basename "$output")"
}

for kernel in "$src"/*.slang; do
    name="$(basename "$kernel" .slang)"
    compile "$name" "$name"
    if [[ " ${ten_bit[*]} " == *" $name "* ]]; then
        compile "$name" "${name}_10" "$src/lib/depth10.slang"
    fi
done
