#!/usr/bin/env bash
# Fetch the pinned NVRTC, CUDA's runtime compiler, into target/tools/, verified by SHA-256, and
# print the path Slang's -nvrtc-path takes (the DLL without its extension). Only kernel builds
# need it (scripts/build-kernels.sh).
#
#   bash scripts/fetch-nvrtc.sh
#
# The pin sets the CUDA backend's driver floor: a driver JIT-compiles PTX only up to the ISA
# version it supports. CUDA 12.0's NVRTC writes PTX ISA 8.0, which every driver of the R525 line
# and later runs; CUDA 13 also drops the pre-Turing GPUs that sm_50 PTX keeps. The archive is
# NVIDIA's redistributable build, checksum from its redistrib_12.0.0.json manifest.

set -euo pipefail

version=12.0.76
sha256=2e97727ea5c943d0757e564fe87818a5c8c3d27bc78d60a7aaab8874e3ec5960

case "$(uname -s)" in
    MINGW* | MSYS* | CYGWIN*) ;;
    *) echo "fetch-nvrtc: only Windows is pinned so far" >&2; exit 1 ;;
esac

root="$(cd "$(dirname "$0")/.." && pwd)"
tools="$root/target/tools"
name="cuda_nvrtc-windows-x86_64-$version-archive"
dir="$tools/nvrtc-$version"
dll="$dir/bin/nvrtc64_120_0.dll"

if [ ! -f "$dll" ]; then
    mkdir -p "$tools"
    zip="$tools/$name.zip"
    curl -fsSL -o "$zip" \
        "https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvrtc/windows-x86_64/$name.zip"
    if ! echo "$sha256  $zip" | sha256sum -c --quiet -; then
        rm -f "$zip"
        echo "fetch-nvrtc: $name.zip does not match its pinned checksum" >&2
        exit 1
    fi
    # Unpack beside the final directory and move it into place, so an interrupted run never
    # leaves a half-extracted compiler that the check above would take as installed.
    rm -rf "$dir.partial"
    mkdir -p "$dir.partial"
    unzip -q "$zip" -d "$dir.partial"
    mv "$dir.partial/$name" "$dir"
    rm -rf "$dir.partial" "$zip"
fi

cygpath -w "${dll%.dll}"
