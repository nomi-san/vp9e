#!/usr/bin/env bash
# Fetch the pinned Slang release into target/tools/, verified by SHA-256, and print the path of
# its slangc. Only kernel builds need it (scripts/build-kernels.sh): the compiled kernels are
# committed, so a plain build of the workspace does not.
#
#   bash scripts/fetch-slang.sh
#
# The Vulkan SDK bundles a Slang that is too old for CUDA 13: its PTX path cannot load CUDA 13's
# NVRTC (fixed upstream in 2026.22.1). Moving the pin means regenerating and committing every
# compiled kernel in the same change.

set -euo pipefail

version=2026.23
sha256=9fce5e31cc458a6e5752843c7b32f2f3c523efffdc65fad2031208fc0495c8b2

case "$(uname -s)" in
    MINGW* | MSYS* | CYGWIN*) asset="slang-$version-windows-x86_64.zip" ;;
    *) echo "fetch-slang: only Windows is pinned so far" >&2; exit 1 ;;
esac

root="$(cd "$(dirname "$0")/.." && pwd)"
tools="$root/target/tools"
dir="$tools/slang-$version"
slangc="$dir/bin/slangc.exe"

if [ ! -x "$slangc" ]; then
    mkdir -p "$tools"
    zip="$tools/$asset"
    curl -fsSL -o "$zip" "https://github.com/shader-slang/slang/releases/download/v$version/$asset"
    if ! echo "$sha256  $zip" | sha256sum -c --quiet -; then
        rm -f "$zip"
        echo "fetch-slang: $asset does not match its pinned checksum" >&2
        exit 1
    fi
    # Unpack beside the final directory and move it into place, so an interrupted run never
    # leaves a half-extracted toolchain that the check above would take as installed.
    rm -rf "$dir.partial"
    mkdir -p "$dir.partial"
    unzip -q "$zip" -d "$dir.partial"
    mv "$dir.partial" "$dir"
    rm -f "$zip"
fi

echo "$slangc"
