# Changelog

Working log, newest first.

## 2026-12-01 - M1.4: block syntax and frame assembly

- `vp9e-core`: `Frame::write` assembles a complete frame: the uncompressed header, the
  compressed header (whose size the uncompressed header ends with), then the tiles in raster
  order, each but the last preceded by its 4-byte size.
- `vp9e-core`: the tile writer codes each superblock's partition tree and each block's mode info
  from a mode-info grid that holds every block's decisions in each 8x8 cell it covers:
  - partitions, with the frame-edge rules: half-outside squares code one bit or none;
  - key frames: skip, then the luma and chroma intra modes with their neighbor contexts;
  - inter frames: blocks whose segment implies all of their syntax (skip plus a reference,
    which predicts with ZEROMV).

  Partition contexts are read from the grid rather than kept in arrays: the block above gives
  its width class, the block to the left its height class. This matches libvpx, which clears the
  above context once per frame, so tile rows read across their top edge.
- The writer refuses what it cannot code yet instead of writing a wrong stream: residual,
  blocks under 8x8, per-block transform sizes, segment map updates, switchable filters and
  backward adaptation. It also refuses a grid that contradicts its partitions or the frame edges.
- `block` and `modes`: block sizes and partitions, intra and inter modes, references, per-block
  decisions, and tree coding.
- `HeaderError` becomes the crate-wide `WriteError`, with an `Unsupported` variant for syntax not
  implemented yet.
- Tests decode with rusty_vp9 at eleven sizes from 1x1 to 1100x40 with random tile layouts,
  including tile rows that hold no superblock row:
  - key frames with random partitions and modes;
  - P frames that copy their reference bit for bit.

  The streams were also checked by hand with FFmpeg's native decoder, libvpx, and hardware
  decoders on NVIDIA, AMD and Intel GPUs. All of them decode every stream bit-exactly.

## 2026-12-01 - M1.3: tables, frame context and compressed header

- `scripts/gen-vp9-tables.py` transcribes VP9's tables from five libvpx v1.17.0 sources, vendored
  unmodified in `third_party/libvpx/source`, into `vp9e-core::tables`:
  - the default probabilities and the token model (extra-bit probabilities, the Pareto table,
    bands, energy classes);
  - every scan order with its context neighbors;
  - the quantizer steps at 8, 10 and 12 bits.

  The generator pads initializers that C zero-fills to their declared shapes and fails on any
  shape mismatch or missing table.
- `vp9e-core`: `FrameContext`, every probability a frame codes with, with libvpx's defaults.
- `vp9e-core`: the compressed header writer: transform mode, then every probability-update flag in
  the decoder's order, for key and inter frames (reference mode, switchable filters, high-precision
  motion vectors). No probability is updated yet.

## 2026-12-01 - M1.2: uncompressed header and IVF

- `vp9e-core`: `FrameHeader`, an explicit model of the uncompressed header for profiles 0 and 2:
  key and inter frames, references with sign bias, size from a reference, interpolation filter,
  loop filter with per-reference and per-mode deltas, quantizer deltas, segmentation, tiles and
  the compressed header's size. It also writes the "show existing frame" header.
  - The writer follows libvpx's field order and rejects out-of-range or contradictory fields
    instead of writing them; for example, error resilience with a context refresh is refused.
  - `tile_cols_log2_range` gives the tile-column limits for a frame width.
- `vp9e-core`: IVF file and frame headers.
- Tests parse every written header back with rusty_vp9's independent parser (a test-only
  dependency), from 1x1 to 65536x2.

## 2026-12-01 - M1.1: bool encoder and bit writer

- `vp9e-core`: `BoolWriter`, the bool encoder, ported from libvpx v1.17.0 `vpx_writer`. It keeps
  libvpx's arithmetic, with the pending-bit count held as an unsigned value. It writes the
  leading marker bit, pads the end so that the last byte never reads as a superframe marker, and
  reports a full buffer instead of writing past it.
- `vp9e-core`: `BitWriter`, for the uncompressed header's `f(n)` and `su(n)` fields.
- Tests decode every stream with the specification's bool decoding process (9.2), written
  independently of the encoder: random streams, the least likely outcomes in long carry chains,
  literals, and overflow.
- `third_party/libvpx`: libvpx's licence, patent grant and authors, with a provenance note; the
  port is listed in `THIRD_PARTY_NOTICES`.

## 2026-12-01 - M0: scaffold

- Cargo workspace: edition 2024, MSRV 1.95, MIT. Crates `vp9e-core` (`no_std`), `vp9e-ref`,
  `vp9e-kernels`, `vp9e-sys`, `vp9e-gpu`, `vp9e` and `vp9e-sdk`. The C runtime is linked
  statically on Windows.
- `vp9e-sys`: bindings generated from vendored nv-codec-headers n11.0.10.3 (the CUDA driver API
  and NVENC) and from the Windows SDK (D3D11, DXGI, D3DKMT). They are types and constants only,
  committed, and regenerated by `scripts/gen-bindings.ps1`. Loaders open `nvcuda.dll`,
  `nvEncodeAPI64.dll`, `d3d11.dll`, `dxgi.dll` and `gdi32.dll` from System32 at run time.
  - On 64-bit Windows, bindgen drops CUDA's entry-point typedefs because they carry `__stdcall`.
    The generator defines that spelling away for the CUDA header, which changes nothing on x64.
  - Verified on hardware: CUDA device discovery, NVENC's function table (including the
    motion-estimation-only entry points), D3D11 device creation on every adapter, the process GPU
    scheduling class, and each adapter's hardware-scheduling state.
- `vp9e-kernels`: Slang kernels are compiled ahead of time by `scripts/build-kernels.sh` to SPIR-V
  1.5 (validated with `spirv-val`) and to PTX, with Slang 2026.23 pinned by version and SHA-256.
  Every kernel takes one parameter struct of device addresses and scalars: push constants on
  Vulkan, the single kernel parameter on CUDA, with the same layout on both.
- `vp9e-gpu`: minimal CUDA and Vulkan runtimes. A smoke kernel produces the CPU reference's output
  bit for bit on CUDA and on Vulkan across NVIDIA, AMD and Intel GPUs.
- `vp9e-sdk`: `vp9e.dll` with `vp9e_get_version` and the status enum. `include/vp9e.h` is
  generated by cbindgen and committed; tests fail when it is stale and compile it as C and C++.
- CI: format, clippy and tests on Windows; the GPU-free crates on Linux; an MSRV check; cargo-deny.
