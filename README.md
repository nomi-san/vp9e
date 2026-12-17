# vp9e

An experimental VP9 encoder that runs on GPU compute, for real-time video streaming: remote
desktop and game streaming.

## Status

Pre-alpha. The bitstream writer and a CPU reference encoder produce key frames and inter frames
(every inter mode, motion vectors, residual, the loop filter) that rusty_vp9, FFmpeg's VP9 decoder,
libvpx and the hardware decoders of all three vendors decode bit-exactly. The GPU codes key frames
end to end (colour conversion, intra coding and entropy coding), and inter frames for decisions it
is given (inter prediction with every filter, residual and entropy coding), on CUDA and on Vulkan,
across NVIDIA, AMD and Intel GPUs. Every runtime and device produces the same bytes, the same as the
CPU reference given the same decisions. The GPU searches each 16x16 block's motion vector to a
quarter of a sample, decides each block's mode and skip itself, corrects a large skipped block's
average colour, which inter frames' small transforms cannot see, and runs the loop filter at
libvpx's level for the quantizer. Superblocks whose source has stopped changing are refined for a
few frames, then skip whole, in a segment of their own, without being searched or decided: an
unchanged 1080p frame costs about 130 bytes. An encoding session takes NV12 or BGRA pictures from
host memory, or BGRA textures of an application's Direct3D 11 device without passing them through
the host, through the Rust API or the C ABI in `include/vp9e.h`, with several frames in flight, and
`vp9e-cli capture` codes a display live through Desktop Duplication. An application that streams
beside a game can ask Windows to schedule its GPU work ahead of the game's, which the library
never does on its own: beside a game stand-in holding an RTX 5060 at full load, the REALTIME class
kept a session's latency near its idle latency; `docs/gpu-priority.md` gives the defaults and what
each choice cost a real game on NVIDIA and AMD. Sessions code at a constant
quantizer or a constant bitrate, by libvpx's one-pass CBR, and no frame comes out larger than
hardware decoders take. With a VBV of one frame, as low-latency streaming wants, a P frame aims
near three quarters of a frame's share, as libvpx's do, so that one larger than predicted still
fits; such a stream runs up to a quarter under its bitrate. One that comes out over one and a half
times the VBV all the same is coded again, coarser, when the application locks it, unless it has
encoded the next one already: some 3 ms more on an RTX 5060 at 1080p, where the link would take 8 or
more over the excess. The frames after an overshoot pay it back, up to a second's bits for games and
video and up to the VBV's size for screen content. An application whose link slows down or speeds up
changes a running session's bitrate, frame rate or VBV between two frames, without a key frame: what
was still to send counts as debt at the new rates. One whose viewer loses a frame reports it, and
the next frame predicts from an older one that the viewer has and the session kept: a key frame
would be 3 to 6 times as large, for games 1.6 times. For screen content a P frame's quantizer comes
down at most 8 indices from the frame before's, as libvpx's does, so motion does not swing between
frames that code everything again and frames left with nothing; and a frame that changes most of the
picture, as a game, a pan or a scroll does, codes a rotating share of its changed superblocks at a
finer quantizer, in a segment of their own, as libvpx's cyclic refresh does, so that motion spends
its bitrate on content that then stays sharp. A new picture after a still one, a slide change, would
come out several times a frame's share at the quantizer its bitrate gives; it is measured on the GPU
before it is coded and takes the finest quantizer at which a bound on its size fits its budget, or
the session's coarsest where none does, as libvpx's encoder codes every one, and the rate control
resets. A change to part of the screen keeps the quantizer its bitrate gives. Under a bitrate, each
frame's budget refines the superblocks that stopped changing at a coarse quantizer, the coarsest
first, down to the session's minimum quantizer (40 by default): a frame's changes leave refinement
what it would cost, up to three quarters of the budget. A frame that changes under 1% of the
picture, as a blinking cursor does, refines as a still frame does and leaves the rate control's
averages as they are, so that the next change is not held at the fine quantizer refinement reached.
Each superblock is priced from its own last coding, and no lower than libvpx's model of the error
refining it codes, so that detail a coarse coding dropped, as text's, is not priced as if it cost
nothing. So a slide shown after a change sharpens instead of staying as coarse as the frame that
brought it, and a still desktop around a playing video sharpens while it plays; each frame says
whether refinement is pending, so a capture that codes only changed frames, as `vp9e-cli capture`
does, codes its last one again until it is done.

## Requirements

- Windows x64.
- NVIDIA: driver R525 (528.xx) or later for the CUDA backend, on Maxwell (GTX 900-series) GPUs and
  later. Other NVIDIA setups use the Vulkan backend.
- AMD and Intel: a Vulkan 1.3 driver.

## Goals

- VP9 profile 0, then profile 2 (10-bit), at a few milliseconds of encode latency for 1080p and
  1440p on current GPUs, including while a game loads the same GPU.
- One kernel source in Slang, compiled ahead of time to SPIR-V for Vulkan (NVIDIA, AMD, Intel)
  and to PTX for CUDA (NVIDIA).
- The whole frame stays on the GPU, entropy coding included; the host writes only the headers.
- A C ABI in the style of hardware encoder SDKs, with zero-copy Direct3D 11 input.
- Rate control modes and presets familiar to users of hardware encoders.
- Streams that decode in browsers and in hardware decoders.

## Layout

| Path | Contents |
|---|---|
| `crates/vp9e-core` | bitstream and rate control: no GPU, no threads, no clock (`no_std`) |
| `crates/vp9e-ref` | CPU references for every bit-exact stage, for testing the kernels |
| `crates/vp9e-kernels` | Slang kernels and their committed SPIR-V and PTX |
| `crates/vp9e-sys` | generated bindings (CUDA, NVENC, D3D11, DXGI, D3DKMT) and their run-time loaders |
| `crates/vp9e-gpu` | the CUDA and Vulkan runtimes |
| `crates/vp9e` | the safe Rust API |
| `crates/vp9e-sdk` | the C ABI: `vp9e.dll` and `include/vp9e.h` |
| `crates/vp9e-cli` | the command-line tool: test streams checked against every available decoder |
| `crates/vp9e-play` | the decoder the streams are checked with: FFmpeg, on a GPU's decoder or in software |
| `third_party/` | vendored headers, each with a `PROVENANCE.md` |
| `scripts/` | binding, kernel and header generation |

## Building

Rust stable on Windows x64; the minimum version is in `Cargo.toml`. A plain `cargo build` needs
no shader compiler, CUDA toolkit or C toolchain: the kernels, the bindings and the C header are
generated ahead of time and committed. Driver libraries are opened at run time, so a machine
without a given GPU vendor's driver simply lacks that backend.

```
cargo test --workspace                         # CPU tests
cargo test --workspace -- --include-ignored    # also the tests that need a GPU or FFmpeg
cargo run --release -p vp9e-cli -- oracle      # test streams through every available decoder
```

The oracle checks that rusty_vp9 (in process), FFmpeg's native VP9 decoder and libvpx (through
FFmpeg, found on `PATH` or through `VP9E_FFMPEG`) all output exactly the encoder's
reconstruction, frame by frame. With `--gpu cuda` or `--gpu vulkan:N` the streams are coded on
the GPU, each frame checked against the CPU reference encoder first.

Hardware decoders are checked with `vp9e-play`, on streams the oracle keeps with the checksum
of each reconstructed frame beside them:

```
cargo run --release -p vp9e-cli -- oracle --gpu cuda --keep streams
cargo run --release -p vp9e-play -- --hwaccel d3d11va --device 0 streams/*.ivf
```

`vp9e-play` loads FFmpeg 4 to 9 at run time, from `PATH`, `VP9E_FFMPEG_DIR` or `--ffmpeg`, and
decodes with `d3d11va`, `cuda`, `vulkan`, `qsv` or in software. A picture that comes back
decoded in software where hardware was asked for counts as a failure, as FFmpeg falls back
silently when a device cannot decode a stream.

A raw I420 sequence is coded on the GPU with `encode`, which can check every frame against the
CPU reference encoder:

```
cargo run --release -p vp9e-cli -- encode --gpu cuda --size 1920x1080 --check input.yuv out.ivf
```

Regenerating the committed artifacts:

| Artifact | Command | Needs |
|---|---|---|
| Kernels | `bash scripts/build-kernels.sh` | the Vulkan SDK; fetches the pinned Slang and NVRTC |
| Bindings | `pwsh -File scripts/gen-bindings.ps1` | Visual Studio, LLVM, bindgen-cli 0.72.1, Git Bash |
| C header | `VP9E_BLESS=1 cargo test -p vp9e-sdk --test abi` | |

## License

MIT; see [LICENSE](LICENSE). Third-party material keeps its own licence; see
[THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
