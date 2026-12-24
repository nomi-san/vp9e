# vp9e

An experimental VP9 encoder that runs on GPU compute, for real-time video streaming: remote
desktop and game streaming.

## Status

Pre-alpha. This works today:

### Encoding

- The GPU codes key frames and inter frames from end to end: colour conversion, motion search,
  block decisions, residual, loop filter and entropy coding.
- It runs on CUDA (NVIDIA) and on Vulkan (NVIDIA, AMD, Intel). Every GPU produces the same bytes.
- A CPU reference encoder, given the same decisions, produces those bytes too. The tests compare
  the two.
- The streams decode bit-exactly in libvpx, FFmpeg, rusty_vp9 and the hardware decoders of NVIDIA,
  AMD and Intel.

### Picture

- Motion vectors are searched for every 16x16 block, to a quarter of a sample.
- Presets P1 to P7 trade that search for speed, as hardware encoders' presets do. P4 is the
  default, and P5 to P7 code as it does for now. P3 leaves out one refinement: up to 2% faster on
  slower GPUs, for under 1% more bits. P2 also stops at half samples: 4 to 7% faster, for under 1%
  more bits on games, but a pan by fractions of a sample takes four times its bits. P1 searches
  whole samples within 32 of them: 16 to 20% faster, for a fifth more bits on games, and a fast
  scroll takes three times its bits.
- Inter blocks round small coefficients to zero more readily than libvpx's realtime quantizer, the
  more so the coarser the quantizer: games take 3 to 5% fewer bits for the same quality, with 9%
  better colour. Text and interface, and parts of the picture being refined, keep libvpx's
  rounding.
- P frames filter block edges more lightly than libvpx's realtime rule, at three quarters of its
  level: moving text stays sharp, and desktop content takes about 4% fewer bits for the same
  quality, panning and scrolling text 17%.
- In screen content, what comes into the picture, such as a window that opens or the next slide, is
  coded in the block sizes, transforms and prediction modes that cost least, all weighed on the GPU
  side by side. Desktop content takes about 3% fewer bits for the same quality; pages of text and
  slides gain most, up to 14%.
- Parts of the picture that stop changing are refined for a few frames, then skipped. An unchanged
  1080p frame takes about 130 bytes.
- So a new slide sharpens after it appears, and a still desktop sharpens around a playing video.
- A large block that is skipped still has its average colour corrected, so that a faint tint does
  not stay in the picture.

### Input and output

- Pictures come from host memory (NV12 or BGRA) or from Direct3D 11 textures (BGRA), which never
  pass through the host.
- A session can also code 10 bits, from P010 pictures, and HDR (BT.2020 with PQ), from pictures or
  textures in half-float scRGB, the format of an HDR desktop, or in HDR10's R10G10B10A2.
- A session gives the codec string to configure a viewer's decoder with, such as
  `vp09.02.41.10.00.09.16.09.00`. Always send it along: a VP9 stream does not name its primaries or
  its transfer, and Chrome shows an HDR stream without the string in the wrong colours.
- A session can code a smaller size than its pictures: it scales them down on the GPU by area
  averaging. On an RTX 5060, scaling and colour conversion take 0.16 ms (NV12) or 0.36 ms (BGRA)
  from 1080p to 720p, and 0.44 or 0.78 ms from 1440p to 1080p.
- There is a Rust API and a C ABI, in `include/vp9e.h`. Several frames can be in flight.
- `vp9e-cli capture` codes a display live, through Desktop Duplication, and with `--hdr` an HDR
  display in HDR. With `--serve` a browser on the same PC can follow it, in HDR in Chrome on an HDR
  screen.
- Each frame says whether refinement is still pending. A capture that codes only changed frames
  can then code the last one again until it is done.

### Rate control

- Constant quantizer, or constant bitrate with libvpx's one-pass CBR.
- No frame is larger than hardware decoders take.
- For low latency, use a VBV of one frame. P frames then aim near three quarters of a frame's
  share, so that one larger than predicted still fits. Such a stream runs up to a quarter under
  its bitrate.
- A P frame over one and a half times the VBV is coded again, coarser, unless the next one is
  encoded already. It takes some 3 ms at 1080p on an RTX 5060, and saves the link 8 ms or more.
- A fast game at 2 Mbps takes more than its bitrate even at the coarsest quantizer. The further
  such a stream falls behind, the more it saves on motion, then on detail, so that its delay stays
  within a few frames instead of growing.
- In screen content, when most of the picture moves, a rotating share of it is coded finer, as
  libvpx's cyclic refresh does.
- In screen content, a slide change is measured on the GPU first, then coded as finely as its
  budget allows.
- All the rules, and where they differ from libvpx's, are at the top of
  [rate.rs](crates/vp9e-core/src/rate.rs).

### On an unsteady network

- The bitrate, the frame rate and the VBV can change between two frames, without a key frame.
- A lost frame needs no key frame: the application reports it, and the next frame predicts from an
  older one that the viewer has. A key frame would be 3 to 6 times as large, for games 1.6 times.

### Beside a game

- An application can ask Windows to schedule its GPU work ahead of the game's. The library never
  does so on its own.
- With a stand-in for a game holding an RTX 5060 at full load, the REALTIME class kept the latency
  near its idle level.
- [docs/gpu-priority.md](docs/gpu-priority.md) gives the defaults, and what each choice cost a real
  game on NVIDIA and AMD.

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
the GPU, each frame checked against the CPU reference encoder first. With `--bit-depth 10` they
are 10-bit (profile 2).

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

`--bit-depth 10` codes a 10-bit one (yuv420p10le), and `--hdr` one in BT.2020 with PQ. In the APIs a
session's parameters choose its bit depth and its colour, SDR or HDR. 10-bit sessions take P010
pictures in host memory, those in HDR also half-float scRGB and R10G10B10A2, in host memory or
Direct3D 11 textures. HDR streams are for viewers on HDR screens: on an SDR one Chrome shows them
dimmer than the source, and Firefox washed out.

Regenerating the committed artifacts:

| Artifact | Command | Needs |
|---|---|---|
| Kernels | `bash scripts/build-kernels.sh` | the Vulkan SDK; fetches the pinned Slang and NVRTC |
| Bindings | `pwsh -File scripts/gen-bindings.ps1` | Visual Studio, LLVM, bindgen-cli 0.72.1, Git Bash |
| C header | `VP9E_BLESS=1 cargo test -p vp9e-sdk --test abi` | |

## License

MIT; see [LICENSE](LICENSE). Third-party material keeps its own licence; see
[THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
