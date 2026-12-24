# Changelog

Working log, newest first.

## 2026-12-24 - M6.14: CUDA scales pictures from system memory 2 to 5 times faster

- A session that codes smaller frames than its pictures now copies each picture from system memory
  to the GPU before it scales it down, on CUDA. The scaling reads pixels more than once, and CUDA
  does not cache the system memory a kernel reads: what several subgroups share crosses the bus for
  each of them. Direct3D 11 textures were in GPU memory already. Vulkan does cache, and still scales
  every picture from where it lies: a copy first took 0.07 to 0.9 ms longer on a Radeon 780M and an
  Arc A380, and on an RTX 5060 between 0.18 ms less and 0.18 more.
- Where twice the picture's width is a multiple of the frame's, as from 4K to 1440p or 1080p, NV12
  and BGRA pictures are still scaled from where they lie. The subgroups then read whole 64-byte
  blocks and share none, which takes no longer than a copy.
- The conversion stage on an RTX 5060 through CUDA, before -> after, p50:

  | From, to | NV12 | BGRA | Half floats, HDR | R10G10B10A2, HDR |
  |---|---|---|---|---|
  | 1440p to 1080p | 1.15 -> 0.44 ms | 2.85 -> 0.78 ms | 3.60 -> 1.39 ms | 4.03 -> 0.83 ms |
  | 1080p to 900p | 0.87 -> 0.29 ms | 2.11 -> 0.49 ms | 2.46 -> 0.85 ms | 2.66 -> 0.53 ms |
  | 3440x1440 to 2560x1080 | 1.74 -> 0.56 ms | 4.50 -> 1.02 ms | 5.70 -> 1.89 ms | 6.03 -> 1.12 ms |
  | 4K to 1440p | 0.53 -> 0.53 ms | 1.36 -> 1.36 ms | 6.63 -> 2.87 ms | 7.41 -> 1.64 ms |
  | 1080p to 720p | 0.15 -> 0.15 ms | 0.35 -> 0.36 ms | 1.60 -> 0.79 ms | 1.78 -> 0.48 ms |

- The copy takes GPU memory the size of a BGRA picture, 14.7 MB at 1440p, or in HDR of one in half
  floats, 29.5 MB, for the whole session, not per frame in flight.
- Streams are byte for byte as before: the four formats at seven pairs of sizes.
- Tests: pictures of packed and of padded rows, scaled between eight pairs of sizes, match the CPU
  reference on an RTX 5060 on CUDA and Vulkan, an RX 9060 XT, a Radeon 780M and an Arc A380.

## 2026-12-24 - M6.13: what comes into a screen's picture takes fewer bits

- In screen content, the blocks of a P frame that no motion vector predicts well, those of a window
  that opens, of the next slide or of what something uncovers, now take the sizes, transforms and
  prediction modes that cost least by their squared error and an estimate of their bits: one 32x32
  block, 16x16 ones or 8x8 ones, in 16x16, 8x8 or 4x4 transforms, by DC, V, H or TM. Before, they
  kept the size the motion search had left them, mostly 16x16, in 8x8 transforms, or in 4x4 where
  the source has few colours.
- Two passes between those that code the inter and the intra blocks do it, every 16x16 square on its
  own and all of them side by side. The first codes each square roughly, so that the second predicts
  from about what a decoder will have. Predicted from the source instead, the modes fitted edges
  that no decoder sees, and nine tenths of the gain was gone.
- P frames' bits for the same quality, in percent (BD-rate against the previous build over whole
  1080p clips, PSNR-Y / SSIM / VMAF; negative: fewer):

  | Clip | q 120 to 240 | 2 to 16 Mbps, one-frame VBV |
  |---|---|---|
  | Slides | -14.0 / -17.8 / -10.9 | -3.7 / -3.2 / -2.8 |
  | Wikipedia | -7.0 / -7.6 / -5.9 | -8.4 / -12.2 / -8.5 |
  | IDE | -4.0 / -4.6 / -2.5 | -3.8 / -5.3 / -1.5 |
  | Animated desktop | -2.5 / -3.3 / -2.1 | -4.4 / -7.1 / -4.2 |
  | Ten desktop clips, mean | -3.4 / -4.5 / -3.4 | -3.4 / -4.9 / -2.7 |

  At constant quantizers VMAF is at its ceiling on two of the ten clips, which its mean leaves out.
  At 10 bits, a slide change took 13.9% fewer bits by PSNR and Wikipedia 6.8%.
- P frames' whole GPU time at q 160, of the slides their largest frame, a slide change, of the
  others the median, before -> after:

  | GPU | Slide change | Wikipedia | Animated desktop |
  |---|---|---|---|
  | RTX 5060, CUDA | 6.9 -> 6.7 ms | 2.6 -> 2.6 ms | 2.5 -> 2.6 ms |
  | RTX 5060, Vulkan | 7.5 -> 6.9 ms | 2.5 -> 2.5 ms | 2.5 -> 2.5 ms |
  | RX 9060 XT | 7.4 -> 7.6 ms | 3.2 -> 3.2 ms | 3.1 -> 3.2 ms |
  | Radeon 780M | 13.1 -> 15.5 ms | 5.2 -> 5.2 ms | 5.4 -> 5.5 ms |
  | Arc A380 | 23.1 -> 25.2 ms | 8.6 -> 8.4 ms | 8.4 -> 8.5 ms |

  A captured desktop's frames became bitstream live on an RX 9060 XT in 3.87 ms at the median, 3.82
  before, each the mean of four captures of 15 s. Beside a stand-in for a game, the animated desktop
  at 10 Mbps and 60 frames a second took 3.56 ms on an RTX 5060 through CUDA, in the REALTIME class,
  and 3.94 on an RX 9060 XT, 3.50 and 3.88 before.
- Games are coded as before, byte for byte, and take the same time. New content in them is a smaller
  share of the bits, and shaping it gained nothing beyond the noise.
- Key frames stay as they are: 0.1 to 0.2% of a live desktop stream's bytes.
- `vp9e.dll` grows from 12.96 to 14.59 MB, by the two passes' kernels for both bit depths and both
  runtimes.
- Tests: on frames of new squares among old ones, at both depths, every cell of a shaped block, its
  size, transform and modes, is the CPU reference's, in superblocks refreshed at a finer quantizer
  too, on an RTX 5060 on CUDA and Vulkan, an RX 9060 XT, a Radeon 780M and an Arc A380. 40 streams
  of shaped blocks at eight sizes and both depths decode to their reconstructions in FFmpeg, libvpx,
  rusty_vp9 and Chrome and on the 780M's and the A380's decoders, and those of the sizes it takes on
  the RTX 5060's. Of 45 mistakes made in turn in the new code, 43 fail a test, and the other two
  change no output.

## 2026-12-23 - M6.12: key frames take a quarter to half of the time

- A key frame is coded in 16x16 squares, one anti-diagonal of squares of every tile column at a
  time, a workgroup for each square's luma and another for its chroma. Before, the diagonals were of
  superblocks and ran over the whole frame, and one workgroup coded a superblock's blocks one after
  another: 46 diagonals at 1080p with at most 17 workgroups at once, so that a diagonal of one
  superblock took as long as one of 17. Intra prediction reads only what lies above, to the left and
  above left, and nothing across a tile column's left edge, so 99 steps of up to 240 workgroups do.
- Whole 1080p key frames, handed in to having their bytes, p50, at q 100, before -> after:

  | GPU | Game, 8 bits | Desktop, 8 bits | Game, 10 bits | Desktop, 10 bits |
  |---|---|---|---|---|
  | RTX 5060, CUDA | 14.7 -> 3.2 ms | 15.3 -> 3.6 ms | 16.7 -> 3.7 ms | 17.3 -> 4.0 ms |
  | RTX 5060, Vulkan | 13.1 -> 3.3 ms | 13.8 -> 3.8 ms | 14.5 -> 3.9 ms | 14.8 -> 4.3 ms |
  | RX 9060 XT | 18.4 -> 4.4 ms | 18.3 -> 4.9 ms | 19.6 -> 5.1 ms | 19.5 -> 5.7 ms |
  | Radeon 780M | 24.3 -> 11.8 ms | 25.9 -> 13.1 ms | 26.5 -> 13.5 ms | 27.9 -> 15.3 ms |
  | Arc A380 | 43.1 -> 10.5 ms | 44.4 -> 12.0 ms | 45.3 -> 11.7 ms | 46.4 -> 12.9 ms |

  Their coding stage alone, the game at 8 bits: RTX 5060 12.5 -> 1.1 ms through CUDA and 10.5 -> 1.0
  through Vulkan, RX 9060 XT 15.0 -> 1.2, Radeon 780M 16.0 -> 3.7, Arc A380 35.4 -> 2.8. P frames
  take the time they took.
- Beside a stand-in for a game that kept the GPU about 70% busy, the game clip's key frames, coded
  at 60 frames a second: RTX 5060 14.8 -> 3.7 ms through CUDA and 13.3 -> 3.6 through Vulkan, both
  in the REALTIME class, and RX 9060 XT 17.1 -> 4.5.
- Streams are byte for byte as before: 13 clips at q 100 at both depths and three at three bitrates
  on an RTX 5060 through CUDA, and two clips at both depths on each GPU of the table.
- Key frames have 16x16 blocks, and 8x8 ones where a 16x16 one would reach past the frame's edge,
  each in its largest transforms: what sessions have always coded. The kernel took other partitions
  and transform sizes too, for tests alone, and no longer does. It finds the blocks from the
  frame's size, so sessions upload no partition for key frames, and it needs 3.6 KB of workgroup
  memory where it took 12.9.
- The times that the entry on 10-bit key frames (M8.4) gave for Vulkan on an RTX 5060 were too short
  and are corrected there. NVIDIA's Vulkan driver writes a timestamp before the work ahead of it has
  ended, unless a memory barrier comes first, so 1.6 ms of each key frame counted in the stage after
  it.
- Tests: 129 key frames a depth match the CPU reference's levels, reconstruction and bytes and
  decode bit-exact in rusty_vp9, one of them with a level that only 10 bits can code, on an RTX 5060
  on CUDA and Vulkan, an RX 9060 XT, a Radeon 780M and an Arc A380. The oracle's 44 GPU-coded
  streams a depth decode bit-exact in libvpx, FFmpeg and rusty_vp9. Of 20 mistakes made in turn in
  the new code, 18 fail a test, and the other two change no output.

## 2026-12-23 - M8.7: HDR live in Chrome

- `vp9e-cli capture --hdr --serve PORT` serves an HDR stream to the live page; before, `--serve`
  took 8 bits alone. The server sends the page the stream's codec string, and the page configures
  its decoder with it, for 8-bit streams too.
- Chrome 159 tone-maps whatever a canvas draws to SDR, even a half-float one, so the page shows an
  HDR stream in a video element that it feeds frame by frame. Firefox 161 has no way to: its
  WebCodecs refuse 10-bit VP9, which the page and the tool then say.
- Checked on two HDR virtual displays: known colours drawn on one were captured, coded at a fine
  quantizer and served, and Chrome showed them on the other, whose desktop was captured in turn.
  Greys from 5 to 2,000 nits came out within 2% of the light drawn and 10,000 as 9,632, and colours
  within about 3%, out to BT.2020's primaries.
- A picture reached the second display two refreshes after the first, 16.7 ms at 120 Hz at the
  median, in HDR through the video element and at 8 bits through the canvas alike.

## 2026-12-23 - M8.7: the codec string, and 10 bits and HDR in the C API

- `vp9e_get_codec_string`, `Session::codec` in Rust, gives the codec string to configure a viewer's
  decoder with: `vp09.02.41.10.00.09.16.09.00` for 1080p60 in HDR at 20 Mbps. It always names the
  colour. A VP9 stream carries its colour's matrix alone, and Chrome 159 takes an HDR stream whose
  string leaves the colour out for BT.709. The level is the first that holds the frame size and the
  frame rate and bitrate the session has. `vp9e-cli encode` prints the string.
- `vp9e_session_params` ends with two new fields, `bit_depth` (8 or 10) and `color`
  (`VP9E_COLOR_BT709`, or `VP9E_COLOR_BT2020_PQ` for HDR). Both zero are 8-bit SDR, as before, but
  the structure is longer: applications must be compiled again. A zero `min_q` is 46 at 10 bits and
  24 in HDR.
- New picture formats: `VP9E_FORMAT_P010`, `VP9E_FORMAT_RGBA16F` and `VP9E_FORMAT_RGB10A2`. An HDR
  session's textures are half floats or R10G10B10A2. A session refuses pictures and textures of
  another bit depth or colour with `VP9E_ERROR_UNSUPPORTED`.
- Checked: a C program's streams at 8 bits, at 10 and in HDR are byte for byte those of the Rust
  API, from pictures and from textures. Chrome 159 decodes each kind of stream by its string in the
  right colours, and Firefox 161 the 8-bit one; its WebCodecs refuse 10-bit VP9.

## 2026-12-23 - M8.6: HDR streams start with the bits SDR ones do

- At a bitrate, an HDR stream started soft: its first key frame took half of the bits of the same
  clip's in 10-bit SDR, and the three frames after it 0.7 to 0.8 of theirs. PQ gives the same
  picture a narrower range of signals, so HDR's frames take about half of SDR's bits at a quantizer,
  while the rate control started from SDR's sizes and from the coarsest quantizer.
- In HDR its correction factors now start at 0.55 instead of 1, and its quantizer averages where
  frames of that size take what SDR's take at the coarsest quantizer. Measured on eight clips at 10,
  20 and 50 Mbps with SDR white at 240 nits, the first key frame takes 0.84 to 0.98 of SDR's bits
  and the next three frames 0.93 to 0.97. With white at 100 or 480 nits, or highlights near 1,000,
  the first takes 0.74 to 1.23. A link of the bitrate falls about as far behind as in SDR.
- In displayed light (mean dE_ITP) the first frame is 24 to 29% nearer its source than before, and
  the next seven 9 to 25%.
- SDR streams are byte for byte as before. An HDR stream at a very fine constant quantizer starts
  nearer to it: at 24, 1080p's first key frame takes 28 where the cap on frame size held it at 46.

## 2026-12-23 - M8.6: HDR textures and HDR desktops

- An HDR session on a Direct3D 11 device takes half-float (`DXGI_FORMAT_R16G16B16A16_FLOAT`) and
  HDR10 (`DXGI_FORMAT_R10G10B10A2_UNORM`) textures, of the frame size or larger, registered and
  waited for as BGRA8 ones are in an SDR session. Each kind of session refuses the other's textures.
  P010 textures are not taken, as NV12 ones are not: drivers misread the second plane of a shared
  texture.
- `vp9e-cli capture --hdr` codes the desktop of an HDR display in HDR. It asks Desktop Duplication
  for half floats (`IDXGIOutput5::DuplicateOutput1`), which Windows gives only to a process that is
  per-monitor DPI aware. An SDR desktop comes with its white at 80 nits. `--serve` stays 8-bit.
- Checked on an HDR virtual display through CUDA and Vulkan on an RTX 5060, at a fine quantizer: 32
  patches of known colours, from black to 10,000 nits and out to BT.2020's primaries, all came out
  of the decoded stream with exactly the codes the conversion defines.
- Copying a 1080p texture into device memory and converting it, p50 in ms, a half-float one in HDR
  against a BGRA8 one at 8 bits: RTX 5060 0.19 against 0.07 through CUDA and 0.12 against 0.03
  through Vulkan, RX 9060 XT 0.13 against 0.05, Radeon 780M 0.81 against 0.38, Arc A380 0.81 against
  0.36.

## 2026-12-23 - M8.6: sessions code HDR pictures

- `SessionParams::color` chooses the colour of a session's frames: SDR in BT.709, the default, or
  HDR (`Color::Bt2020Pq`), 10-bit frames in BT.2020 with PQ and limited range, as HDR10 has it. Key
  frames name BT.2020's matrix, a grey one in the place of one too large too. VP9 has no field for
  PQ or the primaries: a viewer learns them beside the stream.
- HDR sessions take, from host memory, P010 in that colour, half-float scRGB
  (`Picture::Rgba16f`), the format of an HDR desktop, and HDR10's R10G10B10A2 (`Picture::Rgb10a2`).
  Textures come next, and the C API codes 8 bits until then.
- The GPU converts both RGB formats in 32-bit integers, PQ from a table that
  `scripts/gen-pq-tables.py` makes, so every GPU gives the same samples. Inside BT.709 none is
  further than 0.54 of a 10-bit code from the exact value, and greys stay grey. Light past 10,000
  nits is held to them, and what a colour has outside BT.2020 is dropped.
- HDR pictures larger than the frame are scaled down by the mean of their light. The mean of a white
  and a black pixel's PQ signals has 8% of their light, which would thin white text on black.
- A bitrate's finest quantizer index should be 24 in HDR (`DEFAULT_MIN_Q_HDR`), not 46. PQ's codes
  are spread evenly over what an eye tells apart, SDR's lie closest near white, so at one index an
  HDR picture is further from its source as it is seen. Eight 1080p clips, as a desktop with SDR
  white at 240 nits shows them, coded by both kinds of session on an RTX 5060: at 46 HDR's mean
  difference in displayed light (dE_ITP, ITU-R BT.2124) was 54% larger than SDR's at 46; at 24 it
  was 11% larger, the hundredth of the pixels furthest off 29% closer, for 2% more bits.
- `vp9e-cli encode --hdr` codes raw 10-bit sequences in BT.2020 with PQ.
- Converting a picture to a 1080p frame, p50 in ms, from device memory; the 8-bit BGRA8 conversion
  is there to compare. From host memory half floats, 8 bytes a pixel, take 1.0 to 2.9 ms at 1080p
  where the picture crosses a bus:

  | GPU | BGRA8 | Half floats | R10G10B10A2 | BGRA8, from 4K | Half floats | R10G10B10A2 |
  |---|---|---|---|---|---|---|
  | RTX 5060, CUDA | 0.013 | 0.047 | 0.016 | 0.174 | 0.263 | 0.219 |
  | RTX 5060, Vulkan | 0.012 | 0.050 | 0.014 | 0.165 | 0.275 | 0.211 |
  | RX 9060 XT | 0.016 | 0.069 | 0.023 | 0.236 | 0.438 | 0.333 |
  | Radeon 780M | 0.144 | 0.357 | 0.188 | 0.827 | 1.581 | 1.244 |
  | Arc A380 | 0.148 | 0.366 | 0.269 | 0.934 | 1.850 | 1.664 |

- Intel's Vulkan driver steps along a buffer by the narrower type where a pointer is offset first
  and then cast to a wider one, so the kernels cast first and offset after.
- 8-bit and 10-bit SDR streams are byte for byte the last version's.

## 2026-12-23 - M8.5: sessions code at 10 bits

- `SessionParams::profile` chooses the frames' bit depth: 8 bits (`Profile::Zero`), the default, or
  10 (`Profile::Two`), coded from P010 pictures in host memory (`Picture::P010`) of the frame size.
  Refinement, refreshes, scene changes, frames coded again, recovery, replaced frames and completion
  events work as at 8 bits. A session refuses pictures of the other depth. Textures, HDR formats and
  scaling at 10 bits come next, and the C API codes 8 bits until then.
- The rate control reads the 10-bit steps by libvpx's rules for them, its tables checked against
  what libvpx's own functions print. What a bit weighs once the link falls behind is worked out in
  64 bits: against 10-bit squared errors it passes 32 on the way.
- A bitrate's finest quantizer index should be 46 at 10 bits (`DEFAULT_MIN_Q_10`), not 40: 10-bit
  steps are finer there, and 46 has the step that 40 has at 8 bits. At 40 a dense key frame had more
  to code than the entropy coder has room for.
- The cap on a frame's size counts a byte a sample at both depths, as the decoders' limits do not
  grow with the depth.
- `vp9e-cli encode --bit-depth 10` codes raw 10-bit sequences (yuv420p10le), and `oracle --gpu`
  takes `--bit-depth 10`.
- Eight 1080p clips coded at both depths, 48 frames each: at constant quantizers 10 bits take 0.6%
  fewer bits for the same luma PSNR, between 2.0% fewer and 0.5% more from clip to clip, and 3.4%
  fewer for the same chroma PSNR; at 2 to 16 Mbps, 0.6% and 3.6% fewer. At the coarsest quantizers
  desktops lose up to 0.6 dB for up to 4% fewer bits: libvpx's reciprocal of a step, rounded down,
  is up to 11% off there at 10 bits.
- A P frame at 20 Mbps, the same 1080p content at both depths in turn, p50 from handing in the
  picture to having its bytes, 8 bits -> 10:

  | GPU | A game | An animated desktop |
  |---|---|---|
  | RTX 5060, CUDA | 4.70 -> 5.11 ms | 3.30 -> 3.64 ms |
  | RTX 5060, Vulkan | 4.90 -> 5.35 ms | 3.45 -> 3.94 ms |
  | RX 9060 XT | 5.39 -> 5.98 ms | 4.10 -> 4.74 ms |
  | Radeon 780M | 12.46 -> 14.09 ms | 7.51 -> 8.69 ms |
  | Arc A380 | 18.41 -> 20.07 ms | 11.14 -> 12.29 ms |

  On the RTX 5060 and the RX 9060 XT 38 to 92% of the added GPU time goes to reading the picture,
  twice the size, from host memory. Every GPU gave the same streams.
- `vp9e.dll` grows from 7.4 to 12.6 MB with the 10-bit kernels. 8-bit streams are byte for byte the
  previous build's.
- Tests: the sessions' tests run at both depths, but for those of scaling and of changes of the
  bitrate, on an RTX 5060 on CUDA and Vulkan, an RX 9060 XT, a Radeon 780M and an Arc A380. 10-bit
  streams coded on the GPU decode to their reconstructions in rusty_vp9, FFmpeg's decoder, libvpx,
  NVDEC, D3D11VA on NVIDIA, AMD and Intel, Intel's QSV and Chrome; AMD's decoder alone refused one
  test key frame at index 1, over the 2.5 MB it takes, which the cap keeps sessions under. Each of
  59 mistakes made in turn in the 10-bit rules fails a test.

## 2026-12-23 - M8.5: inter frames code at 10 bits on the GPU

- Every kernel that reads or writes an inter frame's samples is built for 10-bit pictures too, from
  the same source: the passes that weigh, merge and code its blocks, the motion search, change
  detection, the errors a refinement is priced by and the measure of a scene change. The 8-bit
  kernels stay the same programs: all their PTX byte for byte, and their SPIR-V but for five files
  in which only the numbering and the order of declarations changed.
- Differences and squared errors stay those of 10-bit samples, and the weights of a bit against them
  are 4 and 16 times the 8-bit ones; libvpx divides the errors instead, which drops their low bits.
  Only the sums that detect a scene change and the measure of its size are on the scale of 8-bit
  samples, for the thresholds they meet. One P frame of each of seven clips, coded at both depths at
  the same quantizer, came out 2.7% larger at q 100, where 10-bit steps are 1.6% finer, for 0.23 dB
  more luma PSNR, and 0.5% smaller at q 180 for 0.03 dB more, all together.
- The motion search looks for whole vectors in 8-bit pictures of half and a quarter of the size at
  either depth. A 10-bit picture's samples are rounded to 8 bits on the way and held to 255, as four
  white ones round to 256.
- Inter blocks begin to round their levels down further at four times the 8-bit steps, 188 and 448,
  not at the steps of the same quantizer indices, which are up to 16% finer at 10 bits there.
- Change detection loads 10-bit rows sixteen bytes at a time. A word at a time, as at 8 bits, it
  took a Radeon 780M 3.5 times as long.
- A 1080p P frame at q 100, the same content at both depths in turn, p50 of its GPU time from change
  detection to entropy coding, 8 bits -> 10:

  | GPU | A game | An animated desktop |
  |---|---|---|
  | RTX 5060, CUDA | 5.20 -> 5.42 ms | 3.32 -> 3.30 ms |
  | RTX 5060, Vulkan | 5.32 -> 5.59 ms | 3.52 -> 3.48 ms |
  | RX 9060 XT | 5.50 -> 5.64 ms | 3.50 -> 3.33 ms |
  | Radeon 780M | 15.18 -> 17.09 ms | 9.62 -> 10.46 ms |
  | Arc A380 | 20.10 -> 21.20 ms | 12.55 -> 13.08 ms |

- No session codes 10 bits yet: its rate control and its input come next.
- Tests: at both depths, the inter frames, merged blocks, static superblocks and colour corrections
  match the CPU reference in levels, reconstruction and bytes and decode bit-exact in rusty_vp9; the
  motion search finds known vectors, and its smaller pictures are exact; change detection finds a
  change of one level in one sample; the scene change's measure is the host's. A new test codes one
  P frame at both depths and wants much the same blocks and size, which a weight on the wrong scale
  fails while everything still decodes. On an RTX 5060 on CUDA and Vulkan, an RX 9060 XT, a Radeon
  780M and an Arc A380. Each of 39 mistakes made in turn in the 10-bit code fails a test.

## 2026-12-22 - M8.4: key frames code at 10 bits on the GPU

- The key frame kernel and the entropy coder's token kernel are built for 10-bit pictures too, from
  the same source: the samples predicted from where there are none (511 and 513 around 512), the
  clips to 1023, the 18 bits a coefficient must fit in, the quantizer without its 16-bit clamp, and
  the 16 extra bits of the largest tokens. Every 8-bit kernel is byte for byte the previous build's.
- At 10 bits the inverse transforms' sums of products need more than 32 bits, and so do those of the
  forward 32x32's rows. The kernels keep such a sum in two 32-bit parts, which is exact, and not in
  64 bits: Intel's Vulkan driver has miscompiled shifts of 64-bit products, and the key frame kernel
  takes 166 registers on an RTX 5060 this way, 178 with 64-bit sums and 164 at 8 bits.
- A 1080p key frame of a game at q 100, the same content at both depths in turn, p50 of its coding:

  | GPU | 8 bits | 10 bits |
  |---|---|---|
  | RTX 5060, CUDA | 12.7 ms | 13.8 ms |
  | RTX 5060, Vulkan | 10.5 ms | 11.4 ms |
  | RX 9060 XT | 14.6 ms | 15.5 ms |
  | Radeon 780M | 15.8 ms | 16.8 ms |
  | Arc A380 | 34.2 ms | 35.4 ms |

- The quantizer stays libvpx's. A finer reciprocal, closer to the division at 10 bits, took 0.2%
  fewer bits for the same luma PSNR and 1.9% more for the same chroma PSNR over 16 key frames.
- No session codes 10 bits yet: inter frames come next.
- Tests: at both depths the transforms match the CPU reference on random residuals, on those that
  make each coefficient as large as it gets (130,942 at 10 bits), and on levels up to and past the
  range a decoder takes. 129 key frames a depth, one with a level only 10 bits can code, match its
  levels, reconstruction and bytes, and decode bit-exact in rusty_vp9. On an RTX 5060 on CUDA and
  Vulkan, an RX 9060 XT, a Radeon 780M and an Arc A380. Each of 31 mistakes made in turn in the
  10-bit code fails a test.

## 2026-12-22 - M8.3: the loop filter takes 15% less time through Vulkan on an RTX 5060

- The words a thread loads go through one array, read inside a small loop that is left a loop, and
  the words it stores are packed in an unrolled one. NVIDIA's Vulkan compiler makes slower code of
  the first with the loop unrolled or each word a variable of its own, Intel's of the second as a
  loop. Both bit depths take this form, in less code: 10-bit samples need no array of their own for
  their second word.
- A 1080p frame of a game at q 100, p50, the old kernel and the new in turn within one process:

  | GPU | 8 bits | 10 bits |
  |---|---|---|
  | RTX 5060, Vulkan | 0.428 -> 0.366 ms | 0.422 -> 0.358 ms |
  | RTX 5060, CUDA | 0.425 -> 0.425 ms | 0.388 -> 0.388 ms |
  | RX 9060 XT | 0.355 -> 0.355 ms | 0.339 -> 0.339 ms |
  | Radeon 780M | 0.872 -> 0.873 ms | 0.939 -> 0.937 ms |
  | Arc A380 | 1.091 -> 1.052 ms | 1.198 -> 1.198 ms |

  Beside a synthetic load of 7 ms a pass the gains are the same: 14 and 15% on the RTX 5060, 3% on
  the Arc A380.
- Tests: both kernels match the CPU reference on these GPUs. Each of 16 mistakes made in turn in the
  code that moves the samples fails a test at every bit depth where it changes the result.

## 2026-12-22 - M8.3: 10-bit pictures on the GPU, P010 input and the loop filter

- Pictures on the GPU hold 10-bit samples too, two to a 32-bit word where 8-bit ones lie four to a
  word. A kernel's bit depth is a constant set when it is linked, 8 unless said: the build script
  compiles the kernels it lists a second time for 10 bits, from the same source (`NAME_10`). Every
  8-bit kernel is byte for byte the previous build's.
- The loop filter is the first kernel at both depths. At 10 bits it moves four samples at a time, as
  at 8, and its workgroups have 128 threads, half of which only help to move the superblock. Ported
  line by line it took 230 registers on an RTX 5060, against 79 now and 128 at 8 bits, and 1.9 times
  the 8-bit filter's time on an Arc A380. A 1080p frame of a game at q 100, p50:

  | GPU | 8 bits | 10 bits |
  |---|---|---|
  | RTX 5060, CUDA | 0.42 ms | 0.39 ms |
  | RTX 5060, Vulkan | 0.43 ms | 0.42 ms |
  | Radeon 780M | 0.95 ms | 1.06 ms |
  | Arc A380 | 1.09 ms | 1.20 ms |

- P010 pictures in host memory convert to 10-bit pictures: the samples copied, the chroma split, the
  edges repeated. A picture larger than the frame is not scaled down yet.
- No session codes 10 bits yet.
- Tests: the loop filter at both depths and the conversions match the CPU reference on an RTX 5060,
  on CUDA and Vulkan, an RX 9060 XT, a Radeon 780M and an Arc A380. Each of 24 mistakes made in turn
  in the two 10-bit kernels fails a test.
- Known to fail: on the Radeon built into a desktop Ryzen (RDNA2, driver 32.0.21045.35002) a P010
  picture of 1920x1080 comes out wrong, the first 2 MiB of its luma plane holding what belongs 2 MiB
  further on. It is not the kernel: plain copies through buffers of 3 to 8 MiB come back wrong there
  too, two parts of a buffer being one piece of memory. 1080p pictures were right on that GPU with
  the driver before.

## 2026-12-22 - M6.6: a cached CUDA graph no longer outlives what it names

- The CUDA runtime keeps an executable graph for each shape of batch and updates it to the next
  batch of that shape. It kept them after the kernels, textures and fences they name were destroyed.
  CUDA may give a destroyed object's handle to the next one made, which an update cannot tell from
  it, so a batch could run a kernel that was no longer there. Dropping a kernel, a texture or a
  fence now destroys the kept graphs first, and the next batch of each shape makes its own.
- A session loads its kernels once, so only one that registers a texture after unregistering another
  could meet this. The conversion test, which loads its kernels again for every case, did: 2 of 8
  runs failed on an RTX 5060, each with an error in the display driver's log. With the change 20 of
  20 pass, with none, though in 13 of them a kernel got the handle of another that was gone.
- Tests: no graph is left once a kernel is dropped, and textures imported one after another, each in
  the last one's place, are each copied themselves.

## 2026-12-22 - M8.2: the CPU reference codes 10-bit pictures

- The CPU reference encoder, which the GPU's kernels are checked against, codes 10-bit 4:2:0
  pictures (VP9 profile 2) beside 8-bit ones. Its pictures, prediction, reconstruction and loop
  filter are generic over the sample: a byte at 8 bits, a 16-bit word at 10. What the specification
  scales with the bit depth is scaled: the quantizer's steps, the samples predicted from where there
  are none (511 and 513 around 512), the clips to 1023, the loop filter's thresholds and its narrow
  filter's clamp, the 18 bits a coefficient must fit in, and the 16 extra bits of the largest
  tokens. The quantizer is libvpx's for high bit depths, which does not clamp a coefficient: no
  residual gives a level that leaves those 18 bits.
- Inter blocks round small coefficients to zero over the same quantizer indices as at 8 bits.
- `vp9e-cli oracle --bit-depth 10` codes the test streams at 10 bits, and one more whose levels
  only 10 bits have. The GPU still codes 8 bits only.
- Tests: the 8-bit streams are byte for byte the previous build's. 166 10-bit streams, from 1x1 to
  1920x1080 and from lossless to quantizer 255, decode bit-exact in rusty_vp9 and FFmpeg's VP9
  decoder, 56 of them in libvpx too; in D3D11VA and QSV on an Arc A380; in Chrome 159; and, those of
  at least 128x128, in NVDEC and D3D11VA on an RTX 5060. D3D11VA on a Radeon 780M decodes all but
  six bit-exact and refuses those, 1080p streams with key frames of 2.7 MB and more: its limit is
  the same as at 8 bits. Each of 30 mistakes made in turn in the 10-bit rules fails a test.

## 2026-12-22 - M6.8: on Arc A-series GPUs a session runs on the graphics queue

- Intel's Arc A-series (DG2) never runs its compute engine beside its graphics engine: the firmware
  gives them turns, to work around the hardware, as Intel's Linux driver says. Under Windows, on an
  Arc A380, a graphics engine kept busy held its turn for about 64 ms, whatever the compute queue's
  priority or the process's class: beside such a load a session took 149 ms a frame where it takes
  22 alone, every stage at its idle speed but the one running when a turn ended.
- On those GPUs, known by their PCI IDs, the Vulkan runtime now takes the graphics family's queue,
  at HIGH as before. Every other GPU keeps its compute-only queue.
- Arc A380, 1080p pictures back to back at q 100, beside a synthetic load of 7 ms a pass, two runs
  of each build in turn, p50 / p95: 149 / 149 -> 29 / 42 ms; idle 21.7 / 23.2 -> 21.6 / 23.0. The
  load pays: 120 -> 66 passes a second. Given a picture every 33 ms the session codes 21 a second
  where it coded 6, and the load runs 85 to 95 against 122.
- `docs/gpu-priority.md` has the Arc's numbers. Not tried: a real game, another Arc GPU, Windows 11.
- Checks: streams are byte for byte the previous build's on an Arc A380 and a Radeon 780M (60 frames
  of a game and of a desktop), the 780M's times are as they were, and the GPU tests pass on both. A
  unit test says which PCI IDs take the graphics queue.

## 2026-12-22 - M6.8: the priority guide says how to leave the capture copy out

- Beside a game on AMD's GPUs a frame waits for one thing still, the capture's own Direct3D 11 copy.
  An application whose own indirect display driver makes the display can leave it out: the driver
  shares its swapchain's buffers and a fence by NT handles, and a session takes them as they are
  (`vp9e_register_input`, `d3d11_fence`). `docs/gpu-priority.md` says how, and what that asks of the
  application. No code changed.
- Live on a 1080p 60 Hz virtual display at 10 Mbps, beside a synthetic load of 7.7 ms a frame, two
  captures of 900 frames an arm, from having the picture to its bitstream p50 / p95 / p99, ms:

  | GPU | Desktop Duplication | The driver's buffers |
  |---|---|---|
  | RX 9060 XT | 6.4 / 7.8 / 8.3 | 3.4 / 4.1 / 5.4 |
  | RTX 5060, CUDA, class REALTIME | 3.6 / 4.3 / 4.9 | 3.5 / 4.2 / 6.7 |
  | RTX 5060, Vulkan, class REALTIME | 3.9 / 5.4 / 6.1 | 3.6 / 4.6 / 6.1 |

  The load ran no slower beside the driver's: 106 frames a second against 96 on the RX 9060 XT, 89
  against 82 and 99 against 88 on the RTX 5060. On the RX 9060 XT the copy was done 3.8 ms after the
  desktop's present at the median, and the driver's buffer written 0.3 ms before the present.
- Idle, the driver's frames took 0.2 to 0.3 ms longer at the median. It hands over the display's own
  60 pictures a second, where duplication handed over 87 to 93 at the pace of a faster main
  monitor, each with less change in it.
- Checks: from the buffers of a stand-in driver, shared by another process, 150 frames are byte for
  byte those the same pictures give from host memory, on a Radeon 780M and an Arc A380. The 32 live
  streams decode identically in libvpx and FFmpeg.

## 2026-12-21 - M6.11: the bool coder's runs merge once they reach the same range

- The parallel bool coder ran each chunk of a tile's symbols from all 128 ranges the coder can
  start it in, a thread each, to the chunk's end: run twice, that pass took about half of a key
  frame's entropy time and a fifth to a half of a game P frame's. Runs that reach the same range
  step alike from there on, their positions a constant apart, and most meet early: in 1080p games
  and desktops a chunk's 128 runs hold 17 to 29 ranges after 16 symbols, 9 to 14 after 64 and 5 or
  6 at its end.
- entropy_spec now merges a chunk's runs after 8 words and again after 32, the lowest run claiming
  each range, and steps only the runs that remain; a thread left without one skips the steps. Each
  start range's spec word is its run's end, moved by the offsets its merges recorded: the same
  words as before, so the same bytes.
- Two layouts, chosen by the GPU's vendor (`Gpu::vendor`, from its PCI vendor ID): four chunks a
  workgroup on AMD's GPUs (entropy_spec4), which keeps four chunks' runs stepping where one chunk
  leaves three of a workgroup's four waves idle once its runs merge; one chunk a workgroup on the
  others, as Intel's compiler runs the four-chunk kernel 8 lanes wide instead of 32 and NVIDIA's
  Vulkan driver runs it slower too.
- Entropy stage before -> after, ms, the mean of the clips' p50s (16 frames each, idle):

  | GPU | P frames, q 100 | P frames, q 40 | Key frames, q 100 | Key frames, q 40 |
  |---|---|---|---|---|
  | RTX 5060, CUDA | 0.56 -> 0.51 | 0.89 -> 0.74 | 1.63 -> 1.27 | 2.57 -> 2.04 |
  | RTX 5060, Vulkan | 0.64 -> 0.55 | 1.04 -> 0.79 | 2.16 -> 1.50 | 3.20 -> 2.14 |
  | RX 9060 XT | 1.00 -> 0.85 | 1.85 -> 1.42 | 3.23 -> 2.29 | 4.98 -> 3.47 |
  | Radeon iGPU | 10.6 -> 7.2 | 25.2 -> 15.7 | 56.9 -> 34.2 | 93.4 -> 55.4 |
  | Radeon 780M | 3.54 -> 3.05 | 5.58 -> 4.64 | 11.74 -> 8.64 | 18.48 -> 13.36 |
  | Arc A380 | 2.29 -> 2.14 | 3.50 -> 3.13 | 4.89 -> 4.24 | 7.57 -> 6.48 |

  The first four on minecraft, eurotruck, debugging, desk-anim, scroll4 and pan6, the last two on
  seven of AOM's test clips (minecraft, eurotruck, starcraft, wikipedia, slides, debugging and
  spreadsheet). Desktop P frames that change little have few chunks and gain under 0.1 ms.
- Tried first: four chunks a workgroup and four runs a thread on every GPU. AMD's gained as they do
  now, the RTX 5060's about half as much under Vulkan, and the Arc A380's nothing, its compiler
  running that kernel 8 lanes wide; requiring 16 or 32 lanes made it spill.
- Tests: a new GPU test runs both layouts on every device, whatever its vendor, against each start
  range's run from the CPU coder's update: chunks of 1 to 128 words, runs that merge early, late or
  never past 64 ranges, slot codes and padding halves. The GPU tests pass on the RTX 5060 under
  CUDA and Vulkan, the RX 9060 XT and the Radeon iGPU, but for the C program's Direct3D 11 test,
  which found no GPU on its default adapter before this change too, and on a Radeon 780M and an
  Arc A380 under Vulkan. The streams of the clips above are byte for byte the previous build's on
  all six.

## 2026-12-21 - M8.1: the decoder checks read 10-bit pictures

- `vp9e-play` checks 10-bit streams: a decoder's yuv420p10le and P010 pictures checksum as their
  samples' values in little-endian 16-bit words, the layout of FFmpeg's yuv420p10le and of
  rusty_vp9. Live viewing stays 8-bit.
- The browser check knows VP9 profile 2: it sends a profile-2 key frame as a key frame,
  configures the decoder for the stream's bit depth and hashes 10-bit frames (I420P10), and
  rusty_vp9's references take two bytes a sample above 8 bits.
- A profile-2 stream from libvpx checks bit-exact in FFmpeg's decoders, rusty_vp9, NVDEC and
  D3D11VA on an RTX 5060, D3D11VA on a Radeon 780M and an Arc A380, the A380's QSV, and Chrome
  159. Firefox 160's WebCodecs refuses profile 2 ("The given encoding is not supported"), checked
  headless. 8-bit streams check as before.

## 2026-12-21 - M6.10: BGRA pictures in host memory convert in 40% less time

- The BGRA conversion reads each pixel once for luma and chroma both, where it read each twice. A
  picture in host memory is read across the bus, so on an RTX 5060 a 1080p picture converts in
  0.32 ms instead of 0.56, and a 720p one in 0.15 ms instead of 0.25. Read from device memory, as
  pictures scaled down are, the two take about the same time, so Direct3D 11 textures, which are
  copied into device memory first, should gain little. The output is unchanged.
- Tests: the GPU tests pass on the RTX 5060 under CUDA and under Vulkan on the Radeon 780M and
  the Arc A380.

## 2026-12-21 - M7: sessions scale larger pictures down on the GPU

- A session can take pictures larger than the frames it codes: `SessionParams::input_size` in
  Rust, `input_width` and `input_height` in the C ABI, where zero is the frame's size. NV12 and
  BGRA pictures in host memory and registered Direct3D 11 textures come at that size, and each is
  scaled down to the frame size on the GPU before its colour conversion, by area averaging: each
  sample is the mean of the input over the area it covers, rounded along each input row first,
  then down the column of row means; NV12's luma and chroma planes scale apart. The CPU
  reference, `color::scale_down`, scales the same way, so the tests still compare bytes.
- An application that codes a fast game at a low bitrate at 720p can thus keep capturing at
  1080p. A change of size still takes a new session, which starts with a key frame.
- A kernel of its own scales into a frame-sized buffer, one thread per output word, and the
  colour conversion runs on that buffer unchanged; sessions that do not scale run as before. On
  an RTX 5060, 1080p pictures coded at 720p take 0.16 ms to scale and convert in NV12 and
  0.36 ms in BGRA, against 0.15 and 0.57 ms to convert them at 1080p; the frame's GPU time falls
  from 4.5 to 2.9 ms.
- Tried first: scaling inside the conversion kernels. NV12 pictures that were not scaled took 10%
  longer, BGRA was fast only at 91 registers and six times the code, and scaling took 0.37 ms
  (NV12) and 0.66 ms (BGRA).
- Tests: the conversion test also checks eight scalings, by halves and thirds, by uneven ratios,
  along one axis, by one sample, to a single pixel and between odd sizes; sessions given larger
  NV12, BGRA and texture pictures code the bytes of sessions given the scaled pictures. The GPU
  tests pass on the RTX 5060 under CUDA and under Vulkan on the Radeon 780M and the Arc A380.

## 2026-12-20 - M6.9: P frames filter block edges more lightly

- P frames' loop filter level is three quarters of libvpx's realtime rule, a linear fit of the
  level to the quantizer's step; key frames keep the rule. libvpx itself takes five eighths of it
  in its realtime mode with cyclic refresh.
- Bits are the BD-rate against before by PSNR-Y on three games and ten desktop clips at 1080p. At
  constant bitrates of 2 to 16 Mbps with a VBV of one frame: desktop clips -3.7% (CIEDE2000 -4.8%,
  VMAF -3.9%), panning and scrolling text -17%, games -0.5% (VMAF -1.2%); one game's luma took
  1.6% more. At constant quantizers: desktop clips -1.5% (CIEDE2000 -3.7%), games +0.4%. Moving
  text stays sharper under the lighter filter and predicts the next frame better.
- Tried as well, at constant bitrates: five eighths gained a little more on scrolling (-21%) but
  lost 3% on a game and on a video in a desktop; stronger levels lost everywhere, a quarter more
  1.2% on games and 7% on desktop clips, half again 2.8% and 15%.
- The time is unchanged. Tests: the unit test pins the new levels; the GPU tests pass on the
  RTX 5060 under CUDA and under Vulkan on the Radeon 780M and the Arc A380.

## 2026-12-19 - M6.9: inter blocks round more small coefficients to zero

- P frames' inter blocks quantize their AC coefficients with a wider dead zone at coarse
  quantizers: from quantizer index 100 a level of 1 starts at 0.89 of the step, not at libvpx's
  0.67 (a rounding of 14/128 for 42/128), falling linearly to libvpx's at index 40. Blocks coded
  in 4x4 luma transforms (text and interface) and the blocks of superblocks whose source is
  unchanged, which refinement codes again with small corrections, keep libvpx's rounding. Key
  frames and intra blocks are unchanged, and so is the time.
- Bits are the BD-rate against before by PSNR-Y on three games and ten desktop clips at 1080p.
  At constant quantizers: games -5.2% (CIEDE2000 -10.8%, VMAF -3.1%), desktop clips +0.1%
  (CIEDE2000 -1.4%). At constant bitrates of 2 to 16 Mbps with a VBV of one frame: games -3.4%
  (Cb -9.7%, Cr -8.7%, CIEDE2000 -8.8%, VMAF -0.1%), desktop clips +0.3% (CIEDE2000 -0.7%, VMAF
  +0.5%).
- Tried first: roundings of 21 and 28 gained less. On every block, text and graphics took 1 to 5%
  more bits. With text and interface's chroma rounded down too, desktop chroma lost 5% at constant
  bitrates. Without the fall to libvpx's rounding, desktop content, which those bitrates code at
  the finest quantizer rate control allows, lost 1.5 to 2 dB of chroma. With refinement rounded
  down too, a still screen sharpened 0.4 to 0.6 dB more slowly. Letting blocks of 16x16 and larger
  take their largest transform where it priced lower gained nothing and cost up to 0.8 ms.
- A pan by fractions of a sample, whose stream rate control already sends under its bitrate, goes
  further under: 1.7 instead of 2.3 Mbps of 4.
- Tests: the CPU reference quantizes inter blocks alike, told which superblocks' sources are
  unchanged; a unit test pins the rounding, its fall and the blocks that keep libvpx's; new
  texture in a P frame may now come within 3 dB of the key frame at the same quantizer (was 1 dB).
  Of 13 kernel mutants the tests catch 12; the survivor prices the skip choice at libvpx's
  rounding, which changes decisions the reference takes from the GPU. The GPU tests pass on the
  RTX 5060 under CUDA and under Vulkan on the Radeon 780M and the Arc A380.

## 2026-12-18 - M6.9: presets P1 to P4 trade the search for speed

- The presets changed nothing until now. P1 to P3 now search vectors less deeply than P4, the
  default; P5 to P7 code as P4 does for now. All of them are settings of the same kernels.
- Times are a 1080p P frame's, from the picture in to the bitstream out, at the median of eight
  configurations, on an RTX 5060, a Radeon 780M and an Arc A380; bits are the BD-rate by PSNR-Y at
  constant quantizers on three games and ten desktop clips.
- P4 lets the blocks choose their vectors in six rounds instead of four: 0.6% fewer bits on games
  and 0.2% on desktop clips, for 0.04 to 0.16 ms.
- P3 leaves out the half-size refinement: 0.02, 0.11 and 0.32 ms faster on the three GPUs, for
  0.3% more bits on games and 0.7% on desktop clips.
- P2 also refines to half samples only: 0.17, 0.46 and 1.02 ms faster (0.93 to 0.96 times the
  time), for 0.8% more bits on games; a pan by fractions of a sample takes 4.2 times its bits.
  Without the windows beyond the search's reach it would save 0.05 to 0.21 ms more, and a window
  switch would take a quarter more bits.
- P1 searches whole samples within +-32 samples, without those windows: 0.60, 1.90 and 2.55 ms
  faster (0.80 to 0.84 times the time), for 20% more bits on games; a fast page scroll takes 3.1
  times its bits, a pan by fractions of a sample 8.5 times, a window switch 1.3 times.
- The search's reach is a parameter of its kernel, compiled for 16 and 8: divided by the reach at
  run time, the default search ran 1 to 2% slower on the 780M and the A380. With four rounds, P4
  codes the streams of before byte for byte (52 of 52: 13 clips at two quantizers, at 4 Mbps and
  with a frame encoded ahead), and as fast on all three GPUs.
- Tests: a search without the windows finds neither motion beyond its reach nor a pane's jump; the
  presets' searches find what lies in their reach at their precision, and nothing finer; each
  preset's stream decodes as coded with vectors as fine as its search, and P5 to P7 code P4's
  bytes. The GPU tests pass on the RTX 5060 under CUDA and under Vulkan on the Radeon 780M and the
  Arc A380, and the motion, inter and session tests run on the CPU with the compiled kernels.

## 2026-12-18 - M6.9: a stream past its bitrate at the coarsest quantizer keeps up

- At 1080p60 and 2 Mbps a fast game took more than its bitrate even at the coarsest quantizer.
  minecraft's P frames came to 1.17 times their share at q 255, so each waited longer for the link
  than the last: 0.9 s after five seconds, and more for as long as the motion lasted. libvpx does
  the same where it drops no frames (0.56 s there).
- Once a frame has taken the coarsest quantizer, a bit now weighs more in the next frame's
  decisions there the further the link is behind. Each sixteenth of a frame's share still to send
  past the VBV, less half a share, adds a quarter of libvpx's weight in the choice of vectors,
  modes and merges, and each past the eleventh a sixteenth of its weight in whether a block keeps
  its residual, up to six shares. Blocks merge and share their vectors first, then keep less of
  their residual, down to a fifth of their bits, and the delay settles where the frames match the
  bitrate.
- What the link still has to send is counted apart from the buffer's level, which forgives screen
  content its debt.
- A frame that takes the coarsest quantizer once, after one far over its target, is coded as
  before: made sparser, it left the next one more to code, and the sizes swung further.
- At 1080p60 with a one-frame VBV on an RTX 5060, each bitrate also 1.5% either side, delay from
  capture to the last bit on a link of the bitrate: minecraft at 2 Mbps waits 38 ms at the median
  instead of 438, and 54 ms instead of 880 at the 99th percentile, for 0.37 dB of PSNR-Y and 1
  VMAF point; its chroma gains 0.16 dB.
- The three games at 1 Mbps: 1,477 to 45 ms at the median for 0.94 dB and 4.4 VMAF points; at 0.5
  Mbps 4.7 s to 68 ms for 2.2 dB and 11 points. At 3 and 4 Mbps they stay within 0.01 dB, 9 of 18
  streams the same byte for byte.
- Coded as screen content, the games keep up from 1.5 Mbps: minecraft at 2 Mbps waits 48 ms instead
  of 910, for 1.1 dB. Below that it still falls behind, though it ends 0.6 s behind at 1 Mbps
  instead of 8.2 s.
- The ten desktop clips at 1 Mbps: 117 to 52 ms at the median and 356 to 285 at the 99th percentile
  for 0.16 dB, an animated desktop 553 to 28 ms for 0.9 dB; at 2 Mbps the 99th percentile 138 to
  116 ms for 0.08 dB; at 8 Mbps as before.
- Encoded a frame ahead, the games at 2 Mbps: 159 to 36 ms at the median for 0.18 dB; at 4 to 16
  Mbps and on the desktop clips within 0.06 dB on average. A stream whose weights changed only a
  frame or two, mostly the first after the key frame, then takes another path: 61 such streams
  moved by -1.8 to +0.6 dB and lost 0.03 to 0.06 dB on average.
- Streams at constant quantizers and with a one-second VBV are the same byte for byte (65 of 65),
  and a 1080p frame takes as long to encode as before on an RTX 5060 (4.07 against 4.03 ms at the
  median over nine paced streams).
- Tests: the weights at each distance behind, after a frame at the coarsest quantizer only; the
  link's queue; a closed loop past its bitrate that settles; a frame coded again keeps its weights
  (22 host and 9 kernel mutants, all caught). A session past its bitrate keeps up at q 255 under
  both content hints and decodes to its reconstruction. The GPU tests pass on the RTX 5060 under
  CUDA and under Vulkan on the Radeon 780M and the Arc A380, and the session and pick tests with
  the compiled kernels run on the CPU.

## 2026-12-17 - M6.9: a frame coded again no longer holds the quantizer

- After a P frame far over the VBV was coded again, the quantizer could stop where it was for
  seconds. A scrolling page at 2 to 4 Mbps did so in 22 of 63 streams of 5 s, in three of them for
  the last 3.7 s. It then took 8 to 32% of its bitrate while its picture stayed coarse. A video in a
  desktop did so for half a second in 5 of 21 streams at 2 Mbps. None of the 84 does now.
- What an index finer costs limits how much finer the frames after such a frame go. It came from the
  size of the attempt that failed and that of the last frame, which holds nothing of what was new in
  the picture, so it could come out higher than any target. And only a finer frame measured it
  again, which it then never let come.
- It now comes from two sizes of the same picture, the failed attempt's and that of the one that
  stood, and every frame that does not measure it halves it.
- The limit now also holds where a full buffer lowers the highest quantizer. That sent a game's next
  frame back to the quantizer that had just failed, for up to 28 frames in a row each coded twice,
  now 3 at most.
- In 260 streams of 13 clips at 2 to 16 Mbps with a one-frame VBV, 1,859 of 78,260 frames are coded
  again for 2,357 before, and 89 right after another one for 927. The scrolling page gains 0.7 and
  1.3 dB of PSNR-Y at 2 and 4 Mbps, where it spends 13 and 9% more, and codes 4 and 2 more of 301
  frames again at 3 and 4 Mbps. The ten desktop clips gain 0.15 and 0.18 dB on average at 2 and 4
  Mbps, and up to 0.04 above.
- starcraft coded 14 to 20% of its frames again at 2 to 8 Mbps and now codes 10 to 11%. It loses 0.3
  dB at 2 Mbps and 0.1 to 0.2 above for 2 to 6% fewer bits (BD-rate +1.0% by PSNR-Y, +0.3% by SSIM,
  +0.1% by VMAF), and its frames arrive 1 to 2 ms earlier at the median, from capture to the last
  bit on a link of the bitrate. The other two games stay within 0.03 dB.
- Streams at constant quantizers, with a one-second VBV or with a frame encoded ahead are the same
  byte for byte (78 of 78), and a 1080p frame takes as long as before on an RTX 5060.
- Tests: the sequence of frames that stopped the quantizer no longer does, and the limit is the one
  the rule gives after every kind of frame (24 mutants, all caught). The GPU tests pass on the
  RTX 5060 under CUDA and under Vulkan on the Radeon 780M and the Arc A380, and the inter and
  session tests with the compiled kernels run on the CPU.

## 2026-12-17 - M6.9: a large block without residual keeps its average colour

- Games lost colour at low bitrates that libvpx keeps. At 1080p60 and 2 to 8 Mbps minecraft's chroma
  planes came out 0.6 to 2.0 dB of PSNR under libvpx's at about the same luma, and at 2 Mbps its
  picture was nearly grey. Every comparison so far had measured luma alone, which hid it.
- P frames code their residuals in 4x4 and 8x8 transforms, which take fewer bits than larger ones.
  But in those a faint tint over a whole block stays under the quantizer, up to 13 levels of 255 at
  the coarsest, so it was never coded and went on from frame to frame.
- A block of 32x32 or 64x64 whose residual is not worth coding now has its average U and V
  corrected: a DC level for each in the block's largest transform, which at the coarsest quantizer
  sees a tint from 6.5 and 3.3 levels on. A level is coded where what it adds to every sample, a
  whole number, brings the average nearer. At fine quantizers most would add nothing, for 2 to 4%
  more bits on a scrolling page.
- At the same bitrates, with a one-frame VBV, Cb and Cr gain 2.6 and 3.0 dB on minecraft at 2 Mbps,
  1.0 and 1.4 at 4 and 0.5 and 0.7 at 8, on eurotruck 0.7 and 1.5, 0.2 and 0.6, and 0.1 and 0.4, on
  starcraft up to 0.3 and on ten desktop clips 0.3 on average. Luma moves by 0.1 dB at most on
  average at every bitrate. minecraft's chroma is now 1.5 dB over libvpx's at 2 Mbps and level with
  it at 4.
- At constant quantizers the streams of three games and six desktop clips grow by about 1% at most,
  but for 4% on starcraft at the coarsest, where a frame takes 1 KB. By BD-rate the games save 14%
  by Cb, 17% by Cr and 14% by CIEDE2000 and lose 0.3% by PSNR-Y, and the desktop clips save 2, 3 and
  6% and lose 0.1%.
- Slides at 4 Mbps trade luma for it: 0.2 dB for 1.3 and 1.6 of chroma, as both share the bits that
  refine a still picture.
- A 1080p frame takes as long as before on an RTX 5060, within 0.1 ms.
- Tests: the corrections of tinted pictures, textured and flat, at eight quantizers are those the
  rule gives, and their frames are what the CPU reference codes of them and decode to their
  reconstructions (37 mutants, two left, which nothing reaches). Six streams decode to the same
  pictures in libvpx, FFmpeg's decoder, NVIDIA's, and the Radeon 780M's and the Arc A380's over
  Direct3D 11. The GPU tests pass on the RTX 5060 under CUDA and under Vulkan on the Radeon 780M and
  the Arc A380, and the inter and session tests with the compiled kernels run on the CPU.

## 2026-12-16 - M7: a lost frame no longer takes a key frame

- `vp9e_invalidate_frames` (`Session::invalidate` in Rust) tells a session which frames its viewer
  does not have. The next frame then predicts from the newest older one that the viewer has and the
  session kept, where an application had to ask for a key frame until now. With none left, the next
  frame is a key frame.
- `vp9e_output.reference` (`FrameInfo::reference`) is the ticket of the frame a frame predicts from.
  Sent along, it tells a viewer that lost some frames which of the others it can decode.
- The session keeps every fourth frame, seven at a time and back to 48 frames ago or more, each in a
  reference slot of the decoder's and in a copy of its own. The copies take 46 MB at 1080p and 183
  MB at 4K, in every session, and each 0.03 ms of its frame's time on an RTX 5060 and 0.2 on a
  Radeon 780M and an Arc A380. Without a loss a stream stays the same but for the bits of its
  headers that name the slots (39 of 39).
- With a loss reported four frames later, live at 60 fps on the RTX 5060 with a one-frame VBV, means
  over ten desktop clips and over three games: the frame that recovers takes 0.8 and 1.1 VBVs at 8
  Mbps where a key frame takes 2.6 and 1.8, and 1.1 and 1.6 at 2 Mbps where one takes 6.0 and 2.5.
  Its PSNR-Y at 8 Mbps is 3.0 and 1.0 dB under that of a stream that lost nothing, a key frame's
  17.7 and 3.2.
- The viewer's picture, which stands still from the lost frame on, for 67 ms until the report, moves
  again after 83 and 95 ms at 8 Mbps where it took 122 and 109, and after 115 and 190 at 2 Mbps
  where it took 366 and 212. Of the 16 frames from the recovering one on, the latest has its last
  bit on a link of 8 Mbps 44 and 35 ms after its arrival, and 242 and 80 with a key frame.
- With the report half a second late, the desktop clips' recovery frames take 0.9 VBVs at 8 Mbps and
  come out 7.4 dB under, key frames 2.1 and 19.6. The games' take 1.2 for 3.9, but start 2.4 dB
  under for 1.7, over three losses.
- A recovery frame far over the VBV is coded again as any other P frame is: 18% of the desktop
  clips' and 67% of the games' at 8 Mbps.
- The session never goes back to a frame that came out over the cap on frame size, which the decoder
  does not have, nor to one still in flight, which may yet come out so.
- Tests: which frames are kept, and what the next one predicts from after each kind of report (33
  mutants, one left, which changes nothing). Sessions that lose frames, with frames in flight and
  replaced ones among them, decode to their reconstructions for a viewer that lost them and for one
  that did not (20 mutants, all caught). Ten streams with losses decode to the same pictures in
  libvpx, FFmpeg's decoder, NVIDIA's, and the Radeon 780M's and the Arc A380's over Direct3D 11. The
  GPU tests pass on the RTX 5060 under CUDA and under Vulkan on the Radeon 780M and the Arc A380,
  where the C program ran, and the sessions' with the compiled kernels run on the CPU.

## 2026-12-16 - M7: a running session changes its bitrate and frame rate

- `vp9e_reconfigure` (`Session::reconfigure` in Rust) changes a session's bitrate, frame rate or
  VBV between two frames, from any thread and without a key frame. Zero fields keep what the session
  has, and a VBV in frames keeps its frames at the new rates. An application whose link slowed down
  had to open another session until now, and to send its key frame over the slower link.
- After a drop from 8 to 2 Mbps with a one-frame VBV, live at 60 fps on an RTX 5060, the slowest of
  the next ten frames takes 21 ms from its arrival to its last bit on a link that slows down with
  it, the mean over ten desktop clips, and 27 ms over three games; with a new session it takes 150
  and 71. PSNR-Y starts 7.7 and 2.3 dB over that of a stream at 2 Mbps throughout, and a new
  session's 9.4 and 2.4 dB under it. From 8 to 5.6 Mbps, a congestion control's step, it takes 18
  and 29 ms against 49 and 26, from +2.5 and +0.5 dB against -15.6 and -5.2.
- What the buffer owes for the frames before stays owed at the new rates, as the link has still to
  send it. libvpx forgives it when the bitrate rises by more than half or falls under half: its rule
  made the slowest frames after the same drop 5 and 10 ms later, and coded five of the games' ten
  twice.
- A frame encoded before a drop and locked after it is held to the new VBV: one that comes out over
  one and a half of it is coded again.
- The settings a session already has change nothing, not a bit of its stream, so an application may
  make this call at every report of its congestion control.
- Told of a drop from 60 to 30 fps, games at 8 Mbps spend 85% of the bitrate where they spent 44%,
  at a mean quantizer index of 162 for 185.
- Tests: the buffer's level across a change, with a frame in flight, and the rates, VBV and factors
  it leaves; changes refused, repeated and made before the first frame; a closed loop through five
  changes (30 mutants, one left, which changes nothing). A session's stream through three changes
  decodes to its reconstruction, its frames within the new VBVs (2 mutants, both caught), and a C
  program makes the same calls. The GPU tests pass on the RTX 5060 under CUDA and under Vulkan on a
  Radeon 780M and an Arc A380, where the C program ran, and the new session test with the compiled
  kernels run on the CPU.

## 2026-12-15 - M6.9: a P frame far over the VBV is coded again

- With a one-frame VBV, about 3% of games' P frames and 1% of desktop clips', at 4 to 16 Mbps, came
  out at one and a half to six times the VBV: a camera jump, a window opening, the first frames of
  a pan. At 60 fps each VBV holds a link for 17 ms, and the frames after it wait. Locking such a
  frame now codes it again, coarser, until it is within one and a half VBVs or at the coarsest
  quantizer, from the same motion search and for the same displayed picture. An attempt takes about
  3 ms at 1080p on an RTX 5060 and 4 ms on an RX 9060 XT.
- The 99th percentile of the delay from a frame's arrival to its last bit on a link of its bitrate,
  live at 60 fps: games at 4, 8 and 16 Mbps 54 -> 35, 52 -> 30 and 45 -> 32 ms on the RTX 5060,
  and 56 -> 37, 54 -> 33 and 47 -> 34 on the RX 9060 XT; the latest frames 85 -> 36, 66 -> 33 and
  59 -> 35 ms. Desktop clips 85 -> 75, 40 -> 29 and 27 -> 27 ms, the latest frames 112 -> 99, 101
  -> 43 and 84 -> 48; at 2 Mbps 282 -> 237. About 4% of games' P frames are coded again and 1% of
  desktop clips', in 7 and 9 ms in all at the median on the two GPUs.
- The price is the quality those bits bought: clips with such frames lose up to 0.9 dB of their
  mean PSNR-Y, most of it on pans and scrolls of a second, at up to 13% fewer bits (BD-rate by
  PSNR-Y +1.2% on ten desktop clips and +1.9% on three games), and the others none. Streams with a
  one-second VBV are unchanged (26 of 26), as are those of an application that encodes the next
  frame before it locks this one, which then keeps its first attempt.
- The quantizer comes from the frame's own size. On 138 such frames, each coded at up to 25
  quantizers, the bits fell with the square of libvpx's bits per macroblock, or, where the frame
  before was coarser, along a straight line to its bits at its quantizer: coded a few indices finer
  than its reference, a picture also codes the error its reference kept. Priced by libvpx's model
  alone, more than half of them came out at under half their target, and a game lost 3 dB.
- The frames after one that was coded again may go only as many indices finer as their targets pay
  for, at what an index cost there, measured again by each finer frame. Without that, one in six
  of games' P frames at 4 Mbps was coded again.
- `VP9E_FRAME_CODED_AGAIN` (`FrameInfo::coded_again`) marks such a frame, and its stages' times
  are its attempts' together. `vp9e_lock_output`'s timeout covers the attempts, and a lock after a
  Direct3D 11 session's completion event waits for them past it.
- Tests: when a frame is coded again, where its quantizer lands under each rule, and what it
  leaves the frames after it (32 mutants, two left, which pick the same quantizers); a session's
  frame coded again decodes to its reconstruction, with and without a later frame, as do the frames
  after it. The GPU tests pass on the RTX 5060 under CUDA and Vulkan, under Vulkan on the RX 9060
  XT, the Radeon iGPU, a Radeon 780M and an Arc A380, and the sessions' with the compiled kernels
  run on the CPU.

## 2026-12-15 - M6.9: a Vulkan batch waits for the one before it

- In a Vulkan batch, every operation but the first waited behind a memory barrier for the ones
  before it. Nothing in Vulkan's rules kept the first from starting before the previous batch's
  last operations had finished, though the runtime's interface promises that it sees their results.
  It now waits like the others. In a session the two touch different memory, so no frame is known
  to have come out wrong, and on a Radeon 780M and an Arc A380 the drivers kept batches apart on
  their own. The frames of two clips take the same time there, within 1%.
- A new test queues an upload, a kernel and a copy of the kernel's last words behind a busy batch,
  each a batch of its own, and waits for nothing in between. The GPU tests pass under Vulkan on
  the RTX 5060, the RX 9060 XT, the Radeon iGPU, the 780M and the A380.

## 2026-12-15 - M6.9: no GPU thread codes a tile on its own any more

- A frame with more bool symbols than the entropy coder had room for, three a luma sample, was
  coded by one GPU thread a tile, in one dispatch: 0.14 s for a 620 KB key frame of a 1080p desktop
  on a Radeon 780M, 0.34 s on an Arc A380, and 2.3 s for a tile of 1.4 MB on an RTX 5060, past the
  two seconds after which Windows resets a GPU. The desktop waits meanwhile. That path is gone,
  and its kernel: the entropy stage of such key frames takes 11 and 8 ms on the first two, and no
  thread works longer than 0.3 million instructions on one, where one worked 58 million.
- The room is now 4.5 symbols a luma sample, and 2^20 at least, in no more memory: at 1080p, 54 MB
  of GPU memory a frame in flight where it was 56, and 8 MB of host memory where it was 16. The
  coder's digits take a sixth of the symbols where they took half, and a tile's slot twice its
  share of the raw picture where it took four times.
- A frame past the room is not coded but replaced, as one over the size cap is
  (`VP9E_FRAME_REPLACED`): a P frame by the frame before, a key frame by a grey one. The rate
  control learns its size, estimated from its symbols, and the next frames take coarser quantizers
  until one fits. And the quantizers keep every frame's predicted size within half of what the
  room holds, 466 KB at 1080p, where half of the cap allowed 1.17 MB.
- At quantizer 40, key frames of four of eight 1080p clips took the old path, and now code in 2.6
  to 7.6% fewer bytes, with probabilities of their own; none of the eight clips' is past the room.
  A first key frame asked for finer than quantizer 40 comes out at 40 (from 10, it came out at
  12), and later ones of a dense picture at about 100; refinement goes on from there. A picture
  that is all noise starts grey, and takes a few frames to come through.
- Frames that fit before code the same bytes (the first three frames of eleven 1080p streams), in
  the same time, within 1% on the Radeon 780M and the Arc A380.
- `vp9e-cli oracle` codes frames of a megapixel and more in fewer than four tiles too, which it
  had kept from the GPU. `Readback::updates` is gone: every coded frame has its own probabilities.
- Tests: the random frames of the entropy tests coded with room, and with none for their symbols
  or their bytes, not coded then and their sizes estimated within a factor of two; a session's
  noise past the room, replaced until it fits. The GPU tests pass on an RTX 5060 under CUDA and
  on a Radeon 780M and an Arc A380 under Vulkan, as do 88 random streams of the oracle on each of
  the last two, and with the compiled kernels run on the CPU, which found no access out of bounds.

## 2026-12-15 - M6.9: games and video keep their bitrate at a one-frame VBV

- With the default content hint, games' and video's, and a one-frame VBV, sessions sent up to
  twice the bitrate asked of them: a game at 4 Mbps took 7.9, and its frames reached a link of
  4 Mbps over a second late. A buffer above its optimal level lowers the highest quantizer a
  frame may take, by up to a third, as libvpx's does, and a one-frame buffer is full after any
  small frame: the next frame was held at quantizer 170 and came out at five to nine times the
  VBV, whatever the rate model said. And the buffer's debt stopped at one VBV, as libvpx's does
  for screen content alone, so two small frames paid back a frame of five and the next full
  buffer did it again. Screen content, whose highest quantizer drops by an eighth at most, kept
  its bitrate, and the rate control had been measured on games coded as screen content.
- Games' and video's debt is now paid back in full, up to a second's bits; libvpx pays it back
  without a bound. And a full buffer lowers their highest quantizer no further than the finest at
  which the model puts a frame at the recent quantizers' bits and the buffer's spare ones: a few
  steps for a one-frame VBV, as far as libvpx's third for a second's. Screen content codes the
  same streams (13 clips at 4 Mbps), and so do games with a one-second VBV.
- A game at 4 Mbps with a one-frame VBV, its bitrate and the 99th percentile of its frames' delay
  on a link of that rate: eurotruck 7.9 -> 3.8 Mbps and 2138 -> 23 ms (libvpx realtime 4.1 Mbps
  and 150 ms), minecraft 6.0 -> 3.8 and 1045 -> 30 (4.1 and 144), starcraft 4.3 -> 3.2 and 219 ->
  64 (3.9 and 123). Against libvpx at 2 to 16 Mbps (BD-rate, PSNR-Y, the bitrates sent):
  minecraft -3.5%, eurotruck +8.8%, starcraft +35.4%, where the streams over their bitrate gave
  +4.2%, +3.9% and +26.0%; libvpx lets frames of up to 16 VBVs through, these at most 4.8.
- Desktop clips coded with the default hint, as by an application that sets none: pans and scrolls
  at 4 Mbps come to 2.8 to 3.5 Mbps where they took 5.8 to 8.2, their frames at most 97 ms late
  (99th percentile) where they came up to 1091 ms late.
- After content that cannot fit its bitrate, the queue empties faster than libvpx's and the
  picture is coarser meanwhile: a queue of 330 ms is down to 50 after 40 frames, where libvpx's
  was after 80 to 90, at up to 3 dB below libvpx.
- New tests: a full one-frame buffer lowers a game's highest quantizer by what it holds to spare,
  a one-second one and screen content's as libvpx's; a game pays back a frame of five shares in
  full, screen content up to its VBV, and a game's debt stops at a second's bits. The rate
  control's tests pass, the session tests on the RTX 5060 under CUDA, and the Vulkan tests on a
  Radeon 780M and an Arc A380; FFmpeg's libvpx-vp9 and vp9 decoders give the encoder's
  reconstruction of every frame of the games.

## 2026-12-14 - M6.9: a scene change takes the finest quantizer at which a bound on its size fits

- Screen content under a bitrate coded a frame in which scene detection found a change at the
  configured worst quantizer, as libvpx codes one. A new kernel now measures such a frame before
  it is coded: each 8x8 block of the three planes takes the cheaper of two Hadamard transforms,
  of its source without the DC coefficient or of its difference from the last frame, and the
  magnitudes of its coefficients go into a histogram of 52 bins, four an octave. The quantizer
  pick weighs the histogram by each quantizer's weights, a bound on the frame's size there, and
  takes the finest quantizer whose bound fits the frame's target, else the worst as before; the
  rate control resets at that quantizer.
- The weights come from an offline study of 27 changes, new content after unrelated content: per
  coefficient, log2(1 + 2|c| / step), times a factor per quantizer at the top of the typical
  changes' spread. The bound held for all 27, and typical changes come in at 70 to 100% of it.
- On the slides at 16 Mbps with a one-frame VBV, four of the six changes are coded finer, at 0.71
  to 0.93 times the VBV, and show 30.8 to 43.8 dB PSNR-Y in their first frame where the worst
  quantizer gave 21.4 to 29.0. With a one-second VBV at 8 and 16 Mbps, first frames show 25.1 to
  44.8 dB where they showed 21.6 to 29.2. The stream's mean PSNR-Y rises by up to 0.43 dB at up
  to 2.6% fewer bits (16 Mbps, one-second VBV).
- Where the worst quantizer already fills the VBV, at 2 and 4 Mbps, nothing changes. Near the
  worst quantizer the bound runs to about twice the frame's size, so a change that the worst
  quantizer codes at half the VBV or more stays there: the single slide's, up to 24 Mbps.
- Every change coded finer came out within a one-frame VBV, at 0.62 to 0.93 of it (6 to 32
  Mbps). P frames after the changes over the VBV: 53 -> 56 in all, their excess 2.89 -> 2.71
  VBVs, the largest 1.22 times either way.
- GPU time: the kernel runs on each P frame of screen content under a bitrate and returns at once
  unless the frame is a change, 0.006 ms on the RTX 5060 (CUDA) and 0.009 ms on the RX 9060 XT
  (Vulkan). On a change it takes 0.07 and 0.09 ms, and the finer quantizer codes more bits (0.3
  to 0.9 ms more). Each workgroup adds its histogram into the frame's with atomics: the pick
  summing every superblock's, a bin a thread, cost a change 0.18 ms on the RX 9060 XT.
- Every other clip codes the same streams (13 clips at 4 Mbps). The slides at 8 and 16 Mbps code
  alike on CUDA and on Vulkan on the RTX 5060, the RX 9060 XT and the Radeon iGPU, and FFmpeg's
  libvpx-vp9 and vp9 decoders give the encoder's reconstruction of every frame.
- New tests: the GPU's histogram against the host's on random pictures and sizes; the pick with
  the target at the bound of a random quantizer or a bit under, the histogram zeroed after; a
  session's slide change coded finer than the worst quantizer, within its one-frame VBV. The GPU
  tests pass on the RTX 5060 under CUDA and Vulkan, the RX 9060 XT and the Radeon iGPU, and on a
  Radeon 780M and an Arc A380.

## 2026-12-14 - M6.9: the refinement factor learns only from refinements priced near their target

- The rate control's refinement factor, which scales the price of refining unchanged
  superblocks, now learns only from P frames whose refinement it priced at half the frame's
  target or more. A smaller refinement, the last steps of one, coded what was left, not what its
  budget allowed.
- Those small refinements came in at half to three quarters of their price, and each cut the
  factor by up to a fifth. Once the factor was low, the residual model priced much of the next
  refinement of a whole screen, which kept the factor from learning (it learns only where the
  history part of a price is at least the model's), and those frames came out a fifth to a third
  over their price.
- On the slides and the single slide at 6 to 32 Mbps with a one-frame VBV, P frames after a scene
  change over the VBV: 63 -> 53 in all, their excess 4.56 -> 2.89 VBVs, the largest 1.47 -> 1.22
  times the VBV. On the other 11 clips at 2 to 16 Mbps most streams are unchanged (P frames over
  the VBV 740 -> 736 in all).
- The slides' mean PSNR-Y stays within 0.07 dB at 2 to 16 Mbps, except with a one-second VBV at
  4 Mbps, where refinement after a change takes longer: -0.30 dB, the single slide -0.10 dB.
- New test: a refinement priced under half its frame's target leaves the factor, and one priced
  at half of it corrects it. The tests whose refinements teach the factor now price them at half
  their target or more. The rate control's tests pass, and the session tests on the RTX 5060
  under CUDA and Vulkan, the RX 9060 XT and the Radeon iGPU.

## 2026-12-14 - M6.9: the motion search finds panes that jump in a single frame

- A new kernel gives each superblock whose source changed its jump: of the moves straight up,
  down, left or right by 52 to 256 samples, the one that predicts it best at a quarter of the
  size, where it leaves less than half the error of every straight move of up to 48 samples, not
  moving among them, which the search reaches around zero. The superblock's blocks then also
  search 16 samples each way around the jump, as around their vectors in the previous frame.
- A code pane that a debugger moves 96 to 130 samples in one frame was out of the search's
  reach, and its blocks were coded anew. A debugger session now takes 18.9% fewer bits at equal
  quality (BD-rate, PSNR-Y of P frames at constant q 148 to 236), most of it in the four frames
  where the pane jumps; minecraft 0.7% fewer, the slides 0.6% fewer, wikipedia 0.4% more, the
  other 9 clips within 0.3%.
- A jump that had only to beat not moving took pans and scrolls, which the search follows near
  zero, to far matches that cost more bits than they saved (a pan +1.4%, wikipedia +0.8%); a
  pane's jump leaves far less than half the error of the near moves, and the half keeps it.
- The kernel runs a thread per move, 256 to a superblock. Its first version read LAST's column
  strip with every thread of a warp on two shared-memory banks and cost up to 0.26 ms a P frame;
  with the strip's rows padded, the search stage takes 0.02 to 0.05 ms more on the RTX 5060
  (CUDA) and 0.03 to 0.06 ms more on the RX 9060 XT (Vulkan).
- Every runtime codes the same streams (13 clips at q 148 on CUDA and on Vulkan on the RTX 5060,
  the RX 9060 XT and the Radeon iGPU), and FFmpeg's libvpx-vp9 and vp9 decoders give the
  encoder's reconstruction of every frame (q 148, and 4 Mbps screen content).
- New test: a pane that jumps 100 samples is found in that frame, with no previous frame. The
  previous frame's test now moves diagonally, which no straight jump reaches. The GPU tests pass
  on the RTX 5060 under CUDA and Vulkan, the RX 9060 XT and the Radeon iGPU, and on a Radeon 780M
  and an Arc A380.

## 2026-12-14 - M6.9: the motion search also looks where each block moved in the last frame

- Where a block's vector in the previous frame lies beyond the reach of the search around zero
  (64 samples each way), the quarter-size stage also searches 16 samples each way around that
  vector, and the better of the two goes on to the half- and full-size refinements.
- Sustained fast motion goes on near where it was. Minecraft, whose camera turns move it 30 to
  52 samples a frame and nearer things further, takes 1.2% fewer bits at equal quality (BD-rate,
  PSNR-Y of P frames at constant q 148 to 236), wikipedia 0.3% fewer; the other 11 clips move by
  0.2% or less.
- A debugger session, which a search window of 128 samples each way had coded in 21.7% fewer
  bits, gains nothing: its far motion is a code pane jumping 96 to 130 samples in single frames,
  and text matched far away, which the previous frame does not predict.
- GPU time of P frames is unchanged within run-to-run noise on the RTX 5060 (CUDA) and the RX
  9060 XT (Vulkan): the search stage moves by 0.004 ms or less on a pan, a scroll, a wikipedia
  page, a desktop at q 100 and 40, and a game.
- Every runtime codes the same streams (13 clips at q 148 on CUDA and on Vulkan on the RTX 5060,
  the RX 9060 XT and the Radeon iGPU), and FFmpeg's libvpx-vp9 and vp9 decoders give the
  encoder's reconstruction of every frame (q 148, and 4 Mbps screen content).
- New tests: a picture moved 100 samples is found where the previous frame's blocks moved near
  it, and never without them; every runtime finds the same vectors beside previous-frame blocks
  moved anywhere within 200 samples. The GPU tests pass on the RTX 5060 under CUDA and Vulkan,
  the RX 9060 XT and the Radeon iGPU, and on a Radeon 780M and an Arc A380.

## 2026-12-14 - M6.9: screen-like blocks keep the motion search's whole vectors

- The motion search stops at the whole-sample vector for a 16x16 block whose source is
  screen-like by the colour count that already picks 4x4 transforms: most of its 8x8 cells hold
  at most 8 distinct luma values. Other blocks refine to quarter and eighth samples as before.
- The count takes text, interface and flat areas, and in games pixel-art textures and sky: 58 to
  97% of the blocks of the desktop clips, 27 to 72% of minecraft's, 28% of starcraft's and 3 to 5%
  of eurotruck's.
- Bits at equal quality (BD-rate, PSNR-Y of P frames at constant q 148 to 236) against the build
  before: -0.2 to -1.5% on 11 of the 13 clips, games included (minecraft -0.6%, starcraft -0.5%),
  eurotruck 0.0%, and +0.8% on a synthetic pan by fractions of a sample through VP9's own filter.
  Whole-sample vectors for every block had cost games 8 to 24%.
- GPU time of P frames against the build before, p50 / p99: RTX 5060 (CUDA) a pan at 10 Mbps
  -0.38 / -0.47 ms, minecraft -0.21 / -0.47, a desktop at q 100 and 40 -0.20 / -0.23 and
  -0.19 / -0.22, a scroll -0.19 / -0.32, a wikipedia page -0.11 / -0.13; RX 9060 XT (Vulkan)
  -0.36 / -0.66, -0.20 / -0.59, -0.12 / -0.27 and -0.13 / -0.26, -0.15 / -0.40, -0.12 / -0.17.
  On eurotruck, where few blocks qualify, the count costs about 0.01 ms.
- Every runtime codes the same streams (13 clips at q 148 on CUDA and on Vulkan on the RTX 5060,
  the RX 9060 XT and the Radeon iGPU), and FFmpeg's libvpx-vp9 and vp9 decoders give the
  encoder's reconstruction of every frame (q 148, and 4 Mbps screen content).
- A new test moves text-like luma by a fraction of a sample: every block keeps a whole vector,
  within a sample of the motion. The GPU tests pass on the RTX 5060 under CUDA and Vulkan, the RX
  9060 XT and the Radeon iGPU, and on a Radeon 780M and an Arc A380.

## 2026-12-14 - M6.9: the motion search keeps whole vectors that predict exactly

- Measured first, as speed against quality for the presets to come: coding P frames with
  whole-sample vectors takes 0.3 to 0.8 ms less GPU time a frame and costs nothing on text and
  desktop content, but 8 to 24% more bits on games and many times that on a fractional pan. About
  half of that time is the motion search's half- and quarter-sample rings.
- A ring moves a block's vector only to a lower sum of absolute differences, so a block that its
  whole-sample vector predicts exactly, a sum of 0, never moves. Such blocks now skip the rings;
  scrolled and dragged screen content predicts exactly in many of its blocks.
- Every stream is byte for byte what it was: 13 clips at constant q 148 and 236 and at 4 Mbps on
  CUDA, and at q 148 on Vulkan on the RTX 5060, the RX 9060 XT and the Radeon iGPU.
- GPU time of P frames against the build before, p50 / p99: RTX 5060 (CUDA) a pan at 10 Mbps
  -0.11 / -0.13 ms, a scroll -0.08 / -0.12, a wikipedia page -0.05 / -0.14, a desktop at q 100
  and 40 -0.08 / 0.00 and -0.04 / -0.03, a game 0; RX 9060 XT (Vulkan) -0.13 / -0.11,
  -0.07 / -0.09, -0.06 / -0.03, -0.02 / -0.01 and -0.03 / -0.03, a game 0.

## 2026-12-13 - M6.8: a guide to GPU priority beside games

- Measured beside a real game: Unigine Superposition 1.1 (Direct3D 11, 1080p, Medium) on a second
  display of the GPU under test, its game mode beside each latency capture and its benchmark
  (about 175 s of scenes) for its frame rate, the encoder capturing throughout.
- RTX 5060, acquired to bitstream p50 / p99 and the game's benchmark average (minimum): class
  normal 17.5 to 18.5 / 27.2 to 29.5 ms, the game 147 to 148 (116 to 118) FPS; REALTIME CUDA
  3.7 / 5.8 to 5.9 ms and Vulkan 3.6 to 3.7 / 6.0 to 6.4 ms, the game 136 (82) and 140 (103); the
  game alone 179 (145). As beside the stand-in, REALTIME keeps a session near its idle latency, at
  6 to 8% of the game's frame rate against the normal class.
- RX 9060 XT, the game holding it 100% busy: the HIGH queue 5.0 to 5.5 / 7.9 to 12.3 ms, the game
  136 (102) FPS; a REALTIME queue, as before 2026-12-12, 6.4 to 7.5 / 9.6 to 14.0 ms and 148 (98);
  the game alone 157 (105). The capture's own Direct3D 11 copy took 2.2 to 2.4 ms of the median;
  from its completion the encoder took 3.1 to 3.3 / 4.3 to 6.6 ms.
- `docs/gpu-priority.md` says what vp9e does by default on each runtime, how an application raises
  the process's class and what it gets back, these measurements and the stand-in's, the capture
  copy on AMD, and which setting suits which situation.

## 2026-12-12 - M6.8: an opt-in helper raises the process's GPU scheduling class

- Measured first: beside a game stand-in holding the RTX 5060 at full load, a session's latency
  rose to 11 to 15 ms at the median; with the process's GPU scheduling class at REALTIME it stayed
  near its idle latency (CUDA p50 3.4 to 3.6 ms, p99 4.6 to 4.8; Vulkan 3.7 to 3.9 / 5.8 to 6.3),
  the stand-in losing up to 13% of its frames. At HIGH nothing changed, and on the RX 9060 XT no
  class changed anything.
- The library never changes the class on its own: the application asks for it, through
  `vp9e::priority::set_process_gpu_priority` or `vp9e_set_process_gpu_priority`, which return the
  class the process has afterwards, the one asked for unless the kernel refused it.
  `GpuPriority::RECOMMENDED` and `VP9E_GPU_PRIORITY_DEFAULT` ask for REALTIME on every GPU,
  NVIDIA's with hardware scheduling on included. `vp9e-cli encode` and `capture` take
  `--gpu-priority realtime|high|normal`, set before any device opens, and print the class they got.
- With `--gpu-priority realtime` beside the stand-in on the RTX 5060 (7.7 ms passes), acquired to
  bitstream p50 / p99: CUDA 14.44 / 23.48 -> 3.57 / 4.60 ms, Vulkan 10.71 / 17.48 -> 3.84 / 5.91
  ms; the stand-in 101 to 102 -> 91 to 98 fps. The class set by the process itself did what the
  class set from outside it did.
- The Rust API sets and reads back HIGH and NORMAL; the C entry point is checked from Rust and from
  a C program, which also has a null pointer and an unknown class refused; the header compiles as
  C and C++. The tests pass here and on a Windows 10 machine, where the CLI got REALTIME and HIGH
  as asked.

## 2026-12-12 - M6.8: the Vulkan queue asks for HIGH priority, never REALTIME

- Measured first, beside a game: a contention bench captures and encodes one virtual 1080p
  display, as the live latency runs do, while a game stand-in renders on a second display of the
  same GPU (a full-screen pass in 200 draws, a flush every 20, uncapped; about 4.8 or 7.7 ms of GPU
  time a frame alone). Beside it the encoder missed its latency target on both GPUs: acquired to
  bitstream p50 10 to 15 ms against 3 to 4 idle.
- The RX 9060 XT's driver lists REALTIME for the compute queue and grants it to an ordinary
  process, and the encoder took the highest level listed. Beside the stand-in a REALTIME queue ran
  the encoder's work at 2 to 2.5 times its idle GPU time, a MEDIUM one slower still, and a HIGH one
  at or below its idle time. The queue now asks for HIGH where the family lists it, then the
  default, and never for REALTIME. On the RTX 5060 the queue is granted HIGH or REALTIME only when
  the process's GPU scheduling class is raised to match, and under the REALTIME class a HIGH queue
  did as well as a realtime one.
- Beside the stand-in on the RX 9060 XT, before -> after, p50 / p99 ms (two rounds):

  | Stand-in pass | Acquired to bitstream | Presented to bitstream | Encoder GPU time p50 | Stand-in |
  |---|---|---|---|---|
  | ~4.8 ms | 9.19 / 12.05 -> 5.41 / 7.77 | 11.05 / 17.73 -> 5.75 / 8.05 | 7.05 -> 2.96 | 189 -> 154 fps |
  | ~7.7 ms | 10.65 / 15.11 -> 6.79 / 8.71 | 14.09 / 22.44 -> 6.87 / 8.80 | 8.64 -> 2.99 | 120 -> 96 fps |

  The stand-in gives up about a fifth of its frames; idle, nothing changes. The median beside the
  stand-in still misses 4 ms: 2.5 to 3.8 ms a frame wait beyond the encoder's own GPU work.
- On the RTX 5060 the process's GPU scheduling class decides it: at REALTIME, which the encoder
  does not set (the host application's choice), the target held beside the stand-in (CUDA p50 3.4
  to 3.6 ms, p99 4.6 to 4.8; Vulkan 3.7 to 3.9 / 5.8 to 6.3); at HIGH nothing changed.
- The streams are byte for byte the previous build's on the RTX 5060 under CUDA and Vulkan, the RX
  9060 XT and the Radeon iGPU; the GPU tests pass there, on a Radeon 780M and on an Arc A380, which
  now also get a HIGH queue (untimed beside a load); the Khronos validation layer reports nothing.

## 2026-12-12 - M6.7: CHOOSE and the inter passes' vector search read ahead

- Measured first: live, CHOOSE's four rounds took 0.118 ms of a P frame on the RX 9060 XT against
  0.061 to 0.072 on the RTX 5060. Each block's thread costed its seven candidate vectors in turn,
  waiting on each candidate's vector, sum and rate-table entries before reading the next one's,
  and the search for the block's nearest and near vectors read its eight neighbouring positions
  one after another: up to about 250 waits a block on the RX 9060 XT.
- CHOOSE now reads every candidate's vector and sum, and what their costs share, before costing
  any, and costs them unrolled, at most 79 waits a block; a candidate the block lacks reads a
  vector from inside the frame and is not taken. The vector search of CHOOSE, SETTLE and RELABEL
  reads its eight positions' cells and vectors before weighing any; a position outside the frame
  or the tile reads the block's own cell and counts nothing. The mode info coder's search reads as
  before: it walks groupshared copies on one thread, which AMD's Vulkan compiler runs on scalar
  registers, a wait per read whatever the order, and reading ahead there made the two mode passes
  up to 1.21 times as long under NVIDIA's Vulkan driver.
- CHOOSE takes 0.70 to 0.76 times as long on the RX 9060 XT, 0.75 to 0.79 on the RTX 5060 under
  CUDA, 0.77 to 0.84 under Vulkan and 0.91 to 0.99 on the Radeon iGPU; RELABEL 0.88 to 0.92, 0.71
  to 0.75, 0.75 to 0.82 and 0.84 to 0.93. The streams are byte for byte the previous build's on
  the RTX 5060 under CUDA and Vulkan, the RX 9060 XT and the Radeon iGPU; the GPU tests pass there,
  on a Radeon 780M and on an Arc A380; the Khronos validation layer reports nothing. GPU time per P
  frame against the previous build, p50 / p99 ms, timing builds with stamps between the passes (two
  rounds, the iGPU one); the RTX 5060's Vulkan figure for the desktop at q 100 moved between
  rounds, no pass taking longer:

  | Clip | RX 9060 XT | RTX 5060, CUDA | RTX 5060, Vulkan | Radeon iGPU |
  |---|---|---|---|---|
  | Desktop animation, q 100 | 4.15 / 7.59 -> 4.09 / 7.55 | 2.99 / 5.70 -> 2.93 / 5.71 | 3.12 / 6.36 -> 3.19 / 6.39 | 31.9 / 71.5 -> 32.1 / 71.0 |
  | Desktop animation, q 40 | 4.32 / 8.80 -> 4.27 / 8.74 | 3.14 / 6.81 -> 3.12 / 6.86 | 3.30 / 7.06 -> 3.20 / 7.04 | 34.2 / 88.1 -> 34.4 / 88.3 |
  | Scrolling, q 100 | 3.75 / 4.79 -> 3.70 / 4.76 | 2.90 / 3.69 -> 2.88 / 3.67 | 2.82 / 3.73 -> 2.80 / 3.71 | 37.7 / 55.3 -> 37.8 / 55.1 |
  | Minecraft, q 100 | 7.28 / 9.45 -> 7.25 / 9.39 | 5.35 / 7.14 -> 5.33 / 7.13 | 5.60 / 8.05 -> 5.57 / 7.87 | 106.9 / 122.2 -> 106.6 / 120.5 |
  | Wikipedia, q 100 | 4.21 / 4.94 -> 4.18 / 4.90 | 3.12 / 4.01 -> 3.00 / 3.63 | 3.06 / 4.13 -> 3.05 / 3.82 | 31.2 / 38.7 -> 30.9 / 37.3 |
  | Pan, 10 Mbps | 4.99 / 6.15 -> 4.94 / 6.12 | 3.83 / 4.90 -> 3.79 / 4.81 | 3.91 / 5.17 -> 3.88 / 5.20 | 51.3 / 61.5 -> 51.2 / 61.5 |

## 2026-12-12 - M6.7: change detection loads each row's words before comparing them

- Measured first: live, change detection took 0.20 ms of a P frame on the RX 9060 XT against 0.12
  on the RTX 5060. Each thread compares one row of a superblock, a word of four samples from each
  frame at a time; the compiler had unrolled the row, but the RX 9060 XT still waited after every
  pair of loads, 32 round trips a thread. The squared errors of unchanged superblocks, summed the
  same way, did too.
- Each thread now loads its row's words first and compares them after; the frame's right edge is
  a mask rather than an early exit, and a word past it loads the row's first word again, so no
  load leaves the visible row.
- Change detection takes 0.70 to 0.77 times as long on the RX 9060 XT, 0.60 to 0.71 on the RTX
  5060 under CUDA, 0.55 to 0.64 under Vulkan and 0.50 to 0.68 on the Radeon iGPU. The streams are
  byte for byte the previous build's on the RTX 5060 under CUDA and Vulkan, the RX 9060 XT and the
  Radeon iGPU; the GPU tests pass there, on a Radeon 780M and on an Arc A380; the Khronos
  validation layer reports nothing. GPU time per P frame against the previous build, p50 / p99 ms,
  timing builds with stamps between the passes (two rounds, the iGPU one):

  | Clip | RX 9060 XT | RTX 5060, CUDA | RTX 5060, Vulkan | Radeon iGPU |
  |---|---|---|---|---|
  | Desktop animation, q 100 | 4.17 / 7.62 -> 4.15 / 7.60 | 2.99 / 5.74 -> 2.96 / 5.72 | 3.22 / 6.44 -> 3.10 / 6.38 | 32.5 / 71.9 -> 32.2 / 71.4 |
  | Desktop animation, q 40 | 4.34 / 8.81 -> 4.31 / 8.80 | 3.10 / 6.48 -> 3.07 / 6.43 | 3.27 / 7.05 -> 3.24 / 7.01 | 34.9 / 88.7 -> 34.3 / 88.0 |
  | Scrolling, q 100 | 3.78 / 4.79 -> 3.74 / 4.79 | 2.92 / 3.72 -> 2.90 / 3.73 | 2.84 / 3.77 -> 2.81 / 3.72 | 38.2 / 55.8 -> 37.7 / 55.4 |
  | Minecraft, q 100 | 7.31 / 9.45 -> 7.29 / 9.41 | 5.37 / 7.19 -> 5.36 / 7.18 | 5.64 / 7.92 -> 5.62 / 7.91 | 107.4 / 122.0 -> 107.2 / 121.3 |
  | Wikipedia, q 100 | 4.24 / 4.95 -> 4.18 / 4.96 | 3.03 / 3.66 -> 3.03 / 3.68 | 3.10 / 3.91 -> 3.06 / 3.93 | 32.0 / 37.5 -> 31.2 / 37.1 |
  | Pan, 10 Mbps | 5.02 / 6.25 -> 4.98 / 6.14 | 3.93 / 4.86 -> 3.84 / 4.80 | 3.95 / 5.18 -> 3.91 / 5.15 | 51.7 / 61.7 -> 51.0 / 61.7 |

## 2026-12-12 - M6.7: PARTITION and CANDIDATES load whole-sample SADs' samples in batches

- Measured first: live, PARTITION took 0.205 ms of a P frame on the RX 9060 XT against 0.087 to
  0.105 on the RTX 5060, though it prices whole-sample vectors and filters nothing. Its sums walked
  each thread's column of a 32x32 block a row at a time, each row's source and LAST samples loaded
  from global memory and summed before the next row's loads, and the RX 9060 XT waited on nearly
  every load. The whole-sample path of the SAD that CANDIDATES and PARTITION's 64x64 merges use
  looped alike.
- PARTITION's sums now load sixteen rows at a time before summing them, and the whole-sample SAD
  eight samples a thread at a time; block sides are powers of two, so no sample's position takes a
  division. Loading only the samples that exist rather than the last one again, or batching the
  SAD for large blocks only, measured worse.
- PARTITION takes 0.78 to 0.80 times as long on the RX 9060 XT, 0.78 to 0.92 on the Radeon iGPU,
  0.93 to 1.02 on the RTX 5060 under CUDA and 0.89 to 0.92 under Vulkan; CANDIDATES 0.93 to 1.00,
  0.73 to 0.95, 1.09 to 1.13 and 1.02 to 1.05. The streams are byte for byte the previous build's
  on the RTX 5060 under CUDA and Vulkan, the RX 9060 XT and the Radeon iGPU; the GPU tests pass
  there, on a Radeon 780M and on an Arc A380; the Khronos validation layer reports nothing. GPU
  time per P frame against the previous build, p50 / p99 ms, timing builds with stamps between the
  passes (two rounds, the iGPU one):

  | Clip | RX 9060 XT | RTX 5060, CUDA | RTX 5060, Vulkan | Radeon iGPU |
  |---|---|---|---|---|
  | Desktop animation, q 100 | 4.23 / 7.67 -> 4.16 / 7.65 | 2.95 / 5.65 -> 2.99 / 5.73 | 3.13 / 6.37 -> 3.15 / 6.48 | 33.4 / 72.7 -> 32.4 / 71.6 |
  | Desktop animation, q 40 | 4.41 / 8.88 -> 4.34 / 8.81 | 3.07 / 6.39 -> 3.10 / 6.47 | 3.26 / 7.04 -> 3.25 / 7.06 | 35.3 / 90.6 -> 34.8 / 88.3 |
  | Scrolling, q 100 | 3.84 / 4.85 -> 3.78 / 4.78 | 2.90 / 3.68 -> 2.92 / 3.72 | 2.83 / 3.76 -> 2.84 / 3.79 | 39.2 / 57.0 -> 38.0 / 55.7 |
  | Minecraft, q 100 | 7.35 / 9.52 -> 7.31 / 9.45 | 5.32 / 7.26 -> 5.36 / 7.23 | 5.63 / 7.92 -> 5.63 / 7.95 | 107.5 / 121.7 -> 107.0 / 121.2 |
  | Wikipedia, q 100 | 4.30 / 5.05 -> 4.23 / 4.97 | 3.05 / 3.71 -> 3.12 / 3.90 | 3.09 / 3.85 -> 3.12 / 3.92 | 32.4 / 41.1 -> 31.5 / 38.9 |
  | Pan, 10 Mbps | 5.09 / 6.25 -> 5.04 / 6.22 | 3.81 / 4.79 -> 3.86 / 4.84 | 3.94 / 5.19 -> 4.02 / 5.44 | 53.3 / 62.8 -> 51.9 / 65.0 |

## 2026-12-11 - M6.7: the search's full-size refinement reads LAST from groupshared memory

- Measured first: the motion search's full-size refinement, 26 candidates around the half-size
  vector and zero, took 0.14 ms of a P frame on the RX 9060 XT against 0.05 to 0.06 on the RTX
  5060. Each thread read every candidate's samples of LAST from global memory, 104 a thread; the
  quarter-size search, which brings its samples into groupshared memory first, runs as fast as on
  the RTX 5060.
- The 20x20 of LAST that the candidates around the half-size vector reach, and the block's own
  16x16 for the zero vector, now come into groupshared memory first, each sample read once.
- The search takes 0.96 times as long on the RX 9060 XT, 0.98 on the Radeon iGPU, 1.00 to 1.01 on
  the RTX 5060 under CUDA and 1.01 under Vulkan: about half the gap, as each thread's 26 sums still
  meet through groupshared atomics. The streams are byte for byte the previous build's on the RTX
  5060 under CUDA and Vulkan, the RX 9060 XT and the Radeon iGPU; the GPU tests pass there, on a
  Radeon 780M and on an Arc A380; the Khronos validation layer reports nothing. GPU time per P
  frame against the previous build, p50 / p99 ms, timing builds with stamps between the passes
  (two rounds, the iGPU one):

  | Clip | RX 9060 XT | RTX 5060, CUDA | RTX 5060, Vulkan | Radeon iGPU |
  |---|---|---|---|---|
  | Desktop animation, q 100 | 4.26 / 7.73 -> 4.23 / 7.70 | 2.95 / 5.89 -> 3.03 / 5.66 | 3.14 / 6.44 -> 3.17 / 6.43 | 33.5 / 72.3 -> 33.1 / 71.9 |
  | Desktop animation, q 40 | 4.43 / 8.90 -> 4.40 / 8.87 | 3.04 / 6.43 -> 3.05 / 6.44 | 3.31 / 7.23 -> 3.27 / 7.16 | 35.7 / 89.5 -> 35.4 / 88.3 |
  | Scrolling, q 100 | 3.88 / 4.90 -> 3.82 / 4.89 | 2.91 / 3.85 -> 2.91 / 3.87 | 2.83 / 3.74 -> 2.84 / 3.75 | 39.6 / 57.2 -> 39.2 / 56.7 |
  | Minecraft, q 100 | 7.41 / 9.60 -> 7.36 / 9.48 | 5.34 / 7.31 -> 5.37 / 7.83 | 5.65 / 7.96 -> 5.70 / 7.94 | 108.3 / 122.3 -> 107.7 / 122.0 |
  | Wikipedia, q 100 | 4.32 / 5.07 -> 4.31 / 5.07 | 3.03 / 3.91 -> 3.02 / 3.77 | 3.11 / 3.95 -> 3.09 / 4.00 | 32.8 / 38.9 -> 32.6 / 38.5 |
  | Pan, 10 Mbps | 5.13 / 6.31 -> 5.11 / 6.25 | 3.84 / 4.85 -> 3.81 / 4.79 | 3.93 / 5.30 -> 4.00 / 5.32 | 53.8 / 63.1 -> 53.2 / 62.5 |

## 2026-12-11 - M6.7: the loop filter moves each region in and out in batches

- Measured first: the loop filter took 0.69 ms of a P frame on the RX 9060 XT against 0.47 to
  0.54 on the RTX 5060, averaged over six clips. With every workgroup returning at once its 62
  dependent dispatches at 1080p cost 0.025 to 0.043 ms. Builds that stop the filter after each
  phase put the whole difference in copying each superblock's region into groupshared memory
  (3.8 us a diagonal against 1.5) and back (2.3 against 1.0 to 1.2); the filtering itself ran as
  fast as on the RTX 5060. Each thread loaded a word, unpacked it, then loaded the next, about 20
  words in turn.
- Each thread now loads all its words first and then unpacks them, and packs all its words before
  it stores them. Their rows and columns step by 64 words from one division a thread: a division
  a word made the filter 1.17 to 1.29 times as slow on the RTX 5060, which has no integer divide.
- The filter takes 0.65 to 0.71 times as long on the RX 9060 XT (P frames 0.94 to 0.97), 0.77 to
  0.93 on the Radeon iGPU, 0.98 to 1.03 on the RTX 5060 under CUDA and 1.04 to 1.06 under Vulkan.
  The streams are byte for byte the previous build's on the RTX 5060 under CUDA and Vulkan, the RX
  9060 XT and the Radeon iGPU; the GPU tests pass there, on a Radeon 780M and on an Arc A380; the
  Khronos validation layer reports nothing. GPU time per P frame against the previous build, p50 /
  p99 ms, timing builds with stamps between the passes (two rounds, the iGPU one):

  | Clip | RX 9060 XT | RTX 5060, CUDA | RTX 5060, Vulkan | Radeon iGPU |
  |---|---|---|---|---|
  | Desktop animation, q 100 | 4.45 / 7.93 -> 4.26 / 7.72 | 3.01 / 5.63 -> 3.01 / 5.83 | 3.12 / 6.35 -> 3.15 / 6.54 | 33.4 / 72.1 -> 33.5 / 72.1 |
  | Desktop animation, q 40 | 4.60 / 9.11 -> 4.42 / 8.90 | 3.07 / 6.39 -> 3.04 / 6.38 | 3.23 / 7.01 -> 3.25 / 7.04 | 35.7 / 89.7 -> 35.6 / 89.3 |
  | Scrolling, q 100 | 4.11 / 5.15 -> 3.88 / 4.90 | 2.92 / 3.70 -> 2.91 / 3.90 | 2.84 / 3.78 -> 2.87 / 3.88 | 40.1 / 57.4 -> 39.5 / 57.2 |
  | Minecraft, q 100 | 7.65 / 9.78 -> 7.41 / 9.54 | 5.35 / 7.24 -> 5.34 / 7.31 | 5.61 / 8.21 -> 5.69 / 7.93 | 108.5 / 122.7 -> 108.0 / 122.2 |
  | Wikipedia, q 100 | 4.52 / 5.26 -> 4.33 / 5.09 | 2.98 / 3.76 -> 3.00 / 3.74 | 3.08 / 3.91 -> 3.15 / 4.15 | 33.0 / 39.2 -> 32.7 / 38.7 |
  | Pan, 10 Mbps | 5.39 / 6.54 -> 5.13 / 6.33 | 3.83 / 4.87 -> 3.88 / 5.00 | 3.94 / 5.14 -> 3.98 / 5.18 | 54.0 / 63.2 -> 53.6 / 63.1 |

## 2026-12-11 - M6.7: the search's subpel filters multiply 24 bits at a time on RDNA3 and RDNA4

- Measured first: the motion search took 1.06 ms of a P frame on the RX 9060 XT against 0.76 on
  the RTX 5060, averaged over six clips. Builds that stop the search after each of its phases put
  the difference in the last three: the full-size refinement (+0.08 to 0.09 ms) and the half- and
  quarter-sample rings (+0.11 to 0.18 together); the quarter-size search, the largest phase, was
  within 0.04 ms. In the rings each tap of the 8-tap filters compiled to a quarter-rate 32-bit
  multiply on the RX 9060 XT, about 400 a thread a ring.
- The rings now sign-extend the taps from 16 bits and the samples from 24. No value changes (taps
  are -128 to 128, samples 0 to 255), but the RX 9060 XT's compiler then uses full-rate 24-bit
  multiply-adds: 88 of the kernel's 99 32-bit multiplies go, and as those instructions read only
  24 bits, the samples' extension costs nothing. A Radeon 780M's compiler does the same. A Radeon
  iGPU's (RDNA2) forms no 24-bit multiplies and keeps the extensions.
- The search takes 0.84 to 0.85 times as long on the RX 9060 XT (P frames 0.96 to 0.98), 0.98
  times on the RTX 5060 under Vulkan and 1.01 under CUDA, whose code keeps the shifts, and 1.10 to
  1.11 times on the Radeon iGPU (P frames 1.02 to 1.06). The streams are byte for byte the
  previous build's on the RTX 5060 under CUDA and Vulkan, the RX 9060 XT and the Radeon iGPU; the
  GPU tests pass there, on a Radeon 780M and on an Arc A380; the Khronos validation layer reports
  nothing. GPU time per P frame against the previous build, p50 / p99 ms, timing builds with
  stamps between the passes (two rounds, the iGPU one):

  | Clip | RX 9060 XT | RTX 5060, CUDA | RTX 5060, Vulkan | Radeon iGPU |
  |---|---|---|---|---|
  | Desktop animation, q 100 | 4.54 / 8.02 -> 4.45 / 7.90 | 3.00 / 5.63 -> 3.00 / 5.82 | 3.16 / 6.35 -> 3.14 / 6.56 | 32.3 / 71.0 -> 33.5 / 72.3 |
  | Desktop animation, q 40 | 4.70 / 9.21 -> 4.60 / 9.16 | 3.02 / 6.54 -> 3.03 / 6.54 | 3.27 / 7.23 -> 3.23 / 7.00 | 34.5 / 88.1 -> 35.8 / 89.5 |
  | Scrolling, q 100 | 4.29 / 5.36 -> 4.09 / 5.10 | 2.93 / 3.95 -> 2.91 / 3.84 | 2.83 / 3.74 -> 2.82 / 3.70 | 37.8 / 54.9 -> 40.1 / 57.9 |
  | Minecraft, q 100 | 7.86 / 10.07 -> 7.63 / 9.79 | 5.32 / 7.11 -> 5.35 / 7.44 | 5.62 / 8.02 -> 5.66 / 7.91 | 106.1 / 120.0 -> 108.7 / 123.5 |
  | Wikipedia, q 100 | 4.62 / 5.37 -> 4.51 / 5.28 | 3.08 / 3.93 -> 3.04 / 3.71 | 3.08 / 4.12 -> 3.15 / 4.12 | 31.6 / 37.3 -> 32.9 / 38.9 |
  | Pan, 10 Mbps | 5.60 / 6.76 -> 5.39 / 6.53 | 3.82 / 5.04 -> 3.83 / 4.77 | 3.93 / 5.15 -> 3.96 / 5.23 | 51.0 / 60.6 -> 54.1 / 63.6 |

## 2026-12-11 - M6.7: each block chooses its vector on a thread of its own

- Measured first: the four rounds in which P frames' blocks weigh their neighbours' vectors took
  0.43 ms of a desktop P frame on the RX 9060 XT and 0.20 ms on the RTX 5060, 2.2 times as long.
  Each round, all 32 threads of a superblock's workgroup made the same block's choice, a chain of
  about 130 reads from global memory, each waiting on the one before, then met at a barrier and
  went on to the superblock's next block.
- The blocks of a round read only the vectors of the round before and their own choices, and
  write only their own cells, so each block now chooses on a thread of its own, without barriers:
  each thread takes two neighbouring cells in Z order, so that every 16x16 block has its own
  thread.
- The rounds take 0.27 to 0.46 times as long on the RX 9060 XT (desktop animation 0.432 -> 0.123
  ms, Minecraft 0.578 -> 0.154), 0.28 to 0.43 times on the RTX 5060 and 0.23 to 0.49 times on the
  Radeon iGPU. The streams are byte for byte the previous build's on the RTX 5060 under CUDA and
  Vulkan, the RX 9060 XT and the Radeon iGPU; the GPU tests pass there, on a Radeon 780M and on an
  Arc A380; the Khronos validation layer reports nothing. GPU time per P frame against the
  previous build, p50 / p99 ms, timing builds with stamps between the passes (two rounds, the
  iGPU one):

  | Clip | RX 9060 XT | RTX 5060, CUDA | RTX 5060, Vulkan | Radeon iGPU |
  |---|---|---|---|---|
  | Desktop animation, q 100 | 4.86 / 8.40 -> 4.54 / 8.02 | 3.07 / 5.89 -> 3.00 / 5.79 | 3.32 / 6.56 -> 3.23 / 6.57 | 33.2 / 72.9 -> 32.3 / 70.8 |
  | Desktop animation, q 40 | 5.03 / 9.55 -> 4.72 / 9.29 | 3.20 / 6.76 -> 3.01 / 6.41 | 3.44 / 7.22 -> 3.32 / 7.05 | 35.6 / 90.2 -> 34.6 / 87.7 |
  | Scrolling, q 100 | 4.41 / 5.67 -> 4.27 / 5.37 | 2.95 / 4.14 -> 2.98 / 3.75 | 2.93 / 3.87 -> 2.83 / 3.96 | 38.6 / 56.4 -> 37.9 / 54.6 |
  | Minecraft, q 100 | 8.30 / 10.52 -> 7.87 / 10.09 | 5.59 / 7.55 -> 5.30 / 7.10 | 5.83 / 8.13 -> 5.64 / 7.97 | 109.1 / 124.1 -> 105.8 / 120.1 |
  | Wikipedia, q 100 | 4.83 / 5.67 -> 4.62 / 5.64 | 3.20 / 4.25 -> 3.08 / 4.12 | 3.19 / 4.28 -> 3.11 / 4.13 | 32.2 / 38.6 -> 31.7 / 37.5 |
  | Pan, 10 Mbps | 5.93 / 7.10 -> 5.58 / 6.80 | 3.97 / 5.40 -> 3.83 / 4.86 | 4.13 / 5.32 -> 3.97 / 5.15 | 52.2 / 62.7 -> 51.6 / 61.0 |

## 2026-12-11 - M6.7: the motion search no longer spills on the RX 9060 XT

- Measured first: on the RX 9060 XT the motion search compiled to 256 VGPRs a thread and spilled
  64 bytes; a Radeon iGPU's compiler gave the same kernel 108 and the RTX 5060's 139 registers.
  Rolling its loops one at a time showed where: the fractions' vertical pass, unrolled over each
  thread's four samples, kept all their loads live.
- That loop is now rolled: 153 VGPRs and no spills on the RX 9060 XT, where the search takes 0.92
  to 0.93 times as long (desktop animation 0.775 -> 0.716 ms, Minecraft 1.575 -> 1.464), and the
  same as before on the RTX 5060 and the Radeon iGPU. Fewer registers cost more than they gained:
  rolling the quarter-size search's 64-sample loop as well (106 VGPRs) made the search 1.9 to 2.15
  times as long on the RX 9060 XT, and keeping each thread's vectors' sums while reading the
  window a row at a time (110) gained less than this alone and ran 1.13 times as long on the
  iGPU.
- The streams are byte for byte the previous build's on the RTX 5060 under CUDA and Vulkan, the RX
  9060 XT and the Radeon iGPU; the GPU tests pass there, on a Radeon 780M and on an Arc A380; the
  Khronos validation layer reports nothing. GPU time per P frame against the previous build, p50 /
  p99 ms, timing builds with stamps between the passes (two rounds, the iGPU one):

  | Clip | RX 9060 XT | RTX 5060, CUDA | RTX 5060, Vulkan | Radeon iGPU |
  |---|---|---|---|---|
  | Desktop animation, q 100 | 4.93 / 9.51 -> 4.85 / 8.41 | 3.30 / 6.34 -> 3.28 / 6.32 | 3.46 / 6.88 -> 3.48 / 6.85 | 33.1 / 72.6 -> 33.5 / 73.0 |
  | Desktop animation, q 40 | 5.07 / 9.62 -> 5.02 / 9.55 | 3.21 / 6.56 -> 3.24 / 6.63 | 3.40 / 7.28 -> 3.40 / 7.21 | 35.7 / 90.0 -> 35.5 / 89.7 |
  | Scrolling, q 100 | 4.52 / 5.75 -> 4.39 / 5.65 | 2.94 / 3.78 -> 2.93 / 3.88 | 2.87 / 3.87 -> 2.90 / 3.93 | 38.6 / 56.8 -> 38.7 / 56.5 |
  | Minecraft, q 100 | 8.42 / 10.82 -> 8.30 / 10.54 | 5.57 / 7.36 -> 5.57 / 7.49 | 5.80 / 8.14 -> 5.82 / 8.23 | 109.3 / 123.5 -> 109.0 / 123.9 |
  | Wikipedia, q 100 | 4.91 / 6.04 -> 4.86 / 5.67 | 3.10 / 4.00 -> 3.23 / 4.01 | 3.20 / 3.99 -> 3.24 / 3.99 | 32.3 / 38.6 -> 32.2 / 38.5 |
  | Pan, 10 Mbps | 6.03 / 7.21 -> 5.92 / 7.13 | 4.04 / 5.13 -> 4.03 / 5.22 | 4.10 / 5.39 -> 4.10 / 5.43 | 52.3 / 62.3 -> 52.4 / 62.7 |

## 2026-12-11 - M6.7: INTRA's skipped blocks wait for their whole prediction

- On an Arc A380 the inter coder's comparison with the reference encoder failed now and then, at a
  different case each run though its inputs are seeded: a few rows of a skipped intra block held
  samples of the block predicted before it. INTRA predicts each transform block into groupshared
  memory a sample a thread, then stores a skipped block's prediction four samples a word, each
  thread packing samples that other threads predicted, with no barrier between the two. NVIDIA
  and AMD GPUs run INTRA's 32-thread workgroups as one wave in lockstep; the A380 evidently runs
  them as more than one hardware thread, which drift apart.
- Storing a prediction now starts with a workgroup barrier. The A380 passed the comparison in 5
  runs of 5. The GPU tests pass on it, on a Radeon 780M, and on the RTX 5060 under CUDA and
  Vulkan, the RX 9060 XT and a Radeon iGPU, whose streams are byte for byte the previous build's;
  the Khronos validation layer reports nothing. INTRA takes 0.98 to 1.01 times as long on the RX
  9060 XT, 0.97 to 1.01 on the RTX 5060 under Vulkan and 1.02 to 1.16 under CUDA (0.04 ms at
  most), and P frames 0.98 to 1.01 times. GPU time per P frame against the previous build, p50 /
  p99 ms, timing builds with stamps between the passes (two rounds on the RTX 5060, one on the RX
  9060 XT):

  | Clip | RX 9060 XT | RTX 5060, CUDA | RTX 5060, Vulkan |
  |---|---|---|---|
  | Desktop animation, q 100 | 4.93 / 8.44 -> 4.90 / 8.46 | 3.24 / 6.05 -> 3.25 / 6.03 | 3.35 / 6.68 -> 3.38 / 6.62 |
  | Desktop animation, q 40 | 5.10 / 9.84 -> 5.09 / 9.59 | 3.28 / 6.78 -> 3.28 / 6.80 | 3.45 / 7.35 -> 3.44 / 7.30 |
  | Scrolling, q 100 | 4.50 / 5.78 -> 4.49 / 5.76 | 3.06 / 3.87 -> 3.05 / 4.00 | 2.95 / 3.98 -> 2.93 / 4.04 |
  | Minecraft, q 100 | 8.39 / 10.76 -> 8.41 / 10.64 | 5.65 / 7.62 -> 5.65 / 7.55 | 5.91 / 8.28 -> 5.90 / 8.28 |
  | Wikipedia, q 100 | 4.93 / 5.73 -> 4.93 / 5.77 | 3.17 / 3.92 -> 3.21 / 4.01 | 3.24 / 4.09 -> 3.19 / 4.09 |
  | Pan, 10 Mbps | 6.04 / 7.21 -> 6.03 / 7.26 | 4.02 / 5.15 -> 4.03 / 5.05 | 4.09 / 5.40 -> 4.11 / 5.30 |

## 2026-12-11 - M6.7: entropy coding walks each superblock from groupshared memory

- Measured first: entropy coding's MODES passes, which count and then write each superblock's
  partition and mode info symbols, gave each superblock one thread. For every block that thread
  waited on a chain of reads from global memory, each on the one before: its cells and its
  neighbours', its candidate vectors, the previous frame's segment ids, each transform block's
  nonzero word. At 1080p the two passes took 0.76 ms of a desktop P frame on the RX 9060 XT and
  0.38 ms on the RTX 5060, the largest gap between the two. Reading the frame's pointers and
  scalars once rather than after every store changed nothing.
- Each superblock now has a 32-thread workgroup, whose threads first copy what the walk reads into
  3.7 KB of groupshared memory: the cells and vectors from three cells above and to the left of
  the superblock, as far as motion vector candidates reach, to its far sides; the previous frame's
  segment ids over it and the superblocks above and to its left; its previous cells and vectors;
  its transform blocks' nonzero words; and the candidate tables. One thread then walks the
  partition tree from there, from node to node without a stack. The walk reads through an
  interface, so the serial path, a thread a tile, reads the same from the frame's buffers.
- The two passes take 0.32 to 0.50 times as long on the RX 9060 XT and 0.35 to 0.64 times on the
  RTX 5060. A Radeon iGPU with two compute units holds about 34 of the 510 workgroups at once:
  its passes take 1.55 to 2.1 times as long, its P frames 1 to 2% longer.
- On an Arc A380, one loop copying both candidate weight tables, each thread choosing between
  them, left wrong weights in groupshared memory and every inter frame coded wrong; a loop per
  table codes them right.
- The streams are byte for byte the previous build's on the RTX 5060 under CUDA and Vulkan, the
  RX 9060 XT and the Radeon iGPU, and the Khronos validation layer reports nothing. The GPU tests
  pass there and on a Radeon 780M; on the Arc A380 all but the inter coder's comparison with the
  reference encoder, which the previous build fails there too, at a different case each run. GPU
  time per P frame against the previous build, p50 / p99 ms, timing builds with stamps between
  the passes:

  | Clip | RX 9060 XT | RTX 5060, CUDA | RTX 5060, Vulkan | Radeon iGPU |
  |---|---|---|---|---|
  | Desktop animation, q 100 | 5.40 / 9.06 -> 4.92 / 8.49 | 3.38 / 6.25 -> 3.11 / 5.92 | 3.53 / 6.94 -> 3.29 / 6.57 | 32.6 / 72.1 -> 33.2 / 72.7 |
  | Desktop animation, q 40 | 5.60 / 10.26 -> 5.07 / 9.65 | 3.46 / 6.85 -> 3.27 / 6.57 | 3.69 / 7.54 -> 3.40 / 7.32 | 35.1 / 89.0 -> 35.4 / 89.2 |
  | Scrolling, q 100 | 4.77 / 6.28 -> 4.51 / 5.78 | 3.01 / 3.98 -> 2.93 / 3.79 | 2.99 / 4.12 -> 2.88 / 3.87 | 38.0 / 55.4 -> 38.8 / 56.4 |
  | Minecraft, q 100 | 9.12 / 11.33 -> 8.42 / 10.65 | 5.81 / 7.65 -> 5.48 / 7.32 | 6.19 / 8.55 -> 5.83 / 8.13 | 107.9 / 122.2 -> 109.0 / 123.8 |
  | Wikipedia, q 100 | 5.40 / 6.38 -> 4.91 / 5.73 | 3.29 / 3.96 -> 3.11 / 3.78 | 3.48 / 4.30 -> 3.19 / 3.99 | 31.8 / 38.0 -> 32.3 / 38.3 |
  | Pan, 10 Mbps | 6.53 / 7.73 -> 6.03 / 7.20 | 4.18 / 5.22 -> 3.99 / 4.92 | 4.30 / 5.58 -> 4.07 / 5.33 | 51.4 / 61.3 -> 52.6 / 62.7 |

- Live, coding a virtual display's animated desktop at 10 Mbps (900 frames, three runs each),
  acquisition to bitstream p50 / p99 ms: RX 9060 XT 4.44-4.68 / 5.81-6.02, from 4.78-4.95 /
  6.62-10.30; RTX 5060 CUDA 3.14-3.20 / 4.01-4.50 and Vulkan 3.34-3.43 / 4.18-4.44, from
  3.34-3.44 / 4.31-4.59 and 3.61-3.71 / 4.72-4.85. Every stream decodes alike in libvpx and
  FFmpeg.

## 2026-12-10 - M6.7: the inter decisions weigh vectors with a third of the groupshared memory

- Measured first: with 16 KB more groupshared memory, the passes that decide P frames' blocks
  before CODE ran 1.5 to 2.3 times as long on the RX 9060 XT, most of it in CANDIDATES (1.85 to
  2.42 times), which weighs each block's candidate vectors by predicting it; the search ran 1.7
  times as long, and the loop filter, entropy coding's MODES and INTRA as long as before.
  CANDIDATES held 8.7 KB a workgroup, of which it used the rows of prediction tiles 32 samples
  wide and 288 values, so about 14 workgroups fitted a 9060 XT WGP.
- CANDIDATES and PARTITION now take a size module of their own: prediction tiles 16 samples wide
  and arrays sized for what they use, 3 KB and 1.5 KB a workgroup, from 8.7 and 4.6 KB.
- The gain is smaller than the test's slowdown suggested, as enough superblocks now fit at once
  for the slowest of them to set the pass's time: CANDIDATES takes 0.66 to 0.86 times as long on
  the RX 9060 XT and 0.57 to 0.61 on a Radeon iGPU; on the RTX 5060 0.72 to 1.08 times, Minecraft
  0.72 and the desktop clips 5 to 8% longer (about 0.02 ms). With tiles 32 samples wide (4.6 KB)
  it took 0.78 to 0.87 times as long on the RX 9060 XT and no less on the RTX 5060.
- The streams are byte for byte the previous build's on the RTX 5060 under CUDA and Vulkan, the RX
  9060 XT and the Radeon iGPU. The GPU tests pass there and on a Radeon 780M and an Arc A380, and
  the Khronos validation layer reports nothing. GPU time per P frame against the previous build,
  p50 / p99 ms, timing builds with stamps between the passes:

  | Clip | RX 9060 XT | RTX 5060, CUDA | RTX 5060, Vulkan | Radeon iGPU |
  |---|---|---|---|---|
  | Desktop animation, q 100 | 5.47 / 9.24 -> 5.41 / 9.09 | 3.29 / 6.46 -> 3.32 / 6.20 | 3.63 / 6.87 -> 3.60 / 7.05 | 34.4 / 75.7 -> 32.4 / 71.8 |
  | Desktop animation, q 40 | 5.68 / 10.50 -> 5.61 / 10.29 | 3.38 / 6.83 -> 3.36 / 6.89 | 3.67 / 7.56 -> 3.68 / 7.80 | 36.7 / 92.7 -> 35.0 / 89.1 |
  | Scrolling, q 100 | 4.86 / 6.47 -> 4.79 / 6.29 | 3.10 / 4.01 -> 3.05 / 4.41 | 3.05 / 4.15 -> 3.03 / 4.13 | 40.2 / 59.2 -> 37.9 / 55.4 |
  | Minecraft, q 100 | 9.55 / 11.98 -> 9.12 / 11.35 | 6.11 / 8.31 -> 5.91 / 8.03 | 6.42 / 8.71 -> 6.25 / 8.52 | 114.6 / 130.4 -> 107.7 / 121.7 |
  | Wikipedia, q 100 | 5.46 / 6.47 -> 5.41 / 6.40 | 3.35 / 4.45 -> 3.34 / 4.40 | 3.58 / 4.46 -> 3.49 / 4.30 | 34.0 / 40.7 -> 31.9 / 38.1 |
  | Pan, 10 Mbps | 6.71 / 7.90 -> 6.53 / 7.69 | 4.17 / 5.30 -> 4.13 / 5.36 | 4.48 / 5.69 -> 4.33 / 5.76 | 54.7 / 66.3 -> 51.6 / 61.6 |

  The RTX 5060's frames move within their run-to-run spread.

## 2026-12-10 - M6.7: P frames code their blocks with a quarter of the groupshared memory

- Measured first: the inter coder's CODE pass codes each superblock's blocks one after another in
  a 32-thread workgroup, and its time follows how many of those workgroups are resident. Given 16
  KB more groupshared memory each, it ran 2.4 to 2.65 times as long on the RX 9060 XT and 1.8 to
  2.1 times on the RTX 5060. Its 17.9 KB went mostly to four 32x32 arrays (a transform block's
  values, its levels, a transform's intermediate values and the prediction), sized for 32x32
  transforms, though P frames code 4x4 and 8x8 ones: about seven workgroups fitted a 9060 XT WGP
  and five a 5060 SM. Turning the transforms' 32-bit multiplies by constants, which AMD's GPUs run
  at a quarter rate, into 24-bit ones changed nothing (CODE 0.97 to 1.00 times as long).
- The forward transforms now work in place, so the intermediate array is gone from every kernel
  that transforms: CODE, INTRA and intra coding take 13.3 to 13.8 KB a workgroup. The groupshared
  arrays' sizes are link-time constants each kernel takes from one of two modules, and P frames
  that decide their blocks under TX_MODE_SELECT are coded by a CODE kernel of their own, with
  arrays for 8x8 transforms and inter prediction in tiles 16 samples wide: 4 KB a workgroup, so
  all of a 1080p frame's superblocks fit the RX 9060 XT at once. Other frames (the host's
  decisions, the other transform modes) keep the 32x32 kernel. The kernel build silences Slang's
  warning that such arrays are unfinished in its reflection API, which nothing here uses.
- The streams are byte for byte the previous build's: six configurations on the RTX 5060 under
  CUDA and Vulkan, the RX 9060 XT and a Radeon iGPU, two rounds each, and the slides and video in a
  desktop at a one-frame VBV. The GPU tests pass there and on a Radeon 780M and an Arc A380, and
  the Khronos validation layer reports nothing.
- CODE takes 0.30 to 0.51 times as long on the RX 9060 XT, 0.54 to 0.74 on the RTX 5060 under
  CUDA and 0.43 to 0.68 under Vulkan, and 0.25 to 0.28 on the Radeon iGPU. GPU time per P frame
  against the previous build, p50 / p99 ms, timing builds with stamps between the passes:

  | Clip | RX 9060 XT | RTX 5060, CUDA | RTX 5060, Vulkan | Radeon iGPU |
  |---|---|---|---|---|
  | Desktop animation, q 100 | 6.19 / 10.13 -> 5.50 / 9.29 | 3.73 / 6.58 -> 3.40 / 6.30 | 3.89 / 7.21 -> 3.62 / 6.95 | 49.6 / 100.6 -> 34.5 / 75.9 |
  | Desktop animation, q 40 | 6.46 / 11.48 -> 5.71 / 10.57 | 3.77 / 7.65 -> 3.44 / 7.21 | 3.96 / 8.11 -> 3.70 / 7.72 | 53.2 / 118.5 -> 37.0 / 92.9 |
  | Scrolling, q 100 | 5.44 / 7.72 -> 4.90 / 6.51 | 3.32 / 4.44 -> 3.17 / 4.17 | 3.34 / 4.91 -> 3.06 / 4.19 | 54.4 / 85.3 -> 40.4 / 59.4 |
  | Minecraft, q 100 | 11.93 / 13.69 -> 9.58 / 11.91 | 7.38 / 9.10 -> 6.47 / 8.71 | 7.72 / 10.24 -> 6.75 / 8.96 | 161.7 / 181.5 -> 114.9 / 131.0 |
  | Wikipedia, q 100 | 6.06 / 7.10 -> 5.46 / 6.46 | 3.71 / 4.68 -> 3.42 / 4.49 | 3.82 / 4.99 -> 3.60 / 4.70 | 47.1 / 56.2 -> 34.1 / 40.9 |
  | Pan, 10 Mbps | 7.72 / 9.08 -> 6.70 / 7.95 | 4.59 / 5.64 -> 4.16 / 5.47 | 4.98 / 6.22 -> 4.43 / 5.80 | 77.0 / 93.2 -> 54.8 / 66.5 |

  INTRA, which lost the intermediate array too, ran 1.05 to 1.30 times as long on the RTX 5060
  (0.07 ms at most; on Wikipedia it varies that much run to run) and 0.78 to 1.00 times elsewhere.
  The RX 9060 XT still misses the 4 ms median.

## 2026-12-10 - M6.7: AMD GPUs run the kernels in 32-lane subgroups

- Measured first: under Vulkan on both, the RX 9060 XT takes 1.7 to 2.1 times the RTX 5060's GPU
  time in every pass of a P frame, the frame's upload aside. AMD's GPUs report a default subgroup
  size of 64 and allow 32 to 64, and their driver runs workgroups of 64 threads and more (the
  motion search, change detection, the loop filter, entropy coding) as 64-lane waves unless the
  pipeline requires a size; NVIDIA's and Intel's report 32.
- Requiring 32 lanes on every pipeline, timed pass by pass: on the RX 9060 XT a P frame took 0.91
  to 0.93 times the default's GPU time at the median, the search 0.80 times, the filter 0.90 and
  entropy's passes 0.64 to 0.98; on a Radeon 780M 0.94 to 1.00 and on a Radeon iGPU 0.96 to 0.98,
  where change detection takes half to two thirds of its time. Requiring 32 on the 32-thread
  inter-coding passes alone, or 64 on every pipeline, changed nothing: a 32-thread workgroup runs
  alike in either.
- The Vulkan runtime now requires 32-lane subgroups on every compute pipeline of a device whose
  default subgroup is wider and which can require 32 for compute (subgroup size control, core in
  Vulkan 1.3). NVIDIA and Intel GPUs keep their default.
- The streams are byte for byte the previous build's on the RTX 5060 under CUDA and Vulkan, the
  RX 9060 XT and the Radeon iGPU, eight configurations each. The GPU tests pass there and on a
  Radeon 780M and an Arc A380, and the Khronos validation layer reports nothing on the three
  Vulkan devices.
- GPU time per P frame against the previous build, p50 / p99 ms:

  | Clip | RX 9060 XT | Radeon iGPU |
  |---|---|---|
  | Desktop animation, q 100 | 6.79 / 10.70 -> 6.28 / 10.12 | 51.3 / 102.7 -> 49.6 / 101.6 |
  | Desktop animation, q 40 | 7.04 / 12.02 -> 6.56 / 11.49 | 54.9 / 120.7 -> 53.1 / 118.8 |
  | Scrolling, q 100 | 5.95 / 8.48 -> 5.44 / 7.77 | 56.7 / 88.0 -> 54.4 / 85.2 |
  | Slides, 8 Mbps | 1.24 / 8.37 -> 1.18 / 7.55 | 7.80 / 74.6 -> 7.33 / 71.2 |
  | Video in a desktop, 4 Mbps | 5.02 / 6.72 -> 4.74 / 6.40 | 24.6 / 38.6 -> 23.2 / 36.5 |

  On the RX 9060 XT the search takes 0.78 to 0.81 times as long, the filter 0.90 to 0.91, entropy
  coding 0.85 to 0.92 and change detection 0.80 to 0.91; the upload and the coding of the blocks
  are unchanged. The RTX 5060's times move within run-to-run noise. The RX 9060 XT still misses
  the 4 ms median.

## 2026-12-09 - M6.7: frames that change a few superblocks refine as still ones do

- Measured first: on the IDE clip at a one-frame VBV, 62 of the 64 P frames that change under 1%
  of the picture are its blinking cursor, one to four superblocks. Regulated over their few
  macroblocks, they took the finest quantizer the limit on its drop allowed: through a still
  stretch at 2 Mbps the quantizer fell 8 a frame to the floor, 40, and its average from 85 to 42.
  libvpx's active worst follows the average, so the next change, a fifth of the screen, was held
  at q 46 and came out 4.4 times the VBV; libvpx, which regulates over the whole frame, sat at q
  117 to 151 through the same stretch and coded that change at q 117, 2.55 times. Changes held
  there were half of the IDE's bits beyond the VBV at 2 Mbps, 40% at 4 and 10% at 8, and the
  cursor frames swung the P-frame factor that priced the next change both ways.
- Keeping the cursor frames out of the average alone stalled refinement: libvpx's active best
  follows the active worst, so they then sat at q 119, and a frame with changes refines at its
  own quantizer, so the still screen sharpened no further, at 61% of the bitrate and 2.3 dB lower
  at 2 Mbps. Keeping them out of the last quantizers as well held them 8 below the last change,
  the same stall.
- A P frame whose changed macroblocks are under 1% of the frame's is now planned as one with
  nothing changed: it refines at the quantizer such a frame takes, from the coarsest superblock
  left, its changed macroblocks' prediction at that quantizer taken from refinement's budget
  first, and leaves the correction factor, the last quantizers and the averages as such a frame
  does. Its quantizer rises, at most to the configured worst, until the changed macroblocks fit
  the frame's room, so that small motion that never stops, a spinner or a thumbnail video, stays
  within its budget.
- The IDE's bits beyond the VBV in P frames, kbit, and its largest frame against the VBV:

  | Rate | Before | Now | libvpx |
  |---|---|---|---|
  | 2 Mbps | 1,228 (4.4x) | 573 (2.5x) | 749 (2.6x) |
  | 4 Mbps | 1,759 (3.5x) | 1,528 (2.6x) | 1,638 (2.6x) |
  | 8 Mbps | 1,932 (2.3x) | 1,496 (1.9x) | 2,922 (2.8x) |
  | 16 Mbps | 274 (1.3x) | 35 (1.0x) | 3,231 (2.7x) |

  Its still stretches refine to the floor as before, and its changes are coded at quantizers like
  libvpx's (151 to 181 at 2 Mbps, libvpx's 117 to 178, before 46 to 108), then refined. Its P
  frames over the VBV 20 -> 22, 15 -> 16, 12 -> 15 and 2 -> 2. Wikipedia's bits beyond the VBV
  fall 9 to 28% at 2 to 8 Mbps; video-desktop's, from four such frames, rise 29% at 2 Mbps and
  move under 3% at 4 to 16. The other eight clips code as before, byte for byte.
- BD-rate against the previous build with a one-frame VBV, PSNR-Y / SSIM / VMAF:

  | Clip | Now |
  |---|---|
  | IDE | +5.7 / +4.7 / +6.1% |
  | Video in a desktop | +3.7 / +4.9 / +5.2% |
  | Wikipedia | +0.7 / +0.5 / +0.1% |
  | The others | 0 |

  The IDE's is the cost of coding its changes coarser and refining them after, the same content
  coded twice. Video in a desktop's comes from four frames, within the noise a bitrate's control
  makes of the desktop clips' BD-rate.
- The streams are byte for byte the bench's that measured this, but for the IDE at 2 and 4 Mbps,
  where the safeguard codes a cursor frame after an overshoot at the worst quantizer: 573 kbit
  beyond the VBV at 2 Mbps against the bench's 572, the same at 4. Rate tests check the plan, the
  safeguard, the 1% boundary and the rate state; GPU tests check the choice for frames with a few
  changed superblocks, some whose change does not fit, against vp9e-core's. `encode --check`
  passes on the RTX 5060 under CUDA and Vulkan, the RX 9060 XT, a Radeon iGPU, a Radeon 780M and
  an Arc A380, the IDE's 130 frames among them, every stream byte for byte CUDA's; libvpx and
  FFmpeg decode them alike. GPU time was not measured: the choice gains a few scalar steps, and
  skips refinement's demand passes in such frames.

## 2026-12-09 - M6.7: a refinement costs at least libvpx's model of its residual

- Measured first: on Wikipedia at 2 Mbps with a one-frame VBV, frames that only refine held 85%
  of the bits beyond the VBV. The largest, 3.7 to 5.4 times it, refine 250 to 360 superblocks 40
  to 52 quantizer indices finer and code 5 to 7 times their price: 800 to 1,400 bits a
  superblock against 160 to 260. A refinement was priced from the superblock's own last coding,
  scaled by the ratio of the quantizers' steps. Where that coding had quantized the text's detail
  to almost nothing (a median of 3 to 77 bits), the price was little more than the re-coding's,
  though that detail is what the refinement codes.
- What a refinement codes is known before coding it: the source against the reconstruction it
  predicts from. libvpx's Laplacian rate model of that error (`vp9_model_rd_from_var_lapndz`),
  replayed over the six desktop clips at 2 and 4 Mbps, predicts Wikipedia's frames over the VBV
  within 0.74 to 1.45 times, where the history price missed by 1.7 to 6.8 times. Alone it misses
  about as many frames twofold as the history price, 56 against 58, mostly on the slides, whose
  histories are accurate. The larger of the two per superblock missed 22 frames, and none when
  kept out of the refinement factor.
- Change detection now also sums, for each unchanged superblock last coded above the
  refinement's floor, the squared error of its residual against the previous frame's
  reconstruction, luma, U and V over its visible samples, in a kernel of its own. The quantizer
  choice prices a refinement at the larger of the refinement factor times its history price and
  0.42 times the model at the candidate quantizer (fitted on the traces: 0.40 to 0.43 across
  folds), plus the re-coding, and reports the model's bits apart. The factor learns only from
  frames where the history part is at least the model's. The model's tables are libvpx's, which
  the kernel reads from device memory.
- With the model inside the factor, closed loop, Video in a desktop's BD-rate fell 5.9 / 6.6 /
  8.0% (PSNR-Y / SSIM / VMAF), but the slides' bits beyond the VBV at 4 Mbps nearly tripled
  (largest frame 4.0 -> 7.1 times it): the shared factor learned the model's over-pricing of fine
  text and then under-priced the frames the history decides.
- Over the 11 clips at a one-frame VBV against the previous build: bits beyond the VBV -14 / -19
  / -28 / -30% at 2 / 4 / 8 / 16 Mbps; frames over it 349 -> 347, 215 -> 191, 107 -> 84, 42 ->
  32; bitrates +1.6 / +0.2 / -0.1 / +0.2%. Wikipedia 1,038 -> 185 kbit beyond the VBV at 2 Mbps
  (largest frame 5.4 -> 1.9 times it), 810 -> 423 at 4 and 461 -> 144 at 8; the slides 596 ->
  350 at 4 Mbps; Video in a desktop 575 -> 160 at 8; the still desktop 0 at every rate. The
  largest frames left are the slide changes, as before.
- BD-rate against the previous build with a one-frame VBV, PSNR-Y / SSIM / VMAF:

  | Clip | Now |
  |---|---|
  | IDE | -3.7 / -1.2 / -1.7% |
  | Video in a desktop | -2.2 / -3.0 / -3.8% |
  | Desktop animation | -1.8 / -1.3 / -2.5% |
  | Still desktop | -1.6 / -3.2 / -3.2% |
  | Wikipedia | -0.1 / +0.2 / -2.2% |
  | Slides | +0.9 / +1.1 / +0.5% |
  | Pan | -0.6 / -0.5 / -0.5% |
  | The games, Scrolling | within 0.2% |

  Video in a desktop takes back about half of what the refinement factor's last change cost it.
  The slides' loss is within the noise a bitrate's control makes of the desktop clips' BD-rate.
- The streams are byte for byte the bench's that measured this, the 11 clips at the four rates.
  Rate tests check the model's values against libvpx's, the price, and that the factor learns
  only where the history part decides; GPU tests check the squared errors against the CPU
  reference's and the quantizer choice with random errors against vp9e-core's. `encode --check`
  passes on the RTX 5060 under CUDA and Vulkan, the RX 9060 XT, a Radeon iGPU, a Radeon 780M and
  an Arc A380, every stream byte for byte CUDA's; libvpx and FFmpeg decode them alike.
- GPU time of change detection and the quantizer choice in a P frame at 4 Mbps, against the
  previous build (p50): on the RTX 5060 +32 to +46 us for the desktop animation and the IDE,
  where unchanged superblocks wait to be refined, +11 to +12 us for the scrolling and at most 2 us
  for Euro Truck Simulator 2; the slides' frames that refine +52 to +57 us (p95), the others
  nothing. The RX 9060 XT +89 to +94 us and the Radeon iGPU +0.9 to 1.0 ms for the desktop
  animation and the IDE. The bench that measured this paid 50 to 60 us on the 5060 in every P
  frame, the games' included. The slides' 99th percentile of P-frame time falls 5.9 -> 4.2 ms
  under CUDA and 6.7 -> 4.8 ms under Vulkan, their frames over the VBV smaller; the IDE's median
  P frame takes 0.18 to 0.20 ms longer, coding more of its refinement in ordinary frames.

## 2026-12-09 - M6.7: serde 1.0.230

- The dependency check failed on serde, serde_core and serde_derive 1.0.229, which were yanked
  from crates.io. Only cbindgen uses them, to generate the C header in vp9e-sdk's tests. The
  lockfile takes 1.0.230; nothing else moves.

## 2026-12-09 - M6.7: scene changes take the configured worst quantizer, as libvpx's do

- Measured first: on the desktop clips at a one-frame VBV the largest frames left were content
  changes. Every slide change was held at the active worst quantizer, 224, where the model
  already predicted 1.8 to 5 times the target, and came out 1.9 to 7.8 times the VBV at 4 Mbps,
  up to 15.7 times at 2 Mbps. libvpx codes each at 255, 40 to 60% of vp9e's size: its encoder
  detects such a frame (`vp9_scene_detection_onepass`, the mean 64x64 luma SAD over a
  checkerboard of the frame's interior against 20,000 and 8 times its running average), codes it
  at the configured worst quantizer and resets its rate control (`vp9_encodedframe_overshoot`).
  Its realtime wrapper, which vp9e's rate control follows, does neither.
- Change detection now also sums each superblock's absolute luma differences from the frame
  before. For screen content under a bitrate, a P frame's quantizer choice runs the detection on
  the GPU from the third frame after a key frame, and picks a frame that finds a scene change at
  the configured worst quantizer. The host resets the rate control when it takes the frame: the
  average P-frame quantizer at the worst, the buffer at its optimal level less the frame's
  charge, the record of the last frames' misses cleared, and the P-frame factor raised at most
  twofold to the one that predicts a frame's share at the worst. A replaced frame restores the
  running average with the rest, so the frame after it finds the change again.
- It takes three quarters of the sampled superblocks changed, where libvpx's takes a quarter.
  libvpx's bound fired on an IDE's panel changes, a third to half of the screen, forced them from
  144-192 to 255 and lost 12.8 / 11.7 / 16.4% BD-rate (PSNR-Y / SSIM / VMAF) on the IDE clip;
  without the resets it still lost 9.8 / 10.2 / 14.3%, the limit on the quantizer's drop holding
  the next 10 frames coarse. At three quarters it fires on the slides clip's six changes and
  nowhere else: the other ten clips code as before, byte for byte. libvpx also takes the worst
  only where its frame's own quantizer is finer than 7/8 of it (217 of 255); vp9e's active worst
  holds a slide change at 224, so here the frame takes the worst whatever its own quantizer.
- The slides at 4 Mbps: the six changes come out 1.2 / 0.9 / 4.0 / 1.4 / 0.7 / 2.3 times the VBV,
  from 2.1 / 1.9 / 7.8 / 2.5 / 1.1 / 5.5 (libvpx's 1.0 to 4.6), and refinement sharpens each slide
  from the next frame on. Over the 11 clips the bits beyond the VBV fall 7% at 2 and 4 Mbps, 6%
  at 8 and 13% at 16; the largest frame 15.7 -> 8.0 times the VBV at 2 Mbps and 7.8 -> 6.0 at 4.
  The slides' frames over the VBV 16 -> 20, 22 -> 17, 18 -> 9 and 5 -> 6 at 2 to 16 Mbps, their
  bitrates within 2.5%.
- BD-rate of the slides against the previous build, one-frame VBV: +2.1 / +4.0 / +3.6% (PSNR-Y /
  SSIM / VMAF), within the noise a bitrate's control makes of the desktop clips' BD-rate but in
  every variant measured.
- Key frames neither detect nor move the running average, where libvpx's do, and libvpx's cyclic
  refresh also restarts its larger share after a scene change, which vp9e's counts from the key
  frame.
- The streams are byte for byte the bench's that measured this, on the 11 clips at the four
  rates. GPU tests check change detection's sums against the CPU's, and the quantizer choice with
  detection against vp9e-core's on random sums, averages and modes, some exactly at the
  thresholds; a session at a bitrate codes a new picture at the configured worst and a change to
  half the picture at its own quantizer.
- GPU time on the RTX 5060: change detection and the choice take 2 to 4 us more a P frame under
  CUDA (p50), no more than the noise under Vulkan. The slide changes take as long as before, 7.4
  to 9.1 ms, but the frame after one, which the reset leaves a budget, now codes 7.7 to 11.2 KB
  in up to 5.8 ms, where the previous build's, starved, coded 0.3 to 0.5 KB: the slides' 99th
  percentile of P-frame time 4.3 -> 5.7 ms under CUDA and 5.4 -> 6.6 ms under Vulkan.

## 2026-12-08 - M6.7: the refinement factor learns only from what it prices

- Measured first: at a one-frame VBV most of the bits beyond it were left on the desktop clips
  (69% at 4 Mbps), in a few frames of 3 to 8 times the VBV. Two of the desktop animation's are
  repeated source frames in the middle of the animation: with nothing changed, refinement coded
  the whole screen about 40 quantizer indices finer in one step, predicted at 41 and 46 kbit, and
  the frames came out 4.5 and 8.2 times the VBV, the still background costing as much as the
  animated part. Live capture codes such frames whenever an animation stalls.
- The refinement factor had fallen to its floor, 0.005. Frames that code a few superblocks again
  at their own quantizer are priced by the re-coding term alone, 5 bits a macroblock, and cost a
  fraction of it; each corrected the factor by the whole prediction's error, to a third of itself
  or less, though the factor had priced nothing. The factor now learns only from frames whose
  refinement it prices, at least half of the prediction.
- The desktop animation at 4 Mbps: those two frames 8.2 -> 1.7 and 4.5 -> 1.3 times the VBV, 32
  -> 25 frames over it, the bits beyond it 1.62 -> 1.10 Mbit. Over the 11 clips the bits beyond
  the VBV fall 12% at 2 Mbps, 9% at 4 and 8, and rise 1% at 16; frames over it 357 -> 345, 230 ->
  220, 118 -> 116, 42 -> 41; the slides at 2 Mbps 31 -> 16 frames over. Bitrates move within
  0.3%, and the games, the scrolling and the pan code as before, byte for byte.
- BD-rate against the previous build with a one-frame VBV, PSNR-Y / SSIM / VMAF:

  | Clip | Now |
  |---|---|
  | Video in a desktop | +5.5 / +6.3 / +6.8% |
  | IDE | +2.9 / +1.3 / +1.3% |
  | Wikipedia | +1.1 / +2.7 / +2.8% |
  | Still desktop | +0.6 / +1.6 / +1.3% |
  | Slides | +0.3 / +0.3 / +0.5% |
  | Desktop animation | +0.1 / -1.8 / -0.9% |
  | The games, Scrolling, Pan | 0 |

  Video in a desktop is the cost, beyond the noise a bitrate's control makes of the desktop
  clips' BD-rate: at 4 Mbps it spends 9% more bits, on refinement and changed content alike, at a
  finer quantizer, for 0.28 dB more PSNR; not yet explained.
- The streams are byte for byte the bench's that measured this. A rate test checks that frames
  priced by re-coding alone leave the factor as it is (the previous rule took it to 0.04) and
  that a price mostly the factor's still corrects it.

## 2026-12-08 - M6.7: one-frame VBVs aim below a frame's share, as libvpx's do

- Measured first: frames over a one-frame VBV came from the P-frame target as much as from the
  size model. The buffer's optimal level at a one-frame VBV was 0, no higher than the size less a
  frame's share (so that a slow encoder's fill does not overflow the buffer every frame), so one
  percent of it was a bit, and a P frame's target flipped between three quarters of a frame's
  share and the whole buffer on the sign of the last frame's miss. Frames aimed at the whole
  buffer went over it on any error and on their headers' 2 kbit.
- The size model errs with the quantizer's step too: on the games a P frame's bits fall 0.04 to
  0.05 log2 per quantizer index faster than libvpx's bits per macroblock, so frames whose
  quantizer drops 8 code 1.2 to 1.5 times their prediction. A curve that much steeper predicted
  them within 6%, but lost 0.2 to 27% BD-rate (refinement prices its steps on the same curve)
  and left the overshoots about as frequent: with the model right, Euro Truck Simulator 2 at
  4 Mbps ran its quantizer 219 and 226 alternately and 48 of 129 P frames went over.
- A one-frame VBV, at most a frame's share at the configured frame rate, now keeps libvpx's
  optimal level, five sixths of the buffer: a P frame aims near three quarters of a frame's
  share, the target moving with the buffer's level, and the stream runs under its bitrate for
  the headroom, as libvpx's does. Larger VBVs keep the cap and code as before, byte for byte.
- Frames over the VBV over the 11 clips: 2 Mbps 583 -> 357, 4 Mbps 403 -> 230, 8 Mbps 270 ->
  118, 16 Mbps 158 -> 42. At 4 Mbps Euro Truck Simulator 2 50 -> 17, StarCraft II 33 -> 11,
  Minecraft 58 -> 49, the desktop animation 67 -> 33, the still desktop 25 -> 7; the slides at
  2 Mbps 133 -> 31; Euro Truck Simulator 2 at 8 Mbps 37 -> 1. The 11 clips' bitrates together
  -3.9 to -8.7%; the games at 16 Mbps -12 to -20% (Euro Truck Simulator 2 13550 -> 11971 kbps).
- BD-rate against the previous build with a one-frame VBV, PSNR-Y / SSIM / VMAF (negative:
  fewer bits for the same quality):

  | Clip | Now |
  |---|---|
  | StarCraft II | +0.5 / +5.0 / +3.4% |
  | Scrolling | -1.5 / +4.8 / +7.7% |
  | Pan | +0.2 / +5.5 / +6.9% |
  | Euro Truck Simulator 2 | +0.5 / +0.6 / +0.3% |
  | Minecraft | +0.1 / -0.7 / -0.5% |
  | Desktop animation | +1.2 / +0.2 / +0.6% |
  | Video in a desktop | +2.3 / +4.2 / +5.0% |
  | Still desktop | +1.8 / +1.6 / +2.0% |
  | Slides | -0.2 / -0.2 / -0.3% |
  | Wikipedia | -1.4 / -4.3 / -2.7% |
  | IDE | -1.7 / -3.0 / -3.7% |

  The desktop clips move within the noise a bitrate's control makes of their BD-rate. Scrolling
  and Pan lose mostly at 8 Mbps, where they spend 4 to 12% more bits for up to 1.4 dB more PSNR,
  SSIM flat and VMAF lower; not yet explained. Minecraft's overshoots grow larger: with the
  buffer full more often, the screen rule's active worst quantizer, 224 at a full buffer, takes
  its quantizer down from about 250 in one frame, and those frames come out 1.5 to 1.9 times the
  VBV, as libvpx's own frames at 224 do on the clip.
- The streams are byte for byte the bench's that measured this, and two-frame and one-second VBVs
  code as before. A rate test checks that after a P frame of at least 0.6 of the share a
  one-frame VBV aims at no more than three quarters of it, which the previous rule fails; the
  closed-loop test now expects a one-frame VBV to spend 77 to 91% of its bitrate and larger ones
  to hold theirs within 10%.

## 2026-12-08 - M6.7: motion refreshes moved content, as libvpx's cyclic refresh does

- Measured first: scrolling at 4 Mbps ran at 2065 kbps, its P frames coding 2 to 28 kbit of 66.7
  kbit targets between bursts. Moved content costs almost nothing while a frame's quantizer is no
  finer than the one it was last coded at; the first frame below it codes all of it again, 1.2
  to 2.3 times the one-frame VBV, and the quantizer then climbs back down 8 indices a frame. Over
  the last third the quantizer averaged 191 against libvpx's 156, which spends the difference in
  its cyclic refresh.
- For screen content under a bitrate, a P frame whose changed macroblocks are at least three
  quarters of the frame's now refreshes moved content as libvpx does: from where the last frame's
  scan stopped, each changed superblock last coded coarser than the refresh quantizer, until 10%
  of the frame's 8x8 blocks are taken (5% from the 31st P frame after a key frame). The refresh
  quantizer is libvpx's: twice the frame's bits per macroblock, at most 60% finer. The GPU's
  quantizer choice marks the superblocks, the inter kernels code their blocks in a third
  segment at that quantizer, and the rate model weighs bits per macroblock by the refreshed
  share, as libvpx's does. Every P frame's header carries the segment's quantizer delta and the
  segment tree's probability for it, 192 in frames that refresh and 254 in the others, so its
  length does not depend on the choice.
- Frames that change less of the picture do not refresh: refreshing every frame lost on video in
  a desktop (+15% BD-rate) and on the IDE (+4%), whose frames never change three quarters of the
  picture.
- BD-rate against the previous build with a one-frame VBV, PSNR-Y / SSIM / VMAF (negative: fewer
  bits for the same quality):

  | Clip | Now |
  |---|---|
  | StarCraft II | -15.0 / -14.9 / -12.3% |
  | Scrolling | -12.7 / -0.1 / -0.4% |
  | Pan | -6.2 / -3.4 / -2.3% |
  | Euro Truck Simulator 2 | -3.3 / -3.6 / -1.2% |
  | Minecraft | +2.0 / -1.3 / +2.9% |

  The desktop clips never refresh. At a constant quantizer their frames decode as before and the
  header costs 0.04 to 0.10% more; under a bitrate the rate control turns that into noise (video
  in a desktop -6.3 / -7.3 / -7.7%, the others within 1.4%).
- Motion spends more of its bitrate: at 4 Mbps scrolling 2065 -> 2908 kbps, pan 2198 -> 3223,
  StarCraft II 2712 -> 3139, Euro Truck Simulator 2 3483 -> 3773. Frames over a one-frame VBV at
  4 Mbps: scrolling 12 -> 13, pan 14 -> 16, StarCraft II 27 -> 33, Euro Truck Simulator 2 41 ->
  50, Minecraft 49 -> 58.
- GPU time on the RTX 5060, P frames, p50: where frames refresh, the bits they now spend cost
  coding and entropy time (scrolling at 4 Mbps 3.58 -> 3.92 ms with CUDA, 3.67 -> 4.09 with
  Vulkan; StarCraft II 4.63 -> 4.74 and 4.49 -> 4.80); elsewhere Vulkan's coding stage takes
  0.02 to 0.06 ms more for the superblocks' parameters, CUDA's moves within its noise. Captured
  live (the desktop animation at 10 Mbps, 900 frames, three runs each), from a frame's
  acquisition to its bitstream, p50: Vulkan 3.85-4.01 -> 3.82-4.08 ms, CUDA 3.42-3.60 ->
  3.59-3.66.
- The GPU's choice matches its CPU mirror on random frames, the refresh included, on CUDA and
  every Vulkan device, and a scrolling session refreshes most of its P frames, each header saying
  what its frame did. `encode --check` codes every frame as the CPU reference does, which now
  quantizes each segment at its own quantizer index; every runtime and device, an Arc A380 and a
  Radeon 780M included, produces the same bytes; libvpx, FFmpeg and the hardware decoders
  (D3D11VA on NVIDIA and AMD, NVDEC, NVIDIA's Vulkan) decode every frame alike.

## 2026-12-07 - M6.7: the compressed header coded beside the tiles' contributions

- Measured first: a P frame's compressed header (its probability updates) took 0.13 ms with
  Vulkan and 0.15 with CUDA, captured live on the RTX 5060. Nearly all of it was one thread
  coding the header's bool symbols after its workgroup had described them, and it ran alone,
  between choosing the frame's probabilities and the tiles' bool coder, which needs nothing
  from it.
- The header kernel now only describes the symbols, into device memory. One more workgroup of
  the parallel bool coder's contribution kernel, its last, codes them and copies the header out
  while the others code the tiles' chunks. The streams are unchanged, byte for byte.
- P frames at 1080p on the RTX 5060, the header and the contributions together, p50: live with
  Vulkan 0.20 -> 0.13 ms, with CUDA 0.22 -> 0.15; offline 0.06 to 0.09 ms less on both
  runtimes (the desktop at q 100 and 40, scrolling, Minecraft, Wikipedia). Captured live (900
  frames at 10 Mbps, three runs each), from a frame's acquisition to its bitstream, p50: Vulkan
  3.84-4.03 -> 3.77-3.90 ms, CUDA 3.59-3.66 -> 3.54-3.64; the GPU's time p50 Vulkan 3.40-3.61
  -> 3.32-3.45, CUDA 3.27-3.35 -> 3.16-3.28. libvpx and FFmpeg decode every frame alike.

## 2026-12-07 - M6.7: serde_json 1.0.157; actions/checkout v7

- The dependency check failed on two advisories against serde_json 1.0.154 (RUSTSEC-2026-0649,
  deserializing a RawValue from a map skips JSON validation; RUSTSEC-2026-0650, parsing a Value
  from untrusted input can overflow the stack). Only cbindgen uses it, to generate the C header
  in vp9e-sdk's tests. The lockfile takes 1.0.157, which fixes both.
- CI checks out with actions/checkout v7, which runs on Node.js 24; v4's Node.js 20 is
  deprecated on GitHub's runners.

## 2026-12-07 - M6.7: a merged block's cells take its relabelled mode together

- Since P frames merge blocks that move together (2026-12-05), a frame could be undecodable:
  libvpx stops at it ("Failed to decode tile data") and at every frame after it until a key
  frame. The kernel that relabels a P frame's blocks with their cheapest inter mode read a
  block's first mode-info cell, chose the mode and rewrote the block's cells without
  synchronizing its threads. Threads that read the first cell after another had rewritten it
  saw the new mode and left their cells unchanged, so one merged block's cells held two modes.
  Both the entropy coder and the CPU writer take a later block's inter-mode context from those
  cells; decoders give every cell the block's mode, so from such a context on they read other
  symbols than were written.
- It showed in live capture on the RTX 5060 with Vulkan: one stream in four over 900 frames,
  and in most longer captures. Offline encodes never showed it; their check against the CPU
  reference, which compares every cell, would have caught it.
- The kernel's threads now wait for each other between reading a block's first cell and
  rewriting its cells. Streams that were decodable are unchanged, byte for byte.
- Captured live four times 2500 frames each, before and after: before, every stream stopped
  decoding in libvpx (at frames 200 to 2320); now none did, and libvpx and FFmpeg decode every
  frame alike. The GPU's time is unchanged.

## 2026-12-07 - M6.7: one token job per transform block; the mode kernel reads its buffers once

- Measured first: taking up to four 4x4 transform blocks in a row as one token job (the entry
  below) cost the token kernel 0.03 ms and saved the mode kernel nothing. The mode kernel's added
  time with Vulkan came from its thread, which walks a superblock's transform blocks in turn,
  reading each block's buffer pointers from the frame's parameters before the block's own data:
  a dependent load for every transform block, and 4x4 transforms tripled their number.
- Each transform block is its own token job again, and the mode kernel reads the buffers'
  pointers once per thread. The streams are unchanged.
- P frames at 1080p on the RTX 5060, entropy coding's GPU time p50, two runs each, before ->
  now: with Vulkan the desktop at q 100 1.12 -> 0.97 ms, Minecraft 2.25 -> 2.08, Wikipedia 0.96
  -> 0.84; with CUDA 0.99 -> 0.82, 1.83 -> 1.63, 0.85 -> 0.74. Captured live (as below), from a
  frame's acquisition to its bitstream, p50: CUDA 3.66-3.77 -> 3.53-3.69 ms, Vulkan 4.02-4.12
  -> 4.02-4.08.

## 2026-12-07 - M6.7: P frames choose 4x4 or 8x8 transforms per block

- Measured first: P frames coded wholly in 4x4 transforms took 10-20% fewer bits for the same
  quality on text and moving desktop content, and cost games and video in a desktop 10-26% in
  SSIM. libvpx's realtime mode, tuned for screen content, codes most of a moving screen's
  residual in 4x4 transforms. vp9e's estimate of a block's residual cost could not tell which
  blocks gain; the source could: blocks whose 8x8 areas hold few distinct values (text,
  interfaces, flat fills) gain, natural pictures lose.
- P frames now code each block's transform size (TX_MODE_SELECT): a block takes 4x4 transforms
  where most of its 8x8 areas hold at most 8 distinct luma values in the source, otherwise 8x8,
  intra blocks as inter ones. A skipped inter block takes the largest size, as the syntax
  implies; the transform sizes' probabilities are updated from each frame's counts. Key frames
  keep 32x32. `BlockInfo` carries each block's transform size, which mode-info cells hold in
  bits 5-6.
- The coding kernels code an 8x8 area's four 4x4 transform blocks in one step, and an intra block
  in 4x4 transforms along its anti-diagonals, up to eight transform blocks at a time across its
  three planes; the entropy coder takes up to four 4x4 transform blocks in a row as one job.
- BD-rate against the previous build with a one-frame VBV, PSNR-Y / VMAF (negative: fewer bits
  for the same quality):

  | Clip | Now |
  |---|---|
  | Slides | -5.0 / -6.4% |
  | Still desktop | -8.7 / -8.3% |
  | Wikipedia | -3.4 / -1.0% |
  | IDE | -7.0 / -6.5% |
  | Video in a desktop | -4.7 / -2.9% |
  | Desktop animation | -11.7 / -8.5% |
  | Scrolling | +2.4 / -13.5% |
  | Pan | -12.7 / -30.6% |
  | Euro Truck Simulator 2 | +0.3 / +0.2% |
  | Minecraft | +2.9 / +0.5% |
  | StarCraft II | +0.6 / +1.0% |

  At constant quantizers PSNR-Y gains on every clip (desktop animation -10.1%, slides -7.5%,
  IDE -5.7%, Wikipedia -5.6%, Minecraft -1.3%). 4x4 transforms on every coded block would gain
  more on text (slides -15.8% at constant quantizers) but cost games their SSIM.
- P frames at 1080p on the RTX 5060, the GPU's time, p50 / p99, two runs each, before -> now:
  with CUDA the desktop at q 100 3.78 / 6.62 -> 3.83 / 6.46 ms, at q 40 3.88 / 7.31 -> 3.85 /
  7.28, scrolling 3.49 / 5.36 -> 3.21 / 4.46, the slides at 8 Mbps p99 6.40 -> 5.85, Minecraft
  at q 100 6.82 / 8.88 -> 6.95 / 8.63; with Vulkan the desktop at q 100 3.65 / 6.38 -> 4.06 /
  7.33, at q 40 3.75 / 6.93 -> 4.07 / 8.02, Minecraft 6.82 / 8.70 -> 7.40 / 9.42: entropy coding
  takes 0.1-0.2 ms more and the loop filter 0.1 (4x4 blocks' edges, and skipped blocks' wider
  filters), which CUDA's faster coding stage offsets. Captured live (a 1080p display on the 5060
  while a picture pans across it, 10 Mbps, 900 frames), from a frame's acquisition to its
  bitstream, p50 / p99: CUDA 3.62-3.76 / 5.11-5.33 -> 3.67-3.69 / 5.24-5.29 ms, Vulkan 3.70-3.77
  / 5.22-5.67 -> 4.05-4.06 / 6.02-6.26.
- Every P frame's bytes change; the streams decode alike in libvpx and FFmpeg. The oracle codes
  some streams' P frames with a random transform size per block.

## 2026-12-06 - M6.7: a P frame's quantizer drops at most 8 a frame

- Measured first: on scrolling, a P frame's quantizer swung 30 to 65 indices from one frame to
  the next. A frame much finer than the one before codes all the moved content's error again, 4
  to 14 times its prediction; the buffer then left the next frame 200 bits, which coded almost
  nothing and pulled the correction factor down, and the frame after it went fine again. libvpx
  as the comparisons run it (screen content, cyclic refresh) never lowers a P frame's quantizer
  more than 8 indices below the last frame's (`vp9_cyclic_refresh_limit_q`, in `adjust_q_cbr`);
  without cyclic refresh libvpx swings the same way.
- For screen content, a P frame after one that coded fresh content now takes a quantizer index at
  most 8 below that frame's. The plan raises the regulation's lower bound, which gives the
  quantizer libvpx's clamp after the window gives, so the GPU's choice needs no change. A frame
  after one that only refined is not held, nor is a key frame.
- BD-rate against the previous build with a one-frame VBV, PSNR-Y / VMAF (negative: fewer bits
  for the same quality):

  | Clip | Now |
  |---|---|
  | Scrolling | -12.2 / -29.1% |
  | Pan | -2.9 / -12.0% |
  | Video in a desktop | -0.2 / -10.5% |
  | Wikipedia | -1.5 / -6.0% |
  | StarCraft II | +1.2 / -4.8% |
  | Desktop animation | -0.4 / -1.8% |
  | IDE | +1.3 / +3.8% |

  Minecraft and Euro Truck Simulator 2 within 0.7%; slides and the still desktop code as before.
  On scrolling the gap to libvpx goes from +24 / +45% to +10 / +15%.
- Frames over a one-frame VBV at 4 Mbps: scrolling 21 -> 15, pan 24 -> 16, desktop animation
  87 -> 60, StarCraft II 43 -> 26, Euro Truck Simulator 2 63 -> 36, Wikipedia 25 -> 17, IDE
  28 -> 18. The largest on scrolling falls from 11.0 to 7.2 times the VBV at 2 Mbps and from 5.8
  to 3.6 at 4 Mbps; on desktop animation it rises from 6.4 to 8.6 at 4 Mbps.
- Motion now runs under its bitrate: at 4 Mbps scrolling 2245 kbps (was 4414), pan 2707 (4034),
  StarCraft II 2775 (3996), video in a desktop 2998 (3484). Frames coming back down 8 indices at
  a time code little until the quantizer passes their reference's, and a one-frame VBV loses
  what they leave. libvpx spends it re-coding a rotating share of blocks at a finer quantizer,
  which vp9e does not do yet. The rate control's synthetic closed loop, at a one-frame VBV, now
  runs up to 11.4% under its bitrate (was 8.6%); its tolerance there is 12%.
- The streams decode alike in libvpx and FFmpeg.

## 2026-12-06 - M6.7: refinement takes its share of frames that change

- Measured first: a still desktop around a playing video stayed coarse for the whole clip. Under
  a bitrate a P frame's changed content took the whole target and refinement only what it left,
  at the frame's quantizer. At 2 Mbps the desktop around the video averaged 22.2 dB while the
  video reached 36.2, where libvpx's cyclic refresh brings both to 31-32.
- While unchanged superblocks wait for refinement, a P frame's changed macroblocks now take their
  quantizer from the target less refinement's demand at it: what every superblock the frame may
  refine would cost, at most three quarters of the target. The demand is found twice from the
  quantizer the whole target gives, as a coarser quantizer lowers it; refinement then spends what
  the changed macroblocks leave, as before. libvpx's cyclic refresh weighs its refreshed segment
  into the base quantizer's estimate the same way. On the GPU the pick kernel's workgroup sums
  the demand; `vp9e_core::rate::pick_frame` makes the same choice.
- A superblock's refinement is priced at the bits of its last coding times the step to the new
  quantizer over that coding's own step. A refinement by a few indices (255 to 253, in a frame
  whose buffer had drained) left a tiny step there and priced the next refinement at many times
  its bits, ahead of every other superblock, which stalled refinement for the rest of a clip. A
  refinement's own step now counts as at least half a fresh coding's at its quantizer.
- A first rule priced the demand once, at the quantizer the whole target gives, and let
  refinement spend at least that: the frame then coded coarser, where some of the superblocks it
  had kept bits for were no longer refinable, and undershot its bitrate by up to a quarter.
- The GPU's choice equals the CPU's on random frames, among them frames whose demand moves the
  quantizer and frames where superblocks would only settle at the floor, on CUDA and every Vulkan
  device.
- Video in a desktop: at 2 Mbps the desktop 29.5 dB (was 22.2), 36.0 by the last frame (was
  23.9), the video 33.5 (was 36.2), at 8% fewer bits; at 4 Mbps the desktop 36.7 (was 31.5), the
  video level. BD-rate against the previous build with a one-frame VBV, PSNR-Y / VMAF (negative:
  fewer bits for the same quality):

  | Clip | Now |
  |---|---|
  | Video in a desktop | -18.7 / -20.8% |
  | Desktop animation | -1.3 / -1.1% |
  | Pan | -1.4 / +0.9% |
  | Scrolling | -0.5 / +1.2% |
  | Wikipedia | -0.7 / +0.9% |
  | IDE | +0.8 / -0.0% |
  | StarCraft II | +0.3 / -0.8% |

  Slides, the still desktop, Minecraft and Euro Truck Simulator 2 code as before. Every clip's
  bitrate stays within 0.92-1.03 of the previous build's.
- The pick kernel takes 18-20 us of a P frame's p50 on the RTX 5060 with CUDA, 2-6 more than
  before; 31-45 on the RX 9060 XT and 56-67 on a Radeon iGPU with Vulkan, up to 19 more.
- Captured live (a 1080p display on the 5060 while a picture pans across it, 10 Mbps, 900
  frames), from a frame's acquisition to its bitstream, p50 / p99: CUDA 3.82-3.84 / 5.09-5.48 ->
  3.70-3.74 / 5.05-5.18 ms, Vulkan 3.84-3.88 / 5.12-5.68 -> 3.69-3.80 / 5.16-5.77. The streams
  decode alike in libvpx and FFmpeg.

## 2026-12-06 - M6.7: forward probability updates

- Measured first: every frame coded its symbols with VP9's default probabilities. With
  probabilities fitted to each frame's own symbols and sent as forward updates in its compressed
  header, P frames would take 3-37% fewer bits, the most on scrolling and pans and the least on
  text. Fitted to the frame before's symbols instead, they save far less: captures alternate
  frames that move with frames that repeat.
- Each frame now counts its symbols per probability on the GPU, chooses the updates that pay by
  libvpx's rules, and codes with them. A probability's new value is searched from its counts'
  own probability back toward the old one; a coefficient context's third node is searched with
  the Pareto tail that follows from it; motion vector probabilities take update_mv's 7-bit odd
  values; and a transform size's coefficient updates are kept only where together they pay for
  all its flags. Three passes follow the tokens: one counts the symbols, one chooses the updates
  (a workgroup per transform size and one for the rest), and one writes the compressed header,
  the workgroup describing each probability's flag and delta and one thread bool-coding them.
  The bool coders read the chosen probabilities from the frame's table. The host writes the
  uncompressed header once the frame is done, with the compressed header's length
  (`vp9e_core::frame::write_uncompressed_header`; `EntropyOutput::frame` returns the whole frame
  in place). A frame whose symbols do not fit the parallel path's room codes with the defaults.
- `vp9e_core` makes the same choice (`updates::choose`) and writes the header with its updates
  (`CompressedHeader::write`, against the context the frame starts from); `Frame::write` counts,
  chooses and codes with the result. The GPU's bytes equal the CPU's on random frames under every
  transform mode and tile layout, on CUDA and every Vulkan device; so does its choice alone,
  from counts as large as a dense frame's.
- At a fixed quantizer the pictures do not change, only the bytes: the regression streams decode
  to the same pictures frame for frame in 9-14% fewer bytes.
- BD-rate against the previous build with a one-frame VBV, PSNR-Y / VMAF (negative: fewer bits
  for the same quality):

  | Clip | Now |
  |---|---|
  | Slides | -10.7 / -10.8% |
  | Still desktop | -10.7 / -10.7% |
  | Wikipedia | -11.5 / -9.1% |
  | IDE | -8.7 / -8.5% |
  | Video in a desktop | -2.3 / -2.4% |
  | Desktop animation | -11.5 / -11.8% |
  | Scrolling | -25.7 / -22.1% |
  | Pan | -29.8 / -27.7% |
  | Euro Truck Simulator 2 | -15.3 / -15.6% |
  | Minecraft | -16.2 / -16.7% |
  | StarCraft II | -16.3 / -17.9% |

  libvpx's realtime mode now needs 12-23% fewer bits than vp9e for the same PSNR-Y on moving
  content, from 20-42%, and as many on the pan; and 30-124% more on still desktops, text and
  slides, from 15-94%.
- P frames at 1080p on the RTX 5060, the GPU's time, p50 / p99, two runs each, before -> now: the
  desktop at q 100 with CUDA 3.50-3.51 / 6.18 -> 3.67-3.68 / 6.41-6.42 ms, with Vulkan 3.48-3.49 /
  6.17-6.18 -> 3.63-3.65 / 6.36-6.37; the scroll with CUDA 3.25-3.26 / 4.74-4.75 -> 3.37 /
  4.95-5.00; Minecraft at q 100 with CUDA 6.65-6.66 / 8.65-8.67 -> 6.80-6.82 / 8.89-8.93; the
  slides at 8 Mbps p50 0.59 -> 0.63. Of a P frame's p50, counting takes 0.01-0.02 ms, choosing
  0.01-0.06 and the header 0.03-0.14, its bool coding on one thread. The header first ran on one
  thread throughout, which waited on each probability it read: 0.1-0.33 ms.
- Captured live (a 1080p display on the 5060 while a picture pans across it, 10 Mbps, 900
  frames), from a frame's acquisition to its bitstream, p50 / p99: CUDA 3.48-3.49 / 4.60-5.17 ->
  3.63-3.64 / 5.14-5.26 ms, Vulkan 3.55-3.60 / 5.60-5.84 -> 3.73-3.77 / 5.82.
- Every frame's bytes change; the streams decode alike in libvpx and FFmpeg.

## 2026-12-05 - M6.7: P frames merge blocks that move together

- Measured first: P frames coded changed content in 16x16 blocks only. Coded in 32x32 blocks
  throughout, the games, scrolling and pans took 8-16% fewer bits for the same quality and text
  and desktops up to 21% more, so the size has to follow the content. Merging the 16x16 blocks
  whose motion search found the same vector merged almost nothing: the search's vectors agree in
  0.1-2% of a game's 32x32 quadrants.
- A pass before the mode decision prices each merge. A quadrant of four 16x16 blocks becomes one
  32x32 block where one of its blocks' search vectors, rounded to a whole sample, predicts the
  quadrant's luma with a sum of absolute differences no larger than the blocks' own vectors do
  plus 48 bits, weighed as the mode decision weighs rate; a superblock of four merged quadrants
  becomes one 64x64 block likewise, at 32 bits. Priced at the vectors' own subsample positions,
  the pass took 0.3-0.9 ms of a P frame for one or two points more compression; at whole samples
  it takes no interpolation. A CPU reference applies the same rule, and a test holds the GPU to
  it on made-up vectors on CUDA and every Vulkan device.
- BD-rate against the previous build with a one-frame VBV, PSNR-Y / VMAF (negative: fewer bits
  for the same quality):

  | Clip | Now |
  |---|---|
  | Slides | -1.2 / -1.3% |
  | Still desktop | +0.5 / -0.3% |
  | Wikipedia | -2.4 / -2.8% |
  | IDE | -0.9 / -1.5% |
  | Video in a desktop | -0.2 / -0.2% |
  | Desktop animation | -3.3 / -6.3% |
  | Scrolling | -11.3 / -15.8% |
  | Pan | -10.6 / -15.2% |
  | Euro Truck Simulator 2 | -14.2 / -21.8% |
  | Minecraft | -12.1 / -17.9% |
  | StarCraft II | -13.4 / -22.2% |

  libvpx's realtime mode now needs 20-42% fewer bits than vp9e for the same PSNR-Y on moving
  content, from 31-48%, and 15-94% more on still desktops, text and slides.
- P frames at 1080p on the RTX 5060, the GPU's time, p50 / p99, two runs each, before -> now: the
  desktop at q 100 with CUDA 3.18 / 6.06 -> 3.54-3.55 / 6.19-6.53 ms, with Vulkan 3.21-3.22 /
  5.86-5.92 -> 3.48-3.58 / 6.16-6.52; the scroll with CUDA 3.31-3.37 / 4.55-5.02 -> 3.27-3.32 /
  4.74-4.85; Minecraft at q 100 with CUDA 6.45-6.46 / 7.78-7.85 -> 6.71-6.74 / 8.66-9.93; the
  slides at 8 Mbps p99 4.59-4.66 -> 5.94-6.68 with CUDA. A merged block that is not skipped codes
  every transform block it holds, and one that turns intra codes them one after another, which
  lengthens the frames that change most. Captured live (a 1080p display on the 5060 while a
  picture pans across it, 10 Mbps, 900 frames), from a frame's acquisition to its bitstream, p50 /
  p99: CUDA 3.37-3.45 / 4.79-4.83 -> 3.49-3.58 / 4.52-4.70 ms, Vulkan 3.45-3.56 / 4.66-5.23 ->
  3.55-3.66 / 4.99-5.57.
- Every P frame's bytes change; the streams decode alike in libvpx and FFmpeg.

## 2026-12-05 - M6.7: P frames code 8x8 transforms

- Measured first: vp9e coded every block of a P frame with the largest transform the block
  allowed, 16x16 for the 16x16 blocks changed content is coded in. Coded with 8x8 transforms, the
  same blocks took fewer bits for the same quality on every clip of the compression report, and
  blocks of other fixed sizes did not come near it. libvpx's realtime mode likewise codes a
  textured residual in 8x8 transforms and keeps the larger ones for flat residuals.
- P frames now allow transforms up to 8x8; key frames keep 32x32. Sessions export the rule
  (`session::tx_mode`), which the command-line encoder's `--check` and the session tests use.
- BD-rate against the previous build with a one-frame VBV, PSNR-Y / VMAF (negative: fewer bits
  for the same quality):

  | Clip | Now |
  |---|---|
  | Slides | -23 / -23% |
  | Still desktop | -21 / -21% |
  | Wikipedia | -29 / -25% |
  | IDE | -25 / -20% |
  | Video in a desktop | -13 / -10% |
  | Desktop animation | -32 / -31% |
  | Scrolling | -31 / -32% |
  | Pan | -37 / -40% |
  | Euro Truck Simulator 2 | -6 / -6% |
  | Minecraft | -6 / -7% |
  | StarCraft II | -17 / -13% |

  Against libvpx's realtime mode vp9e now needs fewer bits for the same PSNR-Y on the still
  desktop, Wikipedia, the IDE and slides (libvpx needs 17%, 27%, 24% and 92% more), and libvpx's
  lead on moving content falls from 55-66% to 31-48%.
- A 16x16 block now codes six transform blocks one after another instead of three. P frames at
  1080p on the RTX 5060, the GPU's time, p50 / p95 / p99, two runs each, before -> now: the
  desktop at q 100 with CUDA 3.37-3.38 / 4.98-5.04 / 5.73-5.78 -> 3.30-3.31 / 5.16-5.17 /
  5.99-6.06 ms, with Vulkan 3.43-3.44 / 5.18-5.59 / 5.94-7.40 -> 3.22-3.27 / 5.29-5.52 /
  5.80-6.91; the slides at 8 Mbps with CUDA 0.66 / 2.69-2.71 / 4.18-4.30 -> 0.66 / 3.25-3.34 /
  4.65-4.82. Fewer bits shorten entropy coding as the transforms lengthen coding. Captured live
  (a 1080p display on the 5060 while a picture pans across it, 10 Mbps, 900 frames), from a
  frame's acquisition to its bitstream, p50 / p99: CUDA 3.31-3.35 / 4.62-4.66 -> 3.35-3.44 /
  4.71 ms, Vulkan 3.45-3.54 / 5.10-5.20 -> 3.41-3.55 / 4.86-5.49, within the runs' spread.
- Every P frame's bytes change; the streams decode alike in libvpx and FFmpeg.

## 2026-12-05 - M6: compression against libvpx and NVENC

- Measured at 1080p, at 2, 4, 8 and 16 Mbps with a one-frame and a one-second VBV, against
  libvpx's VP9 encoder in realtime mode (speed 8, screen tuning, cyclic refresh) and NVENC's
  H.264, HEVC and AV1 encoders (p4, ultra-low-latency tuning, CBR), every frame measured with
  libvmaf. The clips: slides, a still desktop, a desktop with an animation, scrolling text and a
  pan; and from AOM's common test conditions three game recordings (Minecraft, Euro Truck
  Simulator 2 and StarCraft II), an IDE in use and Wikipedia in a browser (both at 30 fps), and,
  composed here, a video player's window over a desktop.
- Each encoder's BD-rate against vp9e with a one-frame VBV, PSNR-Y / VMAF (negative: fewer bits
  than vp9e for the same quality; n/a: the curves do not overlap):

  | Clip | libvpx | NVENC H.264 | NVENC HEVC | NVENC AV1 |
  |---|---|---|---|---|
  | Slides | +26 / +55% | n/a / +85% | n/a / n/a | n/a / +40% |
  | Still desktop | -13 / -18% | +10 / +44% | -16 / +12% | -33 / -14% |
  | Wikipedia | -16 / -23% | -34 / +11% | -44 / -18% | -50 / -40% |
  | IDE | -18 / -20% | -41 / -18% | n/a / -33% | n/a / -47% |
  | Video in a desktop | -33 / -38% | -27 / -5% | -41 / -21% | -53 / -44% |
  | Euro Truck Simulator 2 | -38 / -41% | -33 / -25% | -46 / -43% | -51 / -47% |
  | Minecraft | -47 / -50% | -44 / -39% | -59 / -53% | -63 / -59% |
  | StarCraft II | -54 / -56% | -62 / -55% | -69 / -63% | -72 / -67% |
  | Desktop animation | -55 / -57% | -67 / -56% | -75 / -59% | -79 / -70% |
  | Pan | -64 / -72% | -72 / -66% | -78 / -70% | -82 / -74% |
  | Scrolling | -66 / -71% | -69 / -62% | -76 / -67% | -79 / -71% |

- Text that holds still is where vp9e leads: its refinement brings each slide to a high quality
  within the bitrate. On everything else vp9e needs 1.2 to 3 times the bits libvpx needs for the
  same quality, the least on mostly still text and the most on scrolling and pans. vp9e codes
  every block that changes as a 16x16 block, with the largest transform it allows and four intra
  modes; choosing block and transform sizes is the next work on compression.

## 2026-12-05 - M6.3: AMD compiles the inter coder in a third of the time

- A test run that compiled the inter coder's kernels for the first time on a Radeon integrated
  GPU used 42 GB of RAM. Compiling the SETTLE and RELABEL kernels from SPIR-V took AMD's Vulkan
  driver about 10 GB and 13 s each, and it compiles for each program until that program has
  cached the result, so seven tests starting at once compiled them seven times over.
- Measured variant by variant: every lookup in a small constant array indexed by the block size,
  two in each of the four motion vector clamps the candidate search makes, cost the compiler
  about 2.5 GB and 3 s.
- The block sizes' widths and heights are now packed into two constants and shifted out. SETTLE
  compiles in 2.3 s with 0.5 GB, RELABEL in 2.4 s with 0.45 GB, and all 27 kernels in 12.3 s on
  the Radeon, from 34-35 s. The same tests at once now peak at 3.2 GB. The streams are unchanged.

## 2026-12-05 - M6.3: a P frame's intra blocks are coded as soon as their neighbours are

- Measured first: on the RTX 5060 the slowest P frames of the desktop clips were one content
  change, 1400-1800 intra 16x16 blocks, and coding those blocks took 4-4.8 ms of each. They were
  coded in fixed rounds of the blocks whose neighbours were coded, then one anti-diagonal of
  superblocks at a time, each superblock's blocks one after another, about 13 us each.
- Now a short pass counts, for each intra block, the intra blocks it predicts from (above, to
  the left within its tile, and above left) and queues those with none. One dispatch of 256
  workgroups then takes blocks from the queue, codes each, and counts down the blocks that read
  it, queueing every block whose count reaches zero. A frame's intra blocks now take as long as
  their longest chain of blocks that each read the one before.
- A workgroup reads the edges other workgroups of the same dispatch reconstructed with atomic
  loads: with plain loads, Vulkan on NVIDIA read samples from stale cache lines. Key frames, and
  the mode decision that weighs intra against inter from the source, keep plain loads.
- Every wait for a block is bounded. A wait that runs out, or a count that disagrees, sets a
  status word, and the frame is then replaced as a frame over the size cap is. No test or run has
  set it. The replacement kernel is tested on every device for each status bit, and the inter
  tests check the status after every P frame.
- The streams are unchanged.
- P frames at 1080p, the GPU's time, p50 / p95 / p99, before -> now, two runs each on the 5060:

  | | CUDA | Vulkan |
  |---|---|---|
  | Desktop, q 100 | 3.53-3.63 / 6.12-6.14 / 9.09-9.35 -> 3.25-3.34 / 5.11-5.18 / 5.57-5.75 ms | 3.77-3.81 / 6.22-6.40 / 9.15-9.31 -> 3.40-3.52 / 5.25-5.69 / 5.69-6.42 |
  | Desktop, q 40 | 3.73-3.83 / 9.77-9.98 / 10.24-10.27 -> 3.55 / 6.04-6.21 / 6.38-6.39 | 3.92-4.07 / 9.78-10.20 / 9.95-11.16 -> 3.60-3.63 / 6.19-6.25 / 6.39-6.53 |
  | Scrolling, q 100 | 3.51-3.61 / 4.58-4.83 / 4.76-5.04 -> 3.47-3.49 / 4.44 / 4.77-4.80 | 3.61-3.71 / 4.81-4.85 / 5.10-5.29 -> 3.44-3.46 / 4.34-4.38 / 4.65-4.80 |
  | Slides, 8 Mbps | 0.67-0.75 / 3.92-4.08 / 6.39-6.46 -> 0.66-0.67 / 2.64-2.73 / 4.36-4.51 | 0.66-0.67 / 3.97-3.98 / 6.12-6.13 -> 0.58-0.59 / 2.63-2.75 / 4.18 |

  One run each, the desktop at q 100: Intel Arc A380 16.82 / 29.13 / 38.81 -> 15.79 / 25.42 /
  28.25 ms, the Radeon integrated GPU 53.31 / 95.61 / 118.81 -> 50.34 / 88.61 / 104.26.
- Live, capturing a 1080p display rendered on the 5060 while a picture pans across it, at 10 Mbps
  for 900 frames, two runs each: from a frame's acquisition to its bitstream, p50 / p95 / p99,
  CUDA 3.65-3.71 / 5.63-6.05 / 7.64-7.78 -> 3.24-3.35 / 4.14-4.24 / 4.62-4.80 ms, Vulkan
  3.78-3.86 / 5.49-6.09 / 7.37-7.79 -> 3.48-3.53 / 4.39-4.47 / 5.13-5.24.

## 2026-12-04 - M6.6: CUDA frames run as graphs

- Measured first: on the RTX 5060 a 1080p P frame took about 0.9 ms longer with CUDA than with
  Vulkan, nearly all of it in chains of short kernels that each wait for the one before. Holding
  the stream until all of a frame's work was recorded changed nothing, so the host's launch rate
  was not the cost: launching each kernel on its own was. The same work replayed as a CUDA graph
  took the GPU as long as on Vulkan.
- The CUDA runtime now captures each batch's work into a graph, on a stream of its own, and
  launches it at submit as one executable graph. It keeps an executable graph for each shape of
  batch: the kinds of its operations, in order, and a texture copy's parameters, which the driver
  cannot update. A batch of a known shape updates that graph, in about 30 us against about 150 to
  make one. A session makes a few at its start, and one for each input texture and frame slot
  when it takes textures; from then on it updates them.
- Recording a frame now costs the host about 0.25 ms (capture, update and launch), against
  0.6-1.3 ms of launches before.
- On both runtimes a batch's work now starts when it is submitted, and a batch dropped before it
  is submitted runs nothing. The streams are unchanged.
- P frames at 1080p on the 5060 with CUDA, two runs each, before -> now. Coding files, the host's
  time from encode to lock (it includes the file encoder's readback), p50 / p95 / p99, and the
  GPU's time at p50:

  | | Host | GPU |
  |---|---|---|
  | Desktop, q 100 | 4.84-4.99 / 7.29-7.39 / 10.28-10.57 -> 4.51-4.57 / 6.98-7.21 / 10.09-10.72 ms | 4.05-4.19 -> 3.57-3.65 |
  | Desktop, q 40 | 5.06-5.16 / 10.99-11.29 / 11.41-11.49 -> 4.76 / 10.89-10.93 / 11.12-11.18 | 4.28-4.39 -> 3.84-3.85 |
  | Scrolling, q 100 | 4.77-4.91 / 5.74-5.91 / 5.97-6.16 -> 4.56-4.57 / 5.60-5.67 / 6.32-6.40 | 3.98-4.11 -> 3.64 |
  | Slides, 8 Mbps | 2.14-2.24 / 5.10-5.20 / 7.59-7.88 -> 1.65-1.66 / 4.97-5.01 / 7.40-7.63 | 1.37-1.46 -> 0.75 |

  The scrolling clip has 59 P frames, so its p99 is its first one, which makes the P frames'
  executable graph (about 0.4 ms, once a session).
- Live, capturing a 1080p display rendered on the 5060 while a picture pans across it, at 10 Mbps
  for 900 frames: from a frame's acquisition to its bitstream, p50 / p95 / p99, 4.15-4.21 /
  5.98-6.30 / 8.01-9.21 ms -> 3.64-3.66 / 6.07-6.24 / 8.28-9.50, the GPU's time at p50 3.86-3.89
  -> 3.29. Each run made 6 to 12 executable graphs. The tails follow each run's frames, which
  differ from run to run.

## 2026-12-04 - M6.3: a kernel for each inter pass

- Measured first: the inter coder was one kernel for its seven passes, so every pass ran with
  what the heaviest of them needed: 255 registers, 17 KB of shared memory and a 128-byte stack,
  about five 32-thread workgroups at a time on each of the RTX 5060's multiprocessors. Weighing
  each block's candidate vectors needs 64 registers and 8 KB, choosing among them 56 registers
  and no shared memory.
- Each pass is now a kernel of its own, compiled from the same code with the pass fixed, so that
  it takes only what it needs. The code inside each pass is unchanged, and so are the streams.
  On the 5060 with CUDA, weighing candidates takes 305 us of a desktop P frame, against 414,
  choosing vectors 225 against 457, and relabelling 39 against 76; on the Arc A380 the coding
  stage takes half the time it did.
- The coding stage, p50 / p95 / p99 of P frames at 1080p, before and now, measured with a
  timestamp after every dispatch:

  | | RTX 5060, CUDA | RTX 5060, Vulkan | Arc A380 | Radeon iGPU |
  |---|---|---|---|---|
  | Desktop, q 100 | 2.71 / 5.14 / 8.37 -> 2.25 / 4.30 / 7.36 ms | 2.41 / 4.63 / 7.54 -> 2.02 / 4.50 / 6.70 | 22.8 / 43.0 / 55.1 -> 11.0 / 22.0 / 31.0 | 50.1 / 83.0 / 99.4 -> 30.0 / 54.4 / 69.6 |
  | Desktop, q 40 | 2.76 / 8.61 / 9.24 -> 2.27 / 7.34 / 7.59 | 2.37 / 7.63 / 8.23 -> 1.99 / 7.29 / 7.40 | 24.1 / 50.0 / 57.0 -> 11.8 / 29.3 / 32.2 | 53.7 / 90.0 / 102 -> 34.3 / 65.1 / 71.5 |
  | Scrolling, q 100 | 2.72 / 3.76 / 3.91 -> 1.99 / 2.69 / 2.75 | 2.45 / 3.34 / 3.67 -> 1.75 / 2.48 / 2.64 | 27.7 / 37.1 / 40.8 -> 11.7 / 16.4 / 18.9 | 68.3 / 90.4 / 100 -> 35.3 / 50.8 / 58.3 |
  | Slides, 8 Mbps | 0.86 / 3.31 / 5.44 -> 0.87 / 2.66 / 4.71 | 0.49 / 2.74 / 4.54 -> 0.47 / 2.47 / 4.28 | 2.02 / 15.2 / 31.3 -> 1.55 / 10.2 / 19.5 | 6.40 / 32.0 / 61.7 -> 5.58 / 25.6 / 47.3 |

- The first session after an install or a driver update compiles the kernels from SPIR-V: the
  5060 now takes 2.1 s over the inter kernels, against 2.9, and the Arc 5.7 against 8.7, but the
  Radeon iGPU about 30 s against 5, two of the small passes taking 12 s each there. Later sessions
  load them from the driver's cache.
- Checked: on every runtime and device every frame matches the CPU reference encoder and codes
  the same stream as before.

## 2026-12-04 - M6.5, step 3: the fractional refinements read their samples once

- The search refines each block's vector to half, quarter and eighth samples, each time weighing
  the eight vectors around the best so far with the frame's 8-tap interpolation filter. Its
  horizontal pass read the previous frame's sample under each tap from memory through a clamp to
  the picture, and the tap itself from memory, for every value it filtered: about 9,200 reads for
  some 600 distinct samples.
- Each refinement now reads those samples into the workgroup's shared memory once, with the same
  clamps, and the taps once for each column or row offset; the block's source samples are read
  once for all three refinements. The eight candidates are walked as the 3x3 square around the
  vector with its centre left out, the order they had, so every index is known when the kernel
  is compiled. The sums and the choices are as before, so the vectors and streams are the same.
- The search stage, p50 / p95 / p99 of P frames at 1080p, before and now:

  | | RTX 5060, CUDA | RTX 5060, Vulkan | Arc A380 | Radeon iGPU |
  |---|---|---|---|---|
  | Desktop, q 100 | 0.62 / 0.86 / 1.10 -> 0.55 / 0.76 / 0.98 ms | 0.62 / 0.71 / 1.22 -> 0.53 / 0.60 / 1.03 | 3.14 / 3.59 / 5.72 -> 2.35 / 2.67 / 4.23 | 17.0 / 19.6 / 31.3 -> 13.1 / 15.1 / 24.0 |
  | Desktop, q 40 | 0.61 / 0.96 / 1.16 -> 0.54 / 0.83 / 1.01 | 0.62 / 0.99 / 1.18 -> 0.52 / 0.84 / 1.00 | 3.13 / 5.61 / 6.26 -> 2.31 / 3.69 / 4.46 | 16.8 / 27.5 / 33.2 -> 13.0 / 21.1 / 25.4 |
  | Scrolling, q 100 | 1.09 / 1.25 / 1.29 -> 0.94 / 1.20 / 1.22 | 1.09 / 1.30 / 1.33 -> 0.92 / 1.07 / 1.11 | 5.54 / 6.36 / 6.41 -> 4.11 / 4.71 / 4.77 | 30.4 / 35.1 / 36.0 -> 23.3 / 26.8 / 27.5 |
  | Slides, 8 Mbps | 0.07 / 0.52 / 1.23 -> 0.06 / 0.46 / 1.10 | 0.04 / 0.53 / 1.27 -> 0.05 / 0.45 / 1.07 | 0.19 / 2.66 / 6.46 -> 0.19 / 2.00 / 4.78 | 0.46 / 14.4 / 36.0 -> 0.46 / 11.1 / 27.5 |

  The search takes about 2.1 us for each superblock it searches on the 5060, 9.2 on the Arc and
  54 on the Radeon.
- Checked: on every runtime and device the search finds the known vectors of shifted pictures
  and the same vectors as every other runtime, and every frame codes the same stream as before.
  7 deliberate errors in the refinements each make the checks fail.

## 2026-12-04 - M6.5, step 2: the motion search reads its quarter-size samples once

- Measured first: on the RTX 5060 the motion search takes about 5.5 us for each superblock it
  searches, static ones costing nothing, and three quarters of that is the exhaustive search at a
  quarter of the size: every vector within 16 quarter-size samples, 1089 for each 16x16 block,
  each summing 64 absolute differences, and each difference read both of its samples from memory
  through a clamp to the picture. The fractional refinements take most of the rest.
- Each block now reads the 8x8 window of its source and the 40x40 of the previous frame that its
  vectors reach into the workgroup's shared memory once, with the same clamps, and sums every
  vector's differences from there. The vectors, the order they are weighed in and the ties are
  as before, so the vectors and the streams are the same. The fractional refinements' rows use
  the same memory, so a workgroup's shared memory stays as it was.
- The search stage, p50 / p95 / p99 of P frames at 1080p, before and now:

  | | RTX 5060, CUDA | RTX 5060, Vulkan | Arc A380 | Radeon iGPU |
  |---|---|---|---|---|
  | Desktop, q 100 | 1.38 / 1.60 / 2.50 -> 0.62 / 0.78 / 1.18 ms | 1.32 / 1.54 / 2.56 -> 0.62 / 0.71 / 1.24 | 8.78 / 10.3 / 16.6 -> 3.14 / 3.59 / 5.66 | 26.9 / 31.2 / 50.0 -> 16.9 / 19.6 / 31.3 |
  | Desktop, q 40 | 1.38 / 2.40 / 2.62 -> 0.62 / 0.97 / 1.18 | 1.31 / 2.29 / 2.54 -> 0.62 / 0.99 / 1.23 | 8.80 / 13.9 / 16.8 -> 3.11 / 5.01 / 6.02 | 26.7 / 43.9 / 53.1 -> 16.8 / 27.5 / 33.2 |
  | Scrolling, q 100 | 2.47 / 2.97 / 3.01 -> 1.09 / 1.23 / 1.40 | 2.41 / 2.73 / 2.88 -> 1.10 / 1.32 / 1.34 | 15.8 / 18.7 / 19.2 -> 5.55 / 6.37 / 6.49 | 48.6 / 56.0 / 57.4 -> 30.4 / 35.1 / 36.0 |
  | Slides, 8 Mbps | 0.07 / 1.14 / 2.81 -> 0.06 / 0.53 / 1.25 | 0.04 / 1.12 / 2.74 -> 0.04 / 0.53 / 1.27 | 0.20 / 7.31 / 18.4 -> 0.19 / 2.66 / 6.48 | 0.38 / 22.8 / 57.4 -> 0.46 / 14.4 / 36.0 |

  The search now takes about 2.4 us for each superblock it searches on the 5060, 12.6 on the Arc
  and 71 on the Radeon. On the Radeon a still slide's early returns take a little longer, the
  search's workgroups holding more registers.
- Checked: on every runtime and device the search finds the known vectors of shifted pictures
  and the same vectors as every other runtime, and every frame codes the same stream as before.
  6 deliberate errors in the window each make the checks fail.

## 2026-12-04 - `capture` raises the system timer's resolution

- While refinement is pending, `vp9e-cli capture` waits at most a frame interval for a new
  desktop frame and otherwise codes the last one again. A wait that times out ends on the
  system's tick, about 15.6 ms unless the process asks for less, so a 17 ms wait for a still
  desktop lasted 31.5, and refinement frames came 31.5 ms apart with CUDA where they should come
  19.5 apart: the interval and the frame's coding. The command now raises the timer's resolution
  to a millisecond while it runs, and tells Windows 11 to keep honouring that for a console
  without a window of its own, which it otherwise stops doing.
- Measured first: the encoder's own waits end when the GPU signals, never on a timeout. The time
  from submitting a frame to having its bytes, beyond the GPU's own time, is the same at the
  default resolution and at a millisecond on every runtime and device, so the library leaves the
  process's timer resolution to the application.

## 2026-12-04 - M6.3: a narrower barrier between Vulkan operations

- Measured first: Vulkan seemed to spend 2.6 times CUDA's time choosing and predicting the intra
  blocks again once the inter blocks are coded. It does not. On NVIDIA's driver a timestamp
  written after a dispatch can come before the dispatch's work is done, so the end of the pass
  that codes the inter blocks showed up in the next span. With a memory barrier before every
  timestamp, those intra rounds take 0.8 times CUDA's time.
- What Vulkan does pay for is the barrier the runtime records before every operation, which named
  every command and all memory: on the RTX 5060 about 4.1 us for each dispatch of a chain in which
  every dispatch waits for the one before. The barrier now names what the runtime records,
  dispatches and buffer and texture copies: the compute and transfer stages and their reads and
  writes. Such a dispatch now costs about 1.2 us.
- It names the shader accesses Vulkan 1.0 already had, `SHADER_WRITE` and `SHADER_READ`, rather
  than the storage-buffer bits that the specification makes their equals: the Arc A380's driver
  makes no shader writes available to a barrier that names only `SHADER_STORAGE_WRITE`, and its
  entropy coder then read stale data under a bitrate.
- P frames at 1080p, every stage, p50 / p95 / p99 before and now:

  | | RTX 5060, Vulkan | Arc A380 | Radeon iGPU |
  |---|---|---|---|
  | Desktop, q 100 | 5.29 / 8.03 / 10.8 -> 4.91 / 7.86 / 10.3 ms | 35.3 / 58.2 / 70.5 -> 35.0 / 57.8 / 71.4 | 86.9 / 141 / 163 -> 86.9 / 141 / 163 |
  | Desktop, q 40 | 5.47 / 11.6 / 11.9 -> 5.10 / 11.2 / 11.3 | 37.1 / 66.0 / 72.6 -> 36.4 / 65.8 / 73.2 | 95.3 / 174 / 185 -> 95.4 / 174 / 184 |
  | Scrolling, q 100 | 6.07 / 7.65 / 7.91 -> 5.67 / 7.28 / 7.58 | 47.2 / 60.2 / 64.4 -> 47.0 / 59.7 / 63.9 | 124 / 160 / 177 -> 124 / 160 / 177 |
  | Slides, 8 Mbps | 1.14 / 5.17 / 8.24 -> 0.68 / 4.72 / 7.84 | 3.42 / 26.2 / 51.0 -> 3.30 / 26.1 / 50.9 | 9.59 / 60.3 / 132 -> 9.42 / 60.1 / 131 |

  Most of the gain is in chains of short dispatches: on the 5060 a slide's loop filter takes 0.06
  ms at the median, against 0.26, and its coding stage 0.29 against 0.49.
- Checked: on every runtime and device every frame matches the CPU reference encoder, under a
  bitrate too, and codes the same stream as before; Vulkan's streams are CUDA's byte for byte,
  and libvpx and FFmpeg decode them to the same frames.

## 2026-12-04 - M6.3, step 6: the intra modes and the quantizer in registers

- The kernels that code blocks still indexed a few small arrays by values known only at run
  time, which puts them in local memory: the four intra modes' costs and list, in loops, and the
  quantizer's DC and AC values, by coefficient. The loops are now unrolled and the quantizer picks
  DC or AC by a constant index, with the same arithmetic. The intra coder's stack went from 24
  bytes a thread to none, the inter coder's from 192 to 128. Reconstructions and streams are as
  before.
- On the Radeon iGPU deciding and coding a desktop P frame's inter blocks takes 16.7 ms at the
  median, against 18.8, and the coding stage 50.0 / 83.5 / 99.6 ms at p50 / p95 / p99 against
  51.7 / 86.6 / 103. The RTX 5060, on both runtimes, and the Arc A380 are unchanged within the
  noise between runs.
- Checked: on every runtime and device the transforms match the CPU reference, every frame of
  the test streams matches the CPU reference encoder, and every frame codes the same stream as
  before.

## 2026-12-04 - M6.3, step 5: the transforms specialized by size

- Measured first: in a desktop P frame's coding stage on the RTX 5060, the transforms were most of
  the time spent deciding and coding inter blocks with CUDA (871 of 1086 us, against 365 of 578
  with Vulkan), and half of every step of the chains of intra blocks that set the frame's p99, on
  both runtimes. The forward and inverse transforms took the transform size as a value known
  only at run time, so their arrays went to local memory.
- Each transform size now has its own forward and inverse path, its loops unrolled and every
  array index a constant, with the same arithmetic in the same order: libvpx's forward
  transforms and the specification's inverse butterflies. The kernels that code blocks keep the
  transforms in registers: the intra coder's stack went from 408 bytes a thread to 24, the inter
  coder's from 816 to 192. Reconstructions and streams are as before.
- The coding stage, p50 / p95 / p99 of P frames at 1080p, before and now:

  | | RTX 5060, CUDA | RTX 5060, Vulkan | Arc A380 | Radeon iGPU |
  |---|---|---|---|---|
  | Desktop, q 100 | 3.35 / 7.48 / 13.4 -> 2.82 / 5.32 / 8.72 ms | 3.08 / 7.29 / 11.4 -> 2.48 / 5.26 / 7.33 | 29.8 / 62.1 / 80.1 -> 22.8 / 43.2 / 55.8 | 102 / 195 / 226 -> 51.7 / 86.6 / 103 |
  | Desktop, q 40 | 3.71 / 14.4 / 14.9 -> 3.07 / 8.95 / 10.2 | 3.27 / 12.2 / 12.5 -> 2.43 / 7.48 / 7.82 | 33.7 / 79.3 / 85.1 -> 24.1 / 49.1 / 55.9 | 125 / 212 / 235 -> 55.3 / 91.4 / 105 |
  | Scrolling, q 100 | 2.93 / 4.74 / 5.10 -> 2.97 / 3.94 / 4.42 | 2.80 / 4.45 / 5.07 -> 2.36 / 3.39 / 3.45 | 33.9 / 47.5 / 54.6 -> 27.5 / 36.5 / 40.2 | 121 / 188 / 228 -> 68.9 / 91.2 / 102 |
  | Slides, 8 Mbps | 0.87 / 3.76 / 6.93 -> 0.88 / 3.36 / 5.77 | 0.51 / 3.73 / 6.75 -> 0.51 / 2.63 / 4.59 | 4.09 / 23.1 / 45.7 -> 2.00 / 15.3 / 31.2 | 7.15 / 71.3 / 153 -> 6.26 / 32.0 / 62.2 |

  Deciding and coding inter blocks takes 643 us at the median on CUDA and 396 on Vulkan, against
  1090 and 579. CUDA's inter coder is at its register limit and spills a little, and its other
  passes take a few percent longer; on scrolling that offsets the gain at the median.
- Checked: on every runtime and device the forward and inverse transforms match the CPU reference
  for every size and type, with the halvings that keep the inverse in range, and every frame
  codes the same stream as before. 7 deliberate errors in the specialization each make the tests
  fail.

## 2026-12-04 - M6.4, step 2c: the loop filter's planes side by side

- The loop filter filters each superblock's luma, U and V in workgroups of their own, side by
  side, where one workgroup filtered them one after another: no plane's filters touch another
  plane. On the RTX 5060 a diagonal of superblocks takes about 10.3 us once one is coded, against
  18.5. Reconstructions and streams are as before.
- The filter stage, p50 / p95 / p99 of P frames at 1080p, before and now:

  | | RTX 5060, CUDA | RTX 5060, Vulkan | Arc A380 | Radeon iGPU |
  |---|---|---|---|---|
  | Desktop, q 100 | 1.04 / 1.22 / 1.34 -> 0.71 / 0.84 / 0.91 ms | 0.95 / 1.15 / 1.20 -> 0.58 / 0.75 / 0.86 | 2.21 / 2.41 / 2.94 -> 1.31 / 1.38 / 1.85 | 2.32 / 2.51 / 3.42 -> 1.89 / 2.04 / 2.97 |
  | Desktop, q 40 | 1.03 / 1.21 / 1.23 -> 0.73 / 0.83 / 0.89 | 0.96 / 1.23 / 1.27 -> 0.59 / 0.72 / 0.76 | 2.16 / 2.92 / 2.97 -> 1.28 / 1.80 / 1.89 | 2.31 / 3.22 / 3.64 -> 1.86 / 2.69 / 3.14 |
  | Scrolling, q 100 | 1.14 / 1.35 / 1.37 -> 0.76 / 0.84 / 0.88 | 1.15 / 1.32 / 1.39 -> 0.66 / 0.82 / 0.84 | 2.76 / 2.94 / 2.94 -> 1.76 / 1.89 / 1.89 | 3.37 / 3.71 / 3.77 -> 2.90 / 3.24 / 3.31 |
  | Slides, 8 Mbps | 0.65 / 1.00 / 1.21 -> 0.65 / 0.79 / 0.97 | 0.27 / 0.88 / 1.22 -> 0.27 / 0.55 / 0.73 | 0.16 / 1.95 / 2.95 -> 0.16 / 1.20 / 1.93 | 0.38 / 2.02 / 3.83 -> 0.42 / 1.61 / 3.35 |

  Still frames keep their time, but on the Radeon iGPU, with its 2 compute units, where three
  workgroups per superblock now return at once instead of one.
- Checked: on every runtime and device the GPU filters every sample as the CPU reference does,
  and codes the same streams as before. A third workgroup filtering U again instead of V, and
  dispatches only two planes high, each make the tests fail.

## 2026-12-04 - M6.4, step 2b: the loop filter decides every edge first

- A new kernel, `loop_filter_edges`, decides the filter at every edge point of every superblock
  at once, before the wavefront: each point's level and filter size by the specification's
  rules, one byte for the rows of an 8x8 unit across a vertical edge or its columns across a
  horizontal one, and whether any point of the superblock filters. The wavefront reads its
  superblock's decisions instead of working each point out from the mode-info grid, and a
  superblock where nothing filters, as a static one, returns at once. Reconstructions and
  streams are as before.
- The filter stage, p50 / p95 / p99 of P frames at 1080p, before and now:

  | | RTX 5060, CUDA | RTX 5060, Vulkan | Arc A380 | Radeon iGPU |
  |---|---|---|---|---|
  | Desktop, q 100 | 1.79 / 1.91 / 1.99 -> 1.03 / 1.16 / 1.24 ms | 1.84 / 2.04 / 2.10 -> 0.94 / 1.13 / 1.26 | 4.53 / 4.57 / 4.80 -> 2.21 / 2.41 / 2.94 | 6.26 / 6.57 / 6.76 -> 2.32 / 2.51 / 3.42 |
  | Desktop, q 40 | 1.80 / 2.01 / 2.15 -> 1.04 / 1.24 / 1.31 | 1.88 / 2.12 / 2.17 -> 0.95 / 1.21 / 1.26 | 4.52 / 4.80 / 4.83 -> 2.16 / 2.92 / 2.97 | 6.27 / 6.73 / 6.86 -> 2.31 / 3.22 / 3.64 |
  | Scrolling, q 100 | 1.87 / 1.90 / 2.18 -> 1.14 / 1.28 / 1.34 | 1.90 / 2.02 / 2.05 -> 1.15 / 1.25 / 1.30 | 4.75 / 4.82 / 4.82 -> 2.76 / 2.94 / 2.94 | 6.68 / 6.83 / 6.86 -> 3.37 / 3.71 / 3.77 |
  | Slides, 8 Mbps | 1.45 / 1.74 / 1.93 -> 0.64 / 1.00 / 1.21 | 1.50 / 1.83 / 1.98 -> 0.27 / 0.88 / 1.22 | 3.65 / 4.41 / 4.83 -> 0.16 / 1.95 / 2.95 | 5.70 / 6.18 / 6.90 -> 0.38 / 2.02 / 3.83 |

  On the RTX 5060 a diagonal of superblocks takes 4 us while every superblock on it is static and
  about 18.5 us once one is coded, against 25 and 31 us. A still frame's filter is now the 62
  dispatches alone: 0.27 ms with Vulkan, and 0.63 ms with CUDA, where the GPU waits for each
  launch. The Arc's still frames take 0.16 ms, against 2.94 before step 2a.
- Checked: on every runtime and device the GPU filters every sample as the CPU reference does,
  with superblocks that filter nothing beside ones that filter into them, and codes the same
  streams as before. 10 deliberate errors in the decisions and their use each make the tests
  fail.

## 2026-12-04 - M6.4, step 2a: the loop filter's samples in registers

- Measured first: the loop filter runs one dispatch per diagonal of superblocks, 62 at 1080p,
  and each takes the time of one workgroup. On the RTX 5060 a diagonal took about 25 us while
  every superblock on it was static and, once one was coded, 66 to 80 us on CUDA and 150 to 225
  us on Vulkan, whatever their number. Of a desktop P frame's 3.85 ms on CUDA, the dispatches
  took 0.59, loading and storing the samples 0.13, choosing each edge's filter 0.92 and filtering
  2.2; on Vulkan, filtering took 7.1 of 8.7 ms. The same work in a single dispatch takes 0.27 ms.
- Filtering now keeps each sample of an edge in a variable of its own and writes out the wide
  filters' sums, where it gathered the samples into arrays and added up the taps in loops. Both
  compilers kept those arrays in local memory, and on the RTX 5060 Vulkan paid three times what
  CUDA did for them. A coded diagonal now takes about 31 us on either runtime. Reconstructions
  and streams are as before.
- The filter stage, p50 / p95 / p99 of P frames at 1080p, before and now:

  | | RTX 5060, CUDA | RTX 5060, Vulkan | Arc A380 | Radeon iGPU |
  |---|---|---|---|---|
  | Desktop, q 100 | 3.86 / 4.12 / 4.61 -> 1.78 / 1.85 / 1.91 ms | 8.71 / 9.07 / 11.2 -> 1.85 / 2.01 / 2.07 | 12.4 / 12.9 / 15.7 -> 4.53 / 4.57 / 4.80 | 17.1 / 19.4 / 24.8 -> 6.26 / 6.57 / 6.76 |
  | Desktop, q 40 | 3.81 / 4.59 / 4.74 -> 1.79 / 1.93 / 1.95 | 8.66 / 11.2 / 11.5 -> 1.88 / 1.99 / 2.02 | 12.3 / 15.7 / 16.3 -> 4.52 / 4.80 / 4.83 | 18.2 / 25.3 / 27.9 -> 6.27 / 6.73 / 6.86 |
  | Scrolling, q 100 | 4.54 / 4.74 / 4.79 -> 1.87 / 2.02 / 2.02 | 11.2 / 11.6 / 11.6 -> 1.89 / 2.00 / 2.03 | 15.8 / 16.4 / 16.4 -> 4.75 / 4.82 / 4.82 | 25.9 / 27.9 / 28.4 -> 6.68 / 6.83 / 6.86 |
  | Slides, 8 Mbps | 1.60 / 3.73 / 4.86 -> 1.44 / 1.74 / 1.90 | 1.51 / 8.28 / 11.9 -> 1.50 / 1.82 / 1.98 | 2.94 / 12.0 / 17.1 -> 3.65 / 4.41 / 4.83 | 5.94 / 17.4 / 34.1 -> 5.70 / 6.18 / 6.90 |

  Still frames filter nothing, so they keep most of their time: on the RTX 5060 1.4 to 1.5 ms,
  the dispatches and the choice of every superblock's edge filters. On the Arc a diagonal of
  static superblocks takes 57 us instead of 45, which makes its still frames 0.7 ms slower.
- Checked: on every runtime and device the GPU filters every sample as the CPU reference does,
  and codes the same streams as before. 12 deliberate errors in the new arithmetic each make the
  tests fail.

## 2026-12-04 - M6.3, step 3: prediction filters each row once; intra blocks in rounds

- Inter prediction filters separably: the horizontal 8-tap pass runs once for each row a tile of
  up to 32x16 samples reads, into shared memory, and the vertical pass reads it there, where
  each predicted sample used to run the horizontal pass over its own eight rows. The motion
  search's half-, quarter- and eighth-sample rings do the same: their eight candidates take three
  column offsets, so the horizontal pass runs three times, over every row the ring reads.
  Predictions, vectors and streams are as before.
- Intra blocks of P frames are coded in 12 rounds, each round coding every intra block whose
  neighbours above, to the left and above left are already coded; what longer chains leave is
  coded one anti-diagonal of superblocks at a time, as all of them were. A chain of intra blocks
  now waits only for its own length, not for every superblock before it on the anti-diagonals.
- The search stage, p50 / p95 / p99 of P frames at 1080p, before and now:

  | | RTX 5060, CUDA | RTX 5060, Vulkan | Arc A380 | Radeon iGPU |
  |---|---|---|---|---|
  | Desktop, q 100 | 2.35 / 2.9 / 4.4 -> 1.37 / 1.7 / 2.5 ms | 2.44 / 2.9 / 4.7 -> 1.25 / 1.4 / 2.3 | 13.9 / 16 / 26 -> 9.0 / 10 / 17 | 62 / 72 / 115 -> 27 / 31 / 50 |
  | Scrolling, q 100 | 4.22 / 5.0 / 5.0 -> 2.48 / 2.9 / 3.0 | 4.69 / 5.4 / 5.4 -> 2.35 / 2.8 / 2.9 | 24.9 / 29 / 30 -> 17.3 / 20 / 20 | 112 / 129 / 132 -> 49 / 56 / 57 |

- The coding stage, likewise:

  | | RTX 5060, CUDA | RTX 5060, Vulkan | Arc A380 | Radeon iGPU |
  |---|---|---|---|---|
  | Desktop, q 100 | 5.2 / 10 / 16 -> 3.4 / 8.0 / 15 ms | 5.0 / 9.9 / 14 -> 3.3 / 7.2 / 12 | 43 / 96 / 120 -> 30 / 60 / 81 | 119 / 253 / 286 -> 102 / 196 / 227 |
  | Desktop, q 40 | 5.5 / 17 / 18 -> 3.6 / 15 / 16 | 5.1 / 14 / 16 -> 3.3 / 13 / 13 | 47 / 102 / 122 -> 37 / 86 / 94 | 140 / 262 / 291 -> 125 / 213 / 236 |
  | Scrolling, q 100 | 3.6 / 6.1 / 7.4 -> 3.0 / 5.1 / 5.3 | 3.5 / 6.0 / 6.7 -> 3.0 / 5.1 / 5.5 | 37 / 57 / 70 -> 36 / 51 / 58 | 122 / 194 / 244 -> 122 / 188 / 228 |
  | Slides, 8 Mbps | 0.52 / 6.5 / 10 -> 0.62 / 3.6 / 7.4 | 0.45 / 5.7 / 8.7 -> 0.48 / 3.6 / 6.4 | 2.5 / 33 / 51 -> 4.2 / 25 / 49 | 7.1 / 71 / 149 -> 7.1 / 73 / 159 |

  The rounds cost about 6 us each where no intra block is waiting, more where dispatches are
  dear: a still slide's P frame takes 0.03 to 0.1 ms more on the RTX 5060, 1.7 more on the Arc. The longest chains, as a
  slide change brings, still go through the anti-diagonals, and each of their blocks is coded by
  one 32-thread workgroup at a time.
- Streams are byte for byte as before.

## 2026-12-03 - M6.3, step 2: P frames decide and code every superblock at once

- The GPU no longer decides and codes P frames one anti-diagonal of superblocks at a time, each
  block from the final choices of the blocks above and to its left. Every block weighs its
  candidate vectors at once: zero, the motion search's vectors of the block and of the 16x16
  blocks above and to its left, the two vectors the search found most often in the 3x3
  superblocks around it, and the previous frame's vector there, each by the sum of absolute
  differences of its luma prediction. Every block starts at zero; four rounds then let half of
  the blocks, one colour of a checkerboard each round, take the candidate whose difference plus
  rate costs least, the rate priced with the motion vector candidates their neighbours' vectors
  give them, so that neighbours come to agree on a vector. Every block is then predicted and its
  residual coded at once. Skip is chosen as before; intra, judged against the source's edges,
  only where the residual is worth coding, as libvpx's realtime mode decision does. Intra blocks
  are still coded one anti-diagonal at a time from their neighbours' final reconstruction, and
  choose their modes again from it. Last, each inter block takes the cheapest mode that gives its
  vector from its final candidates: under the default probabilities every frame codes with,
  NEARESTMV, then NEARMV, then ZEROMV, then NEWMV.
- P frames code vectors in quarter samples, the search included: whether NEWMV may keep an
  eighth depends on its final nearest candidate, which a block choosing beside its neighbours
  cannot know. Frames coded from the host's decisions settle their vectors in order as before.
- The coding stage, p50 / p95 / p99 of P frames at 1080p, before and now:

  | | RTX 5060, CUDA | RTX 5060, Vulkan | Arc A380 | Radeon iGPU |
  |---|---|---|---|---|
  | Desktop, q 100 | 23.1 / 38 / 40 -> 4.8 / 9.7 / 15 ms | 27.2 / 44 / 46 -> 5.0 / 9.9 / 14 | 106 / 221 / 228 -> 43 / 96 / 120 | 116 / 235 / 243 -> 119 / 253 / 286 |
  | Desktop, q 40 | 27.3 / 41 / 42 -> 5.2 / 16 / 18 | 31.5 / 49 / 50 -> 5.1 / 14 / 16 | 126 / 230 / 232 -> 47 / 102 / 122 | 145 / 250 / 251 -> 140 / 262 / 291 |
  | Scrolling, q 100 | 23.4 / 32 / 39 -> 3.2 / 5.7 / 7.1 | 27.8 / 38 / 43 -> 3.5 / 6.0 / 6.7 | 110 / 168 / 194 -> 37 / 57 / 70 | 121 / 185 / 239 -> 122 / 194 / 244 |
  | Slides, 8 Mbps | 2.2 / 26 / 33 -> 0.53 / 6.1 / 9.8 | 2.1 / 30 / 39 -> 0.45 / 5.7 / 8.7 | 4.4 / 109 / 166 -> 2.5 / 33 / 51 | 8.2 / 91 / 169 -> 7.1 / 71 / 149 |

  The Radeon iGPU gains nothing: with its few compute units the stage was bound by its work, not
  by the order of the anti-diagonals, and weighing every candidate is more work. On the RTX 5060
  the intra blocks' anti-diagonals are now the largest part, 2.3 of the desktop's 4.8 ms at p50.
- Bytes against the decisions made in order, at the same quantizer: desktop at q 100 +0.4% (39.15
  dB both), at q 40 +1.8% (45.69 -> 45.67 dB), scrolling +1.9% (40.84 -> 40.83 dB); slides at 8
  Mbps +0.3%, 43.94 -> 43.80 dB.
- The Radeon's Vulkan driver crashed while building the kernel when a helper returned a vector
  through an `out` parameter into an array element; the helpers return their values instead.

## 2026-12-03 - M6.2, step 5: the bool coder runs in parallel

- Entropy coding now bool-codes each tile's symbols in parallel too, into the same bytes as one
  thread coding them in order. libvpx's encoder keeps a range of 128 to 255 after each symbol and
  a count of the bits it has shifted out, and both after a symbol depend only on both before and
  the symbol. A tile's symbols are cut into chunks of 128 words. A workgroup runs each chunk from
  all 128 ranges at once, and groups of 32 chunks combine their chunks' runs. A thread per tile
  then follows the groups from the tile's start, which gives the tile's length and each group's
  start. A thread per chunk finds its start from its group's and codes its symbols again from
  there. Each symbol coded 1 adds its split into the tile's bytes, kept as 32-bit digits, at the
  bits its position says. A thread per output word then takes the carries that run in from the
  bytes after it. Each superblock's bits come from where its first symbol starts.
- The coder keeps 128 words of runs per chunk and a digit per coded byte: about 25 MB more in
  flight at 1080p. There is room for a coded byte per two symbols of room, far more than frames
  take; a frame whose tiles code to more takes the serial kernel, as does a frame with too many
  symbols. A frame whose tiles' layout would take more symbol words, chunks or groups than there
  is room for takes the serial kernel too, and no symbol adds past its tile's bytes: whatever the
  layout says, the coder stays within its buffers.
- Entropy coding, p50 / p95 / p99 of P frames at 1080p, after step 4 and now:

  | | RTX 5060, CUDA | RTX 5060, Vulkan | Arc A380 | Radeon iGPU |
  |---|---|---|---|---|
  | Desktop, q 100 (32 KB) | 4.6 / 16 / 21 -> 0.74 / 1.06 / 1.33 ms | 4.6 / 16 / 21 -> 0.91 / 1.34 / 1.58 | 14.9 / 48 / 69 -> 1.7 / 2.6 / 3.4 | 10.7 / 36 / 49 -> 6.4 / 20 / 32 |
  | Desktop, q 40 (75 KB) | 7.6 / 34 / 35 -> 0.86 / 1.46 / 1.62 | 7.6 / 33 / 35 -> 1.06 / 2.04 / 2.10 | 25.2 / 112 / 116 -> 2.1 / 4.4 / 5.1 | 18.2 / 76 / 80 -> 10.9 / 44 / 52 |
  | Scrolling, q 100 (6.4 KB) | 0.80 / 2.5 / 4.7 -> 0.52 / 0.74 / 0.79 | 0.82 / 2.6 / 4.7 -> 0.61 / 1.03 / 1.14 | 2.0 / 7.3 / 15 -> 1.1 / 1.4 / 2.0 | 2.1 / 7.6 / 14 -> 2.1 / 7.5 / 14 |

  The key frame at q 100 takes 1.9 ms under CUDA, from 28, and 6.7 on the Arc, from 91. The
  Radeon iGPU gains least: running every chunk from all 128 ranges is about half of its time, and
  its key frame takes 74 ms, from 69. A key frame at q 40 still has more symbols than there is room
  for and is coded serially.
- The Radeon's Vulkan driver read a frame field as 0 after a loop that read the same field,
  through the address taken in the loop; the shared helper reads the fields before its loops.
- Streams are byte for byte as before.

## 2026-12-03 - M6.2, step 4: entropy coding generates its symbols in parallel

- Entropy coding now generates its bool symbols in parallel, and keeps one thread per tile only
  to bool-code them. The frame coding kernels count each transform block's token symbols where
  they find its end of block, and keep the count beside it in the nonzero map. A thread per
  superblock counts the symbols its partition, mode info and tokens take, and a scan lays the
  superblocks out in tile order. A thread per superblock then writes its partition and mode info
  symbols in place and lists its transform blocks, whose tokens a thread each writes, and a
  thread per tile bool-codes its superblocks' symbols in order into the same bytes as before.
  Token contexts now come from the neighbours' levels, so no thread keeps a cache of them.
- Symbols take 2 bytes each, two to a 32-bit word, with room for 3 a sample: about 15 MB a frame
  in flight at 1080p, enough for every desktop P frame measured and key frames down to q 100. A
  frame with more is coded by the serial kernel, which is now built from the same syntax code.
  The Radeon's Vulkan driver dropped 16-bit stores through device addresses, hence the packing:
  each writer's run starts and ends on a whole word, padded with an empty half.
- Entropy coding, p50 / p95 / p99 of P frames at 1080p, after step 2 and now:

  | | RTX 5060, CUDA | RTX 5060, Vulkan | Arc A380 | Radeon iGPU |
  |---|---|---|---|---|
  | Desktop, q 100 (32 KB) | 14.6 / 62 / 67 -> 4.6 / 16 / 21 ms | 17.8 / 77 / 82 -> 4.6 / 16 / 21 | 36.2 / 151 / 165 -> 14.9 / 48 / 69 | 29.0 / 121 / 128 -> 10.7 / 36 / 49 |
  | Desktop, q 40 (75 KB) | 29.1 / 88 / 93 -> 7.6 / 34 / 35 | 38.7 / 106 / 112 -> 7.6 / 33 / 35 | 72.8 / 219 / 231 -> 25.2 / 112 / 116 | 57.5 / 168 / 178 -> 18.2 / 76 / 80 |
  | Scrolling, q 100 (6.4 KB) | 2.5 / 14 / 27 -> 0.8 / 2.5 / 4.7 | 3.1 / 19 / 37 -> 0.8 / 2.6 / 4.7 | 6.3 / 33 / 66 -> 2.0 / 7.3 / 15 | 6.4 / 31 / 58 -> 2.1 / 7.6 / 14 |

  The key frame at q 100 went from 70 to 28 ms under CUDA. At q 40 it has more symbols than
  there is room for and is coded serially: 95 ms, from 92, and 338 on the Arc, from 232, whose
  single thread now reads the contexts' levels from memory.
- Generating the symbols takes 0.6 to 0.8 ms of a desktop P frame under CUDA. Nearly all the
  rest, about 4 ms at the median and 15 at p95, is the thread per tile that bool-codes them.
- Streams are byte for byte as before. Since both paths write the same bytes, the words gathered
  beside the frame now also say which path coded it (`EntropyOutput::parallel`), and the tests
  check that every frame took the path it had room for.

## 2026-12-03 - M6.2, steps 1 to 3: where entropy coding's time goes, and each transform block's end of block from the coder

- Entropy coding is the largest stage of a frame, and the first step measures where its time
  goes, through the session as it codes: at 1080p with the session's 16 tiles, on the RTX 5060
  under CUDA, a desktop's P frames of 32 KB took 19.7 ms at the median, 76 at p95 and 82 at p99,
  and its key frame of 443 KB 82 ms. Per KB, P frames took four times as long as key frames:
  their changes sit in few tiles, and one thread codes each tile. Generating the symbols
  (contexts, levels, probabilities) was 80 to 90% of the time, coding them 10 to 20%; finding
  each transform block's end of block alone was 15 to 30%, as the entropy kernel read every
  coefficient of every transform block it coded.
- The frame coding kernels now find each transform block's end of block, where they already
  checked after reconstruction for a level left: the last place in the block's scan of a
  nonzero level, by an inverse scan, one more. They keep it in the block's units of the nonzero
  map, which token contexts still read as nonzero or not. The entropy kernel reads it instead of
  scanning, and no longer clears its cache of the tokens' energy classes between transform
  blocks: a context reads only places of the scan the block has already set.
- Entropy coding, p50 / p95 / p99 of P frames at 1080p, before and after:

  | | RTX 5060, CUDA | RTX 5060, Vulkan | Arc A380 | Radeon iGPU |
  |---|---|---|---|---|
  | Desktop, q 100 (32 KB) | 19.7 / 76 / 82 -> 14.6 / 62 / 67 ms | 24.3 / 92 / 99 -> 17.8 / 77 / 82 | 51.5 / 192 / 206 -> 36.2 / 151 / 165 | 43.5 / 157 / 168 -> 29.0 / 121 / 128 |
  | Desktop, q 40 (75 KB) | 42.0 / 103 / 107 -> 29.1 / 88 / 93 | 53.6 / 124 / 129 -> 38.7 / 106 / 112 | 112 / 262 / 273 -> 72.8 / 219 / 231 | 93.2 / 208 / 218 -> 57.5 / 168 / 178 |
  | Scrolling, q 100 (6.4 KB) | 3.1 / 19 / 36 -> 2.5 / 14 / 27 | 3.8 / 24 / 45 -> 3.1 / 19 / 37 | 8.2 / 48 / 90 -> 6.3 / 33 / 66 | 8.1 / 45 / 82 -> 6.4 / 31 / 58 |

  The key frame went from 82 to 70 ms under CUDA. The coding stage takes 1 to 3% longer.
- Loading a token's probabilities only as its path through the tree reaches them, the third
  step, measured as no gain: within the run-to-run noise of 4 to 5% on the RTX 5060 and the
  Radeon, a little better on the Arc. The eight probabilities of a Pareto row are loaded
  together from the same lines, and a load per node puts its latency into the coder's chain.
  The kernel keeps loading the row.
- Streams are byte for byte as before.

## 2026-12-03 - M6.1, step 5: refinement priced per superblock

- Each superblock's refinement is now priced from its own last coding. The entropy kernel keeps
  a word per superblock: the bits of its last fresh or refinement coding, and the quantizer that
  coding refined from. A step is priced at those bits, less the re-coding's, times the model's
  ratio of what this step adds to what that coding added, in bits per macroblock: bpm(new) -
  bpm(last) over bpm(last) after fresh coding, or over bpm(last) - bpm(before) after a
  refinement from `before`. Settling at the same quantizer is priced at an eighth of them. Step 4's
  refinement factor now scales these prices, and a frame fills its budget superblock by
  superblock, coarsest last quantizer first. Over the refined superblocks of the slides, this
  estimate came out unbiased (a geometric mean of actual over predicted of 0.99 to 1.00), where
  the frame model step 4 priced with was off twelvefold and scattered thirtyfold.
- Refinement frames now land on their prediction: a geometric mean of actual over predicted of
  1.00 and 0.98 at 2 and 8 Mbps, one standard deviation a factor of 1.20 and 1.29, from 0.89 and
  0.88 and a factor of 2.67 and 2.75. Refinement frames over twice a one-frame VBV: 3 and 1 of
  840, from 53 and 13; the largest 3.3 and 2.1 times it, from 12.3 and 7.6.
- The slides at 1080p60 with a one-frame VBV, mean PSNR-Y and VMAF over all frames, frames over
  the VBV and the largest:

  | Target | Step 4 | Step 5 | libvpx |
  |---|---|---|---|
  | 2 Mbps | 1.34 Mbps, 42.5 dB, 90.2; 175, 17.3x | 1.28 Mbps, 41.8 dB, 88.9; 100, 17.3x | 1.39 Mbps, 41.6 dB, 89.5; 164, 9.1x |
  | 4 Mbps | 1.64 Mbps, 45.9 dB, 93.7; 105, 11.5x | 1.65 Mbps, 45.2 dB, 92.6; 67, 8.6x | 2.63 Mbps, 47.3 dB, 92.6; 125, 4.6x |
  | 8 Mbps | 1.64 Mbps, 47.6 dB, 95.2; 59, 7.6x | 1.65 Mbps, 47.2 dB, 94.6; 30, 4.4x | 4.30 Mbps, 51.4 dB, 94.3; 62, 4.3x |
  | 16 Mbps | 1.57 Mbps, 48.7 dB, 96.0; 29, 5.1x | 1.59 Mbps, 48.4 dB, 95.8; 14, 3.7x | 5.73 Mbps, 53.1 dB, 95.0; 28, 4.2x |

  Refinement now keeps to its budget, where step 4's refinement frames spent 1.27 times their
  targets in all, so a slide converges a little later (at 2 Mbps a simple slide's last frame
  over 400 bytes comes 72 frames after the change on average, from 67). BD-rate against libvpx,
  one-frame VBV: -24% on PSNR-Y, -49% on SSIM and -37% on VMAF, from -28%, -54% and -42%; with a
  one-second VBV, -40%, -72% and -55%, from -44%, n/a and -66%.
- `rate_pick` scales each superblock's price in 32-bit arithmetic from 16-bit halves: Intel's Arc
  Vulkan driver, in some places of the kernel, set bits 16 to 31 of a 64-bit product shifted
  right by 16 once the product passed 2^32.
- Not right yet: a superblock whose last coding spent almost nothing (a page's background) can
  cost far more at a fine quantizer than its history says, so frames refining many of them near
  q 40 come out at up to 3.6 times their prediction (3.3 times the VBV at 2 Mbps), and the
  refinement factor still moves with the step and the content, from 0.55 to 3.8. The largest
  frames are still the changes that libvpx's bound for a full buffer holds at q 224, which want
  an estimate of a change's cost before it is coded.
- Constant-quantizer streams are byte for byte as before. Streams under a bitrate on CUDA and on
  Vulkan on all three GPUs code the same bytes, every frame as the CPU reference codes it, and
  libvpx and FFmpeg decode them to the encoder's reconstruction.

## 2026-12-03 - M6.1, step 4: refinement stops at q 40, and has a correction factor of its own

- The default minimum quantizer index is now 40 (`rate::DEFAULT_MIN_Q`, a zero `min_q` in the C
  API, `vp9e-cli`'s `--min-q`), and refinement still stops at the minimum. Measured on the slides
  of step 2, refining from 40 down to 1 took 39-53% of a simple slide's bytes at 2 Mbps and lifted
  it from 50-54 dB to 55-60 dB, which VMAF and SSIM barely see (0.5-0.7 VMAF points), and kept
  the encoder refining twice as long after each change. Chromium's remote desktop stops at the
  same quantizer. Changed content almost never goes finer at real-time bitrates: 2 of 272 frames
  with changes of two desktop sequences at 16 Mbps did, down to 37. A maximum set below 40 with
  the minimum left unset takes the minimum along.
- Refinement has a correction factor of its own. Changed content and refinement shared libvpx's
  P-frame factor, and need very different ones: refinement's ran from about 5 at coarse steps to
  0.1 at fine ones, and each slide change was priced with the factor refinement left behind. The
  changes then came out at 0.3 to 160 times their prediction (0.3 to 15 times with the minimum at
  40). Now the entropy kernel counts each superblock's bits as it codes it and adds them to a
  changed or a refined total per tile, and the gather writes the frame's two totals beside its
  length. The P-frame factor learns from the changed superblocks' bits and the refinement factor
  from the refined ones', each against its own prediction, so a small change over a picture still
  refining teaches each only its share. What a P frame spends outside its superblocks (headers,
  static superblocks), which no factor absorbs now, comes off the next frame's budget. Key frames
  keep libvpx's update over the whole frame. The changes of the slides now come out at 0.4 to 4.4
  times their prediction.
- The slides at 1080p60 with a one-frame VBV, mean PSNR-Y and VMAF over all frames:

  | Target | Minimum 1 | Minimum 40 | Minimum 40, own factor | libvpx |
  |---|---|---|---|---|
  | 2 Mbps | 1.73 Mbps, 43.7 dB, 90.3 | 1.33 Mbps, 42.1 dB, 89.7 | 1.34 Mbps, 42.5 dB, 90.2 | 1.39 Mbps, 41.6 dB, 89.5 |
  | 8 Mbps | 2.97 Mbps, 54.2 dB, 95.9 | 1.60 Mbps, 47.7 dB, 95.3 | 1.64 Mbps, 47.6 dB, 95.2 | 4.30 Mbps, 51.4 dB, 94.3 |
  | 16 Mbps | 2.91 Mbps, 56.6 dB, 96.6 | 1.58 Mbps, 48.6 dB, 96.0 | 1.57 Mbps, 48.7 dB, 96.0 | 5.73 Mbps, 53.1 dB, 95.0 |

  BD-rate against libvpx, one-frame VBV: -28% on PSNR-Y, -54% on SSIM and -42% on VMAF, from
  -21%, -39% and -16% with the minimum at 1; with a one-second VBV, -44% on PSNR-Y and -66% on
  VMAF, from -35% and -33%.
- Not right yet: as many frames overshoot a one-frame VBV as before (175, 105, 59 and 29 of 840 at
  2, 4, 8 and 16 Mbps; libvpx 164, 125, 62 and 28). The largest are now refinement frames just
  after a change to denser content, at 7 to 13 times their prediction by the factor the simpler
  slide before taught, and at 2 Mbps the change to the desktop frame, which libvpx's bound for a
  full buffer holds at q 224, 17 times the VBV. Both need an estimate of each superblock's cost.
- Constant-quantizer streams are byte for byte as before. Streams under a bitrate on CUDA and on
  Vulkan on all three GPUs code the same bytes, every frame as the CPU reference codes it, and
  libvpx and FFmpeg decode them to the encoder's reconstruction.

## 2026-12-03 - M6.1, step 3: refinement pending, and a capture that resends

- Each frame now says whether it left something to gain from the same picture
  (`FrameInfo::refinement_pending`, and `VP9E_FRAME_REFINEMENT_PENDING` in the C API's output
  flags): superblocks it coded, which may not have settled, or superblocks last coded at a
  quantizer the rate control may still lower. Every key frame and every replaced frame sets it.
  Encoding the same picture again refines it within the bitrate.
- `vp9e-cli capture` acts on it. Desktop Duplication hands over a frame only when the desktop
  changes, so a slide left on screen was never coded again. Now, while the last frame left
  refinement pending, the capture codes that frame again whenever a frame interval passes without
  a new one; latency from the desktop is reported over desktop frames only.
- A frame with nothing changed could stop refining for good. When one superblock's step from the
  coarsest quantizer cost more than the frame's target, the frame refined nothing, the rate
  control learned nothing from it, and every frame after it did the same, refinement pending
  forever. Such a frame now takes the largest step its target pays for one whole superblock of.
  A test codes one picture again for as long as refinement is pending: at a constant quantizer
  the flag clears once the superblocks settle, under a bitrate once a coarse key frame has been
  refined down to the session's best quantizer, and the picture then codes all static.
- Live, on a 1080p virtual display rendered by the RTX 5060, with CUDA and a one-frame VBV, the
  six slides shown 4 s each: at 2 Mbps, 887 of the 900 frames coded were the last desktop frame
  coded again, the quantizer stepping down from each change (255, 216, 177, 137, ...) a level
  every four or five frames; at 10 Mbps, 247 of 258, a level every two frames (255, 216, 177,
  137, 93, 42, 17). The capture coded 18 and 6 frames a second, and with a one-frame VBV sized at
  60 frames a second a frame draws only a sixtieth of a second's bits (D40), so the streams came
  out at 0.74 and 1.05 Mbps. libvpx and FFmpeg decode both streams alike.

## 2026-12-03 - M6.1, step 2: refine still content within the bitrate

- Under a bitrate, a slide, or anything that stops changing, no longer stays at the quantizer of
  the frame that brought it. Each superblock keeps the quantizer it was last coded at, and what a
  P frame's changed content leaves of its target refines the unchanged superblocks last coded at
  a coarser quantizer: the coarsest first, in raster order within a quantizer, as many as the
  budget pays for. Each is priced at the bits between its quantizer and the frame's, plus what
  re-coding its macroblocks costs at all. A frame with nothing changed refines to the quantizer
  with twice the bits per macroblock of the coarsest superblock left, libvpx's ratio for screen
  content, down to the session's minimum.
- Refining part of the frame at a time is what makes this work at low rates. A re-coded
  superblock costs its sixteen blocks' mode information even when none needs residual: about
  5 KB for a whole 1080p frame, more than a 2 Mbps frame's share.
- A frame that only refines moves neither the rate control's quantizer averages nor its guard
  against resonance. libvpx's best quantizer follows those averages, which stop moving once
  refinement catches up with them, and the refinement would stall there.
- The GPU makes the choice. Change detection marks each superblock unchanged and settled; the
  quantizer choice then decides which unchanged ones stay static, sets the last quantizer of
  those it codes, and keeps the old ones for a frame replaced over the cap. Re-coding an unsettled
  superblock at its own quantizer is priced as fresh content: it codes real residual, and priced
  at the overhead alone it drove the correction factor up. At a constant quantizer a frame codes
  everything it may refine or settle, and constant-quantizer streams are byte for byte as before.
- Measured on six slides rendered from HTML and a desktop frame, each held 2 s at 1080p60, every
  frame scored by libvmaf, against libvpx's realtime encoder (speed 8, screen tuning, cyclic
  refresh) and NVENC (p4, ultra-low-latency tuning). One-frame VBV, mean PSNR-Y over all frames:

  | Target | Before | Now | libvpx |
  |---|---|---|---|
  | 2 Mbps | 0.28 Mbps, 29.3 dB | 1.73 Mbps, 43.8 dB | 1.39 Mbps, 41.6 dB |
  | 4 Mbps | 0.41 Mbps, 31.6 dB | 2.62 Mbps, 50.3 dB | 2.63 Mbps, 47.3 dB |
  | 8 Mbps | 0.54 Mbps, 34.5 dB | 2.97 Mbps, 54.5 dB | 4.30 Mbps, 51.4 dB |
  | 16 Mbps | 0.96 Mbps, 40.4 dB | 2.91 Mbps, 56.7 dB | 5.73 Mbps, 53.1 dB |

  BD-rate against libvpx: -23% on PSNR-Y, -42% on SSIM and -20% on VMAF with a one-frame VBV;
  -35%, -50% and -33% with a one-second VBV. NVENC's H.264 and AV1 stay ahead, at -50% and -61%
  on PSNR-Y against libvpx. At 2 Mbps each slide goes from 26-35 dB at its change to 54-60 dB
  within its 2 s, the desktop frame and the densest page of text from 25-26 dB to 37 and 43 dB.
- Not right yet: refinement frames overshoot a one-frame VBV more often than libvpx's frames do
  (237 of 840 frames at 2 Mbps, against 164), as the model prices refinement low. The change to
  the desktop frame comes out at 28 times its 2 Mbps share even at q 255, where libvpx's largest
  frame is 9 times it: partitions and intra modes, which the search work in this milestone takes
  up.
- Streams under a bitrate on CUDA and on Vulkan on all three GPUs code the same bytes, every frame
  as the CPU reference codes it, and libvpx and FFmpeg decode them to the encoder's
  reconstruction.

## 2026-12-02 - M5.4, step 4: one desktop in a player and both browsers at once

- One live capture played at once in `vp9e-play` with D3D11VA, in Chrome 158 and in Firefox 161:
  1920x1080 from a 60 Hz virtual display rendered by the RTX 5060, coded with CUDA at 10 Mbps
  with a one-frame VBV, 13.2 frames a second over 1,200 frames. The player took every frame
  from the first; the browsers took every frame from their key frames on, at frames 51 and 54.
  Every frame arrived as sent, and each client decoded and showed all of them.
- From the desktop's present, p50 / p95 / p99:
  - to the bitstream: 82.6 / 98.8 / 119.4 ms;
  - to `Present` returning in `vp9e-play`: 83.0 / 99.3 / 119.9 ms;
  - to drawing in Chrome: 84.2 / 100.2 / 119.9 ms;
  - to drawing in Firefox: 91.1 / 106.9 / 128.2 ms.
- The encoder is nearly all of it. From acquisition to the bitstream a frame takes 75.1 ms p50
  and 111.9 ms p99, against the goal of a few milliseconds; the desktop's picture is 7.5 ms old
  when acquired. Past the bitstream the clients add 0.4 ms (`vp9e-play`, as the CPU sees it),
  1.5 ms (Chrome) and 8.5 ms (Firefox) at p50.
- The stream decodes alike in libvpx, FFmpeg's decoder, rusty_vp9 and both browsers, and in
  `vp9e-play` with D3D11VA on all three GPUs, NVDEC, NVIDIA's Vulkan decoder and QSV.

## 2026-12-02 - M5.4, step 3: vp9e-play live in a window

- `vp9e-play --live ADDRESS` plays the stream `vp9e-cli capture --serve` serves, in a window, as
  it arrives. The capture serves players at `GET /stream`: the frames length-prefixed, with the
  stamps the pages get, from a key frame coded as the player connects. It answers only a request
  that names the server's own address as its host and carries a header no page of another site
  sends without asking first, so neither another site's page nor one whose name was rebound to
  the loopback address can take the desktop.
- Each picture goes through the device's video processor into a flip-model swap chain,
  converted from BT.709 limited-range YUV and scaled, with no shaders. A d3d11va picture is
  blitted from the decoder's own texture on FFmpeg's device; a cuda, vulkan, qsv or software
  picture is copied from memory into an NV12 texture first. `--window X,Y,W,H` opens a
  borderless window over that rectangle of the desktop.
- The player reads the same performance counter as the capture, so it measures each stage with
  no clock to map: from the desktop's present to the bitstream, the frame's arrival, the decoded
  picture and `Present` returning.
- Intel's decoder now keeps one frame in flight rather than four. With four, live pictures came
  out late and the last three frames of a stream never came out.
- NVIDIA's video processor refuses an NV12 texture bound only as a shader resource, so the
  texture pictures are copied into is bound as a decoder's pictures are.
- The Direct3D 11 bindings add the swap chain, the DXGI factory that makes it, and the video
  device and context.
- Live at 10 Mbps with a one-frame VBV: 1920x1080 coded with CUDA on the RTX 5060, about 13
  frames a second, 600 frames for each decoder, every one shown. From the desktop's present to
  `Present` returning, p50 / p95 / p99, of which the encoder takes about 80 ms:
  - d3d11va 80.2 / 92.1 / 110.8 ms: arrival 0.10 ms, decoding 0.21 ms and the blit and
    `Present` 0.08 ms as the CPU sees them, for the GPU decodes and blits afterwards;
  - cuda 83.0 / 96.0 / 118.3 ms, decoding and the copy to memory 3.23 ms;
  - vulkan 84.5 / 98.9 / 120.3 ms, 1.53 ms;
  - qsv 84.6 / 103.5 / 288.7 ms, 2.62 ms, a few frames taking over 180 ms.
- Each stream decodes alike in libvpx, FFmpeg's decoder and the four hardware decoders.

## 2026-12-02 - M5.4, step 2: live to Chrome and Firefox

- `vp9e-cli capture --serve PORT` serves the stream live to pages opened at
  `http://127.0.0.1:PORT/?live`. A page that joins gets a key frame, coded for it, then every
  frame as it is coded, stamped with the desktop's present of it and the time its bytes were
  ready, in the performance counter's clock. The page decodes each frame, draws the newest at each
  animation frame, and reports when each frame arrived, came out of the decoder and was drawn,
  with the MD5 of the bytes it received; the capture prints each page's latency, stage by stage.
- Each page maps its clock to the counter's by pings, keeping the shortest round trip: within
  0.05 ms in Chrome and 0.08 ms in Firefox. The server sends without Nagle's delay, so a small
  frame or the answer to a ping is not held back waiting for an acknowledgement.
- Live at 10 Mbps with a one-frame VBV: 1920x1080 on a virtual display rendered by the RTX 5060,
  coded with CUDA at 12.8 frames a second, in Chrome 158 and Firefox 161 on screens refreshing at
  120 Hz. Each page took about 1,150 frames, every one as sent, and decoded and drew them all. From
  the desktop's present, p50 / p95 / p99:
  - to the bitstream, the encoder: 86.5 / 101.8 / 122.1 ms;
  - Chrome: on to arrival 0.43 / 0.68 / 0.90 ms, decoding 0.41 / 0.55 / 0.72 ms, drawing
    0.34 / 0.40 / 0.52 ms; present to drawn 87.8 / 103.0 / 123.7 ms;
  - Firefox: arrival 0.35 / 0.49 / 0.57 ms, decoding in software 3.64 / 4.10 / 5.58 ms, drawing
    at its next refresh 3.98 / 4.52 / 5.26 ms; present to drawn 94.7 / 109.8 / 132.1 ms.
  Chrome draws within half a millisecond of the decoder's output; Firefox waits for its next
  refresh. Neither browser tells when the picture reaches the screen.
- The stream decodes alike in libvpx, FFmpeg's decoder and rusty_vp9, and `vp9e-cli browsers`
  finds both browsers decoding all 1,200 of its frames to the same pictures.

## 2026-12-02 - M5.4, step 1: frame-hash checks in Chrome and Firefox

- `vp9e-cli browsers STREAM.ivf...` checks that stock Chrome and Firefox decode streams through
  WebCodecs to the pictures rusty_vp9 decodes, frame by frame. Each browser starts headless with
  a profile of its own, opens a page `vp9e-cli` serves on 127.0.0.1, and receives the streams
  over a WebSocket; the page decodes every frame and returns its MD5. A stream's `.md5` file, when
  there is one, must match rusty_vp9 first.
- The page is TypeScript in `web/`, bundled by esbuild into `web/dist/page.js`, which is
  committed and embedded in `vp9e-cli`: running the checks needs no Node.
- The server is HTTP and WebSocket (RFC 6455) over the standard library, a thread a connection.
  It takes a WebSocket only from its own page, by the Origin header, because a browser lets any
  site's page open one to a local port. It serves the page cross-origin isolated, which gives it
  a fine-grained clock for live latency.
- Firefox hands out every VP9 picture as BGRX, converted from the decoder's YUV with libyuv's
  integer BT.709 limited-range conversion and point-sampled chroma. `vp9e-cli` ports that
  conversion and compares Firefox's pictures with the reference picture converted the same way,
  so both browsers are checked bit for bit. Chrome hands out NV12 where it decodes in hardware
  and I420 in software, as it does for pictures under 128 pixels a side.
- Every frame matched in Chrome 158 and Firefox 161: 55 oracle streams (220 frames, 1x1 to
  1920x1080, quantizers 0 to 255), the two streams with replaced frames from M5.3 step 4
  (180 frames, a grey key frame and one-byte repeats), and 1,200 frames of a live 1080p desktop.
  A wrong YUV reference fails every Chrome frame; one conversion constant off by one fails 203
  of Firefox's 220.

## 2026-12-02 - M5.3, step 5: rate control live on three GPUs

- The rate control's optimal buffer level leaves room for a frame's share at the frame rate the
  timestamps give, no longer at the configured one. An encoder slower than the configured rate
  gives each frame a larger share, and aimed at a level set for the configured rate, each fill
  overflowed the buffer: a one-second VBV ran 14% under its bitrate at 2 frames a second and 20%
  under at 1.5 (a new closed-loop test). The level is still 5/6 of the buffer where that leaves
  the room.
- `vp9e-cli capture` codes the first desktop frame the system presents. The duplication's first
  frame often carries only the pointer, and its picture is black: streams began with a black key
  frame and coded the whole desktop in their first P frame. Frames without a present are passed
  over.
- Checked live at 10 Mbps, 1920x1080, with the screen-content hint, while an animation panned a
  detailed picture across half the screen: on a display driven by the Arc A380, and on virtual
  displays rendered on the RTX 5060 and the Radeon iGPU.
  - One-second VBV: the RTX 5060 held 9.99 Mbps with CUDA (7.6 frames a second) and 9.82 Mbps
    with Vulkan (6.2), over 1,200 frames, no frame above 62% of the VBV. The Radeon (1.4 frames
    a second, 150 frames) and the Arc (1.7, 240 frames) came to 8.2 and 7.5 Mbps: after the
    first key frame the quantizer comes down at the pace libvpx allows, about 50 frames, and from
    there to the end it sat at 1 to 3, where this content gave about a frame's share on the
    Radeon and 0.6 to 1.1 times it on the Arc.
  - One-frame VBV, 20,833 bytes at the configured 60 frames a second: a frame may take no more
    than the buffer holds, so an encoder that codes 2.6 to 13.8 frames a second sends about that
    much a frame, 0.44 to 2.37 Mbps. Frames averaged 3 to 4% over the VBV; since the target is
    the whole buffer and the model errs both ways, 39 to 53% of them were over it, the largest
    3.4 to 4.1 times.
  - GPU time per frame, p50: RTX 5060 72 ms with CUDA and 80 ms with Vulkan at a one-frame VBV,
    134 and 165 ms at a one-second one, whose frames are eight times larger; Arc 272 and 566 ms;
    Radeon 386 and 759 ms. From acquisition to bytes takes under 2 ms more. The desktop's
    picture was already 39 to 127 ms old when acquired with Vulkan on the RTX 5060 and the Arc,
    against 6 to 8 ms with CUDA on the RTX 5060 and on the Radeon: from the desktop's present to
    the bytes, p50, Vulkan on the RTX 5060 at a one-second VBV took 285 ms, the Arc 694 ms.
  - Every stream decodes alike in libvpx and FFmpeg's decoder and, every frame, in hardware:
    D3D11VA on the RTX 5060, the Arc A380 and the Radeon iGPU, NVDEC, NVIDIA's Vulkan decoder and
    QSV. No frame was replaced.

## 2026-12-02 - M5.3, step 4: no frame over the size cap

- No frame comes out larger than the session's cap: the smaller of a percentage of the raw 4:2:0
  picture, 75 by default, and a number of bytes, 6,000,000 by default (`max_frame_percent` and
  `max_frame_bytes`, zero for the defaults in the C ABI). The quantizer choice keeps a frame's
  predicted size within half the cap; a frame that still comes out over it is replaced in its
  own submission:
  - a P frame by a one-byte frame that shows the previous frame again;
  - a key frame by a flat grey key frame, written when the session opens.
- The GPU then puts back what later frames read of the replaced one, as the decoder has it: the
  frame before's source, reconstruction, blocks and counts of unchanged frames, or the grey
  frame's. Frames already in flight stay right, no frame is lost and no key frame is forced. The
  rate control learns from the size the frame had.
- The gather takes the most bytes the tiles may take and marks a frame over it, and a tile over
  its slot now marks the frame the same way. `VP9E_ERROR_FRAME_TOO_LARGE` is gone; outputs carry
  `VP9E_FRAME_REPLACED`, and `vp9e-cli` takes `--max-frame` and `--max-frame-bytes` and counts
  the frames replaced.
- Why 6 MB: AMD's D3D11VA decoder refuses frames over a buffer of its own, not over a fraction of
  the picture. It took a 2.53 MB frame at 1080p and refused 2.58 MB; at 1440p it took 6.55 MB and
  refused 7.24 MB; at 4K it took 6.78 MB and refused 7.18 MB, 0.58 of the raw picture, so 75% of
  it alone would be refused. NVIDIA's decoder takes up to about the raw size, Intel's more.
- Checked: streams with replaced key and P frames decode, every frame as expected, in libvpx and
  FFmpeg's decoder and in hardware: D3D11VA on the RTX 5060, the Arc A380 and the Radeon iGPU,
  NVDEC, NVIDIA's Vulkan decoder and QSV. No frame passes the cap; the frames after a replaced
  one code byte for byte as if it had never been coded; deliberate faults in the restore are each
  caught, on CUDA and every Vulkan device.
- The dispatch every frame records costs, when no frame is over the cap, 7.5 us of GPU time on
  the RTX 5060 with CUDA, which reads the marker from host memory, and 0.7 to 3.3 us with Vulkan.

## 2026-12-02 - M5.3, step 3: P frames priced by what they code, on the GPU

- A P frame's quantizer is now chosen on the GPU, in the frame's own submission, once its static
  superblocks are known: the last step of libvpx's quantizer choice over the macroblocks of the
  superblocks that are not static, then the size cap, integer for integer as the host's
  `vp9e_core::rate::pick_q` takes it. A new kernel, `rate_pick`, counts the macroblocks, chooses,
  copies what depends on the quantizer from a table built when the session opens into the
  frame's coding and loop filter parameters, and writes the quantizer and its loop filter level
  into the header the host wrote. The session reads both back when the frame is locked, for the
  frame's information and the rate control. Key frames keep the host's quantizer.
- `vp9e-core` reports where a written header's quantizer fields sit (`write_headers_at`), and a
  test checks that rewriting them gives the header written at the new values.
- On CUDA the runtime runs work as it is recorded, so the host now writes a frame's headers
  before recording anything for it; written after, as before, it put the provisional quantizer
  back over the GPU's. A bitrate session test checks every frame's headers against the frame's
  coded quantizer.
- Checked: the kernel against the host's choice on random static maps, picks, tables and header
  positions, on CUDA and every Vulkan device; eight deliberate faults in the kernel are each
  caught. At q 100 the corpus codes byte for byte as before; a 10 Mbps stream codes identically
  on every device; CBR streams match the CPU reference given the GPU's decisions, and libvpx and
  FFmpeg decode all 28 alike.
- Measured on 1080p60 at 10 Mbps, against step 2's pricing of the whole frame:
  - A full change after two seconds of a still screen comes out at 77 KB with a one-frame VBV
    and 114 KB with a one-second VBV, 3.7 and 5.5 times a frame's share, where it was 1.46 and
    1.45 MB, 70 times. At 2 Mbps it comes out at 64 to 69 KB instead of 1.1 MB: no quantizer
    brings a fully changed 1080p frame down to 4 KB.
  - The animated desktop's largest frame and the frames over a one-frame VBV change little:
    whole-frame pricing and area pricing agree where most of the screen moves.
  - The price is the slide's quality: coded at the frame's share, it comes out at 23 dB at
    2 Mbps and 26 dB at 10 Mbps, and stays there, where the overshooting frame had 51 to 59 dB.
    Unchanged content refines only until its blocks skip, which a coarse quantizer makes them do
    at once; top-off refinement is what lifts it.
  - The pick adds about 10 us of GPU time a P frame on the RTX 5060 with CUDA, 35 us on the Arc
    A380 and 60 us on the 5060 with Vulkan, where each extra command costs a full barrier.

## 2026-12-02 - M5.3, step 2: rate control in sessions and the C ABI

- A session's parameters carry its rate control: a constant quantizer, or a constant bitrate by
  libvpx's one-pass CBR; the frame rate to start from, and the ticks per second of the inputs'
  timestamps, by which the rate control follows the frame rate from there; the VBV, in frames or
  milliseconds, one frame by default; the quantizer range; and the largest frame, in percent of
  the raw picture, 75 by default.
- Presets P1 to P7, a tuning (low or ultra-low latency) and a content hint (default or screen) are
  in the parameters too. The content hint gives screen content libvpx's rate control for it;
  presets and tunings change nothing yet.
- The C ABI has them all in `vp9e_session_params`, zero meaning the default wherever a default
  exists, with `VP9E_RATE_`, `VP9E_VBV_`, `VP9E_PRESET_`, `VP9E_TUNING_` and `VP9E_CONTENT_` values.
  `vp9e_encode_params.timestamp` is in ticks of the session's `timestamp_frequency` when that is
  set.
- Each frame's quantizer comes from the rate control, and each frame's size reaches it when the
  frame is locked. A stream depends on the order of the calls that make it, never on how fast the
  GPU is, and every runtime and device codes the same stream from the same calls. For now every
  frame is priced over the whole frame, as libvpx prices it.
- `vp9e-cli encode` and `capture` take `--bitrate`, `--fps`, `--vbv`, `--vbv-ms`, `--min-q`,
  `--max-q` and `--content`, and print the stream's bitrate, its largest frame against the VBV and
  its quantizers. `capture` stamps each frame with the performance counter.
- Checked: at q 100 the corpus codes byte for byte as before. A 10 Mbps stream codes
  byte-identically on the RTX 5060 with CUDA and with Vulkan, on the Arc A380 and on the Radeon
  iGPU; streams checked against the CPU reference given the GPU's decisions match with the
  quantizer changing every frame; libvpx and FFmpeg decode every stream of the CBR runs alike. A
  CBR session allocates nothing per frame.
- Measured on 1080p60 captures over 4 s: 2 Mbps comes out at 2.3 (the animated desktop costs more
  than 4.2 KB a frame even at q 255), 10 Mbps at 9.0 to 10.8 and 50 Mbps at 39 to 49, where
  mostly unchanged screens cannot spend more even at q 1. A full change after two seconds of a
  still screen comes out at 1.1 to 1.5 MB, 70 to 270 times a frame's share at 10 and 2 Mbps:
  libvpx's pricing of the whole frame, which the next step replaces.

## 2026-12-02 - M5.3, step 1: libvpx's one-pass CBR rate control

- `vp9e-core` has a rate control: libvpx's one-pass CBR, as its realtime wrapper drives it for
  one layer, ported from libvpx v1.17.0. It keeps libvpx's buffer, frame targets, quantizer
  bounds, regulation and correction factors, and libvpx's way of following the frame rate from
  timestamps. Constant q runs through it too, for the size cap.
- It departs from libvpx where an encoder that records a frame before coding it needs to:
  - The last step of the quantizer choice is a pure function of a per-quantizer table, the
    frame's target and the macroblocks the frame codes, so that the GPU can take it once it knows
    which superblocks changed. The correction factors are learned over the macroblocks coded, and
    a frame that codes none leaves them alone.
  - Several frames may be in flight: a planned frame is charged its target, and its size corrects
    the buffer when it is locked.
  - The buffer is a VBV: no frame is given more than the buffer holds after its fill, and it never
    falls below minus its size.
  - The optimal buffer level is held at most a frame's share below the buffer's size. libvpx's
    5/6 of the size is above what a one-frame buffer can hold before a frame, and such a stream
    ran a quarter under its bitrate.
  - The chosen quantizer keeps a frame's predicted size within half of a cap on frame size.
- Checked against libvpx's own code, compiled from its sources: the minimum quantizer tables, bits
  per macroblock, the small-format key frame step and the damping, to the value. In a closed loop
  on a model encoder costing 0.5 to 6 times libvpx's estimate, 1080p60 and 720p30 streams at 2 to
  100 Mbps hold their bitrate within 10% at one-frame and two-second buffers, wherever a
  quantizer can reach it. After two seconds of a still screen, a full change priced by its area
  comes out at 1.14 times its target; priced by the whole frame, as libvpx does, at 135 times.

## 2026-12-02 - M5.2, step 3: live desktop capture in `vp9e-cli`

- `vp9e-cli capture --output DISPLAY --gpu cuda|vulkan` codes one display's desktop live. Desktop
  Duplication hands over each frame on the adapter that drives the display. Its texture cannot be
  shared, so it is copied on the GPU into a texture the session takes, and the frame is coded
  through a session on that adapter's Direct3D 11 device. Each frame is coded as soon as the
  desktop changes, and the next is acquired once its bytes are out, so a slow encoder skips
  desktop frames rather than queueing them. A desktop still for three seconds ends the capture.
- The display is named as Windows names it, `\\.\DISPLAYn`, and has no default: a display that
  does not exist is refused with the list of those that do.
- `vp9e-sys` gained the Desktop Duplication bindings, regenerated by
  `scripts/gen-d3d11-bindings.sh`, and calls to list an adapter's outputs and duplicate one.
- Checked on a 1080p display driven by the Arc A380, with Vulkan, at q 100, while an animation
  panned a detailed picture across half the screen: 128 frames, 12.9 MB.
  - GPU time per frame p50 372 ms, p95 455 ms, p99 473 ms. From the desktop frame's acquisition
    to its bytes: p50 372 ms, p95 456 ms, p99 473 ms, so the capture path adds about 1 ms. From
    the desktop's present: p50 546 ms, p95 666 ms, p99 672 ms. The encoder codes about 2.5 such
    frames a second on this GPU, and skipped 2,070 desktop frames; its speed is the next
    milestone's work.
  - libvpx and FFmpeg's decoder decode every frame alike, and so do the hardware decoders: D3D11VA
    on the RTX 5060, the Arc A380 and the Radeon iGPU, NVDEC, NVIDIA's Vulkan decoder and QSV.

## 2026-12-02 - M5.2, step 2: sessions on a Direct3D 11 device

- A session made on an application's Direct3D 11 device takes BGRA8 textures of its adapter as
  inputs, and the pixels never pass through the host:
  - `vp9e_session_params` names the device and, optionally, the application's fence. The session
    opens the device of the runtime asked for that the Direct3D 11 device runs on, found by its
    adapter's LUID. An adapter that no device shares, such as a virtual display's, has none.
  - `vp9e_register_input` takes a texture of the session's size, created shareable by NT handle,
    from any Direct3D 11 device on the adapter. `vp9e_unregister_input` gives it back once the
    frames that read it are done.
  - A frame of `VP9E_FORMAT_D3D11_TEXTURE` names its input and the value of the application's
    fence to wait for. The GPU waits for the fence, copies the texture into device memory and
    converts it as BGRA.
  - Each frame sets a fence of the session's on the application's device once done.
    `vp9e_set_completion_event` arms a Win32 event on it for a ticket, and a lock made once the
    event is set finds the frame done.
  - NV12 textures are refused with the new `VP9E_ERROR_UNSUPPORTED`, and so are textures and
    events in a session not made on a device.
- The same in the Rust API: `Session::with_d3d11`, `register_input`, `unregister_input`,
  `completion_event` and `Picture::Texture`, and `AnySession::open_d3d11`.
- Checked, on CUDA and every Vulkan device:
  - Frames drawn into three registered textures, each frame submitted before Direct3D 11 draws its
    picture and signals, code to the bytes the same pictures give from host memory. Without the
    fence wait the first frame differs.
  - Every frame's completion event fires, and a lock that only checks then finds the frame.
  - Texture frames take nothing from the heap.
  - A C program drives the same through the C ABI on the default adapter, with CUDA and with
    Vulkan.

## 2026-12-02 - M5.2, step 1: Direct3D 11 textures and fences in the runtimes

- Both runtimes open what a Direct3D 11 device on the same adapter shares by NT handle:
  - A BGRA8 texture. CUDA maps an array over the imported memory; Vulkan binds an image to it. A
    batch copies the texture into a buffer at any offset and pitch of whole texels. On Vulkan the
    copy takes the image over from the external queue family and hands it back, in the general
    layout, as images shared with Direct3D 11 must be.
  - A fence, as a CUDA external semaphore or a Vulkan timeline semaphore. A batch waits for one
    value before its work and signals another once all of it is done. On CUDA the signal is queued
    at submit, after the batch's work, as Vulkan's comes with the submission.
- Each device reports its adapter's LUID (`CudaDevice::devices`, `VulkanInstance::device_info`):
  every CUDA and Vulkan device shares one with a Direct3D 11 adapter, which is how a session will
  find the device an application's Direct3D 11 device runs on.
- NV12 textures are not imported. Of the drivers checked, only the Radeon's Vulkan reads the
  chroma plane where Direct3D 11 put it: Vulkan on the Arc A380 looks for it at a 64 KiB boundary,
  Vulkan on the RTX 5060 reads zeros and stray bytes, and CUDA's NV12 array reads 1080p chroma
  wrong, though Direct3D 11's own readback shows the textures are right. NV12 from host memory is
  unaffected.
- A shared fence takes one signaller: Direct3D 11 refuses to signal a value below one another
  device has queued on it.
- Checked, on CUDA and every Vulkan device: a batch that copies a texture is submitted waiting
  for a fence Direct3D 11 has not signalled; only then does Direct3D 11 write a new picture into
  the texture and signal. The copy is that picture, byte for byte, at 333x199, 1x1 and 1080p, and
  Direct3D 11 sees the batch's signal. The Vulkan path is clean under the validation layer. GPU
  time to copy a 1080p texture into device memory, p50 of 20:

  | | 1080p BGRA8 |
  |---|---|
  | RTX 5060, CUDA | 53 us |
  | RTX 5060, Vulkan | 21 us |
  | Arc A380, Vulkan | 176 us |
  | Radeon iGPU, Vulkan | 478 us |

## 2026-12-02 - M5.1: the header for C++ callers

- `include/vp9e.h` is included once through `#pragma once` instead of an include guard.
- Every function is declared `noexcept` in C++, through `VP9E_NOEXCEPT`, which is empty in C. No
  exception can leave the library: each entry point catches a panic and returns a status.
- The C++ check compiles only while every function is `noexcept`.

## 2026-12-02 - M5.1, step 4: the C ABI

- `include/vp9e.h` declares the session as `vp9e.dll` exports it:
  - `vp9e_query_caps` describes a device of a runtime, CUDA or Vulkan: its name and a session's
    limits. Each runtime numbers its devices from 0, and the first number past the last gives
    `VP9E_ERROR_NO_DEVICE`.
  - `vp9e_session_create` opens the device and a session on it. `vp9e_session_destroy` waits for
    the frames in flight.
  - `vp9e_encode` copies an NV12 or BGRA picture at any pitch, submits the frame and gives its
    ticket at once.
  - `vp9e_lock_output` waits up to a timeout, then gives the frame in place, with its ticket, kind,
    quantizer, timestamp and the GPU time of each stage. `vp9e_unlock_output` frees its slot.
  - `vp9e_get_last_error_message` says why the calling thread's last failed call failed.
- Every structure starts with its `size`, which must be the library's exactly. Runtimes, formats
  and flags cross as integers, so a value out of range is refused instead of becoming an invalid
  Rust enum. A panic is contained at the call and returned as `VP9E_ERROR_INTERNAL`.
- What the C layer needed is in the Rust API:
  - `vp9e::runtime::AnySession`, a session on either runtime opened by device index, and
    `devices`, the names of a runtime's devices.
  - `Session::lock_raw` and `Session::unlock`: a lock held until released by ticket.
  - `Error::NoDevice`, and a message for every error.
- A machine with a GPU driver but no device lists no devices instead of failing. CUDA's `cuInit`
  returns `CUDA_ERROR_NO_DEVICE` there, and the Vulkan loader `VK_ERROR_INCOMPATIBLE_DRIVER`.
- Checked:
  - A C program, linked to a freshly built `vp9e.dll` through its import library, checks how the
    calls refuse bad arguments: null pointers, sizes, runtimes, devices, formats, flags, pitches
    and tickets.
  - On every device of each runtime, the program encodes 10 frames at 331x193 with 3 in flight,
    in both formats, with a key frame asked for. The bytes are the Rust API's and the same on
    every device, and libvpx and FFmpeg decode them to the same pictures.
  - Four faults planted in the C layer are each caught.

## 2026-12-02 - M5.1, step 3: locks with a timeout

- `Session::lock` takes a timeout. A frame not done in time returns `Timeout` and stays to be
  locked again. A zero timeout only checks, a nonzero one under a millisecond waits a millisecond,
  and `Duration::MAX` waits as long as it takes.
- `Gpu::wait_timeout` on both runtimes:
  - CUDA's events cannot be waited on with a timeout. Each batch ends with a host function on the
    stream that sets a Win32 event, before the batch's end event. The stream runs it in order, so
    the end completes only once the Win32 event is set.
  - Vulkan waits on its timeline semaphore with a timeout.
- A per-ticket Win32 event that applications can wait on themselves comes with Direct3D 11 input,
  from a D3D11 fence shared into either runtime. Vulkan has no Win32 event of its own without a
  D3D11 or D3D12 device, or a thread of the SDK's.
- Checked:
  - On every runtime, a lock that only checks finds a 1080p key frame, just encoded, not done; one
    that waits gets it. A session dropped with a frame pending waits for it.
  - Timed locks keep the frames free of heap allocations, on every runtime.

## 2026-12-02 - M5.1, step 2: frames without heap allocations

- Once a session has coded a few frames, encoding and locking more takes nothing from the heap: P
  frames, key frames asked for, NV12 and BGRA pictures alike.
  - The runtimes keep each batch's resources for the next batch: a pending result hands them back
    when it is dropped. CUDA keeps a batch's events; Vulkan its command pool, command buffer and
    timestamp queries. A steady stream of frames creates none.
  - `Gpu::timestamps` writes into the caller's slice instead of returning a vector.
  - The frame coders take their blocks from `vp9e::frame::Decisions`, uploaded once and copied on
    the GPU for each frame. `Decisions::new` holds an inter frame's decisions;
    `Decisions::partition` holds a key frame's squares. `IntraPolicy` is gone: `IntraFrameParams`
    takes the partition and the transform mode.
- Checked:
  - Under a counting allocator, the encoding thread makes no heap allocation in eight frames, two
    of them in flight, on every runtime. An allocation planted in `encode` makes the test fail.
  - The capture, the still screen, the scroll and the pans stay byte-identical on every runtime,
    and every frame passes `--check`. The GPU oracle and every test pass.

## 2026-12-02 - M5.1, step 1: an encoding session

- `vp9e::session::Session` encodes pictures from host memory on one GPU, the shape the SDK will
  have:
  - `Session::new` allocates everything up front: one slot per frame in flight, 2 to 16. Each slot
    owns what its frame writes, its upload, source, coded blocks, motion search and tiles, and the
    staging memory their parameters pass through. A frame reads only the previous slot's.
  - `encode` takes an NV12 or BGRA8 picture, copies it into its slot, records the whole frame in
    one submission and returns a ticket without waiting. The first frame, and any asked for, is a
    key frame; the others are P frames, as `vp9e-cli encode` coded them.
  - `lock` waits for a ticket's frame and gives its bytes in place. The headers are written into
    the slot's host-visible memory so that they end where the GPU gathers the tiles, and the frame
    needs no copy. The slot stays taken until the output is dropped; encoding while every slot is
    taken returns `Busy`.
  - Each frame's info gives its ticket, kind, quantizer, timestamp and the GPU time of each stage.
  - An opt-in readback gives each frame's reconstruction, levels and blocks, for checks.
  - Encoding and locking may run on different threads.
- The loop filter's level table moved from the reference crate into `vp9e-core`
  (`vp9e_core::loopfilter`), where the session can use it.
- `GpuBuffer::host_bytes` gives host memory's bytes in place.
- `vp9e-cli encode` runs on the session, its `--check` on the session's readback.
- Checked:
  - On CUDA, and on Vulkan on all three GPUs, the capture, the still screen, the scroll and the
    pans come out byte-identical to M4.5's, reconstructions included, and every frame passes
    `--check`.
  - Session tests on every runtime: NV12 and BGRA pictures, a key frame asked for midway, two and
    three frames in flight, each stream decoded by rusty_vp9 to the session's reconstructions.
    The session refuses a frame beyond its slots, a ticket it does not hold, a picture that does
    not fit its slices, and parameters out of range. One thread encodes while another locks.
  - The CPU and GPU oracles, with the level table moved.

## 2026-12-02 - M4.5, step 4: static superblocks settle first

- A superblock whose source has not changed now turns static only once coding it again gains
  nothing: when the previous frame skipped every block of it. Until then it is coded as any other,
  so unchanged content keeps the refinement that re-coding gives it, and freezes at that quality.
- Some blocks never settle. Re-coding an unchanged block can bring back a little residual every
  frame, in a two-frame cycle, with the loop filter on or off; 38 of the still screen's 510
  superblocks did. So an unchanged superblock also turns static after 8 unchanged frames, settled
  or not. By then the still screen has 99.6% of its refinement.
  - The GPU keeps each superblock's count of unchanged frames. A key frame codes every superblock
    afresh, so it restarts the counts: `StaticMap::restart`.
- Checked:
  - On every runtime, the GPU finds the same static superblocks as the CPU reference and counts the
    same unchanged frames. The previous frames' superblocks each kept a block unskipped, or none,
    and the counts start anywhere up to the limit. A restart clears the counts.
  - Sequences that keep half of their superblocks for three frames at a time code as the CPU
    reference does, are written as the CPU writer writes them, and decode in rusty_vp9, on every
    runtime.
  - Every runtime codes the same bytes for the capture, the still screen, the scroll and the pans.
    Each frame is the CPU reference's. FFmpeg's decoder, libvpx and the hardware decoders of all
    three GPUs return every frame as the encoder reconstructed it.
  - 27 deliberate errors in the change detection, the settling and the counts, the search's and
    the coder's static paths, the host's static blocks and the CPU reference each make the tests
    fail.
- Compared at q 100 with M4.4's encoder and step 3's, mean P frame and PSNR Y:

  | Sequence | M4.4 | Step 3 | Now |
  |---|---|---|---|
  | Still screen, 120 frames | 5.2 KB, 38.76 dB | 131 B, 37.84 dB | 1.0 KB, 38.73 dB |
  | Capture, 240 frames | 28.9 KB, 39.40 dB | 26.2 KB, 38.79 dB | 27.3 KB, 39.36 dB |
  | Scroll, 4 rows a frame | 6.8 KB, 40.85 dB | 6.5 KB, 40.84 dB | 6.5 KB, 40.84 dB |
  | Pan, 6 samples a frame | 7.8 KB, 41.51 dB | 7.7 KB, 41.51 dB | 7.7 KB, 41.51 dB |
  | Pan by fractions | 95.0 KB, 39.16 dB | 94.9 KB, 39.15 dB | 94.9 KB, 39.15 dB |

  The still screen refines for seven frames, then costs 129 bytes a frame, where M4.4 spent about
  4.4 KB a frame on it for good.
- GPU time of a P frame at 1080p, median (p99), without static superblocks and now:

  | GPU and runtime | Still screen | Capture | Scroll |
  |---|---|---|---|
  | RTX 5060, CUDA | 34.1 (94.4) to 4.3 (94.4) ms | 61.8 (132.7) to 52.0 (124.5) ms | 40.9 (97.6) to 40.7 (98.8) ms |
  | RTX 5060, Vulkan | 44.5 (114.6) to 4.2 (114.8) ms | 78.0 (163.9) to 64.6 (151.9) ms | 54.4 (120.1) to 53.4 (120.9) ms |
  | Arc A380, Vulkan | 144.1 (315.4) to 8.6 (315.2) ms | 252.0 (491.0) to 202.4 (445.0) ms | 202.3 (375.4) to 198.5 (376.8) ms |
  | Radeon iGPU, Vulkan | 328.0 (531.2) to 17.9 (523.6) ms | 420.8 (633.7) to 269.4 (523.6) ms | 358.2 (565.7) to 335.7 (568.4) ms |

  The frames that refine the still screen after its key frame cost what they did, which keeps its
  p99; the others take the median.

## 2026-12-02 - M4.5, step 3: static superblocks

- A new kernel, `static_sb`, compares each 64x64 superblock's source with the previous frame's,
  sample for sample, in every plane and over the visible frame. A superblock that matches is
  static.
- Every P frame now carries segmentation, its map coded against the previous frame's. Static
  superblocks go into segment 1, as libvpx's active map does with unchanged areas: its blocks skip,
  predict from LAST with the zero vector, and take a loop filter level 63 below the frame's, which
  turns the filter off for them.
  - A static superblock's blocks are the largest squares the frame's edges allow: one 64x64 block
    each in a 1080p frame.
  - The motion search leaves their blocks unsearched, and the mode decision skips them.
  - The map's probabilities are fixed, measured on the desktop capture, a still screen and a
    scroll. A block whose neighbours above and to the left kept their segments keeps its own all
    but 0.04% of the time, so a segment that does not change costs next to nothing.
- `vp9e::statics` holds the change detector, the map of static superblocks and the static
  segment's settings. `vp9e-cli encode` uses them. `--check` also compares the static superblocks
  with the CPU reference's comparison of the sources.
- Checked:
  - On every runtime, the GPU finds the same static superblocks as the CPU reference. The test
    pictures change in single samples up to the frame's edges, and past them, at odd and even
    sizes. The motion search leaves exactly the static superblocks' blocks unsearched.
  - Frames that keep half of the previous picture's superblocks code those as static blocks. Each
    frame is the CPU reference's and decodes in rusty_vp9, on every runtime.
  - Every runtime codes the same bytes for the capture, the still screen, the scroll and the pans.
    Each frame is the CPU reference's. FFmpeg's decoder, libvpx and the hardware decoders of all
    three GPUs return every frame as the encoder reconstructed it.
  - 16 deliberate errors in the change detection, the search's and the coder's static paths, the
    host's static blocks and the CPU reference each make the tests fail.
- Compared at q 100 with M4.4's encoder:

  | Sequence | P frame, before | P frame, now | PSNR Y, before | PSNR Y, now |
  |---|---|---|---|---|
  | Still screen, 120 frames | 5.2 KB | 131 B | 38.76 dB | 37.84 dB |
  | Capture, 240 frames | 28.9 KB | 26.2 KB | 39.40 dB | 38.79 dB |
  | Scroll, 4 rows a frame | 6.8 KB | 6.5 KB | 40.85 dB | 40.84 dB |
  | Pan, 6 samples a frame | 7.8 KB | 7.7 KB | 41.51 dB | 41.51 dB |
  | Pan by fractions | 95.0 KB | 94.9 KB | 39.16 dB | 39.15 dB |

  A static superblock keeps the quality its last coded frame gave it. The still screen stays at its
  key frame's 37.84 dB, where coding it again every frame refined it to 38.77 dB within ten frames
  at about 4.4 KB a frame. The capture's unchanged areas lose that refinement too.
- GPU time of a P frame at 1080p, from change detection to entropy coding, median (p99), before and
  now:

  | GPU and runtime | Still screen | Capture | Scroll |
  |---|---|---|---|
  | RTX 5060, CUDA | 34.3 (96.0) to 4.1 (4.8) ms | 63.8 (134.6) to 51.3 (129.1) ms | 40.4 (99.5) to 40.4 (100.6) ms |
  | RTX 5060, Vulkan | 45.1 (120.6) to 4.1 (4.7) ms | 77.6 (167.9) to 64.6 (153.3) ms | 54.5 (121.1) to 54.6 (124.4) ms |
  | Arc A380, Vulkan | 144.0 (315.5) to 8.6 (8.6) ms | 252.0 (491.1) to 200.7 (443.9) ms | 202.3 (375.3) to 198.5 (376.8) ms |
  | Radeon iGPU, Vulkan | 328.1 (536.2) to 17.8 (18.0) ms | 420.8 (635.1) to 263.5 (505.0) ms | 358.3 (565.6) to 335.5 (568.2) ms |

## 2026-12-02 - M4.5, step 2: segment ids on the GPU

- Mode-info cells carry each block's segment id in bits 16-18. The host packs it with a block's
  decisions, `inter_sb` keeps it, and the cells the GPU returns hold it.
- The tile kernel codes the ids as `vp9e-core` does, reading the frame's segmentation from a
  buffer beside its parameters.
  - Under a map update, the segment tree codes each id.
  - On inter frames with temporal prediction, each block codes a flag for whether it takes the id
    the previous map predicts, and the tree only when it does not. The prediction is the smallest
    id over the previous frame's cells the block covers inside the frame. The flag's context
    counts the above and left blocks' flags, the left one never read across a tile's left edge.
  - It leaves out what a block's segment implies: the skip flag and the inter mode in a skip
    segment, and the reference in a segment that fixes it.
- The previous frame's cells stand in for the decoder's segment map. They hold it when every frame
  with segmentation updates the map and, once one has, every frame up to the next key frame has
  segmentation. `EntropyFrame` documents the rule.
- The loop filter takes each block's levels from its segment.
- `vp9e-cli oracle --gpu` gives the GPU's P frames random segmentation, always with a map update.
- Checked:
  - The GPU's tiles equal the CPU writer's on CUDA, and on Vulkan on all three GPUs. At nine
    sizes the test codes key and inter frames without segmentation, with ids coded by the tree and
    with none sent, and three inter frames with ids coded against the previous map.
  - The GPU's loop filter equals the reference's with random segment ids and segment levels, on
    every runtime.
  - On each runtime, the GPU oracle's 44 streams decode to the reference's pictures in rusty_vp9,
    FFmpeg's decoder and libvpx, and the runtimes' streams are identical. The CPU oracle's 220
    streams decode too.
  - The hardware decoders of all three GPUs return every picture they decode as the encoder
    reconstructed it. AMD's D3D11VA decoder refuses 1080p frames from about 2.5 MB, below the raw
    picture's 3.1 MB: rate control will need a cap under that.
  - 24 deliberate errors in the GPU's segment coding, in its use of the ids and in the host's
    packing each make the tests or the GPU oracle fail.

## 2026-12-02 - M4.5, step 1: segment ids in the bitstream

- `vp9e-core` codes each block's segment id, in key frames and inter frames, under a map update
  or without one.
  - Key frames code ids with the segment tree.
  - Inter frames predict each id from the decoder's previous map: the smallest id over the
    cells the block covers inside the frame.
  - With temporal prediction a block codes whether it takes that id, and the tree only when not.
  - `Frame` takes the decoder's previous map, which a frame replaces only when it has
    segmentation on and updates the map, and which key frames clear.
- Test streams give key frames and P frames random segmentation:
  - maps coded outright or against the previous map;
  - features for each segment: a loop filter level, skip, and a reference;
  - `streams::DecoderState` keeps what a decoder keeps between frames, the loop filter's
    adjustments and the segment map.
  - The last P frame codes no map, so its blocks take the predicted ids.
- Two decoders constrain the streams, and the encoder too:
  - AMD's D3D11VA decoder keeps applying segment 0's loop filter level once a later frame turns
    segmentation off, so segment 0 carries no features.
  - rusty_vp9 reads a key frame block's skip flag even when its segment implies it, so key frames
    have no skip segments.
  - The specification, libvpx, FFmpeg, NVIDIA's decoders and Intel's do neither.
- Checked:
  - With four seeds, the CPU oracle's 220 streams decode to the reference's pictures in
    rusty_vp9, FFmpeg's decoder and libvpx.
  - The hardware decoders of all three GPUs return every picture they decode as the encoder
    reconstructed it.
  - 12 deliberate errors in the id coding and in the decoder's state each make the tests fail.

## 2026-12-01 - M4.4, step 3: the loop filter's level from the quantizer

- `vp9e-cli encode` filters every frame at libvpx's realtime level for the quantizer,
  `vp9e_core::cost::filter_level`, from `vp9_picklpf.c`. It is a linear fit of the level
  libvpx's search finds to the AC step, 4 lower on key frames. At q 100 that is 13, and 9 on the
  key frame, the levels libvpx's own stream carries.
  - Like libvpx, it keeps the decoder's default adjustments, which raise intra blocks by 1 at
    levels below 32.
- Checked:
  - Each of the capture's 240 frames, filtered, is the CPU reference's.
  - Every runtime codes the same bytes.
  - FFmpeg's decoder, libvpx and the hardware decoders of all three GPUs return every frame as
    the encoder reconstructed it.
- Compared at q 100 with libvpx's realtime mode and with the unfiltered encoder of M4.2:

  | Sequence | vp9e P frame | PSNR Y, unfiltered | PSNR Y, filtered | libvpx |
  |---|---|---|---|---|
  | Capture, 240 frames | 28.9 KB | 38.9 dB | 39.4 dB | 21.4 KB, 40.8 dB |
  | Scroll, 4 rows a frame | 6.8 KB | 40.4 dB | 40.8 dB | 4.9 KB, 42.4 dB |
  | Pan, 6 samples a frame | 7.8 KB | 40.6 dB | 41.5 dB | 14.4 KB, 42.9 dB |
  | Pan by fractions | 95 KB | 39.0 dB | 39.2 dB | 61 KB, 40.4 dB |

  The filter gains 0.2 to 1 dB for about the same bits.
- The filter at 1080p, level 13, median (p99):

  | GPU and runtime | Loop filter |
  |---|---|
  | RTX 5060, CUDA | 5.1 (5.4) ms |
  | RTX 5060, Vulkan | 12.8 (13.3) ms |
  | Arc A380, Vulkan | 15.9 (16.0) ms |
  | Radeon iGPU, Vulkan | 24.4 (24.8) ms |

  Each of its 62 dispatches, one per diagonal, does little work. The gap between CUDA and Vulkan on
  the same GPU is likely the cost of each dispatch, not yet measured.

## 2026-12-01 - M4.4, step 2: the loop filter on the GPU

- A new kernel, `loop_filter`, filters a coded frame's reconstruction in place, as `vp9e-ref`'s
  filter does.
  - Superblocks go on diagonals of twice the row plus the column, one workgroup each. A
    superblock's filters reach 8 samples into its left and upper neighbours. The corner of the
    upper neighbour that it filters is also filtered by the upper-right superblock. So each
    superblock follows its left and upper-right neighbours, as raster order requires.
  - Per plane, a superblock and the 8 rows and columns beyond its upper and left edges are
    staged in shared memory. Each thread filters one row across the vertical edges, then one
    column across the horizontal edges, in the specification's order.
- `vp9e::loopfilter::FrameFilter` records it after a frame's coding. The level table, by segment,
  reference and mode type, comes from the host. `vp9e-cli oracle --gpu` gives its GPU frames
  random levels, sharpness and adjustments, and each frame predicts from the filtered one before
  it.
- Slang 2026.23 fails an internal assertion when a kernel reads an array member of a parameter
  struct that also holds pointers. The level table has a struct of its own, behind a pointer.
- Checked:
  - On random pictures and grids of every block shape, intra and inter, skipped or not, in every
    transform mode, the kernel filters every sample as `vp9e-ref` does, on CUDA and on Vulkan on
    all three GPUs.
  - The GPU oracle's 44 filtered streams pass rusty_vp9, FFmpeg's decoder and libvpx, and come
    out byte-identical from every runtime.
  - The hardware decoders return every picture they decode as the encoder filtered it. Their
    refusals are the known ones: NVIDIA's decoders take nothing below 128x128, and AMD's D3D11VA
    refused a 1080p q 1 frame larger than the raw picture.
  - 29 deliberate errors in the kernel, from the schedule to the wide filter's last tap, each make
    the GPU test fail. One survived a first round, sharpness 4 filtering as 5 does: the test now
    filters every frame at every sharpness.

## 2026-12-01 - M4.4, step 1: the loop filter on the CPU

- `vp9e-ref` has the loop filter (`loopfilter`), written from the specification's process:
  superblocks in raster order, and in each, plane by plane, the vertical edges and then the
  horizontal ones, edge after edge. For each point of an edge it works out:
  - whether to filter, from the block's size, transform size, skip flag and prediction;
  - how wide a filter it may take, the 4x4 transforms widened on 32-sample boundaries and
    chroma's narrowed at the frame's last column and row;
  - its level, from the frame's, the segment's, and the adjustments by reference and mode;
  - then the narrow filter, or the wide filter over 8 or 16 samples.
- The adjustments persist from frame to frame in a decoder; `loopfilter::Deltas` keeps them the
  same way, and key frames reset them.
- Test streams now filter every frame, with a random level, sharpness and adjustments. Each frame
  predicts from the filtered frame before it.
  - The last P frame also gives its segment a level of its own, absolute or relative.
  - Synthetic pictures gained flat areas, where the widest filter applies, and the P frames skip
    some blocks, intra ones among them.
- A stream's last P frame repeats its reference. Its picture now repeats the reference's edges
  past the visible area, as a decoder's prediction does, since the loop filter reads samples
  there.
- Checked:
  - With four seeds, the CPU oracle's 220 streams of four frames decode to the filtered pictures
    in rusty_vp9, FFmpeg's decoder and libvpx.
  - The hardware decoders of all three GPUs return the same pictures for every stream they
    accept. NVIDIA's take nothing below 128x128, and AMD's D3D11VA refused a 1080p q 1 frame
    larger than the raw picture, as before.
  - 37 deliberate errors in the filter, from the level table to the wide filter's last tap, each
    make `vp9e-ref`'s tests fail. Four survived a first round, which led to the flat areas and
    the skipped blocks.

## 2026-12-01 - M4.2, step 3: mode decision on the GPU

- The GPU decides each block of a P frame itself, on a partition the host gives: 16x16 blocks
  for `vp9e-cli encode`. It decides in the wavefront that codes the frame, so every candidate is
  exact. For each block:
  - the candidates are ZEROMV; NEARESTMV and NEARMV with the vectors the decoder will derive;
    NEWMV with the motion search's vector; and intra DC, V, H and TM;
  - each is scored by its luma prediction's sum of absolute differences, plus the bits its
    choice costs weighed by libvpx's `sad_per_bit` for the quantizer;
  - an inter block's residual is then dropped, and the block skipped, when the squared error it
    removes is not worth its estimated bits weighed by libvpx's `rdmult`. This is libvpx's
    realtime rule (`vp9_pickmode.c`), measured on the real transform and quantizer.
- Bit costs come from the frame's probabilities: `vp9e_core::cost` holds libvpx's table of
  costs in 1/512 bits, the cost of each leaf of a tree, and libvpx's two weights for a quantizer.
- Skip is a decision. A block marked skipped keeps its prediction, in the GPU's coder and in
  `encode_inter_frame`, so the CPU reference reproduces a frame from the GPU's own decisions.
- `vp9e-cli encode` searches and decides every P frame on the GPU. Beside the IVF file it writes
  each reconstruction's MD5, which `vp9e-play` checks decoders against.
- Checked:
  - Given the GPU's decisions, the CPU reference codes the same frames, byte for byte. This
    holds on CUDA and on Vulkan on all three GPUs, at 11 sizes, in every transform mode, from
    random partitions, and over the 240 frames of a desktop capture.
  - CUDA and every Vulkan device decide alike.
  - Blocks moved by a known vector take that vector exactly and are skipped. Flat grey after
    texture is coded intra. New texture is coded as well as the key frame.
  - Every frame of the capture decodes to the encoder's reconstruction in FFmpeg's decoder,
    libvpx, and the hardware decoders of all three GPUs (D3D11VA, NVDEC, Vulkan video, QSV).
  - 16 of 17 deliberate errors in the new code make the tests fail. The one left weighs the
    rate 64 times too heavily, which changes how many bits are spent, not what decoders see; the
    weights themselves are unit-tested.
- The decision's sums and the coder's prediction come from one function, so they cannot drift
  apart. It passes whole-sample positions through without filtering, which every filter's
  phase 0 does anyway.
- Compared at q 100 with libvpx's realtime mode (speed 8, same quantizer, no adaptive
  quantization), on a 1080p desktop capture and on three moves of one of its frames, the last by a
  fraction of a sample with VP9's own filter:

  | Sequence | vp9e P frame, mean | libvpx P frame, mean | vp9e PSNR Y | libvpx PSNR Y |
  |---|---|---|---|---|
  | Capture, 240 frames | 28.8 KB | 21.4 KB | 38.9 dB | 40.8 dB |
  | Scroll, 4 rows a frame | 6.4 KB | 4.9 KB | 40.4 dB | 42.4 dB |
  | Pan, 6 samples a frame | 8.3 KB | 14.4 KB | 40.6 dB | 42.9 dB |
  | Pan, 0.75 rows and 1.25 samples a frame | 95 KB | 61 KB | 39.0 dB | 40.4 dB |

  - Before mode decision, every block ZEROMV, the capture took 265 KB per P frame at 37.0 dB.
  - A frame where nothing changed costs 5.1 KB, the mode info of 8160 skipped blocks at the
    default probabilities. The static segment (M4.5) and larger blocks (M6) remove most of it.
  - P frames code above their key frame, as libvpx's do. libvpx's key frame is 2.5 dB better,
    with a loop filter and better partitions and intra modes, and the PSNR gap follows it. Those
    are M4.4 and M6.
  - The fractional pan is the weak case: every fourth frame returns to a whole-sample offset,
    where the sharp picture must be rebuilt from filtered predictions.
  - PSNR compares both inputs with the same colour tags. Left to itself, FFmpeg converts an
    untagged raw input to the colour space a stream signals, BT.709 for vp9e and none for libvpx,
    and understates vp9e by up to 4 dB a frame.
- Measured at 1080p on the capture, median per P frame, coding each frame of 30 against the one
  before it:

  | GPU and runtime | Search | Decide and code | Code all ZEROMV | Entropy |
  |---|---|---|---|---|
  | RTX 5060, CUDA | 6.2 ms | 43 ms | 26 ms | 75 ms |
  | RTX 5060, Vulkan | 7.3 ms | 46 ms | 25 ms | 93 ms |
  | Arc A380, Vulkan | 39 ms | 182 ms | 76 ms | 174 ms |
  | Radeon iGPU, Vulkan | 179 ms | 266 ms | 151 ms | 158 ms |

  The decision costs the RTX 5060 about 17 ms a frame, the other two GPUs over 100 ms. Like the
  rest of the inter path it favours being right over being fast; speed is M6's work, toward the
  latency target.

## 2026-12-01 - M4.2, steps 1 and 2: coding sequences, and motion search on the GPU

- `vp9e-cli encode` codes a raw I420 sequence on the GPU into an IVF file and reports its size
  and quality. The key frame is coded in 16x16 blocks, and each P frame on the decisions the CLI
  gives it. With `--check`, the CPU reference encoder codes every frame again from the GPU's
  decisions, and the two must agree. For now every block of a P frame is ZEROMV: the
  baseline motion search is measured against.
- Motion search on the GPU (`vp9e::motion`, kernels `downsample` and `motion_search`). For each
  16x16 block, one workgroup:
  - tries every vector within 16 samples at a quarter of the size, up to 64 samples at full size;
  - refines the best by up to 2 samples at half size, then at full size, where the zero vector
    is always a candidate;
  - refines it to half, quarter and, where high precision is allowed, eighth samples, predicting
    with the frame's interpolation filter as the decoder will.
  Costs are sums of absolute differences. Ties go to the shorter vector, then to the earlier
  candidate, so every runtime finds the same vectors.
- `vp9e_ref::inter::translate` moves a picture by a vector with VP9's own filters, which makes
  content whose motion is known exactly.
- Checked: on textured pictures moved by whole, half, eighth-sample and 62.5-sample vectors, with
  the regular and the sharp filter, every block clear of the frame's edges finds its vector
  exactly, on CUDA and on Vulkan on all three GPUs. On synthetic content full of ties, CUDA and
  every Vulkan device find the same vectors.
- Measured at 1080p on a desktop capture, median per frame, refining to quarter and to eighth
  samples:

  | GPU and runtime | Quarter | Eighth |
  |---|---|---|
  | RTX 5060, CUDA | 5.2 ms | 6.5 ms |
  | RTX 5060, Vulkan | 5.7 ms | 7.7 ms |
  | Arc A380, Vulkan | 33 ms | 43 ms |
  | Radeon iGPU, Vulkan | 132 ms | 179 ms |

  The fractional refinements recompute the filter's first pass for every sample, as the first
  inter kernel does, and take half of the time or more.
- The encoder does not use the vectors yet. Mode decision, which does, is the next step.

## 2026-12-01 - M4.3: inter frames on the GPU, for given decisions

- The GPU codes inter frames. The host gives each block's decisions; motion search and mode
  decision on the GPU come next (M4.2). The new kernel, `inter_sb`, works through the frame in the
  same superblock wavefront as the key-frame kernel. For each block it:
  - settles the motion vector the decoder will derive;
  - predicts an inter block with any of the four interpolation filters;
  - codes the residual of inter and intra blocks.
- Given the same decisions, its motion vectors, skip flags, levels and reconstruction equal
  `encode_inter_frame`'s, on CUDA and on Vulkan on all three GPUs.
- Each frame's reconstruction and motion vectors stay on the GPU, as the next frame's reference
  and previous-frame vectors (`FrameOutput`).
- The tile kernel codes inter frames: the intra-or-inter flag, the reference, the inter mode, the
  motion vector difference, and the tokens of inter blocks. Its bytes equal the CPU writer's,
  including on CPU-coded frames with rectangular blocks and directional intra modes.
- The tile kernel's parameters outgrew push constants and moved into a buffer. AMD's Vulkan driver
  lost stores through pointers taken from a copy of that struct, so the kernel reads the struct
  through its pointer.
- `vp9e-cli oracle --gpu` codes the P frames on the GPU too, on random decisions.
- Checked:
  - On CUDA and on Vulkan on all three GPUs, the oracle's 44 GPU streams (key frame and two P
    frames on the GPU, the repeat P frame on the CPU) pass rusty_vp9, FFmpeg's VP9 decoder and
    libvpx, and come out byte-identical from every runtime.
  - In the hardware decoders, every picture returned matched. QSV and Intel's D3D11VA decoded
    all 44 streams. The refusals are the known ones: NVIDIA's decoders take nothing below
    128x128, and D3D11VA on NVIDIA and AMD refused a 1080p q 1 key frame larger than the raw
    picture.
  - 28 deliberate errors in the new kernel code each make the GPU tests fail.
- A limit of the one-thread-per-tile entropy coder: a single-tile 1080p frame of the oracle's
  noisy pictures takes one thread 2.3 to 2.4 s, past Windows' two-second GPU watchdog. NVIDIA's
  Vulkan driver then sometimes loses the device. The previous coder was as slow. On the GPU the
  oracle now gives frames of a megapixel or more at least four tiles, until the parallel bool
  coder planned for M6 lifts the limit.
- Measured at 1080p, q 100, 4x4 tiles, median per frame, on random square blocks and on 16x16
  NEWMV blocks:

  | GPU and runtime | Inter, random | Inter, 16x16 | Entropy |
  |---|---|---|---|
  | RTX 5060, CUDA | 44 ms | 36 ms | 210 ms |
  | RTX 5060, Vulkan | 36 ms | 31 ms | 204 ms |
  | Radeon iGPU, Vulkan | 201 ms | 292 ms | 403 ms |
  | Arc A380, Vulkan | 171 ms | 138 ms | 461 ms |

  This first inter kernel favours being right over being fast. It recomputes the filter's first
  pass for every sample, and predicts in the wavefront, which inter prediction does not need.

## 2026-12-01 - M4.1: inter frames on the CPU

- `vp9e-core` codes inter frames with real decisions. Inter blocks predict from LAST with
  NEARESTMV, NEARMV, ZEROMV or NEWMV, intra blocks sit among them, and either kind carries
  residual or is skipped.
  - Motion vector prediction (`mvref`): the candidate lists and the inter mode's context, from
    the blocks coded before in the tile and from the previous frame's vectors. A frame carries
    the previous frame's grid for it (`Frame::prev_blocks`).
  - Motion vector coding, with and without eighth-sample precision.
  - The intra-or-inter and reference contexts, and the intra mode probabilities of inter frames.
- `vp9e-ref`:
  - Inter prediction with all four interpolation filters, written from the specification.
  - `encode_inter_frame` codes the frame a grid describes. It settles each block's vector as the
    decoder will derive it, predicts the block from LAST, and codes its residual as key frames do.
- Test streams now hold a key frame, then P frames with random partitions, modes, vectors (up to
  512 samples), filters and precision, then a P frame that repeats its reference. Each coded P
  frame takes a new picture, or its reference's picture again so that blocks with a zero vector
  are skipped. With `--gpu`, the oracle codes the key frame on the GPU and the P frames on the
  CPU.
- The interpolation filters and the motion vector candidate tables are generated from libvpx's
  `vp9_filter.c` and `vp9_mvref_common.h`, now vendored.
- Checked:
  - The oracle's streams with 4 seeds, 220 streams of 4 frames, decode identically in rusty_vp9,
    FFmpeg's VP9 decoder and libvpx.
  - With `--gpu`, on CUDA and on Vulkan on all three GPUs, the 44 streams pass the same decoders
    and come out byte-identical from every runtime.
  - In the hardware decoders, through `vp9e-play`, every picture returned matched. QSV decoded
    every stream. The refusals are the known ones:
    - NVIDIA's decoders take nothing below 128x128.
    - D3D11VA on NVIDIA and AMD refused 1080p streams at q 0 and 1, whose frames are larger than
      the raw picture.
    - D3D11VA on Intel refused six small streams at q 0 and 1, each with a frame at 1.66 times
      the raw size or more. It took every frame up to 1.47 times.
  - 32 deliberate errors in motion vector prediction, motion vector coding, the inter-frame syntax
    and inter prediction each make the tests fail. One of them codes inter-frame partitions with
    the key-frame probabilities. The specification's text says to do that, but no decoder does.

## 2026-12-01 - M3.2: the encoder's kernels on Vulkan, on all three GPUs

- Every GPU test of the encoder runs on CUDA and on every Vulkan device: colour conversion,
  transforms, intra key frames and entropy coding. All pass on an RTX 5060, a Radeon iGPU and an
  Arc A380.
- `vp9e-cli oracle --gpu` takes a runtime: `cuda`, or `vulkan:N` for the Vulkan loader's Nth
  device.
- On all four, the oracle's 44 GPU streams pass every decoder. They come out byte-identical, with
  identical checksums, from CUDA and from Vulkan on the RTX 5060, the Radeon and the Arc.
- Kernel parameters now hold scalars and addresses only. Intel's Vulkan driver read the
  transform test kernel's quantizer, an array nested in its push constants, from the wrong
  offsets, and the inverse transforms came out zero. The quantizer now comes from a buffer, as
  the intra kernel's always has.
- Measured at q 100 with 64x64 blocks and 4x4 tiles, median per frame:

  | GPU and runtime | Intra, 1080p | Entropy, 1080p | Intra, 1580x852 | Entropy, 1580x852 |
  |---|---|---|---|---|
  | RTX 5060, CUDA | 11.9 ms | 199 ms | 9.6 ms | 51 ms |
  | RTX 5060, Vulkan | 10.4 ms | 199 ms | 9.1 ms | 50 ms |
  | Radeon iGPU, Vulkan | 78.3 ms | 394 ms | 50.5 ms | 98 ms |
  | Arc A380, Vulkan | 36.8 ms | 504 ms | 29.0 ms | 125 ms |

  The 1080p frame is noisy synthetic content at 6.7 bits a pixel; the 1580x852 frame is a desktop
  at 0.5. Vulkan is as fast as CUDA on the same GPU.

## 2026-12-01 - M3.1: the Vulkan runtime of the GPU trait

- `vp9e-gpu`: the Vulkan runtime implements the `Gpu` trait, so the encoder runs on Vulkan
  unchanged.
  - One compute queue, at the highest global priority the driver permits, found through
    `VK_KHR_global_priority`'s query. That is realtime on an Arc A380 and high on a Radeon iGPU.
    An RTX 5060 stays at the default: its driver refuses more to an unprivileged process.
  - On NVIDIA, each batch runs at a raised occupancy priority (`VK_NV_compute_occupancy_priority`).
    That ranks our work against the process's other compute work, not against other processes.
  - Each batch records into a command buffer of its own, with a memory barrier between
    operations, so work runs in the order recorded, as on CUDA.
  - A timeline semaphore marks completion, and timestamps come from a query pool.
  - Device memory is device-local. Host memory is host-visible and coherent, cached where
    possible, and in system memory where the GPU has its own, like CUDA's pinned memory.
  - Dropping a buffer, a kernel or a pending result waits for the work submitted before it.
- Tests: on all three GPUs, the smoke kernel's round trip, fills, kernels on host memory, error
  cases and use from a second thread match the reference. Under the Vulkan validation layer, with
  synchronization validation, nothing is reported; with a barrier removed, the hazards are.

## 2026-12-01 - M2.5: `vp9e-play`, and the first GPU path through hardware decoders

- `vp9e-play` decodes VP9 IVF streams with the machine's FFmpeg, in software or on a GPU's
  decoder: D3D11VA, CUDA (NVDEC), Vulkan or Intel's QSV.
  - FFmpeg 4 to 9 is loaded at run time, with no FFmpeg header and nothing linked.
  - It checks each picture's MD5 against the checksums beside the stream, and reports the time
    from frame in to picture in system memory.
  - Where hardware was asked for, a picture decoded in software is a failure: FFmpeg falls back
    to software silently when a device cannot decode a stream.
- `vp9e-cli oracle` changes:
  - `--gpu` codes each key frame on the GPU and checks it against the CPU reference encoder, given
    the GPU's decisions.
  - `--keep` writes each stream's per-frame checksums beside it.
  - A 1920x1080 size joins the streams.
- `vp9e-core::ivf` reads IVF files.
- `vp9e-ref::md5` provides MD5, and `Picture::md5` the frame checksum, which equals FFmpeg's
  framemd5 for `yuv420p`.
- Checked on 44 streams whose key frames the GPU coded: 1x1 to 1920x1080, q 1 to 255, every block
  size and transform mode, up to 4x4 tiles, each key frame followed by three P frames that repeat
  it. Every picture that a decoder returned matches the encoder's reconstruction. The decoders:
  - software: FFmpeg's vp9 and libvpx, and rusty_vp9;
  - D3D11VA on an RTX 5060, a Radeon iGPU and an Arc A380;
  - NVDEC and Vulkan on the RTX 5060;
  - QSV on the Arc A380.
- What the decoders refused:
  - NVIDIA's VP9 decoders start at 128x128. Smaller streams fall back to software.
  - D3D11VA on the NVIDIA and AMD GPUs refuses a 1080p key frame of 3.97 MB coded at q 1, which
    is larger than the raw picture. The other decoders take it. Rate control will keep frames
    below the raw size.
  - The AMD and Intel drivers have no Vulkan VP9 decoding.
  - QSV works through Intel's decoder's own session. With an FFmpeg QSV device it fails to open
    a session, from FFmpeg's own command line too.

## 2026-12-01 - M2.5: the CUDA context reserves only the stack its kernels need

- `vp9e-gpu`: the CUDA driver reserves each thread's stack for every thread the device can hold
  at once, 1 KiB a thread by default, for as long as the context lives. The context now starts
  with none and grows it as kernels load, to the most local memory any of them uses, so no
  launch has to grow it. On an RTX 5060, a 1080p key-frame encoder drops from 128 MiB of video
  memory to 102 MiB, and its CUDA context from 100 MiB to 56 MiB.
- Tests on CUDA: a new context has no stack, and loading kernels gives each thread what the
  hungriest of them needs.

## 2026-12-01 - M2.4: entropy coding on the GPU

- `vp9e-kernels`: `tile_entropy` codes a key frame's tiles, one thread per tile, into slots of
  device memory: each superblock's partition tree, each block's skip flag and intra modes, and
  each transform block's tokens, with libvpx's bool encoder. It ports vp9e-core's tile writer.
  Every context is read from data: partition, skip and mode contexts from the mode-info grid,
  token contexts from a nonzero map, one word per 4x4 unit, that `intra_sb` now writes. So tiles
  need nothing from each other, tile rows included, although VP9's above contexts run across
  them.
- `gather_tiles` copies the coded tiles into host memory in the same submission, as the frame
  carries them: each tile but the last after its size as a 4-byte big-endian integer. Only the
  coded bytes cross the bus. A tile that overflows its slot is reported, never truncated.
- `vp9e-core::frame::write_headers` writes a frame's uncompressed and compressed headers on their
  own. The host writes them and appends the GPU's tiles.
- `vp9e`: the `entropy` stage. Its tables and the default probabilities are uploaded once: key
  frames code with the defaults, as the CPU writer does. Forward probability updates, and the
  symbol counts that drive them, come later. `IntraFrameParams` now takes the whole tile layout.
- Tests on CUDA:
  - The intra test's 128 key frames, now at eight sizes up to 1100x40 with up to four tile
    columns and four tile rows, come out of the GPU byte-identical to the CPU writer given the
    GPU's decisions, and decode to the GPU's reconstruction.
  - On 72 key frames that the CPU reference encoder coded from random partitions and modes
    (rectangular blocks, all ten intra modes, every transform mode and tile layout), the GPU's
    tiles are byte-identical to the CPU writer's. The nonzero map is set past the frame's edge,
    where the coder must not read.
  - A tile that overflows its slot is reported.
  - Mutating any of 21 rules makes them fail: contexts at tile and frame edges, partitions,
    carries, the superframe-marker guard, token contexts, transform types and scans, extra bits,
    and the gather's size markers.
- A thread-local array in a CUDA kernel reserves its size for every thread the GPU can run at
  once, for the life of the context. The 4 KiB token cache cost 144 MiB on an RTX 5060 until it
  moved to workgroup memory. A 1080p key-frame encoder now uses 128 MiB of video memory, 100 MiB
  of it the CUDA context's own.
- Measured on an RTX 5060 at q 100, median: a 1580x852 desktop frame (0.5 bits a pixel) takes
  50 ms to entropy-code with 4x4 tiles and 127 ms with 4x1. A noisy synthetic 1080p frame (6.7
  bits a pixel) takes 213 ms and 695 ms. The gather takes 0.01 to 0.2 ms. One serial coder per
  tile is far from realtime: at low bitrates the search for each transform block's last nonzero
  level dominates, at high bitrates the bool coding itself.

## 2026-12-01 - M2.3: intra key frames on the GPU

- `vp9e-kernels`: `intra_sb` codes a key frame one superblock per workgroup, one anti-diagonal of
  superblocks per dispatch, so every block's upper and left neighbours are reconstructed before
  it. For each block it picks the luma and chroma modes among DC, V, H and TM by the sum of
  absolute differences of predicting the whole block. Then it codes every transform block,
  4x4 to 32x32, in the residual syntax's order: the specification's intra prediction, the forward
  transform, quantization and the specification's reconstruction.
- `kernels/lib/transform.slang`: libvpx's forward transforms, translated line by line from its C;
  the specification's inverse transforms; and libvpx's realtime quantizer.
- Coarse quantization of sharp, high-contrast edges can overshoot so far that the inverse
  transform leaves the 16-bit range the specification requires, and decoders then disagree. Both
  encoders now halve such a block's levels until it conforms. `vp9e-ref::transform::reconstruct`
  refuses such levels without touching the picture.
- `vp9e`: the `intra` stage. A fixed partition policy uses squares of one size, split where the
  frame's edges force it, with the largest transform the block and the transform mode allow.
- The quantizer's parameters move to `vp9e-core::quant`, so the encoder no longer needs the
  reference crate.
- Tests on CUDA:
  - The transform module matches vp9e-ref on random blocks of every size and type, including
    the halving of overshooting levels.
  - 112 key frames (seven sizes, every block size and transform mode, random quantizers and
    tiles) match the CPU reference encoder: given the GPU's modes, the reference computes the
    same skip flags, levels and reconstruction, and rusty_vp9 decodes the frames to it.
  - Mutating an edge rule, a transform type, the skip flag, the tile edge or the halving makes
    them fail.
- Measured at 1080p on an RTX 5060, before any optimization: 11 ms per key frame with 64x64
  blocks, 27 ms with 16x16 and 83 ms with 8x8 blocks and 4x4 transforms.

## 2026-12-01 - M2.2: colour conversion on the GPU

- `vp9e-kernels`: `convert_bgra` and `convert_nv12` turn BGRA8 or NV12 input into the encoder's
  source picture: planar 4:2:0, BT.709 limited range, each plane padded to 64 luma samples by
  repeating its last visible column and row. Chroma averages the four pixels it covers. The
  arithmetic is integer fixed point, so every backend gives the same samples, and gray maps to
  exactly 128.
- `vp9e-ref::color`: the CPU reference for both conversions.
- `vp9e`: the first pipeline stage, `source`: the GPU picture and a converter that records
  either conversion into a batch, from any buffer, host or device, at any 4-byte-aligned pitch.
- Tests: on CUDA, both conversions equal the reference sample for sample, padding included, at
  eight sizes from 1x1 to 1920x1080 with random pitches.
- Measured at 1080p on an RTX 5060: converting BGRA8 straight from pinned host memory takes
  0.58 ms. Copying it to device memory first takes 0.36 ms, then the conversion 0.07 ms.

## 2026-12-01 - M2.1: the GPU trait, the CUDA runtime on it, and the driver floor

- `vp9e-gpu`: the `Gpu` trait the encoder is written against. It covers device and pinned host
  buffers, kernels, and batches of copies, fills, dispatches and timestamps. Submitting a batch
  gives a pending result to wait on or poll, with its timestamps once done. Work runs in the order
  recorded.
- The CUDA runtime implements it. All work runs on one stream at the highest priority the context
  allows, and the host thread sleeps rather than spins while it waits. Every object holds the
  context and makes it current only around its own driver calls, so a device can be used from any
  thread, beside a host application's own CUDA work. Host buffers are mapped, so kernels can read
  and write them in place.
- The CUDA backend's driver floor is now the R525 line (CUDA 12.0), on Maxwell GPUs and later.
  `scripts/fetch-nvrtc.sh` fetches CUDA 12.0's NVRTC, pinned by version and SHA-256, and
  `scripts/build-kernels.sh` builds PTX with it for sm_50, so a CUDA toolkit is no longer needed.
  A test fails if a committed PTX module is anything but PTX ISA 8.0 for sm_50.
- `vp9e-sys`: seven driver entry points that nv-codec-headers 11.0 lacks (priority streams, pinned
  host memory, event timing, 32-bit fills), declared by hand from CUDA 12.0's `cuda.h`.
- Kernels declare their whole workgroup shape, which CUDA launches need.

## 2026-12-01 - M1.6: the decoder oracles

- `vp9e-cli oracle` codes 50 test streams with the CPU reference encoder: ten sizes from 1x1 to
  1100x40, quantizers from lossless to 255, every tile-column count each width allows. Each
  stream is a key frame with residual, then three P frames that repeat it. Every frame must
  decode to exactly the reference reconstruction in each available decoder: rusty_vp9 in
  process, FFmpeg's native decoder, and libvpx through FFmpeg. A mismatch is reported by frame,
  plane and position, and fails the run.
- `vp9e-ref::streams`: the test-stream generator (synthetic pictures, random partitions, modes
  and tile layouts, key and repeat-frame headers), shared by the tests and the tool.
- CI runs the oracle against rusty_vp9 on Linux.
- M1 is complete: with FFmpeg 9.0.1, all 200 frames match in all three decoders.

## 2026-12-01 - M1.5: tokens, transforms, prediction and a CPU key-frame encoder

- `vp9e-core`: coefficient tokens. Each transform block's levels are coded in scan order with
  their contexts, extra bits and signs, then an end-of-block flag; the scans and context
  neighbors are libvpx's, and a test checks every neighbor table against the specification's
  rule.
- `vp9e-core`: the tile writer codes residual. `Frame` takes each plane's coefficient levels,
  laid out like the picture. A transform block's token context is read from the levels
  themselves: whether the transform blocks above and to the left have a nonzero level, with
  skipped blocks and units past the frame's edge counting as zero.
- `vp9e-core`: transform sizes and types: the largest transform of each block size, the chroma
  transform size, and the transform type of each mode.
- `vp9e-ref`, the CPU reference implementations:
  - inverse transforms (DCT 4 to 32, ADST 4 to 16, Walsh-Hadamard) and reconstruction, written
    from the specification's butterfly processes. They report coefficients that break its 16-bit
    range requirements, which decoders handle differently;
  - intra prediction for all ten modes with the specification's edge rules;
  - forward transforms, ported from libvpx by line-by-line translation;
  - libvpx's realtime quantizer;
  - a key-frame encoder for blocks whose partitions and modes are given. It predicts, transforms,
    quantizes and reconstructs every transform block in decoding order, and skips blocks left
    without a nonzero level.
- Tests: rusty_vp9's output equals the reference reconstruction for key frames at ten sizes, from
  q 0 (lossless, which also equals the source) to q 255, with every transform-size limit and
  tile layout. Mutating a context, scan, probability, dequantization or rounding rule makes them
  fail.

  The streams were also checked by hand with FFmpeg's native decoder, libvpx, and hardware
  decoders on NVIDIA, AMD and Intel GPUs; every decode that completed matched. Intel's D3D11
  decoder refused one test frame that was larger than its raw picture.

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
