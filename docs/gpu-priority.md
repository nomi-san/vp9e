# GPU priority beside games

When vp9e streams a game, the game and the encoder share one GPU. A game that keeps the GPU busy
also keeps the encoder waiting: on an RTX 5060 beside a game at 1080p, a frame's latency rose from
about 3 ms to 17-18 ms at the median. This guide says what vp9e does about it by default, what an
application can add, and what each choice cost the game, as measured on two GPUs beside a game and
on an Intel one beside a synthetic load.

## What vp9e does by default

- **Vulkan:** a session runs on a compute queue at global priority HIGH where the queue family
  lists it, and at the default priority (MEDIUM) otherwise. It never asks for REALTIME: beside a
  game, an AMD REALTIME queue ran the encoder at 2 to 2.5 times its idle time where a HIGH queue
  kept it at its idle time. NVIDIA grants HIGH only to a process whose GPU scheduling class is HIGH
  or REALTIME, so on NVIDIA the queue runs at MEDIUM unless the application raises the class. On
  NVIDIA a session also raises its compute occupancy priority, which orders its own work only. On
  Intel's Arc A-series the queue is the graphics family's: those GPUs run their compute and graphics
  engines in turns ([Arc A380](#arc-a380)).
- **CUDA:** a session's stream runs at the context's greatest stream priority, which orders work
  within the process only.
- **The process's GPU scheduling class** is never changed by vp9e. Windows schedules every GPU
  context of a process at the process's class against other processes' contexts, the
  application's own devices included, so the choice is the application's.

## Raising the process's class

Windows only. The call applies to the whole process from then on, before or after devices open,
and returns the class the process has afterwards: the one asked for, unless the kernel refused
it. On Windows 11 24H2 an unelevated process was granted REALTIME; check the returned class on
other versions.

| Interface | Call |
|---|---|
| Rust | `vp9e::priority::set_process_gpu_priority(GpuPriority::RECOMMENDED)` returns `Result<GpuPriority, Error>` |
| C | `vp9e_set_process_gpu_priority(VP9E_GPU_PRIORITY_DEFAULT, &obtained)` writes the class to `obtained` |
| CLI | `vp9e-cli encode` and `capture` take `--gpu-priority realtime\|high\|normal` and print the class they got |

The recommended class, which `GpuPriority::RECOMMENDED` and `VP9E_GPU_PRIORITY_DEFAULT` ask for,
is REALTIME on every GPU. Of the two GPUs measured, it mattered on the RTX 5060 only (below).

## Measured beside a game

Latency is from Desktop Duplication handing a frame over to the frame's bitstream being ready
(p50 / p99, ms) for a 1080p desktop coded at 10 Mbps; the game rendered on a second display of the
same GPU, uncapped. The game's frame rate is its own benchmark's average and minimum over its full
run (about 175 s of scenes), with the encoder capturing throughout. Two runs or rounds an arm
unless noted; how it was measured is at the end.

### RTX 5060

Idle (no game): about 3.0 / 4.1 (CUDA) and 3.2 / 4.1 (Vulkan).

| Process class | Runtime | Latency beside the game | The game's frame rate (min) |
|---|---|---|---|
| no encoder | - | - | 179 (145), one run |
| normal | CUDA | 17.8-18.3 / 27.6-29.5 | 147 (116), 0.82x |
| normal | Vulkan | 17.5-18.5 / 27.2-28.4 | 148 (118), 0.83x |
| REALTIME | CUDA | **3.7 / 5.8-5.9** | 136 (82), 0.76x |
| REALTIME | Vulkan | **3.6-3.7 / 6.0-6.4** | 140 (103), 0.78x |

- At the normal class the encoder's work waits behind the game's: its GPU time rose from about
  2.7 ms to 14 ms at the median.
- REALTIME kept the latency within about 0.7 ms of idle. It cost the game 7.5% (CUDA) and 6%
  (Vulkan) of its frame rate against the normal class, and under CUDA its slowest frames: the
  benchmark's minimum fell from 116 to 82.
- The HIGH class changed nothing (measured beside a synthetic full-screen load).

### RX 9060 XT

Idle: about 3.8 / 5.0. The game kept this GPU 100% busy.

| Queue | Latency beside the game | The game's frame rate (min) |
|---|---|---|
| no encoder | - | 157 (105) |
| REALTIME queue (vp9e before 2026-12-12) | 6.4-7.5 / 9.6-14.0 | 148 (98), 0.945x |
| HIGH queue (vp9e now) | 5.0-5.5 / 7.9-12.3 | 136 (102), 0.87x |

- Raising the process's class to REALTIME changed nothing on this GPU (measured beside a
  synthetic full-screen load).
- The HIGH queue runs the encoder at its idle speed beside the game (GPU time about 3.1 ms at the
  median, against 5.1 ms on a REALTIME queue), which also takes more of the GPU from the game: 13%
  of its frame rate against 5.5%, both against the game alone.
- About 2.2-2.4 ms of the median is the capture's own copy (next section). From the copy's
  completion to the bitstream the encoder took 3.1-3.3 ms at the median and 4.3-6.6 ms at the 99th
  percentile.

### Arc A380

Measured beside a synthetic load only: full-screen passes of 7 ms each when alone, a session coding
1080p pictures back to back at a constant quantizer (p50 / p95, ms).

| Queue | Latency beside the load | The load's passes a second |
|---|---|---|
| compute, HIGH (vp9e before 2026-12-22) | 149 / 149 | 120 |
| graphics, HIGH (vp9e now) | **29 / 42** | 66 |

- Idle, a frame takes 21.7 / 23.1 ms on either queue.
- The Arc A-series never runs its compute engine beside its graphics engine: the firmware gives them
  turns. A graphics engine kept busy held its turn for about 64 ms, whatever the compute queue's
  priority or the process's class, and a frame waited out two of them. On the graphics engine's
  own queue it waits a few milliseconds at a time.
- The load pays for it, most of all here, where the encoder never rests and codes five times as many
  frames as before. Given a picture every 33 ms, the session coded 21 a second where it had coded
  6, and the load ran 85 to 95 passes a second against 122.

## The capture copy on AMD

A capture application copies each duplicated desktop image into the texture it gives vp9e. That
copy is the application's Direct3D 11 work, on the GPU's graphics queue, where on the RX 9060 XT
it waited behind the game's frames: from the image's arrival to the copy's completion took 2.2 to
2.4 ms at the median beside the game (2.7 and 3.7 ms beside the synthetic loads), against 0.18 ms
idle. Neither the process's class nor `IDXGIDevice::SetGPUThreadPriority(7)` on the
capturing device changed it. The library cannot move this copy, which is done before the frame
reaches a session; `vp9e-cli capture` makes it the same way. An application whose own driver makes
the display can leave it out.

## Leaving the copy out

Windows hands an indirect display driver (IddCx) the composed desktop in the buffers of a
swapchain. An application that captures such a display of its own can give a session those buffers
as they are:

1. The driver shares each buffer once by an NT handle (`IDXGIResource1::CreateSharedHandle`), and a
   fence, created shared, that it signals after each buffer it acquires.
2. The application opens them on its Direct3D 11 device (`OpenSharedResource1`, `OpenSharedFence`),
   makes the session with that fence (`d3d11_fence`) and registers each buffer
   (`vp9e_register_input`).
3. It encodes each picture with the value the driver signalled for it (`wait_value`), and the
   session waits for that on its own queue.

Measured on the RX 9060 XT beside the 7.7 ms synthetic load, from the application having a picture
to its bitstream being ready (p50 / p95 / p99, ms), two captures an arm:

| Source | Latency | The load's frame rate |
|---|---|---|
| Desktop Duplication and the copy | 6.4 / 7.8 / 8.3 | 96 |
| The driver's buffers | **3.4 / 4.1 / 5.4** | 106 |

The copy was done 3.8 ms after the desktop's present at the median, where the driver's buffer was
written by the present. On the RTX 5060 at class REALTIME the copy hardly waits and the sources came
out alike: 3.6 and 3.5 ms at the median (CUDA), 3.9 and 3.6 (Vulkan).

What it asks of the application:

- The driver's own display, not turned, its buffers BGRA8. An HDR display's are half floats, which
  only a session in HDR takes (`Color::Bt2020Pq` in the Rust API).
- The right to take the handles out of the driver's process, which the system account has, and an
  elevated administrator with the debugging privilege.
- A look at the driver's count once a frame is done. Windows used three buffers in turn, so it may
  write a picture's buffer again once the driver has acquired two newer ones: a frame that took that
  long may have read part of the next picture.
- A new session for each swapchain, as after a change of mode, since a session keeps one fence for
  its life. Or it waits for the fence on the processor and passes a `wait_value` of 0: the same
  median on the RX 9060 XT, 0.3 ms more under CUDA.
- The copy as a fallback: the buffers could be shared on Windows 11 24H2, the only version tried.

## Choosing

| Situation | Setting |
|---|---|
| Streaming beside a game on NVIDIA | Ask for the recommended class, REALTIME. Without it the latency is about 6 times idle's; with it the game gives up 6-8% more of its frame rate than at the normal class |
| Streaming beside a game on AMD | Nothing to set: the HIGH queue is vp9e's default. Expect about 5 ms at the median beside a GPU-bound game, about 2 ms of it the capture copy |
| The same, on a virtual display of the application's own driver | Give the session the driver's buffers and leave the copy out |
| Streaming beside a game on an Arc A-series GPU | Nothing to set: the graphics queue is vp9e's default there. Expect about 1.3 times the idle latency at the median and 1.8 times at the 95th percentile, and the game to give up more than on the other GPUs |
| The game's frame rate matters more than latency, on NVIDIA | Leave the class at normal |
| No game on the GPU | Nothing to set: the latency is the idle latency |

## How it was measured

Windows 11 24H2 (build 26100) with hardware-accelerated GPU scheduling on; an RTX 5060 (driver
32.0.16.2140) and an RX 9060 XT (driver 32.0.32029.2010), each driving two virtual 1080p 60 Hz
displays: one showing a moving texture over the desktop, captured by `vp9e-cli capture` (900
frames a capture, 10 Mbps CBR, screen content), the other running the game in a borderless window
made the active one. The game was Unigine Superposition 1.1 (Direct3D 11, 1080p, shaders and
textures at Medium, sound off): its game mode for the latency captures, a fresh run for each
capture, and its benchmark for the frame rate, the captures following one another for its whole
run. Arms ran in alternating order, and the latency captures' streams decoded identically in
libvpx and FFmpeg. The synthetic load, measured first, was a full-screen pass of 4.8 or 7.7 ms a
frame, drawn in 200 strips.

The driver's buffers were measured later, beside the synthetic load only, with the RX 9060 XT's
driver at 32.0.32031.5009, by a test build of `vp9e-cli capture` taking turns with the plain one.
The two were not given the same pictures: duplication handed over 77 a second, at the pace of a
faster main monitor, the driver 59, each with more change in it (9 and 16 KB a frame).

The Arc A380 (driver 32.0.101.9175) was measured on Windows 10 22H2 (build 19045), its pictures in
Direct3D 11 textures and nothing captured, the load drawn offscreen in 200 strips with three passes
in flight; no game was run beside it.

Other GPUs, drivers and Windows versions were not measured.
