//! The encoding session: pictures in, frames out, on every runtime. Streams of NV12 and BGRA
//! pictures, with a key frame asked for midway, coded with several frames in flight, must decode
//! in rusty_vp9 to the reconstructions the session reads back, and give each frame's ticket, kind
//! and timestamp back. A session refuses what it cannot take: more frames than it has slots, a
//! ticket it does not hold, a picture of the wrong size, parameters out of range. A frame locked
//! raw stays locked until unlocked by its ticket, once; a frame an output holds is not. A lock
//! gives up on a frame not done in time, which stays to be locked. Encoding and locking may run
//! on different threads. At a bitrate, where the GPU chooses each P frame's quantizer, every
//! frame's header carries the quantizer and loop filter level its blocks were coded with.

#![cfg(windows)]
#![allow(clippy::cast_possible_truncation)]

use std::collections::VecDeque;
use std::time::Duration;

use vp9e::rate::{Rate, Vbv};
use vp9e::session::{Content, Error, Input, Picture, Session, SessionParams, Ticket};
use vp9e_core::compressed::TxMode;
use vp9e_core::frame::write_headers;
use vp9e_gpu::Gpu;
use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_ref::streams::Rng;

/// A test picture in both input formats: NV12 planes and BGRA pixels.
struct Source {
    luma: Vec<u8>,
    uv: Vec<u8>,
    bgra: Vec<u8>,
}

/// Random content in flat runs, so that blocks are neither all alike nor all noise.
fn source(width: usize, height: usize, rng: &mut Rng) -> Source {
    let mut runs = |len: usize| {
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let value = rng.below(256) as u8;
            let run = 1 + rng.below(24) as usize;
            out.extend(std::iter::repeat_n(value, run.min(len - out.len())));
        }
        out
    };
    Source {
        luma: runs(width * height),
        uv: runs(2 * width.div_ceil(2) * height.div_ceil(2)),
        bgra: runs(4 * width * height),
    }
}

/// Picks NV12 or BGRA for frame `n`.
fn picture(source: &Source, width: usize, n: usize) -> Picture<'_> {
    if n % 3 == 2 {
        Picture::Bgra {
            pixels: &source.bgra,
            pitch: 4 * width,
        }
    } else {
        Picture::Nv12 {
            luma: &source.luma,
            luma_pitch: width,
            uv: &source.uv,
            uv_pitch: 2 * width.div_ceil(2),
        }
    }
}

/// Decodes a stream with rusty_vp9 into each frame's visible planes.
fn decode(frames: &[Vec<u8>]) -> Vec<[Vec<u8>; 3]> {
    let mut decoder = rusty_vp9::Vp9Decoder::new();
    frames
        .iter()
        .map(|data| {
            decoder.push(data, None).unwrap();
            let frame = decoder.next_frame().unwrap();
            let (w, h) = (frame.width as usize, frame.height as usize);
            let chroma = (w.div_ceil(2), h.div_ceil(2));
            let sizes = [(w, h), chroma, chroma];
            std::array::from_fn(|p| {
                let (pw, ph) = sizes[p];
                (0..ph)
                    .flat_map(|row| {
                        let start = row * frame.strides[p];
                        frame.planes[p][start..start + pw].iter().copied()
                    })
                    .collect()
            })
        })
        .collect()
}

/// The visible planes of a read-back reconstruction.
fn visible(recon: [&[u8]; 3], strides: [usize; 3], width: usize, height: usize) -> [Vec<u8>; 3] {
    let sizes = [
        (width, height),
        (width.div_ceil(2), height.div_ceil(2)),
        (width.div_ceil(2), height.div_ceil(2)),
    ];
    std::array::from_fn(|p| {
        let (w, h) = sizes[p];
        (0..h)
            .flat_map(|row| {
                recon[p][row * strides[p]..row * strides[p] + w]
                    .iter()
                    .copied()
            })
            .collect()
    })
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_bitrate_streams_carry_their_quantizers() {
    bitrate_streams_carry_their_quantizers(CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_bitrate_streams_carry_their_quantizers() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        bitrate_streams_carry_their_quantizers(instance.open(device).unwrap());
    }
}

/// A still picture for long enough that its superblocks turn static, then another, then the
/// second with a strip of the first: the GPU's quantizer is not the host's for the whole frame,
/// and the header the host wrote must carry the GPU's.
fn bitrate_streams_carry_their_quantizers<G: Gpu>(gpu: G) {
    let (width, height) = (352, 288);
    let mut rng = Rng::new(0x0062_6974_7261_7465);
    let first = source(width, height, &mut rng);
    let second = source(width, height, &mut rng);
    let mut mixed = Source {
        luma: second.luma.clone(),
        uv: second.uv.clone(),
        bgra: second.bgra.clone(),
    };
    mixed.luma[..width * 64].copy_from_slice(&first.luma[..width * 64]);
    let mut rate = Rate::cbr(300_000, (30, 1));
    rate.vbv = Vbv::Frames {
        size: 4,
        initial: 4,
    };
    let session = Session::new(
        gpu,
        SessionParams {
            content: Content::Screen,
            readback: true,
            ..SessionParams::new(width, height, rate)
        },
    )
    .unwrap();
    let what = format!("{width}x{height} on {}", session.gpu().name());
    let order: Vec<&Source> = (0..14)
        .map(|_| &first)
        .chain((0..4).map(|_| &second))
        .chain((0..4).map(|_| &mixed))
        .collect();
    let (mut frames, mut recons, mut qs) = (Vec::new(), Vec::new(), Vec::new());
    for (n, source) in order.into_iter().enumerate() {
        let input = Input {
            // NV12 only: BGRA converts to other samples.
            picture: Picture::Nv12 {
                luma: &source.luma,
                luma_pitch: width,
                uv: &source.uv,
                uv_pitch: 2 * width.div_ceil(2),
            },
            timestamp: n as u64,
            force_key: false,
        };
        let ticket = session.encode(&input).unwrap();
        let output = session.lock(ticket, Duration::MAX).unwrap();
        let back = output.readback().unwrap().unwrap();
        let header = back.header;
        assert_eq!(
            output.info().base_q_idx,
            header.quantization.base_q_idx,
            "{what}: frame {n}"
        );
        let mut written = [0u8; 1024];
        let len = write_headers(&header, TxMode::Allow32x32, &mut written).unwrap();
        assert_eq!(
            &output.bytes()[..len],
            &written[..len],
            "{what}: frame {n}'s headers"
        );
        recons.push(visible(back.recon, back.strides, width, height));
        frames.push(output.bytes().to_vec());
        qs.push(header.quantization.base_q_idx);
    }
    for (n, (decoded, recon)) in decode(&frames).iter().zip(&recons).enumerate() {
        assert!(decoded == recon, "{what}: frame {n} decodes differently");
    }
    qs.sort_unstable();
    qs.dedup();
    assert!(qs.len() > 3, "{what}: the quantizer changed little: {qs:?}");
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_sessions_code_streams() {
    sessions_code_streams(|| CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_sessions_code_streams() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        sessions_code_streams(|| instance.open(device).unwrap());
    }
}

/// Seven frames at two sizes, with two and three frames in flight: pictures new, repeated and in
/// BGRA, and a key frame asked for at frame 4.
fn sessions_code_streams<G: Gpu>(open: impl Fn() -> G) {
    let mut rng = Rng::new(0x0073_6573_7369_6f6e);
    for ((width, height), in_flight) in [((130, 70), 2), ((352, 288), 3)] {
        let session = Session::new(
            open(),
            SessionParams {
                frames_in_flight: in_flight,
                readback: true,
                ..SessionParams::new(width, height, Rate::constant_q(120))
            },
        )
        .unwrap();
        let what = format!("{width}x{height} on {}", session.gpu().name());
        let sources: Vec<Source> = (0..3).map(|_| source(width, height, &mut rng)).collect();
        // Which source each frame takes.
        let order = [0, 1, 1, 2, 0, 0, 1];
        let mut waiting = VecDeque::new();
        let (mut frames, mut recons) = (Vec::new(), Vec::new());
        let mut take = |ticket: Ticket, frames: &mut Vec<Vec<u8>>| {
            let output = session.lock(ticket, Duration::MAX).unwrap();
            let info = *output.info();
            assert_eq!(info.ticket, ticket, "{what}");
            assert_eq!(info.timestamp, 1000 + ticket.0, "{what}");
            assert_eq!(
                info.key,
                ticket.0 == 0 || ticket.0 == 4,
                "{what}: frame {}",
                ticket.0
            );
            let back = output.readback().unwrap().unwrap();
            recons.push(visible(back.recon, back.strides, width, height));
            frames.push(output.bytes().to_vec());
        };
        for (n, &s) in order.iter().enumerate() {
            if waiting.len() == in_flight {
                let input = Input {
                    picture: picture(&sources[s], width, n),
                    timestamp: 0,
                    force_key: false,
                };
                assert_eq!(
                    session.encode(&input),
                    Err(Error::Busy),
                    "{what}: frame {n}"
                );
                take(waiting.pop_front().unwrap(), &mut frames);
            }
            let input = Input {
                picture: picture(&sources[s], width, n),
                timestamp: 1000 + n as u64,
                force_key: n == 4,
            };
            let ticket = session.encode(&input).unwrap();
            assert_eq!(ticket, Ticket(n as u64), "{what}");
            waiting.push_back(ticket);
        }
        while let Some(ticket) = waiting.pop_front() {
            take(ticket, &mut frames);
        }
        for (n, (decoded, recon)) in decode(&frames).iter().zip(&recons).enumerate() {
            assert!(decoded == recon, "{what}: frame {n} decodes differently");
        }
        // A ticket already taken, or never given, is refused.
        assert_eq!(
            session.lock(Ticket(6), Duration::MAX).err(),
            Some(Error::UnknownTicket),
            "{what}"
        );
        assert_eq!(
            session.lock(Ticket(99), Duration::MAX).err(),
            Some(Error::UnknownTicket),
            "{what}"
        );
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_sessions_refuse_what_they_cannot_take() {
    sessions_refuse_what_they_cannot_take(|| CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_sessions_refuse_what_they_cannot_take() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        sessions_refuse_what_they_cannot_take(|| instance.open(device).unwrap());
    }
}

fn sessions_refuse_what_they_cannot_take<G: Gpu>(open: impl Fn() -> G) {
    let params = SessionParams::new(64, 64, Rate::constant_q(100));
    let cbr = Rate::cbr(1_000_000, (30, 1));
    for bad in [
        SessionParams {
            rate: Rate::constant_q(0),
            ..params
        },
        SessionParams {
            rate: Rate::cbr(0, (30, 1)),
            ..params
        },
        SessionParams {
            rate: Rate::cbr(1_000_000, (0, 1)),
            ..params
        },
        SessionParams {
            rate: Rate {
                q_range: (0, 255),
                ..cbr
            },
            ..params
        },
        SessionParams {
            rate: Rate {
                vbv: Vbv::Millis {
                    size: 100,
                    initial: 101,
                },
                ..cbr
            },
            ..params
        },
        SessionParams {
            rate: Rate {
                max_frame_percent: 0,
                ..cbr
            },
            ..params
        },
        SessionParams {
            frames_in_flight: 1,
            ..params
        },
        SessionParams { width: 0, ..params },
    ] {
        assert_eq!(Session::new(open(), bad).err(), Some(Error::InvalidParams));
    }
    let session = Session::new(open(), params).unwrap();
    let luma = vec![0u8; 64 * 64];
    let uv = vec![128u8; 64 * 32];
    let short = Picture::Nv12 {
        luma: &luma[..64 * 63],
        luma_pitch: 64,
        uv: &uv,
        uv_pitch: 64,
    };
    let narrow = Picture::Bgra {
        pixels: &luma,
        pitch: 32,
    };
    for picture in [short, narrow] {
        let input = Input {
            picture,
            timestamp: 0,
            force_key: false,
        };
        assert_eq!(session.encode(&input), Err(Error::InvalidInput));
    }
    // A refused picture takes no ticket: the next frame is still the first.
    let input = Input {
        picture: Picture::Nv12 {
            luma: &luma,
            luma_pitch: 64,
            uv: &uv,
            uv_pitch: 64,
        },
        timestamp: 0,
        force_key: false,
    };
    let ticket = session.encode(&input).unwrap();
    assert_eq!(ticket, Ticket(0));
    let output = session.lock(ticket, Duration::MAX).unwrap();
    // Only the output's drop frees the frame it holds.
    assert_eq!(session.unlock(ticket), Err(Error::UnknownTicket));
    assert!(output.info().key);
    assert!(output.readback().unwrap().is_none());
    drop(output);
    let ticket = session.encode(&input).unwrap();
    assert_eq!(session.unlock(ticket), Err(Error::UnknownTicket));
    let raw = session.lock_raw(ticket, Duration::MAX).unwrap();
    assert_eq!(raw.info.ticket, ticket);
    assert!(!raw.info.key);
    assert!(raw.bytes.len() > 0);
    assert_eq!(
        session.lock(ticket, Duration::MAX).err(),
        Some(Error::UnknownTicket)
    );
    assert_eq!(session.unlock(ticket), Ok(()));
    assert_eq!(session.unlock(ticket), Err(Error::UnknownTicket));
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn sessions_encode_and_lock_on_different_threads() {
    let (width, height) = (192, 128);
    let session = Session::new(
        CudaDevice::open(0).unwrap(),
        SessionParams::new(width, height, Rate::constant_q(100)),
    )
    .unwrap();
    let mut rng = Rng::new(0x7468_7265_6164);
    let sources: Vec<Source> = (0..2).map(|_| source(width, height, &mut rng)).collect();
    let (sender, receiver) = std::sync::mpsc::sync_channel::<Ticket>(1);
    let frames = std::thread::scope(|scope| {
        let session = &session;
        let locker = scope.spawn(move || {
            receiver
                .iter()
                .map(|ticket| {
                    let output = session.lock(ticket, Duration::from_secs(10)).unwrap();
                    output.bytes().to_vec()
                })
                .collect::<Vec<_>>()
        });
        for n in 0..12 {
            let input = Input {
                picture: picture(&sources[n % 2], width, n),
                timestamp: n as u64,
                force_key: false,
            };
            // The locker frees a slot by dropping its output; until then the session is busy.
            let ticket = loop {
                match session.encode(&input) {
                    Err(Error::Busy) => std::thread::yield_now(),
                    other => break other.unwrap(),
                }
            };
            sender.send(ticket).unwrap();
        }
        drop(sender);
        locker.join().unwrap()
    });
    assert_eq!(frames.len(), 12);
    assert_eq!(decode(&frames).len(), 12);
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_locks_give_up_in_time() {
    locks_give_up_in_time(CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_locks_give_up_in_time() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        locks_give_up_in_time(instance.open(device).unwrap());
    }
}

/// A 1080p key frame takes the GPU milliseconds at least: a lock that only checks, right after
/// the frame is encoded, finds it not done, and one that waits gets it. A session dropped with a
/// frame still pending waits for it.
fn locks_give_up_in_time<G: Gpu>(gpu: G) {
    let (width, height) = (1920, 1080);
    let session =
        Session::new(gpu, SessionParams::new(width, height, Rate::constant_q(40))).unwrap();
    let name = session.gpu().name().to_owned();
    let mut rng = Rng::new(0x0074_696d_656f_7574);
    let source = source(width, height, &mut rng);
    let ticket = session
        .encode(&Input {
            picture: picture(&source, width, 0),
            timestamp: 0,
            force_key: false,
        })
        .unwrap();
    assert_eq!(
        session.lock(ticket, Duration::ZERO).err(),
        Some(Error::Timeout),
        "{name}"
    );
    let output = session.lock(ticket, Duration::from_secs(30)).unwrap();
    assert!(output.info().key, "{name}");
    assert!(output.bytes().len() > 1000, "{name}");
    drop(output);
    session
        .encode(&Input {
            picture: picture(&source, width, 1),
            timestamp: 1,
            force_key: true,
        })
        .unwrap();
}
