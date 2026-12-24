//! The encoding session: pictures in, frames out, on every runtime. Streams of NV12 and BGRA
//! pictures, with a key frame asked for midway, coded with several frames in flight, must decode
//! in rusty_vp9 to the reconstructions the session reads back, and give each frame's ticket, kind
//! and timestamp back. A session refuses what it cannot take: more frames than it has slots, a
//! ticket it does not hold, a picture of the wrong size, parameters out of range. A frame locked
//! raw stays locked until unlocked by its ticket, once; a frame an output holds is not. A lock
//! gives up on a frame not done in time, which stays to be locked. Encoding and locking may run
//! on different threads. At a bitrate, where the GPU chooses each P frame's quantizer, every
//! frame's header carries the quantizer and loop filter level its blocks were coded with. A frame
//! over the size cap is replaced, a key frame by a flat grey one, a P frame by one showing the
//! frame before again, and the frames after it code as if it had never been coded. Screen content
//! under a bitrate codes a new picture after a still one, a scene change, at the finest quantizer
//! at which a bound on its size fits its target, the configured worst for one that fits nowhere
//! (D156, D270), and a change to half the picture at a quantizer of its own. A session's bitrate
//! and frame rate change between its frames, whose sizes follow, without a key frame (D281). A
//! stream that passes its bitrate at the coarsest quantizer keeps up all the same (D290). Each
//! preset codes vectors as fine as its search goes (D292). Pictures larger than the frames are
//! scaled down to them as vp9e-ref scales them (D315). Sessions of 10-bit frames do all but the
//! last alike, from P010 pictures (D333), and in HDR code half-float and HDR10 ones, of the frame
//! size or larger, as vp9e-ref converts them (D334).

#![cfg(windows)]
#![allow(clippy::cast_possible_truncation)]

use std::collections::VecDeque;
use std::time::Duration;

use vp9e::frame::block_info;
use vp9e::rate::{Rate, RateChange, Vbv};
use vp9e::recovery::{INTERVAL, KEPT};
use vp9e::session::{
    Color, Content, Error, FrameInfo, Input, Picture, Preset, Session, SessionParams, Ticket,
};
use vp9e::statics::{PLAIN_TREE_PROB, REFRESH_SEGMENT, REFRESH_TREE_PROB, STATIC_SEGMENT};
use vp9e_core::block::BlockSize;
use vp9e_core::compressed::TxMode;
use vp9e_core::frame::write_uncompressed_header;
use vp9e_core::header::{InterpFilter, Profile};
use vp9e_core::modes::{BlockInfo, Mv, Prediction};
use vp9e_core::quant::steps;
use vp9e_gpu::Gpu;
use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_ref::color::scale_down;
use vp9e_ref::hdr::{Format, hdr_to_picture, scale_hdr};
use vp9e_ref::inter::translate;
use vp9e_ref::sample::Sample;
use vp9e_ref::streams::{Rng, textured_picture};

/// A test picture as sessions take it: the planes of NV12 or, of 10-bit samples, of P010, and the
/// BGRA pixels of 8-bit ones.
struct Source<S = u8> {
    luma: Vec<S>,
    uv: Vec<S>,
    bgra: Vec<u8>,
}

/// The sample of the level that `y` is at 8 bits.
fn level<S: Sample>(y: u8) -> S {
    S::clip(i64::from(y) << (S::BIT_DEPTH - 8))
}

/// `len` samples of random levels in flat runs, so that blocks are neither all alike nor all noise.
fn runs<S: Sample>(len: usize, rng: &mut Rng) -> Vec<S> {
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let value = S::clip(rng.below(1 << S::BIT_DEPTH) as i64);
        let run = 1 + rng.below(24) as usize;
        out.extend(std::iter::repeat_n(value, run.min(len - out.len())));
    }
    out
}

/// A picture of random runs.
fn source<S: Sample>(width: usize, height: usize, rng: &mut Rng) -> Source<S> {
    Source {
        luma: runs(width * height, rng),
        uv: runs(2 * width.div_ceil(2) * height.div_ceil(2), rng),
        bgra: runs(4 * width * height, rng),
    }
}

/// Encodes a picture given as NV12's planes, or as P010's, by its samples' depth. The low six bits
/// of a P010 sample, which count for nothing, are set.
fn encode_planes<S: Sample, G: Gpu>(
    session: &Session<G>,
    (luma, uv): (&[S], &[S]),
    timestamp: u64,
    force_key: bool,
) -> Result<Ticket, Error> {
    let bytes = |samples: &[S]| -> Vec<u8> {
        match S::PROFILE {
            Profile::Zero => samples.iter().flat_map(|s| s.bytes()).collect(),
            Profile::Two => samples
                .iter()
                .flat_map(|s| (u16::try_from(s.value()).unwrap() << 6 | 63).to_le_bytes())
                .collect(),
        }
    };
    let (luma, uv) = (&bytes(luma), &bytes(uv));
    let luma_pitch = session.params().input().0 * size_of::<S>();
    let uv_pitch = 2 * session.params().input().0.div_ceil(2) * size_of::<S>();
    let picture = match S::PROFILE {
        Profile::Zero => Picture::Nv12 {
            luma,
            luma_pitch,
            uv,
            uv_pitch,
        },
        Profile::Two => Picture::P010 {
            luma,
            luma_pitch,
            uv,
            uv_pitch,
        },
    };
    session.encode(&Input {
        picture,
        timestamp,
        force_key,
    })
}

/// Encodes `source` ([`encode_planes`]).
fn encode<S: Sample, G: Gpu>(
    session: &Session<G>,
    source: &Source<S>,
    timestamp: u64,
    force_key: bool,
) -> Result<Ticket, Error> {
    encode_planes(session, (&source.luma, &source.uv), timestamp, force_key)
}

fn bgra<S>(source: &Source<S>, width: usize) -> Picture<'_> {
    Picture::Bgra {
        pixels: &source.bgra,
        pitch: 4 * width,
    }
}

/// Picks NV12 or BGRA for frame `n`.
fn picture(source: &Source, width: usize, n: usize) -> Picture<'_> {
    if n % 3 == 2 {
        bgra(source, width)
    } else {
        Picture::Nv12 {
            luma: &source.luma,
            luma_pitch: width,
            uv: &source.uv,
            uv_pitch: 2 * width.div_ceil(2),
        }
    }
}

/// The colour space a key frame's header names: 2 for BT.709, 5 for BT.2020.
fn color_space(frame: &[u8]) -> u32 {
    let mut reader = rusty_vp9::BitReader::new(frame);
    let parsed = rusty_vp9::parse_uncompressed_header(&mut reader, &[(0, 0); 8]).unwrap();
    assert!(parsed.key_frame);
    parsed.color_space
}

/// Decodes a stream with rusty_vp9 into each frame's visible planes.
fn decode<S: Sample>(frames: &[Vec<u8>]) -> Vec<[Vec<S>; 3]> {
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
                        S::read(&frame.planes[p][start..start + pw * size_of::<S>()])
                    })
                    .collect()
            })
        })
        .collect()
}

/// The visible planes of a read-back reconstruction, `strides` bytes a row.
fn visible<S: Sample>(
    recon: [&[u8]; 3],
    strides: [usize; 3],
    width: usize,
    height: usize,
) -> [Vec<S>; 3] {
    let sizes = [
        (width, height),
        (width.div_ceil(2), height.div_ceil(2)),
        (width.div_ceil(2), height.div_ceil(2)),
    ];
    std::array::from_fn(|p| {
        let (w, h) = sizes[p];
        (0..h)
            .flat_map(|row| S::read(&recon[p][row * strides[p]..][..w * size_of::<S>()]))
            .collect()
    })
}

/// A picture of noise, which no quantizer codes small.
fn noise<S: Sample>(width: usize, height: usize, rng: &mut Rng) -> Source<S> {
    let mut samples = |len: usize| -> Vec<S> {
        let mut sample = || S::clip(rng.below(1 << S::BIT_DEPTH) as i64);
        (0..len).map(|_| sample()).collect()
    };
    Source {
        luma: samples(width * height),
        uv: samples(2 * width.div_ceil(2) * height.div_ceil(2)),
        bgra: Vec::new(),
    }
}

/// A flat picture of luma `y` at 8 bits, which every quantizer codes small.
fn flat<S: Sample>(width: usize, height: usize, y: u8) -> Source<S> {
    Source {
        luma: vec![level(y); width * height],
        uv: vec![level(128); 2 * width.div_ceil(2) * height.div_ceil(2)],
        bgra: Vec::new(),
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_frames_over_the_cap_are_replaced() {
    frames_over_the_cap_are_replaced::<u8, _>(|| CudaDevice::open(0).unwrap());
    frames_over_the_cap_are_replaced::<u16, _>(|| CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_frames_over_the_cap_are_replaced() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        frames_over_the_cap_are_replaced::<u8, _>(|| instance.open(device).unwrap());
        frames_over_the_cap_are_replaced::<u16, _>(|| instance.open(device).unwrap());
    }
}

/// A frame's bytes, whether it was replaced, and its read-back reconstruction unless it was.
type Coded<S> = (Vec<u8>, bool, Option<[Vec<S>; 3]>);

/// Codes `order`, each `(picture, force_key)`, one frame at a time.
fn code<S: Sample, G: Gpu>(session: &Session<G>, order: &[(&Source<S>, bool)]) -> Vec<Coded<S>> {
    let SessionParams { width, height, .. } = *session.params();
    order
        .iter()
        .enumerate()
        .map(|(n, &(source, force_key))| {
            let ticket = encode(session, source, n as u64, force_key).unwrap();
            let output = session.lock(ticket, Duration::MAX).unwrap();
            let replaced = output.info().replaced;
            let recon = output
                .readback()
                .unwrap()
                .map(|back| visible(back.recon, back.strides, width, height));
            assert_eq!(recon.is_none(), replaced, "frame {n}");
            (output.bytes().to_vec(), replaced, recon)
        })
        .collect()
}

/// Every frame decodes as its read-back reconstruction, a replaced P frame as the frame before,
/// and a replaced key frame as flat grey.
fn decodes_as_coded<S: Sample>(frames: &[Coded<S>], what: &str) {
    let bytes: Vec<Vec<u8>> = frames.iter().map(|f| f.0.clone()).collect();
    let decoded = decode::<S>(&bytes);
    for (n, ((_, replaced, recon), picture)) in frames.iter().zip(&decoded).enumerate() {
        match recon {
            Some(recon) => assert!(picture == recon, "{what}: frame {n} decodes differently"),
            None if n > 0 && decoded[n - 1] == *picture => {}
            None => {
                assert!(*replaced, "{what}: frame {n}");
                assert!(
                    picture.iter().flatten().all(|&s| s == level(128)),
                    "{what}: frame {n} is neither the frame before nor grey"
                );
            }
        }
    }
}

/// Noise against a cap of 5% of the raw picture: the key frame comes out grey, P frames come out
/// as the frame before, until the quantizer, which the cap raises, brings them under it; a key
/// frame asked for midway is replaced too. A flat key frame before it sets the key frames' rate
/// model low, so that the noise overshoots its prediction: one the model predicts comes in under
/// the cap. No frame is larger than the cap. And all the same with a cap no frame comes near,
/// for want of room in the entropy coder: the frames have more symbols than it holds. The grey key
/// frames name the session's colour, HDR's at 10 bits.
fn frames_over_the_cap_are_replaced<S: Sample, G: Gpu>(open: impl Fn() -> G) {
    for percent in [5, 1000] {
        frames_over_a_cap_are_replaced::<S, _>(open(), percent);
    }
}

fn frames_over_a_cap_are_replaced<S: Sample, G: Gpu>(gpu: G, percent: u32) {
    let (width, height) = (352, 288);
    let mut rng = Rng::new(0x6361_7070_6564);
    let sources: Vec<Source<S>> = (0..4).map(|_| noise(width, height, &mut rng)).collect();
    let mut rate = Rate::constant_q(1);
    rate.max_frame_percent = percent;
    let (color, space) = match S::PROFILE {
        Profile::Zero => (Color::Bt709, 2),
        Profile::Two => (Color::Bt2020Pq, 5),
    };
    let session = Session::new(
        gpu,
        SessionParams {
            readback: true,
            profile: S::PROFILE,
            color,
            ..SessionParams::new(width, height, rate)
        },
    )
    .unwrap();
    let what = format!("{width}x{height} at {percent}% on {}", session.gpu().name());
    let still = flat(width, height, 90);
    let order: Vec<(&Source<S>, bool)> = (0..10)
        .map(|n| match n {
            5 => (&still, true),
            _ => (&sources[n % sources.len()], n == 6),
        })
        .collect();
    let frames = code(&session, &order);
    let cap = width * height * 3 / 2 * percent as usize / 100;
    for (n, (bytes, ..)) in frames.iter().enumerate() {
        assert!(
            bytes.len() <= cap,
            "{what}: frame {n} is {} bytes",
            bytes.len()
        );
    }
    assert!(
        frames[0].1 && frames[6].1,
        "{what}: the key frames came out"
    );
    for n in [0, 5, 6] {
        assert_eq!(color_space(&frames[n].0), space, "{what}: frame {n}");
    }
    // The frame marker, the profile, show_existing_frame and slot 0.
    let last = match S::PROFILE {
        Profile::Zero => 0x88,
        Profile::Two => 0x98,
    };
    assert_eq!(frames[1].0, [last], "{what}: frame 1 shows LAST again");
    decodes_as_coded(&frames, &what);

    // After a grey key frame, a grey picture has nothing to code: every superblock is unchanged
    // and settled, its blocks all skipped, and goes into the static segment.
    let grey = flat::<S>(width, height, 128);
    let after = code(&session, &[(&still, true), (&sources[0], true)]);
    assert!(after[1].1, "{what}: the key frame came out");
    let ticket = encode(&session, &grey, 99, false).unwrap();
    let output = session.lock(ticket, Duration::MAX).unwrap();
    let back = output.readback().unwrap().unwrap();
    let cells = back.cells.as_chunks::<4>().0;
    assert!(
        cells
            .iter()
            .all(|c| (u32::from_le_bytes(*c) >> 16) & 7 == u32::from(STATIC_SEGMENT)),
        "{what}: a grey picture after the grey frame is static"
    );
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_a_replaced_frame_leaves_no_trace() {
    a_replaced_frame_leaves_no_trace::<u8, _>(|| CudaDevice::open(0).unwrap());
    a_replaced_frame_leaves_no_trace::<u16, _>(|| CudaDevice::open(0).unwrap());
    a_viewer_recovers_from_lost_frames::<u8, _>(|| CudaDevice::open(0).unwrap());
    a_viewer_recovers_from_lost_frames::<u16, _>(|| CudaDevice::open(0).unwrap());
    a_recovered_picture_refines_as_far::<u8, _>(|| CudaDevice::open(0).unwrap());
    a_recovered_picture_refines_as_far::<u16, _>(|| CudaDevice::open(0).unwrap());
    replaced_frames_are_not_recovered_from::<u8, _>(|| CudaDevice::open(0).unwrap());
    replaced_frames_are_not_recovered_from::<u16, _>(|| CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_a_replaced_frame_leaves_no_trace() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        a_replaced_frame_leaves_no_trace::<u8, _>(|| instance.open(device).unwrap());
        a_replaced_frame_leaves_no_trace::<u16, _>(|| instance.open(device).unwrap());
        a_viewer_recovers_from_lost_frames::<u8, _>(|| instance.open(device).unwrap());
        a_viewer_recovers_from_lost_frames::<u16, _>(|| instance.open(device).unwrap());
        a_recovered_picture_refines_as_far::<u8, _>(|| instance.open(device).unwrap());
        a_recovered_picture_refines_as_far::<u16, _>(|| instance.open(device).unwrap());
        replaced_frames_are_not_recovered_from::<u8, _>(|| instance.open(device).unwrap());
        replaced_frames_are_not_recovered_from::<u16, _>(|| instance.open(device).unwrap());
    }
}

/// A P frame's bytes without the reference slots after LAST's that its header refreshes, which its
/// ticket chooses.
fn unkept(frame: &[u8]) -> Vec<u8> {
    let mut bytes = frame.to_vec();
    // refresh_frame_flags takes bits 10 to 17, the last slot's first and LAST's last.
    bytes[1] &= 0xc0;
    bytes[2] &= 0x7f;
    bytes
}

/// Flat pictures, still long enough for their superblocks to turn static, then noise, which the
/// cap replaces, then the flat picture again: the frames after the noise must code byte for byte
/// as those of a stream that never had it, but for the slots they are kept in, and decode as their
/// reconstructions.
fn a_replaced_frame_leaves_no_trace<S: Sample, G: Gpu>(open: impl Fn() -> G) {
    let (width, height) = (352, 288);
    let mut rng = Rng::new(0x0074_7261_6365);
    let (first, second) = (flat(width, height, 60), flat(width, height, 160));
    let hiss = noise(width, height, &mut rng);
    let mut rate = Rate::constant_q(100);
    rate.max_frame_percent = 3;
    let params = SessionParams {
        readback: true,
        profile: S::PROFILE,
        ..SessionParams::new(width, height, rate)
    };
    let mut with: Vec<(&Source<S>, bool)> = vec![(&first, false)];
    with.extend((0..10).map(|_| (&second, false)));
    let without = with.clone();
    with.push((&hiss, false));
    with.extend((0..3).map(|_| (&second, false)));
    let mut without = without;
    without.extend((0..3).map(|_| (&second, false)));

    let session = Session::new(open(), params).unwrap();
    let what = format!("{width}x{height} on {}", session.gpu().name());
    let replaced = code(&session, &with);
    assert!(replaced[11].1, "{what}: the noise came out");
    assert!(replaced.iter().filter(|f| f.1).count() == 1, "{what}");
    decodes_as_coded(&replaced, &what);
    let reference = code(&Session::new(open(), params).unwrap(), &without);
    for n in 0..3 {
        assert_eq!(
            unkept(&replaced[12 + n].0),
            unkept(&reference[11 + n].0),
            "{what}: frame {} after the noise",
            n + 1
        );
    }
}

/// What a viewer makes of a session's frames, as a viewer that says which it lost: it decodes each
/// frame that reaches it whose reference it has.
#[derive(Default)]
struct Viewer {
    /// The frames it has decoded, by ticket, and their bytes.
    has: Vec<u64>,
    bytes: Vec<Vec<u8>>,
}

impl Viewer {
    fn take(&mut self, info: &FrameInfo, bytes: &[u8]) {
        if info.reference == info.ticket || self.has.contains(&info.reference.0) {
            self.has.push(info.ticket.0);
            self.bytes.push(bytes.to_vec());
        }
    }

    /// It shows each frame it decodes as the session reconstructed it, `recons` by ticket, but for
    /// those replaced.
    fn shows<S: Sample>(&self, recons: &[Option<[Vec<S>; 3]>], what: &str) {
        for (n, picture) in self.has.iter().zip(decode::<S>(&self.bytes)) {
            if let Some(recon) = &recons[*n as usize] {
                assert!(picture == *recon, "{what}: frame {n} decodes differently");
            }
        }
    }
}

/// Codes `pictures`, `frames_in_flight` at a time, each after the report of the frames `reports`
/// says the viewer lacks, if any, for a viewer that the frames of `lost` never reach and for one
/// that they all do; both show what they can decode as it was coded. Each frame's reference, and
/// whether it was replaced; and the frames the first viewer decoded.
fn code_for_viewers<S: Sample, G: Gpu>(
    session: &Session<G>,
    pictures: &[&Source<S>],
    lost: &[u64],
    reports: &[(u64, u64, u64)],
) -> (Vec<(u64, bool)>, Vec<u64>) {
    let SessionParams {
        width,
        height,
        frames_in_flight,
        ..
    } = *session.params();
    let what = format!("{width}x{height} on {}", session.gpu().name());
    let (mut viewer, mut whole) = (Viewer::default(), Viewer::default());
    let (mut frames, mut recons) = (Vec::new(), Vec::new());
    let mut waiting = VecDeque::new();
    let mut take = |ticket| {
        let output = session.lock(ticket, Duration::MAX).unwrap();
        let info = output.info();
        frames.push((info.reference.0, info.replaced));
        recons.push(
            output
                .readback()
                .unwrap()
                .map(|back| visible::<S>(back.recon, back.strides, width, height)),
        );
        if !lost.contains(&ticket.0) {
            viewer.take(info, output.bytes());
        }
        whole.take(info, output.bytes());
    };
    for (n, picture) in pictures.iter().enumerate() {
        let n = n as u64;
        if let Some(&(_, first, last)) = reports.iter().find(|r| r.0 == n) {
            assert_eq!(session.invalidate(Ticket(first), Ticket(last)), Ok(()));
        }
        waiting.push_back(encode(session, picture, n, false).unwrap());
        if waiting.len() == frames_in_flight {
            take(waiting.pop_front().unwrap());
        }
    }
    waiting.into_iter().for_each(&mut take);
    viewer.shows(&recons, &what);
    assert_eq!(whole.has.len(), pictures.len(), "{what}");
    whole.shows(&recons, &what);
    // In the middle of the flat strip each frame shows the picture, near enough.
    let flat = 240 * width + width / 2;
    for (n, (recon, picture)) in recons.iter().zip(pictures).enumerate() {
        if let Some([luma, ..]) = recon {
            let [shown, there] = [luma[flat], picture.luma[flat]].map(S::value);
            assert!(
                shown.abs_diff(there) >> (S::BIT_DEPTH - 8) < 24,
                "{what}: {n}: {shown} for {there}"
            );
        }
    }
    (frames, viewer.has)
}

/// Screen content under a bitrate, its top scrolling over a still middle and a flat strip below,
/// which changes only in frames that are lost, for a viewer that loses frames, run by the replaced
/// frames' tests. After each report the next frame predicts from the newest frame kept (D283) that
/// the viewer has, and the viewer follows from there, the strip as it is now. A loss reported
/// again changes nothing; that of a recovery frame, with the frames after it, goes back to the same
/// frame again; one of every frame there was takes a key frame, which is kept too. The first
/// recovery frame's vectors are its reference's own, so that predicting them from that frame's
/// blocks, which an error resilient frame may not, would show.
fn a_viewer_recovers_from_lost_frames<S: Sample, G: Gpu>(open: impl Fn() -> G) {
    assert_eq!((INTERVAL, KEPT), (4, 7), "the tickets below follow them");
    let (width, height) = (352, 288);
    let mut rng = Rng::new(0x6c6f_7374);
    let tall = source::<S>(width, height + 4 * 36, &mut rng);
    let still = source(width, height, &mut rng);
    let pictures: Vec<Source<S>> = (0..36)
        .map(|n| {
            // Frame 13 is as far from frame 8 as each frame is from the one before.
            let top = 4 * width * if n < 13 { n } else { n - 4 };
            let mut luma = tall.luma[top..top + height * width].to_vec();
            luma[160 * width..].copy_from_slice(&still.luma[160 * width..]);
            let strip = match n {
                0..11 => 60,
                11..20 => 180,
                20..28 => 100,
                _ => 220,
            };
            luma[192 * width..].fill(level(strip));
            Source {
                luma,
                uv: still.uv.clone(),
                bgra: Vec::new(),
            }
        })
        .collect();
    let params = |frames_in_flight| SessionParams {
        content: Content::Screen,
        readback: true,
        frames_in_flight,
        profile: S::PROFILE,
        ..SessionParams::new(width, height, Rate::cbr(2_000_000, (30, 1)))
    };
    let order: Vec<&Source<S>> = pictures.iter().collect();
    let lost = [10, 17, 19, 27];
    let reports = [
        (13, 10, 12),
        (14, 10, 12),
        (19, 17, 18),
        (22, 19, 21),
        (26, 0, 25),
        (30, 27, 29),
    ];
    let session = Session::new(open(), params(2)).unwrap();
    let (frames, shown) = code_for_viewers(&session, &order, &lost, &reports);
    for (n, &(reference, replaced)) in frames.iter().enumerate() {
        let n = n as u64;
        let expected = match n {
            0 | 26 => n,
            13 => 8,
            19 | 22 => 16,
            30 => 26,
            _ => n - 1,
        };
        assert!(reference == expected && !replaced, "{n}: {frames:?}");
    }
    let decoded: Vec<u64> = [0..10, 13..17, 22..27, 30..36]
        .into_iter()
        .flatten()
        .collect();
    assert_eq!(shown, decoded);
    for (first, last) in [(35, 36), (9, 8)] {
        assert_eq!(
            session.invalidate(Ticket(first), Ticket(last)),
            Err(Error::UnknownTicket)
        );
    }
    // As many frames in flight as before the report reaches the encoder.
    let session = Session::new(open(), params(4)).unwrap();
    let (frames, shown) = code_for_viewers(&session, &order[..20], &[10], &[(13, 10, 12)]);
    assert_eq!((frames[13].0, shown.len()), (8, 17), "{frames:?}");
}

/// A still picture under a bitrate, refined from a coarse key frame on, run by the replaced frames'
/// tests: a viewer that loses frames of the refinement starts again from a coarser one, and is
/// shown the picture as fine in the end as one that lost nothing.
fn a_recovered_picture_refines_as_far<S: Sample, G: Gpu>(open: impl Fn() -> G) {
    let (width, height) = (352, 288);
    let mut rng = Rng::new(0x6c6f_7374_0071);
    let still = source::<S>(width, height, &mut rng);
    let mut rate = Rate::cbr(600_000, (30, 1));
    rate.q_range = (80, 255);
    let params = SessionParams {
        content: Content::Screen,
        readback: true,
        profile: S::PROFILE,
        ..SessionParams::new(width, height, rate)
    };
    // The frames until nothing is left to refine, and the last one's summed squared error.
    let settle = |lost: bool| {
        let session = Session::new(open(), params).unwrap();
        for n in 0..400 {
            if lost && n == 21 {
                session.invalidate(Ticket(13), Ticket(20)).unwrap();
            }
            let ticket = encode(&session, &still, n, false).unwrap();
            let output = session.lock(ticket, Duration::MAX).unwrap();
            let info = output.info();
            assert!(!lost || n != 21 || info.reference == Ticket(12));
            if n > 21 && !info.refinement_pending {
                let back = output.readback().unwrap().unwrap();
                let [luma, ..] = visible::<S>(back.recon, back.strides, width, height);
                let error: u64 = luma
                    .iter()
                    .zip(&still.luma)
                    .map(|(a, b)| u64::from(a.value().abs_diff(b.value())).pow(2))
                    .sum();
                return (n, error);
            }
        }
        panic!("{width}x{height} on {} never settles", session.gpu().name());
    };
    let ((sooner, whole), (later, recovered)) = (settle(false), settle(true));
    assert!(
        recovered * 20 < whole * 21 && later > sooner,
        "{whole} after {sooner} frames, {recovered} after {later}"
    );
}

/// Frames kept for recovery that the cap replaces: the decoder never stores them. The kept P frame
/// 4 comes out replaced, so the loss of frame 7 goes back to the key frame, though the session's
/// copy says 4. A recovery frame that is itself replaced comes out as the flat grey key frame,
/// which the next frame predicts from, though it shows what the recovery started from; and no
/// older frame is left: the next loss takes a key frame. With more frames in flight, the losses are
/// reported before it is known that frame 12, a kept one, and the recovery frame 19 are replaced:
/// the one is passed over, and nothing from before the other is taken.
fn replaced_frames_are_not_recovered_from<S: Sample, G: Gpu>(open: impl Fn() -> G) {
    let (width, height) = (352, 288);
    let mut rng = Rng::new(0x6c6f_7374_2121);
    let (first, second) = (flat::<S>(width, height, 60), flat(width, height, 160));
    let hiss = noise(width, height, &mut rng);
    let mut rate = Rate::constant_q(100);
    // Under what noise takes at the coarsest quantizer: about 3% of the raw picture, 2% at 10 bits,
    // where libvpx's reciprocal of the step is less exact.
    rate.max_frame_percent = 1;
    // The references of the frames after the reports, and the frames the viewer decodes.
    let run = |frames_in_flight, noisy: [usize; 2], lost: &[u64], reports: &[(u64, u64, u64)]| {
        let params = SessionParams {
            readback: true,
            frames_in_flight,
            profile: S::PROFILE,
            ..SessionParams::new(width, height, rate)
        };
        let session = Session::new(open(), params).unwrap();
        let mut order = vec![&second; 22];
        (order[0], order[noisy[1] + 1]) = (&first, &first);
        order[noisy[0]] = &hiss;
        order[noisy[1]] = &hiss;
        let (frames, shown) = code_for_viewers(&session, &order, lost, reports);
        let replaced: Vec<usize> = (0..order.len()).filter(|&n| frames[n].1).collect();
        assert_eq!(replaced, noisy);
        let references: Vec<u64> = reports.iter().map(|r| frames[r.0 as usize].0).collect();
        (references, shown)
    };
    let (references, shown) = run(
        2,
        [4, 10],
        &[7, 8, 12],
        &[(8, 7, 7), (10, 8, 9), (13, 12, 12)],
    );
    assert_eq!(references, [0, 0, 13]);
    assert!(shown.into_iter().eq((0..7).chain(10..12).chain(13..22)));
    let reports = [(14, 13, 13), (19, 18, 18), (20, 7, 19)];
    let (references, shown) = run(4, [12, 19], &[7, 13, 18], &reports);
    assert_eq!(references, [8, 8, 20]);
    assert!(shown.into_iter().eq((0..7).chain(20..22)));
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_bitrate_streams_carry_their_quantizers() {
    bitrate_streams_carry_their_quantizers::<u8, _>(CudaDevice::open(0).unwrap());
    bitrate_streams_carry_their_quantizers::<u16, _>(CudaDevice::open(0).unwrap());
    scene_changes_take_the_quantizers_their_bounds_fit::<u8, _>(CudaDevice::open(0).unwrap());
    scene_changes_take_the_quantizers_their_bounds_fit::<u16, _>(CudaDevice::open(0).unwrap());
    a_frame_far_over_the_vbv_is_coded_again::<u8, _>(|| CudaDevice::open(0).unwrap());
    a_frame_far_over_the_vbv_is_coded_again::<u16, _>(|| CudaDevice::open(0).unwrap());
    a_session_changes_its_rates_between_frames(|| CudaDevice::open(0).unwrap());
    a_stream_past_its_bitrate_keeps_up::<u8, _>(|| CudaDevice::open(0).unwrap());
    a_stream_past_its_bitrate_keeps_up::<u16, _>(|| CudaDevice::open(0).unwrap());
}

/// With the scene change, the frame coded again, the changed rates and the stream past its
/// bitrate, in the same test: one more test with a Vulkan device of its own, running alongside the
/// others, makes a driver refuse a device (out of host memory).
#[test]
#[ignore = "needs a GPU"]
fn vulkan_bitrate_streams_carry_their_quantizers() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        bitrate_streams_carry_their_quantizers::<u8, _>(instance.open(device).unwrap());
        bitrate_streams_carry_their_quantizers::<u16, _>(instance.open(device).unwrap());
        scene_changes_take_the_quantizers_their_bounds_fit::<u8, _>(instance.open(device).unwrap());
        scene_changes_take_the_quantizers_their_bounds_fit::<u16, _>(
            instance.open(device).unwrap(),
        );
        a_frame_far_over_the_vbv_is_coded_again::<u8, _>(|| instance.open(device).unwrap());
        a_frame_far_over_the_vbv_is_coded_again::<u16, _>(|| instance.open(device).unwrap());
        a_session_changes_its_rates_between_frames(|| instance.open(device).unwrap());
        a_stream_past_its_bitrate_keeps_up::<u8, _>(|| instance.open(device).unwrap());
        a_stream_past_its_bitrate_keeps_up::<u16, _>(|| instance.open(device).unwrap());
    }
}

/// A still picture for long enough that its superblocks turn static, then another, then the
/// second with a strip of the first: the GPU's quantizer is not the host's for the whole frame,
/// and the header the host wrote must carry the GPU's.
fn bitrate_streams_carry_their_quantizers<S: Sample, G: Gpu>(gpu: G) {
    let (width, height) = (352, 288);
    let mut rng = Rng::new(0x0062_6974_7261_7465);
    let first = source::<S>(width, height, &mut rng);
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
            profile: S::PROFILE,
            ..SessionParams::new(width, height, rate)
        },
    )
    .unwrap();
    let what = format!("{width}x{height} on {}", session.gpu().name());
    let order: Vec<&Source<S>> = (0..14)
        .map(|_| &first)
        .chain((0..4).map(|_| &second))
        .chain((0..4).map(|_| &mixed))
        .collect();
    let (mut frames, mut recons, mut qs) = (Vec::new(), Vec::new(), Vec::new());
    for (n, source) in order.into_iter().enumerate() {
        let ticket = encode(&session, source, n as u64, false).unwrap();
        let output = session.lock(ticket, Duration::MAX).unwrap();
        let back = output.readback().unwrap().unwrap();
        let header = back.header;
        assert_eq!(
            output.info().base_q_idx,
            header.quantization.base_q_idx,
            "{what}: frame {n}"
        );
        // The uncompressed header, with the compressed header's length the frame says.
        let dims = [(width as u32, height as u32); 8];
        let mut reader = rusty_vp9::BitReader::new(output.bytes());
        let parsed = rusty_vp9::parse_uncompressed_header(&mut reader, &dims).unwrap();
        let compressed = u16::try_from(parsed.header_size).unwrap();
        let mut written = [0u8; 1024];
        let len = write_uncompressed_header(&header, compressed, &mut written).unwrap();
        assert_eq!(
            &output.bytes()[..len],
            &written[..len],
            "{what}: frame {n}'s uncompressed header"
        );
        recons.push(visible(back.recon, back.strides, width, height));
        frames.push(output.bytes().to_vec());
        qs.push(header.quantization.base_q_idx);
    }
    for (n, (decoded, recon)) in decode::<S>(&frames).iter().zip(&recons).enumerate() {
        assert!(decoded == recon, "{what}: frame {n} decodes differently");
    }
    qs.sort_unstable();
    qs.dedup();
    assert!(qs.len() > 3, "{what}: the quantizer changed little: {qs:?}");
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_scrolling_refreshes_moved_content() {
    scrolling_refreshes_moved_content::<u8, _>(CudaDevice::open(0).unwrap());
    scrolling_refreshes_moved_content::<u16, _>(CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_scrolling_refreshes_moved_content() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        scrolling_refreshes_moved_content::<u8, _>(instance.open(device).unwrap());
        scrolling_refreshes_moved_content::<u16, _>(instance.open(device).unwrap());
    }
}

/// A picture scrolling 4 rows a frame, every superblock changing, as screen content under a
/// bitrate: P frames refresh moved content (D137), and each header carries what its frame did,
/// the refresh segment's quantizer delta and the segment tree's probability, as written; every
/// frame decodes to its reconstruction.
fn scrolling_refreshes_moved_content<S: Sample, G: Gpu>(gpu: G) {
    let (width, height) = (352, 288);
    let mut rng = Rng::new(0x0073_6372_6f6c_6c00);
    let tall = source::<S>(width, height + 4 * 24, &mut rng);
    let chroma = 2 * width.div_ceil(2);
    let mut rate = Rate::cbr(400_000, (30, 1));
    rate.vbv = Vbv::Frames {
        size: 1,
        initial: 1,
    };
    let session = Session::new(
        gpu,
        SessionParams {
            content: Content::Screen,
            readback: true,
            profile: S::PROFILE,
            ..SessionParams::new(width, height, rate)
        },
    )
    .unwrap();
    let what = format!("{width}x{height} on {}", session.gpu().name());
    let (mut frames, mut recons, mut refreshed) = (Vec::new(), Vec::new(), 0);
    for n in 0..24 {
        let planes = (
            &tall.luma[4 * n * width..(4 * n + height) * width],
            &tall.uv[2 * n * chroma..(2 * n + height / 2) * chroma],
        );
        let ticket = encode_planes(&session, planes, n as u64, false).unwrap();
        let output = session.lock(ticket, Duration::MAX).unwrap();
        let back = output.readback().unwrap().unwrap();
        let header = back.header;
        if n > 0 {
            let seg = header.segmentation;
            let prob = seg.map.unwrap().tree_probs[1];
            let delta = seg.data.unwrap().features[usize::from(REFRESH_SEGMENT)].alt_q;
            assert!(
                (prob == REFRESH_TREE_PROB && delta.is_some_and(|d| d < 0))
                    || (prob == PLAIN_TREE_PROB && delta == Some(0)),
                "{what}: frame {n}: probability {prob}, delta {delta:?}"
            );
            refreshed += usize::from(prob == REFRESH_TREE_PROB);
        }
        let dims = [(width as u32, height as u32); 8];
        let mut reader = rusty_vp9::BitReader::new(output.bytes());
        let parsed = rusty_vp9::parse_uncompressed_header(&mut reader, &dims).unwrap();
        let compressed = u16::try_from(parsed.header_size).unwrap();
        let mut written = [0u8; 1024];
        let len = write_uncompressed_header(&header, compressed, &mut written).unwrap();
        assert_eq!(
            &output.bytes()[..len],
            &written[..len],
            "{what}: frame {n}'s uncompressed header"
        );
        recons.push(visible(back.recon, back.strides, width, height));
        frames.push(output.bytes().to_vec());
    }
    for (n, (decoded, recon)) in decode::<S>(&frames).iter().zip(&recons).enumerate() {
        assert!(decoded == recon, "{what}: frame {n} decodes differently");
    }
    assert!(
        refreshed > 10,
        "{what}: {refreshed} of 23 P frames refreshed"
    );
}

/// A slide: a flat background and lines of two-level text, dark or light 2x2 squares at random.
fn slide<S: Sample>(width: usize, height: usize, rng: &mut Rng) -> Source<S> {
    let mut luma = vec![level(200); width * height];
    for line in 0..height.saturating_sub(40) / 40 {
        for y in 40 + line * 40..52 + line * 40 {
            for x in 40..width.saturating_sub(40) {
                if (x + y) % 2 == 0 && rng.below(3) == 0 {
                    for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        if y + dy < height && x + dx < width {
                            luma[(y + dy) * width + x + dx] = level(30);
                        }
                    }
                }
            }
        }
    }
    Source {
        luma,
        uv: vec![level(128); 2 * width.div_ceil(2) * height.div_ceil(2)],
        bgra: Vec::new(),
    }
}

/// Screen content under a bitrate, a one-frame VBV (D156), run by the bitrate streams' tests: a
/// still picture, then its right half changed, still again, then a new picture, still for long
/// enough that detection's average settles, then a slide. Half the sampled superblocks unchanged
/// is no scene change, so that frame takes a quantizer of its own, far finer than the configured
/// worst; the new picture, random runs, is one whose bound fits no finer quantizer, coded at the
/// worst; the slide is one coded finer, inside the buffer (D270). Headers carry the quantizers,
/// and every frame decodes to its reconstruction.
fn scene_changes_take_the_quantizers_their_bounds_fit<S: Sample, G: Gpu>(gpu: G) {
    let (width, height) = (640, 360);
    let mut rng = Rng::new(0x0073_6365_6e65);
    let mut first = source::<S>(width, height, &mut rng);
    // Its left half flat: a key frame of nothing but random runs has more symbols than the entropy
    // coder has room for.
    for row in first
        .luma
        .chunks_mut(width)
        .chain(first.uv.chunks_mut(width))
    {
        row[..width / 2].fill(level(128));
    }
    let other = source(width, height, &mut rng);
    let third = source(width, height, &mut rng);
    let fourth = slide(width, height, &mut rng);
    let mut half = Source {
        luma: first.luma.clone(),
        uv: first.uv.clone(),
        bgra: first.bgra.clone(),
    };
    for row in half.luma.chunks_mut(width).zip(other.luma.chunks(width)) {
        row.0[width / 2..].copy_from_slice(&row.1[width / 2..]);
    }
    let worst = 200;
    let mut rate = Rate::cbr(8_000_000, (30, 1));
    rate.vbv = Vbv::Frames {
        size: 1,
        initial: 1,
    };
    rate.q_range = (4, worst);
    let session = Session::new(
        gpu,
        SessionParams {
            content: Content::Screen,
            readback: true,
            profile: S::PROFILE,
            ..SessionParams::new(width, height, rate)
        },
    )
    .unwrap();
    let what = format!("{width}x{height} on {}", session.gpu().name());
    let order: Vec<&Source<S>> = (0..6)
        .map(|_| &first)
        .chain((0..7).map(|_| &half))
        .chain((0..12).map(|_| &third))
        .chain((0..2).map(|_| &fourth))
        .collect();
    let (mut frames, mut recons, mut qs) = (Vec::new(), Vec::new(), Vec::new());
    for (n, source) in order.into_iter().enumerate() {
        let ticket = encode(&session, source, n as u64, false).unwrap();
        let output = session.lock(ticket, Duration::MAX).unwrap();
        assert!(!output.info().replaced, "{what}: frame {n}");
        let back = output.readback().unwrap().unwrap();
        let header = back.header;
        assert_eq!(
            output.info().base_q_idx,
            header.quantization.base_q_idx,
            "{what}: frame {n}"
        );
        let dims = [(width as u32, height as u32); 8];
        let mut reader = rusty_vp9::BitReader::new(output.bytes());
        let parsed = rusty_vp9::parse_uncompressed_header(&mut reader, &dims).unwrap();
        let compressed = u16::try_from(parsed.header_size).unwrap();
        let mut written = [0u8; 1024];
        let len = write_uncompressed_header(&header, compressed, &mut written).unwrap();
        assert_eq!(
            &output.bytes()[..len],
            &written[..len],
            "{what}: frame {n}'s uncompressed header"
        );
        recons.push(visible(back.recon, back.strides, width, height));
        frames.push(output.bytes().to_vec());
        qs.push(header.quantization.base_q_idx);
    }
    assert!(
        qs[6] + 40 < worst,
        "{what}: half the picture changed at {}: {qs:?}",
        qs[6]
    );
    assert_eq!(qs[13], worst, "{what}: the new picture: {qs:?}");
    // One frame's share of the buffer: 8 Mbit/s at 30 frames a second.
    let vbv = 8_000_000 / 30;
    assert!(
        qs[25] < worst && 8 * frames[25].len() <= vbv,
        "{what}: the slide at {} in {} bytes: {qs:?}",
        qs[25],
        frames[25].len()
    );
    for (n, (decoded, recon)) in decode::<S>(&frames).iter().zip(&recons).enumerate() {
        assert!(decoded == recon, "{what}: frame {n} decodes differently");
    }
}

/// A game's stream at a one-frame VBV, run by the bitrate streams' tests: its top scrolls and a
/// strip below changes every frame, until random runs fill the rest of the picture, which at the
/// quantizer so far take some three VBVs, then stay. The frame they come in is coded again (D279),
/// coarser and smaller, when it is locked with no later frame encoded, by locks that only check;
/// it keeps its first attempt when a later one is. A recovery frame is coded again like any other,
/// its scroll by its reference's own vectors, which neither attempt may predict from that frame's.
/// Either way every frame decodes to its reconstruction, while the picture refines and turns
/// static.
fn a_frame_far_over_the_vbv_is_coded_again<S: Sample, G: Gpu>(open: impl Fn() -> G) {
    let (width, height) = (352, 288);
    let mut rng = Rng::new(0x0073_6563_6f6e_6421);
    let strips: Vec<Source<S>> = (0..3).map(|_| source(width, 64, &mut rng)).collect();
    let mut runs = source(width, height, &mut rng);
    let tall = source(width, 64 + 4 * 12, &mut rng);
    let scroll = |picture: &mut Source<S>, n: usize| {
        let shown = &tall.luma[4 * n * width..][..64 * width];
        picture.luma[..64 * width].copy_from_slice(shown);
    };
    let pictures: Vec<Source<S>> = (0..12)
        .map(|n| {
            let mut picture = flat(width, height, 200);
            let at = 64 * width;
            picture.luma[at..2 * at].copy_from_slice(&strips[n % 3].luma);
            scroll(&mut picture, n);
            picture
        })
        .collect();
    // As far from frame 8, which the recovery frame predicts from, as that is from the one before.
    scroll(&mut runs, 9);
    let order: Vec<&Source<S>> = pictures.iter().chain((0..14).map(|_| &runs)).collect();
    let runs_at = pictures.len();
    let rate = Rate::cbr(4_000_000, (30, 1));
    let vbv = 4_000_000 / 30 / 8;
    // Each frame's quantizer, size and whether it was coded again, with a later frame encoded
    // before the runs' first frame is locked or not, and that frame a recovery frame or not.
    let stream = |later: bool, recovers: bool| -> Vec<(u8, usize, bool)> {
        let session = Session::new(
            open(),
            SessionParams {
                readback: true,
                profile: S::PROFILE,
                ..SessionParams::new(width, height, rate)
            },
        )
        .unwrap();
        let what = format!("later {later} on {}", session.gpu().name());
        let encode = |n: usize| encode(&session, order[n], n as u64, false).unwrap();
        let (mut frames, mut recons, mut infos) = (Vec::new(), Vec::new(), Vec::new());
        let mut next = encode(0);
        for n in 0..order.len() {
            let ticket = next;
            if later && n == runs_at {
                next = encode(n + 1);
            }
            let output = loop {
                match session.lock(ticket, Duration::ZERO) {
                    Err(Error::Timeout) => std::thread::yield_now(),
                    output => break output.unwrap(),
                }
            };
            let info = output.info();
            infos.push((info.base_q_idx, output.bytes().len(), info.coded_again));
            if n == runs_at {
                let from = if recovers { 8 } else { runs_at as u64 - 1 };
                assert_eq!(info.reference, Ticket(from), "{what}");
            }
            let back = output.readback().unwrap().unwrap();
            assert_eq!(
                back.header.quantization.base_q_idx, info.base_q_idx,
                "{what}"
            );
            recons.push(visible(back.recon, back.strides, width, height));
            frames.push(output.bytes().to_vec());
            drop(output);
            if recovers && n + 1 == runs_at {
                session.invalidate(ticket, ticket).unwrap();
            }
            if n + 1 < order.len() && !(later && n == runs_at) {
                next = encode(n + 1);
            }
        }
        for (n, (decoded, recon)) in decode::<S>(&frames).iter().zip(&recons).enumerate() {
            assert!(decoded == recon, "{what}: frame {n} decodes differently");
        }
        infos
    };
    let (alone, kept) = (stream(false, false), stream(true, false));
    assert!(stream(false, true)[runs_at].2, "a recovery frame");
    // The same stream up to the runs, whose first attempt the one with a later frame keeps.
    assert_eq!(alone[..runs_at], kept[..runs_at]);
    let ((q, size, again), (first_q, first_size, kept_again)) = (alone[runs_at], kept[runs_at]);
    assert!(again && !kept_again, "{alone:?} {kept:?}");
    assert!(
        2 * first_size > 3 * vbv && q > first_q && size < first_size,
        "{alone:?} {kept:?}"
    );
    assert!(
        q == 255 || 2 * size <= 3 * vbv,
        "the last attempt, at {q}, takes {size} bytes of {vbv}"
    );
}

/// A smooth picture of `width` by `height` whose 16x16 blocks each show a place of `texture`, of
/// twice the size both ways, up to 8 samples from their own: no two frames' blocks move alike.
fn turbulence<S: Sample>(texture: &[S], width: usize, height: usize, rng: &mut Rng) -> Source<S> {
    let mut picture = flat(width, height, 128);
    for (row, col) in (0..height / 16).flat_map(|r| (0..width / 16).map(move |c| (r, c))) {
        let (dy, dx) = (rng.below(17) as usize, rng.below(17) as usize);
        for y in 0..16 {
            let from = (height / 2 + row * 16 + y + dy) * 2 * width + width / 2 + col * 16 + dx;
            let to = (row * 16 + y) * width + col * 16;
            picture.luma[to..to + 16].copy_from_slice(&texture[from..from + 16]);
        }
    }
    picture
}

/// Run by the bitrate streams' tests: at quantizer 255 a picture whose blocks all move apart takes
/// nearly twice the bitrate of a one-frame VBV, and the link would fall behind by most of a frame
/// with each. A bit weighs more the further it is behind (D290), for games and screens alike:
/// frames at the same quantizer come out smaller, until the link falls no further behind, and each
/// still decodes to its reconstruction.
fn a_stream_past_its_bitrate_keeps_up<S: Sample, G: Gpu>(open: impl Fn() -> G) {
    let (width, height) = (352, 288);
    let mut rng = Rng::new(0x6265_6869_6e64);
    // Random levels 12 samples apart, and straight lines between them.
    let (cols, rows) = (2 * width / 12 + 2, 2 * height / 12 + 2);
    let levels: Vec<usize> = (0..cols * rows)
        .map(|_| rng.below(1 << S::BIT_DEPTH) as usize)
        .collect();
    let texture: Vec<S> = (0..4 * width * height)
        .map(|i| {
            let (y, x) = (i / (2 * width), i % (2 * width));
            let (r, fy, c, fx) = (y / 12, y % 12, x / 12, x % 12);
            let at = |r: usize, c: usize| levels[r * cols + c];
            let line = |r: usize| at(r, c) * (12 - fx) + at(r, c + 1) * fx;
            S::clip(((line(r) * (12 - fy) + line(r + 1) * fy) / 144) as i64)
        })
        .collect();
    let pictures: Vec<Source<S>> = (0..24)
        .map(|_| turbulence(&texture, width, height, &mut rng))
        .collect();
    let stream = |rate: Rate, content: Content| -> Vec<(u8, usize)> {
        let session = Session::new(
            open(),
            SessionParams {
                content,
                readback: true,
                profile: S::PROFILE,
                ..SessionParams::new(width, height, rate)
            },
        )
        .unwrap();
        let (mut frames, mut recons, mut infos) = (Vec::new(), Vec::new(), Vec::new());
        for (n, source) in pictures.iter().enumerate() {
            let ticket = encode(&session, source, n as u64, false).unwrap();
            let output = session.lock(ticket, Duration::MAX).unwrap();
            infos.push((output.info().base_q_idx, output.bytes().len()));
            let back = output.readback().unwrap().unwrap();
            recons.push(visible(back.recon, back.strides, width, height));
            frames.push(output.bytes().to_vec());
        }
        for (n, (decoded, recon)) in decode::<S>(&frames).iter().zip(&recons).enumerate() {
            let what = session.gpu().name();
            assert!(decoded == recon, "frame {n} on {what} decodes differently");
        }
        infos
    };
    let size = |frames: &[(u8, usize)]| frames.iter().map(|f| f.1).sum::<usize>() / frames.len();
    let free = size(&stream(Rate::constant_q(255), Content::Default)[1..]);
    let share = free * 5 / 9;
    for content in [Content::Default, Content::Screen] {
        let frames = stream(Rate::cbr((share * 8 * 60) as u32, (60, 1)), content);
        // What the link has still to send when each frame has come, in thousandths of a share.
        let mut queue = 0usize;
        let behind: Vec<usize> = frames
            .iter()
            .map(|&(_, bytes)| {
                queue = queue.saturating_sub(share) + bytes;
                queue * 1000 / share
            })
            .collect();
        let what = format!("{content:?}, shares of {share}: {frames:?}, {behind:?}");
        assert!(frames.iter().all(|f| f.0 == 255), "{what}");
        // Some 19 shares at the sizes they would have had; here under 6, and no more at the end
        // than ten frames before.
        assert!(behind.iter().all(|&b| b < 6000), "{what}");
        assert!(behind[23].abs_diff(behind[13]) < 500, "{what}");
        assert!(2 * free > 3 * size(&frames[14..]), "{free}, {what}");
    }
}

/// A game's stream at a one-frame VBV, run by the bitrate streams' tests: the top of the picture
/// changes every frame. A quarter of the bitrate, asked for while a frame is in flight, has that
/// frame coded again within one and a half of the new VBVs, and the frames after it come out
/// there too; twice the frame rate halves the VBV again, at that bitrate; and the first bitrate
/// lets them grow. Only the first frame is a key frame, and each decodes to its reconstruction.
/// The same rates again, and ones the session refuses, change nothing.
fn a_session_changes_its_rates_between_frames<G: Gpu>(open: impl Fn() -> G) {
    let (width, height) = (352, 288);
    let mut rng = Rng::new(0x0072_6174_6573_2121);
    let pictures: Vec<Source> = (0..3)
        .map(|_| {
            let mut picture = flat(width, height, 200);
            let top = source(width, 160, &mut rng);
            picture.luma[..160 * width].copy_from_slice(&top.luma);
            picture
        })
        .collect();
    let (full, quarter) = (Some(8_000_000), Some(2_000_000));
    let change = |bitrate, frame_rate| RateChange {
        bitrate,
        frame_rate,
        vbv: None,
    };
    // Each frame's bytes and whether it was coded again, with `changes` made after the encode of
    // the frame each is for and before its lock.
    let stream = |frames: usize, changes: &dyn Fn(&Session<G>, usize)| {
        let params = SessionParams {
            readback: true,
            ..SessionParams::new(width, height, Rate::cbr(8_000_000, (30, 1)))
        };
        let session = Session::new(open(), params).unwrap();
        let (mut out, mut recons) = (Vec::new(), Vec::new());
        for n in 0..frames {
            let ticket = encode(&session, &pictures[n % 3], n as u64, false).unwrap();
            changes(&session, n);
            let output = session.lock(ticket, Duration::MAX).unwrap();
            assert_eq!(output.info().key, n == 0);
            let back = output.readback().unwrap().unwrap();
            recons.push(visible(back.recon, back.strides, width, height));
            out.push((output.bytes().to_vec(), output.info().coded_again));
        }
        let bytes: Vec<Vec<u8>> = out.iter().map(|(bytes, _)| bytes.clone()).collect();
        for (n, (decoded, recon)) in decode::<u8>(&bytes).iter().zip(&recons).enumerate() {
            assert!(decoded == recon, "frame {n} decodes differently");
        }
        out
    };
    let plain = stream(17, &|_, _| {});
    let same = stream(17, &|session, _| {
        assert_eq!(session.reconfigure(&RateChange::default()), Ok(()));
        assert_eq!(session.reconfigure(&change(full, Some((30, 1)))), Ok(()));
        for refused in [
            change(Some(0), None),
            change(quarter, Some((0, 1))),
            RateChange {
                vbv: Some(Vbv::Millis {
                    size: 10,
                    initial: 11,
                }),
                ..change(quarter, None)
            },
        ] {
            assert_eq!(session.reconfigure(&refused), Err(Error::InvalidParams));
        }
    });
    assert!(plain == same);
    let changed = stream(54, &|session, n| {
        let change = match n {
            16 => change(quarter, None),
            28 => change(None, Some((60, 1))),
            40 => change(full, None),
            _ => return,
        };
        session.reconfigure(&change).unwrap();
    });
    assert!(changed[..16] == plain[..16]);
    let sizes: Vec<usize> = changed.iter().map(|(bytes, _)| bytes.len()).collect();
    assert!(changed[16].1 && !plain[16].1, "{sizes:?}");
    for (frames, vbv) in [
        (16..28, 2_000_000 / 30 / 8),
        (28..40, 2_000_000 / 60 / 8),
        (40..54, 8_000_000 / 60 / 8),
    ] {
        assert!(
            sizes[frames].iter().all(|size| 2 * size <= 3 * vbv),
            "{sizes:?} of {vbv}"
        );
    }
    let mean = |frames: std::ops::Range<usize>| {
        let sum: usize = sizes[frames.clone()].iter().sum();
        sum / frames.len()
    };
    let (quarter, eighth, half) = (mean(17..28), mean(29..40), mean(48..54));
    assert!(
        4 * quarter > 5 * eighth && half > 2 * eighth,
        "{quarter} {eighth} {half}: {sizes:?}"
    );
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_refinement_is_pending_until_a_still_picture_settles() {
    refinement_is_pending_until_a_still_picture_settles::<u8, _>(|| CudaDevice::open(0).unwrap());
    refinement_is_pending_until_a_still_picture_settles::<u16, _>(|| CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_refinement_is_pending_until_a_still_picture_settles() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        refinement_is_pending_until_a_still_picture_settles::<u8, _>(|| {
            instance.open(device).unwrap()
        });
        refinement_is_pending_until_a_still_picture_settles::<u16, _>(|| {
            instance.open(device).unwrap()
        });
    }
}

/// One picture coded again for as long as its frames say refinement is pending: at a constant
/// quantizer until its superblocks settle, under a bitrate from a coarse key frame down to the
/// session's best quantizer, refined within the budget on the way. Then the flag clears, and the
/// picture coded once more is all static.
fn refinement_is_pending_until_a_still_picture_settles<S: Sample, G: Gpu>(open: impl Fn() -> G) {
    let (width, height) = (352, 288);
    let mut rng = Rng::new(0x0070_656e_6469_6e67);
    let still = source::<S>(width, height, &mut rng);
    let mut cbr = Rate::cbr(300_000, (30, 1));
    cbr.q_range = (80, 255);
    // The rate, the frames it may take, and the best quantizer it refines down to.
    for (rate, limit, floor) in [(Rate::constant_q(100), 12usize, None), (cbr, 400, Some(80))] {
        let session = Session::new(
            open(),
            SessionParams {
                content: Content::Screen,
                readback: true,
                profile: S::PROFILE,
                ..SessionParams::new(width, height, rate)
            },
        )
        .unwrap();
        let what = format!("{:?} on {}", rate.mode, session.gpu().name());
        let mut frames: Vec<Coded<S>> = Vec::new();
        let mut qs = Vec::new();
        let mut cleared = None;
        // The frames while it holds, then one more.
        for n in 0..=limit {
            let ticket = encode(&session, &still, n as u64, false).unwrap();
            let output = session.lock(ticket, Duration::MAX).unwrap();
            let info = *output.info();
            assert!(!info.replaced, "{what}: frame {n} was replaced");
            if n == 0 {
                assert!(info.key && info.refinement_pending, "{what}: the key frame");
            }
            let back = output.readback().unwrap().unwrap();
            frames.push((
                output.bytes().to_vec(),
                false,
                Some(visible(back.recon, back.strides, width, height)),
            ));
            if cleared.is_some() {
                assert!(!info.refinement_pending, "{what}: pending again at {n}");
                let cells = back.cells.as_chunks::<4>().0;
                let segment = |c: &[u8; 4]| (u32::from_le_bytes(*c) >> 16) & 7;
                assert!(
                    cells
                        .iter()
                        .all(|c| segment(c) == u32::from(STATIC_SEGMENT)),
                    "{what}: frame {n}, after refinement, codes something"
                );
                break;
            }
            qs.push(info.base_q_idx);
            if !info.refinement_pending {
                cleared = Some(n);
            }
        }
        assert!(
            cleared.is_some(),
            "{what}: still pending after {limit} frames"
        );
        match floor {
            None => assert!(qs.iter().all(|&q| q == 100), "{what}: quantizers {qs:?}"),
            // The key frame came out coarse, and refinement took it down to the floor.
            Some(floor) => assert!(
                qs[0] > floor + 50 && qs.iter().min() == Some(&floor),
                "{what}: quantizers {qs:?}"
            ),
        }
        decodes_as_coded(&frames, &what);
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_sessions_code_streams() {
    sessions_code_streams::<u8, _>(|| CudaDevice::open(0).unwrap());
    sessions_code_streams::<u16, _>(|| CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_sessions_code_streams() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        sessions_code_streams::<u8, _>(|| instance.open(device).unwrap());
        sessions_code_streams::<u16, _>(|| instance.open(device).unwrap());
    }
}

/// Seven frames at two sizes and quantizers, with two and three frames in flight: pictures new,
/// repeated and, of 8 bits, in BGRA, and a key frame asked for at frame 4. Each frame decodes to
/// its reconstruction, which shows the picture: each plane is off by an eighth of a quantizer step
/// on average at most, where two such pictures are a third of the samples' range apart.
fn sessions_code_streams<S: Sample, G: Gpu>(open: impl Fn() -> G) {
    let mut rng = Rng::new(0x0073_6573_7369_6f6e);
    for ((width, height), in_flight, q) in [((130, 70), 2, 30), ((352, 288), 3, 120)] {
        let session = Session::new(
            open(),
            SessionParams {
                frames_in_flight: in_flight,
                readback: true,
                profile: S::PROFILE,
                ..SessionParams::new(width, height, Rate::constant_q(q))
            },
        )
        .unwrap();
        let what = format!("{width}x{height} on {}", session.gpu().name());
        let sources: Vec<Source<S>> = (0..3).map(|_| source(width, height, &mut rng)).collect();
        // Which source each frame takes, every third in BGRA where the session takes it.
        let order = [0, 1, 1, 2, 0, 0, 1];
        let submit = |n: usize, timestamp: u64, force_key: bool| {
            let source = &sources[order[n]];
            if S::PROFILE != Profile::Zero || n % 3 != 2 {
                return encode(&session, source, timestamp, force_key);
            }
            session.encode(&Input {
                picture: bgra(source, width),
                timestamp,
                force_key,
            })
        };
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
        for n in 0..order.len() {
            if waiting.len() == in_flight {
                assert_eq!(submit(n, 0, false), Err(Error::Busy), "{what}: frame {n}");
                take(waiting.pop_front().unwrap(), &mut frames);
            }
            let ticket = submit(n, 1000 + n as u64, n == 4).unwrap();
            assert_eq!(ticket, Ticket(n as u64), "{what}");
            waiting.push_back(ticket);
        }
        while let Some(ticket) = waiting.pop_front() {
            take(ticket, &mut frames);
        }
        for (n, (decoded, recon)) in decode::<S>(&frames).iter().zip(&recons).enumerate() {
            assert!(decoded == recon, "{what}: frame {n} decodes differently");
            // What BGRA pictures convert to is the converter's tests' to say.
            if S::PROFILE == Profile::Zero && n % 3 == 2 {
                continue;
            }
            let Source { luma, uv, .. } = &sources[order[n]];
            let chroma = |at: usize| uv.iter().skip(at).step_by(2).copied().collect();
            for (plane, there) in recon.iter().zip([luma.clone(), chroma(0), chroma(1)]) {
                let off = |(a, b): (&S, &S)| u64::from(a.value().abs_diff(b.value()));
                let error: u64 = plane.iter().zip(&there).map(off).sum();
                let step = u64::from(steps(S::PROFILE)[1][usize::from(q)].unsigned_abs());
                assert!(
                    8 * error <= step * plane.len() as u64,
                    "{what}: frame {n} is off by {error} over {} samples",
                    plane.len()
                );
            }
        }
        assert_eq!([0, 4].map(|n| color_space(&frames[n])), [2, 2], "{what}");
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
    screens_alone_shape_new_content::<S, _>(open);
}

/// Run by the streams' tests: a grey picture, then a new one. Inside the frame only shaping makes
/// blocks of 8x8 samples: screen content's P frame has some, a game's none.
fn screens_alone_shape_new_content<S: Sample, G: Gpu>(open: impl Fn() -> G) {
    let (width, height) = (352, 288);
    let mut rng = Rng::new(0x0073_6861_7065);
    let pictures: [Source<S>; 2] = [flat(width, height, 128), source(width, height, &mut rng)];
    for content in [Content::Default, Content::Screen] {
        let session = Session::new(
            open(),
            SessionParams {
                content,
                readback: true,
                profile: S::PROFILE,
                ..SessionParams::new(width, height, Rate::constant_q(100))
            },
        )
        .unwrap();
        let what = format!("{content:?} on {}", session.gpu().name());
        let (mut frames, mut small) = (Vec::<Coded<S>>::new(), 0);
        for (n, picture) in pictures.iter().enumerate() {
            let ticket = encode(&session, picture, n as u64, false).unwrap();
            let output = session.lock(ticket, Duration::MAX).unwrap();
            let back = output.readback().unwrap().unwrap();
            let blocks = back.cells.as_chunks::<4>().0.iter();
            small = blocks
                .filter_map(|&cell| block_info(u32::from_le_bytes(cell), 0, TxMode::Select))
                .filter(|block| block.size == BlockSize::B8x8)
                .count();
            let recon = visible::<S>(back.recon, back.strides, width, height);
            frames.push((output.bytes().to_vec(), false, Some(recon)));
        }
        decodes_as_coded(&frames, &what);
        assert_eq!(
            small > 0,
            content == Content::Screen,
            "{what}: {small} cells in blocks of 8x8 samples"
        );
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_presets_code_what_they_search() {
    presets_code_what_they_search::<u8, _>(|| CudaDevice::open(0).unwrap());
    presets_code_what_they_search::<u16, _>(|| CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_presets_code_what_they_search() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        presets_code_what_they_search::<u8, _>(|| instance.open(device).unwrap());
        presets_code_what_they_search::<u16, _>(|| instance.open(device).unwrap());
    }
}

/// A textured picture panning a quarter of a sample down and three across a frame, at every
/// preset (D292): each stream decodes as coded; the finest step of P1's vectors is a whole
/// sample, of P2's a half and of P3's and P4's a quarter; and P5 to P7 code P4's stream byte for
/// byte.
fn presets_code_what_they_search<S: Sample, G: Gpu>(open: impl Fn() -> G) {
    let (width, height): (usize, usize) = (352, 288);
    let (cw, ch) = (width.div_ceil(2), height.div_ceil(2));
    let base = textured_picture::<S>(width, height, &mut Rng::new(0x7072_6573_6574));
    let sources: Vec<Source<S>> = (0..6)
        .map(|n| {
            let mv = Mv {
                row: 2 * n,
                col: 6 * n,
            };
            let moved = translate(&base, mv, InterpFilter::Regular);
            let row = |p: usize, y: usize, w: usize| &moved.planes[p][y * moved.strides[p]..][..w];
            Source {
                luma: (0..height)
                    .flat_map(|y| row(0, y, width).to_vec())
                    .collect(),
                uv: (0..ch)
                    .flat_map(|y| row(1, y, cw).iter().zip(row(2, y, cw)))
                    .flat_map(|(&u, &v)| [u, v])
                    .collect(),
                bgra: Vec::new(),
            }
        })
        .collect();
    // The finest step a vector component takes, in eighths of a sample.
    let step = |c: i16| [8, 4, 2].into_iter().find(|&s| c % s == 0).unwrap_or(1);
    let mut p4 = Vec::new();
    for preset in [
        Preset::P1,
        Preset::P2,
        Preset::P3,
        Preset::P4,
        Preset::P5,
        Preset::P6,
        Preset::P7,
    ] {
        let session = Session::new(
            open(),
            SessionParams {
                preset,
                readback: true,
                profile: S::PROFILE,
                ..SessionParams::new(width, height, Rate::constant_q(100))
            },
        )
        .unwrap();
        let what = format!("{preset:?} on {}", session.gpu().name());
        let (mut frames, mut finest) = (Vec::new(), 8);
        for (n, source) in sources.iter().enumerate() {
            let ticket = encode(&session, source, n as u64, false).unwrap();
            let output = session.lock(ticket, Duration::MAX).unwrap();
            let back = output.readback().unwrap().unwrap();
            let (cells, mvs) = (back.cells.as_chunks::<4>().0, back.mvs.as_chunks::<4>().0);
            for (&cell, &mv) in cells.iter().zip(mvs) {
                // The transform mode does not change what a cell's vector reads.
                let block = block_info(
                    u32::from_le_bytes(cell),
                    u32::from_le_bytes(mv),
                    TxMode::Select,
                );
                if let Some(BlockInfo {
                    prediction: Prediction::Inter { mv, .. },
                    ..
                }) = block
                {
                    finest = finest.min(step(mv.row)).min(step(mv.col));
                }
            }
            let recon = visible::<S>(back.recon, back.strides, width, height);
            frames.push((output.bytes().to_vec(), false, Some(recon)));
        }
        decodes_as_coded(&frames, &what);
        let expected = match preset {
            Preset::P1 => 8,
            Preset::P2 => 4,
            _ => 2,
        };
        assert_eq!(finest, expected, "{what}: the finest step of its vectors");
        let bytes: Vec<Vec<u8>> = frames.into_iter().map(|f| f.0).collect();
        match preset {
            Preset::P4 => p4 = bytes,
            Preset::P5 | Preset::P6 | Preset::P7 => assert!(bytes == p4, "{what}: not P4's stream"),
            _ => {}
        }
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
        SessionParams {
            input_size: Some((63, 64)),
            ..params
        },
        SessionParams {
            input_size: Some((64, 63)),
            ..params
        },
        // P010 pictures are not scaled, and frames in HDR have 10 bits.
        SessionParams {
            profile: Profile::Two,
            input_size: Some((65, 64)),
            ..params
        },
        SessionParams {
            color: Color::Bt2020Pq,
            ..params
        },
    ] {
        assert_eq!(Session::new(open(), bad).err(), Some(Error::InvalidParams));
    }
    let session = Session::new(open(), params).unwrap();
    // A constant quantizer has no bitrate to change.
    let change = RateChange {
        bitrate: Some(1_000_000),
        ..RateChange::default()
    };
    assert_eq!(session.reconfigure(&change), Err(Error::InvalidParams));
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
    // Bytes enough for NV12's rows, or for all but the last of P010's.
    let words = vec![0u8; 2 * 64 * 64];
    let p010 = |luma, luma_pitch, uv, uv_pitch| Picture::P010 {
        luma,
        luma_pitch,
        uv,
        uv_pitch,
    };
    let whole = p010(&words, 128, &words, 128);
    let refuses = |session: &Session<G>, picture, error| {
        let input = Input {
            picture,
            timestamp: 0,
            force_key: false,
        };
        assert_eq!(session.encode(&input), Err(error));
    };
    refuses(&session, short, Error::InvalidInput);
    refuses(&session, narrow, Error::InvalidInput);
    // Each depth takes its own pictures alone.
    refuses(&session, whole, Error::Unsupported);
    let ten = SessionParams {
        profile: Profile::Two,
        ..params
    };
    let ten = Session::new(open(), ten).unwrap();
    for picture in [
        p010(&words, 64, &words, 128),
        p010(&words, 128, &words, 64),
        p010(&words[1..], 128, &words, 128),
        p010(&words, 128, &words[..128 * 32 - 1], 128),
    ] {
        refuses(&ten, picture, Error::InvalidInput);
    }
    let eight = Picture::Nv12 {
        luma: &words,
        luma_pitch: 128,
        uv: &words,
        uv_pitch: 128,
    };
    let pixels = vec![0u8; 4 * 64 * 64];
    let bgra = Picture::Bgra {
        pixels: &pixels,
        pitch: 256,
    };
    refuses(&ten, eight, Error::Unsupported);
    refuses(&ten, bgra, Error::Unsupported);
    // And HDR its own: of whole rows, and P010 of the frame size.
    let halves = |pixels, pitch| Picture::Rgba16f { pixels, pitch };
    let hdr10 = |pixels, pitch| Picture::Rgb10a2 { pixels, pitch };
    let wide = vec![0u8; 8 * 65 * 64];
    refuses(&ten, halves(&wide, 512), Error::Unsupported);
    refuses(&ten, hdr10(&wide, 256), Error::Unsupported);
    let hdr = |input| SessionParams {
        profile: Profile::Two,
        color: Color::Bt2020Pq,
        input_size: Some(input),
        ..params
    };
    let larger = Session::new(open(), hdr((65, 64))).unwrap();
    let hdr = Session::new(open(), hdr((64, 64))).unwrap();
    refuses(&hdr, eight, Error::Unsupported);
    refuses(&hdr, bgra, Error::Unsupported);
    refuses(&hdr, halves(&wide, 504), Error::InvalidInput);
    refuses(
        &hdr,
        halves(&wide[..512 * 64 - 1], 512),
        Error::InvalidInput,
    );
    refuses(&hdr, hdr10(&wide, 252), Error::InvalidInput);
    refuses(&hdr, hdr10(&wide[..256 * 64 - 1], 256), Error::InvalidInput);
    refuses(&larger, p010(&wide, 132, &wide, 132), Error::Unsupported);
    let input = Input {
        picture: whole,
        timestamp: 0,
        force_key: false,
    };
    assert_eq!(ten.encode(&input), Ok(Ticket(0)));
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
    assert_eq!(decode::<u8>(&frames).len(), 12);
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

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_larger_pictures_are_scaled_down() {
    larger_pictures_are_scaled_down(|| CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_larger_pictures_are_scaled_down() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        larger_pictures_are_scaled_down(|| instance.open(device).unwrap());
    }
}

/// `source`, of size `from`, scaled down `to` by vp9e-ref: each of its planes apart, NV12's chroma
/// at half the size each way, rounded up.
fn scaled(source: &Source, from: (usize, usize), to: (usize, usize)) -> Source {
    let chroma = |(w, h): (usize, usize)| (w.div_ceil(2), h.div_ceil(2));
    Source {
        luma: scale_down(&source.luma, from.0, 1, from, to),
        uv: scale_down(&source.uv, 2 * chroma(from).0, 2, chroma(from), chroma(to)),
        bgra: scale_down(&source.bgra, 4 * from.0, 4, from, to),
    }
}

/// A session given pictures larger than its frames codes them as a session of the frame size codes
/// the same pictures scaled down by vp9e-ref, byte for byte, NV12 and BGRA alike: by a half and by
/// uneven ratios between odd sizes.
fn larger_pictures_are_scaled_down<G: Gpu>(open: impl Fn() -> G) {
    let mut rng = Rng::new(0x7363_616c);
    for (input, (width, height)) in [((240, 136), (160, 90)), ((97, 65), (64, 48))] {
        let rate = Rate::constant_q(120);
        let frame = SessionParams::new(width, height, rate);
        let larger = Session::new(
            open(),
            SessionParams {
                input_size: Some(input),
                ..frame
            },
        )
        .unwrap();
        let plain = Session::new(open(), frame).unwrap();
        for n in 0..4 {
            let source = source(input.0, input.1, &mut rng);
            let small = scaled(&source, input, (width, height));
            let [scaling, reference] = [(&larger, &source, input.0), (&plain, &small, width)].map(
                |(session, source, picture_width)| {
                    let input = Input {
                        picture: picture(source, picture_width, n),
                        timestamp: n as u64,
                        force_key: false,
                    };
                    let ticket = session.encode(&input).unwrap();
                    session
                        .lock(ticket, Duration::MAX)
                        .unwrap()
                        .bytes()
                        .to_vec()
                },
            );
            assert!(
                scaling == reference,
                "{}x{} to {width}x{height}, frame {n} on {}",
                input.0,
                input.1,
                larger.gpu().name()
            );
        }
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_hdr_pictures_code_as_converted() {
    hdr_pictures_code_as_converted(|| CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_hdr_pictures_code_as_converted() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        hdr_pictures_code_as_converted(|| instance.open(device).unwrap());
    }
}

/// An HDR session given half-float and HDR10 pictures codes them as one given what vp9e-ref makes
/// of them in P010 does, byte for byte: pictures of the frame size, and larger ones scaled down.
/// Its key frame names BT.2020, and its frames decode to their reconstructions.
fn hdr_pictures_code_as_converted<G: Gpu>(open: impl Fn() -> G) {
    let mut rng = Rng::new(0x6864_7270);
    for (size, (width, height)) in [((130, 70), (130, 70)), ((240, 136), (160, 90))] {
        let params = SessionParams {
            profile: Profile::Two,
            color: Color::Bt2020Pq,
            readback: true,
            ..SessionParams::new(width, height, Rate::constant_q(60))
        };
        let larger = SessionParams {
            input_size: Some(size),
            ..params
        };
        let session = Session::new(open(), larger).unwrap();
        let reference = Session::new(open(), params).unwrap();
        let what = format!("{size:?} to {width}x{height} on {}", session.gpu().name());
        let mut frames = Vec::new();
        for n in 0..4u64 {
            let format = if n % 2 == 0 {
                Format::Rgba16f
            } else {
                Format::Rgb10a2
            };
            // Runs of one colour, in half floats of the light a screen shows.
            let pitch = format.bytes() * size.0;
            let mut pixels = Vec::with_capacity(pitch * size.1);
            while pixels.len() < pitch * size.1 {
                let bits = rng.next_u64();
                let bits = match format {
                    Format::Rgba16f => (bits & 0x0fff_0fff_0fff_0fff) + 0x3400_3400_3400_3400,
                    Format::Rgb10a2 => bits,
                };
                let left = (pitch * size.1 - pixels.len()) / format.bytes();
                let run = left.min(1 + rng.below(24) as usize);
                pixels.extend(bits.to_le_bytes()[..format.bytes()].repeat(run));
            }
            let input = Input {
                picture: match format {
                    Format::Rgba16f => Picture::Rgba16f {
                        pixels: &pixels,
                        pitch,
                    },
                    Format::Rgb10a2 => Picture::Rgb10a2 {
                        pixels: &pixels,
                        pitch,
                    },
                },
                timestamp: n,
                force_key: false,
            };
            let converted = if size == (width, height) {
                hdr_to_picture(format, &pixels, pitch, width, height)
            } else {
                let scaled = scale_hdr(format, &pixels, pitch, size, (width, height));
                hdr_to_picture(Format::Rgb10a2, &scaled, 4 * width, width, height)
            };
            let [luma, u, v] = [0, 1, 2].map(|p| converted.visible(p));
            let uv: Vec<u16> = u.into_iter().zip(v).flat_map(|(u, v)| [u, v]).collect();
            let ticket = session.encode(&input).unwrap();
            let output = session.lock(ticket, Duration::MAX).unwrap();
            let ticket = encode_planes(&reference, (&luma, &uv), n, false).unwrap();
            let expected = reference.lock(ticket, Duration::MAX).unwrap();
            assert!(
                output.bytes() == expected.bytes(),
                "{what}: frame {n}, {format:?}"
            );
            let back = output.readback().unwrap().unwrap();
            let recon = visible(back.recon, back.strides, width, height);
            frames.push((output.bytes().to_vec(), false, Some(recon)));
        }
        assert_eq!(color_space(&frames[0].0), 5, "{what}");
        decodes_as_coded::<u16>(&frames, &what);
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_hdr_sessions_start_finer() {
    hdr_sessions_start_finer(|| CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_hdr_sessions_start_finer() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        hdr_sessions_start_finer(|| instance.open(device).unwrap());
    }
}

/// At a bitrate an HDR session starts from HDR's smaller sizes (D335): given the same samples, its
/// first key frame takes a finer quantizer than a 10-bit SDR session's.
fn hdr_sessions_start_finer<G: Gpu>(open: impl Fn() -> G) {
    let (width, height) = (130, 70);
    let mut rng = Rng::new(0x6864_7271);
    let mut samples = |n| -> Vec<u16> { (0..n).map(|_| rng.below(1024) as u16).collect() };
    let (luma, uv) = (samples(width * height), samples(width * height / 2));
    let [sdr, hdr] = [Color::Bt709, Color::Bt2020Pq].map(|color| {
        let params = SessionParams {
            profile: Profile::Two,
            color,
            ..SessionParams::new(width, height, Rate::cbr(500_000, (60, 1)))
        };
        let session = Session::new(open(), params).unwrap();
        let ticket = encode_planes(&session, (&luma, &uv), 0, false).unwrap();
        let output = session.lock(ticket, Duration::MAX).unwrap();
        output.info().base_q_idx
    });
    assert!(hdr + 20 < sdr, "SDR at {sdr}, HDR at {hdr}");
}
