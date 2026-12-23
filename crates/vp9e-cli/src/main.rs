//! `vp9e-cli`, the encoder's command-line tool. It runs the decoder oracles: it codes test streams
//! with the CPU reference encoder or on the GPU, and checks that every available decoder outputs
//! exactly the reference reconstruction, frame by frame. And it codes raw sequences on the GPU.

mod browsers;
#[cfg(windows)]
mod capture;
#[cfg(windows)]
mod gpu;
mod libyuv;
#[cfg(windows)]
mod live;
mod serve;

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

#[cfg(windows)]
use vp9e::rate::{DEFAULT_MIN_Q, DEFAULT_MIN_Q_10, DEFAULT_MIN_Q_HDR, Rate, Vbv};
#[cfg(windows)]
use vp9e::session::{Color, Content};
use vp9e_core::block::BlockSize;
use vp9e_core::compressed::TxMode;
use vp9e_core::header::{Profile, TileLayout, tile_cols_log2_range};
use vp9e_core::ivf;
#[cfg(windows)]
use vp9e_ref::encoder::Picture;
use vp9e_ref::md5::hex;
use vp9e_ref::sample::Sample;
use vp9e_ref::streams::{
    Rng, STREAM_TX_MODES, StreamConfig, TestStream, high_level_stream, test_stream,
};

const USAGE: &str = "\
usage: vp9e-cli oracle [options]
       vp9e-cli encode --gpu RUNTIME --size WxH [rate] [--bit-depth N] [--hdr] [--frames N]
                       [--check] [--gpu-priority CLASS] INPUT OUTPUT.ivf
       vp9e-cli capture --output DISPLAY --gpu RUNTIME [rate] [--hdr] [--frames N]
                        [--serve PORT] [--gpu-priority CLASS] OUTPUT.ivf
       vp9e-cli browsers [--chrome PATH] [--firefox PATH] [--only BROWSER] STREAM.ivf...

Codes test streams at sizes from 1x1 to 1920x1080 and quantizers from lossless to 255, and checks
every decoder's output against the reference reconstruction. Each stream is a key frame with
residual, then P frames with random modes, motion vectors, residual and, in some streams,
transform sizes, then a P frame that repeats its reference.

options:
  --decoders LIST  any of rusty,vp9,libvpx (default: all; FFmpeg's are skipped when FFmpeg is
                   missing, unless named)
  --ffmpeg PATH    the FFmpeg executable (default: $VP9E_FFMPEG, then ffmpeg on PATH)
  --seeds N        streams per size and quantizer (default 1)
  --bit-depth N    the streams' samples, 8 bits (default) or 10, profile 2; at 10 bits one more
                   stream, on the CPU only, has levels that only 10 bits have
  --gpu RUNTIME    code the streams on the GPU, on `cuda` or on `vulkan:N`, the Vulkan loader's
                   Nth device: the key frames on the GPU's decisions, the P frames on random
                   ones, each frame checked against the CPU reference encoder given the same
                   decisions; the repeat P frame stays on the CPU, and lossless streams are
                   left out
  --keep DIR       write the streams there as IVF files instead of a temporary directory, each
                   with a .md5 file beside it: the MD5 of each reconstructed frame's visible Y, U
                   and V samples, one line a frame

`encode` codes raw I420 frames (Windows only) on `cuda` or `vulkan:N`: the first as a key frame in
16x16 blocks, the others as P frames of 16x16 blocks predicting from the frame before, their modes
decided on the GPU from its motion search, but for the superblocks whose source has not changed,
which skip whole in a segment of their own. --frames codes at most N frames, and --check checks
every frame against the CPU reference encoder given the same decisions, and its static superblocks
against the CPU's comparison of the sources. The frames are --fps a second, which the IVF file
says; a .md5 file beside it holds each reconstruction's MD5, as oracle --keep writes them.
--bit-depth 10 takes 10-bit frames, each sample a little-endian 16-bit word (yuv420p10le), and
codes them in profile 2. --hdr takes the same in BT.2020 with PQ, limited range, and the stream
names BT.2020.

rate, for encode and capture:
  --q Q            every frame's quantizer index, 1 to 255 (default 100)
  --bitrate RATE   a constant bitrate instead, in bits per second, with k or M for thousands or
                   millions: libvpx's one-pass CBR
  --fps N          the frame rate a bitrate is shared out by (default 60); capture follows the
                   desktop's from there
  --vbv N          the VBV, N frames at that rate (default 1), full at the start
  --vbv-ms N       the VBV in milliseconds instead
  --min-q Q        the best and worst quantizer index a bitrate may choose (default 40, at 10 bits
                   46, in HDR 24, or the worst if finer, and 255); refinement of a still picture
                   stops at the best
  --max-q Q
  --content KIND   default or screen: screen content takes libvpx's screen rate control
  --max-frame P    the largest frame, P percent of the raw picture (default 75); a frame that
                   would be larger is replaced by one showing the frame before, or a grey key
                   frame, and so is one there is no room to code, about 30% of the raw picture
  --max-frame-bytes N
                   and N bytes at most (default 6000000)

--gpu-priority CLASS, for encode and capture, asks Windows to schedule this process's GPU work
at CLASS against other processes': realtime, high or normal (every process's until it asks). It
prints the class the process got. Beside a game holding an RTX 5060 at full load, only realtime
kept the latency near its idle latency; on an RX 9060 XT no class changed it.

`capture` codes the desktop of one display (Windows only), named as Windows names it, such as
\\\\.\\DISPLAY2: duplicated on the adapter that drives it and coded live through a session on that
adapter, with `cuda` or `vulkan`, each frame as soon as the desktop changes, --frames of them
(default 600); while the last frame leaves refinement pending, it codes that frame again whenever
a frame interval passes without a new one. It prints each frame's GPU time and its latency from
the desktop to the bitstream, p50, p95 and p99, the desktop frames it skipped and the frames it
coded again. --hdr codes the desktop of an HDR display as it is, in 10-bit frames in BT.2020 with
PQ; without it Windows hands that desktop over in 8 bits, its highlights cut. --serve PORT serves an
8-bit stream live on that port of 127.0.0.1 to pages opened at http://127.0.0.1:PORT/?live: a page
that joins gets a key frame, then every frame, which it decodes and draws. Each page's latency from
the desktop to the bitstream, to the frame's arrival, to its decoded output and to its drawing is
printed at the end, in the performance counter's clock, which each page maps its own to by pings.

Both print the stream's bitrate, its largest frame against the VBV, the frames replaced, and
its quantizers.

`browsers` checks that Chrome and Firefox decode IVF streams through WebCodecs to the pictures
rusty_vp9 decodes, which must match the .md5 file beside a stream when there is one. Each browser
starts headless with a profile of its own and opens the page this tool serves on 127.0.0.1, which
decodes every frame and returns its MD5: of the YUV where the browser hands out YUV, of libyuv's
BT.709 conversion to RGB where it hands out RGB, as Firefox does. --chrome and --firefox name
the executables, and --only chrome or --only firefox runs one.";

const SIZES: [(usize, usize); 11] = [
    (1, 1),
    (8, 8),
    (17, 9),
    (64, 64),
    (65, 33),
    (130, 70),
    (64, 200),
    (352, 288),
    (520, 72),
    (1100, 40),
    (1920, 1080),
];
/// The GPU's block sizes, a different one for each stream in turn.
const GPU_BLOCKS: [BlockSize; 4] = [
    BlockSize::B8x8,
    BlockSize::B16x16,
    BlockSize::B32x32,
    BlockSize::B64x64,
];
const QUANTIZERS: [u8; 5] = [0, 1, 40, 120, 255];
const INTER_FRAMES: usize = 3;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("oracle") => Options::parse(&args[1..]).and_then(|o| oracle(&o)),
        Some("encode") => encode(&args[1..]),
        Some("capture") => capture(&args[1..]),
        Some("browsers") => browsers::browsers(&args[1..]),
        _ => Err(USAGE.to_owned()),
    };
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::from(2)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Decoder {
    /// rusty_vp9, in process.
    Rusty,
    /// FFmpeg's native decoder.
    FfmpegVp9,
    /// libvpx, through FFmpeg.
    Libvpx,
}

impl Decoder {
    fn name(self) -> &'static str {
        match self {
            Self::Rusty => "rusty",
            Self::FfmpegVp9 => "vp9",
            Self::Libvpx => "libvpx",
        }
    }
}

#[derive(Debug)]
struct Options {
    decoders: Vec<Decoder>,
    /// The decoders were named, so a missing FFmpeg is an error rather than a skip.
    named: bool,
    ffmpeg: PathBuf,
    seeds: usize,
    /// The streams' profile, by their samples' bit depth.
    profile: Profile,
    gpu: Option<String>,
    keep: Option<PathBuf>,
}

impl Options {
    fn parse(args: &[String]) -> Result<Self, String> {
        let mut options = Self {
            decoders: vec![Decoder::Rusty, Decoder::FfmpegVp9, Decoder::Libvpx],
            named: false,
            ffmpeg: std::env::var_os("VP9E_FFMPEG").map_or_else(|| "ffmpeg".into(), PathBuf::from),
            seeds: 1,
            profile: Profile::Zero,
            gpu: None,
            keep: None,
        };
        let mut args = args.iter();
        while let Some(flag) = args.next() {
            let mut value = || {
                args.next()
                    .ok_or(format!("{flag} needs a value\n\n{USAGE}"))
            };
            match flag.as_str() {
                "--decoders" => {
                    options.named = true;
                    options.decoders = value()?
                        .split(',')
                        .map(|name| match name {
                            "rusty" => Ok(Decoder::Rusty),
                            "vp9" => Ok(Decoder::FfmpegVp9),
                            "libvpx" => Ok(Decoder::Libvpx),
                            _ => Err(format!("unknown decoder {name}\n\n{USAGE}")),
                        })
                        .collect::<Result<_, _>>()?;
                }
                "--ffmpeg" => options.ffmpeg = value()?.into(),
                "--seeds" => {
                    options.seeds = value()?
                        .parse()
                        .map_err(|_| format!("--seeds needs a count\n\n{USAGE}"))?;
                }
                "--bit-depth" => options.profile = profile_of(value()?)?,
                "--gpu" => options.gpu = Some(value()?.clone()),
                "--keep" => options.keep = Some(value()?.into()),
                _ => return Err(format!("unknown option {flag}\n\n{USAGE}")),
            }
        }
        Ok(options)
    }
}

/// The profile of the samples --bit-depth names.
fn profile_of(bit_depth: &str) -> Result<Profile, String> {
    match bit_depth {
        "8" => Ok(Profile::Zero),
        "10" => Ok(Profile::Two),
        other => Err(format!("--bit-depth is 8 or 10, not {other}")),
    }
}

/// A coded stream of any bit depth, and what every decoder must output for its frames.
struct OracleStream {
    width: usize,
    height: usize,
    bit_depth: u32,
    frames: Vec<Vec<u8>>,
    /// Each picture's visible Y, U and V samples, as decoders write them.
    planes: Vec<[Vec<u8>; 3]>,
    md5s: Vec<[u8; 16]>,
}

impl<S: Sample> From<TestStream<S>> for OracleStream {
    fn from(stream: TestStream<S>) -> Self {
        let pictures = &stream.pictures;
        Self {
            width: pictures[0].width,
            height: pictures[0].height,
            bit_depth: S::BIT_DEPTH,
            planes: pictures
                .iter()
                .map(|picture| [0, 1, 2].map(|p| picture.bytes(p)))
                .collect(),
            md5s: pictures.iter().map(|picture| picture.md5()).collect(),
            frames: stream.frames,
        }
    }
}

/// The test stream of `config`, coded on the CPU in `profile`.
fn cpu_stream(config: &StreamConfig, profile: Profile) -> Result<OracleStream, String> {
    match profile {
        Profile::Zero => test_stream::<u8>(config).map(OracleStream::from),
        Profile::Two => test_stream::<u16>(config).map(OracleStream::from),
    }
    .map_err(|e| format!("{e:?}"))
}

/// Runs every stream through every decoder; returns whether all matched.
fn oracle(options: &Options) -> Result<bool, String> {
    let mut decoders = options.decoders.clone();
    let ffmpeg_wanted = decoders.iter().any(|&d| d != Decoder::Rusty);
    if ffmpeg_wanted && !ffmpeg_works(&options.ffmpeg) {
        if options.named {
            return Err(format!("FFmpeg not found at {}", options.ffmpeg.display()));
        }
        println!(
            "FFmpeg not found at {}: checking rusty_vp9 only",
            options.ffmpeg.display()
        );
        decoders.retain(|&d| d == Decoder::Rusty);
    }
    let dir = match &options.keep {
        Some(dir) => dir.clone(),
        None => std::env::temp_dir().join(format!("vp9e-oracle-{}", std::process::id())),
    };
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    #[cfg(windows)]
    let gpu = options
        .gpu
        .as_deref()
        .map(|runtime| gpu::coders(runtime, options.profile))
        .transpose()?;
    #[cfg(windows)]
    if let Some((_, name)) = &gpu {
        println!("coded on {name}");
    }
    #[cfg(not(windows))]
    if options.gpu.is_some() {
        return Err("--gpu needs Windows".to_owned());
    }

    let mut rng = Rng::new(0x6f72_6163_6c65);
    let (mut streams, mut failures) = (0, 0);
    for (width, height) in SIZES {
        for (i, base_q_idx) in QUANTIZERS.into_iter().enumerate() {
            // Lossless frames take the Walsh-Hadamard transform, which the GPU does not.
            if options.gpu.is_some() && base_q_idx == 0 {
                continue;
            }
            for _ in 0..options.seeds {
                // Every tile-column count the width allows, in turn; the rest at random.
                let (min, max) = tile_cols_log2_range(u32::try_from(width).unwrap_or(u32::MAX));
                let tx_mode = if base_q_idx == 0 {
                    TxMode::Only4x4
                } else {
                    rng.pick(&STREAM_TX_MODES)
                };
                let tiles = TileLayout {
                    log2_cols: min + u8::try_from(i).unwrap_or(0) % (max - min + 1),
                    log2_rows: rng.pick(&[0, 1, 2]),
                };
                let config = StreamConfig {
                    width,
                    height,
                    base_q_idx,
                    tx_mode,
                    tiles,
                    inter_frames: INTER_FRAMES,
                    seed: rng.next_u64(),
                };
                let block = GPU_BLOCKS[streams % GPU_BLOCKS.len()];
                #[cfg(windows)]
                let stream = match &gpu {
                    Some((coders, _)) => coders.stream(&config, block),
                    None => cpu_stream(&config, options.profile),
                };
                #[cfg(not(windows))]
                let stream = cpu_stream(&config, options.profile);
                let stream = stream.map_err(|e| format!("{config:?}: {e}"))?;
                let what = format!(
                    "{width}x{height} q {base_q_idx} {:?} tiles {}x{}{}",
                    config.tx_mode,
                    1 << config.tiles.log2_cols,
                    1 << config.tiles.log2_rows,
                    if options.gpu.is_some() {
                        format!(" GPU {block:?}")
                    } else {
                        String::new()
                    }
                );
                let depth = if options.profile == Profile::Two {
                    "_10bit"
                } else {
                    ""
                };
                let name = format!(
                    "{width}x{height}_q{base_q_idx}{depth}_{:016x}.ivf",
                    config.seed
                );
                failures += check(options, &decoders, &dir.join(name), &what, &stream)?;
                streams += 1;
            }
        }
    }
    if options.profile == Profile::Two && options.gpu.is_none() {
        let stream = high_level_stream().map_err(|e| format!("{e:?}"))?.into();
        let path = dir.join("levels_past_14_bits.ivf");
        failures += check(options, &decoders, &path, "levels past 14 bits", &stream)?;
        streams += 1;
    }
    if options.keep.is_none() {
        // Best effort: a leftover temporary directory is harmless.
        let _ = std::fs::remove_dir_all(&dir);
    }
    let names: Vec<_> = decoders.iter().map(|d| d.name()).collect();
    println!(
        "{streams} streams, {} frames each, coded on the {}, decoders {}: {failures} failures",
        1 + INTER_FRAMES,
        if options.gpu.is_some() { "GPU" } else { "CPU" },
        names.join(",")
    );
    Ok(failures == 0)
}

/// Writes `stream` to the IVF file `path`, with its MD5 file when it is kept, runs it through
/// every decoder and prints what each made of it after `what`. Returns how many failed.
fn check(
    options: &Options,
    decoders: &[Decoder],
    path: &Path,
    what: &str,
    stream: &OracleStream,
) -> Result<usize, String> {
    write_ivf(path, &stream.frames, stream.width, stream.height, 30)?;
    if options.keep.is_some() {
        write_md5(&path.with_extension("md5"), stream.md5s.iter().copied())?;
    }
    let mut line = format!("{what}:");
    let mut failures = 0;
    for &decoder in decoders {
        let verdict = match run(decoder, &options.ffmpeg, path, stream) {
            Ok(decoded) => compare(&decoded, stream),
            Err(e) => Err(e),
        };
        match verdict {
            Ok(()) => write!(line, " {} ok", decoder.name()),
            Err(e) => {
                failures += 1;
                write!(line, " {} FAILED ({e})", decoder.name())
            }
        }
        .map_err(|e| e.to_string())?;
    }
    println!("{line}");
    Ok(failures)
}

/// Reads one raw I420 frame of `width` by `height`, of `S`'s samples; `None` at the end of the
/// input.
#[cfg(windows)]
fn read_frame<S: Sample>(
    input: &mut impl std::io::Read,
    width: usize,
    height: usize,
) -> Result<Option<Picture<S>>, String> {
    let mut picture = Picture::new(width, height, S::default());
    for p in 0..3 {
        let (w, h) = picture.plane_size(p);
        let mut line = vec![0; w * size_of::<S>()];
        for row in 0..h {
            if let Err(e) = input.read_exact(&mut line) {
                if p == 0 && row == 0 && e.kind() == std::io::ErrorKind::UnexpectedEof {
                    return Ok(None);
                }
                return Err(format!("reading a frame: {e}"));
            }
            let start = row * picture.strides[p];
            picture.planes[p][start..start + w].copy_from_slice(&S::read(&line));
        }
    }
    picture.extend_edges();
    Ok(Some(picture))
}

/// The first `limit` raw frames of `input`, of `settings`' size.
#[cfg(windows)]
fn raw_frames<S: Sample>(
    input: &mut impl std::io::Read,
    settings: &gpu::EncodeSettings,
    limit: usize,
) -> impl Iterator<Item = Result<Picture<S>, String>> {
    let (width, height) = (settings.width, settings.height);
    std::iter::from_fn(move || read_frame(input, width, height).transpose()).take(limit)
}

/// What the rate options set (see the usage).
#[cfg(windows)]
#[derive(Debug, Clone, Copy)]
struct RateArgs {
    q: u8,
    bitrate: Option<u32>,
    fps: u32,
    vbv: Option<Vbv>,
    min_q: Option<u8>,
    max_q: u8,
    screen: bool,
    max_frame: Option<u32>,
    max_frame_bytes: Option<u64>,
}

#[cfg(windows)]
impl Default for RateArgs {
    fn default() -> Self {
        Self {
            q: 100,
            bitrate: None,
            fps: 60,
            vbv: None,
            min_q: None,
            max_q: 255,
            screen: false,
            max_frame: None,
            max_frame_bytes: None,
        }
    }
}

#[cfg(windows)]
impl RateArgs {
    /// Takes `flag`, and its value from `value`, if it is a rate option; false if it is not.
    fn take(
        &mut self,
        flag: &str,
        value: &mut dyn FnMut() -> Result<String, String>,
    ) -> Result<bool, String> {
        fn number<T: std::str::FromStr>(flag: &str, text: &str, what: &str) -> Result<T, String> {
            text.parse()
                .map_err(|_| format!("{flag} needs {what}, not {text}\n\n{USAGE}"))
        }
        match flag {
            "--q" => self.q = number(flag, &value()?, "1 to 255")?,
            "--bitrate" => {
                let text = value()?;
                let (digits, scale) = match text.strip_suffix(['k', 'K']) {
                    Some(digits) => (digits, 1_000),
                    None => match text.strip_suffix('M') {
                        Some(digits) => (digits, 1_000_000),
                        None => (text.as_str(), 1),
                    },
                };
                let rate: u64 = number(flag, digits, "bits per second")?;
                self.bitrate = Some(
                    u32::try_from(rate * scale)
                        .map_err(|_| format!("--bitrate {text} is too high"))?,
                );
            }
            "--fps" => self.fps = number(flag, &value()?, "a frame rate")?,
            "--vbv" => {
                let size = number(flag, &value()?, "a count of frames")?;
                self.vbv = Some(Vbv::Frames {
                    size,
                    initial: size,
                });
            }
            "--vbv-ms" => {
                let size = number(flag, &value()?, "milliseconds")?;
                self.vbv = Some(Vbv::Millis {
                    size,
                    initial: size,
                });
            }
            "--max-frame" => self.max_frame = Some(number(flag, &value()?, "a percentage")?),
            "--max-frame-bytes" => {
                self.max_frame_bytes = Some(number(flag, &value()?, "a count of bytes")?);
            }
            "--min-q" => self.min_q = Some(number(flag, &value()?, "1 to 255")?),
            "--max-q" => self.max_q = number(flag, &value()?, "1 to 255")?,
            "--content" => {
                self.screen = match value()?.as_str() {
                    "screen" => true,
                    "default" => false,
                    other => return Err(format!("--content is default or screen, not {other}")),
                };
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// The rate control of frames of `profile` in `color`.
    fn rate(&self, profile: Profile, color: Color) -> Rate {
        let mut rate = match self.bitrate {
            Some(bitrate) => Rate::cbr(bitrate, (self.fps, 1)),
            None => Rate::constant_q(self.q),
        };
        rate.frame_rate = (self.fps, 1);
        let min_q = match (profile, color) {
            (_, Color::Bt2020Pq) => DEFAULT_MIN_Q_HDR,
            (Profile::Zero, _) => DEFAULT_MIN_Q,
            (Profile::Two, _) => DEFAULT_MIN_Q_10,
        };
        rate.q_range = (self.min_q.unwrap_or(min_q.min(self.max_q)), self.max_q);
        if let Some(vbv) = self.vbv {
            rate.vbv = vbv;
        }
        if let Some(percent) = self.max_frame {
            rate.max_frame_percent = percent;
        }
        if let Some(bytes) = self.max_frame_bytes {
            rate.max_frame_bytes = bytes;
        }
        rate
    }

    fn content(&self) -> Content {
        if self.screen {
            Content::Screen
        } else {
            Content::Default
        }
    }

    /// The rate control, for the summary line.
    fn describe(&self) -> String {
        match self.bitrate {
            Some(bitrate) => format!("{:.2} Mbps", f64::from(bitrate) / 1e6),
            None => format!("q {}", self.q),
        }
    }

    /// The VBV's size in bits, at a bitrate.
    fn vbv_bits(&self) -> Option<u64> {
        let bitrate = u64::from(self.bitrate?);
        match self.vbv.unwrap_or(Vbv::ONE_FRAME) {
            Vbv::Millis { size, .. } => Some(u64::from(size) * bitrate / 1000),
            Vbv::Frames { size, .. } => {
                Some(u64::from(size) * bitrate / u64::from(self.fps.max(1)))
            }
            _ => None,
        }
    }

    /// Prints the stream's bitrate over `seconds`, its largest frame against the VBV, the frames
    /// replaced, and its quantizers.
    fn summarize(&self, sizes: &[usize], qs: &[u8], replaced: usize, seconds: f64) {
        if sizes.is_empty() {
            return;
        }
        let bits: usize = sizes.iter().map(|size| 8 * size).sum();
        let rate = bits as f64 / seconds.max(1e-9) / 1e6;
        match self.bitrate {
            Some(bitrate) => println!(
                "bitrate: {rate:.3} Mbps for {:.3} Mbps",
                f64::from(bitrate) / 1e6
            ),
            None => println!("bitrate: {rate:.3} Mbps"),
        }
        let largest = sizes.iter().max().copied().unwrap_or(0);
        if let Some(vbv) = self.vbv_bits() {
            let over = sizes.iter().filter(|&&size| 8 * size as u64 > vbv).count();
            println!(
                "frames: the largest {largest} bytes, {:.0}% of the VBV's {} bytes; {over} over it",
                800.0 * largest as f64 / vbv.max(1) as f64,
                vbv / 8
            );
        } else {
            println!("frames: the largest {largest} bytes");
        }
        println!("replaced: {replaced}");
        let mean = qs.iter().map(|&q| f64::from(q)).sum::<f64>() / qs.len().max(1) as f64;
        println!(
            "q: {} to {}, mean {mean:.1}",
            qs.iter().min().copied().unwrap_or(0),
            qs.iter().max().copied().unwrap_or(0)
        );
    }
}

/// `vp9e-cli encode`; returns whether it succeeded.
#[cfg(windows)]
fn encode(args: &[String]) -> Result<bool, String> {
    let (mut runtime, mut limit, mut check, mut priority) = (None, usize::MAX, false, None);
    let mut rate = RateArgs::default();
    let (mut profile, mut color) = (Profile::Zero, Color::Bt709);
    let mut size: Option<(usize, usize)> = None;
    let mut paths = Vec::new();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || {
            args.next()
                .cloned()
                .ok_or(format!("{arg} needs a value\n\n{USAGE}"))
        };
        if rate.take(arg, &mut value)? {
            continue;
        }
        match arg.as_str() {
            "--gpu" => runtime = Some(value()?),
            "--size" => {
                let text = value()?;
                let parsed = text
                    .split_once('x')
                    .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)));
                size = Some(parsed.ok_or(format!("--size needs WxH, not {text}"))?);
            }
            "--frames" => {
                limit = value()?
                    .parse()
                    .map_err(|_| format!("--frames needs a count\n\n{USAGE}"))?;
            }
            "--bit-depth" => profile = profile_of(&value()?)?,
            "--hdr" => (profile, color) = (Profile::Two, Color::Bt2020Pq),
            "--check" => check = true,
            "--gpu-priority" => priority = Some(value()?),
            flag if flag.starts_with("--") => {
                return Err(format!("unknown option {flag}\n\n{USAGE}"));
            }
            path => paths.push(PathBuf::from(path)),
        }
    }
    let (Some(runtime), Some((width, height)), [input, output]) = (runtime, size, &paths[..])
    else {
        return Err(USAGE.to_owned());
    };
    if let Some(class) = &priority {
        gpu_priority(class)?;
    }
    let file = std::fs::File::open(input).map_err(|e| format!("{}: {e}", input.display()))?;
    let mut reader = std::io::BufReader::new(file);
    let settings = gpu::EncodeSettings {
        width,
        height,
        rate: rate.rate(profile, color),
        color,
        content: rate.content(),
        check,
    };
    let (encoded, name, codec) = match profile {
        Profile::Zero => gpu::encode::<u8>(
            &runtime,
            &settings,
            &mut raw_frames(&mut reader, &settings, limit),
        ),
        Profile::Two => gpu::encode::<u16>(
            &runtime,
            &settings,
            &mut raw_frames(&mut reader, &settings, limit),
        ),
    }?;
    let frames: Vec<Vec<u8>> = encoded.iter().map(|e| e.bytes.clone()).collect();
    write_ivf(output, &frames, width, height, rate.fps)?;
    write_md5(&output.with_extension("md5"), encoded.iter().map(|e| e.md5))?;
    let bytes: usize = frames.iter().map(Vec::len).sum();
    println!(
        "{} frames coded on {name} at {}: {bytes} bytes{}",
        frames.len(),
        rate.describe(),
        if check {
            ", each as the CPU reference codes it"
        } else {
            ""
        }
    );
    println!("codec string: {codec}");
    let sizes: Vec<usize> = frames.iter().map(Vec::len).collect();
    let qs: Vec<u8> = encoded.iter().map(|e| e.q).collect();
    let replaced = encoded.iter().filter(|e| e.replaced).count();
    rate.summarize(
        &sizes,
        &qs,
        replaced,
        sizes.len() as f64 / f64::from(rate.fps.max(1)),
    );
    Ok(true)
}

/// `--gpu-priority`: asks Windows to schedule this process's GPU work at `class`, before any
/// device is opened, and says which class the process got.
#[cfg(windows)]
fn gpu_priority(class: &str) -> Result<(), String> {
    use vp9e::priority::{GpuPriority, set_process_gpu_priority};
    let wanted = match class {
        "realtime" => GpuPriority::Realtime,
        "high" => GpuPriority::High,
        "normal" => GpuPriority::Normal,
        other => {
            return Err(format!(
                "--gpu-priority takes realtime, high or normal, not {other}"
            ));
        }
    };
    let got = set_process_gpu_priority(wanted).map_err(|e| e.to_string())?;
    let got = format!("{got:?}").to_lowercase();
    if got == class {
        println!("GPU scheduling class: {got}");
    } else {
        println!("GPU scheduling class: {got} ({class} refused)");
    }
    Ok(())
}

#[cfg(not(windows))]
fn encode(_: &[String]) -> Result<bool, String> {
    Err("encode needs Windows".to_owned())
}

#[cfg(windows)]
fn capture(args: &[String]) -> Result<bool, String> {
    let (mut output, mut runtime, mut frames, mut serve) = (None, None, 600usize, None);
    let mut priority = None;
    let (mut profile, mut color) = (Profile::Zero, Color::Bt709);
    let mut rate = RateArgs::default();
    let mut paths = Vec::new();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || {
            args.next().cloned().ok_or(format!(
                "{arg} needs a value

{USAGE}"
            ))
        };
        if rate.take(arg, &mut value)? {
            continue;
        }
        match arg.as_str() {
            "--output" => output = Some(value()?),
            "--hdr" => (profile, color) = (Profile::Two, Color::Bt2020Pq),
            "--gpu" => runtime = Some(value()?),
            "--gpu-priority" => priority = Some(value()?),
            "--frames" => {
                frames = value()?.parse().map_err(|_| {
                    format!(
                        "--frames needs a count

{USAGE}"
                    )
                })?;
            }
            "--serve" => {
                serve = Some(value()?.parse().map_err(|_| {
                    format!(
                        "--serve needs a port

{USAGE}"
                    )
                })?);
            }
            flag if flag.starts_with("--") => {
                return Err(format!(
                    "unknown option {flag}

{USAGE}"
                ));
            }
            path => paths.push(PathBuf::from(path)),
        }
    }
    let (Some(output), Some(runtime), [path]) = (output, runtime, &paths[..]) else {
        return Err(USAGE.to_owned());
    };
    if color == Color::Bt2020Pq && serve.is_some() {
        return Err("--serve serves 8-bit streams, not --hdr's".to_owned());
    }
    let runtime = match runtime.as_str() {
        "cuda" => vp9e::runtime::Runtime::Cuda,
        "vulkan" => vp9e::runtime::Runtime::Vulkan,
        other => return Err(format!("capture codes on cuda or vulkan, not {other}")),
    };
    if let Some(class) = &priority {
        gpu_priority(class)?;
    }
    let settings = capture::CaptureSettings {
        output,
        runtime,
        rate: rate.rate(profile, color),
        profile,
        color,
        content: rate.content(),
        frames,
        serve,
    };
    let captured = capture::capture(&settings)?;
    let coded: Vec<Vec<u8>> = captured.frames.iter().map(|f| f.bytes.clone()).collect();
    write_ivf(path, &coded, captured.width, captured.height, 60)?;
    let bytes: usize = coded.iter().map(Vec::len).sum();
    let skipped: u32 = captured.frames.iter().map(|f| f.skipped).sum();
    let resent = captured.frames.iter().filter(|f| f.resent).count();
    println!(
        "{} frames of {}x{} captured and coded on {} at {} in {:.1} s ({:.1} a second): \
         {bytes} bytes; {skipped} desktop frames skipped; {resent} coded again while \
         refinement was pending",
        coded.len(),
        captured.width,
        captured.height,
        captured.device,
        rate.describe(),
        captured.seconds,
        coded.len() as f64 / captured.seconds.max(1e-9),
    );
    let ms = |mut values: Vec<u64>| -> String {
        if values.is_empty() {
            return "none".to_owned();
        }
        values.sort_unstable();
        let at = |q: usize| values[(values.len() - 1) * q / 100] as f64 / 1e6;
        format!(
            "p50 {:.2} ms, p95 {:.2} ms, p99 {:.2} ms",
            at(50),
            at(95),
            at(99)
        )
    };
    println!(
        "GPU time: {}",
        ms(captured.frames.iter().map(|f| f.gpu_ns).collect())
    );
    println!(
        "acquired to bitstream: {}",
        ms(captured.frames.iter().map(|f| f.acquired_ns).collect())
    );
    println!(
        "presented to bitstream: {} (desktop frames)",
        ms(captured
            .frames
            .iter()
            .filter(|f| !f.resent)
            .map(|f| f.presented_ns)
            .collect())
    );
    let sizes: Vec<usize> = coded.iter().map(Vec::len).collect();
    let qs: Vec<u8> = captured.frames.iter().map(|f| f.q).collect();
    let replaced = captured.frames.iter().filter(|f| f.replaced).count();
    rate.summarize(&sizes, &qs, replaced, captured.seconds);
    if let Some(live) = captured.live {
        live.finish(&coded.iter().map(Vec::as_slice).collect::<Vec<_>>());
    }
    Ok(true)
}

#[cfg(not(windows))]
fn capture(_: &[String]) -> Result<bool, String> {
    Err("capture needs Windows".to_owned())
}

fn ffmpeg_works(ffmpeg: &Path) -> bool {
    Command::new(ffmpeg)
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn write_ivf(
    path: &Path,
    frames: &[Vec<u8>],
    width: usize,
    height: usize,
    rate: u32,
) -> Result<(), String> {
    let dimension = |v: usize| u16::try_from(v).map_err(|_| format!("{v} does not fit IVF"));
    let count = u32::try_from(frames.len()).map_err(|e| e.to_string())?;
    let mut bytes =
        ivf::file_header(dimension(width)?, dimension(height)?, rate, 1, count).to_vec();
    for (pts, frame) in (0u64..).zip(frames) {
        let size = u32::try_from(frame.len()).map_err(|e| e.to_string())?;
        bytes.extend(ivf::frame_header(size, pts));
        bytes.extend(frame);
    }
    std::fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))
}

/// One line a frame: the MD5 of its reconstruction's visible samples, as `vp9e-play` checks.
fn write_md5(path: &Path, md5s: impl Iterator<Item = [u8; 16]>) -> Result<(), String> {
    let lines: String = md5s.map(|md5| hex(&md5) + "\n").collect();
    std::fs::write(path, lines).map_err(|e| format!("{}: {e}", path.display()))
}

/// Each decoded frame's visible Y, U and V samples, one after the other.
fn run(
    decoder: Decoder,
    ffmpeg: &Path,
    path: &Path,
    stream: &OracleStream,
) -> Result<Vec<Vec<u8>>, String> {
    match decoder {
        Decoder::Rusty => {
            let mut d = rusty_vp9::Vp9Decoder::new();
            stream
                .frames
                .iter()
                .map(|data| {
                    d.push(data, None).map_err(|e| e.to_string())?;
                    let frame = d.next_frame().map_err(|e| e.to_string())?;
                    let (w, h) = (frame.width as usize, frame.height as usize);
                    let chroma = (w.div_ceil(2), h.div_ceil(2));
                    // Above 8 bits rusty_vp9 gives each sample as a little-endian 16-bit word.
                    let bytes = if frame.bit_depth > 8 { 2 } else { 1 };
                    let mut samples = Vec::new();
                    for (p, (pw, ph)) in [(w, h), chroma, chroma].into_iter().enumerate() {
                        let (plane, stride) = (&frame.planes[p], frame.strides[p]);
                        for row in 0..ph {
                            samples.extend(&plane[row * stride..row * stride + pw * bytes]);
                        }
                    }
                    Ok(samples)
                })
                .collect()
        }
        Decoder::FfmpegVp9 | Decoder::Libvpx => {
            let codec = if decoder == Decoder::Libvpx {
                "libvpx-vp9"
            } else {
                "vp9"
            };
            // The stream's own format: FFmpeg would convert to any other without a word.
            let format = match stream.bit_depth {
                10 => "yuv420p10le",
                _ => "yuv420p",
            };
            let output = Command::new(ffmpeg)
                .args(["-v", "error", "-c:v", codec, "-i"])
                .arg(path)
                .args(["-f", "rawvideo", "-pix_fmt", format, "-"])
                .output()
                .map_err(|e| e.to_string())?;
            if !output.status.success() {
                let message = String::from_utf8_lossy(&output.stderr);
                return Err(message.lines().next().unwrap_or("failed").to_owned());
            }
            let size: usize = stream.planes[0].iter().map(Vec::len).sum();
            if output.stdout.len() != size * stream.frames.len() {
                return Err(format!(
                    "{} bytes of output for {} frames",
                    output.stdout.len(),
                    stream.frames.len()
                ));
            }
            Ok(output.stdout.chunks(size).map(<[u8]>::to_vec).collect())
        }
    }
}

/// Where the first decoded frame differs from what the reference reconstructed.
fn compare(decoded: &[Vec<u8>], stream: &OracleStream) -> Result<(), String> {
    if decoded.len() != stream.planes.len() {
        return Err(format!(
            "{} frames for {}",
            decoded.len(),
            stream.planes.len()
        ));
    }
    let bytes = if stream.bit_depth > 8 { 2 } else { 1 };
    for (f, (samples, planes)) in decoded.iter().zip(&stream.planes).enumerate() {
        let mut offset = 0;
        for (p, expected) in planes.iter().enumerate() {
            let got = samples
                .get(offset..offset + expected.len())
                .unwrap_or_default();
            if let Some(i) = expected.iter().zip(got).position(|(a, b)| a != b) {
                let w = stream.width.div_ceil(if p == 0 { 1 } else { 2 });
                let i = i / bytes;
                return Err(format!("frame {f} plane {p} at ({}, {})", i % w, i / w));
            }
            if got.len() != expected.len() {
                return Err(format!("frame {f} plane {p} is short"));
            }
            offset += expected.len();
        }
    }
    Ok(())
}
