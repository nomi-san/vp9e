//! `vp9e-play`, the decoder the encoder is checked with: it decodes VP9 streams with the
//! machine's own FFmpeg, on a GPU's hardware decoder or in software, and checks each picture's
//! checksum against the one the encoder's tools wrote beside the stream. Or it plays a live
//! stream in a window and measures each picture's latency.

#[cfg(windows)]
mod lavc;
#[cfg(windows)]
mod live;
#[cfg(windows)]
mod present;

use std::process::ExitCode;

#[cfg(not(windows))]
fn main() -> ExitCode {
    eprintln!("vp9e-play loads FFmpeg's Windows DLLs, so it runs on Windows only");
    ExitCode::from(2)
}

#[cfg(windows)]
fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match play::run(&args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::from(2)
        }
    }
}

#[cfg(windows)]
mod play {
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    use vp9e_core::ivf;
    use vp9e_ref::md5::hex;

    use crate::lavc::{Decoder, HWACCELS, Hwaccel, Lavc, Refusal};

    const USAGE: &str = "\
usage: vp9e-play [options] FILE.ivf...
       vp9e-play [options] --live ADDRESS [--window X,Y,W,H]

Decodes VP9 IVF files with the machine's FFmpeg, on a GPU's hardware decoder or in software. Each
picture's checksum, the MD5 of its visible Y, U and V samples, is checked against FILE.md5 beside
the stream where there is one, one line a frame, as `vp9e-cli oracle --keep` writes them;
otherwise the checksums are printed.

--live plays the stream `vp9e-cli capture --serve` serves at ADDRESS, such as 127.0.0.1:8760, in a
window as it arrives. The device's video processor converts and scales each picture into a
Direct3D 11 swap chain: a d3d11va picture where the decoder left it, any other copied to the
device first. When the stream ends it prints the latency of each stage, p50, p95 and p99: from
the desktop's present to the bitstream, its arrival, the decoded picture, and `Present`
returning. --window opens a borderless window over that rectangle of the desktop instead of a
normal one.

options:
  --hwaccel NAME  none (default), d3d11va, cuda, vulkan or qsv (Intel's decoder, which picks
                  the Intel GPU itself)
  --device N      the GPU: a DXGI adapter index for d3d11va, a CUDA ordinal for cuda, a Vulkan
                  device index for vulkan (default: FFmpeg's choice)
  --ffmpeg DIR    the directory of FFmpeg's DLLs, FFmpeg 4 to 9 (default: $VP9E_FFMPEG_DIR, then
                  the first directory on PATH that holds them)";

    #[derive(Debug)]
    struct Options {
        hwaccel: Option<Hwaccel>,
        device: Option<String>,
        ffmpeg: Option<PathBuf>,
        files: Vec<PathBuf>,
        live: Option<String>,
        window: Option<[i32; 4]>,
    }

    impl Options {
        fn parse(args: &[String]) -> Result<Self, String> {
            let mut options = Self {
                hwaccel: None,
                device: None,
                ffmpeg: None,
                files: Vec::new(),
                live: None,
                window: None,
            };
            let mut args = args.iter();
            while let Some(arg) = args.next() {
                let mut value = || args.next().ok_or(format!("{arg} needs a value\n\n{USAGE}"));
                match arg.as_str() {
                    "--hwaccel" => {
                        let name = value()?;
                        options.hwaccel = match name.as_str() {
                            "none" => None,
                            _ => Some(
                                *HWACCELS
                                    .iter()
                                    .find(|h| h.name == name)
                                    .ok_or(format!("unknown hwaccel {name}\n\n{USAGE}"))?,
                            ),
                        };
                    }
                    "--device" => options.device = Some(value()?.clone()),
                    "--ffmpeg" => options.ffmpeg = Some(value()?.into()),
                    "--live" => options.live = Some(value()?.clone()),
                    "--window" => {
                        let rect: Vec<i32> = value()?
                            .split(',')
                            .map(str::parse)
                            .collect::<Result<_, _>>()
                            .map_err(|_| format!("--window takes X,Y,W,H\n\n{USAGE}"))?;
                        options.window = Some(
                            rect.try_into()
                                .map_err(|_| format!("--window takes X,Y,W,H\n\n{USAGE}"))?,
                        );
                    }
                    _ if arg.starts_with("--") => {
                        return Err(format!("unknown option {arg}\n\n{USAGE}"));
                    }
                    _ => options.files.push(arg.into()),
                }
            }
            if options.files.is_empty() == options.live.is_none() {
                return Err(USAGE.to_owned());
            }
            Ok(options)
        }
    }

    /// FFmpeg from the directory named, or from the first directory on PATH that holds it.
    pub(crate) fn load(named: Option<&Path>) -> Result<Lavc, String> {
        let named = named
            .map(Path::to_path_buf)
            .or_else(|| std::env::var_os("VP9E_FFMPEG_DIR").map(PathBuf::from));
        if let Some(dir) = named {
            return Lavc::open(&dir).map_err(|e| format!("FFmpeg in {}: {e}", dir.display()));
        }
        let path = std::env::var_os("PATH").unwrap_or_default();
        let mut refused = None;
        for dir in std::env::split_paths(&path) {
            match Lavc::open(&dir) {
                Ok(lavc) => return Ok(lavc),
                Err(Refusal::Absent) => {}
                Err(e) => {
                    refused.get_or_insert(format!("FFmpeg in {}: {e}", dir.display()));
                }
            }
        }
        Err(refused.unwrap_or_else(|| {
            "no FFmpeg 4 to 9 DLLs on PATH: name their directory with --ffmpeg".to_owned()
        }))
    }

    /// What a stream came to.
    #[derive(Debug)]
    enum Verdict {
        /// Every picture matched its checksum.
        Matched(usize),
        Mismatch(String),
        /// There were no checksums to match.
        Printed(Vec<[u8; 16]>),
    }

    pub(crate) fn run(args: &[String]) -> Result<bool, String> {
        let options = Options::parse(args)?;
        let lavc = load(options.ffmpeg.as_deref())?;
        let (major, minor, micro) = lavc.version;
        println!(
            "FFmpeg {} (libavcodec {major}.{minor}.{micro}, {}) from {}",
            lavc.major,
            lavc.licence,
            lavc.dir.display()
        );
        match (options.hwaccel, &options.device) {
            (Some(h), Some(device)) => println!("decoding with {} on device {device}", h.name),
            (Some(h), None) => println!("decoding with {}", h.name),
            (None, _) => println!("decoding in software"),
        }
        if let Some(address) = &options.live {
            return crate::live::run(
                &lavc,
                options.hwaccel,
                options.device.as_deref(),
                options.window,
                address,
            );
        }
        let mut latencies = Vec::new();
        let (mut matched, mut mismatched, mut failed) = (0, 0, 0);
        for file in &options.files {
            let name = file.file_name().map_or_else(
                || file.display().to_string(),
                |n| n.to_string_lossy().into_owned(),
            );
            match check(&lavc, &options, file, &mut latencies) {
                Ok(Verdict::Matched(frames)) => {
                    matched += 1;
                    println!("{name}: {frames} frames match");
                }
                Ok(Verdict::Mismatch(what)) => {
                    mismatched += 1;
                    println!("{name}: MISMATCH {what}");
                }
                Ok(Verdict::Printed(sums)) => {
                    println!("{name}:");
                    for sum in sums {
                        println!("{}", hex(&sum));
                    }
                }
                Err(e) => {
                    failed += 1;
                    println!("{name}: FAILED {e}");
                }
            }
        }
        latencies.sort_unstable();
        let at = |percent: usize| {
            latencies
                .get((latencies.len().saturating_sub(1)) * percent / 100)
                .map_or(0.0, |d| d.as_secs_f64() * 1e3)
        };
        println!(
            "{} files: {matched} match, {mismatched} mismatch, {failed} failed; frame in to \
             picture in memory p50 {:.2} ms, p95 {:.2} ms, p99 {:.2} ms",
            options.files.len(),
            at(50),
            at(95),
            at(99)
        );
        Ok(mismatched == 0 && failed == 0)
    }

    /// Decodes one stream and checks its pictures against the checksums beside it.
    fn check(
        lavc: &Lavc,
        options: &Options,
        path: &Path,
        latencies: &mut Vec<Duration>,
    ) -> Result<Verdict, String> {
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        let (header, frames) = ivf::read(&bytes).map_err(|e| format!("{e:?}"))?;
        if header.fourcc != *b"VP90" {
            return Err("not a VP9 stream".to_owned());
        }
        let mut decoder = Decoder::new(lavc, options.hwaccel, options.device.as_deref())?;
        let mut sums = Vec::new();
        for frame in frames {
            let frame = frame.map_err(|e| format!("{e:?}"))?;
            for picture in decoder.decode(Some(frame.data))? {
                latencies.push(picture.latency);
                sums.push(picture.md5);
            }
        }
        sums.extend(decoder.decode(None)?.iter().map(|p| p.md5));

        let expected = match std::fs::read_to_string(path.with_extension("md5")) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Verdict::Printed(sums));
            }
            Err(e) => return Err(e.to_string()),
        };
        let expected: Vec<&str> = expected
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        if expected.len() != sums.len() {
            return Ok(Verdict::Mismatch(format!(
                "{} pictures for {} checksums",
                sums.len(),
                expected.len()
            )));
        }
        for (i, (sum, want)) in sums.iter().zip(expected).enumerate() {
            if hex(sum) != want {
                return Ok(Verdict::Mismatch(format!(
                    "frame {i}: {} for {want}",
                    hex(sum)
                )));
            }
        }
        Ok(Verdict::Matched(sums.len()))
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::lavc::HWACCELS;
        use vp9e_core::compressed::TxMode;
        use vp9e_core::header::TileLayout;
        use vp9e_ref::sample::Sample;
        use vp9e_ref::streams::{StreamConfig, TestStream, test_stream};

        /// Decodes a test stream of `S`'s bit depth and compares each picture with the reference
        /// reconstruction.
        fn decodes_to_the_reference<S: Sample>(hwaccel: Option<Hwaccel>) {
            let lavc = load(None).unwrap();
            // At least 128 pixels each way, the least NVIDIA's decoder takes.
            let stream: TestStream<S> = test_stream(&StreamConfig {
                width: 200,
                height: 136,
                base_q_idx: 60,
                tx_mode: TxMode::Allow32x32,
                tiles: TileLayout {
                    log2_cols: 0,
                    log2_rows: 1,
                },
                inter_frames: 3,
                seed: 0x706c_6179,
            })
            .unwrap();
            let mut decoder = Decoder::new(&lavc, hwaccel, None).unwrap();
            let mut sums = Vec::new();
            for frame in &stream.frames {
                sums.extend(decoder.decode(Some(frame)).unwrap().iter().map(|p| p.md5));
            }
            sums.extend(decoder.decode(None).unwrap().iter().map(|p| p.md5));
            let expected: Vec<_> = stream.pictures.iter().map(|p| p.md5()).collect();
            assert_eq!(sums, expected);
        }

        #[test]
        #[ignore = "needs FFmpeg's DLLs"]
        fn software_decoding_gives_the_reference() {
            decodes_to_the_reference::<u8>(None);
            decodes_to_the_reference::<u16>(None);
        }

        #[test]
        #[ignore = "needs FFmpeg's DLLs and a D3D11 GPU"]
        fn d3d11va_decoding_gives_the_reference() {
            let d3d11va = HWACCELS.iter().find(|h| h.name == "d3d11va").copied();
            decodes_to_the_reference::<u8>(d3d11va);
            decodes_to_the_reference::<u16>(d3d11va);
        }
    }
}
