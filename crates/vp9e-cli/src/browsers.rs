//! `browsers`: whether stock Chrome and Firefox decode streams to the reference pictures through
//! WebCodecs, frame by frame. Each browser starts headless with a profile of its own and opens the
//! page with `?check`; the page decodes the streams sent to it and returns each picture's MD5.
//! Chrome hands out YUV, compared with the reference picture's; Firefox hands out RGB, libyuv's
//! BT.709 conversion of the YUV, compared with the same conversion of the reference picture.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use vp9e_core::ivf;
use vp9e_ref::md5::{hex, md5};

use crate::USAGE;
use crate::libyuv::bgr709;
use crate::serve::{Connection, Message, Server, WebSocket};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Browser {
    Chrome,
    Firefox,
}

impl Browser {
    fn name(self) -> &'static str {
        match self {
            Self::Chrome => "chrome",
            Self::Firefox => "firefox",
        }
    }

    fn default_path(self) -> PathBuf {
        PathBuf::from(match (self, cfg!(windows)) {
            (Self::Chrome, true) => r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            (Self::Firefox, true) => r"C:\Program Files\Mozilla Firefox\firefox.exe",
            (Self::Chrome, false) => "google-chrome",
            (Self::Firefox, false) => "firefox",
        })
    }

    /// Starts the browser headless on `url`, with the profile in `profile`.
    fn launch(self, path: &Path, profile: &Path, url: &str) -> std::io::Result<Child> {
        let mut command = Command::new(path);
        match self {
            Self::Chrome => {
                command
                    .arg("--headless")
                    .arg(format!("--user-data-dir={}", profile.display()))
                    .args([
                        "--no-first-run",
                        "--no-default-browser-check",
                        "--disable-extensions",
                        "--disable-background-networking",
                        "--disable-component-update",
                        "--disable-sync",
                    ]);
            }
            Self::Firefox => {
                let prefs = [
                    ("browser.shell.checkDefaultBrowser", "false"),
                    ("browser.aboutwelcome.enabled", "false"),
                    ("datareporting.policy.dataSubmissionEnabled", "false"),
                    ("toolkit.telemetry.reportingpolicy.firstRun", "false"),
                    ("browser.startup.homepage_override.mstone", "\"ignore\""),
                    ("app.update.disabledForTesting", "true"),
                ];
                let user = prefs.iter().fold(String::new(), |mut out, (name, value)| {
                    let _ = writeln!(out, "user_pref(\"{name}\", {value});");
                    out
                });
                std::fs::write(profile.join("user.js"), user)?;
                command
                    .args(["-headless", "-no-remote", "-profile"])
                    .arg(profile);
            }
        }
        command
            .arg(url)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
    }
}

/// A stream and the MD5s of its reference pictures, as I420 and as libyuv's B, G, R.
struct Stream {
    name: String,
    width: usize,
    height: usize,
    bit_depth: u32,
    frames: Vec<Vec<u8>>,
    yuv: Vec<[u8; 16]>,
    rgb: Vec<[u8; 16]>,
}

pub(crate) fn browsers(args: &[String]) -> Result<bool, String> {
    let mut paths = [Browser::Chrome, Browser::Firefox].map(|b| (b, b.default_path()));
    let mut only = None;
    let mut files = Vec::new();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || {
            args.next()
                .cloned()
                .ok_or(format!("{arg} needs a value\n\n{USAGE}"))
        };
        match arg.as_str() {
            "--chrome" => paths[0].1 = PathBuf::from(value()?),
            "--firefox" => paths[1].1 = PathBuf::from(value()?),
            "--only" => {
                only = Some(match value()?.as_str() {
                    "chrome" => Browser::Chrome,
                    "firefox" => Browser::Firefox,
                    other => return Err(format!("--only takes chrome or firefox, not {other}")),
                });
            }
            flag if flag.starts_with("--") => {
                return Err(format!("unknown option {flag}\n\n{USAGE}"));
            }
            path => files.push(PathBuf::from(path)),
        }
    }
    if files.is_empty() {
        return Err(USAGE.to_owned());
    }
    let streams = files
        .iter()
        .map(|path| load(path))
        .collect::<Result<Vec<_>, _>>()?;
    let frames: usize = streams.iter().map(|s| s.frames.len()).sum();
    println!(
        "{} streams, {frames} frames, referenced by rusty_vp9",
        streams.len()
    );
    let server = Server::start(0).map_err(|e| format!("server: {e}"))?;
    let mut ok = true;
    for (browser, path) in paths.iter().filter(|(b, _)| only.is_none_or(|o| o == *b)) {
        ok &= check(*browser, path, &server, &streams)?;
    }
    Ok(ok)
}

/// Reads an IVF file and decodes it with rusty_vp9 for its reference pictures, which must match
/// the `.md5` file beside it when there is one.
fn load(path: &Path) -> Result<Stream, String> {
    let fail = |e: String| format!("{}: {e}", path.display());
    let bytes = std::fs::read(path).map_err(|e| fail(e.to_string()))?;
    let (_, frames) = ivf::read(&bytes).map_err(|e| fail(format!("{e:?}")))?;
    let frames = frames
        .map(|f| f.map(|f| f.data.to_vec()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| fail(format!("{e:?}")))?;
    let listed = std::fs::read_to_string(path.with_extension("md5")).ok();
    let listed: Option<Vec<&str>> = listed.as_deref().map(|s| s.split_whitespace().collect());
    let mut decoder = rusty_vp9::Vp9Decoder::new();
    let (mut width, mut height, mut bit_depth) = (0, 0, 8);
    let (mut yuv, mut rgb) = (Vec::new(), Vec::new());
    for (i, data) in frames.iter().enumerate() {
        decoder
            .push(data, None)
            .map_err(|e| fail(format!("frame {i}: {e}")))?;
        let frame = decoder
            .next_frame()
            .map_err(|e| fail(format!("frame {i}: {e}")))?;
        (width, height, bit_depth) = (frame.width as usize, frame.height as usize, frame.bit_depth);
        let chroma = (width.div_ceil(2), height.div_ceil(2));
        // Above 8 bits rusty_vp9 gives each sample as a little-endian 16-bit word.
        let bytes = if bit_depth > 8 { 2 } else { 1 };
        let mut samples = Vec::new();
        for (p, (pw, ph)) in [(width, height), chroma, chroma].into_iter().enumerate() {
            let (plane, stride) = (&frame.planes[p], frame.strides[p]);
            for row in 0..ph {
                samples.extend(&plane[row * stride..row * stride + pw * bytes]);
            }
        }
        let digest = md5(&samples);
        if let Some(want) = listed.as_ref().and_then(|l| l.get(i))
            && hex(&digest) != *want
        {
            return Err(fail(format!(
                "frame {i}: rusty_vp9 decodes {}, the .md5 file says {want}",
                hex(&digest)
            )));
        }
        yuv.push(digest);
        if bit_depth == 8 {
            rgb.push(md5(&bgr709(&samples, width, height)));
        }
    }
    let name = path.file_stem().map_or_else(
        || path.display().to_string(),
        |s| s.to_string_lossy().into_owned(),
    );
    Ok(Stream {
        name,
        width,
        height,
        bit_depth,
        frames,
        yuv,
        rgb,
    })
}

/// Runs the page in one browser over every stream; whether every frame matched.
fn check(
    browser: Browser,
    path: &Path,
    server: &Server,
    streams: &[Stream],
) -> Result<bool, String> {
    let profile = std::env::temp_dir().join(format!(
        "vp9e-browsers-{}-{}",
        std::process::id(),
        browser.name()
    ));
    let _ = std::fs::remove_dir_all(&profile);
    std::fs::create_dir_all(&profile).map_err(|e| format!("{}: {e}", profile.display()))?;
    let url = format!("http://{}/?check", server.address);
    let mut child = browser
        .launch(path, &profile, &url)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let result = converse(browser, server, streams);
    let _ = child.kill();
    let _ = child.wait();
    // The browser's other processes can hold its profile for a moment after it ends.
    for _ in 0..20 {
        if std::fs::remove_dir_all(&profile).is_ok() || !profile.exists() {
            break;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    result
}

fn converse(browser: Browser, server: &Server, streams: &[Stream]) -> Result<bool, String> {
    let name = browser.name();
    let mut socket = loop {
        match server.sockets.recv_timeout(Duration::from_secs(60)) {
            Ok(Connection::Page(socket)) => break socket,
            // A player has no part in this check.
            Ok(Connection::Stream(_)) => {}
            Err(_) => return Err(format!("{name}: the page did not connect in 60 s")),
        }
    };
    let io = |e: std::io::Error| format!("{name}: {e}");
    socket
        .set_timeout(Some(Duration::from_secs(30)))
        .map_err(io)?;
    let hello = text(&mut socket, "hello").map_err(io)?;
    let agent = field(&hello, "agent").unwrap_or("?");
    let mut matched = 0;
    let mut problems = Vec::new();
    let mut formats: Vec<String> = Vec::new();
    for (index, stream) in streams.iter().enumerate() {
        socket
            .send_text(&format!(
                "{{\"type\":\"stream\",\"index\":{index},\"name\":\"{}\",\"width\":{},\
                 \"height\":{},\"bitDepth\":{},\"frames\":{}}}",
                stream.name.escape_default(),
                stream.width,
                stream.height,
                stream.bit_depth,
                stream.frames.len()
            ))
            .map_err(io)?;
        for frame in &stream.frames {
            socket.send_binary(frame).map_err(io)?;
        }
        let frames = u32::try_from(stream.frames.len()).unwrap_or(u32::MAX);
        let wait = Duration::from_secs(60) + Duration::from_millis(100) * frames;
        socket.set_timeout(Some(wait)).map_err(io)?;
        let result = text(&mut socket, "result").map_err(io)?;
        for format in field(&result, "formats").unwrap_or("").split_whitespace() {
            if !formats.iter().any(|f| f == format) {
                formats.push(format.to_owned());
            }
        }
        for error in result.lines().filter_map(|l| l.strip_prefix("error ")) {
            problems.push(format!("{}: {error}", stream.name));
        }
        let mut seen = vec![false; stream.frames.len()];
        for line in result.lines().filter_map(|l| l.strip_prefix("hash ")) {
            let mut words = line.split_whitespace();
            let (Some(Ok(frame)), Some(kind), Some(got)) = (
                words.next().map(str::parse::<usize>),
                words.next(),
                words.next(),
            ) else {
                problems.push(format!("{}: unreadable line: hash {line}", stream.name));
                continue;
            };
            let want = match kind {
                "i420" => stream.yuv.get(frame),
                "bgr" => stream.rgb.get(frame),
                _ => None,
            };
            match want.map(hex) {
                Some(want) if want == got => {
                    matched += 1;
                    seen[frame] = true;
                }
                Some(want) => {
                    seen[frame] = true;
                    problems.push(format!(
                        "{}: frame {frame} ({kind}) is {got}, the reference {want}",
                        stream.name
                    ));
                }
                None => problems.push(format!("{}: unexpected hash {line}", stream.name)),
            }
        }
        let missing: Vec<usize> = (0..seen.len()).filter(|&i| !seen[i]).collect();
        if !missing.is_empty() {
            problems.push(format!(
                "{}: no picture for {} frames, the first {:?}",
                stream.name,
                missing.len(),
                &missing[..missing.len().min(8)]
            ));
        }
    }
    let _ = socket.send_text("{\"type\":\"done\"}");
    let frames: usize = streams.iter().map(|s| s.frames.len()).sum();
    println!(
        "{name}: {matched} of {frames} frames as the references, decoded as {} ({agent})",
        formats.join(", ")
    );
    for problem in problems.iter().take(20) {
        println!("  {problem}");
    }
    if problems.len() > 20 {
        println!("  and {} more", problems.len() - 20);
    }
    Ok(problems.is_empty() && matched == frames)
}

/// The next text message from the page, which must be of `kind`.
fn text(socket: &mut WebSocket, kind: &str) -> std::io::Result<String> {
    loop {
        match socket.receive()? {
            Message::Text(text) if text.lines().next() == Some(kind) => return Ok(text),
            Message::Text(_) | Message::Binary(_) => {}
            Message::Close => {
                return Err(std::io::Error::other(format!(
                    "the page closed before its {kind}"
                )));
            }
        }
    }
}

/// The value of a "name value" line of a message.
fn field<'a>(message: &'a str, name: &str) -> Option<&'a str> {
    message.lines().find_map(|line| {
        line.strip_prefix(name)
            .and_then(|rest| rest.strip_prefix(' '))
    })
}
