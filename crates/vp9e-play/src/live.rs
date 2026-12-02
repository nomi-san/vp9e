//! `--live`: the stream `vp9e-cli capture --serve` serves, decoded as it arrives and shown in a
//! window. Each frame carries the desktop's present of it and the time its bytes were ready, in
//! microseconds of the performance counter, which this process reads too: each picture's
//! latency is measured stage by stage up to `Present` returning, with no clock to map.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread;
use std::time::Duration;

use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};

use crate::lavc::{Decoder, Hwaccel, Lavc, Picture};
use crate::present::{Presenter, Window};

/// A frame message's header: index, flags (bit 0, a key frame), present and ready times.
const HEADER: usize = 24;
/// The largest message taken, far over the largest frame the encoder writes.
const MAX_MESSAGE: usize = 64 << 20;

/// A stage of a picture's latency: its name, and its length from the picture's times.
type Stage = (&'static str, fn(&Times) -> i64);

/// One picture's times, in microseconds of the performance counter.
struct Times {
    presented: i64,
    ready: i64,
    arrived: i64,
    decoded: i64,
    shown: i64,
}

/// The performance counter, in microseconds.
fn micros() -> i64 {
    let (mut count, mut frequency) = (0, 0);
    // SAFETY: both are written; neither fails on Windows XP and later.
    unsafe {
        QueryPerformanceCounter(&mut count);
        QueryPerformanceFrequency(&mut frequency);
    }
    i64::try_from(i128::from(count) * 1_000_000 / i128::from(frequency.max(1))).unwrap_or(i64::MAX)
}

/// Opens the stream at `address` and reads it on a thread of its own, which hands over each
/// message with the time it arrived.
fn connect(address: &str) -> Result<Receiver<(Vec<u8>, i64)>, String> {
    let fail = |e: std::io::Error| format!("{address}: {e}");
    let mut stream = TcpStream::connect(address).map_err(fail)?;
    stream.set_nodelay(true).map_err(fail)?;
    // The server takes only a request that names its own address as the host.
    let host = stream.peer_addr().map_err(fail)?;
    write!(
        stream,
        "GET /stream HTTP/1.1\r\nHost: {host}\r\nX-Vp9e-Stream: 1\r\n\r\n"
    )
    .map_err(fail)?;
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line).map_err(fail)?;
    if !line.starts_with("HTTP/1.1 200") {
        return Err(format!("{address}: {}", line.trim_end()));
    }
    while {
        line.clear();
        reader.read_line(&mut line).map_err(fail)? > 0 && !line.trim_end().is_empty()
    } {}
    let (sender, frames) = mpsc::channel();
    thread::spawn(move || {
        loop {
            let mut len = [0u8; 4];
            if reader.read_exact(&mut len).is_err() {
                break;
            }
            let len = u32::from_le_bytes(len) as usize;
            if !(HEADER..=MAX_MESSAGE).contains(&len) {
                break;
            }
            let mut message = vec![0; len];
            if reader.read_exact(&mut message).is_err() {
                break;
            }
            // The receiver gone means the player stopped.
            if sender.send((message, micros())).is_err() {
                break;
            }
        }
    });
    Ok(frames)
}

/// Plays the stream at `address` until it ends or the window is closed.
pub(crate) fn run(
    lavc: &Lavc,
    hwaccel: Option<Hwaccel>,
    device: Option<&str>,
    at: Option<[i32; 4]>,
    address: &str,
) -> Result<bool, String> {
    let frames = connect(address)?;
    println!("playing the stream at {address}");
    let mut decoder = Decoder::new(lavc, hwaccel, device)?;
    let (mut window, mut presenter) = (None::<Window>, None::<Presenter>);
    let mut times = Vec::new();
    let (mut first, mut last, mut keys) = (None, 0, 0);
    loop {
        if window.as_ref().is_some_and(|w| !w.pump()) {
            println!("the window was closed");
            break;
        }
        let (message, arrived) = match frames.recv_timeout(Duration::from_millis(5)) {
            Ok(frame) => frame,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => break,
        };
        let word = |at: usize| -> [u8; 4] { message[at..at + 4].try_into().unwrap_or_default() };
        let long = |at: usize| -> [u8; 8] { message[at..at + 8].try_into().unwrap_or_default() };
        let index = u32::from_le_bytes(word(0));
        let key = u32::from_le_bytes(word(4)) & 1 != 0;
        let (presented, ready) = (i64::from_le_bytes(long(8)), i64::from_le_bytes(long(16)));
        first.get_or_insert(index);
        last = index;
        keys += usize::from(key);
        decoder.decode_live(&message[HEADER..], |picture: Picture<'_>| {
            let decoded = micros();
            if window.is_none() {
                let (width, height) = match picture {
                    Picture::Texture { width, height, .. }
                    | Picture::Nv12 { width, height, .. } => (width, height),
                };
                window = Some(Window::open(at, width, height)?);
            }
            let window = window.as_ref().ok_or("no window")?;
            if presenter.is_none() {
                presenter = Some(Presenter::new(window, &picture)?);
            }
            presenter.as_mut().ok_or("no presenter")?.show(&picture)?;
            times.push(Times {
                presented,
                ready,
                arrived,
                decoded,
                shown: micros(),
            });
            Ok(())
        })?;
    }
    let Some(first) = first else {
        println!("no frame came");
        return Ok(false);
    };
    let frames = last - first + 1;
    println!(
        "frames {first} to {last}: {} shown of {frames}, {keys} key frames",
        times.len()
    );
    let stages: [Stage; 5] = [
        ("present to bitstream", |t| t.ready - t.presented),
        ("bitstream to arrival", |t| t.arrived - t.ready),
        ("arrival to decoded", |t| t.decoded - t.arrived),
        ("decoded to Present", |t| t.shown - t.decoded),
        ("present to Present", |t| t.shown - t.presented),
    ];
    for (stage, of) in stages {
        println!(
            "  {stage:<21} {}",
            percentiles(times.iter().map(of).collect())
        );
    }
    Ok(times.len() == frames as usize)
}

/// p50, p95 and p99 of microsecond values, in milliseconds.
fn percentiles(mut values: Vec<i64>) -> String {
    if values.is_empty() {
        return "none".to_owned();
    }
    values.sort_unstable();
    let at = |q: usize| values[(values.len() - 1) * q / 100] as f64 / 1e3;
    format!(
        "p50 {:.2} ms, p95 {:.2} ms, p99 {:.2} ms",
        at(50),
        at(95),
        at(99)
    )
}
