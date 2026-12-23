//! The live side of `capture --serve`: pages opened with `?live` join the stream. A page first maps
//! its clock to the server's by pings; once it joins, the next frame is coded as a key frame and
//! the page gets every frame from there, each with the desktop's present of it and the time its
//! bytes were ready, in microseconds of the performance counter. The page reports when each frame
//! arrived, came out of its decoder and was drawn, in that clock, with the MD5 of the bytes it
//! received, and each page's latencies are printed at the end, stage by stage. A player
//! (`vp9e-play --live`) joins as it connects and gets the same frames, length-prefixed; it reads
//! the performance counter itself and reports its own latencies.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use vp9e::codec::Codec;
use vp9e_ref::md5::{hex, md5};

use crate::capture::now;
use crate::serve::{Connection, Message, Server, WebSocket, Writer};

/// A frame message's header: index, flags, present and ready times.
const HEADER: usize = 24;

/// One frame as a page reported it, in microseconds of the server's clock.
struct Report {
    index: usize,
    md5: String,
    arrived: Option<i64>,
    decoded: Option<i64>,
    drawn: Option<i64>,
}

#[derive(Default)]
struct State {
    agent: String,
    /// The page asked for the stream.
    joined: bool,
    /// It has had its key frame, and takes every frame from there.
    started: bool,
    /// The index of that key frame.
    first: usize,
    /// It has reported every frame it was sent.
    done: bool,
    closed: bool,
    /// Its pings' shortest round trip in microseconds: its clock is within half of it.
    rtt: Option<i64>,
    reports: Vec<Report>,
    errors: Vec<String>,
}

struct Page {
    writer: Writer,
    /// A player's stream rather than a page's WebSocket.
    player: bool,
    state: Mutex<State>,
}

impl Page {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The server and the pages that connected to it.
pub(crate) struct Live {
    server: Server,
    pages: Vec<Arc<Page>>,
    frequency: i64,
    width: usize,
    height: usize,
    /// The codec string the pages configure their decoders with.
    codec: String,
    /// Each frame's present and ready times, in microseconds.
    stamps: Vec<(i64, i64)>,
}

fn micros(ticks: i64, frequency: i64) -> i64 {
    i64::try_from(i128::from(ticks) * 1_000_000 / i128::from(frequency.max(1))).unwrap_or(i64::MAX)
}

impl Live {
    /// Serves the page on `port` of 127.0.0.1 for a `width` x `height` stream of `codec`;
    /// `frequency` is the performance counter's.
    pub(crate) fn start(
        port: u16,
        frequency: i64,
        width: usize,
        height: usize,
        codec: Codec,
    ) -> Result<Self, String> {
        let server = Server::start(port).map_err(|e| format!("--serve {port}: {e}"))?;
        println!("serving the stream at http://{}/?live", server.address);
        Ok(Self {
            server,
            pages: Vec::new(),
            frequency,
            width,
            height,
            codec: codec.to_string(),
            stamps: Vec::new(),
        })
    }

    /// Takes in the pages that connected since the last frame; whether one has joined and waits
    /// for its key frame.
    pub(crate) fn wants_key(&mut self) -> bool {
        while let Ok(connection) = self.server.sockets.try_recv() {
            match connection {
                Connection::Page(socket) => {
                    let page = Arc::new(Page {
                        writer: socket.writer(),
                        player: false,
                        state: Mutex::default(),
                    });
                    let (listener, frequency) = (Arc::clone(&page), self.frequency);
                    thread::spawn(move || listen(socket, &listener, frequency));
                    self.pages.push(page);
                }
                // A player joins as it connects, and reports nothing.
                Connection::Stream(writer) => self.pages.push(Arc::new(Page {
                    writer,
                    player: true,
                    state: Mutex::new(State {
                        agent: "vp9e-play".to_owned(),
                        joined: true,
                        done: true,
                        ..State::default()
                    }),
                })),
            }
        }
        self.pages.iter().any(|page| {
            let state = page.state();
            state.joined && !state.started && !state.closed
        })
    }

    /// Records the next frame, presented and ready at those values of the performance counter,
    /// and sends it to the pages that have joined, a page's first frame being a key frame.
    pub(crate) fn send(&mut self, bytes: &[u8], key: bool, presented: i64, ready: i64) {
        let index = u32::try_from(self.stamps.len()).unwrap_or(u32::MAX);
        let (presented, ready) = (
            micros(presented, self.frequency),
            micros(ready, self.frequency),
        );
        self.stamps.push((presented, ready));
        let mut message = Vec::with_capacity(HEADER + bytes.len());
        message.extend(index.to_le_bytes());
        message.extend(u32::from(key).to_le_bytes());
        message.extend(presented.to_le_bytes());
        message.extend(ready.to_le_bytes());
        message.extend(bytes);
        let size = format!(
            "{{\"type\":\"live\",\"width\":{},\"height\":{},\"codec\":\"{}\"}}",
            self.width, self.height, self.codec
        );
        for page in &self.pages {
            let first = {
                let mut state = page.state();
                if state.closed || !state.joined || (!state.started && !key) {
                    continue;
                }
                let first = !state.started;
                if first {
                    state.started = true;
                    state.first = self.stamps.len() - 1;
                }
                first
            };
            let sent = if page.player {
                page.writer.send_prefixed(&message)
            } else if first {
                page.writer
                    .send_text(&size)
                    .and_then(|()| page.writer.send_binary(&message))
            } else {
                page.writer.send_binary(&message)
            };
            if sent.is_err() {
                page.state().closed = true;
            }
        }
    }

    /// Ends the stream, waits up to five seconds for the pages' last reports, and prints each
    /// page's latencies. `payloads` are the frames as sent, which the reports' MD5s must match.
    pub(crate) fn finish(self, payloads: &[&[u8]]) {
        for page in &self.pages {
            if page.player {
                let _ = page.writer.close();
            } else if page.state().started {
                let _ = page.writer.send_text("{\"type\":\"end\"}");
            }
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline
            && self.pages.iter().any(|page| {
                let state = page.state();
                state.started && !state.done && !state.closed
            })
        {
            thread::sleep(Duration::from_millis(20));
        }
        let md5s: Vec<String> = payloads.iter().map(|p| hex(&md5(p))).collect();
        let mut any = false;
        for page in &self.pages {
            let state = page.state();
            if !state.started {
                continue;
            }
            any = true;
            if page.player {
                println!(
                    "live: {}, frames {} to {} sent; it reports its latencies itself",
                    state.agent,
                    state.first,
                    self.stamps.len().saturating_sub(1)
                );
            } else {
                self.print(&state, &md5s);
            }
        }
        if !any {
            println!("live: no page joined");
        }
    }

    fn print(&self, state: &State, md5s: &[String]) {
        let first = state.first;
        let mut wrong = Vec::new();
        let (mut coding, mut transit, mut decoding, mut drawing, mut total) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for r in &state.reports {
            let (Some(&(presented, ready)), Some(md5)) =
                (self.stamps.get(r.index), md5s.get(r.index))
            else {
                wrong.push(r.index);
                continue;
            };
            if *md5 != r.md5 {
                wrong.push(r.index);
            }
            coding.push(ready - presented);
            if let Some(arrived) = r.arrived {
                transit.push(arrived - ready);
                if let Some(decoded) = r.decoded {
                    decoding.push(decoded - arrived);
                }
            }
            if let (Some(decoded), Some(drawn)) = (r.decoded, r.drawn) {
                drawing.push(drawn - decoded);
            }
            if let Some(drawn) = r.drawn {
                total.push(drawn - presented);
            }
        }
        let decoded = state.reports.iter().filter(|r| r.decoded.is_some()).count();
        println!("live: {}", state.agent);
        println!(
            "  frames {first} to {}: {} reported, {}; {decoded} decoded, {} drawn; clock within \
             {:.3} ms",
            self.stamps.len().saturating_sub(1),
            state.reports.len(),
            if wrong.is_empty() {
                "every one as sent".to_owned()
            } else {
                format!(
                    "{} not as sent, the first {:?}",
                    wrong.len(),
                    &wrong[..wrong.len().min(8)]
                )
            },
            total.len(),
            state.rtt.map_or(f64::NAN, |rtt| rtt as f64 / 2e3),
        );
        for (stage, values) in [
            ("present to bitstream", coding),
            ("bitstream to arrival", transit),
            ("arrival to decoded", decoding),
            ("decoded to drawn", drawing),
            ("present to drawn", total),
        ] {
            println!("  {stage:<21} {}", percentiles(values));
        }
        for error in state.errors.iter().take(8) {
            println!("  error {error}");
        }
    }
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

/// Answers a page's pings and keeps what it reports, until it goes.
fn listen(mut socket: WebSocket, page: &Page, frequency: i64) {
    loop {
        let text = match socket.receive() {
            Ok(Message::Text(text)) => text,
            Ok(Message::Binary(_)) => continue,
            Ok(Message::Close) | Err(_) => break,
        };
        let (kind, rest) = text.split_once([' ', '\n']).unwrap_or((&text, ""));
        match kind {
            "ping" => {
                // The page's time goes back as a number, never as the page's text.
                if let Ok(sent) = rest.trim().parse::<f64>()
                    && sent.is_finite()
                {
                    let pong = format!(
                        "{{\"type\":\"pong\",\"page\":{sent},\"server\":{}}}",
                        micros(now(), frequency)
                    );
                    let _ = page.writer.send_text(&pong);
                }
            }
            "hello" => {
                if let Some(agent) = text.lines().find_map(|l| l.strip_prefix("agent ")) {
                    page.state().agent = agent.to_owned();
                }
            }
            "clock" => page.state().rtt = rest.trim().parse().ok(),
            "join" => page.state().joined = true,
            "frame" => {
                if let Some(report) = report(rest) {
                    page.state().reports.push(report);
                }
            }
            "error" => page.state().errors.push(rest.to_owned()),
            "done" => page.state().done = true,
            _ => {}
        }
    }
    page.state().closed = true;
}

/// "INDEX MD5 ARRIVED DECODED DRAWN", "-" for a stage the frame never reached.
fn report(line: &str) -> Option<Report> {
    let mut words = line.split_whitespace();
    let index = words.next()?.parse().ok()?;
    let md5 = words.next()?.to_owned();
    let mut time = || words.next().map(|w| w.parse().ok());
    Some(Report {
        index,
        md5,
        arrived: time()?,
        decoded: time()?,
        drawn: time()?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_read_with_missing_stages() {
        let r = report("12 0123abcd 1000 - 3000").unwrap();
        assert_eq!((r.index, r.md5.as_str()), (12, "0123abcd"));
        assert_eq!(
            (r.arrived, r.decoded, r.drawn),
            (Some(1000), None, Some(3000))
        );
        assert!(report("12 0123abcd 1000 2000").is_none());
        assert!(report("x 0123abcd 1000 2000 3000").is_none());
    }

    #[test]
    fn counter_ticks_become_microseconds() {
        assert_eq!(micros(10_000_000, 10_000_000), 1_000_000);
        assert_eq!(micros(3, 3_000_000), 1);
        // Thirty days of a 10 MHz counter, past what 64 bits hold once multiplied.
        assert_eq!(micros(25_920_000_000_000, 10_000_000), 2_592_000_000_000);
    }
}
