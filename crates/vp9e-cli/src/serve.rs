//! The page's server: HTTP for the page and a WebSocket (RFC 6455) for its streams, on the
//! loopback address only, a thread a connection. A WebSocket is taken only from this server's own
//! page, by its Origin header: browsers let any site's page open a WebSocket to a local port, and
//! the streams may show the desktop. The page is served cross-origin isolated (COOP and COEP),
//! which gives it a fine-grained clock. A player takes the stream from `GET /stream` instead,
//! as length-prefixed frames. Connections send without delay (no Nagle), since a live frame or
//! the answer to a ping held back until the last segment is acknowledged would count as latency.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

const INDEX: &str = include_str!("../../../web/index.html");
const PAGE: &str = include_str!("../../../web/dist/page.js");

/// The largest message a page may send, far over any it does.
const MAX_MESSAGE: u64 = 16 << 20;

/// A server on 127.0.0.1; pages' and players' connections arrive on `sockets`.
pub(crate) struct Server {
    pub address: SocketAddr,
    pub sockets: Receiver<Connection>,
}

/// A connection the server hands over.
pub(crate) enum Connection {
    /// A page's WebSocket.
    Page(WebSocket),
    /// A player's stream, `GET /stream`: frames go out length-prefixed and nothing comes back.
    Stream(
        #[cfg_attr(
            not(windows),
            expect(
                dead_code,
                reason = "the live stream, which captures on Windows, writes it"
            )
        )]
        Writer,
    ),
}

impl Server {
    /// Listens on `port`, or on a free one for 0.
    pub(crate) fn start(port: u16) -> io::Result<Self> {
        let listener = TcpListener::bind(("127.0.0.1", port))?;
        let address = listener.local_addr()?;
        let (sender, sockets) = mpsc::channel();
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let sender = sender.clone();
                thread::spawn(move || {
                    if let Ok(Some(socket)) = serve(stream, address) {
                        // The receiver gone means nobody waits for pages any more.
                        let _ = sender.send(socket);
                    }
                });
            }
        });
        Ok(Self { address, sockets })
    }
}

/// Answers one request: the page or its script, or a connection handed back to the caller.
fn serve(stream: TcpStream, address: SocketAddr) -> io::Result<Option<Connection>> {
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut writer = stream;
    let mut request = String::new();
    reader.read_line(&mut request)?;
    let mut words = request.split_whitespace();
    let (method, target) = (words.next().unwrap_or(""), words.next().unwrap_or(""));
    let mut headers = Vec::new();
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 || line.trim_end().is_empty() {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            headers.push((name.trim().to_ascii_lowercase(), value.trim().to_owned()));
        }
    }
    let header = |name: &str| {
        headers
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    };
    let path = target.split('?').next().unwrap_or("");
    match (method, path) {
        ("GET", "/") => respond(&mut writer, "200 OK", "text/html; charset=utf-8", INDEX),
        ("GET", "/page.js") => respond(&mut writer, "200 OK", "text/javascript", PAGE),
        ("GET", "/ws") => {
            let origin = format!("http://{address}");
            let key = header("sec-websocket-key");
            let upgrade = header("upgrade").is_some_and(|u| u.eq_ignore_ascii_case("websocket"));
            match key {
                Some(key) if upgrade && header("origin") == Some(origin.as_str()) => {
                    write!(
                        writer,
                        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n\
                         Connection: Upgrade\r\nSec-WebSocket-Accept: {}\r\n\r\n",
                        accept_key(key)
                    )?;
                    reader.get_ref().set_read_timeout(None)?;
                    Ok(Some(Connection::Page(WebSocket {
                        reader,
                        writer: Writer(Arc::new(Mutex::new(writer))),
                    })))
                }
                _ => respond(&mut writer, "403 Forbidden", "text/plain", "forbidden\n"),
            }
        }
        // Only for a request that names this server as its host, which one from a page whose
        // site rebinds its name to this address does not, and that carries a header no page of
        // another site sends without asking first, which this server never answers.
        ("GET", "/stream")
            if header("host") == Some(address.to_string().as_str())
                && header("x-vp9e-stream").is_some() =>
        {
            write!(
                writer,
                "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n\
                 Cache-Control: no-store\r\n\r\n"
            )?;
            Ok(Some(Connection::Stream(Writer(Arc::new(Mutex::new(
                writer,
            ))))))
        }
        ("GET", "/stream") => respond(&mut writer, "403 Forbidden", "text/plain", "forbidden\n"),
        _ => respond(&mut writer, "404 Not Found", "text/plain", "not found\n"),
    }
}

fn respond(
    writer: &mut TcpStream,
    status: &str,
    kind: &str,
    body: &str,
) -> io::Result<Option<Connection>> {
    write!(
        writer,
        "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\n\
         Cross-Origin-Opener-Policy: same-origin\r\nCross-Origin-Embedder-Policy: require-corp\r\n\
         Cache-Control: no-store\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    Ok(None)
}

/// A message from the page.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Message {
    Text(String),
    Binary(Vec<u8>),
    Close,
}

/// The server's end of a WebSocket.
pub(crate) struct WebSocket {
    reader: BufReader<TcpStream>,
    writer: Writer,
}

/// A connection's sending side, which threads may share: each message goes out whole.
#[derive(Clone)]
pub(crate) struct Writer(Arc<Mutex<TcpStream>>);

impl Writer {
    pub(crate) fn send_text(&self, text: &str) -> io::Result<()> {
        self.send(1, text.as_bytes())
    }

    pub(crate) fn send_binary(&self, data: &[u8]) -> io::Result<()> {
        self.send(2, data)
    }

    fn send(&self, opcode: u8, payload: &[u8]) -> io::Result<()> {
        let mut stream = self.lock()?;
        stream.write_all(&frame_header(opcode, payload.len()))?;
        stream.write_all(payload)
    }

    /// A message on a player's stream: its length, 32-bit little-endian, then the message.
    #[cfg(windows)]
    pub(crate) fn send_prefixed(&self, message: &[u8]) -> io::Result<()> {
        let len = u32::try_from(message.len()).map_err(|_| invalid("stream: message too large"))?;
        let mut stream = self.lock()?;
        stream.write_all(&len.to_le_bytes())?;
        stream.write_all(message)
    }

    /// Ends a player's stream.
    #[cfg(windows)]
    pub(crate) fn close(&self) -> io::Result<()> {
        self.lock()?.shutdown(std::net::Shutdown::Both)
    }

    fn lock(&self) -> io::Result<std::sync::MutexGuard<'_, TcpStream>> {
        self.0
            .lock()
            .map_err(|_| io::Error::other("connection: a sender panicked"))
    }
}

impl WebSocket {
    pub(crate) fn send_text(&self, text: &str) -> io::Result<()> {
        self.writer.send_text(text)
    }

    pub(crate) fn send_binary(&self, data: &[u8]) -> io::Result<()> {
        self.writer.send_binary(data)
    }

    /// A sending side for other threads: the live stream's, which captures on Windows.
    #[cfg(windows)]
    pub(crate) fn writer(&self) -> Writer {
        self.writer.clone()
    }

    /// How long `receive` waits for the page; `None` waits for ever. Set on the reader's own
    /// handle: on Windows a cloned socket handle keeps a read timeout of its own.
    pub(crate) fn set_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        self.reader.get_ref().set_read_timeout(timeout)
    }

    /// The next message, answering pings and the page's close on the way.
    pub(crate) fn receive(&mut self) -> io::Result<Message> {
        let mut message = Vec::new();
        let mut kind = None;
        loop {
            let (fin, opcode, payload) = read_frame(&mut self.reader)?;
            match opcode {
                0x8 => {
                    let _ = self.writer.send(0x8, payload.get(..2).unwrap_or(&[]));
                    return Ok(Message::Close);
                }
                0x9 => self.writer.send(0xa, &payload)?,
                0xa => {}
                0x0..=0x2 => {
                    if opcode != 0 {
                        kind = Some(opcode);
                    }
                    if (message.len() + payload.len()) as u64 > MAX_MESSAGE {
                        return Err(invalid("websocket: message too large"));
                    }
                    message.extend(payload);
                    if fin {
                        return match kind {
                            Some(1) => String::from_utf8(message)
                                .map(Message::Text)
                                .map_err(|_| invalid("websocket: text not UTF-8")),
                            Some(2) => Ok(Message::Binary(message)),
                            _ => Err(invalid("websocket: continuation without a message")),
                        };
                    }
                }
                _ => return Err(invalid("websocket: unknown opcode")),
            }
        }
    }
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// A final frame's header, unmasked as a server's must be.
fn frame_header(opcode: u8, len: usize) -> Vec<u8> {
    let mut header = vec![0x80 | opcode];
    if let Ok(short) = u8::try_from(len)
        && short < 126
    {
        header.push(short);
    } else if let Ok(medium) = u16::try_from(len) {
        header.push(126);
        header.extend(medium.to_be_bytes());
    } else {
        header.push(127);
        header.extend((len as u64).to_be_bytes());
    }
    header
}

/// One frame: whether it is final, its opcode and its unmasked payload.
fn read_frame(reader: &mut impl Read) -> io::Result<(bool, u8, Vec<u8>)> {
    let mut head = [0u8; 2];
    reader.read_exact(&mut head)?;
    let len = match head[1] & 0x7f {
        126 => {
            let mut bytes = [0u8; 2];
            reader.read_exact(&mut bytes)?;
            u64::from(u16::from_be_bytes(bytes))
        }
        127 => {
            let mut bytes = [0u8; 8];
            reader.read_exact(&mut bytes)?;
            u64::from_be_bytes(bytes)
        }
        n => u64::from(n),
    };
    if len > MAX_MESSAGE {
        return Err(invalid("websocket: frame too large"));
    }
    let mut mask = [0u8; 4];
    if head[1] & 0x80 != 0 {
        reader.read_exact(&mut mask)?;
    }
    let mut payload = vec![0u8; usize::try_from(len).map_err(|_| invalid("websocket: length"))?];
    reader.read_exact(&mut payload)?;
    for (i, byte) in payload.iter_mut().enumerate() {
        *byte ^= mask[i % 4];
    }
    Ok((head[0] & 0x80 != 0, head[0] & 0x0f, payload))
}

/// Sec-WebSocket-Accept for a client's key (RFC 6455 section 4.2.2).
fn accept_key(key: &str) -> String {
    base64(&sha1(
        format!("{key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11").as_bytes(),
    ))
}

/// SHA-1 (RFC 3174), for the handshake only.
fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [
        0x6745_2301,
        0xefcd_ab89,
        0x98ba_dcfe,
        0x1032_5476,
        0xc3d2_e1f0,
    ];
    let mut message = data.to_vec();
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend((data.len() as u64 * 8).to_be_bytes());
    for block in message.as_chunks::<64>().0 {
        let mut w = [0u32; 80];
        for (i, word) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, &word) in w.iter().enumerate() {
            let (f, k) = match i {
                0..20 => ((b & c) | (!b & d), 0x5a82_7999),
                20..40 => (b ^ c ^ d, 0x6ed9_eba1),
                40..60 => ((b & c) | (b & d) | (c & d), 0x8f1b_bcdc),
                _ => (b ^ c ^ d, 0xca62_c1d6),
            };
            let t = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(word);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = t;
        }
        for (state, value) in h.iter_mut().zip([a, b, c, d, e]) {
            *state = state.wrapping_add(value);
        }
    }
    let mut out = [0u8; 20];
    for (bytes, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(h) {
        *bytes = word.to_be_bytes();
    }
    out
}

fn base64(data: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in data.chunks(3) {
        let bits = (u32::from(chunk[0]) << 16)
            | (u32::from(chunk.get(1).copied().unwrap_or(0)) << 8)
            | u32::from(chunk.get(2).copied().unwrap_or(0));
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(char::from(ALPHABET[(bits >> (18 - 6 * i)) as usize & 63]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn sha1_matches_rfc_3174() {
        assert_eq!(hex(&sha1(b"")), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
        assert_eq!(
            hex(&sha1(b"abc")),
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        );
        assert_eq!(
            hex(&sha1(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "84983e441c3bd26ebaae4aa1f95129e5e54670f1"
        );
        assert_eq!(
            hex(&sha1(&vec![b'a'; 1_000_000])),
            "34aa973cd4c4daa4f61eeb2bdbad27316534016f"
        );
    }

    #[test]
    fn the_handshake_matches_rfc_6455() {
        assert_eq!(base64(b"M"), "TQ==");
        assert_eq!(base64(b"Ma"), "TWE=");
        assert_eq!(base64(b"Man"), "TWFu");
        assert_eq!(
            accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

    #[test]
    fn frames_read_and_write_as_rfc_6455_shows() {
        // Section 5.7: a masked "Hello" from a client, and the server's unmasked one.
        let masked = [
            0x81, 0x85, 0x37, 0xfa, 0x21, 0x3d, 0x7f, 0x9f, 0x4d, 0x51, 0x58,
        ];
        assert_eq!(
            read_frame(&mut &masked[..]).unwrap(),
            (true, 1, b"Hello".to_vec())
        );
        assert_eq!(frame_header(1, 5), [0x81, 0x05]);
        assert_eq!(frame_header(2, 256), [0x82, 0x7e, 0x01, 0x00]);
        assert_eq!(
            frame_header(2, 65_536),
            [0x82, 0x7f, 0, 0, 0, 0, 0, 1, 0, 0]
        );
        // A fragmented unmasked text message ("Hel", then "lo"), and a ping between.
        let mut bytes: &[u8] = &[0x01, 0x03, b'H', b'e', b'l', 0x80, 0x02, b'l', b'o'];
        assert_eq!(read_frame(&mut bytes).unwrap(), (false, 1, b"Hel".to_vec()));
        assert_eq!(read_frame(&mut bytes).unwrap(), (true, 0, b"lo".to_vec()));
    }

    #[test]
    fn the_server_hands_over_its_own_pages_sockets() {
        let server = Server::start(0).unwrap();
        let handshake = |origin: &str| {
            let mut client = TcpStream::connect(server.address).unwrap();
            write!(
                client,
                "GET /ws HTTP/1.1\r\nHost: {}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\
                 Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\
                 Origin: {origin}\r\n\r\n",
                server.address
            )
            .unwrap();
            let mut status = String::new();
            BufReader::new(&client).read_line(&mut status).unwrap();
            (client, status)
        };
        let (_, refused) = handshake("http://example.com");
        assert!(refused.starts_with("HTTP/1.1 403"), "{refused}");
        let (client, accepted) = handshake(&format!("http://{}", server.address));
        assert!(accepted.starts_with("HTTP/1.1 101"), "{accepted}");
        let Ok(Connection::Page(mut socket)) = server.sockets.recv_timeout(Duration::from_secs(5))
        else {
            panic!("no page");
        };
        // The page is silent: receive gives up at the socket's timeout, not at the request's.
        socket
            .set_timeout(Some(Duration::from_millis(200)))
            .unwrap();
        let started = std::time::Instant::now();
        let error = socket.receive().unwrap_err();
        let waited = started.elapsed();
        assert!(
            matches!(
                error.kind(),
                io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
            ),
            "{error}"
        );
        assert!(
            waited >= Duration::from_millis(100) && waited < Duration::from_secs(5),
            "{waited:?}"
        );
        drop(client);
    }

    #[test]
    fn the_stream_goes_only_to_players_of_this_host() {
        let server = Server::start(0).unwrap();
        let request = |host: &str, header: &str| {
            let mut client = TcpStream::connect(server.address).unwrap();
            write!(
                client,
                "GET /stream HTTP/1.1\r\nHost: {host}\r\n{header}\r\n"
            )
            .unwrap();
            let mut status = String::new();
            BufReader::new(&client).read_line(&mut status).unwrap();
            status
        };
        let own = server.address.to_string();
        // A page of another site, or one whose site rebound its name to this address.
        assert!(request(&own, "").starts_with("HTTP/1.1 403"));
        assert!(request("example.com", "X-Vp9e-Stream: 1\r\n").starts_with("HTTP/1.1 403"));
        let status = request(&own, "X-Vp9e-Stream: 1\r\n");
        assert!(status.starts_with("HTTP/1.1 200"), "{status}");
        assert!(matches!(
            server.sockets.recv_timeout(Duration::from_secs(5)),
            Ok(Connection::Stream(_))
        ));
    }
}
