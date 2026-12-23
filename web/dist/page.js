// src/md5.ts
var K = new Uint32Array([
  3614090360,
  3905402710,
  606105819,
  3250441966,
  4118548399,
  1200080426,
  2821735955,
  4249261313,
  1770035416,
  2336552879,
  4294925233,
  2304563134,
  1804603682,
  4254626195,
  2792965006,
  1236535329,
  4129170786,
  3225465664,
  643717713,
  3921069994,
  3593408605,
  38016083,
  3634488961,
  3889429448,
  568446438,
  3275163606,
  4107603335,
  1163531501,
  2850285829,
  4243563512,
  1735328473,
  2368359562,
  4294588738,
  2272392833,
  1839030562,
  4259657740,
  2763975236,
  1272893353,
  4139469664,
  3200236656,
  681279174,
  3936430074,
  3572445317,
  76029189,
  3654602809,
  3873151461,
  530742520,
  3299628645,
  4096336452,
  1126891415,
  2878612391,
  4237533241,
  1700485571,
  2399980690,
  4293915773,
  2240044497,
  1873313359,
  4264355552,
  2734768916,
  1309151649,
  4149444226,
  3174756917,
  718787259,
  3951481745
]);
var SHIFTS = [7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21];
function md5(data) {
  const state = new Int32Array([1732584193, 4023233417 | 0, 2562383102 | 0, 271733878]);
  const m = new Int32Array(16);
  const block = (bytes, at) => {
    for (let j = 0; j < 16; j++) {
      const k = at + j * 4;
      m[j] = bytes[k] | bytes[k + 1] << 8 | bytes[k + 2] << 16 | bytes[k + 3] << 24;
    }
    let a = state[0], b = state[1], c = state[2], d = state[3];
    for (let i = 0; i < 64; i++) {
      let f, g;
      if (i < 16) {
        f = b & c | ~b & d;
        g = i;
      } else if (i < 32) {
        f = d & b | ~d & c;
        g = 5 * i + 1 & 15;
      } else if (i < 48) {
        f = b ^ c ^ d;
        g = 3 * i + 5 & 15;
      } else {
        f = c ^ (b | ~d);
        g = 7 * i & 15;
      }
      f = f + a + K[i] + m[g] | 0;
      a = d;
      d = c;
      c = b;
      const s = SHIFTS[(i >> 4) * 4 + (i & 3)];
      b = b + (f << s | f >>> 32 - s) | 0;
    }
    state[0] = state[0] + a;
    state[1] = state[1] + b;
    state[2] = state[2] + c;
    state[3] = state[3] + d;
  };
  const n = data.length;
  const whole = n - n % 64;
  for (let at = 0; at < whole; at += 64) block(data, at);
  const tail = new Uint8Array(n % 64 < 56 ? 64 : 128);
  tail.set(data.subarray(whole));
  tail[n - whole] = 128;
  const view = new DataView(tail.buffer);
  view.setUint32(tail.length - 8, n * 8 >>> 0, true);
  view.setUint32(tail.length - 4, Math.floor(n / 536870912), true);
  for (let at = 0; at < tail.length; at += 64) block(tail, at);
  const out = new DataView(new ArrayBuffer(16));
  state.forEach((word, i) => out.setInt32(i * 4, word, true));
  return Array.from(new Uint8Array(out.buffer), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

// src/picture.ts
async function picture(frame) {
  const w = frame.visibleRect.width;
  const h = frame.visibleRect.height;
  const buffer = new Uint8Array(frame.allocationSize());
  const layout = await frame.copyTo(buffer);
  const plane = (p) => layout[p];
  const format = frame.format;
  switch (format) {
    case "I420":
    case "I420P10":
    case "NV12": {
      const bytes = format === "I420P10" ? 2 : 1;
      const cw = w + 1 >> 1;
      const ch = h + 1 >> 1;
      const out = new Uint8Array((w * h + 2 * cw * ch) * bytes);
      const copy = (p, rows, width, at) => {
        const { offset, stride } = plane(p);
        for (let y = 0; y < rows; y++) {
          out.set(buffer.subarray(offset + y * stride, offset + y * stride + width), at + y * width);
        }
      };
      copy(0, h, w * bytes, 0);
      if (format !== "NV12") {
        copy(1, ch, cw * bytes, w * h * bytes);
        copy(2, ch, cw * bytes, (w * h + cw * ch) * bytes);
      } else {
        const { offset, stride } = plane(1);
        const u = w * h;
        const v = u + cw * ch;
        for (let y = 0; y < ch; y++) {
          const row = offset + y * stride;
          for (let x = 0; x < cw; x++) {
            out[u + y * cw + x] = buffer[row + 2 * x];
            out[v + y * cw + x] = buffer[row + 2 * x + 1];
          }
        }
      }
      return { kind: "i420", bytes: out };
    }
    case "BGRX":
    case "BGRA":
    case "RGBX":
    case "RGBA": {
      const [b, g, r] = format.startsWith("B") ? [0, 1, 2] : [2, 1, 0];
      const { offset, stride } = plane(0);
      const out = new Uint8Array(w * h * 3);
      for (let y = 0; y < h; y++) {
        let src = offset + y * stride;
        let dst = y * w * 3;
        for (let x = 0; x < w; x++, src += 4, dst += 3) {
          out[dst] = buffer[src + b];
          out[dst + 1] = buffer[src + g];
          out[dst + 2] = buffer[src + r];
        }
      }
      return { kind: "bgr", bytes: out };
    }
    default:
      throw new Error(`decoder output in format ${format}`);
  }
}

// src/check.ts
function check(socket2, status2) {
  let stream = null;
  let frames = [];
  socket2.onmessage = (event) => {
    if (typeof event.data === "string") {
      const message = JSON.parse(event.data);
      if (message.type === "stream") {
        stream = message;
        frames = [];
        status2(`stream ${stream.index}: ${stream.name}, ${stream.frames} frames`);
      } else if (message.type === "done") {
        status2("done");
        socket2.close();
      }
      return;
    }
    frames.push(new Uint8Array(event.data));
    if (stream !== null && frames.length === stream.frames) {
      const done = stream;
      const received = frames;
      stream = null;
      frames = [];
      void decode(done, received).then((result) => socket2.send(lines(result)));
    }
  };
}
function lines(result) {
  const out = ["result", `index ${result.index}`, `ms ${result.ms}`, `formats ${result.formats.join(" ")}`];
  for (const error of result.errors) out.push(`error ${error.replace(/\s+/g, " ")}`);
  result.hashes.forEach((hash, frame) => {
    if (hash !== null) out.push(`hash ${frame} ${result.kinds[frame]} ${hash}`);
  });
  return out.join("\n");
}
function isKey(frame) {
  const b = frame[0] ?? 0;
  const profile = b >> 5 & 1 | b >> 3 & 2;
  const at = profile === 3 ? 1 : 2;
  return frame.length > 1 && b >> 6 === 2 && (b >> at & 3) === 0;
}
async function decode(stream, frames) {
  const result = {
    index: stream.index,
    hashes: frames.map(() => null),
    kinds: frames.map(() => null),
    formats: [],
    errors: [],
    ms: 0
  };
  const formats = /* @__PURE__ */ new Set();
  let pending = 0;
  const waiters = [];
  const wake = () => {
    while (waiters.length > 0) waiters.shift()();
  };
  const wait = () => new Promise((resolve) => {
    waiters.push(resolve);
    setTimeout(wake, 50);
  });
  const decoder = new VideoDecoder({
    output: (frame) => {
      const index = frame.timestamp;
      formats.add(String(frame.format));
      pending++;
      picture(frame).then((p) => {
        result.hashes[index] = md5(p.bytes);
        result.kinds[index] = p.kind;
      }).catch((e) => result.errors.push(`frame ${index}: ${String(e)}`)).finally(() => {
        frame.close();
        pending--;
        wake();
      });
    },
    error: (e) => {
      result.errors.push(`decoder: ${String(e)}`);
      wake();
    }
  });
  decoder.addEventListener("dequeue", wake);
  const started = performance.now();
  try {
    decoder.configure({
      codec: stream.bitDepth > 8 ? `vp09.02.10.${stream.bitDepth}` : "vp09.00.10.08",
      codedWidth: stream.width,
      codedHeight: stream.height,
      optimizeForLatency: true,
      hardwareAcceleration: "no-preference"
    });
    for (let i = 0; i < frames.length && decoder.state === "configured"; i++) {
      while (decoder.state === "configured" && (decoder.decodeQueueSize > 2 || pending > 2)) {
        await wait();
      }
      if (decoder.state !== "configured") break;
      const data = frames[i];
      decoder.decode(new EncodedVideoChunk({ type: isKey(data) ? "key" : "delta", timestamp: i, data }));
    }
    if (decoder.state === "configured") await decoder.flush();
  } catch (e) {
    result.errors.push(`decode: ${String(e)}`);
  }
  while (pending > 0) await wait();
  if (decoder.state !== "closed") decoder.close();
  result.formats = [...formats];
  result.ms = Math.round(performance.now() - started);
  return result;
}

// src/live.ts
var HEADER = 24;
var PINGS = 50;
var WINDOW = 60;
function live(socket2, canvas, status2) {
  const context = canvas.getContext("2d");
  let offset = 0;
  let rtt = Infinity;
  let pings = 0;
  let ended = false;
  const ping = () => {
    if (!ended && socket2.readyState === WebSocket.OPEN) socket2.send(`ping ${performance.now()}`);
  };
  const server = (page) => Math.round((page - offset) * 1e3);
  const records = /* @__PURE__ */ new Map();
  const latencies = [];
  let drawn = 0;
  const report = (index) => {
    const r = records.get(index);
    if (r === void 0) return;
    records.delete(index);
    const at = (t) => t === null ? "-" : String(server(t));
    socket2.send(`frame ${index} ${r.md5} ${at(r.arrived)} ${at(r.decoded)} ${at(r.drawn)}`);
  };
  const shown = (index, now) => {
    const r = records.get(index);
    if (r !== void 0) {
      r.drawn = now;
      latencies.push(now - offset - r.presented / 1e3);
      if (latencies.length > WINDOW) latencies.shift();
    }
    report(index);
    if (++drawn % 30 === 0) {
      const sorted = [...latencies].sort((a, b) => a - b);
      const p50 = sorted[sorted.length >> 1] ?? 0;
      status2(
        `frame ${index}, ${drawn} drawn: present to drawn p50 ${p50.toFixed(1)} ms over the last ${sorted.length}; clock within ${(rtt / 2).toFixed(3)} ms`
      );
    }
  };
  let newest = null;
  let scheduled = false;
  const draw = () => {
    scheduled = false;
    const frame = newest;
    if (frame === null) return;
    newest = null;
    context.drawImage(frame, 0, 0, canvas.width, canvas.height);
    const now = performance.now();
    const index = frame.timestamp;
    frame.close();
    shown(index, now);
  };
  let video = null;
  const hdr = () => {
    const generator = new MediaStreamTrackGenerator({ kind: "video" });
    const element = document.createElement("video");
    element.muted = true;
    element.autoplay = true;
    element.srcObject = new MediaStream([generator]);
    const each = (_, frame) => {
      const index = Math.round(frame.mediaTime * 1e6);
      for (const [older, r] of records) if (older < index && r.decoded !== null) report(older);
      shown(index, frame.presentationTime);
      element.requestVideoFrameCallback(each);
    };
    element.requestVideoFrameCallback(each);
    canvas.replaceWith(element);
    return generator.writable.getWriter();
  };
  const decoder = new VideoDecoder({
    output: (frame) => {
      const r = records.get(frame.timestamp);
      if (r !== void 0) r.decoded = performance.now();
      if (video !== null) {
        void video.write(frame);
        return;
      }
      if (newest !== null) {
        report(newest.timestamp);
        newest.close();
      }
      newest = frame;
      if (!scheduled) {
        scheduled = true;
        requestAnimationFrame(draw);
      }
    },
    error: (e) => {
      socket2.send(`error decoder: ${String(e).replace(/\s+/g, " ")}`);
      status2(`decoder: ${String(e)}`);
    }
  });
  const end = async () => {
    ended = true;
    try {
      if (decoder.state === "configured") await decoder.flush();
    } catch (e) {
      socket2.send(`error flush: ${String(e).replace(/\s+/g, " ")}`);
    }
    await new Promise((resolve) => setTimeout(resolve, 200));
    if (newest !== null) {
      report(newest.timestamp);
      newest.close();
      newest = null;
    }
    for (const index of [...records.keys()]) report(index);
    socket2.send("done");
    status2(`ended: ${drawn} frames drawn; clock within ${(rtt / 2).toFixed(3)} ms`);
  };
  socket2.addEventListener("open", ping);
  socket2.onmessage = (event) => {
    const now = performance.now();
    if (typeof event.data === "string") {
      const message = JSON.parse(event.data);
      if (message.type === "pong") {
        const trip = now - message.page;
        if (trip < rtt) {
          rtt = trip;
          offset = (message.page + now) / 2 - message.server / 1e3;
          socket2.send(`clock ${Math.round(trip * 1e3)}`);
        }
        if (++pings === PINGS) {
          socket2.send("join");
          status2("joined: waiting for a key frame");
        }
        setTimeout(ping, pings < PINGS ? 0 : 1e3);
      } else if (message.type === "live") {
        canvas.width = message.width;
        canvas.height = message.height;
        try {
          decoder.configure({
            codec: message.codec,
            codedWidth: message.width,
            codedHeight: message.height,
            optimizeForLatency: true,
            hardwareAcceleration: "no-preference"
          });
          if (message.codec.split(".")[6] === "16") video = hdr();
        } catch (e) {
          socket2.send(`error ${message.codec}: ${String(e).replace(/\s+/g, " ")}`);
          status2(`this browser does not show ${message.codec}: ${String(e)}`);
        }
      } else if (message.type === "end") {
        void end();
      }
      return;
    }
    if (decoder.state !== "configured") return;
    const buffer = event.data;
    const view = new DataView(buffer);
    const index = view.getUint32(0, true);
    const key = (view.getUint32(4, true) & 1) !== 0;
    const data = new Uint8Array(buffer, HEADER);
    const r = {
      md5: "",
      presented: Number(view.getBigUint64(8, true)),
      arrived: now,
      decoded: null,
      drawn: null
    };
    records.set(index, r);
    decoder.decode(new EncodedVideoChunk({ type: key ? "key" : "delta", timestamp: index, data }));
    r.md5 = md5(data);
  };
}

// src/main.ts
var statusLine = document.getElementById("status");
var status = (line) => {
  statusLine.textContent = line;
};
var socket = new WebSocket(`ws://${location.host}/ws`);
socket.binaryType = "arraybuffer";
socket.onopen = () => {
  socket.send(["hello", `isolated ${crossOriginIsolated}`, `agent ${navigator.userAgent}`].join("\n"));
};
socket.onclose = () => status(`${statusLine.textContent} (disconnected)`);
var mode = new URLSearchParams(location.search);
if (mode.has("check")) {
  check(socket, status);
} else if (mode.has("live")) {
  live(socket, document.getElementById("picture"), status);
} else {
  status("no mode: open the page with ?check or ?live");
}
