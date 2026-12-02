// Live mode, which `vp9e-cli capture --serve` drives. The page maps its clock to the server's by
// pings, the shortest round trip winning, then joins: the server answers with the picture's size
// and a key frame, then sends every frame as it is coded. Each frame is decoded and the newest one
// drawn at each animation frame; each is reported back with the times it arrived, came out of the
// decoder and was drawn, in the server's clock, and the MD5 of the bytes received.
//
// Messages to the server: "ping T" (the page's clock, milliseconds), "clock RTT" whenever the
// shortest round trip shrinks (microseconds), "join", "frame INDEX MD5 ARRIVED DECODED DRAWN"
// (microseconds of the server's clock, "-" for a stage the frame never reached), "error TEXT" and,
// once the stream has ended and every frame is reported, "done". Each binary message is a frame:
// its index and flags (bit 0, a key frame) as 32-bit integers, then the desktop's present of it
// and the time its bytes were ready as 64-bit microseconds of the server's clock, all
// little-endian, then the frame.

import { md5 } from './md5'

const HEADER = 24
// Pings before joining, back to back: enough for one round trip near the shortest there is.
const PINGS = 50
// Frames the status line's latency covers.
const WINDOW = 60

interface Record {
  md5: string
  // Server microseconds.
  presented: number
  // Page milliseconds.
  arrived: number
  decoded: number | null
  drawn: number | null
}

export function live(socket: WebSocket, canvas: HTMLCanvasElement, status: (line: string) => void): void {
  const context = canvas.getContext('2d')!
  // The page's clock minus the server's, in milliseconds, by the ping with the shortest round trip.
  let offset = 0
  let rtt = Infinity
  let pings = 0
  let ended = false
  const ping = (): void => {
    if (!ended && socket.readyState === WebSocket.OPEN) socket.send(`ping ${performance.now()}`)
  }
  const server = (page: number): number => Math.round((page - offset) * 1000)

  const records = new Map<number, Record>()
  const latencies: number[] = []
  let drawn = 0
  const report = (index: number): void => {
    const r = records.get(index)
    if (r === undefined) return
    records.delete(index)
    const at = (t: number | null): string => (t === null ? '-' : String(server(t)))
    socket.send(`frame ${index} ${r.md5} ${at(r.arrived)} ${at(r.decoded)} ${at(r.drawn)}`)
  }

  // The newest decoded frame not drawn yet; an older one is reported undrawn when a newer one
  // comes out before the next animation frame.
  let newest: VideoFrame | null = null
  let scheduled = false
  const draw = (): void => {
    scheduled = false
    const frame = newest
    if (frame === null) return
    newest = null
    context.drawImage(frame, 0, 0, canvas.width, canvas.height)
    const now = performance.now()
    const index = frame.timestamp
    frame.close()
    const r = records.get(index)
    if (r !== undefined) {
      r.drawn = now
      latencies.push(now - offset - r.presented / 1000)
      if (latencies.length > WINDOW) latencies.shift()
    }
    report(index)
    if (++drawn % 30 === 0) {
      const sorted = [...latencies].sort((a, b) => a - b)
      const p50 = sorted[sorted.length >> 1] ?? 0
      status(
        `frame ${index}, ${drawn} drawn: present to drawn p50 ${p50.toFixed(1)} ms over the last ` +
          `${sorted.length}; clock within ${(rtt / 2).toFixed(3)} ms`,
      )
    }
  }

  const decoder = new VideoDecoder({
    output: (frame) => {
      const r = records.get(frame.timestamp)
      if (r !== undefined) r.decoded = performance.now()
      if (newest !== null) {
        report(newest.timestamp)
        newest.close()
      }
      newest = frame
      if (!scheduled) {
        scheduled = true
        requestAnimationFrame(draw)
      }
    },
    error: (e) => {
      socket.send(`error decoder: ${String(e).replace(/\s+/g, ' ')}`)
      status(`decoder: ${String(e)}`)
    },
  })

  const end = async (): Promise<void> => {
    ended = true
    try {
      if (decoder.state === 'configured') await decoder.flush()
    } catch (e) {
      socket.send(`error flush: ${String(e).replace(/\s+/g, ' ')}`)
    }
    // Time for the last frame's animation frame.
    await new Promise((resolve) => setTimeout(resolve, 200))
    if (newest !== null) {
      report(newest.timestamp)
      newest.close()
      newest = null
    }
    for (const index of [...records.keys()]) report(index)
    socket.send('done')
    status(`ended: ${drawn} frames drawn; clock within ${(rtt / 2).toFixed(3)} ms`)
  }

  socket.addEventListener('open', ping)
  socket.onmessage = (event: MessageEvent) => {
    const now = performance.now()
    if (typeof event.data === 'string') {
      const message = JSON.parse(event.data)
      if (message.type === 'pong') {
        const trip = now - message.page
        if (trip < rtt) {
          rtt = trip
          offset = (message.page + now) / 2 - message.server / 1000
          socket.send(`clock ${Math.round(trip * 1000)}`)
        }
        if (++pings === PINGS) {
          socket.send('join')
          status('joined: waiting for a key frame')
        }
        setTimeout(ping, pings < PINGS ? 0 : 1000)
      } else if (message.type === 'live') {
        canvas.width = message.width
        canvas.height = message.height
        decoder.configure({
          codec: 'vp09.00.10.08',
          codedWidth: message.width,
          codedHeight: message.height,
          optimizeForLatency: true,
          hardwareAcceleration: 'no-preference',
        })
      } else if (message.type === 'end') {
        void end()
      }
      return
    }
    if (decoder.state !== 'configured') return
    const buffer = event.data as ArrayBuffer
    const view = new DataView(buffer)
    const index = view.getUint32(0, true)
    const key = (view.getUint32(4, true) & 1) !== 0
    const data = new Uint8Array(buffer, HEADER)
    const r: Record = {
      md5: '',
      presented: Number(view.getBigUint64(8, true)),
      arrived: now,
      decoded: null,
      drawn: null,
    }
    records.set(index, r)
    decoder.decode(new EncodedVideoChunk({ type: key ? 'key' : 'delta', timestamp: index, data }))
    // After the decode is queued, so hashing does not hold it up.
    r.md5 = md5(data)
  }
}
