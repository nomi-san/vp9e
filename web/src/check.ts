// Check mode, which `vp9e-cli browsers` drives: the server sends streams one at a time, a
// "stream" message and then each frame as a binary message; every frame is decoded, every
// output hashed, and the hashes go back for the server to compare with its references, as
// lines of text: "result", "index N", "ms N", "formats F...", "error TEXT" for each error and
// "hash FRAME KIND MD5" for each frame that came out.

import { md5 } from './md5'
import { type Kind, picture } from './picture'

interface Stream {
  index: number
  name: string
  width: number
  height: number
  bitDepth: number
  frames: number
}

interface Result {
  index: number
  hashes: (string | null)[]
  kinds: (Kind | null)[]
  formats: string[]
  errors: string[]
  ms: number
}

export function check(socket: WebSocket, status: (line: string) => void): void {
  let stream: Stream | null = null
  let frames: Uint8Array[] = []
  socket.onmessage = (event: MessageEvent) => {
    if (typeof event.data === 'string') {
      const message = JSON.parse(event.data)
      if (message.type === 'stream') {
        stream = message as Stream
        frames = []
        status(`stream ${stream.index}: ${stream.name}, ${stream.frames} frames`)
      } else if (message.type === 'done') {
        status('done')
        socket.close()
      }
      return
    }
    frames.push(new Uint8Array(event.data as ArrayBuffer))
    if (stream !== null && frames.length === stream.frames) {
      const done = stream
      const received = frames
      stream = null
      frames = []
      void decode(done, received).then((result) => socket.send(lines(result)))
    }
  }
}

function lines(result: Result): string {
  const out = ['result', `index ${result.index}`, `ms ${result.ms}`, `formats ${result.formats.join(' ')}`]
  for (const error of result.errors) out.push(`error ${error.replace(/\s+/g, ' ')}`)
  result.hashes.forEach((hash, frame) => {
    if (hash !== null) out.push(`hash ${frame} ${result.kinds[frame]} ${hash}`)
  })
  return out.join('\n')
}

// A VP9 key frame: frame_marker 2, the profile's two bits (low bit first, then a reserved zero
// in profile 3), show_existing_frame 0, frame_type 0.
function isKey(frame: Uint8Array): boolean {
  const b = frame[0] ?? 0
  const profile = ((b >> 5) & 1) | ((b >> 3) & 2)
  const at = profile === 3 ? 1 : 2
  return frame.length > 1 && b >> 6 === 2 && ((b >> at) & 3) === 0
}

async function decode(stream: Stream, frames: Uint8Array[]): Promise<Result> {
  const result: Result = {
    index: stream.index,
    hashes: frames.map(() => null),
    kinds: frames.map(() => null),
    formats: [],
    errors: [],
    ms: 0,
  }
  const formats = new Set<string>()
  let pending = 0
  const waiters: (() => void)[] = []
  const wake = (): void => {
    while (waiters.length > 0) waiters.shift()!()
  }
  // Woken by the decoder's queue and by finished hashes; the timer is a backstop for a browser
  // without dequeue events.
  const wait = (): Promise<void> =>
    new Promise((resolve) => {
      waiters.push(resolve)
      setTimeout(wake, 50)
    })
  const decoder = new VideoDecoder({
    output: (frame) => {
      const index = frame.timestamp
      formats.add(String(frame.format))
      pending++
      picture(frame)
        .then((p) => {
          result.hashes[index] = md5(p.bytes)
          result.kinds[index] = p.kind
        })
        .catch((e: unknown) => result.errors.push(`frame ${index}: ${String(e)}`))
        .finally(() => {
          frame.close()
          pending--
          wake()
        })
    },
    error: (e) => {
      result.errors.push(`decoder: ${String(e)}`)
      wake()
    },
  })
  decoder.addEventListener('dequeue', wake)
  const started = performance.now()
  try {
    decoder.configure({
      codec: stream.bitDepth > 8 ? `vp09.02.10.${stream.bitDepth}` : 'vp09.00.10.08',
      codedWidth: stream.width,
      codedHeight: stream.height,
      optimizeForLatency: true,
      hardwareAcceleration: 'no-preference',
    })
    for (let i = 0; i < frames.length && decoder.state === 'configured'; i++) {
      while (decoder.state === 'configured' && (decoder.decodeQueueSize > 2 || pending > 2)) {
        await wait()
      }
      if (decoder.state !== 'configured') break
      const data = frames[i]!
      decoder.decode(new EncodedVideoChunk({ type: isKey(data) ? 'key' : 'delta', timestamp: i, data }))
    }
    if (decoder.state === 'configured') await decoder.flush()
  } catch (e) {
    result.errors.push(`decode: ${String(e)}`)
  }
  while (pending > 0) await wait()
  if (decoder.state !== 'closed') decoder.close()
  result.formats = [...formats]
  result.ms = Math.round(performance.now() - started)
  return result
}
