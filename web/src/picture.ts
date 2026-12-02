// The bytes a decoded frame's hash covers: its visible picture as I420 when the decoder gives
// YUV (NV12 deinterleaved), the reference's layout; as B, G, R bytes when it gives RGB, as
// Firefox's does, which the server matches with libyuv's BT.709 conversion of the reference.

export type Kind = 'i420' | 'bgr'

export interface Picture {
  kind: Kind
  bytes: Uint8Array
}

export async function picture(frame: VideoFrame): Promise<Picture> {
  const w = frame.visibleRect!.width
  const h = frame.visibleRect!.height
  const buffer = new Uint8Array(frame.allocationSize())
  const layout = await frame.copyTo(buffer)
  const plane = (p: number): { offset: number; stride: number } => layout[p]!
  switch (frame.format) {
    case 'I420':
    case 'NV12': {
      const cw = (w + 1) >> 1
      const ch = (h + 1) >> 1
      const out = new Uint8Array(w * h + 2 * cw * ch)
      const copy = (p: number, rows: number, width: number, at: number): void => {
        const { offset, stride } = plane(p)
        for (let y = 0; y < rows; y++) {
          out.set(buffer.subarray(offset + y * stride, offset + y * stride + width), at + y * width)
        }
      }
      copy(0, h, w, 0)
      if (frame.format === 'I420') {
        copy(1, ch, cw, w * h)
        copy(2, ch, cw, w * h + cw * ch)
      } else {
        const { offset, stride } = plane(1)
        const u = w * h
        const v = u + cw * ch
        for (let y = 0; y < ch; y++) {
          const row = offset + y * stride
          for (let x = 0; x < cw; x++) {
            out[u + y * cw + x] = buffer[row + 2 * x]!
            out[v + y * cw + x] = buffer[row + 2 * x + 1]!
          }
        }
      }
      return { kind: 'i420', bytes: out }
    }
    case 'BGRX':
    case 'BGRA':
    case 'RGBX':
    case 'RGBA': {
      const [b, g, r] = frame.format.startsWith('B') ? [0, 1, 2] : [2, 1, 0]
      const { offset, stride } = plane(0)
      const out = new Uint8Array(w * h * 3)
      for (let y = 0; y < h; y++) {
        let src = offset + y * stride
        let dst = y * w * 3
        for (let x = 0; x < w; x++, src += 4, dst += 3) {
          out[dst] = buffer[src + b!]!
          out[dst + 1] = buffer[src + g!]!
          out[dst + 2] = buffer[src + r!]!
        }
      }
      return { kind: 'bgr', bytes: out }
    }
    default:
      throw new Error(`decoder output in format ${frame.format}`)
  }
}
