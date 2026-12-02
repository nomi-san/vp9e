// The page vp9e-cli serves. `?check` runs the frame-hash checks `vp9e-cli browsers` drives; `?live`
// shows the stream `vp9e-cli capture --serve` codes and measures its latency.
// Messages to the server are lines of text, the first naming the message.

import { check } from './check'
import { live } from './live'

const statusLine = document.getElementById('status')!
const status = (line: string): void => {
  statusLine.textContent = line
}

const socket = new WebSocket(`ws://${location.host}/ws`)
socket.binaryType = 'arraybuffer'
socket.onopen = () => {
  socket.send(['hello', `isolated ${crossOriginIsolated}`, `agent ${navigator.userAgent}`].join('\n'))
}
socket.onclose = () => status(`${statusLine.textContent} (disconnected)`)
const mode = new URLSearchParams(location.search)
if (mode.has('check')) {
  check(socket, status)
} else if (mode.has('live')) {
  live(socket, document.getElementById('picture') as HTMLCanvasElement, status)
} else {
  status('no mode: open the page with ?check or ?live')
}
