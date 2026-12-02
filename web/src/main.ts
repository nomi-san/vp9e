// The page vp9e-cli serves. `?check` runs the frame-hash checks `vp9e-cli browsers` drives.
// Messages to the server are lines of text, the first naming the message.

import { check } from './check'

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
if (new URLSearchParams(location.search).has('check')) {
  check(socket, status)
} else {
  status('no mode: open the page with ?check')
}
