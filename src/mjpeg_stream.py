"""MJPEG-over-HTTP viewer with a live stats panel, running in its own process.

The inference loop only hands over the raw frame, the detections and a stats
dict. Drawing, JPEG encoding and serving all happen here, in a separate
process, so the cost of the viewer shows up under its own PID (top, ps,
psutil) and never mixes with the inference numbers.

Routes:
    /        page with the video and the stats panel (good for screen recording)
    /stream  MJPEG video only
    /stats   latest stats as JSON

Keep this module free of heavy imports (no ultralytics / torch): the process
is spawned fresh and its memory should reflect the viewer alone.
"""

import json
import multiprocessing as mp
import queue
import signal
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

GREEN = (0, 255, 0)
BLACK = (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX

PAGE = b"""<!doctype html>
<html><head><meta charset="utf-8"><title>rb-vision</title>
<style>
  body { margin: 0; padding: 16px; box-sizing: border-box; min-height: 100vh;
         background: #111; color: #ddd; font: 15px/1.4 system-ui, sans-serif;
         display: flex; flex-wrap: wrap; gap: 20px; justify-content: center; align-items: flex-start; }
  img { width: min(100%, 960px); height: auto; background: #000; }
  table { border-collapse: collapse; min-width: 300px; }
  th { text-align: left; padding: 12px 8px 4px; color: #7f7; font-weight: 600; }
  td { padding: 3px 8px; border-bottom: 1px solid #2a2a2a; }
  td:last-child { text-align: right; font-variant-numeric: tabular-nums; }
  .note { color: #888; font-size: 12px; padding-top: 10px; }
</style></head>
<body>
<img src="/stream" alt="live inference stream">
<table id="stats"><tr><th>Waiting for stats...</th></tr></table>
<script>
const f = (v, d = 1) => (v == null ? "-" : v.toFixed(d));
const section = (title, rows) =>
  `<tr><th colspan="2">${title}</th></tr>` +
  rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");

function render(s) {
  const st = s.setup, cpu = s.cpu, ram = s.ram;
  document.getElementById("stats").innerHTML =
    section("Model", [
      ["Model", st.model], ["Runtime", st.runtime],
      ["Size", f(st.size_mb, 2) + " MB"], ["Input size", st.imgsz + " px"],
    ]) +
    section(`Average, last ${s.window} frames`, [
      ["Inference", f(s.inference_ms, 0) + " ms"], ["FPS", f(s.fps)],
      ["CPU inference", f(cpu.inference, 0) + " %"], ["CPU viewer", f(cpu.stream, 0) + " %"],
      ["RAM inference", f(ram.inference, 0) + " MB"], ["RAM viewer", f(ram.stream, 0) + " MB"],
    ]) +
    `<tr><td colspan="2" class="note">CPU: % of one core (400% = 4 cores busy).</td></tr>`;
}

async function tick() {
  try { render(await (await fetch("/stats")).json()); } catch (e) {}
  setTimeout(tick, 1000);
}
tick();
</script>
</body></html>
"""


def _label(frame, text, org, scale, thickness):
    """Text with a dark outline so it stays readable on any background."""
    cv2.putText(frame, text, org, FONT, scale, BLACK, thickness + 2)
    cv2.putText(frame, text, org, FONT, scale, GREEN, thickness)


def _draw(frame, boxes, names, stats):
    """Draw detections (rows of x1, y1, x2, y2, conf, cls) and the FPS."""
    for x1, y1, x2, y2, conf, cls in boxes:
        x1, y1 = int(x1), int(y1)
        cv2.rectangle(frame, (x1, y1), (int(x2), int(y2)), GREEN, 2)
        _label(frame, f"{names[int(cls)]} {conf:.2f}", (x1, max(y1 - 6, 14)), 0.6, 1)
    _label(frame, f"{stats['fps']:.1f} FPS", (10, 30), 0.9, 2)
    return frame


def _serve(frames, names, port, quality):
    """Entry point of the viewer process."""
    # Ctrl+C reaches every process in the terminal; let the parent handle it.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    new_frame = threading.Condition()
    state = {"jpeg": None, "stats": b"{}", "clients": 0}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body, content_type):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self._send(PAGE, "text/html")
            elif self.path == "/stats":
                self._send(state["stats"], "application/json")
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                state["clients"] += 1
                try:
                    while True:
                        with new_frame:
                            new_frame.wait()
                            jpeg = state["jpeg"]
                        header = b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpeg)
                        self.wfile.write(header + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass  # browser tab closed
                finally:
                    state["clients"] -= 1
            else:
                self.send_error(404)

        def log_message(self, *args):
            pass  # keep the terminal for the inference stats

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    while True:
        frame, boxes, stats = frames.get()
        state["stats"] = json.dumps(stats).encode()
        if state["clients"] == 0:
            continue  # nobody is watching the video: skip drawing and encoding
        ok, buf = cv2.imencode(".jpg", _draw(frame, boxes, names, stats), [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            with new_frame:
                state["jpeg"] = buf.tobytes()
                new_frame.notify_all()


class Streamer:
    """Handle used by the inference process to feed the viewer process."""

    def __init__(self, names, port=8000, quality=80):
        # Fail here, in the main process, if the port is taken; otherwise only
        # the viewer process would die and inference would run without it.
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("0.0.0.0", port))
            except OSError as e:
                raise SystemExit(f"Cannot use port {port} for the viewer: {e.strerror}") from None
        # "spawn" starts a clean interpreter. With "fork" the child would
        # inherit the parent's memory (model, torch) and its RAM reading
        # would be meaningless.
        ctx = mp.get_context("spawn")
        # One slot only: if the viewer falls behind, frames are dropped
        # instead of queued, so the stream never lags behind the camera.
        self._frames = ctx.Queue(maxsize=1)
        self._proc = ctx.Process(target=_serve, args=(self._frames, names, port, quality), daemon=True)
        self._proc.start()
        self.pid = self._proc.pid

    def send(self, frame, boxes, stats):
        """Offer a frame to the viewer without ever blocking inference."""
        try:
            self._frames.put_nowait((frame, boxes, stats))
        except queue.Full:
            pass

    def close(self):
        # A frame still buffered in the queue would make the interpreter wait
        # at exit for a reader that no longer exists; drop it instead.
        self._frames.cancel_join_thread()
        self._proc.terminate()
        self._proc.join()
