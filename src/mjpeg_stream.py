"""MJPEG-over-HTTP viewer that runs in its own process.

The inference loop only hands over the raw frame and the detections. Drawing,
JPEG encoding and serving all happen here, in a separate process, so the cost
of the viewer shows up under its own PID (top, ps, psutil) and never mixes
with the inference numbers.

Keep this module free of heavy imports (no ultralytics / torch): the process
is spawned fresh and its memory should reflect the viewer alone.
"""

import multiprocessing as mp
import queue
import signal
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

GREEN = (0, 255, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX

PAGE = b"""<!doctype html>
<html><head><meta charset="utf-8"><title>rb-vision</title>
<style>
  body { margin: 0; background: #111; display: grid; place-items: center; height: 100vh; }
  img { max-width: 100%; max-height: 100vh; }
</style></head>
<body><img src="/stream" alt="live inference stream"></body></html>
"""


def _draw(frame, boxes, names, fps):
    """Draw detections (rows of x1, y1, x2, y2, conf, cls) and the FPS counter."""
    for x1, y1, x2, y2, conf, cls in boxes:
        x1, y1 = int(x1), int(y1)
        cv2.rectangle(frame, (x1, y1), (int(x2), int(y2)), GREEN, 2)
        cv2.putText(frame, f"{names[int(cls)]} {conf:.2f}", (x1, max(y1 - 6, 12)), FONT, 0.5, GREEN, 1)
    cv2.putText(frame, f"{fps:.1f} FPS", (10, 30), FONT, 1, GREEN, 2)
    return frame


def _serve(frames, names, port, quality):
    """Entry point of the viewer process."""
    # Ctrl+C reaches every process in the terminal; let the parent handle it.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    new_frame = threading.Condition()
    state = {"jpeg": None, "clients": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(PAGE)))
                self.end_headers()
                self.wfile.write(PAGE)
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
        frame, boxes, fps = frames.get()
        if state["clients"] == 0:
            continue  # nobody is watching: skip drawing and encoding
        ok, buf = cv2.imencode(".jpg", _draw(frame, boxes, names, fps), [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            with new_frame:
                state["jpeg"] = buf.tobytes()
                new_frame.notify_all()


class Streamer:
    """Handle used by the inference process to feed the viewer process."""

    def __init__(self, names, port=8000, quality=80):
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

    def send(self, frame, boxes, fps):
        """Offer a frame to the viewer without ever blocking inference."""
        try:
            self._frames.put_nowait((frame, boxes, fps))
        except queue.Full:
            pass

    def close(self):
        # A frame still buffered in the queue would make the interpreter wait
        # at exit for a reader that no longer exists; drop it instead.
        self._frames.cancel_join_thread()
        self._proc.terminate()
        self._proc.join()
