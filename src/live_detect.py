"""Real-time YOLO inference, frame by frame, from a camera, video file or stream.

Examples (run from the repository root):
    python src/live_detect.py                              # camera 0, with a window
    python src/live_detect.py --source video.mp4           # video file
    python src/live_detect.py --source http://IP:8080/video  # IP camera / phone
    python src/live_detect.py --no-show                    # headless (ssh): inference only
    python src/live_detect.py --no-show --stream 8000      # headless + browser viewer with stats
    python src/live_detect.py --no-show --save output.mp4  # headless + annotated video
    python src/live_detect.py --no-show --max-frames 200   # fixed-length benchmark

Quit: press "q" in the window, or Ctrl+C in the terminal. A summary with the
averages is printed on exit.

Metrics:
  - Latency comes from Ultralytics (preprocess / inference / postprocess) plus
    the wall time of the whole predict() call.
  - Live numbers (overlay, viewer, terminal) average the last WINDOW frames.
    The exit summary averages every frame after the first WARMUP frames
    (model load, caches).
  - Process CPU is a percentage of one core (400% = four cores busy). System CPU
    is the whole machine, as a percentage of all cores.
  - With --stream the viewer runs in its own process and is measured
    separately, so its cost can be read apart from inference.
"""

import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import psutil

from mjpeg_stream import Streamer

WARMUP = 10  # frames excluded from the exit summary
WINDOW = 10  # frames averaged for the live numbers
PRINT_EVERY = 2.0  # seconds between terminal lines
STAGES = ("preprocess", "inference", "postprocess", "total")


def model_size_mb(path):
    """Size on disk of a model file, or of every file in a model folder."""
    p = Path(path)
    files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
    return sum(f.stat().st_size for f in files) / 2**20


def runtime_name(path):
    name = str(path).rstrip("/")
    if name.endswith(".tflite"):
        return "LiteRT"
    if name.endswith("_ncnn_model"):
        return "NCNN"
    if name.endswith(".pt"):
        return "PyTorch"
    return "unknown"


def snapshot(procs):
    """CPU seconds used so far by each process and by the whole machine."""
    t = psutil.cpu_times()
    # guest time is already included in user time on Linux
    total = sum(t) - getattr(t, "guest", 0) - getattr(t, "guest_nice", 0)
    idle = t.idle + getattr(t, "iowait", 0)
    procs_busy = {}
    for k, p in procs.items():
        c = p.cpu_times()
        procs_busy[k] = c.user + c.system
    return {"time": time.monotonic(), "procs": procs_busy, "system": (total - idle, total)}


def cpu_between(a, b):
    """CPU % of each process (of one core) and of the system between two snapshots."""
    wall = b["time"] - a["time"]
    cpu = {k: 100 * (b["procs"][k] - a["procs"][k]) / wall for k in a["procs"]}
    (busy0, total0), (busy1, total1) = a["system"], b["system"]
    cpu["system"] = 100 * (busy1 - busy0) / (total1 - total0)
    return cpu


def mean_ms(frames):
    """Mean latency per stage over a list of per-frame ms dicts."""
    return {k: sum(f[k] for f in frames) / len(frames) for k in STAGES}


def print_summary(setup, frames, ms, cpu, ram_peak):
    cores = psutil.cpu_count()
    print(f"\n--- summary: {frames} frames after {WARMUP} warm-up frames ---")
    print(f"model    {setup['model']} ({setup['runtime']}), {setup['size_mb']:.2f} MB, imgsz {setup['imgsz']}")
    print(
        f"latency  preprocess {ms['preprocess']:.1f} ms | inference {ms['inference']:.1f} ms | "
        f"postprocess {ms['postprocess']:.1f} ms | total {ms['total']:.1f} ms ({1000 / ms['total']:.2f} FPS)"
    )
    print(
        f"CPU      inference process {cpu['inference']:.0f}% of one core "
        f"({cpu['inference'] / cores:.0f}% of {cores} cores) | system {cpu['system']:.0f}%"
    )
    if "stream" in cpu:
        print(f"         stream process {cpu['stream']:.0f}% of one core")
    print("RAM peak " + " | ".join(f"{k} {v:.0f} MB" for k, v in ram_peak.items()))


def main():
    # Imported here, not at module level: the viewer process re-imports this
    # file when it is spawned, and it must not load torch.
    from ultralytics import YOLO

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/yolo11n_ncnn_model", help="model file or folder (.pt, NCNN, .tflite)")
    p.add_argument("--source", default="0", help="camera index, video path or URL")
    p.add_argument("--imgsz", type=int, default=640, help="must match the imgsz used when exporting the model")
    p.add_argument("--conf", type=float, default=0.25, help="minimum detection confidence")
    p.add_argument("--no-show", action="store_true", help="do not open a window (for ssh use)")
    p.add_argument("--save", metavar="FILE.mp4", help="save the annotated video")
    p.add_argument("--stream", type=int, metavar="PORT", help="serve video and stats at http://<this-host>:PORT/")
    p.add_argument("--max-frames", type=int, metavar="N", help="stop after N frames")
    args = p.parse_args()
    show = not args.no_show

    is_camera = args.source.isdigit()
    cap = cv2.VideoCapture(int(args.source) if is_camera else args.source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {args.source}")
    if is_camera:
        # Without this OpenCV queues up stale frames and the video lags
        # whenever inference is slower than the camera.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # MJPG at 640x480: uncompressed video (YUYV) does not fit through
        # USB/IP on WSL and usually fails with "select() timeout".
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    model = YOLO(args.model, task="detect")
    setup = {
        "model": Path(args.model).name,
        "runtime": runtime_name(args.model),
        "size_mb": model_size_mb(args.model),
        "imgsz": args.imgsz,
    }

    procs = {"inference": psutil.Process()}
    streamer = None
    if args.stream:
        streamer = Streamer(model.names, port=args.stream)
        procs["stream"] = psutil.Process(streamer.pid)
        print(f"Viewer on http://<this-host>:{args.stream}/ (pid {streamer.pid})")

    writer = None
    totals = dict.fromkeys(STAGES, 0.0)  # sums after the warm-up, for the summary
    base = None  # snapshot taken when the warm-up ends
    recent = deque([(snapshot(procs), None)], maxlen=WINDOW + 1)  # (snapshot, ms) per frame
    ram, ram_peak = {}, {}
    n = 0
    next_print = time.monotonic() + PRINT_EVERY

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            t0 = time.perf_counter()
            result = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
            ms = {**result.speed, "total": (time.perf_counter() - t0) * 1000}
            snap = snapshot(procs)
            n += 1

            if n == WARMUP:
                base = snap
            elif n > WARMUP:
                for k in STAGES:
                    totals[k] += ms[k]

            # Live numbers: average of the last WINDOW frames.
            recent.append((snap, ms))
            window_ms = mean_ms([m for _, m in list(recent)[1:]])
            live = {
                "inference_ms": window_ms["inference"],
                "fps": 1000 / window_ms["total"],
                "cpu": cpu_between(recent[0][0], snap),
                "ram": ram,
            }

            now = time.monotonic()
            if now >= next_print:
                next_print = now + PRINT_EVERY
                ram = {k: proc.memory_info().rss / 2**20 for k, proc in procs.items()}
                ram_peak = {k: max(v, ram_peak.get(k, 0)) for k, v in ram.items()}
                print(
                    f"frame {n}: inference {live['inference_ms']:.0f} ms, {live['fps']:.1f} FPS, "
                    f"{len(result.boxes)} det | "
                    + " | ".join(f"{k}: CPU {live['cpu'][k]:.0f}% RAM {ram[k]:.0f} MB" for k in procs)
                    + f" | system CPU {live['cpu']['system']:.0f}%"
                )

            if streamer:
                # Raw frame + boxes only; the viewer process does the drawing.
                streamer.send(frame, result.boxes.data.cpu().numpy(), {"setup": setup, "window": WINDOW, **live})

            # Drawing is skipped unless something in this process needs it,
            # so a plain --no-show run measures inference alone.
            if show or args.save:
                annotated = result.plot()
                cv2.putText(
                    annotated, f"{live['fps']:.1f} FPS", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
                )

            if args.save:
                if writer is None:
                    h, w = annotated.shape[:2]
                    out_fps = cap.get(cv2.CAP_PROP_FPS) or 30
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
                writer.write(annotated)

            if show:
                cv2.imshow("rb-vision", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if args.max_frames and n >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        # Summary first: the stream process must still be alive to be measured.
        if base and n > WARMUP:
            frames = n - WARMUP
            for k, proc in procs.items():
                ram_peak[k] = max(proc.memory_info().rss / 2**20, ram_peak.get(k, 0))
            ms = {k: v / frames for k, v in totals.items()}
            print_summary(setup, frames, ms, cpu_between(base, snapshot(procs)), ram_peak)
        else:
            print(f"{n} frames processed: not enough for averages (warm-up is {WARMUP} frames)")
        cap.release()
        if writer is not None:
            writer.release()
        if streamer:
            streamer.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
