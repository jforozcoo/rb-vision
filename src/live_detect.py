"""Real-time YOLO inference, frame by frame, from a camera, video file or stream.

Examples (run from the repository root):
    python src/live_detect.py                              # camera 0, with a window
    python src/live_detect.py --source video.mp4           # video file
    python src/live_detect.py --source http://IP:8080/video  # IP camera / phone
    python src/live_detect.py --no-show                    # headless (ssh): inference only
    python src/live_detect.py --no-show --stream 8000      # headless + browser viewer
    python src/live_detect.py --no-show --save output.mp4  # headless + annotated video

Quit: press "q" in the window, or Ctrl+C in the terminal.

Every 30 frames a stats line is printed. CPU is a percentage of one core
(400% = four cores busy) and RAM is resident memory. With --stream the viewer
runs in a separate process and gets its own column, so its cost can be read
apart from inference.
"""

import argparse
import time

import cv2
import psutil

from mjpeg_stream import Streamer


def usage(procs):
    """Format CPU and RAM of each process since the previous call."""
    return " | ".join(
        f"{name}: CPU {p.cpu_percent():.0f}% RAM {p.memory_info().rss / 2**20:.0f} MB" for name, p in procs.items()
    )


def main():
    # Imported here, not at module level: the viewer process re-imports this
    # file when it is spawned, and it must not load torch.
    from ultralytics import YOLO

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/yolo11n_ncnn_model", help="model file or folder (.pt, NCNN, .tflite)")
    p.add_argument("--source", default="0", help="camera index, video path or URL")
    p.add_argument("--imgsz", type=int, default=640, help="must match the imgsz used when exporting to NCNN")
    p.add_argument("--conf", type=float, default=0.25, help="minimum detection confidence")
    p.add_argument("--no-show", action="store_true", help="do not open a window (for ssh use)")
    p.add_argument("--save", metavar="FILE.mp4", help="save the annotated video")
    p.add_argument("--stream", type=int, metavar="PORT", help="serve the annotated video at http://<this-host>:PORT/")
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
    procs = {"inference": psutil.Process()}
    streamer = None
    if args.stream:
        streamer = Streamer(model.names, port=args.stream)
        procs["stream"] = psutil.Process(streamer.pid)
        print(f"Viewer on http://<this-host>:{args.stream}/ (pid {streamer.pid})")
    usage(procs)  # first call only sets the baseline for the CPU percentages

    writer = None
    fps = 0.0
    n = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            t0 = time.perf_counter()
            result = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
            dt = time.perf_counter() - t0

            # Moving average: FPS covers inference only, not capture or drawing.
            fps = 1 / dt if fps == 0 else 0.9 * fps + 0.1 / dt
            n += 1

            if streamer:
                # Raw frame + boxes only; the viewer process does the drawing.
                streamer.send(frame, result.boxes.data.cpu().numpy(), fps)

            # Drawing is skipped unless something in this process needs it,
            # so a plain --no-show run measures inference alone.
            if show or args.save:
                annotated = result.plot()
                cv2.putText(annotated, f"{fps:.1f} FPS", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            if args.save:
                if writer is None:
                    h, w = annotated.shape[:2]
                    out_fps = cap.get(cv2.CAP_PROP_FPS) or 30
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
                writer.write(annotated)

            if n % 30 == 0:
                print(f"frame {n}: {fps:.1f} FPS, {len(result.boxes)} detections | {usage(procs)}")

            if show:
                cv2.imshow("rb-vision", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if streamer:
            streamer.close()
        cv2.destroyAllWindows()
        print(f"{n} frames processed, {fps:.1f} inference FPS")


if __name__ == "__main__":
    main()
