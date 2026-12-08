"""Live webcam demo of the fused STOP / PROCEED decision (same models and drawing as safe_passage.py).

Runs the real models on every camera frame; nothing is scripted. Keys while the window is focused:
    c   collision branch on/off          p   person branch on/off
    m   mirror the camera image          r   start/stop recording to --record-dir
    f   fullscreen on/off                q / Esc   quit

    python live_demo.py --yolo ../person_detector/best.pt --device 0
    python live_demo.py --no-person                       # collision branch only
    python live_demo.py --source runs/demo_src/GOPR0386.mp4 --no-window --frames 100   # test without a camera
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from safe_passage import DEFAULT_TRAPEZOID, SafePassage, draw

REASON = {(False, False): "proceed", (True, False): "collision", (False, True): "person", (True, True): "both"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="camera index (0 = built-in webcam) or a video file for testing")
    ap.add_argument("--yolo", type=Path, default=Path(__file__).resolve().parents[1] / "person_detector" / "best.pt")
    ap.add_argument("--no-person", action="store_true", help="start with the person branch off (and do not load YOLO)")
    ap.add_argument("--device", default="cpu", help="YOLO device: 0 = GPU, cpu = CPU")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--mirror", action="store_true", help="start mirrored")
    ap.add_argument("--record-dir", type=Path, default=Path("runs/live"))
    ap.add_argument("--no-window", action="store_true", help="no display (testing); implies recording")
    ap.add_argument("--frames", type=int, default=None, help="stop after N frames (testing)")
    args = ap.parse_args()

    sp = SafePassage(yolo_weights=None if args.no_person else args.yolo, device=args.device, threads=args.threads,
                     trapezoid=DEFAULT_TRAPEZOID)
    use_c, use_p, mirror = True, not args.no_person, args.mirror
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if isinstance(src, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera/video {args.source}")
    win = "Safe passage - live"
    if not args.no_window:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    writer, n, fps_t, fps = None, 0, time.perf_counter(), 0.0
    recording = args.no_window
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if mirror:
            frame = cv2.flip(frame, 1)
        r = sp.step(frame, time.monotonic())
        cs, ps = (r.collision.stop and use_c), (r.person_stop and use_p)
        if not use_p:
            r.boxes, r.confs, r.in_path = [], [], []
        r.stop, r.reason = cs or ps, REASON[(cs, ps)]
        vis = draw(frame, r, sp)
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - fps_t, 1e-6) if n else 0.0
        fps_t = now
        status = (f"{'LIVE camera' if isinstance(src, int) else 'video file'}  |  collision branch {'ON' if use_c else 'off'}  |  person branch {'ON' if use_p else 'off'}"
                  f"  |  {fps:4.1f} fps  |  keys: c p m r f q")
        h = vis.shape[0]
        cv2.rectangle(vis, (0, h - 28), (vis.shape[1], h), (0, 0, 0), -1)
        cv2.putText(vis, status, (10, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if recording:
            if writer is None:
                args.record_dir.mkdir(parents=True, exist_ok=True)
                path = args.record_dir / time.strftime("live_%Y%m%d_%H%M%S.mp4")
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, vis.shape[1::-1])
                print("recording ->", path)
            writer.write(vis)
            cv2.circle(vis, (vis.shape[1] - 20, 80), 8, (0, 0, 255), -1)
        n += 1
        if args.frames is not None and n >= args.frames:
            break
        if args.no_window:
            continue
        cv2.imshow(win, vis)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("c"):
            use_c = not use_c
        elif k == ord("p"):
            if sp.detector is None:
                print("person branch not loaded (started with --no-person)")
            else:
                use_p = not use_p
        elif k == ord("m"):
            mirror = not mirror
        elif k == ord("f"):
            full = cv2.getWindowProperty(win, cv2.WND_PROP_FULLSCREEN) == cv2.WINDOW_FULLSCREEN
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL if full else cv2.WINDOW_FULLSCREEN)
        elif k == ord("r"):
            recording = not recording
            if not recording and writer is not None:
                writer.release()
                writer = None
                print("recording stopped")
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print(f"{n} frames")


if __name__ == "__main__":
    main()
