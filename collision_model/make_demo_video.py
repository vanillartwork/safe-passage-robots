"""Cut the presentation demo: intro card + three DroNet test sequences with the fused overlay (safe_passage.py).

Uses the existing overlays in runs/fused/dronet_<name>/overlay.mp4 (default trapezoid, CPU run). Adds a title card
per clip and a small caption on every frame, then re-encodes to H.264 (yuv420p) so PowerPoint and browsers play it.

    python make_demo_video.py --out ../presentation/demo_fused.mp4
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np

FPS = 20
CLIPS = [
    ("GOPR0382", "1  Obstacle ahead", ["Pedestrians far ahead stay outside the path: PROCEED.",
                                       "Approaching a planter and a wall: the collision branch says STOP."]),
    ("DSCN2571", "2  Person standing in the path", ["Both branches say STOP as the person gets close."]),
    ("GOPR0386", "3  Pedestrian crossing in front", ["The person branch stops first, as the pedestrian walks into the path;",
                                                     "the collision branch follows at close range."]),
]
INTRO = ("Fused STOP / PROCEED on recorded test videos", [
    "Videos: DroNet test set, never used for training or threshold selection",
    "Collision branch: MobileNetV3-Small, fixed threshold (white box = model input)",
    "Person branch: YOLO11n person detector + path trapezoid (cyan)",
    "    red box = person inside the path, yellow box = person elsewhere",
    "STOP if either branch fires. Decisions are per frame, without smoothing.",
    "The dataset drops frames around each collision, so the video jumps there.",
])


def card(w, h, title, lines, seconds):
    img = np.full((h, w, 3), 255, np.uint8)
    cv2.putText(img, title, (60, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (0, 0, 0), 3, cv2.LINE_AA)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (60, 240 + 52 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.74, (40, 40, 40), 2, cv2.LINE_AA)
    return [img] * int(seconds * FPS)


def caption(frame, text):
    h = frame.shape[0]
    cv2.rectangle(frame, (0, h - 30), (frame.shape[1], h), (0, 0, 0), -1)
    cv2.putText(frame, text, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("../presentation/demo_fused.mp4"))
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    first = cv2.VideoCapture(f"runs/fused/dronet_{CLIPS[0][0]}/overlay.mp4")
    ok, f0 = first.read()
    first.release()
    if not ok:
        ap.error(f"missing or unreadable overlay for {CLIPS[0][0]}")
    h, w = f0.shape[:2]
    tmp = args.out.with_suffix(".tmp.mp4")
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    if not vw.isOpened():
        raise OSError(f"cannot write {tmp}")
    n = 0
    for f in card(w, h, *INTRO, seconds=6):
        vw.write(f); n += 1
    for name, title, lines in CLIPS:
        for f in card(w, h, title, lines + [f"DroNet test sequence {name}"], seconds=3):
            vw.write(f); n += 1
        cap = cv2.VideoCapture(f"runs/fused/dronet_{name}/overlay.mp4")
        if not cap.isOpened():
            raise OSError(f"missing or unreadable overlay for {name}")
        while True:
            ok, f = cap.read()
            if not ok:
                break
            assert f.shape[:2] == (h, w), (name, f.shape)
            vw.write(caption(f, f"{name}  |  recorded DroNet test sequence, played at {FPS} fps  |  person + collision branches on CPU"))
            n += 1
        cap.release()
    vw.release()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "20", "-movflags", "+faststart", str(args.out)], check=True)
    tmp.unlink()
    print(f"{args.out}: {n} frames, {n / FPS:.1f} s, {w}x{h}")


if __name__ == "__main__":
    main()
