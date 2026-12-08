"""Fused safe-passage decision: collision branch OR person-in-path branch, per frame.

    collision branch  CollisionPredictor (predictor.py): ONNX MobileNetV3-Small, fixed threshold from config.json
    person branch     PersonDetector + boxes_in_path (person_detector/): YOLO person boxes,
                      True for each box that intersects the trapezoidal path in front of the robot
    decision          STOP if collision.stop or any(in_path)

The trapezoid is given in fractions of the image size; the default uses the path polygon
((0.4, 0.8), (0.6, 0.8), (1, 1), (0, 1)): the bottom 20% of the image.

Command line:
    python safe_passage.py --input clip.mp4 --yolo ../person_detector/best.pt --out runs/fused/clip --overlay
    python safe_passage.py --input ../final_test --labels ../final_test/labels.txt \\
                           --yolo ../person_detector/best.pt --out runs/fused/final_test --overlay
    --no-person  runs the collision branch only
Outputs: decisions.csv (one row per frame), summary.json (+ per-branch accuracy with --labels),
overlay.mp4 for a video, or one annotated image per input image for a folder.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from dronet_data import CROP, TARGET_H, TARGET_W
from predictor import IMG_EXTS, CollisionPredictor, Prediction, frames_from

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COLLISION_DIR = REPO_ROOT / "collision_model" / "runs" / "final_mnv3s_fp32"
sys.path.insert(0, str(REPO_ROOT))
from person_detector.path_intersection import boxes_in_path

DEFAULT_TRAPEZOID = ((0.4, 0.8), (0.6, 0.8), (1.0, 1.0), (0.0, 1.0))


@dataclass
class FusedResult:
    collision: Prediction
    boxes: list = field(default_factory=list)       # person boxes, xyxy pixels
    confs: list = field(default_factory=list)
    in_path: list = field(default_factory=list)     # one bool per box
    person_stop: bool = False
    stop: bool = False
    reason: str = "proceed"                         # proceed / collision / person / both
    ms_collision: float = 0.0
    ms_person: float = 0.0


class SafePassage:
    def __init__(self, collision_dir=DEFAULT_COLLISION_DIR, yolo_weights=None, device="cpu", threads=4,
                 trapezoid=DEFAULT_TRAPEZOID, conf=0.25):
        self.collision = CollisionPredictor(collision_dir, threads)
        self.detector = None
        if yolo_weights is not None:
            import torch
            torch.set_num_threads(threads)
            from person_detector.person_detector import PersonDetector
            self.detector = PersonDetector(yolo_weights, device=device, conf=conf)
        self.trapezoid = trapezoid

    def trapezoid_px(self, w, h):
        return [(x * w, y * h) for x, y in self.trapezoid]

    def step(self, frame: np.ndarray, t: float | None = None) -> FusedResult:
        h, w = frame.shape[:2]
        t0 = time.perf_counter()
        c = self.collision.step(frame, t)
        t1 = time.perf_counter()
        r = FusedResult(collision=c, ms_collision=(t1 - t0) * 1000)
        if self.detector is not None:
            r.boxes, r.confs = self.detector(frame)
            r.in_path = boxes_in_path(r.boxes, w, h, self.trapezoid_px(w, h))
            r.person_stop = any(r.in_path)
            r.ms_person = (time.perf_counter() - t1) * 1000
        r.stop = c.stop or r.person_stop
        r.reason = {(False, False): "proceed", (True, False): "collision", (False, True): "person", (True, True): "both"}[(c.stop, r.person_stop)]
        return r

    def reset(self):
        self.collision.reset()


def draw(frame: np.ndarray, r: FusedResult, sp: SafePassage, width: int = 960) -> np.ndarray:
    h0, w0 = frame.shape[:2]
    s = width / w0
    img = cv2.resize(frame if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), (width, int(round(h0 * s))))
    H = img.shape[0]
    # collision model input region (bottom-centre crop after resizing to 320x240)
    sx, sy = width / TARGET_W, H / TARGET_H
    x0 = TARGET_W // 2 - CROP // 2
    cv2.rectangle(img, (int(x0 * sx), int((TARGET_H - CROP) * sy)), (int((x0 + CROP) * sx) - 1, H - 1), (255, 255, 255), 1)
    # path trapezoid
    pts = np.array([(x * s, y * s) for x, y in sp.trapezoid_px(w0, h0)], np.int32)
    over = img.copy()
    cv2.fillPoly(over, [pts], (255, 255, 0))
    img = cv2.addWeighted(over, 0.18, img, 0.82, 0)
    cv2.polylines(img, [pts], True, (255, 255, 0), 2)
    # person boxes: red = in path, yellow = elsewhere
    for b, cf, hit in zip(r.boxes, r.confs, r.in_path):
        p1, p2 = (int(b[0] * s), int(b[1] * s)), (int(b[2] * s), int(b[3] * s))
        col = (0, 0, 255) if hit else (0, 215, 255)
        cv2.rectangle(img, p1, p2, col, 2)
        cv2.putText(img, f"person {cf:.2f}", (p1[0], max(p1[1] - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    label = {"proceed": "PROCEED", "collision": "STOP - collision", "person": "STOP - person in path", "both": "STOP - collision + person"}[r.reason]
    cv2.rectangle(img, (0, 0), (width, 58), (0, 0, 220) if r.stop else (0, 160, 0), -1)
    cv2.putText(img, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    info = (f"collision logit {r.collision.logit:+.2f} (thr {r.collision.threshold:+.2f})   "
            f"persons {len(r.boxes)}, in path {sum(r.in_path)}   "
            f"{r.ms_collision:.1f} + {r.ms_person:.1f} ms" if sp.detector else
            f"collision logit {r.collision.logit:+.2f} (thr {r.collision.threshold:+.2f})   person branch off")
    cv2.putText(img, info, (10, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def read_labels(path: Path) -> dict[str, bool]:
    """'000000489695 - STOP' lines -> {stem: True for STOP}."""
    out = {}
    for line in path.read_text().splitlines():
        if "-" in line:
            k, v = (x.strip() for x in line.rsplit("-", 1))
            if v.upper() in ("STOP", "GO"):
                out[k] = v.upper() == "STOP"
    return out


def score(pred: np.ndarray, y: np.ndarray) -> dict:
    tp, fn = int((pred & y).sum()), int((~pred & y).sum())
    fp, tn = int((pred & ~y).sum()), int((~pred & ~y).sum())
    return {"n": int(len(y)), "accuracy": (tp + tn) / max(len(y), 1), "stop_recall": tp / max(tp + fn, 1),
            "go_specificity": tn / max(tn + fp, 1), "tp": tp, "fn": fn, "fp": fp, "tn": tn}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True, help="video file or folder of images")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--yolo", type=Path, default=None, help="person detector weights (.pt)")
    ap.add_argument("--no-person", action="store_true", help="collision branch only")
    ap.add_argument("--collision-dir", type=Path, default=DEFAULT_COLLISION_DIR)
    ap.add_argument("--device", default="cpu", help="YOLO device: cpu or 0 (GPU)")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for ONNX Runtime and PyTorch")
    ap.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold")
    ap.add_argument("--trapezoid", type=float, nargs=8, default=None, metavar="F",
                    help="4 (x, y) vertices as fractions of width/height, perimeter order")
    ap.add_argument("--labels", type=Path, default=None, help="labels.txt with '<stem> - STOP|GO' lines (image folders)")
    ap.add_argument("--fps", type=float, default=20.0, help="frame rate assumed for image folders")
    ap.add_argument("--overlay", action="store_true")
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()
    if args.yolo is None and not args.no_person:
        ap.error("give --yolo <weights> or --no-person")
    if args.labels and not args.input.is_dir():
        ap.error("--labels requires an image folder")
    trap = tuple(zip(args.trapezoid[::2], args.trapezoid[1::2])) if args.trapezoid else DEFAULT_TRAPEZOID
    sp = SafePassage(args.collision_dir, None if args.no_person else args.yolo, args.device, args.threads, trap, args.conf)
    args.out.mkdir(parents=True, exist_ok=True)

    is_dir = args.input.is_dir()
    names = sorted(p.stem for p in args.input.iterdir() if p.suffix.lower() in IMG_EXTS) if is_dir else None
    rows, writer = [], None
    for i, t, img in frames_from(args.input, args.fps):
        if args.max_frames is not None and i >= args.max_frames:
            break
        if is_dir:
            sp.reset()  # independent photos: no temporal state between them
        r = sp.step(img, t)
        rows.append({"frame": i, "name": names[i] if is_dir else "", "t_s": round(t, 4),
                     "collision_logit": round(r.collision.logit, 4), "collision_stop": r.collision.stop,
                     "n_persons": len(r.boxes), "n_in_path": int(sum(r.in_path)), "person_stop": r.person_stop,
                     "stop": r.stop, "reason": r.reason,
                     "ms_collision": round(r.ms_collision, 3), "ms_person": round(r.ms_person, 3)})
        if args.overlay:
            vis = draw(img, r, sp)
            if is_dir:
                (args.out / "frames").mkdir(exist_ok=True)
                cv2.imwrite(str(args.out / "frames" / f"{names[i]}.jpg"), vis)
            else:
                if writer is None:
                    vfps = cv2.VideoCapture(str(args.input)).get(cv2.CAP_PROP_FPS) or args.fps
                    writer = cv2.VideoWriter(str(args.out / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), vfps, vis.shape[1::-1])
                    if not writer.isOpened():
                        raise OSError(f"cannot write video to {args.out}")
                writer.write(vis)  # frames of one video share a size
    if writer is not None:
        writer.release()
    if not rows:
        raise SystemExit(f"no frames read from {args.input}")
    with open(args.out / "decisions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    warm = rows[3:] if len(rows) > 6 else rows  # first calls include model warm-up
    lat = lambda k: {"p50": float(np.median([r[k] for r in warm])), "p95": float(np.percentile([r[k] for r in warm], 95))}
    summary = {"input": str(args.input), "frames": len(rows), "person_branch": not args.no_person,
               "yolo": str(args.yolo) if args.yolo else None, "device": args.device, "threads": args.threads,
               "trapezoid": trap, "stop_fraction": float(np.mean([r["stop"] for r in rows])),
               "reasons": {k: sum(r["reason"] == k for r in rows) for k in ("proceed", "collision", "person", "both")},
               "latency_ms": {"collision": lat("ms_collision"), "person": lat("ms_person"),
                              "total": {"p50": float(np.median([r["ms_collision"] + r["ms_person"] for r in warm]))}},
               "latency_note": "per-branch compute only (no decoding or drawing); first 3 frames excluded"}
    if args.labels:
        lab = read_labels(args.labels)
        R = [r for r in rows if r["name"] in lab]
        if not R:
            raise SystemExit("No image filenames matched the supplied labels.")
        y = np.array([lab[r["name"]] for r in R])
        summary["labels"] = {"file": str(args.labels), "matched": len(R), "of": len(lab)}
        for k in ("collision_stop", "person_stop", "stop"):
            summary[f"score_{k}"] = score(np.array([r[k] for r in R]), y)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
