"""Deployable collision predictor: camera frame in, STOP / PROCEED out. ONNX Runtime, CPU, fp32.

Uses only <model_dir>/final.onnx and <model_dir>/config.json (no PyTorch, no training code):
    preprocessing  BGR or grey frame of any size -> grey -> resize 320x240 -> bottom-centre 200x200 -> /255
                   (dronet_data.preprocess_gray, identical to training)
    model          collision logit from ONNX Runtime with denormal flushing enabled
    filter         config["filter"] (filters.TemporalFilter; "raw" = per-frame decision, chosen by filter_eval.py)
    decision       STOP if filtered score >= config["filter_threshold_logit"] (else config["threshold_logit"])

Python API:
    from predictor import CollisionPredictor
    cp = CollisionPredictor("runs/final_mnv3s_fp32")
    r = cp.step(frame_bgr, t=timestamp_s)      # -> Prediction(logit, prob, score, stop, threshold, latency_ms)
    cp.reset()                                 # new video / camera restart

Command line (video file or a folder of images, sorted by name):
    python predictor.py --input clip.mp4 --out runs/demo/clip --overlay
    python predictor.py --input frames_dir --fps 20 --out runs/demo/frames
writes predictions.csv (one row per frame), summary.json and, with --overlay, overlay.mp4.
Person detection is NOT part of this module; fuse its output with `stop` downstream.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from dronet_data import CROP, TARGET_H, TARGET_W, preprocess_gray
from filters import TemporalFilter

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass
class Prediction:
    logit: float        # raw collision logit of this frame
    prob: float         # sigmoid(logit), for display only; decisions use logits
    score: float        # logit after the temporal filter (== logit for "raw")
    stop: bool          # True = STOP
    threshold: float    # logit threshold the score was compared with
    latency_ms: float   # preprocessing + model, this frame


class CollisionPredictor:
    def __init__(self, model_dir: str | Path = "runs/final_mnv3s_fp32", threads: int = 1, filter_spec: str | None = None):
        import onnxruntime as ort
        model_dir = Path(model_dir)
        self.config = json.loads((model_dir / "config.json").read_text())
        cfg_filter = self.config.get("filter", "raw")
        self.filter_spec = filter_spec or cfg_filter
        if self.filter_spec == cfg_filter and "filter_threshold_logit" in self.config:
            self.threshold = float(self.config["filter_threshold_logit"])
        else:
            self.threshold = float(self.config["threshold_logit"])
            if self.filter_spec != "raw":
                warnings.warn(f"filter {self.filter_spec!r} was not validated for this model; "
                              f"using the raw-logit threshold {self.threshold:.3f}")
        so = ort.SessionOptions()
        so.add_session_config_entry("session.set_denormal_as_zero", "1")
        so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
        self.sess = ort.InferenceSession(str(model_dir / "final.onnx"), so, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.filter = TemporalFilter(self.filter_spec)

    @staticmethod
    def preprocess(frame: np.ndarray) -> np.ndarray:
        """BGR (H, W, 3) or grey (H, W) uint8 -> uint8 (200, 200) model input."""
        return preprocess_gray(frame)

    def logit_of_crop(self, crop_u8: np.ndarray) -> float:
        x = (crop_u8.astype(np.float32) / 255).reshape(1, 1, CROP, CROP)
        return float(self.sess.run(None, {self.input_name: x})[0].ravel()[0])

    def step(self, frame: np.ndarray, t: float | None = None) -> Prediction:
        """Score one frame. Supply capture time in seconds or use the monotonic clock."""
        t0 = time.perf_counter()
        z = self.logit_of_crop(self.preprocess(frame))
        ms = (time.perf_counter() - t0) * 1000
        s = self.filter.update(z, time.monotonic() if t is None else t)
        return Prediction(z, float(1 / (1 + np.exp(-z))), s, bool(s >= self.threshold), self.threshold, ms)

    def reset(self) -> None:
        self.filter.reset()


# ---------------------------------------------------------------- command line
def frames_from(src: Path, fps: float):
    """Yield (index, t_seconds, BGR frame) from a video file or an image folder."""
    if src.is_dir():
        files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXTS)
        for i, p in enumerate(files):
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                raise OSError(f"cannot decode image: {p}")
            yield i, i / fps, img
        return
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise IOError(f"cannot open {src}")
    vfps = cap.get(cv2.CAP_PROP_FPS) or fps
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        yield i, i / vfps, img
        i += 1
    cap.release()


def draw(frame: np.ndarray, r: Prediction, hist: list[float], width: int = 640, span: int = 150) -> np.ndarray:
    """Frame with the model's crop, the decision and a strip of recent logits (threshold dashed)."""
    h0, w0 = frame.shape[:2]
    img = cv2.resize(frame if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), (width, int(h0 * width / w0)))
    sx, sy = width / TARGET_W, img.shape[0] / TARGET_H
    x0 = TARGET_W // 2 - CROP // 2
    cv2.rectangle(img, (int(x0 * sx), int((TARGET_H - CROP) * sy)), (int((x0 + CROP) * sx) - 1, img.shape[0] - 1), (255, 255, 0), 1)
    col = (0, 0, 220) if r.stop else (0, 170, 0)
    cv2.rectangle(img, (0, 0), (width, 34), col, -1)
    cv2.putText(img, f"{'STOP' if r.stop else 'PROCEED'}   logit {r.score:+.2f}  (thr {r.threshold:+.2f})",
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    strip = np.full((90, width, 3), 30, np.uint8)
    lo, hi = -20.0, 20.0
    ypix = lambda v: int(np.clip((hi - v) / (hi - lo), 0, 1) * 89)
    for x in range(0, width, 12):
        cv2.line(strip, (x, ypix(r.threshold)), (x + 6, ypix(r.threshold)), (0, 0, 255), 1)
    pts = hist[-span:]
    for j in range(1, len(pts)):
        x1, x2 = int((j - 1) * width / span), int(j * width / span)
        cv2.line(strip, (x1, ypix(pts[j - 1])), (x2, ypix(pts[j])), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(strip, "collision logit (last frames); red = threshold", (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
    return np.vstack([img, strip])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True, help="video file or folder of images")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=Path("runs/final_mnv3s_fp32"))
    ap.add_argument("--fps", type=float, default=20.0, help="frame rate for image folders (videos use their own)")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--filter", default=None, help="override config filter (raw / ema:S / hold:S); not validated")
    ap.add_argument("--overlay", action="store_true")
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()
    if not np.isfinite(args.fps) or args.fps <= 0:
        ap.error("--fps must be finite and positive")
    args.out.mkdir(parents=True, exist_ok=True)
    cp = CollisionPredictor(args.model_dir, args.threads, args.filter)
    rows, hist, writer = [], [], None
    for i, t, img in frames_from(args.input, args.fps):
        if args.max_frames is not None and i >= args.max_frames:
            break
        r = cp.step(img, t)
        rows.append({"frame": i, "t_s": round(t, 4), **asdict(r)})
        hist.append(r.score)
        if args.overlay:
            vis = draw(img, r, hist)
            if writer is None:
                vfps = args.fps if args.input.is_dir() else (cv2.VideoCapture(str(args.input)).get(cv2.CAP_PROP_FPS) or args.fps)
                writer = cv2.VideoWriter(str(args.out / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), vfps, vis.shape[1::-1])
                if not writer.isOpened():
                    raise OSError(f"cannot create overlay in {args.out}")
                overlay_size = vis.shape[1::-1]
            if vis.shape[1::-1] != overlay_size:
                writer.release()
                raise ValueError("overlay frames must have a consistent aspect ratio")
            writer.write(vis)
    if writer is not None:
        writer.release()
    if not rows:
        raise SystemExit(f"no frames read from {args.input}")
    with open(args.out / "predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    stop = np.array([r["stop"] for r in rows])
    ms = np.array([r["latency_ms"] for r in rows])
    dur = max(rows[-1]["t_s"] - rows[0]["t_s"], 1e-9) / 60
    summary = {"input": str(args.input), "frames": len(rows), "stop_fraction": float(stop.mean()),
               "flips_per_min": float((np.diff(stop.astype(int)) != 0).sum() / dur) if len(rows) > 1 else 0.0,
               "latency_ms_p50": float(np.median(ms)), "latency_ms_p95": float(np.percentile(ms, 95)),
               "threads": args.threads, "filter": cp.filter_spec, "threshold_logit": cp.threshold,
               "model_dir": str(args.model_dir), "note": "latency = preprocessing + model only (no decoding, drawing, person detection)"}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
