"""Safe-passage live demo, standalone (macOS / Windows / Linux): numpy + OpenCV + ONNX Runtime only.

Same decision as the project pipeline (collision_model/safe_passage.py), without PyTorch or ultralytics:
    collision branch  models/collision.onnx + models/collision_config.json (MobileNetV3-Small, fixed logit threshold)
                      input: grey -> resize 320x240 -> bottom-centre 200x200 crop -> /255
    person branch     models/person.onnx (YOLO11n person detector exported to ONNX, 640x640 letterbox, NMS here)
                      + path_intersection.boxes_in_path: STOP if any person box intersects the path trapezoid
    decision          STOP if collision says stop OR a person is in the path

    person rule       --person-rule path (default): STOP if a person box touches the bottom trapezoid (evaluated rule)
                      --person-rule distance: STOP if a person is estimated closer than --stop-distance metres;
                      distance from box width (shoulders ~0.5 m) and, when the box is not cut by the image
                      border, box height (~1.7 m), using the camera's horizontal field of view (--hfov)

Keys:  c collision branch on/off   p person branch on/off   m mirror   r record   f fullscreen   q/Esc quit
       k calibrate --hfov: stand at --calib-distance (default 2 m), alone in view, press k
       [ / ]  stop distance -/+ 0.25 m
       t      collision threshold: 95% recall (evaluated operating point) <-> 90% recall (fewer false stops)

    python safe_passage_live.py                    # built-in camera
    python safe_passage_live.py --camera 1         # another camera
    python safe_passage_live.py --source clip.mp4  # a video file instead of the camera
    python safe_passage_live.py --person-rule distance --no-collision   # live demo: far = green, close = red
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
from path_intersection import boxes_in_path
TRAPEZOID = ((0.4, 0.8), (0.6, 0.8), (1.0, 1.0), (0.0, 1.0))  # fractions of width/height (evaluated path)
REASON = {(False, False): "PROCEED", (True, False): "STOP - collision", (False, True): "STOP - person in path",
          (True, True): "STOP - collision + person"}


def person_distance(box, w, h, hfov_deg, width_m=0.5, height_m=1.7, edge=0.02):
    """Rough distance (m) of a person from the box size: pinhole model, shoulders ~0.5 m, height ~1.7 m."""
    tan_h = math.tan(math.radians(hfov_deg) / 2)
    tan_v = tan_h * h / w
    d = width_m / (2 * tan_h * max((box[2] - box[0]) / w, 1e-6))
    if box[1] > edge * h and box[3] < (1 - edge) * h:  # whole body visible: height is the better cue
        d = min(d, height_m / (2 * tan_v * max((box[3] - box[1]) / h, 1e-6)))
    return d


def hfov_for(box, w, distance, width_m=0.5):
    """Field of view that makes the width-based estimate of this box equal to `distance` (calibration)."""
    return math.degrees(2 * math.atan(width_m / (2 * distance * max((box[2] - box[0]) / w, 1e-6))))


def session(path: Path, threads: int, coreml: bool):
    so = ort.SessionOptions()
    so.add_session_config_entry("session.set_denormal_as_zero", "1")  # tiny activations are ~10x slower otherwise
    so.intra_op_num_threads = threads
    providers = (["CoreMLExecutionProvider"] if coreml and "CoreMLExecutionProvider" in ort.get_available_providers() else []) + ["CPUExecutionProvider"]
    return ort.InferenceSession(str(path), so, providers=providers)


class Collision:
    W, H, CROP = 320, 240, 200

    def __init__(self, threads=4, coreml=False):
        cfg = json.loads((HERE / "models" / "collision_config.json").read_text())
        self.thresholds = {95: float(cfg.get("filter_threshold_logit", cfg["threshold_logit"]))}
        if "threshold_logit_recall90" in cfg:
            self.thresholds[90] = float(cfg["threshold_logit_recall90"])
        self.recall = 95
        self.threshold = self.thresholds[95]
        self.sess = session(HERE / "models" / "collision.onnx", threads, coreml)
        self.name = self.sess.get_inputs()[0].name

    def set_recall(self, r):
        if r in self.thresholds:
            self.recall, self.threshold = r, self.thresholds[r]

    def logit(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if g.shape[:2] != (self.H, self.W):
            g = cv2.resize(g, (self.W, self.H))
        x0 = self.W // 2 - self.CROP // 2
        crop = g[self.H - self.CROP:self.H, x0:x0 + self.CROP]
        x = (crop.astype(np.float32) / 255).reshape(1, 1, self.CROP, self.CROP)
        return float(self.sess.run(None, {self.name: x})[0].ravel()[0])


class Person:
    SIZE = 640

    def __init__(self, threads=4, coreml=False, conf=0.25, iou=0.7, max_det=100, size=640):
        self.SIZE = size  # 640 = evaluated setting; person_480/320.onnx are the same weights exported smaller (faster)
        self.sess = session(HERE / "models" / ("person.onnx" if size == 640 else f"person_{size}.onnx"), threads, coreml)
        self.name = self.sess.get_inputs()[0].name
        self.conf, self.iou, self.max_det = conf, iou, max_det

    def __call__(self, frame):
        h, w = frame.shape[:2]
        r = min(self.SIZE / h, self.SIZE / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        dw, dh = (self.SIZE - nw) / 2, (self.SIZE - nh) / 2
        img = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else frame
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        x = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1))[None].astype(np.float32) / 255
        p = self.sess.run(None, {self.name: x})[0][0].T  # (8400, 5): cx, cy, w, h, score
        p = p[p[:, 4] > self.conf]
        if not len(p):
            return [], []
        xyxy = np.c_[p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2]
        keep = cv2.dnn.NMSBoxes(np.c_[xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2]].tolist(), p[:, 4].tolist(), self.conf, self.iou)
        keep = np.array(keep).ravel()[: self.max_det]
        b = xyxy[keep]
        b[:, [0, 2]] = ((b[:, [0, 2]] - left) / r).clip(0, w)
        b[:, [1, 3]] = ((b[:, [1, 3]] - top) / r).clip(0, h)
        return b.tolist(), p[keep, 4].tolist()


def draw(frame, z, thr, c_on, c_stop, boxes, confs, hits, dists, p_on, rule, stop_d, status, width=960):
    h0, w0 = frame.shape[:2]
    s = width / w0
    img = cv2.resize(frame, (width, int(round(h0 * s))))
    H = img.shape[0]
    if c_on:
        sx, sy = width / Collision.W, H / Collision.H
        x0 = Collision.W // 2 - Collision.CROP // 2
        cv2.rectangle(img, (int(x0 * sx), int((Collision.H - Collision.CROP) * sy)), (int((x0 + Collision.CROP) * sx) - 1, H - 1), (255, 255, 255), 1)
    if p_on:
        if rule == "path":
            pts = np.array([(x * width, y * H) for x, y in TRAPEZOID], np.int32)
            over = img.copy()
            cv2.fillPoly(over, [pts], (255, 255, 0))
            img = cv2.addWeighted(over, 0.18, img, 0.82, 0)
            cv2.polylines(img, [pts], True, (255, 255, 0), 2)
        for b, cf, hit, d in zip(boxes, confs, hits, dists):
            col = (0, 0, 255) if hit else (0, 215, 255)
            cv2.rectangle(img, (int(b[0] * s), int(b[1] * s)), (int(b[2] * s), int(b[3] * s)), col, 3 if rule == "distance" else 2)
            txt = f"person ~{d:.1f} m" if rule == "distance" else f"person {cf:.2f}"
            cv2.putText(img, txt, (int(b[0] * s) + 4, max(int(b[1] * s) + 24, 80)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 if rule == "distance" else 0.5, col, 2, cv2.LINE_AA)
    p_stop = p_on and any(hits)
    person_label = f"STOP - person within {stop_d:.1f} m" if rule == "distance" else "STOP - person in path"
    label = {(False, False): "PROCEED", (True, False): "STOP - collision", (False, True): person_label,
             (True, True): "STOP - collision + person"}[(c_stop, p_stop)]
    cv2.rectangle(img, (0, 0), (width, 58), (0, 0, 220) if (c_stop or p_stop) else (0, 160, 0), -1)
    cv2.putText(img, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    parts = [f"collision logit {z:+.2f} (thr {thr[0]:+.2f}, {thr[1]}% recall)"] if c_on else ["collision branch off"]
    if p_on and rule == "distance":
        parts.append(f"persons {len(boxes)}" + (f", nearest ~{min(dists):.1f} m" if dists else "") + f"  (STOP if < {stop_d:.2f} m)")
    elif p_on:
        parts.append(f"persons {len(boxes)}, in path {sum(hits)}")
    cv2.putText(img, "   ".join(parts), (10, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, H - 28), (width, H), (0, 0, 0), -1)
    cv2.putText(img, status, (10, H - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--source", type=Path, default=None, help="video file instead of the camera")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--coreml", action="store_true", help="run the person detector with CoreML (macOS); collision stays on CPU fp32")
    ap.add_argument("--no-person", action="store_true", help="start with the person branch off")
    ap.add_argument("--no-collision", action="store_true", help="start with the collision branch off")
    ap.add_argument("--person-rule", choices=["path", "distance"], default="path")
    ap.add_argument("--stop-distance", type=float, default=1.5, help="metres, for --person-rule distance")
    ap.add_argument("--hfov", type=float, default=70.0, help="camera horizontal field of view in degrees (k calibrates)")
    ap.add_argument("--calib-distance", type=float, default=2.0, help="metres to stand at when pressing k")
    ap.add_argument("--recall", type=int, choices=[95, 90], default=95, help="collision operating point (t toggles)")
    ap.add_argument("--imgsz", type=int, choices=[640, 480, 320], default=640, help="YOLO input size (320 ~3.5x faster)")
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--record-dir", type=Path, default=HERE / "recordings")
    ap.add_argument("--no-window", action="store_true", help="testing: no display, record instead")
    ap.add_argument("--frames", type=int, default=None, help="testing: stop after N frames")
    args = ap.parse_args()

    # the collision branch always runs on the CPU in fp32: its threshold was computed there; CoreML may use fp16
    col, per = Collision(args.threads, False), Person(args.threads, args.coreml, size=args.imgsz)
    print(f"collision model on {col.sess.get_providers()[0]} | person model ({args.imgsz}px) on {per.sess.get_providers()[0]}"
          + ("  (CoreML requested but not available: running on CPU)" if args.coreml and per.sess.get_providers()[0] != "CoreMLExecutionProvider" else ""))
    col.set_recall(args.recall)
    cap = cv2.VideoCapture(str(args.source)) if args.source else cv2.VideoCapture(args.camera)
    if args.source is None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise SystemExit("cannot open the camera (on macOS: allow camera access for Terminal in System Settings > Privacy & Security > Camera)")
    use_c, use_p, mirror, recording = not args.no_collision, not args.no_person, args.mirror, args.no_window
    hfov, stop_d = args.hfov, args.stop_distance
    win, writer, n, fps, last = "Safe passage - live", None, 0, 0.0, time.perf_counter()
    if not args.no_window:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if mirror:
            frame = cv2.flip(frame, 1)
        t0 = time.perf_counter()
        z = col.logit(frame)
        t1 = time.perf_counter()
        boxes, confs = per(frame) if use_p else ([], [])
        fh, fw = frame.shape[:2]
        dists = [person_distance(b, fw, fh, hfov) for b in boxes]
        if args.person_rule == "distance":
            hits = [d < stop_d for d in dists]
        else:
            hits = boxes_in_path(boxes, fw, fh, [(x * fw, y * fh) for x, y in TRAPEZOID]) if boxes else []
        t2 = time.perf_counter()
        c_stop = use_c and z >= col.threshold
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6) if n else 0.0
        last = now
        status = (f"{'LIVE camera' if args.source is None else 'video file'}  |  collision {'ON' if use_c else 'off'} "
                  f"{(t1 - t0) * 1000:.1f} ms  |  person {'ON' if use_p else 'off'} [{args.person_rule}, {args.imgsz}px{(' %.0f deg' % hfov) if args.person_rule == 'distance' else ''}] {(t2 - t1) * 1000:.1f} ms  |  {fps:4.1f} fps  |  keys c p m r f k t [ ] q")
        vis = draw(frame, z, (col.threshold, col.recall), use_c, c_stop, boxes, confs, hits, dists, use_p, args.person_rule, stop_d, status)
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
        elif k == ord("c"):
            use_c = not use_c
        elif k == ord("p"):
            use_p = not use_p
        elif k == ord("m"):
            mirror = not mirror
        elif k == ord("k"):
            if boxes:
                big = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
                hfov = hfov_for(big, frame.shape[1], args.calib_distance)
                print(f"calibrated: hfov {hfov:.1f} deg (person assumed at {args.calib_distance} m); start next time with --hfov {hfov:.1f}")
            else:
                print("calibration needs one person in view")
        elif k == ord("t"):
            col.set_recall(90 if col.recall == 95 else 95)
            print(f"collision threshold: {col.recall}% recall point, logit {col.threshold:+.2f}")
        elif k == ord("["):
            stop_d = max(0.5, stop_d - 0.25)
        elif k == ord("]"):
            stop_d += 0.25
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


if __name__ == "__main__":
    main()
