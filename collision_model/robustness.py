"""Robustness of the collision models to signal degradations (test set only, no retraining).

Each degradation is applied to the 200x200 grayscale test crops at increasing severity:
    motion_blur : horizontal box kernel of length L pixels (camera panning / turning)
    noise       : additive Gaussian noise, sigma in 8-bit intensity units (sensor noise)
    low_light   : intensities scaled by a factor f, then re-quantized to 8 bit (underexposure)
    jpeg        : JPEG re-compression at quality q (bandwidth-limited video links)

Every model keeps the threshold it chose on the CLEAN validation set, as a deployed
system would; we report test ROC-AUC (threshold-free) and the false-proceed / false-stop
rates at that fixed threshold.

Example:
    python robustness.py --cache cache --out runs/robustness
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from baseline_classical import hog_features, make_clf
from dronet_data import get_splits
from evaluate import load_model, predict
from metrics import binary_metrics, save_json, select_thresholds

LEVELS = {
    "motion_blur": [1, 5, 9, 15, 21],
    "noise": [0, 5, 10, 20, 30],
    "low_light": [1.0, 0.6, 0.4, 0.25, 0.15],
    "jpeg": [100, 50, 30, 15, 8],
}
LABELS = {"motion_blur": "kernel length (px)", "noise": "noise sigma (8-bit)",
          "low_light": "brightness factor", "jpeg": "JPEG quality"}


def degrade(X: np.ndarray, kind: str, level, seed: int = 0) -> np.ndarray:
    if kind == "motion_blur":
        if level <= 1:
            return X
        k = np.ones((1, level), np.float32) / level
        return np.stack([cv2.filter2D(x, -1, k, borderType=cv2.BORDER_REFLECT) for x in X])
    if kind == "noise":
        if level == 0:
            return X
        rng = np.random.default_rng(seed)
        return np.clip(X + rng.normal(0, level, X.shape), 0, 255).astype(np.uint8)
    if kind == "low_light":
        return np.round(X.astype(np.float32) * level).astype(np.uint8)
    if kind == "jpeg":
        if level >= 100:
            return X
        out = []
        for x in X:
            ok, buf = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, int(level)])
            out.append(cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE))
        return np.stack(out)
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("runs/robustness"))
    ap.add_argument("--target-recall", type=float, default=0.95)
    ap.add_argument("--hog-C", type=float, default=0.001, help="best C from baseline_classical")
    ap.add_argument("--n-jobs", type=int, default=8)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sp = get_splits(args.cache, 0.15, 0)
    tr, va, te = sp["train"], sp["val"], sp["test"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- models: every CNN checkpoint with its clean-validation safety threshold
    scorers = {}
    for ckpt in sorted(args.runs.glob("resnet8*_s*/best.pt")):
        rep = json.loads((ckpt.parent / "eval" / "report.json").read_text())
        model = load_model(ckpt, dev)
        thr = rep["test_at_threshold"]["safety"]["threshold"]
        scorers[ckpt.parent.name] = (lambda X, m=model: predict(m, X, dev), thr)

    # --- HOG + linear SVM, refit with the C selected earlier
    print("fitting HOG + linear SVM ...")
    hog_clf = make_clf("svm", args.hog_C, 100).fit(hog_features(tr["X"], args.n_jobs), tr["y"])
    hog_thr = select_thresholds(va["y"], hog_clf.decision_function(hog_features(va["X"], args.n_jobs)),
                                args.target_recall, 0.0)["safety"]
    scorers["hog_svm"] = (lambda X: hog_clf.decision_function(hog_features(X, args.n_jobs)), hog_thr)

    results = {}
    for kind, levels in LEVELS.items():
        results[kind] = {}
        for level in levels:
            Xd = degrade(te["X"], kind, level)
            row = {}
            for name, (fn, thr) in scorers.items():
                s = fn(Xd)
                m = binary_metrics(te["y"], s, thr)
                row[name] = {"auc": float(roc_auc_score(te["y"], s)),
                             "false_proceed": m["false_proceed_rate"],
                             "false_stop": m["false_stop_rate"]}
            results[kind][str(level)] = row
            cnn = [v["auc"] for k, v in row.items() if k.startswith("resnet8_s")]
            print(f"{kind:<12} {str(level):>5} | ResNet-8 AUC {np.mean(cnn):.3f} | "
                  f"HOG AUC {row['hog_svm']['auc']:.3f}")
    save_json(results, args.out / "robustness.json")
    plot(results, args.out)


def plot(results: dict, out: Path) -> None:
    groups = {"ResNet-8": "resnet8_s", "ResNet-8 + hard mining": "resnet8_hm_s", "HOG + SVM": "hog_svm"}
    for metric, ylabel in [("auc", "test ROC-AUC"), ("false_proceed", "false-proceed rate"),
                           ("false_stop", "false-stop rate")]:
        fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
        for ax, (kind, by_level) in zip(axes, results.items()):
            levels = list(by_level)
            x = np.arange(len(levels))
            for label, prefix in groups.items():
                vals = np.array([[v[metric] for k, v in by_level[l].items() if k.startswith(prefix)]
                                 for l in levels])
                if vals.size == 0:
                    continue
                mean = vals.mean(1)
                ax.plot(x, mean, marker="o", label=label)
                if vals.shape[1] > 1:
                    ax.fill_between(x, vals.min(1), vals.max(1), alpha=0.2)
            ax.set_xticks(x, levels)
            ax.set(title=kind.replace("_", " "), xlabel=LABELS[kind])
            ax.grid(alpha=0.3)
        axes[0].set_ylabel(ylabel)
        axes[-1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"robustness_{metric}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
