"""Frequency-domain analysis: which spatial frequencies do the collision models rely on?

Diagnostics on the test frames (no threshold or model is tuned here):
    psd          radially averaged power spectrum of safe vs collision frames
    low / high   ROC-AUC after Gaussian low-pass / high-pass filtering (DC kept) at cutoff fc
    direction    horizontal vs vertical box blur of length L; |H(f)| = |sin(pi f L) / (L sin(pi f))|
    bn_adapt     ROC-AUC after re-estimating only the BatchNorm statistics on blurred, UNLABELLED
                 validation frames. If AUC recovers, the information survived the blur and the
                 failure is (partly) a shift of activation statistics.

Example:
    python frequency.py --out runs/frequency
"""

from __future__ import annotations

import argparse
import copy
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
from metrics import save_json

CUTOFFS = [0.01, 0.02, 0.04, 0.06, 0.08, 0.12, 0.18, 0.25, 0.35]  # cycles / pixel
LENGTHS = [5, 9, 15, 21]


def radial_f(n: int = 200) -> np.ndarray:
    f = np.fft.fftfreq(n)
    return np.sqrt(f[:, None] ** 2 + f[None, :] ** 2)


def gaussian_filter_bank(X: np.ndarray, fc: float, high: bool) -> np.ndarray:
    H = np.exp(-radial_f(X.shape[1]) ** 2 / (2 * fc ** 2))
    if high:
        H = 1 - H
        H[0, 0] = 1  # keep mean brightness so only spatial structure changes
    out = np.empty_like(X)
    for i in range(0, len(X), 256):
        x = X[i:i + 256].astype(np.float32)
        out[i:i + 256] = np.clip(np.fft.ifft2(np.fft.fft2(x) * H).real, 0, 255).round().astype(np.uint8)
    return out


def box_blur(X: np.ndarray, L: int, vertical: bool) -> np.ndarray:
    k = np.ones((L, 1) if vertical else (1, L), np.float32) / L
    return np.stack([cv2.filter2D(x, -1, k, borderType=cv2.BORDER_REFLECT) for x in X])


def radial_psd(X: np.ndarray, bins: np.ndarray) -> np.ndarray:
    w = np.hanning(200)[:, None] * np.hanning(200)[None, :]
    P = np.zeros((200, 200))
    for i in range(0, len(X), 256):
        x = X[i:i + 256].astype(np.float32)
        x = (x - x.mean((1, 2), keepdims=True)) * w
        P += (np.abs(np.fft.fft2(x)) ** 2).sum(0)
    idx = np.digitize(radial_f().ravel(), bins)
    return np.array([P.ravel()[idx == i].mean() for i in range(1, len(bins))]) / len(X)


def bn_adapt(model, X: np.ndarray, dev):
    m = copy.deepcopy(model)
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.reset_running_stats()
            mod.momentum = None  # cumulative average over all batches
            mod.train()
    with torch.no_grad():
        for i in range(0, len(X), 256):
            m(torch.from_numpy(X[i:i + 256]).to(dev).unsqueeze(1).float() / 255)
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--groups", nargs="+", default=["resnet8", "resnet8_aug"])
    ap.add_argument("--out", type=Path, default=Path("runs/frequency"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sp = get_splits(args.cache, 0.15, 0)
    tr, va, te = sp["train"], sp["val"], sp["test"]
    y = te["y"]

    groups = {g: [load_model(p, dev) for p in sorted(args.runs.glob(f"{g}_s[0-9]/best.pt"))]
              for g in args.groups}
    groups = {g: m for g, m in groups.items() if m}
    hog = make_clf("svm", 0.001, 100).fit(hog_features(tr["X"], 8), tr["y"])

    def aucs(X) -> dict:
        d = {g: [float(roc_auc_score(y, predict(m, X, dev))) for m in ms] for g, ms in groups.items()}
        d["hog_svm"] = [float(roc_auc_score(y, hog.decision_function(hog_features(X, 8))))]
        return d

    res = {"low": {}, "high": {}, "direction": {}, "bn_adapt": {}, "clean": aucs(te["X"])}
    show = lambda d: " | ".join(f"{g} {np.mean(v):.3f} [{min(v):.3f},{max(v):.3f}]" for g, v in d.items())
    print("clean          ", show(res["clean"]))
    for kind in ("low", "high"):
        for fc in CUTOFFS:
            res[kind][str(fc)] = aucs(gaussian_filter_bank(te["X"], fc, kind == "high"))
            print(f"{kind:<5} fc={fc:<6}", show(res[kind][str(fc)]))
    for L in LENGTHS:
        for vert in (False, True):
            key = f"{'vertical' if vert else 'horizontal'}_{L}"
            res["direction"][key] = aucs(box_blur(te["X"], L, vert))
            print(f"{key:<15}", show(res["direction"][key]))
    for L in LENGTHS:
        Xv, Xt = box_blur(va["X"], L, False), box_blur(te["X"], L, False)
        res["bn_adapt"][str(L)] = {g: [float(roc_auc_score(y, predict(bn_adapt(m, Xv, dev), Xt, dev)))
                                       for m in ms] for g, ms in groups.items()}
        print(f"bn_adapt L={L:<4}", show(res["bn_adapt"][str(L)]))

    bins = np.linspace(0.005, 0.5, 60)
    centers = (bins[1:] + bins[:-1]) / 2
    psd = {"safe": radial_psd(tr["X"][tr["y"] == 0][::4], bins), "collision": radial_psd(tr["X"][tr["y"] == 1], bins)}
    res["psd"] = {"f": centers.tolist(), **{k: v.tolist() for k, v in psd.items()}}
    save_json(res, args.out / "frequency.json")

    fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
    for k, v in psd.items():
        ax[0].loglog(centers, v, label=k)
    ax[0].set(xlabel="spatial frequency (cycles/pixel)", ylabel="power", title="Radial PSD (train)")
    ax[0].legend()
    names = {"resnet8": "ResNet-8", "resnet8_aug": "ResNet-8 + degr. aug", "hog_svm": "HOG + SVM"}
    for a, kind in ((ax[1], "low"), (ax[2], "high")):
        for g in res["clean"]:
            v = np.array([res[kind][str(fc)][g] for fc in CUTOFFS])
            a.semilogx(CUTOFFS, v.mean(1), marker="o", label=names.get(g, g))
            a.fill_between(CUTOFFS, v.min(1), v.max(1), alpha=0.2)
        a.set(xlabel="cutoff fc (cycles/pixel)", ylabel="test ROC-AUC", ylim=(0.35, 1.0),
              title=f"{kind}-pass filtered input")
        a.grid(alpha=0.3)
    ax[1].legend(fontsize=8)
    f = np.linspace(1e-4, 0.5, 500)
    for L in LENGTHS:
        ax[3].plot(f, np.abs(np.sin(np.pi * f * L) / (L * np.sin(np.pi * f))), label=f"L={L}")
    ax[3].set(xlabel="frequency along blur (cycles/pixel)", ylabel="|H(f)|", title="Motion-blur frequency response")
    ax[3].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out / "frequency.png", dpi=150)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
