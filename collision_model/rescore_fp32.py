"""Re-score saved fold checkpoints (runs/<run>/joint_s{seed}_f{fold}.pt) in strict fp32, no retraining.

Same quantities and thresholds (95% recall on the validation places) as pulp_joint.py / pretrained_cv.py.
Used for the ResNet-8 joint baseline, whose original scores were computed with cuDNN TF32 on.

    python rescore_fp32.py --run runs/pulp_joint --out runs/pulp_joint/results_fp32.json
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from backbones import load_any
from dronet_data import get_splits
from metrics import save_json, select_thresholds
from pulp_data import load_pulp
from pulp_finetune import N_FOLDS, logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    dev = torch.device("cuda")
    Xn, m = load_pulp(Path("cache_pulp"))
    X, yn = torch.from_numpy(np.asarray(Xn)).to(dev), m["y"]
    sp = get_splits(Path("cache"), 0.15, 0)
    D = {s: (torch.from_numpy(sp[s]["X"]).to(dev), sp[s]["y"]) for s in ("val", "test")}
    fold = np.where(m["keep"], m["fold"], -1)
    T = lambda a: torch.from_numpy(a).to(dev)
    allz = lambda model, s: logits(model, D[s][0], torch.arange(len(D[s][0]), device=dev))
    res = []
    for seed in args.seeds:
        for k in range(N_FOLDS):
            model = load_any(args.run / f"joint_s{seed}_f{k}.pt", dev)
            te, va = np.where(fold == k)[0], np.where(fold == (k + 1) % N_FOLDS)[0]
            zv, zt = logits(model, X, T(va)), logits(model, X, T(te))
            dzv, dzt = allz(model, "val"), allz(model, "test")
            tau = select_thresholds(yn[va], zv, 0.95, 0.0)["safety"]
            yt, dy = yn[te], D["test"][1]
            r = {"seed": seed, "fold": k, "cond": "joint", "scored": "strict fp32",
                 "pulp_auc": roc_auc_score(yt, zt), "pulp_fp": (zt[yt == 1] < tau).mean(), "pulp_fs": (zt[yt == 0] >= tau).mean(),
                 "dronet_val_auc": roc_auc_score(D["val"][1], dzv), "dronet_test_auc": roc_auc_score(dy, dzt),
                 "dronet_fp_at_pulp_tau": (dzt[dy == 1] < tau).mean(), "dronet_fs_at_pulp_tau": (dzt[dy == 0] >= tau).mean(),
                 "pulp_val_auc": roc_auc_score(yn[va], zv), "tau": tau}
            res.append({a: (float(b) if isinstance(b, (float, np.floating)) else b) for a, b in r.items()})
    save_json(res, args.out)
    for key in ("pulp_auc", "pulp_fp", "pulp_fs", "dronet_val_auc", "dronet_test_auc"):
        print(f"{key:<16} {np.mean([r[key] for r in res]):.3f}")


if __name__ == "__main__":
    main()
