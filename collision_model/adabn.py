"""Per-place BatchNorm re-estimation (AdaBN) on the place-grouped PULP folds. No retraining, no labels.

For every trained fold checkpoint and every place in its validation and test folds:
    none    trained BN statistics
    calib   BN statistics re-estimated from the place's first sequences (>= 20% of its frames, in
            sequence order) -- the deployable version: "walk around the new place once, then run"
    place   BN statistics from all frames of the place (transductive upper bound)
All three are scored on the same frames: each place minus its calibration sequences.
The threshold (95% recall) comes from the validation places processed the same way.

Decision rule, fixed before running: AdaBN (calib) "helps" if mean PULP test AUC >= none + 0.01,
mean false-stop is lower, and the per-fold mean AUC is higher in at least 3 of 4 folds.

    python adabn.py --runs runs/pulp_joint runs/cv_resnet18_imagenet --out runs/adabn
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from backbones import load_any
from metrics import save_json, select_thresholds
from pulp_data import load_pulp
from pulp_finetune import N_FOLDS, logits

CALIB_FRAC = 0.2
VARIANTS = ("none", "calib", "place")


@torch.no_grad()
def adapt(model, X, idx, batch=256, seed=0):
    m = copy.deepcopy(model).eval()
    for b in m.modules():
        if isinstance(b, nn.modules.batchnorm._BatchNorm):
            b.reset_running_stats()
            b.momentum = None  # cumulative average over the adaptation batches
            b.train()
    g = torch.Generator(device=idx.device).manual_seed(seed)
    perm = idx[torch.randperm(len(idx), generator=g, device=idx.device)]
    for j in perm.split(batch):
        if len(j) >= 32:
            m(X[j].float().unsqueeze(1) / 255)
    return m.eval()


def split_place(m, idx):
    """idx of one place -> (calibration frames, evaluation frames), whole sequences, in sequence order."""
    seqs = np.unique(m["seq"][idx])
    n = np.array([(m["seq"][idx] == s).sum() for s in seqs])
    k = int(np.searchsorted(np.cumsum(n), CALIB_FRAC * len(idx))) + 1
    cal = np.isin(m["seq"][idx], seqs[:k])
    return idx[cal], idx[~cal]


def score_fold(model, X, m, idx, dev):
    """Logits of the evaluation frames of every place in idx, under each variant."""
    out = {v: [] for v in VARIANTS}
    ev_all = []
    T = lambda a: torch.from_numpy(a).to(dev)
    for p in sorted(set(m["group"][idx].tolist())):
        pi = idx[m["group"][idx] == p]
        cal, ev = split_place(m, pi)
        ev_all.append(ev)
        out["none"].append(logits(model, X, T(ev)))
        out["calib"].append(logits(adapt(model, X, T(cal)), X, T(ev)))
        out["place"].append(logits(adapt(model, X, T(pi)), X, T(ev)))
    ev_all = np.concatenate(ev_all)
    return ev_all, {v: np.concatenate(z) for v, z in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", type=Path, default=Path("runs/adabn"))
    args = ap.parse_args()
    dev = torch.device("cuda")
    Xn, m = load_pulp(Path("cache_pulp"))
    X = torch.from_numpy(np.asarray(Xn)).to(dev)
    fold = np.where(m["keep"], m["fold"], -1)
    rows = []
    for run in args.runs:
        for seed in args.seeds:
            for k in range(N_FOLDS):
                ck = run / f"joint_s{seed}_f{k}.pt"
                if not ck.exists():
                    continue
                model = load_any(ck, dev)
                ev_v, zv = score_fold(model, X, m, np.where(fold == (k + 1) % N_FOLDS)[0], dev)
                ev_t, zt = score_fold(model, X, m, np.where(fold == k)[0], dev)
                yv, yt = m["y"][ev_v], m["y"][ev_t]
                for v in VARIANTS:
                    tau = select_thresholds(yv, zv[v], 0.95, 0.0)["safety"]
                    pos = np.sort(zt[v][yt == 1])
                    g = m["group"][ev_t]
                    within = [roc_auc_score(yt[g == p], zt[v][g == p]) for p in set(g.tolist()) if 0 < yt[g == p].mean() < 1]
                    rows.append({"run": run.name, "seed": seed, "fold": k, "variant": v,
                                 "auc": float(roc_auc_score(yt, zt[v])), "auc_within_place": float(np.mean(within)), "fp": float((zt[v][yt == 1] < tau).mean()),
                                 "fs": float((zt[v][yt == 0] >= tau).mean()),
                                 "fs_oracle95": float((zt[v][yt == 0] >= pos[int(0.05 * len(pos))]).mean()),
                                 "n_eval": int(len(yt))})
                print(f"{run.name} s{seed} f{k} " + "  ".join(
                    f"{r['variant']} AUC {r['auc']:.3f} FP {r['fp']:.3f} FS {r['fs']:.3f}" for r in rows[-3:]), flush=True)
                save_json(rows, args.out / "adabn.json")

    print("\nmean over seeds x folds; per-fold AUC diff vs none")
    for run in args.runs:
        R = [r for r in rows if r["run"] == run.name]
        if not R:
            continue
        fm = lambda v, key, f: np.mean([r[key] for r in R if r["variant"] == v and r["fold"] == f])
        for v in VARIANTS:
            M = {key: np.mean([r[key] for r in R if r["variant"] == v]) for key in ("auc", "auc_within_place", "fp", "fs", "fs_oracle95")}
            d = [fm(v, "auc", f) - fm("none", "auc", f) for f in range(N_FOLDS)]
            print(f"{run.name:<24}{v:<6} AUC {M['auc']:.3f} within-place {M['auc_within_place']:.3f} FP {M['fp']:.3f} FS {M['fs']:.3f} "
                  f"FS(oracle thr) {M['fs_oracle95']:.3f}  dAUC per fold {np.round(d, 3).tolist()}")
        d = [fm("calib", "auc", f) - fm("none", "auc", f) for f in range(N_FOLDS)]
        fs = [np.mean([r["fs"] for r in R if r["variant"] == v]) for v in ("none", "calib")]
        ok = np.mean(d) >= 0.01 and fs[1] < fs[0] and sum(x > 0 for x in d) >= 3
        print(f"{run.name:<24}DECISION (calib): {'helps' if ok else 'does not help'}")


if __name__ == "__main__":
    main()
