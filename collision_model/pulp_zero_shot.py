"""Zero-shot external test: DroNet-trained models and thresholds applied unchanged to PULP-Dronet v3.

Caveat on semantics: DroNet labels "very close to an obstacle" (bicycle, outdoors); PULP-Dronet labels
"obstacle in the line of sight and closer than 2 m" (nano-drone, mostly indoors, often a pedestrian).
ROC-AUC therefore measures cross-dataset ranking; error rates at the DroNet threshold measure whether
the operating point transfers.

Example:
    python pulp_zero_shot.py --pulp cache_pulp --out runs/pulp_zero_shot
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from baseline_classical import hog_features, make_clf
from dronet_data import get_splits
from evaluate import load_model, predict
from metrics import save_json, select_thresholds
from pulp_data import load_pulp


def cluster_ci(y, s, seq, n=300, seed=0):
    """95% CI of the AUC, resampling whole sequences (frames are strongly correlated)."""
    rng = np.random.default_rng(seed)
    ids = np.unique(seq)
    idx = {i: np.where(seq == i)[0] for i in ids}
    v = []
    for _ in range(n):
        k = np.concatenate([idx[i] for i in rng.choice(ids, len(ids))])
        if 0 < y[k].mean() < 1:
            v.append(roc_auc_score(y[k], s[k]))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def summarize(y, s, thr, seq=None):
    r = {"n": int(len(y)), "pos": float(y.mean()), "false_proceed": float((s[y == 1] < thr).mean()) if y.any() else None,
         "false_stop": float((s[y == 0] >= thr).mean()) if (y == 0).any() else None}
    r["auc"] = float(roc_auc_score(y, s)) if 0 < y.mean() < 1 else None
    if seq is not None and r["auc"] is not None:
        r["auc_ci"] = cluster_ci(y, s, seq)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--pulp", type=Path, default=Path("cache_pulp"))
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--patterns", nargs="+", default=["resnet8_s[0-9]", "resnet8_aug_s[0-9]"])
    ap.add_argument("--out", type=Path, default=Path("runs/pulp_zero_shot"))
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, m = load_pulp(args.pulp)
    k = np.where(m["keep"])[0]
    X, m = np.asarray(X[k]), {a: (v[k] if len(v) == len(m["keep"]) else v) for a, v in m.items()}
    y = m["y"]
    sp = get_splits(args.cache, 0.15, 0)
    va, tr = sp["val"], sp["train"]

    scores, thr = {}, {}
    for pat in args.patterns:
        for ck in sorted(args.runs.glob(f"{pat}/best.pt")):
            mdl = load_model(ck, dev)
            n = ck.parent.name
            scores[n] = predict(mdl, X, dev)
            thr[n] = select_thresholds(va["y"], predict(mdl, va["X"], dev), 0.95, 0.0)["safety"]
    ref = args.runs / "dronet_keras/dronet_keras.pt"
    if ref.exists():
        scores["dronet_keras"], thr["dronet_keras"] = predict(load_model(ref, dev), X, dev), 0.0
    hog = make_clf("svm", 0.001, 100).fit(hog_features(tr["X"], 8), tr["y"])
    scores["hog_svm"] = hog.decision_function(hog_features(X, 8))
    thr["hog_svm"] = select_thresholds(va["y"], hog.decision_function(hog_features(va["X"], 8)), 0.95, 0.0)["safety"]

    res = {}
    cond = {"all": np.ones(len(y), bool)}
    for key in ("scenario", "light", "obstacles", "height"):
        for v in sorted(set(m[key].tolist())):
            cond[f"{key}={v}"] = m[key] == v
    for n, s in scores.items():
        res[n] = {c: summarize(y[b], s[b], thr[n], m["seq"][b] if c == "all" else None) for c, b in cond.items()}
        per = [roc_auc_score(y[g], s[g]) for g in (m["group"] == p for p in set(m["group"].tolist()))
               if 0.02 < y[g].mean() < 0.98]
        res[n]["all"]["auc_within_place_mean"] = float(np.mean(per))
    save_json(res, args.out / "zero_shot.json")
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "scores.npz", **scores)

    for n, r in res.items():
        a = r["all"]
        print(f"{n:<16} AUC {a['auc']:.3f} CI[{a['auc_ci'][0]:.3f},{a['auc_ci'][1]:.3f}] within-place "
              f"{a['auc_within_place_mean']:.3f} | false-proceed {a['false_proceed']:.3f} false-stop {a['false_stop']:.3f}")
    print(f"\n{'condition':<24}{'n':>7}{'pos':>6} | AUC / false-proceed / false-stop")
    fams = {"resnet8": "resnet8_s", "resnet8_aug": "resnet8_aug_s", "hog": "hog_svm"}
    f = lambda v: "  -  " if any(x is None for x in v) else f"{np.mean(v):.3f}"
    for c in cond:
        row = next(iter(res.values()))[c]
        cells = []
        for fam, pre in fams.items():
            rs = [r[c] for n, r in res.items() if n.startswith(pre)]
            if rs:
                cells.append(f"{fam} {f([q['auc'] for q in rs])}/{f([q['false_proceed'] for q in rs])}/{f([q['false_stop'] for q in rs])}")
        print(f"{c:<24}{row['n']:>7}{row['pos']:>6.2f} | " + "   ".join(cells))


if __name__ == "__main__":
    main()
