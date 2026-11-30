"""Causal temporal filtering of per-frame logits on PULP-Dronet v3 (continuous video).

Filters (all online: frame t uses frames <= t only):
    raw   no filtering
    ema   exponential moving average of the logit; alpha chosen on validation places
    hmm   2-state HMM (safe / danger), Gaussian emissions on the logit, forward algorithm.
          Transitions and emissions are counted from labelled VALIDATION sequences.

For every filter the threshold is the highest one with >= 95% recall on validation, so filters are
compared at the same nominal operating point. Reported on the held-out test places:
    false-proceed / false-stop, decision flips per minute, and the delay (s) from a 0->1 label change
    to the first STOP (episodes already in STOP at onset count as 0; never detected are counted apart).

Sequences are cut where the gap between frames exceeds 500 ms. Ticks are treated as milliseconds
(state rows logged at ~100 Hz are ~10 ticks apart).

Example:
    python hmm_filter.py --logits runs/pulp_finetune/logits.npz --cond finetune
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from metrics import save_json, select_thresholds
from pulp_data import load_pulp

ALPHAS = [0.1, 0.2, 0.3, 0.5, 0.7]


def segments(seq, t):
    o = np.lexsort((t, seq))
    cut = np.where((np.diff(seq[o]) != 0) | (np.diff(t[o]) > 500))[0] + 1
    return np.split(o, cut)


def ema(z, segs, a):
    out = np.empty_like(z)
    for s in segs:
        p = z[s[0]]
        for i in s:
            p = a * z[i] + (1 - a) * p
            out[i] = p
    return out


def fit_hmm(z, y, segs):
    A = np.ones((2, 2))  # add-one smoothing
    for s in segs:
        np.add.at(A, (y[s[:-1]].astype(int), y[s[1:]].astype(int)), 1)
    A /= A.sum(1, keepdims=True)
    mu = np.array([z[y == c].mean() for c in (0, 1)])
    sd = np.array([z[y == c].std() for c in (0, 1)])
    return A, mu, sd, np.array([1 - y.mean(), y.mean()])


def hmm_forward(z, segs, par):
    """Log posterior odds of 'danger' given z_1..z_t."""
    A, mu, sd, pi = par
    ll = -0.5 * ((z[:, None] - mu) / sd) ** 2 - np.log(sd)
    out = np.empty(len(z))
    for s in segs:
        b = np.log(pi)
        for n, i in enumerate(s):
            if n:
                b = np.logaddexp(b[0] + np.log(A[0]), b[1] + np.log(A[1]))
            b = b + ll[i]
            b = b - np.logaddexp(*b)
            out[i] = b[1] - b[0]
    return out


def evaluate(s, y, t, segs, thr):
    stop = s >= thr
    flips, minutes, delays, missed = 0, 0.0, [], 0
    for g in segs:
        flips += int((np.diff(stop[g].astype(int)) != 0).sum())
        minutes += (t[g[-1]] - t[g[0]]) / 6e4
        for k in np.where(np.diff(y[g].astype(int)) == 1)[0] + 1:
            end = k
            while end < len(g) and y[g[end]] == 1:
                end += 1
            hit = np.where(stop[g[k:end]])[0]
            if len(hit):
                delays.append((t[g[k + hit[0]]] - t[g[k]]) / 1000)
            else:
                missed += 1
    d = np.array(delays)
    return {"false_proceed": float(1 - stop[y == 1].mean()), "false_stop": float(stop[y == 0].mean()),
            "flips_per_min": flips / minutes, "episodes": len(d) + missed, "missed": missed,
            "delay_mean_s": float(d.mean()), "delay_p90_s": float(np.percentile(d, 90))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pulp", type=Path, default=Path("cache_pulp"))
    ap.add_argument("--logits", type=Path, default=Path("runs/pulp_finetune/logits.npz"))
    ap.add_argument("--cond", default="finetune")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", type=Path, default=Path("runs/hmm"))
    args = ap.parse_args()
    m = load_pulp(args.pulp)[1]
    L = np.load(args.logits)
    fold = np.where(m["keep"], m["fold"], -1)
    rows = []
    for seed in args.seeds:
        for k in range(4):
            va, te = np.where(fold == (k + 1) % 4)[0], np.where(fold == k)[0]
            zv, zt = (L[f"{args.cond}_s{seed}_f{k}_{p}"].astype(float) for p in ("val", "test"))
            yv, yt = m["y"][va], m["y"][te]
            sv, st = segments(m["seq"][va], m["t"][va]), segments(m["seq"][te], m["t"][te])
            thr = lambda s: select_thresholds(yv, s, 0.95, 0.0)["safety"]
            fs = lambda s: (s[yv == 0] >= thr(s)).mean()
            a = min(ALPHAS, key=lambda q: fs(ema(zv, sv, q)))
            par = fit_hmm(zv, yv, sv)
            cand = {"raw": (zv, zt), "ema": (ema(zv, sv, a), ema(zt, st, a)),
                    "hmm": (hmm_forward(zv, sv, par), hmm_forward(zt, st, par))}
            for name, (v, q) in cand.items():
                rows.append({"seed": seed, "fold": k, "filter": name, "alpha": a if name == "ema" else None,
                             "stay": par[0].diagonal().tolist() if name == "hmm" else None,
                             **evaluate(q, yt, m["t"][te], st, thr(v))})
    save_json(rows, args.out / f"{args.cond}.json")
    keys = ["false_proceed", "false_stop", "flips_per_min", "missed", "delay_mean_s", "delay_p90_s"]
    print(f"{args.cond}: mean over {len(args.seeds)} seeds x 4 folds")
    for f in ("raw", "ema", "hmm"):
        R = [r for r in rows if r["filter"] == f]
        print(f"{f:<5}" + "  ".join(f"{k} {np.mean([r[k] for r in R]):.3f}" for k in keys) +
              f"  episodes/run {np.mean([r['episodes'] for r in R]):.0f}")


if __name__ == "__main__":
    main()
