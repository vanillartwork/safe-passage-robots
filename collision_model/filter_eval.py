"""Which temporal filter should the deployed collision model use? Place-grouped PULP CV logits, 3 seeds x 4 folds.

Candidates (filters.TemporalFilter, time constants in seconds):
    raw, ema:{0.05,0.1,0.2,0.3,0.5}, hold:{0.1,0.2,0.3,0.5,1.0}
    hmm (2-state forward filter from hmm_filter.py) is reported for reference only: its transition
    probabilities are per PULP frame (~24 fps), so it does not carry over to another frame rate.
Every candidate gets its own threshold: the highest with >= 95% recall on the validation places.

Decision rule, fixed before running:
  1. per run, per family, the parameter is chosen on the VALIDATION places: fewest flips/min among
     parameters whose validation false-stop is <= raw validation false-stop + 0.03 (else the smallest);
  2. a family is adopted if, averaged over the 12 runs on the TEST places, it has
     flips/min <= 0.5 x raw, false-proceed <= raw + 0.01, missed episodes <= raw, mean delay <= raw + 0.2 s;
     if both qualify, the one with fewer flips/min; if neither, deploy raw.
  3. the final model's parameter and threshold are chosen by rule 1 on its own selection fold (fold 3),
     from ONNX Runtime CPU logits, and written to <final>/config.json ("filter", "filter_threshold_logit").
The CV test places are used to choose the family (as they were to choose the backbone): not an independent test.

    python filter_eval.py --logits runs/cv_mnv3s_imagenet_fp32/logits.npz --final runs/final_mnv3s_fp32
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import filters
from hmm_filter import evaluate, fit_hmm, hmm_forward, segments
from metrics import save_json, select_thresholds
from pulp_data import load_pulp

PARAMS = {"ema": [0.05, 0.1, 0.2, 0.3, 0.5], "hold": [0.1, 0.2, 0.3, 0.5, 1.0]}
FS_SLACK, FLIP_RATIO, FP_SLACK, DELAY_SLACK = 0.03, 0.5, 0.01, 0.2


def thr95(y, s):
    return select_thresholds(y, s, 0.95, 0.0)["safety"]


def choose(zv, yv, tv, sv):
    """Rule 1 on one validation set -> ({family: spec}, {spec: (threshold, val metrics)})."""
    cand = {"raw": None, **{f"{k}:{p}": None for k, ps in PARAMS.items() for p in ps}}
    for spec in cand:
        s = filters.apply(spec, zv, tv, sv)
        th = thr95(yv, s)
        cand[spec] = (th, evaluate(s, yv, tv * 1000, sv, th))
    raw_fs = cand["raw"][1]["false_stop"]
    pick = {}
    for fam, ps in PARAMS.items():
        ok = [f"{fam}:{p}" for p in ps if cand[f"{fam}:{p}"][1]["false_stop"] <= raw_fs + FS_SLACK]
        pick[fam] = min(ok, key=lambda s: cand[s][1]["flips_per_min"]) if ok else f"{fam}:{ps[0]}"
    return pick, cand


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits", type=Path, default=Path("runs/cv_mnv3s_imagenet_fp32/logits.npz"))
    ap.add_argument("--cond", default="joint")
    ap.add_argument("--final", type=Path, default=Path("runs/final_mnv3s_fp32"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", type=Path, default=Path("runs/filters_mnv3s_fp32"))
    args = ap.parse_args()
    Xn, m = load_pulp(Path("cache_pulp"))
    L = np.load(args.logits)
    fold = np.where(m["keep"], m["fold"], -1)
    rows = []
    for seed in args.seeds:
        for k in range(4):
            va, te = np.where(fold == (k + 1) % 4)[0], np.where(fold == k)[0]
            zv, zt = (L[f"{args.cond}_s{seed}_f{k}_{p}"].astype(float) for p in ("val", "test"))
            yv, yt, tv, tt = m["y"][va], m["y"][te], m["t"][va] / 1000, m["t"][te] / 1000
            sv, st = segments(m["seq"][va], m["t"][va]), segments(m["seq"][te], m["t"][te])
            pick, cand = choose(zv, yv, tv, sv)
            for fam, spec in [("raw", "raw"), *pick.items()]:
                s = filters.apply(spec, zt, tt, st)
                rows.append({"seed": seed, "fold": k, "family": fam, "spec": spec, "val": cand[spec][1],
                             **evaluate(s, yt, tt * 1000, st, cand[spec][0])})
            par = fit_hmm(zv, yv, sv)
            rows.append({"seed": seed, "fold": k, "family": "hmm", "spec": "hmm",
                         **evaluate(hmm_forward(zt, st, par), yt, tt * 1000, st, thr95(yv, hmm_forward(zv, sv, par)))})
            print(f"s{seed} f{k} " + "  ".join(f"{r['spec']}: flips {r['flips_per_min']:.0f}/min FP {r['false_proceed']:.3f} "
                                              f"FS {r['false_stop']:.3f}" for r in rows[-4:]), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    save_json(rows, args.out / "filters.json")

    keys = ["false_proceed", "false_stop", "flips_per_min", "missed", "episodes", "delay_mean_s", "delay_p90_s"]
    M = {f: {q: float(np.mean([r[q] for r in rows if r["family"] == f])) for q in keys} for f in ("raw", "ema", "hold", "hmm")}
    print("\nTEST places, mean over runs (parameters chosen on validation places per run)")
    for f, v in M.items():
        specs = sorted({r["spec"] for r in rows if r["family"] == f})
        print(f"{f:<5} " + "  ".join(f"{q} {v[q]:.3f}" for q in keys) + f"  | chosen: {specs}")
    r0 = M["raw"]
    ok = [f for f in ("ema", "hold") if M[f]["flips_per_min"] <= FLIP_RATIO * r0["flips_per_min"]
          and M[f]["false_proceed"] <= r0["false_proceed"] + FP_SLACK and M[f]["missed"] <= r0["missed"]
          and M[f]["delay_mean_s"] <= r0["delay_mean_s"] + DELAY_SLACK]
    fam = min(ok, key=lambda f: M[f]["flips_per_min"]) if ok else "raw"
    print(f"qualifying families: {ok} -> DECISION: deploy {fam}")

    # rule 3: the final model, on its own selection fold, from the deployment engine's logits
    cfg_path = args.final / "config.json"
    cfg = json.loads(cfg_path.read_text())
    va = np.where(fold == cfg["select_fold"])[0]
    cache = args.final / "select_fold_logits_ort.npy"
    if not cache.exists():
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.add_session_config_entry("session.set_denormal_as_zero", "1")
        sess = ort.InferenceSession(str(args.final / "final.onnx"), so, providers=["CPUExecutionProvider"])
        np.save(cache, np.array([float(sess.run(None, {"image": (Xn[i][None, None] / 255.).astype(np.float32)})[0].ravel()[0])
                                 for i in va], np.float32))
    zv = np.load(cache).astype(float)
    yv, tv, sv = m["y"][va], m["t"][va] / 1000, segments(m["seq"][va], m["t"][va])
    assert abs(thr95(yv, zv) - cfg["threshold_logit"]) < 1e-6, "cached ORT logits do not reproduce the deployed threshold"
    pick, cand = choose(zv, yv, tv, sv)
    spec = "raw" if fam == "raw" else pick[fam]
    for s_ in ("raw", spec):
        print(f"final model, selection fold {cfg['select_fold']} (optimistic): {s_:<9} thr {cand[s_][0]:.3f} " +
              "  ".join(f"{q} {cand[s_][1][q]:.3f}" for q in keys))
    cfg.update({"filter": spec, "filter_threshold_logit": float(cand[spec][0]),
                "filter_note": "causal filter on the logit (filters.TemporalFilter); STOP if filtered score >= "
                               "filter_threshold_logit. Chosen by filter_eval.py."})
    cfg_path.write_text(json.dumps(cfg, indent=2))
    save_json({"cv_test_means": M, "decision": fam, "final_spec": spec,
               "final_selection_fold": {s_: {"threshold": cand[s_][0], **cand[s_][1]} for s_ in cand}}, args.out / "summary.json")
    print(f"wrote filter {spec} -> {cfg_path}")


if __name__ == "__main__":
    main()
