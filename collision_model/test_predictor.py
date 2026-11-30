"""Checks that the deployable predictor reproduces the evaluated model, and that the filters behave.

1. raw DroNet test images, read in grey -> predictor preprocessing == training cache (bit-exact), and
   predictor logits == evaluate.py logits (runs/<final>/eval/scores.npz) with no decision flips.
2. the same images read as BGR (what a camera / video gives): pixel and logit differences, decision flips.
3. filters: raw is the identity; hold never lowers the score and never exceeds the window max; ema
   starts at the first logit; a gap > RESET_GAP_S resets.
4. command line on a short video built from one DroNet test experiment (mp4 compression changes pixels).

    # Run evaluate.py first to generate the reference scores.
    python test_predictor.py --dronet-root ../data/collision_dataset --reference runs/mobile_fixed/scores.npz
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

import filters
from dronet_data import find_split_dir, index_split, load_cache
from predictor import CollisionPredictor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dronet-root", type=Path, default=Path("../data/collision_dataset"))
    ap.add_argument("--model-dir", type=Path, default=Path("runs/final_mnv3s_fp32"))
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--reference", type=Path, help="evaluate.py scores.npz for the same checkpoint and test split")
    ap.add_argument("--out", type=Path, default=Path("runs/predictor_test"))
    args = ap.parse_args()
    cp = CollisionPredictor(args.model_dir)
    thr = cp.threshold

    # 1 + 2: every DroNet test image, grey and BGR reads
    te = load_cache(args.cache, "testing")
    paths = [p for _, imgs, _ in index_split(find_split_dir(args.dronet_root, "testing")) for p in imgs]
    assert len(paths) == len(te["X"]), (len(paths), len(te["X"]))
    ref = np.load(args.reference or args.model_dir / "eval" / "scores.npz")["test"]
    assert len(ref) == len(paths) and cp.filter_spec == "raw"
    zg, zc, px_exact, px_max = [], [], 0, 0
    for p, x in zip(paths, te["X"]):
        g = cp.preprocess(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE))
        c = cp.preprocess(cv2.imread(str(p), cv2.IMREAD_COLOR))
        px_exact += int(np.array_equal(g, x))
        px_max = max(px_max, int(np.abs(c.astype(int) - x).max()))
        zg.append(cp.logit_of_crop(g)); zc.append(cp.logit_of_crop(c))
    zg, zc = np.array(zg), np.array(zc)
    print(f"[1] grey read: {px_exact}/{len(paths)} crops identical to the cache; "
          f"max |logit - evaluate.py| {np.abs(zg - ref).max():.2e}; decision flips {int(((zg >= thr) != (ref >= thr)).sum())}")
    assert px_exact == len(paths) and int(((zg >= thr) != (ref >= thr)).sum()) == 0
    print(f"[2] BGR read : max pixel diff {px_max} grey levels; max |logit diff| {np.abs(zc - ref).max():.3f}, "
          f"mean {np.abs(zc - ref).mean():.4f}; decision flips {int(((zc >= thr) != (ref >= thr)).sum())}/{len(ref)}")
    assert np.array_equal(zc >= thr, ref >= thr)

    # 3: filter properties on random sequences with irregular timing
    rng = np.random.default_rng(0)
    z = rng.normal(0, 5, 400)
    t = np.cumsum(rng.uniform(0.02, 0.08, 400)); t[200:] += 1.0  # one gap > RESET_GAP_S
    segs = [np.arange(400)]
    assert np.array_equal(filters.apply("raw", z, t, segs), z)
    for T in (0.1, 0.5):
        h = filters.apply(f"hold:{T}", z, t, segs)
        brute = np.array([z[(t > t[i] - T) & (t <= t[i]) & ((t >= t[200]) == (t[i] >= t[200]))].max() for i in range(400)])
        assert np.all(h >= z) and np.allclose(h, brute), T
    e = filters.apply("ema:0.2", z, t, segs)
    assert e[0] == z[0] and e[200] == z[200]  # reset after the gap
    print("[3] filters: raw identity, hold == brute-force window max (with reset), ema start/reset OK")

    # 4: command line on a video made from one test experiment
    args.out.mkdir(parents=True, exist_ok=True)
    name = "GOPR0255"
    e_id = int(np.where(te["names"] == name)[0][0])
    idx = np.where(te["exp"] == e_id)[0][np.argsort(te["frame"][te["exp"] == e_id])]
    first = cv2.imread(str(paths[idx[0]]), cv2.IMREAD_COLOR)
    vid = args.out / f"{name}.mp4"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 20, first.shape[1::-1])
    for i in idx:
        vw.write(cv2.imread(str(paths[i]), cv2.IMREAD_COLOR))
    vw.release()
    subprocess.run([sys.executable, str(Path(__file__).with_name("predictor.py")), "--model-dir", str(args.model_dir),
                    "--input", str(vid), "--out", str(args.out / name), "--overlay"],
                   check=True, stdout=subprocess.DEVNULL)
    with open(args.out / name / "predictions.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    zv = np.array([float(r["logit"]) for r in rows])
    assert len(rows) == len(idx), (len(rows), len(idx))
    assert np.array_equal([r["stop"] == "True" for r in rows], ref[idx] >= thr)
    assert all(float(r["score"]) == float(r["logit"]) and float(r["threshold"]) == thr for r in rows)
    overlay = cv2.VideoCapture(str(args.out / name / "overlay.mp4"))
    n_overlay = 0
    while overlay.read()[0]:
        n_overlay += 1
    overlay.release()
    assert n_overlay == len(rows)
    print(f"[4] CLI on {name}.mp4: {len(rows)} frames; vs evaluate.py: max |logit diff| {np.abs(zv - ref[idx]).max():.3f}, "
          f"decision flips {int(((zv >= thr) != (ref[idx] >= thr)).sum())}; overlay -> {args.out / name / 'overlay.mp4'}")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
