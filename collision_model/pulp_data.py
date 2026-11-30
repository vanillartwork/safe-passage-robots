"""Prepare the PULP-Dronet v3 dataset (Zenodo 13348430, CC BY-NC-SA 4.0) for our pipeline.

The released labels are kept as they are. What has to be handled is the split and the metadata:

* The official train/valid/test partition is made frame by frame INSIDE each sequence (304 of 309
  sequences contain all three), at ~20 frames/s. Neighbouring frames therefore leak from train to
  test, and part of the test partition was removed as a function of the label. We ignore it and
  split by PLACE instead. Frames whose place is unknown ("None") are never used for training.
* Labels were assigned manually ("obstacle in the line of sight and closer than 2 m"). The front
  ToF range is only trustworthy where its status is 0; it is stored for label checks and is never
  used as an input or to overwrite a label.
* Frames pass through the same preprocessing as the DroNet data (dronet_data.preprocess_gray).

Writes <cache>/X.npy (uint8, N x 200 x 200) and <cache>/meta.npz.

    python -I pulp_data.py --root ../data/pulp_v3/extracted/Dataset_PULP_Dronet_v3 --cache cache_pulp
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dronet_data import preprocess_gray  # noqa: E402

MAX_TOF_DT = 60  # ticks (ms) between an image and its nearest range reading


def place_group(name: str) -> str:
    """Merge spellings and sub-areas of one site so that a site never spans two folds."""
    n = str(name).lower().replace("-", "_")
    for g in ("risorgimento", "almalabor", "lob", "tii", "aau"):
        if n.startswith(g):
            return g
    return n  # "none" = unknown place


def read_sequence(d: Path) -> dict:
    rows = list(csv.DictReader(open(d / "labels_partitioned.csv", newline="")))
    rows.sort(key=lambda r: float(Path(r["filename"]).stem))
    t = np.array([float(Path(r["filename"]).stem) for r in rows])
    out = {"files": [d / "images" / r["filename"] for r in rows], "t": t,
           "y": np.array([float(r["label_collision"]) >= 0.5 for r in rows], np.float32),
           "part": [r["partition"] for r in rows],
           "meta": json.loads((d / "characteristics.json").read_text())[0]}
    tof, st = np.full(len(rows), np.nan, np.float32), np.full(len(rows), -1, np.int16)
    p = d / "state_labels_DroneState.csv"
    S = list(csv.DictReader(open(p, newline=""))) if p.exists() else []
    if S and "range.front" in S[0]:
        s = np.array([[float(r["timeTicks"]), float(r["range.front"]), float(r["mRange.rangeStatusFront"])]
                      for r in S])
        s = s[np.argsort(s[:, 0])]
        j = np.clip(np.searchsorted(s[:, 0], t), 1, len(s) - 1)
        j = np.where(np.abs(s[j, 0] - t) < np.abs(s[j - 1, 0] - t), j, j - 1)
        ok = np.abs(s[j, 0] - t) <= MAX_TOF_DT
        tof[ok], st[ok] = s[j[ok], 1], s[j[ok], 2].astype(np.int16)
    return {**out, "tof": tof, "st": st}


def load_frame(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None, None
    return preprocess_gray(img), hashlib.md5(img.tobytes()).digest()


def make_folds(groups: np.ndarray, n_folds: int = 4) -> dict[str, int]:
    """Places -> folds, greedily balanced by frame count. Uses no label or model output."""
    folds, load = {}, [0] * n_folds
    for g, n in Counter(groups.tolist()).most_common():
        if g == "none":
            folds[g] = -1
            continue
        k = int(np.argmin(load))
        folds[g], load[k] = k, load[k] + n
    return folds


def load_pulp(cache: Path) -> tuple[np.ndarray, dict]:
    with np.load(cache / "meta.npz") as d:
        return np.load(cache / "X.npy", mmap_mode="r"), {k: d[k] for k in d.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("cache_pulp"))
    args = ap.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)

    dirs = sorted(p.parent for p in args.root.rglob("labels_partitioned.csv"))
    seqs = [read_sequence(d) for d in dirs]
    files = [f for s in seqs for f in s["files"]]
    X = np.lib.format.open_memmap(args.cache / "X.npy", mode="w+", dtype=np.uint8, shape=(len(files), 200, 200))
    keep, seen, dup_across = np.ones(len(files), bool), {}, 0
    sid = np.concatenate([np.full(len(s["files"]), i) for i, s in enumerate(seqs)])
    with ThreadPoolExecutor(8) as pool:
        for i, (img, h) in enumerate(pool.map(load_frame, files)):
            if img is None:
                keep[i] = False
                continue
            X[i] = img
            if h in seen:  # identical image bytes: keep the first copy only
                keep[i] = False
                dup_across += int(sid[seen[h]] != sid[i])
            else:
                seen[h] = i
    X.flush()

    rep = lambda f: np.concatenate([np.full(len(s["files"]), f(s)) for s in seqs])
    m = {"y": np.concatenate([s["y"] for s in seqs]), "t": np.concatenate([s["t"] for s in seqs]),
         "seq": sid, "keep": keep, "tof": np.concatenate([s["tof"] for s in seqs]),
         "tof_status": np.concatenate([s["st"] for s in seqs]),
         "part": np.concatenate([np.array(s["part"]) for s in seqs]),
         "group": rep(lambda s: place_group(s["meta"].get("place_ident"))),
         **{k: rep(lambda s, k=k: str(s["meta"].get(k))) for k in
            ("scenario", "path", "obstacles", "height", "behaviour", "light")},
         "seq_names": np.array([str(d.relative_to(args.root)).replace("\\", "/") for d in dirs])}
    folds = make_folds(m["group"])
    m["fold"] = np.array([folds[g] for g in m["group"]])
    np.savez(args.cache / "meta.npz", **m)

    print(f"{len(dirs)} sequences, {len(files)} labelled frames, {int(m['y'].sum())} positive "
          f"({m['y'].mean():.1%}); dropped {int((~keep).sum())} unreadable/duplicate "
          f"({dup_across} duplicated across sequences)")
    for f in range(-1, 4):
        k = (m["fold"] == f) & keep
        print(f"  fold {f:>2}: {k.sum():6d} frames {m['y'][k].mean():.1%} pos | "
              f"{sorted(set(m['group'][k].tolist()))}")


if __name__ == "__main__":
    main()
