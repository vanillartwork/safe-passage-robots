"""Event-level evaluation: is each collision episode caught, and how late?

A collision episode is a maximal run of consecutive frames labelled 1 within one test
video (every DroNet video has exactly one: safe approach, then collision).

Dataset quirk: in all 106 episodes, the frames around the safe->collision transition
were dropped from the release (6-40 frames, median 15), and the label switches to 1
on the last frame *before* that gap. We therefore take the onset to be the first frame
after the gap, and measure lag in ORIGINAL frame numbers (from the file names), which
are proportional to time:

    lag = framenum(first frame at or after onset scoring >= threshold) - framenum(onset)

The frame just before the gap (labelled 1) can also count as an early warning.
An episode with no frame over the threshold is missed.

Frame-level false-proceed rates count every missed frame. This view instead asks
whether the robot would have stopped at all, and how many frames after the danger
started.

Example:
    python events.py --runs runs --out runs/events
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from dronet_data import find_split_dir, get_splits, index_split
from metrics import save_json


def episodes(y: np.ndarray, exp: np.ndarray, frame: np.ndarray):
    """Yield (video_id, ordered frame indices, onset position, end position)."""
    for e in np.unique(exp):
        idx = np.where(exp == e)[0]
        idx = idx[np.argsort(frame[idx])]
        yy = y[idx].astype(int)
        d = np.diff(np.concatenate([[0], yy, [0]]))
        for s, t in zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1):
            yield e, idx, s, t


def evaluate_events(y, exp, frame, filenum, score, thr) -> dict:
    """filenum: original frame number of every sample (from its file name)."""
    lags, missed, n = [], 0, 0
    for _, idx, s, t in episodes(y, exp, frame):
        n += 1
        nums = filenum[idx]
        onset = s + 1 if s + 1 <= t and nums[s + 1] - nums[s] > 1 else s  # skip the gap
        hit = np.where(score[idx[s:t + 1]] >= thr)[0]
        if len(hit) == 0:
            missed += 1
        else:
            lags.append(int(nums[s + hit[0]] - nums[onset]))
    lags = np.array(lags)
    return {
        "episodes": n,
        "detected": n - missed,
        "missed": missed,
        "lags": lags.tolist(),
        "median_lag": float(np.median(lags)) if len(lags) else None,
        "max_lag": int(lags.max()) if len(lags) else None,
        "early_or_on_time": int((lags <= 0).sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("runs/events"))
    ap.add_argument("--root", type=Path, default=Path("../data/collision_dataset"),
                    help="unzipped dataset, used to read the original frame numbers")
    args = ap.parse_args()

    te = get_splits(args.cache, 0.15, 0)["test"]
    # original frame numbers, aligned with the cache order (experiments sorted, frames sorted)
    filenum = np.concatenate([[int(re.search(r"\d+", p.name).group()) for p in imgs]
                              for _, imgs, _ in index_split(find_split_dir(args.root, "testing"))])
    assert len(filenum) == len(te["y"])
    results = {}
    for rep_path in sorted(args.runs.glob("resnet8*_s*/eval/report.json")):
        run = rep_path.parent.parent.name
        thr = json.loads(rep_path.read_text())["test_at_threshold"]["safety"]["threshold"]
        score = np.load(rep_path.parent / "scores.npz")["test"]
        results[run] = evaluate_events(te["y"], te["exp"], te["frame"], filenum, score, thr)
    for run, r in results.items():
        print(f"{run:<16} detected {r['detected']}/{r['episodes']} episodes | "
              f"median lag {r['median_lag']} frames | max lag {r['max_lag']} | "
              f"warned at/before onset: {r['early_or_on_time']} | lags (orig. frames) {r['lags']}")
    save_json(results, args.out / "events.json")


if __name__ == "__main__":
    main()
