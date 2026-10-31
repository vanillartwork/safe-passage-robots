"""Collect evaluation reports into one markdown table (mean ± std across seeds).

Reads runs/<name>_s<seed>/eval/report.json (CNNs), runs/dronet_keras/eval/report.json
and runs/classical/report.json, and writes runs/results.md.

Example:
    python summarize.py --runs runs
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

COLS = [("test AUC", lambda r: r["test"]["roc_auc"]),
        ("test AP", lambda r: r["test"]["avg_precision"])]
for op in ("default", "safety"):
    COLS += [(f"{op}: F1", lambda r, op=op: r["test_at_threshold"][op]["f1"]),
             (f"{op}: false-proceed", lambda r, op=op: r["test_at_threshold"][op]["false_proceed_rate"]),
             (f"{op}: false-stop", lambda r, op=op: r["test_at_threshold"][op]["false_stop_rate"])]


def fmt(vals: list[float]) -> str:
    if len(vals) == 1:
        return f"{vals[0]:.3f}"
    return f"{np.mean(vals):.3f} ± {np.std(vals, ddof=1):.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    args = ap.parse_args()

    groups: dict[str, list[dict]] = defaultdict(list)
    for rep_path in sorted(args.runs.glob("*/eval/report.json")):
        name = re.sub(r"_s\d+$", "", rep_path.parent.parent.name)
        groups[name].append(json.loads(rep_path.read_text()))
    classical = args.runs / "classical" / "report.json"
    if classical.exists():
        for name, rep in json.loads(classical.read_text()).items():
            groups[name].append(rep)

    target = next(iter(groups.values()))[0]["target_recall"] if groups else 0.95
    lines = [
        "| model | n | " + " | ".join(c for c, _ in COLS) + " |",
        "|---|---|" + "---|" * len(COLS),
    ]
    for name, reps in groups.items():
        lines.append(f"| {name} | {len(reps)} | " + " | ".join(fmt([f(r) for r in reps]) for _, f in COLS) + " |")
    notes = [
        "",
        "Test = official DroNet collision test split (1,576 frames, 22.4% collision).",
        f"`safety` = highest threshold reaching ≥{target:.0%} collision recall on validation, applied to test.",
        "`dronet_keras` = released DroNet weights; its validation split differs (official val only), "
        "so its `safety` column is not comparable.",
        "false-proceed = missed collision frames / collision frames; false-stop = unnecessary stops / safe frames.",
    ]
    out = args.runs / "results.md"
    out.write_text("\n".join(lines + notes) + "\n", encoding="utf-8")
    print("\n".join(lines + notes))


if __name__ == "__main__":
    main()
