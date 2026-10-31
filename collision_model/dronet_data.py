"""Loading and preprocessing for the DroNet collision dataset.

Dataset layout (after unzipping collision.zip):
    <root>/training/<experiment>/images/*.jpg + labels.txt
    <root>/validation/<experiment>/...
    <root>/testing/<experiment>/...

labels.txt holds one 0/1 label per frame (1 = collision imminent), in the same
order as the frame numbers in images/.

Preprocessing matches the original DroNet code (img_utils.py):
    grayscale -> resize to 320x240 -> crop 200x200 (horizontally centered,
    anchored at the bottom of the image) -> scale to [0, 1].
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

TARGET_W, TARGET_H = 320, 240
CROP = 200
SPLITS = ("training", "validation", "testing")
IMG_EXTS = {".jpg", ".jpeg", ".png"}


def preprocess_gray(img: np.ndarray) -> np.ndarray:
    """BGR or grayscale image of any size -> uint8 (200, 200) DroNet input."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.shape[:2] != (TARGET_H, TARGET_W):
        img = cv2.resize(img, (TARGET_W, TARGET_H))
    h, w = img.shape
    x0 = w // 2 - CROP // 2
    return img[h - CROP:h, x0:x0 + CROP]


def find_split_dir(root: Path, split: str) -> Path:
    """Locate e.g. 'training' anywhere under root (the zip may add a top folder)."""
    direct = root / split
    if direct.is_dir():
        return direct
    matches = sorted(p for p in root.rglob(split) if p.is_dir())
    if not matches:
        raise FileNotFoundError(f"No '{split}' folder found under {root}")
    return matches[0]


def _frame_number(path: Path) -> int:
    m = re.search(r"\d+", path.name)
    return int(m.group()) if m else -1


def index_split(split_dir: Path) -> list[tuple[str, list[Path], np.ndarray]]:
    """Return [(experiment_name, sorted_image_paths, labels)] for one split."""
    experiments = []
    for exp_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        labels_file = exp_dir / "labels.txt"
        img_dir = exp_dir / "images"
        if not labels_file.exists() or not img_dir.is_dir():
            # Steering (Udacity) experiments have sync_steering.txt instead; skip them.
            continue
        labels = np.atleast_1d(np.loadtxt(labels_file, usecols=0)).astype(np.float32)
        images = sorted((p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS),
                        key=_frame_number)
        if len(images) != len(labels):
            n = min(len(images), len(labels))
            print(f"[warn] {exp_dir.name}: {len(images)} images vs {len(labels)} labels, "
                  f"using first {n}")
            images, labels = images[:n], labels[:n]
        experiments.append((exp_dir.name, images, labels))
    return experiments


def _load_one(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"Could not read {path}")
    return preprocess_gray(img)


def build_cache(root: Path, cache_dir: Path, workers: int = 8) -> None:
    """Preprocess every split once into cache_dir/<split>.npz (uint8 images)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        out = cache_dir / f"{split}.npz"
        if out.exists():
            print(f"[cache] {out} already exists, skipping")
            continue
        exps = index_split(find_split_dir(root, split))
        paths, labels, exp_ids, frame_ids, names = [], [], [], [], []
        for i, (name, imgs, labs) in enumerate(exps):
            names.append(name)
            paths += imgs
            labels.append(labs)
            exp_ids.append(np.full(len(imgs), i, dtype=np.int32))
            frame_ids.append(np.arange(len(imgs), dtype=np.int32))
        with ThreadPoolExecutor(workers) as pool:
            X = np.stack(list(pool.map(_load_one, paths)))
        y = np.concatenate(labels)
        np.savez(out, X=X, y=y, exp=np.concatenate(exp_ids),
                 frame=np.concatenate(frame_ids), names=np.array(names))
        print(f"[cache] {split}: {len(y)} frames from {len(exps)} experiments, "
              f"{int(y.sum())} positive ({y.mean():.1%}) -> {out}")


def load_cache(cache_dir: Path, split: str) -> dict:
    with np.load(cache_dir / f"{split}.npz") as d:
        return {k: d[k] for k in d.files}


def _subset(d: dict, mask: np.ndarray) -> dict:
    return {k: (v[mask] if k != "names" else v) for k, v in d.items()}


def _concat(a: dict, b: dict) -> dict:
    """Concatenate two splits, re-numbering b's experiment ids after a's."""
    out = {k: np.concatenate([a[k], b[k]]) for k in ("X", "y", "frame")}
    out["exp"] = np.concatenate([a["exp"], b["exp"] + len(a["names"])])
    out["names"] = np.concatenate([a["names"], b["names"]])
    return out


def get_splits(cache_dir: Path, holdout_frac: float = 0.15, seed: int = 0) -> dict:
    """train / val / test dicts.

    The official validation split has only 2 experiments (~38 collision frames),
    which is too few for reliable model selection and threshold tuning. With
    holdout_frac > 0, whole training experiments (grouped, never split frame-wise,
    to avoid leakage between neighbouring frames) are moved into validation, and
    the official validation split is added to them. The official test split is untouched.
    """
    tr, va, te = (load_cache(cache_dir, s) for s in SPLITS)
    if holdout_frac <= 0:
        return {"train": tr, "val": va, "test": te, "holdout": []}
    rng = np.random.default_rng(seed)
    n_exp = len(tr["names"])
    held = np.sort(rng.choice(n_exp, max(1, round(holdout_frac * n_exp)), replace=False))
    is_held = np.isin(tr["exp"], held)
    return {"train": _subset(tr, ~is_held), "val": _concat(va, _subset(tr, is_held)),
            "test": te, "holdout": [str(tr["names"][i]) for i in held]}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Preprocess the DroNet collision dataset")
    ap.add_argument("--root", type=Path, required=True, help="unzipped collision dataset")
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    build_cache(args.root, args.cache, args.workers)
