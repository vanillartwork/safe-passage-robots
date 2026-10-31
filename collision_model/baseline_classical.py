"""Classical collision baselines (MLSP course methods) on the same cached frames.

Feature sets:
    pca : 50x50 downsampled pixels -> standardize -> PCA (eigen-representation)
    hog : HOG on 100x100 downsampled frames (Dalal & Triggs style gradients)
Classifiers (class-balanced, C chosen on validation AUC):
    logreg : logistic regression
    svm    : linear SVM

Example:
    python baseline_classical.py --cache cache --out runs/classical
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from joblib import Parallel, delayed
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from dronet_data import get_splits
from metrics import full_report, print_report, save_json


def pixel_features(X: np.ndarray, size: int = 50) -> np.ndarray:
    return np.stack([cv2.resize(x, (size, size), interpolation=cv2.INTER_AREA)
                     for x in X]).reshape(len(X), -1).astype(np.float32) / 255


def _hog_one(x: np.ndarray) -> np.ndarray:
    x = cv2.resize(x, (100, 100), interpolation=cv2.INTER_AREA)
    return hog(x, orientations=9, pixels_per_cell=(10, 10), cells_per_block=(2, 2),
               block_norm="L2-Hys", feature_vector=True).astype(np.float32)


def hog_features(X: np.ndarray, n_jobs: int = -1) -> np.ndarray:
    return np.stack(Parallel(n_jobs=n_jobs, batch_size=256)(delayed(_hog_one)(x) for x in X))


def make_clf(kind: str, C: float, pca_dim: int | None):
    steps = [StandardScaler()]
    if pca_dim:
        steps.append(PCA(n_components=pca_dim, random_state=0))
    if kind == "logreg":
        steps.append(LogisticRegression(C=C, class_weight="balanced", max_iter=2000))
    else:
        steps.append(LinearSVC(C=C, class_weight="balanced", max_iter=5000))
    return make_pipeline(*steps)


def score(clf, F: np.ndarray) -> np.ndarray:
    return clf.decision_function(F)  # margin / log-odds; threshold 0 == default decision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("runs/classical"))
    ap.add_argument("--features", nargs="+", default=["pca", "hog"])
    ap.add_argument("--classifiers", nargs="+", default=["logreg", "svm"])
    ap.add_argument("--pca-dim", type=int, default=100)
    ap.add_argument("--Cs", type=float, nargs="+", default=[0.001, 0.01, 0.1, 1.0])
    ap.add_argument("--target-recall", type=float, default=0.95)
    ap.add_argument("--holdout", type=float, default=0.15)
    ap.add_argument("--n-jobs", type=int, default=8, help="processes for HOG extraction")
    ap.add_argument("--split-seed", type=int, default=0)
    args = ap.parse_args()

    sp = get_splits(args.cache, args.holdout, args.split_seed)
    data = {"training": sp["train"], "validation": sp["val"], "testing": sp["test"]}
    summary = {}
    for feat in args.features:
        t0 = time.time()
        if feat == "pca":
            F = {s: pixel_features(d["X"]) for s, d in data.items()}
        else:
            F = {s: hog_features(d["X"], args.n_jobs) for s, d in data.items()}
        print(f"[{feat}] feature dim {F['training'].shape[1]}, {time.time() - t0:.1f}s")
        pca_dim = args.pca_dim  # PCA for pixels; also compresses HOG
        for kind in args.classifiers:
            best = None
            for C in args.Cs:
                clf = make_clf(kind, C, pca_dim).fit(F["training"], data["training"]["y"])
                auc = roc_auc_score(data["validation"]["y"], score(clf, F["validation"]))
                print(f"  {kind:6s} C={C:<6} val AUC {auc:.4f}")
                if best is None or auc > best[0]:
                    best = (auc, C, clf)
            _, C, clf = best
            name = f"{feat}+{kind}"
            rep = full_report(data["validation"]["y"], score(clf, F["validation"]),
                              data["testing"]["y"], score(clf, F["testing"]),
                              args.target_recall, default_thr=0.0)
            rep["C"] = C
            rep["pca_dim"] = pca_dim
            print_report(name, rep)
            summary[name] = rep
    save_json(summary, args.out / "report.json")
    print(f"saved -> {args.out / 'report.json'}")


if __name__ == "__main__":
    main()
