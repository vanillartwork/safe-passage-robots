"""Density-based gate: STOP when the CNN's features are unlikely under the training data.

Decision:  STOP  if  z >= tau   (collision logit, tau chosen on clean validation)
                 or  log p(phi(x)) < eta   (input unlike the training data)

Densities, all fitted on TRAINING frames only:
    ppca     probabilistic PCA on the 6272-D penultimate features (Lectures 18-19)
    gmm      full-covariance GMM on the 64 leading PCA scores      (Lecture 14)
    mahal    class-conditional Gaussians with a tied covariance    (Lectures 15, 17)
    quality  control: 3-D Gaussian on [log Laplacian variance, mean, std] of the pixels. It does
             not use the CNN at all; a learned-feature density must beat it to be worth keeping.

eta is the `--budget` quantile of the density on CLEAN validation frames, i.e. the gate may
flag that fraction of clean validation frames. Nothing is tuned on test or on degraded data.

Example:
    python ood_gate.py --group resnet8 --out runs/ood
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.mixture import GaussianMixture

from dronet_data import get_splits
from evaluate import load_model, predict
from metrics import save_json, select_thresholds
from robustness import LEVELS, degrade


@torch.no_grad()
def embed(model, X: np.ndarray, dev, batch: int = 512) -> torch.Tensor:
    return torch.cat([model.features(torch.from_numpy(X[i:i + batch]).to(dev).unsqueeze(1).float() / 255)
                      for i in range(0, len(X), batch)])


class FeatureDensities:
    def __init__(self, F: torch.Tensor, y: np.ndarray, q: int = 64, k: int = 8, seed: int = 0):
        self.mu = F.mean(0)
        C = (F - self.mu).T @ (F - self.mu) / (len(F) - 1)
        w, V = torch.linalg.eigh(C.double())
        w, V = w.flip(0).clamp_min(0), V.flip(1)
        self.W, self.lam = V[:, :q].float(), w[:q].float()
        self.s2 = w[q:].mean().float()               # PPCA maximum-likelihood noise variance
        Z = ((F - self.mu) @ self.W / self.lam.sqrt()).cpu().numpy()
        self.gmm = GaussianMixture(k, covariance_type="full", reg_covar=1e-3, random_state=seed).fit(Z)
        self.means = np.stack([Z[y == c].mean(0) for c in (0, 1)])
        R = np.concatenate([Z[y == c] - self.means[c] for c in (0, 1)])
        self.prec = np.linalg.inv(np.cov(R.T) + 1e-3 * np.eye(q))

    def scores(self, F: torch.Tensor) -> dict[str, np.ndarray]:
        D = F - self.mu
        P = D @ self.W
        resid = (D ** 2).sum(1) - (P ** 2).sum(1)
        ppca = -0.5 * ((P ** 2 / self.lam).sum(1) + resid / self.s2)  # log-lik. up to a constant
        Z = (P / self.lam.sqrt()).cpu().numpy()
        d = [np.einsum("ij,jk,ik->i", Z - m, self.prec, Z - m) for m in self.means]
        return {"ppca": ppca.cpu().numpy(), "gmm": self.gmm.score_samples(Z), "mahal": -np.minimum(*d)}


def quality_features(X: np.ndarray) -> np.ndarray:
    lap = np.array([cv2.Laplacian(x, cv2.CV_32F).var() for x in X])
    f = X.reshape(len(X), -1).astype(np.float32)
    return np.stack([np.log(lap + 1), f.mean(1), f.std(1)], 1)


class QualityDensity:
    def __init__(self, X):
        Q = quality_features(X)
        self.m, self.P = Q.mean(0), np.linalg.inv(np.cov(Q.T))

    def score(self, X):
        Q = quality_features(X) - self.m
        return -0.5 * np.einsum("ij,jk,ik->i", Q, self.P, Q)


def rates(stop: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    return float(1 - stop[y == 1].mean()), float(stop[y == 0].mean())  # false-proceed, false-stop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--group", default="resnet8")
    ap.add_argument("--budget", type=float, default=0.05)
    ap.add_argument("--target-recall", type=float, default=0.95)
    ap.add_argument("--out", type=Path, default=Path("runs/ood"))
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sp = get_splits(args.cache, 0.15, 0)
    tr, va, te = sp["train"], sp["val"], sp["test"]
    quality = QualityDensity(tr["X"])
    q_eta = np.quantile(quality.score(va["X"]), args.budget)
    res = {}
    for ckpt in sorted(args.runs.glob(f"{args.group}_s[0-9]/best.pt")):
        m = load_model(ckpt, dev)
        tau = select_thresholds(va["y"], predict(m, va["X"], dev), args.target_recall, 0.0)["safety"]
        dens = FeatureDensities(embed(m, tr["X"], dev), tr["y"])
        eta = {k: np.quantile(v, args.budget) for k, v in dens.scores(embed(m, va["X"], dev)).items()}
        eta["quality"] = q_eta
        run = {}
        for kind, levels in LEVELS.items():
            for level in levels:
                X = degrade(te["X"], kind, level)
                base = predict(m, X, dev) >= tau
                s = dens.scores(embed(m, X, dev))
                s["quality"] = quality.score(X)
                row = {"none": rates(base, te["y"])}
                for k, v in s.items():
                    row[k] = rates(base | (v < eta[k]), te["y"])
                    row[k + "_flagged"] = float((v < eta[k]).mean())
                run[f"{kind}:{level}"] = row
        res[ckpt.parent.name] = run
        torch.cuda.empty_cache()
    save_json(res, args.out / f"{args.group}.json")

    methods = ["none", "ppca", "gmm", "mahal", "quality"]
    print(f"group {args.group}; mean over {len(res)} seeds; cells are false-proceed / false-stop")
    print(f"{'condition':<18}" + "".join(f"{x:>17}" for x in methods))
    for cond in next(iter(res.values())):
        cells = []
        for k in methods:
            v = np.array([r[cond][k] for r in res.values()])
            cells.append(f"{v[:, 0].mean():.3f}/{v[:, 1].mean():.3f}(max{v[:, 0].max():.2f})")
        print(f"{cond:<18}" + "".join(f"{c:>21}" for c in cells))


if __name__ == "__main__":
    main()
