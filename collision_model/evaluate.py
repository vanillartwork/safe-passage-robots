"""Evaluate a collision checkpoint on the validation and test splits.

Thresholds are chosen on validation and applied to test (see metrics.select_thresholds).

Example:
    python evaluate.py --ckpt runs/resnet8/best.pt --cache cache --out runs/resnet8/eval
    python evaluate.py --ckpt runs/dronet_keras/dronet_keras.pt --out runs/dronet_keras/eval
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn import metrics as skm

from dronet_data import get_splits
from metrics import full_report, print_report, save_json
from model import ResNet8
from precision import strict_fp32


def load_model(ckpt: Path, device) -> ResNet8:
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = state["model"]
    model = ResNet8(with_steering=any(k.startswith("steer.") for k in sd))
    model.load_state_dict(sd)
    return model.to(device).eval()


@torch.no_grad()
def predict(model, X: np.ndarray, device, batch: int = 512) -> np.ndarray:
    out = []
    for i in range(0, len(X), batch):
        x = torch.from_numpy(X[i:i + batch]).to(device).unsqueeze(1).float() / 255
        with strict_fp32():
            y = model(x)
        # Return logits, not probabilities: sigmoid saturates to exactly 1.0 in float32
        # for confident frames, which makes thresholds between them impossible.
        out.append((y[0] if isinstance(y, tuple) else y).float().cpu())
    return torch.cat(out).numpy()


def plot_curves(y, s, out: Path, title: str) -> None:
    fpr, tpr, _ = skm.roc_curve(y, s)
    prec, rec, _ = skm.precision_recall_curve(y, s)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(fpr, tpr)
    ax[0].plot([0, 1], [0, 1], "--", color="gray", lw=0.8)
    ax[0].set(xlabel="false-stop rate (FPR)", ylabel="collision recall (TPR)", title="ROC")
    ax[1].plot(rec, prec)
    ax[1].set(xlabel="recall", ylabel="precision", title="Precision-Recall")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_sequences(data: dict, z: np.ndarray, thr: float, out_dir: Path, n: int = 6,
                   thr_label: str = "threshold") -> None:
    """Collision LOGIT over time for a few test experiments (the 'signal').

    Logit axis, not probability: deployed thresholds can sit at p ~ 0.01 or 0.99, where a probability
    axis squeezes both the threshold line and the scores against the edge. Shaded = labelled collision.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    exps = np.unique(data["exp"])
    # Prefer experiments that contain both classes
    mixed = [e for e in exps if 0 < data["y"][data["exp"] == e].mean() < 1]
    for e in (mixed or list(exps))[:n]:
        m = data["exp"] == e
        order = np.argsort(data["frame"][m])
        t, zz, yy = np.arange(m.sum()), z[m][order], data["y"][m][order]
        fig, ax = plt.subplots(figsize=(9, 2.8))
        ax.fill_between(t, 0, 1, where=yy == 1, step="mid", transform=ax.get_xaxis_transform(),
                        color="tab:orange", alpha=0.2, lw=0, label="label: collision")
        ax.plot(t, zz, label="collision logit")
        p_thr = 1 / (1 + np.exp(-thr))
        ax.axhline(thr, ls="--", color="red", lw=0.8, label=f"{thr_label}: logit {thr:.2f} (p={p_thr:.3f})")
        ax.set(xlabel="frame", ylabel="logit  (STOP above line)", title=str(data["names"][e]))
        ax.legend(loc="upper left", fontsize=7)
        fig.tight_layout()
        fig.savefig(out_dir / f"seq_{data['names'][e]}.png", dpi=120)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--target-recall", type=float, default=0.95)
    ap.add_argument("--holdout", type=float, default=0.15,
                    help="must match training; use 0 for models trained on all training data")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--config", type=Path, default=None,
                    help="config.json with a saved deployment threshold (threshold_logit); it is applied "
                         "unchanged, in addition to the thresholds re-selected on DroNet validation")
    args = ap.parse_args()
    from backbones import load_any  # ResNet-8 or ImageNet backbone, by checkpoint contents
    out = args.out or args.ckpt.parent / "eval"
    out.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_any(args.ckpt, dev)
    splits = get_splits(args.cache, args.holdout, args.split_seed)
    va, te = splits["val"], splits["test"]
    s_va, s_te = predict(model, va["X"], dev), predict(model, te["X"], dev)

    rep = full_report(va["y"], s_va, te["y"], s_te, args.target_recall, default_thr=0.0)
    if args.config:
        import json
        from metrics import binary_metrics
        thr = float(json.loads(args.config.read_text())["threshold_logit"])
        rep["test_at_threshold"]["deployed_fixed"] = binary_metrics(te["y"], s_te, thr)
        rep["val_at_deployed_fixed"] = binary_metrics(va["y"], s_va, thr)
    for m in rep["test_at_threshold"].values():
        m["threshold_prob"] = float(1 / (1 + np.exp(-m["threshold"])))
    print_report(args.ckpt.name, rep)
    save_json(rep, out / "report.json")
    np.savez(out / "scores.npz", val=s_va, test=s_te)
    plot_curves(te["y"], s_te, out / "roc_pr_test.png", f"{args.ckpt.name} (test)")
    # With --config the plots show the deployed threshold; otherwise the one re-selected on DroNet validation.
    key, label = (("deployed_fixed", f"deployed thr ({args.config.name})") if args.config
                  else ("safety", f"DroNet-val {args.target_recall:.0%}-recall thr"))
    plot_sequences(te, s_te, rep["test_at_threshold"][key]["threshold"], out / "sequences", thr_label=label)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
