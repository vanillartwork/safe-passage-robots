"""Place-grouped 4-fold cross-validation on PULP-Dronet v3.

For test fold k: validation = fold k+1, training = the other two folds. No place appears in two of
them. Checkpoints and thresholds (95% validation recall) use validation places only; the test fold is
scored once per run.

Conditions (per DroNet training seed):
    zero_shot   DroNet model, DroNet threshold
    rethreshold DroNet model, threshold re-selected on the PULP validation places
    scratch     trained on PULP training places from random initialization
    finetune    initialized from the DroNet model
Also logs ROC-AUC on the DroNet test split afterwards, to expose forgetting.

Example:
    python pulp_finetune.py --init resnet8 --out runs/pulp_finetune
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from dronet_data import get_splits
from evaluate import load_model
from metrics import save_json, select_thresholds
from model import ResNet8
from precision import strict_fp32
from pulp_data import load_pulp
from train import augment

N_FOLDS = 4


@torch.no_grad()
def logits(model, X: torch.Tensor, idx: torch.Tensor, batch: int = 512) -> np.ndarray:
    model.eval()
    with strict_fp32():
        return torch.cat([model(X[j].float().unsqueeze(1) / 255).cpu() for j in idx.split(batch)]).numpy()


def fit(model, X, y, tr, va, y_va, epochs, lr, batch=128, l2=1e-4):
    l2_ids = {id(p) for p in model.l2_params()}
    opt = torch.optim.Adam([{"params": [p for p in model.parameters() if id(p) in l2_ids], "weight_decay": 2 * l2},
                            {"params": [p for p in model.parameters() if id(p) not in l2_ids]}], lr=lr)
    steps = len(tr) // batch
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps)
    best = (-1.0, None, -1)
    for ep in range(epochs):
        model.train()
        perm = tr[torch.randperm(len(tr), device=tr.device)]
        for j in perm[:steps * batch].view(steps, batch):
            x = augment(X[j].float().unsqueeze(1) / 255, 0.2, 0.2, True, True)
            loss = F.binary_cross_entropy_with_logits(model(x), y[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sch.step()
        auc = roc_auc_score(y_va, logits(model, X, va))
        if auc > best[0]:
            best = (auc, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
    model.load_state_dict(best[1])
    return best[0], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--pulp", type=Path, default=Path("cache_pulp"))
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--init", default="resnet8")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("runs/pulp_finetune"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    Xn, m = load_pulp(args.pulp)
    X = torch.from_numpy(np.asarray(Xn)).to(dev)
    yn = m["y"]
    y = torch.from_numpy(yn).to(dev)
    sp = get_splits(args.cache, 0.15, 0)
    dro_va, dro_te = sp["val"], sp["test"]
    Dva, Dte = (torch.from_numpy(d["X"]).to(dev) for d in (dro_va, dro_te))
    allidx = lambda D: torch.arange(len(D), device=dev)

    res, store = [], {}
    for seed in args.seeds:
        ck = args.runs / f"{args.init}_s{seed}" / "best.pt"
        base = load_model(ck, dev)
        tau0 = select_thresholds(dro_va["y"], logits(base, Dva, allidx(Dva)), 0.95, 0.0)["safety"]
        for k in range(N_FOLDS):
            fold = np.where(m["keep"], m["fold"], -1)
            te = np.where(fold == k)[0]
            va = np.where(fold == (k + 1) % N_FOLDS)[0]
            tr = np.where((fold >= 0) & (fold != k) & (fold != (k + 1) % N_FOLDS))[0]
            T = lambda a: torch.from_numpy(a).to(dev)
            for cond in ("zero_shot", "rethreshold", "scratch", "finetune"):
                t0, ep = time.time(), None
                torch.manual_seed(1000 * seed + k)
                model = load_model(ck, dev)
                if cond == "scratch":
                    model = ResNet8().to(dev)
                if cond in ("scratch", "finetune"):
                    _, ep = fit(model, X, y, T(tr), T(va), yn[va], args.epochs, 1e-3 if cond == "scratch" else 3e-4)
                zv, zt = logits(model, X, T(va)), logits(model, X, T(te))
                tau = tau0 if cond == "zero_shot" else select_thresholds(yn[va], zv, 0.95, 0.0)["safety"]
                yt = yn[te]
                r = {"seed": seed, "fold": k, "cond": cond, "val_auc": float(roc_auc_score(yn[va], zv)),
                     "test_auc": float(roc_auc_score(yt, zt)), "false_proceed": float((zt[yt == 1] < tau).mean()),
                     "false_stop": float((zt[yt == 0] >= tau).mean()), "best_epoch": ep, "tau": float(tau),
                     "dronet_test_auc": float(roc_auc_score(dro_te["y"], logits(model, Dte, allidx(Dte))))}
                for key in ("light", "obstacles", "scenario", "height"):
                    for v in sorted(set(m[key][te].tolist())):
                        b = m[key][te] == v
                        if 0 < yt[b].mean() < 1:
                            r[f"{key}={v}"] = [float(roc_auc_score(yt[b], zt[b])), float((zt[b & (yt == 1)] < tau).mean()),
                                               float((zt[b & (yt == 0)] >= tau).mean()), int(b.sum())]
                res.append(r)
                store[f"{cond}_s{seed}_f{k}_val"], store[f"{cond}_s{seed}_f{k}_test"] = zv, zt
                if cond in ("scratch", "finetune"):
                    torch.save({"model": model.state_dict()}, args.out / f"{cond}_s{seed}_f{k}.pt")
                print(f"s{seed} f{k} {cond:<12} val AUC {r['val_auc']:.3f} test AUC {r['test_auc']:.3f} "
                      f"FP {r['false_proceed']:.3f} FS {r['false_stop']:.3f} | DroNet test {r['dronet_test_auc']:.3f} "
                      f"| {time.time() - t0:.0f}s", flush=True)
    save_json(res, args.out / "results.json")
    np.savez(args.out / "logits.npz", **store)
    print("\nmean over folds and seeds [range of per-fold means]")
    for cond in ("zero_shot", "rethreshold", "scratch", "finetune"):
        R = [r for r in res if r["cond"] == cond]
        line = f"{cond:<12}"
        for key in ("test_auc", "false_proceed", "false_stop", "dronet_test_auc"):
            f = [np.mean([r[key] for r in R if r["fold"] == k]) for k in range(N_FOLDS)]
            line += f" {key} {np.mean(f):.3f} [{min(f):.3f},{max(f):.3f}]"
        print(line)


if __name__ == "__main__":
    main()
