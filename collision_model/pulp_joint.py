"""Joint DroNet + PULP-Dronet v3 training, same place-grouped folds as pulp_finetune.py.

Each batch is half PULP, half DroNet (domain-balanced); initialized from the DroNet model of the same seed.
Checkpoint: best mean of (PULP validation-place AUC, DroNet validation AUC). Thresholds: 95% recall on validation.

Decision rule, fixed before any joint run:
    joint wins if  PULP CV AUC >= finetune - 0.005  AND  DroNet VALIDATION AUC >= finetune + 0.02.
The DroNet test split is reported but not used for the decision.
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
from pulp_data import load_pulp
from pulp_finetune import N_FOLDS, logits
from train import augment


def fit_joint(model, X, y, tr, va, y_va, DX, Dy, DVX, Dvy, epochs, lr, batch=128, l2=1e-4):
    l2_ids = {id(p) for p in model.l2_params()}
    opt = torch.optim.Adam([{"params": [p for p in model.parameters() if id(p) in l2_ids], "weight_decay": 2 * l2},
                            {"params": [p for p in model.parameters() if id(p) not in l2_ids]}], lr=lr)
    h = batch // 2
    steps = len(tr) // h
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps)
    dv = torch.arange(len(DVX), device=DVX.device)
    best = (-1.0, None, -1)
    for ep in range(epochs):
        model.train()
        perm = tr[torch.randperm(len(tr), device=tr.device)]
        for j in perm[:steps * h].view(steps, h):
            d = torch.randint(len(DX), (h,), device=DX.device)
            x = torch.cat([X[j], DX[d]]).float().unsqueeze(1) / 255
            loss = F.binary_cross_entropy_with_logits(model(augment(x, 0.2, 0.2, True, True)), torch.cat([y[j], Dy[d]]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sch.step()
        s = (roc_auc_score(y_va, logits(model, X, va)) + roc_auc_score(Dvy, logits(model, DVX, dv))) / 2
        if s > best[0]:
            best = (s, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
    model.load_state_dict(best[1])
    return best[0], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", type=Path, default=Path("runs/pulp_joint"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    Xn, m = load_pulp(Path("cache_pulp"))
    X, yn = torch.from_numpy(np.asarray(Xn)).to(dev), m["y"]
    y = torch.from_numpy(yn).to(dev)
    sp = get_splits(Path("cache"), 0.15, 0)
    D = {s: (torch.from_numpy(sp[s]["X"]).to(dev), sp[s]["y"]) for s in ("train", "val", "test")}
    Dy = torch.from_numpy(D["train"][1]).to(dev)
    fold = np.where(m["keep"], m["fold"], -1)
    T = lambda a: torch.from_numpy(a).to(dev)
    allz = lambda model, s: logits(model, D[s][0], torch.arange(len(D[s][0]), device=dev))

    res, store = [], {}
    for seed in args.seeds:
        for k in range(N_FOLDS):
            te, va = np.where(fold == k)[0], np.where(fold == (k + 1) % N_FOLDS)[0]
            tr = np.where((fold >= 0) & (fold != k) & (fold != (k + 1) % N_FOLDS))[0]
            for cond in ("finetune", "joint"):
                t0 = time.time()
                if cond == "finetune":
                    model = load_model(Path(f"runs/pulp_finetune/finetune_s{seed}_f{k}.pt"), dev)
                else:
                    torch.manual_seed(1000 * seed + k)
                    model = load_model(Path(f"runs/resnet8_s{seed}/best.pt"), dev)
                    fit_joint(model, X, y, T(tr), T(va), yn[va], D["train"][0], Dy, D["val"][0], D["val"][1], args.epochs, 3e-4)
                    torch.save({"model": model.state_dict()}, args.out / f"joint_s{seed}_f{k}.pt")
                zv, zt = logits(model, X, T(va)), logits(model, X, T(te))
                dzv, dzt = allz(model, "val"), allz(model, "test")
                tau = select_thresholds(yn[va], zv, 0.95, 0.0)["safety"]
                yt, dy = yn[te], D["test"][1]
                r = {"seed": seed, "fold": k, "cond": cond, "pulp_auc": roc_auc_score(yt, zt),
                     "pulp_fp": (zt[yt == 1] < tau).mean(), "pulp_fs": (zt[yt == 0] >= tau).mean(),
                     "dronet_val_auc": roc_auc_score(D["val"][1], dzv), "dronet_test_auc": roc_auc_score(dy, dzt),
                     "dronet_fp_at_pulp_tau": (dzt[dy == 1] < tau).mean(), "dronet_fs_at_pulp_tau": (dzt[dy == 0] >= tau).mean(),
                     "pulp_val_auc": roc_auc_score(yn[va], zv)}
                r = {a: (float(b) if isinstance(b, (float, np.floating)) else b) for a, b in r.items()}
                res.append(r)
                if cond == "joint":
                    store[f"joint_s{seed}_f{k}_val"], store[f"joint_s{seed}_f{k}_test"] = zv, zt
                print(f"s{seed} f{k} {cond:<9} PULP AUC {r['pulp_auc']:.3f} FP {r['pulp_fp']:.3f} FS {r['pulp_fs']:.3f} | DroNet val "
                      f"{r['dronet_val_auc']:.3f} test {r['dronet_test_auc']:.3f} | {time.time() - t0:.0f}s", flush=True)
    save_json(res, args.out / "results.json")
    np.savez(args.out / "logits.npz", **store)
    M = {c: {k: np.mean([r[k] for r in res if r["cond"] == c]) for k in res[0] if isinstance(res[0][k], float)} for c in ("finetune", "joint")}
    for k in M["joint"]:
        pf = [np.mean([r[k] for r in res if r["cond"] == "joint" and r["fold"] == f]) - np.mean([r[k] for r in res if r["cond"] == "finetune" and r["fold"] == f]) for f in range(4)]
        print(f"{k:<24} finetune {M['finetune'][k]:.3f}  joint {M['joint'][k]:.3f}  per-fold diff {np.round(pf, 3).tolist()}")
    win = M["joint"]["pulp_auc"] >= M["finetune"]["pulp_auc"] - 0.005 and M["joint"]["dronet_val_auc"] >= M["finetune"]["dronet_val_auc"] + 0.02
    print("DECISION:", "joint" if win else "finetune")


if __name__ == "__main__":
    main()
