"""Joint DroNet + PULP training with ImageNet backbones, same place-grouped folds and protocol as pulp_joint.py.

Identical to the ResNet-8 joint runs except the network and its initialization: half-PULP / half-DroNet
batches, 8 epochs (counted on PULP training frames), the same augmentation, checkpoint = best mean of
(PULP validation-place AUC, DroNet validation AUC), threshold = 95% recall on the validation places.
--init scratch trains the same architecture from random weights (control: pretraining vs. architecture).

Precision: --precision fp32 (default) trains in fp32 (TF32 allowed) and scores in strict fp32.
The first runs used bf16 autocast and are kept in runs/cv_*_imagenet and runs/cv_resnet18_scratch.

Decision rule, fixed before any run:
    an ImageNet backbone "helps" if its PULP CV test AUC >= ResNet-8 joint + 0.02
    AND its per-fold mean AUC is higher in at least 3 of the 4 folds.

    python pretrained_cv.py --arch resnet18 --init imagenet --out runs/cv_resnet18_imagenet_fp32
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from backbones import Backbone
from dronet_data import get_splits
from metrics import save_json, select_thresholds
from pulp_data import load_pulp
from pulp_finetune import N_FOLDS, logits
from pulp_joint import fit_joint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["resnet18", "mnv3s"])
    ap.add_argument("--init", default="imagenet", choices=["imagenet", "scratch"])
    ap.add_argument("--lr", type=float, default=None, help="default 3e-4 (imagenet) / 1e-3 (scratch)")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--precision", default="fp32", choices=["fp32", "bf16"])
    ap.add_argument("--ref", type=Path, default=Path("runs/pulp_joint/results_fp32.json"),
                    help="ResNet-8 joint results to compare against (rows with cond == 'joint')")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    lr = args.lr or (3e-4 if args.init == "imagenet" else 1e-3)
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
            t0 = time.time()
            torch.manual_seed(1000 * seed + k)
            model = Backbone(args.arch, args.init == "imagenet", amp=args.precision == "bf16").to(dev)
            _, ep = fit_joint(model, X, y, T(tr), T(va), yn[va], D["train"][0], Dy, D["val"][0], D["val"][1], args.epochs, lr)
            torch.save({"arch": args.arch, "init": args.init, "precision": args.precision, "model": model.state_dict()}, args.out / f"joint_s{seed}_f{k}.pt")
            zv, zt = logits(model, X, T(va)), logits(model, X, T(te))
            dzv, dzt = allz(model, "val"), allz(model, "test")
            tau = select_thresholds(yn[va], zv, 0.95, 0.0)["safety"]
            yt, dy = yn[te], D["test"][1]
            r = {"seed": seed, "fold": k, "cond": f"{args.arch}_{args.init}", "best_epoch": ep,
                 "pulp_auc": roc_auc_score(yt, zt), "pulp_fp": (zt[yt == 1] < tau).mean(), "pulp_fs": (zt[yt == 0] >= tau).mean(),
                 "dronet_val_auc": roc_auc_score(D["val"][1], dzv), "dronet_test_auc": roc_auc_score(dy, dzt),
                 "dronet_fp_at_pulp_tau": (dzt[dy == 1] < tau).mean(), "dronet_fs_at_pulp_tau": (dzt[dy == 0] >= tau).mean(),
                 "pulp_val_auc": roc_auc_score(yn[va], zv)}
            r = {a: (float(b) if isinstance(b, (float, np.floating)) else b) for a, b in r.items()}
            res.append(r)
            store[f"joint_s{seed}_f{k}_val"], store[f"joint_s{seed}_f{k}_test"] = zv, zt
            print(f"s{seed} f{k} PULP AUC {r['pulp_auc']:.3f} FP {r['pulp_fp']:.3f} FS {r['pulp_fs']:.3f} | DroNet val "
                  f"{r['dronet_val_auc']:.3f} test {r['dronet_test_auc']:.3f} | ep {ep} | {time.time() - t0:.0f}s", flush=True)
            save_json(res, args.out / "results.json")
    np.savez(args.out / "logits.npz", **store)

    ref = [r for r in json.loads(args.ref.read_text()) if r["cond"] == "joint"]
    fm = lambda R, key, f: np.mean([r[key] for r in R if r["fold"] == f])
    for key in ("pulp_auc", "pulp_fp", "pulp_fs", "dronet_val_auc", "dronet_test_auc"):
        d = [fm(res, key, f) - fm(ref, key, f) for f in range(N_FOLDS)]
        print(f"{key:<16} resnet8 joint {np.mean([r[key] for r in ref]):.3f}  {args.arch}_{args.init} "
              f"{np.mean([r[key] for r in res]):.3f}  per-fold diff {np.round(d, 3).tolist()}")
    d = [fm(res, "pulp_auc", f) - fm(ref, "pulp_auc", f) for f in range(N_FOLDS)]
    print("DECISION:", "helps" if np.mean(d) >= 0.02 and sum(x > 0 for x in d) >= 3 else "does not help")


if __name__ == "__main__":
    main()
