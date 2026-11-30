"""Train the ResNet-8 collision classifier on the cached DroNet collision dataset.

Defaults follow the DroNet paper/code where it makes sense for a collision-only model:
Adam (lr 1e-3), batch 32, L2 1e-4 on the residual convs, random shifts of +-20%,
and optional hard negative mining with DroNet's k schedule.

Example:
    python train.py --cache cache --out runs/resnet8
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dronet_data import get_splits
from metrics import ranking_metrics, save_json
from model import ResNet8, count_params


def to_tensor(X: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(X).to(device).unsqueeze(1)  # uint8 (N,1,200,200)


def augment(x: torch.Tensor, shift: float, rot_deg: float, flip: bool,
            photometric: bool) -> torch.Tensor:
    """Batch augmentation on GPU. x: float (B,1,H,W) in [0,1]."""
    b = x.shape[0]
    dev = x.device
    ang = (torch.rand(b, device=dev) * 2 - 1) * math.radians(rot_deg)
    tx = (torch.rand(b, device=dev) * 2 - 1) * shift * 2  # affine_grid uses [-1,1] coords
    ty = (torch.rand(b, device=dev) * 2 - 1) * shift * 2
    sx = torch.ones(b, device=dev)
    if flip:  # collision labels are left/right symmetric
        sx = torch.where(torch.rand(b, device=dev) < 0.5, -sx, sx)
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([torch.stack([cos * sx, -sin, tx], 1),
                         torch.stack([sin * sx, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    if photometric:
        gain = 1 + (torch.rand(b, 1, 1, 1, device=dev) * 2 - 1) * 0.3
        bias = (torch.rand(b, 1, 1, 1, device=dev) * 2 - 1) * 0.1
        x = (x * gain + bias).clamp(0, 1)
    return x


def blur_bank(device, size: int = 15, n_angles: int = 12, lengths=(3, 5, 7, 9, 11, 13, 15)) -> torch.Tensor:
    """Bank of normalized line kernels (random-direction motion blur), shape (N, size, size)."""
    c = size // 2
    ks = []
    for L in lengths:
        for a in np.arange(n_angles) * np.pi / n_angles:
            k = np.zeros((size, size), np.float32)
            for t in np.linspace(-(L - 1) / 2, (L - 1) / 2, 8 * L):
                k[int(round(c + t * np.sin(a))), int(round(c + t * np.cos(a)))] += 1
            ks.append(k / k.sum())
    return torch.from_numpy(np.stack(ks)).to(device)


def degrade_batch(x: torch.Tensor, bank: torch.Tensor, p: float) -> torch.Tensor:
    """With probability p per image apply ONE of: motion blur, underexposure, Gaussian noise.

    JPEG is deliberately excluded so that it stays an unseen degradation at test time.
    """
    b, dev = x.shape[0], x.device
    kind = torch.where(torch.rand(b, device=dev) < p, torch.randint(1, 4, (b,), device=dev), 0)
    i = (kind == 1).nonzero().squeeze(1)
    if len(i):
        k = bank[torch.randint(0, len(bank), (len(i),), device=dev)].unsqueeze(1)
        r = bank.shape[-1] // 2
        y = F.pad(x[i], (r, r, r, r), mode="reflect").transpose(0, 1)
        x = x.index_copy(0, i, F.conv2d(y, k, groups=len(i)).transpose(0, 1))
    dark = 0.15 + 0.65 * torch.rand(b, 1, 1, 1, device=dev)
    x = torch.where((kind == 2).view(-1, 1, 1, 1), torch.round(x * dark * 255) / 255, x)
    sig = 25.0 / 255 * torch.rand(b, 1, 1, 1, device=dev)
    return torch.where((kind == 3).view(-1, 1, 1, 1), (x + sig * torch.randn_like(x)).clamp(0, 1), x)


def hard_mining_k(epoch: int, batch: int, k_min: int = 5) -> int:
    """DroNet schedule: all samples until epoch 30, then decay towards k_min."""
    return int(round(batch - (batch - k_min) * max(0.0, 1.0 - math.exp(-(epoch - 30) / 30.0))))


@torch.no_grad()
def predict(model, X: torch.Tensor, batch: int = 512) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        out.append(model(X[i:i + batch].float() / 255).float().cpu())
    return torch.cat(out).numpy()  # logits (sigmoid would saturate and create ties)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("runs/resnet8"))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--l2", type=float, default=1e-4, help="Keras-style L2 on residual convs")
    ap.add_argument("--hard-mining", action="store_true", help="DroNet top-k loss schedule")
    ap.add_argument("--pos-weight", type=float, default=1.0, help="BCE weight for collision frames")
    ap.add_argument("--shift", type=float, default=0.2)
    ap.add_argument("--rot", type=float, default=0.2, help="degrees (DroNet used 0.2)")
    ap.add_argument("--no-flip", action="store_true")
    ap.add_argument("--no-photometric", action="store_true")
    ap.add_argument("--degrade-aug", type=float, default=0.0,
                    help="probability of adding a blur / underexposure / noise degradation per image")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout", type=float, default=0.15,
                    help="fraction of training experiments moved to validation (0 = official split)")
    ap.add_argument("--split-seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    args.out.mkdir(parents=True, exist_ok=True)
    # plain strings, so checkpoints saved on Windows still load on Linux/macOS
    portable_args = {k: (v.as_posix() if isinstance(v, Path) else v) for k, v in vars(args).items()}

    splits = get_splits(args.cache, args.holdout, args.split_seed)
    tr, va = splits["train"], splits["val"]
    Xtr, ytr = to_tensor(tr["X"], dev), torch.from_numpy(tr["y"]).to(dev)
    Xva, yva = to_tensor(va["X"], dev), va["y"]
    print(f"train {len(ytr)} frames ({ytr.mean().item():.1%} collision), "
          f"val {len(yva)} frames ({yva.mean():.1%} collision), device {dev}")

    model = ResNet8().to(dev)
    print(f"ResNet-8: {count_params(model):,} parameters")
    l2_ids = {id(p) for p in model.l2_params()}
    groups = [
        # Keras adds l2 * ||w||^2 to the loss -> gradient 2 * l2 * w (coupled weight decay)
        {"params": [p for p in model.parameters() if id(p) in l2_ids], "weight_decay": 2 * args.l2},
        {"params": [p for p in model.parameters() if id(p) not in l2_ids], "weight_decay": 0.0},
    ]
    opt = torch.optim.Adam(groups, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    bank = blur_bank(dev)
    pos_weight = torch.tensor(args.pos_weight, device=dev)

    history, best_auc = [], -1.0
    n = len(ytr)
    for epoch in range(args.epochs):
        model.train()
        k = hard_mining_k(epoch, args.batch) if args.hard_mining else args.batch
        perm = torch.randperm(n, device=dev)
        t0, total, steps = time.time(), 0.0, 0
        for i in range(0, n - args.batch + 1, args.batch):
            idx = perm[i:i + args.batch]
            x = augment(Xtr[idx].float() / 255, args.shift, args.rot,
                        not args.no_flip, not args.no_photometric)
            if args.degrade_aug > 0:
                x = degrade_batch(x, bank, args.degrade_aug)
            loss_each = F.binary_cross_entropy_with_logits(
                model(x), ytr[idx], pos_weight=pos_weight, reduction="none")
            loss = torch.topk(loss_each, k).values.sum() / k if k < args.batch else loss_each.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item()
            steps += 1
        sched.step()

        z_val = predict(model, Xva)
        val_loss = float(F.binary_cross_entropy_with_logits(torch.from_numpy(z_val),
                                                            torch.from_numpy(yva)))
        val = ranking_metrics(yva, z_val)
        row = {"epoch": epoch, "train_loss": total / steps, "val_loss": val_loss, "k": k,
               "lr": sched.get_last_lr()[0], **{f"val_{m}": v for m, v in val.items()},
               "sec": time.time() - t0}
        history.append(row)
        flag = ""
        if val["roc_auc"] > best_auc:
            best_auc = val["roc_auc"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "args": portable_args},
                       args.out / "best.pt")
            flag = " *"
        print(f"ep {epoch:3d} | loss {row['train_loss']:.4f} | val loss {val_loss:.4f} "
              f"AUC {val['roc_auc']:.4f} AP {val['avg_precision']:.4f} | k {k} | "
              f"{row['sec']:.1f}s{flag}")

    torch.save({"model": model.state_dict(), "epoch": args.epochs - 1, "args": portable_args},
               args.out / "last.pt")
    save_json({"args": {k: str(v) for k, v in vars(args).items()},
               "holdout_experiments": splits["holdout"], "history": history},
              args.out / "history.json")
    print(f"best val AUC {best_auc:.4f} -> {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
