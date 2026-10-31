"""Convert the released DroNet Keras weights (model_weights.h5) into our PyTorch ResNet8.

This gives an "official DroNet" reference point and checks that our preprocessing
and architecture match the original.

Example:
    python convert_keras_weights.py --h5 ../third_party/dronet/model_weights.h5 \
        --out runs/dronet_keras/dronet_keras.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch

from model import ResNet8

# Keras layer name -> PyTorch module prefix (graph read from model_struct.json)
CONV = {
    "conv2d_1": "conv1",
    "conv2d_2": "block1.conv1", "conv2d_3": "block1.conv2", "conv2d_4": "block1.skip",
    "conv2d_5": "block2.conv1", "conv2d_6": "block2.conv2", "conv2d_7": "block2.skip",
    "conv2d_8": "block3.conv1", "conv2d_9": "block3.conv2", "conv2d_10": "block3.skip",
}
BN = {
    "batch_normalization_1": "block1.bn1", "batch_normalization_2": "block1.bn2",
    "batch_normalization_3": "block2.bn1", "batch_normalization_4": "block2.bn2",
    "batch_normalization_5": "block3.bn1", "batch_normalization_6": "block3.bn2",
}
DENSE = {"dense_2": "coll", "dense_1": "steer"}  # dense_2 -> sigmoid = collision


def read_layer(f: h5py.File, name: str) -> dict[str, np.ndarray]:
    root = f["model_weights"] if "model_weights" in f else f
    g = root[name]
    names = [n.decode() if isinstance(n, bytes) else n for n in g.attrs["weight_names"]]
    return {n.split("/")[-1].split(":")[0]: np.array(g[n]) for n in names}


def convert(h5_path: Path) -> dict[str, torch.Tensor]:
    sd = {}
    with h5py.File(h5_path, "r") as f:
        for k, p in CONV.items():
            w = read_layer(f, k)
            sd[f"{p}.weight"] = torch.from_numpy(w["kernel"].transpose(3, 2, 0, 1).copy())
            sd[f"{p}.bias"] = torch.from_numpy(w["bias"])
        for k, p in BN.items():
            w = read_layer(f, k)
            sd[f"{p}.weight"] = torch.from_numpy(w["gamma"])
            sd[f"{p}.bias"] = torch.from_numpy(w["beta"])
            sd[f"{p}.running_mean"] = torch.from_numpy(w["moving_mean"])
            sd[f"{p}.running_var"] = torch.from_numpy(w["moving_variance"])
            sd[f"{p}.num_batches_tracked"] = torch.tensor(0)
        for k, p in DENSE.items():
            w = read_layer(f, k)
            # Keras flattens (H, W, C); PyTorch flattens (C, H, W)
            kern = w["kernel"].reshape(7, 7, 128, -1).transpose(2, 0, 1, 3).reshape(7 * 7 * 128, -1)
            sd[f"{p}.weight"] = torch.from_numpy(kern.T.copy())
            sd[f"{p}.bias"] = torch.from_numpy(w["bias"])
    return sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", type=Path, default=Path("../third_party/dronet/model_weights.h5"))
    ap.add_argument("--out", type=Path, default=Path("runs/dronet_keras/dronet_keras.pt"))
    args = ap.parse_args()
    sd = convert(args.h5)
    model = ResNet8(with_steering=True)
    model.load_state_dict(sd, strict=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "source": str(args.h5)}, args.out)
    print(f"converted {len(sd)} tensors -> {args.out}")


if __name__ == "__main__":
    main()
