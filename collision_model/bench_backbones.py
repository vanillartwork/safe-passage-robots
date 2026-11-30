"""Model-only latency (batch 1) of ResNet-8 vs the ImageNet backbones, with trained weights and real frames.

ONNX Runtime CPU fp32 (FTZ on) at 1/2/4 threads: model only, and end-to-end from a raw 960x720 BGR frame
(DroNet preprocessing + model). PyTorch CUDA fp32 for reference. Person detection is NOT included.
Trained weights matter: denormal activations change CPU speed. Run with the GPU otherwise idle.
ResNet-18 has no final model; its fold checkpoint (same architecture) is timed instead.

    python bench_backbones.py --out runs/benchmark_backbones
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from backbones import load_any
from benchmark import count_macs, cpu_name, export_onnx, ort_runner, stats, time_fn
from metrics import save_json
from precision import strict_fp32
from dronet_data import preprocess_gray
from pulp_data import load_pulp

CKPTS = {"resnet8_final": "runs/final/final.pt",
         "mnv3s_final_fp32": "runs/final_mnv3s_fp32/final.pt",
         "resnet18_fold_s0f0_fp32": "runs/cv_resnet18_imagenet_fp32/joint_s0_f0.pt"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("runs/benchmark_backbones"))
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--iters", type=int, default=500)
    args = ap.parse_args()
    X = np.asarray(load_pulp(Path("cache_pulp"))[0][::997][:64])  # 64 real frames, cycled
    res = {"cpu": cpu_name(), "gpu": torch.cuda.get_device_name(0), "checkpoints": CKPTS}
    frame = np.random.default_rng(0).integers(0, 256, (720, 960, 3), dtype=np.uint8)
    res["preprocess_only"] = stats(time_fn(lambda: preprocess_gray(frame), 50, args.iters))
    for name, ck in CKPTS.items():
        m = load_any(Path(ck), "cpu").eval()
        r = {"params_M": sum(p.numel() for p in m.parameters()) / 1e6,
             "MACs_M": count_macs(m, torch.zeros(1, 1, 200, 200)) / 1e6}
        onnx = args.out / f"{name}.onnx"
        export_onnx(m, onnx)
        it = iter(range(10**9))
        for t in args.threads:
            run = ort_runner(onnx, t, True)
            r[f"ort_cpu_{t}t"] = stats(time_fn(lambda: run(X[next(it) % len(X)]), 50, args.iters))
            r[f"ort_cpu_{t}t_end_to_end"] = stats(time_fn(lambda: run(preprocess_gray(frame)), 50, args.iters))
        g = load_any(Path(ck), "cuda").eval()
        dt = torch.float32

        @torch.no_grad()
        def gpu():
            x = torch.from_numpy(X[next(it) % len(X)]).cuda().view(1, 1, 200, 200).to(dt) / 255
            return torch.sigmoid(g(x)).float().item()
        with strict_fp32():
            r["torch_cuda"] = stats(time_fn(gpu, 50, args.iters))
        res[name] = r
        print(f"{name:<18} {r['params_M']:.2f}M params {r['MACs_M']:.0f}M MACs | " +
              "  ".join(f"ORT {t}t p50 {r[f'ort_cpu_{t}t']['p50_ms']:.2f} (e2e {r[f'ort_cpu_{t}t_end_to_end']['p50_ms']:.2f}) ms" for t in args.threads) +
              f"  | CUDA p50 {r['torch_cuda']['p50_ms']:.2f} ms", flush=True)
    save_json(res, args.out / "latency.json")


if __name__ == "__main__":
    main()
