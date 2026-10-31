"""Latency benchmark for the collision model (batch size 1, as in online use).

Measures, per backend:
    model only : tensor in -> collision probability out
    end-to-end : raw camera frame (BGR) -> DroNet preprocessing -> model -> probability
and reports mean / p50 / p95 / p99 latency in milliseconds.

Backends: PyTorch CUDA fp32/fp16, PyTorch CPU fp32, ONNX Runtime CPU fp32,
each CPU backend at several thread counts (to emulate weaker onboard CPUs).

Denormal floats: by default CPU backends flush denormals to zero (FTZ/DAZ). Our trained
weights produce denormal activations that made 1-thread CPU inference ~3.5x slower;
run with --no-ftz to reproduce that.

Tip: plug the laptop in and use the high-performance power mode, otherwise CPU
numbers drift with power management and thermals.

Example:
    python benchmark.py --ckpt runs/resnet8/best.pt --out runs/benchmark
"""

from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path

import numpy as np
import torch

from dronet_data import preprocess_gray
from metrics import save_json
from model import ResNet8, count_params


def cpu_name() -> str:
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                             r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except Exception:
        return platform.processor() or platform.machine()


def count_macs(model: torch.nn.Module, x: torch.Tensor) -> int:
    macs = []

    def conv_hook(m, inp, out):
        macs.append(out.numel() // out.shape[0] * (m.in_channels // m.groups)
                    * m.kernel_size[0] * m.kernel_size[1])

    def lin_hook(m, inp, out):
        macs.append(m.in_features * m.out_features)

    hooks = [m.register_forward_hook(conv_hook) for m in model.modules()
             if isinstance(m, torch.nn.Conv2d)]
    hooks += [m.register_forward_hook(lin_hook) for m in model.modules()
              if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return int(sum(macs))


def stats(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {"mean_ms": float(a.mean()), "p50_ms": float(np.percentile(a, 50)),
            "p95_ms": float(np.percentile(a, 95)), "p99_ms": float(np.percentile(a, 99)),
            "fps_at_p50": float(1000 / np.percentile(a, 50))}


def time_fn(fn, warmup: int, iters: int) -> list[float]:
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1000)
    return out


def torch_runner(model, device: str, half: bool):
    m = model.to(device).eval()
    dtype = torch.float16 if half else torch.float32
    if half:
        m = m.half()
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)

    @torch.no_grad()
    def run(gray_u8: np.ndarray) -> float:
        x = torch.from_numpy(gray_u8).to(device).view(1, 1, 200, 200).to(dtype) / 255
        p = torch.sigmoid(m(x)).float().cpu().item()  # .item() forces the device sync
        sync()
        return p

    return run


def ort_runner(onnx_path: Path, threads: int, ftz: bool):
    import onnxruntime as ort
    so = ort.SessionOptions()
    if ftz:
        so.add_session_config_entry("session.set_denormal_as_zero", "1")
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name

    def run(gray_u8: np.ndarray) -> float:
        x = (gray_u8.astype(np.float32) / 255).reshape(1, 1, 200, 200)
        logit = sess.run(None, {name: x})[0]
        return float(1 / (1 + np.exp(-logit.ravel()[0])))

    return run


def export_onnx(model: torch.nn.Module, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = torch.zeros(1, 1, 200, 200)
    kw = dict(input_names=["image"], output_names=["collision_logit"], opset_version=17)
    try:
        torch.onnx.export(model.cpu().eval(), x, str(path), dynamo=False, **kw)
    except TypeError:  # older torch without the dynamo flag
        torch.onnx.export(model.cpu().eval(), x, str(path), **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=None, help="optional; latency does not depend on weights")
    ap.add_argument("--out", type=Path, default=Path("runs/benchmark"))
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--frame", type=int, nargs=2, default=[960, 720], metavar=("W", "H"),
                    help="raw camera frame size for the end-to-end measurement")
    ap.add_argument("--no-ftz", action="store_true",
                    help="keep denormal floats on CPU (trained weights can produce denormal "
                         "activations that slow CPU inference several times)")
    args = ap.parse_args()
    torch.set_flush_denormal(not args.no_ftz)

    model = ResNet8()
    if args.ckpt:
        sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)["model"]
        model.load_state_dict({k: v for k, v in sd.items() if not k.startswith("steer.")})
    model.eval()

    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, (args.frame[1], args.frame[0], 3), dtype=np.uint8)
    gray = preprocess_gray(frame)

    onnx_path = args.out / "resnet8.onnx"
    export_onnx(model, onnx_path)

    def clone() -> ResNet8:
        m = ResNet8()
        m.load_state_dict(model.state_dict())
        return m.eval()

    runners = []
    if torch.cuda.is_available():
        runners.append(("torch-cuda-fp32", torch_runner(clone(), "cuda", False), None))
        runners.append(("torch-cuda-fp16", torch_runner(clone(), "cuda", True), None))
    for t in args.threads:
        runners.append(("torch-cpu-fp32", torch_runner(clone(), "cpu", False), t))
        runners.append(("onnxruntime-cpu-fp32", ort_runner(onnx_path, t, not args.no_ftz), t))

    pre_ms = stats(time_fn(lambda: preprocess_gray(frame), args.warmup, args.iters))
    results = []
    for name, run, threads in runners:
        if threads is not None:
            torch.set_num_threads(threads)
        model_ms = stats(time_fn(lambda: run(gray), args.warmup, args.iters))
        e2e_ms = stats(time_fn(lambda: run(preprocess_gray(frame)), args.warmup, args.iters))
        results.append({"backend": name, "threads": threads, "model": model_ms, "end_to_end": e2e_ms})
        print(f"{name:<22} threads={str(threads):<4} model p50 {model_ms['p50_ms']:.3f} ms "
              f"p95 {model_ms['p95_ms']:.3f} ms | e2e p50 {e2e_ms['p50_ms']:.3f} ms "
              f"p95 {e2e_ms['p95_ms']:.3f} ms")

    info = {
        "cpu": cpu_name(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "params": count_params(model),
        "macs": count_macs(ResNet8().eval(), torch.zeros(1, 1, 200, 200)),
        "frame": args.frame,
        "flush_denormal": not args.no_ftz,
        "preprocess": pre_ms,
        "iters": args.iters,
        "warmup": args.warmup,
    }
    try:
        import onnxruntime as ort
        info["onnxruntime"] = ort.__version__
    except ImportError:
        pass
    save_json({"info": info, "results": results}, args.out / "benchmark.json")

    lines = [f"CPU: {info['cpu']} | GPU: {info['gpu']} | torch {info['torch']} | "
             f"flush-denormal {'on' if info['flush_denormal'] else 'off'}",
             f"ResNet-8: {info['params']:,} params, {info['macs'] / 1e6:.1f} M MACs | "
             f"preprocess ({args.frame[0]}x{args.frame[1]} BGR -> 200x200 gray) "
             f"p50 {pre_ms['p50_ms']:.3f} ms", "",
             "| backend | threads | model p50 (ms) | model p95 (ms) | end-to-end p50 (ms) | end-to-end p95 (ms) |",
             "|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['backend']} | {r['threads'] or '-'} | {r['model']['p50_ms']:.3f} | "
                     f"{r['model']['p95_ms']:.3f} | {r['end_to_end']['p50_ms']:.3f} | "
                     f"{r['end_to_end']['p95_ms']:.3f} |")
    (args.out / "benchmark.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
