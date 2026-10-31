# Collision inference latency

Recorded batch-size-1 measurements with CPU denormal flushing enabled (FTZ/DAZ).
The table is a saved experiment result; timings depend on hardware, runtime
versions, power settings, and system load.

## Recorded results

CPU: 13th Gen Intel(R) Core(TM) i9-13900HX | GPU: NVIDIA GeForce RTX 5070 Ti Laptop GPU | torch 2.11.0+cu128 | flush-denormal on
ResNet-8: 314,657 params, 41.1 M MACs | preprocess (960x720 BGR -> 200x200 gray) p50 0.225 ms

| backend | threads | model p50 (ms) | model p95 (ms) | end-to-end p50 (ms) | end-to-end p95 (ms) |
|---|---|---|---|---|---|
| torch-cuda-fp32 | - | 3.630 | 3.810 | 4.030 | 4.213 |
| torch-cuda-fp16 | - | 4.032 | 4.248 | 4.357 | 4.666 |
| torch-cpu-fp32 | 1 | 6.521 | 6.911 | 6.876 | 7.052 |
| onnxruntime-cpu-fp32 | 1 | 1.197 | 1.275 | 1.511 | 1.600 |
| torch-cpu-fp32 | 2 | 4.092 | 4.476 | 4.435 | 4.526 |
| onnxruntime-cpu-fp32 | 2 | 0.821 | 0.884 | 1.112 | 1.142 |
| torch-cpu-fp32 | 4 | 2.772 | 2.980 | 3.165 | 3.716 |
| onnxruntime-cpu-fp32 | 4 | 0.604 | 0.659 | 0.934 | 1.237 |
| torch-cpu-fp32 | 8 | 2.215 | 2.786 | 2.887 | 3.397 |
| onnxruntime-cpu-fp32 | 8 | 0.487 | 0.748 | 0.828 | 1.215 |

## Measurement conditions

The workflow uses the seed-1 collision checkpoint, 50 warm-up calls, and 1,000
timed calls per measurement. The input is a fixed synthetic 960 × 720 BGR image.
The reported setup uses PyTorch 2.11.0+cu128.

- **Model path:** starts from a preprocessed 200 × 200 grayscale array and includes
  input conversion, normalization, device transfer where applicable, inference,
  and conversion of the output to a scalar probability.
- **End-to-end path:** additionally includes grayscale conversion, resizing, and
  cropping from the synthetic BGR frame. Camera capture, person detection,
  planning, and robot control are excluded.
- **p50 / p95:** median and 95th-percentile call latency. Model and end-to-end paths
  are timed separately, so their percentiles are not directly additive.
- **Threads:** configured CPU inference thread count; `-` denotes a CUDA backend.

## Reproduction

After installing dependencies, run from `collision_model/`:

```bash
python benchmark.py --ckpt ../checkpoints/resnet8_s1.pt --out runs/benchmark --threads 1 2 4 8
```

The benchmark exports an ONNX model and writes JSON and Markdown reports under
`runs/benchmark/`. CUDA rows are included only when CUDA is available.

The [run with denormal flushing disabled](benchmark_no_ftz.md) records a
one-thread ONNX Runtime median of 16.552 ms, compared with 1.197 ms here
(approximately 13.8 times slower). This comparison is specific to the recorded
checkpoint and setup; the benchmark does not verify numerical equivalence of
outputs between modes.
