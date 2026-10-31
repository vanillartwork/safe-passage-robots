# Collision inference latency without denormal flushing

Recorded batch-size-1 measurements with CPU denormal flushing disabled. This is
a comparison run for the [default benchmark](benchmark.md); see that document for
the input, timing boundaries, and interpretation of percentiles.

## Recorded results

CPU: 13th Gen Intel(R) Core(TM) i9-13900HX | GPU: NVIDIA GeForce RTX 5070 Ti Laptop GPU | torch 2.11.0+cu128 | flush-denormal off
ResNet-8: 314,657 params, 41.1 M MACs | preprocess (960x720 BGR -> 200x200 gray) p50 0.218 ms

| backend | threads | model p50 (ms) | model p95 (ms) | end-to-end p50 (ms) | end-to-end p95 (ms) |
|---|---|---|---|---|---|
| torch-cuda-fp32 | - | 3.626 | 3.759 | 3.209 | 4.229 |
| torch-cuda-fp16 | - | 4.050 | 4.258 | 3.689 | 4.613 |
| torch-cpu-fp32 | 1 | 22.790 | 23.815 | 23.096 | 24.130 |
| onnxruntime-cpu-fp32 | 1 | 16.552 | 17.534 | 16.863 | 17.369 |
| torch-cpu-fp32 | 4 | 7.519 | 7.789 | 7.846 | 8.006 |
| onnxruntime-cpu-fp32 | 4 | 4.774 | 4.835 | 5.073 | 5.202 |

## Reproduction

After installing dependencies, run from `collision_model/`:

```bash
python benchmark.py --ckpt ../checkpoints/resnet8_s1.pt --out runs/benchmark_no_ftz --threads 1 4 --no-ftz
```

The comparison uses the same checkpoint, synthetic input dimensions, 50 warm-up
calls, and 1,000 timed calls as the default workflow. The CUDA measurements are
separate runs and are not controlled by the CPU denormal setting.

Model and end-to-end measurements are timed independently. Some recorded CUDA
end-to-end medians are lower than the corresponding model medians; this reflects
variation between measurements and should not be interpreted as negative
preprocessing cost.
