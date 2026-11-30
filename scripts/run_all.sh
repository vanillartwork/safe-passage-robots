#!/usr/bin/env bash
# Run the original DroNet collision experiments (see results/pulp/README.md for PULP).
# Run from the repository root after downloading the data (data/README.md).
# Optional: put the DroNet weights in third_party/dronet/ (third_party/README.md).
set -euo pipefail
PY=${PY:-python}
cd "$(dirname "$0")/../collision_model"

# 1. preprocess once (~20 s): DroNet crop -> cache/*.npz
$PY dronet_data.py --root ../data/collision_dataset --cache cache

# 2. train ResNet-8, 3 seeds x {plain, hard mining} (~13 min each on an RTX 5070 Ti laptop)
for seed in 0 1 2; do
  $PY train.py --seed "$seed" --out "runs/resnet8_s$seed"
  $PY train.py --seed "$seed" --hard-mining --out "runs/resnet8_hm_s$seed"
done

# 3. evaluate on the official test split (thresholds chosen on validation)
for run in runs/resnet8_s* runs/resnet8_hm_s*; do
  $PY evaluate.py --ckpt "$run/best.pt"
done

# 4. optional reference: released DroNet weights
if [ -f ../third_party/dronet/model_weights.h5 ]; then
  $PY convert_keras_weights.py
  $PY evaluate.py --ckpt runs/dronet_keras/dronet_keras.pt --holdout 0
fi

# 5. classical baselines, event-level, robustness, latency, summary table
$PY baseline_classical.py --out runs/classical
$PY events.py
$PY robustness.py
$PY benchmark.py --ckpt runs/resnet8_s1/best.pt --out runs/benchmark --threads 1 2 4 8
$PY benchmark.py --ckpt runs/resnet8_s1/best.pt --out runs/benchmark_no_ftz --threads 1 4 --no-ftz
$PY summarize.py
