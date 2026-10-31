# Safe Passage for Robots

Camera-based collision prediction and person-in-path detection for mobile robots.
The project investigates how visual cues can support a per-frame **STOP / PROCEED**
decision alongside a robot's navigation system.

**Status: work in progress.** This repository currently contains the collision
branch: a PyTorch ResNet-8 model, classical baselines, evaluation scripts, selected
results, and a trained checkpoint. The person-detection branch is being developed
separately by a teammate. Integration and combined evaluation remain planned work.

## Approach

The collision branch follows the [DroNet architecture](https://github.com/uzh-rpg/rpg_public_dronet).
It takes a 200 × 200 grayscale image and produces a collision score. A threshold
selected on validation data determines whether the frame is classified as STOP.

The proposed system combines this score with a person-in-path flag: STOP when
either branch identifies a hazard; otherwise PROCEED. This rule describes the
intended integration, which has not yet been evaluated.

```mermaid
flowchart LR
    A[Forward-facing camera] --> B[ResNet-8 collision score]
    B --> C[Validation-selected threshold]
    A -.-> D[Person-in-path detection: in development]
    C -.-> E[Combined STOP / PROCEED decision: planned]
    D -.-> E
```

The collision experiments compare learned image features with pixel and HOG
features, examine the trade-off between missed collisions and unnecessary stops,
and measure sensitivity to image degradation and inference latency.

## Current results

Results below use the official DroNet collision test split: 1,576 frames from
8 videos, with 22.4% labelled as imminent collisions. ResNet-8 values are
mean ± sample standard deviation across three training seeds.

| Model | ROC-AUC | Average precision | False-proceed rate | False-stop rate |
|---|---|---|---|---|
| ResNet-8 | 0.984 ± 0.006 | 0.967 ± 0.008 | 0.094 ± 0.019 | 0.018 ± 0.016 |
| ResNet-8 + hard mining | 0.985 ± 0.005 | 0.965 ± 0.009 | 0.114 ± 0.015 | 0.032 ± 0.000 |
| HOG + PCA + linear SVM | 0.977 | 0.936 | 0.017 | 0.240 |
| Pixels + PCA + linear SVM | 0.765 | 0.500 | 0.116 | 0.621 |

False-proceed is the fraction of collision-labelled frames classified as PROCEED;
false-stop is the fraction of safe-labelled frames classified as STOP. Both rates
use a model-specific threshold targeting at least 95% collision recall on
validation, then applied unchanged to test. This target does not guarantee the
same recall on unseen videos.

ResNet-8 provides high ranking accuracy with fewer false stops than the HOG
baseline at the selected thresholds. HOG misses fewer collision frames but stops
more often. Motion blur increases missed collisions for ResNet-8, indicating a
limitation that requires further evaluation before robot integration.

See [experimental results](results/results.md) for the full comparison, protocol,
event analysis, robustness figures, and [latency measurements](results/benchmark.md).

## Getting started

Use a Python environment supported by your selected PyTorch build. From the
repository root, create and activate a virtual environment:

```bash
python -m venv .venv
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install `torch` and `torchvision` using the
[PyTorch installation instructions](https://pytorch.org/get-started/locally/)
for your platform, then install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

Download the dataset using the [data instructions](data/README.md). Preprocess it
and evaluate the included checkpoint:

```bash
cd collision_model
python dronet_data.py --root ../data/collision_dataset --cache cache
python evaluate.py --ckpt ../checkpoints/resnet8_s1.pt --out runs/included_eval
```

Evaluation writes a JSON report, prediction scores, ROC/PR curves, and sequence
plots to `collision_model/runs/included_eval/`. The checkpoint is a collision-only
ResNet-8 trained with seed 1 and selected by validation ROC-AUC.

To train and evaluate a new model, continue from `collision_model/`:

```bash
python train.py --seed 0 --out runs/resnet8_s0
python evaluate.py --ckpt runs/resnet8_s0/best.pt
```

The scripts automatically use CUDA when available and otherwise use CPU. Training
loads the training and validation image tensors onto the selected device.

To run the full experiment workflow, use Bash from the repository root:

```bash
bash scripts/run_all.sh
```

This trains six CNNs, evaluates the classical baselines, and runs the event,
robustness, and latency analyses. The released DroNet reference is included only
when its [optional weights](third_party/README.md) are present. Outputs are written
under `collision_model/runs/`; the selected files in `results/` and `assets/` are
not updated automatically. Exact training results and timings may vary with
hardware and dependency versions.

## Repository layout

| Path | Contents |
|---|---|
| `collision_model/` | Data processing, model, training, baselines, and evaluation scripts |
| `checkpoints/resnet8_s1.pt` | Trained collision checkpoint |
| `results/` | Selected experiment tables and JSON reports |
| `assets/` | Experiment figures and the initial system diagram |
| `scripts/run_all.sh` | Full collision experiment workflow |
| `data/README.md` | Dataset download and directory structure |
| `third_party/README.md` | Optional DroNet reference weights |

## Limitations and next steps

The experiments use recorded outdoor bicycle footage. Performance at robot height,
indoors, or in other environments remains untested. The models classify individual
frames without temporal filtering, and the evaluation does not include robot
control or closed-loop navigation. Gaps near labelled collision transitions also
limit the interpretation of event timing; see the [evaluation notes](results/results.md).

Planned work includes integrating the person-detection branch, evaluating the
combined decision rule, and testing on footage closer to the intended operating
conditions.

## Background and references

The project began as a team project for course. Work is divided between collision prediction and person detection;
this repository currently documents the collision contribution and its evaluation.

- A. Loquercio, A. I. Maqueda, C. R. del-Blanco, and D. Scaramuzza,
  [DroNet: Learning to Fly by Driving](https://doi.org/10.1109/LRA.2018.2795643),
  *IEEE Robotics and Automation Letters*, 2018.
- N. Dalal and B. Triggs,
  [Histograms of Oriented Gradients for Human Detection](https://doi.org/10.1109/CVPR.2005.177),
  *CVPR*, 2005.

The collision architecture and dataset originate from DroNet. Its upstream code
is released under the [MIT License](https://github.com/uzh-rpg/rpg_public_dronet/blob/master/LICENSE).
The dataset and released DroNet weights are downloaded separately; the included
checkpoint was trained for this project.

## License

Project code and documentation are released under the [MIT License](LICENSE).
See [third-party notices](THIRD_PARTY_NOTICES.md) for DroNet attribution and the
scope of external data and weights.
