# Safe Passage for Robots

Safe Passage for Robots uses a forward-facing camera to decide whether a mobile robot should stop. MobileNetV3-Small scores collision risk from a grayscale crop. YOLO11n detects people in the full colour frame. The system issues **STOP** when the collision score reaches its threshold or a person's bounding box intersects the path polygon. It evaluates each frame independently.

[Watch the 49-second demo](https://github.com/vanillartwork/safe-passage-robots/releases/download/fused-v1.0.0/demo_fused.mp4) · [Run the macOS demo](live_demo/README_mac.md) · [Download the models](https://github.com/vanillartwork/safe-passage-robots/releases/tag/fused-v1.0.0)

## Fusion results

On 30 COCO photographs labelled by the team, the system stopped on all 16 STOP examples and on 12 of the 14 GO examples. The person branch alone correctly classified 25 of 30 images. Combining the branches produced the same decisions as the collision branch on this set. On eight recorded DroNet sequences, the person branch added 252 stops across 1,576 frames. The video summaries count decisions and do not measure whether those additional stops were warranted. [Per-run results and evaluation details](results/fused/)

## Collision prediction

The original [DroNet](https://github.com/uzh-rpg/rpg_public_dronet) experiment compares a compact ResNet-8 with classifiers based on pixels or image gradients. A second experiment uses [PULP-Dronet v3](https://zenodo.org/records/13348430) to test whether a classifier trained on several locations still works at a new one. We trained ResNet-8, ResNet-18 and MobileNetV3-Small on a mixture of DroNet bicycle footage and PULP drone footage.

### DroNet official test split

The split contains 1,576 frames from eight bicycle videos. CNN results are mean ± sample standard deviation across three training seeds. Each classical baseline was fitted once.

| Model | ROC-AUC | Average precision | False-proceed rate | False-stop rate |
|---|---:|---:|---:|---:|
| ResNet-8 | 0.984 ± 0.006 | 0.967 ± 0.008 | 0.094 ± 0.019 | 0.018 ± 0.016 |
| ResNet-8 with hard mining | 0.985 ± 0.005 | 0.965 ± 0.009 | 0.114 ± 0.015 | 0.032 ± 0.000 |
| HOG + PCA + linear SVM | 0.977 | 0.936 | 0.017 | 0.240 |
| Pixels + PCA + linear SVM | 0.765 | 0.500 | 0.116 | 0.621 |

### PULP cross-validation by location

Each result is the mean of four held-out location folds and three seeds, with equal weight for each run. All four models used joint training. See the [protocol and individual runs](results/pulp/README.md).

| Model | Initialization | ROC-AUC | False-proceed rate | False-stop rate |
|---|---|---:|---:|---:|
| ResNet-8 | DroNet | 0.892 | 0.059 | 0.525 |
| ResNet-18 | Random | 0.900 | 0.060 | 0.433 |
| ResNet-18 | ImageNet | 0.950 | 0.071 | 0.228 |
| MobileNetV3-Small | ImageNet | 0.940 | 0.074 | 0.267 |

False-proceed counts missed stops among collision-labelled frames. False-stop counts unnecessary stops among safe-labelled frames. Both tables use thresholds targeting at least 95% recall on their respective validation data. On held-out PULP locations, MobileNetV3-Small roughly halved the false-stop rate relative to ResNet-8, while the missed-stop rate rose from 5.9% to 7.4%.

We selected MobileNetV3-Small for the CPU prototype. On an Intel Core i9-13900HX, the final model took a median **1.00 ms** per frame with four ONNX Runtime threads, including preprocessing a synthetic 960 × 720 BGR frame. The timing ends at the collision score. Camera capture, person detection and robot control remain outside the measurement.

## Getting started

### Run both branches

For a camera on macOS, follow the [standalone demo instructions](live_demo/README_mac.md). For labelled evaluation or annotated video with the PyTorch person detector, run the following commands from the repository root:

```bash
python -m pip install -r requirements.txt
gh release download collision-v1.0.0 -p final.onnx -p config.json -D collision_model/runs/final_mnv3s_fp32
gh release download fused-v1.0.0 -p best.pt -D person_detector
cd collision_model
python safe_passage.py --input clip.mp4 --yolo ../person_detector/best.pt --out runs/fused/clip --overlay
```

The command writes per-frame decisions to `decisions.csv`, a run summary to `summary.json` and an annotated video to `overlay.mp4`. For photographs, first [restore the test images](final_test/) and use `--input ../final_test --labels ../final_test/labels.txt`. For a webcam, run `python live_demo.py` from the same directory. To rebuild the presentation video, generate overlays for GOPR0382, DSCN2571 and GOPR0386 under `runs/fused/dronet_<sequence>/`, then run `python make_demo_video.py` with FFmpeg available on your path.

### Run the collision predictor

From the repository root, install the three inference dependencies and download the matching model and configuration from the [model release](https://github.com/vanillartwork/safe-passage-robots/releases/tag/collision-v1.0.0):

```bash
python -m pip install numpy opencv-python onnxruntime
cd collision_model
gh release download collision-v1.0.0 -p final.onnx -p config.json -D runs/final_mnv3s_fp32
python predictor.py --input clip.mp4 --out runs/demo/clip --overlay
```

For an image folder, use `--input frames --fps 20`. Files are read in filename order. Set the frame rate to match the recording. The CLI writes one row per frame to `predictions.csv`. The `summary.json` file records the fraction of frames labelled STOP, decision changes per minute and inference latency. Pass `--overlay` to save an annotated video.

To use the same predictor in a camera loop, import it from `collision_model/` and create one instance per stream:

```python
from predictor import CollisionPredictor

predictor = CollisionPredictor("runs/final_mnv3s_fp32")
result = predictor.step(frame_bgr, t=timestamp_s)
collision_stop = result.stop
```

Pass an OpenCV BGR or grayscale 8-bit frame. The optional timestamp is in seconds. The released model issues STOP when the current frame's `logit` reaches `threshold`. In this configuration `score` equals `logit`, `prob` is its sigmoid, and `latency_ms` covers preprocessing and inference. The [temporal filter comparison](results/pulp/README.md#temporal-filter-comparison) explains why the deployed decision uses each frame directly.

### Train and evaluate the models

Create a virtual environment from the repository root and activate it. Install a compatible PyTorch and torchvision build using the [PyTorch instructions](https://pytorch.org/get-started/locally/), then run:

```bash
python -m pip install -r requirements.txt
```

Follow the [data instructions](data/README.md) to download DroNet. To evaluate the included DroNet-only ResNet-8 checkpoint:

```bash
cd collision_model
python dronet_data.py --root ../data/collision_dataset --cache cache
python evaluate.py --ckpt ../checkpoints/resnet8_s1.pt --out runs/included_eval
```

The evaluator writes a JSON report, scores, ROC and precision-recall curves, and sequence plots. With a local final MobileNetV3 model, pass its matching configuration to evaluate the saved deployment threshold on DroNet:

```bash
python evaluate.py --ckpt runs/final_mnv3s_fp32/final.pt --config runs/final_mnv3s_fp32/config.json --out runs/mobile_fixed
```

The sequence plots use the configured threshold. The report names this operating point `deployed_fixed` and lists the thresholds selected on DroNet validation separately.

## Experiments and scope

- [DroNet experiments](results/results.md) cover baselines, collision episodes, motion blur, noise, low light and JPEG compression. Run `bash scripts/run_all.sh` from the repository root to reproduce the original workflow.
- [PULP experiments](results/pulp/README.md) cover held-out locations, pretrained backbones, adaptation of batch normalization statistics, final threshold calibration and latency. The guide includes commands for training local weights.
- [Data and splits](data/README.md) describes both datasets. The [third-party notices](THIRD_PARTY_NOTICES.md) identify external data, models and licenses.

The experiments measure classification on recorded video. Testing whether the robot can brake in time requires measurements of camera delay, speed and stopping distance.

The [MIT License](LICENSE) covers the project's own code. The collision weights and configuration are distributed under CC BY-NC-SA 4.0 for noncommercial use. The YOLO11n checkpoint and its ONNX exports are distributed under AGPL-3.0. Third-party software, photographs and footage retain their respective terms. [Licenses and credits](THIRD_PARTY_NOTICES.md)
