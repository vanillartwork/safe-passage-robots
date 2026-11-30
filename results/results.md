# DroNet collision experiment results

This page covers the original DroNet-only experiments. The [PULP location study](pulp/README.md) reports the joint-training comparison, the final MobileNetV3 threshold and the CPU benchmark.

## Evaluation protocol

- **Data:** the official DroNet collision test split contains 1,576 frames from
  8 videos; 22.4% of frames carry a positive collision label.
- **Validation:** retrained models use the official validation videos plus 15%
  of the official training videos, held out with split seed 0. The test split is
  unchanged. The released DroNet reference uses only the official validation split.
- **CNN training:** 100 epochs, batch size 32, Adam with initial learning rate
  0.001 and cosine decay, L2 regularization on residual convolution weights, and
  geometric and intensity augmentation. Checkpoints are selected by validation
  ROC-AUC. The hard-mining variant selects the largest per-sample losses, reducing
  their count after epoch 30 according to the schedule in `train.py`.
- **Classical baselines:** pixel features use 50 × 50 images; HOG features use
  100 × 100 images. Both feature sets are standardized and reduced to 100 PCA
  components before class-balanced logistic regression or a linear SVM. The
  regularization parameter is selected by validation ROC-AUC.
- **Repeated runs:** each CNN variant uses training seeds 0, 1, and 2 with the
  same data split. Classical models and the released reference have one result each.

## Frame-level comparison

`n` is the number of runs. Multi-run values are mean ± sample standard deviation.
AUC denotes ROC-AUC; AP denotes average precision. Larger AUC, AP, and F1 are
better; smaller false-proceed and false-stop rates are better.

- **False-proceed rate:** missed collision frames / all collision-labelled frames
  (false-negative rate).
- **False-stop rate:** safe-labelled frames classified as STOP / all safe-labelled
  frames (false-positive rate).
- **Default:** a collision probability threshold of 0.5 for CNNs, implemented as
  logit 0; a decision-function threshold of 0 for classical models.
- **`safety`:** the report's name for the highest threshold reaching at least 95%
  collision recall on validation, applied unchanged to test. It is a recall target
  on validation, not a guarantee of safe operation.

| model | n | test AUC | test AP | default: F1 | default: false-proceed | default: false-stop | safety: F1 | safety: false-proceed | safety: false-stop |
|---|---|---|---|---|---|---|---|---|---|
| dronet_keras | 1 | 0.981 | 0.961 | 0.895 | 0.105 | 0.030 | 0.577 | 0.595 | 0.000 |
| resnet8_hm | 3 | 0.985 ± 0.005 | 0.965 ± 0.009 | 0.888 ± 0.011 | 0.159 ± 0.050 | 0.016 ± 0.020 | 0.888 ± 0.009 | 0.114 ± 0.015 | 0.032 ± 0.000 |
| resnet8 | 3 | 0.984 ± 0.006 | 0.967 ± 0.008 | 0.892 ± 0.037 | 0.140 ± 0.097 | 0.019 ± 0.020 | 0.920 ± 0.030 | 0.094 ± 0.019 | 0.018 ± 0.016 |
| pca+logreg | 1 | 0.764 | 0.497 | 0.495 | 0.289 | 0.335 | 0.438 | 0.105 | 0.632 |
| pca+svm | 1 | 0.765 | 0.500 | 0.497 | 0.283 | 0.338 | 0.438 | 0.116 | 0.621 |
| hog+logreg | 1 | 0.976 | 0.933 | 0.856 | 0.048 | 0.078 | 0.693 | 0.023 | 0.244 |
| hog+svm | 1 | 0.977 | 0.936 | 0.863 | 0.048 | 0.074 | 0.698 | 0.017 | 0.240 |

The identifiers match the generated reports: `dronet_keras` is the converted
released model; `resnet8_hm` uses hard mining; `pca+*` uses pixel features; and
`hog+*` uses HOG features followed by PCA.

The `dronet_keras` validation-selected columns are retained for completeness but
are **not directly comparable** with those of the retrained models because their
validation splits differ. CNN thresholds and ranking metrics use logits to avoid
ties caused by sigmoid saturation in float32.

ResNet-8 and HOG both achieve high ranking scores on this split. At their selected
thresholds, HOG misses fewer collision frames but produces more false stops.
Hard mining provides no consistent improvement across the reported metrics.
The plain ResNet-8 reaches about 90.6% test recall at a threshold targeting 95%
validation recall, illustrating the limits of transferring an operating threshold
to unseen videos.

## Event detection

An episode is a contiguous run of positive labels within a test video. The
[stored event report](events.json) contains seven episodes. Each of the six CNN
runs detects all seven at least once, with five detected at or before the defined
onset. The maximum lag per run ranges from 7 to 15 original frame-number units.

The onset definition accounts for gaps in the released images: when the first
positive frame is followed by a numbering gap, `events.py` uses the first
post-gap frame as onset. A detection on the preceding positive frame has negative
lag. These measurements depend on the available frames and this onset convention;
they do not establish continuous detection or physical stopping time. No frame
rate is assumed, so lag is not converted to seconds.

![Collision score and labels for one test sequence](../assets/seq_GOPR0382.png)

The sequence plot uses the order of cached frames. Event lag uses original image
filenames, so the two horizontal scales differ where frames are missing.

## Robustness

Degradations are applied to the preprocessed test images without retraining.
Each model retains its threshold selected on clean validation data. The
[robustness report](robustness.json) includes horizontal motion blur, additive
Gaussian noise, reduced brightness, and JPEG compression.

For plain ResNet-8, a 5-pixel horizontal blur kernel raises mean false-proceed
from 9.4% to 24.5%. For HOG + PCA + SVM, JPEG quality 8 raises false-stop from
24.0% to 96.6%, with zero false-proceed in that condition. The latter reflects
frequent STOP predictions, rather than robust discrimination.

![ROC-AUC under image degradation](../assets/robustness_auc.png)

![False-proceed rate under image degradation](../assets/robustness_false_proceed.png)

Lines show the mean across runs; shaded regions show the minimum and maximum,
not confidence intervals. The JPEG level labelled 100 is the unmodified input
reference in the evaluation code.

## Inference latency

The collision model has 314,657 parameters and approximately 41.1 million
convolution and linear-layer multiply-accumulate operations per frame.
On the recorded laptop setup, ONNX Runtime with denormal flushing enabled has
median model-path latency of 1.197 ms on one CPU thread and 0.604 ms on four.

See the [benchmark conditions and full table](benchmark.md) and the
[comparison with denormal flushing disabled](benchmark_no_ftz.md). These timings
use synthetic images and describe the collision inference path, not a complete
robot navigation loop.

## Result files and reproduction

| File | Contents |
|---|---|
| [classical_report.json](classical_report.json) | Classical metrics, selected regularization, and PCA dimension |
| [events.json](events.json) | Per-run episode detections and lags |
| [robustness.json](robustness.json) | Per-model results at each degradation level |
| [benchmark.md](benchmark.md) | Latency with denormal flushing enabled |
| [benchmark_no_ftz.md](benchmark_no_ftz.md) | Latency with denormal flushing disabled |

Follow the [setup instructions](../README.md#getting-started), then run
`bash scripts/run_all.sh` from the repository root. The workflow writes generated
reports and figures under `collision_model/runs/`. It does not overwrite these
selected result files. Per-seed CNN frame-level reports are not included in this
snapshot; rerun the workflow to generate them.

The included checkpoint supports evaluation without retraining. The following
figure is a selected CNN ROC/PR plot, not an aggregate across all seeds.

![CNN ROC and precision-recall curves](../assets/roc_pr_resnet8.png)

## Interpretation limits

The test split contains only eight videos, and adjacent frames are correlated.
Variation across three training seeds does not measure uncertainty across new
environments. Missing frames near label transitions restrict conclusions about
onset timing and may make frame-level performance appear more favourable than
performance on continuous video. Outdoor bicycle footage also differs from
robot-height footage in indoor or pedestrian settings. Closed-loop navigation and
the combined collision/person decision rule remain unevaluated.
