# Collision prediction at held-out locations

We used 72,263 frames with known locations across 14 PULP location groups after duplicate and unreadable frames were removed. Each location belongs to one of four folds. For test fold *k*, the next fold in cyclic order supplies validation data and the other two supply training data. Keeping sequences from a location together limits the advantage a model might gain from recognising familiar backgrounds.

## Joint training

Each mini-batch contains equal numbers of DroNet and PULP frames. Training runs for eight epochs. The mean of DroNet and PULP validation ROC-AUC selects the epoch. PULP validation scores then set the highest threshold reaching at least 95% collision recall. Test decisions use that threshold unchanged. Validation and test scores for this comparison use FP32 with TF32 disabled.

| Model | Per-run results | Mean ROC-AUC | Missed stops | Unnecessary stops |
|---|---|---:|---:|---:|
| ResNet-8, DroNet initialization | [12 runs](resnet8_joint.json) | 0.892 | 5.95% | 52.54% |
| ResNet-18, random initialization | [12 runs](resnet18_scratch.json) | 0.900 | 5.96% | 43.32% |
| ResNet-18, ImageNet initialization | [12 runs](resnet18_imagenet.json) | 0.950 | 7.07% | 22.83% |
| MobileNetV3-Small, ImageNet initialization | [12 runs](mobilenetv3_imagenet.json) | 0.940 | 7.44% | 26.70% |

Each cell gives the arithmetic mean across three seeds and four folds. Missed stops use collision frames as the denominator and unnecessary stops use safe frames. Both ImageNet models improved mean ROC-AUC over ResNet-8 in all four folds. The randomly initialized ResNet-18 used a learning rate of 0.001, compared with 0.0003 for the ImageNet runs. The comparison describes performance under those training schedules.

We also tried updating batch normalization statistics from the first complete sequences of each location, taking enough sequences to cover at least 20% of its frames. On the remaining frames, MobileNetV3-Small averaged 0.933 ROC-AUC with its original statistics and 0.853 after adaptation. This comparison uses the same evaluation frames for both settings. The [adaptation results](adabn.json) also include an exploratory variant that uses every frame at a location.

## Final model and fixed threshold

The final MobileNetV3-Small used seed 0 and PULP folds 0–2 for training. Fold 3 supplied the epoch and threshold. On its 17,897 calibration frames, CPU ONNX Runtime gave a logit threshold of **−4.479109** and 95.01% recall. The equivalent sigmoid score is 0.011216. The cross-validation table above describes models fitted separately for each fold. An independent PULP test for the final checkpoint remains open.

Applied to the official DroNet test videos, the final threshold missed 16 of 353 collision frames and stopped on 78 of 1,223 safe frames. The JSON report labels this operating point `deployed_fixed`. Its `safety` row uses a threshold reselected on DroNet validation. See the [calibration configuration](mobilenetv3_config.json) and [DroNet evaluation](mobilenetv3_dronet_test.json).

![Final MobileNetV3 collision logits and fixed deployment threshold for DroNet sequence GOPR0382](../../assets/mobilenetv3_dronet_sequence.png)

## Temporal filter comparison

The deployed predictor uses the current frame's logit. We evaluated an exponential moving average (EMA) and a rolling maximum (hold) on the MobileNetV3-Small predictions from three seeds and four location folds. Each filter used a threshold targeting 95% **validation** recall. Within each family we chose the duration with the fewest validation flips per minute among candidates within three percentage points of the raw false-stop rate. If none qualified, the shortest duration was used.

| Decision rule | False-proceed rate | False-stop rate | Flips/min | Missed episodes/run | Mean delay to STOP |
|---|---:|---:|---:|---:|---:|
| Raw logit | 0.074 | 0.267 | 84.2 | 2.1 | 0.07 s |
| EMA | 0.071 | 0.255 | 13.4 | 8.0 | 0.18 s |
| Hold | 0.077 | 0.264 | 12.6 | 8.0 | 0.17 s |
| Hold at the raw threshold (exploratory) | 0.048 | 0.339 | 41.2 | 1.9 | 0.06 s |

Values are means of the 12 held-out runs. An episode begins at an observed transition from a safe to a collision label. We count it as missed if no frame in the episode triggers STOP. Delay is measured for detected episodes, with zero delay when STOP is active at onset. Sequence boundaries and gaps longer than 0.5 s reset the filter. Fourteen outlying timestamps form single-frame segments and contribute no elapsed time to the flip rate.

The adoption rule required at least a 50% reduction in flips, no increase in missed episodes, and increases of at most 0.01 in false-proceed rate and 0.2 s in mean delay. Both filters reduced flips by about 85%, but each missed more complete episodes. Holding the raw threshold fixed in a separate exploratory comparison raised the false-stop rate from 26.7% to 33.9%. The held-out folds informed the choice of decision rule, so these figures describe model selection.

See the [per-run results](filters.json), [selection summary](filter_summary.json) and [fixed-threshold exploration](exploratory_hold_fixed_thr.json). To repeat the selection after training, run `python filter_eval.py` from `collision_model/`. It reads the saved fold logits, evaluates the final model on its calibration fold and writes the selected rule to the local model configuration. The published v1.0.0 configuration predates the explicit `filter` field. Both configurations give the same raw decisions.

## CPU timing

The final MobileNetV3-Small has 1.52 million parameters. On an Intel Core i9-13900HX, ONNX Runtime processed one grayscale crop in 1.21 ms with one thread or 0.74 ms with four threads (medians). Including grayscale conversion, resizing and cropping a synthetic 960 × 720 BGR frame raised the medians to 1.48 ms and 1.00 ms. The timed path ends after the scalar collision score is returned. Each condition used 50 warm-up calls and 500 timed calls. The [full timing results](latency.json) list p50, p95, p99 and the checkpoint used for each architecture. The ResNet-18 benchmark used seed 0, fold 0.

## Reproduction

Run the original DroNet workflow described in the [project README](../../README.md) to build its cache and the three ResNet-8 seed checkpoints. Download the unaugmented [PULP dataset](../../data/README.md#pulp-dronet-v3), then run the following commands from `collision_model/`. The joint-training and backbone scripts require CUDA and load the image tensors onto the GPU. ImageNet initialization downloads the torchvision weights on first use.

```bash
python pulp_data.py --root ../data/pulp_v3/Dataset_PULP_Dronet_v3 --cache cache_pulp
python pulp_finetune.py
python pulp_joint.py
python rescore_fp32.py --run runs/pulp_joint --out runs/pulp_joint/results_fp32.json
python pretrained_cv.py --arch resnet18 --init scratch --out runs/cv_resnet18_scratch_fp32
python pretrained_cv.py --arch resnet18 --init imagenet --out runs/cv_resnet18_imagenet_fp32
python pretrained_cv.py --arch mnv3s --init imagenet --out runs/cv_mnv3s_imagenet_fp32
python adabn.py --runs runs/cv_mnv3s_imagenet_fp32 runs/cv_resnet18_imagenet_fp32 runs/cv_resnet18_scratch_fp32 --out runs/adabn_backbones_fp32
```

To train the final MobileNetV3-Small, calculate its deployment threshold on CPU and evaluate that operating point on DroNet:

```bash
python train_final.py --arch mnv3s --out runs/final_mnv3s_fp32
python evaluate.py --ckpt runs/final_mnv3s_fp32/final.pt --config runs/final_mnv3s_fp32/config.json --out runs/final_mnv3s_fp32/eval
```

To reproduce the three-model latency table, also train the final ResNet-8 and run:

```bash
python train_final.py --arch resnet8 --out runs/final
python bench_backbones.py --out runs/benchmark_backbones_fp32
```

Use the configuration produced alongside each local checkpoint. Repeated training can change the selected epoch and threshold.
