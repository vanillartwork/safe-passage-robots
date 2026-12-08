# Fusion results

Each directory contains an original run summary. The default operating point uses the raw collision logit, a fixed threshold of −4.479109 and YOLO11n at 640 × 640 with confidence 0.25. The fused decision is STOP if either the collision threshold is reached or a person box touches the path polygon.

## Labelled photographs

The team supplied one STOP or GO label for each of 30 COCO photographs. There are 16 STOP and 14 GO examples. Each row compares a branch or the fused output to the same frame label. [Run summary](final_test_cpu/summary.json) · [Image sources and labels](../../final_test/)

| Decision | Correct STOP / 16 | Correct GO / 14 | Accuracy |
|---|---:|---:|---:|
| Collision | 16 | 2 | 18/30 |
| Person in path | 13 | 12 | 25/30 |
| Either branch | 16 | 2 | 18/30 |

On this set every person-triggered stop also triggered the collision branch. The fused system missed none of the 16 labelled stops and stopped on 12 of the 14 GO images. The photographs come from COCO train2017. Their overlap with person-detector training has not been established. Treat this as a small integration check.

## Recorded bicycle sequences

The eight `dronet_<sequence>` directories correspond to the eight DroNet test sequences. Across 1,576 frames, the system reported PROCEED on 902, STOP from collision alone on 254, STOP from the person branch alone on 252 and STOP from both on 168. These counts describe model output. The summaries contain no independent person-in-path labels for these videos.

The directories ending in `_cpu_rerun` and `_gpu` repeat GOPR0386 and are excluded from these totals. Paths inside the original JSON identify the local inputs used for each run. Latency covers the two branches after three warm-up frames and excludes capture, decoding and overlay drawing.
