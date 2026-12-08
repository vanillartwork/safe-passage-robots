# Live camera demo on macOS

The demo runs both models locally with OpenCV and ONNX Runtime. The default configuration uses the 640-pixel person detector, a trapezoidal path in the bottom fifth of the image and the collision threshold calibrated for 95% recall. Each frame gets a new STOP or PROCEED decision.

## First run

Open Terminal in `live_demo/`. Download the following three files from the [fusion release](https://github.com/vanillartwork/safe-passage-robots/releases/tag/fused-v1.0.0) into a folder named `models/`. With GitHub CLI:

```bash
gh release download fused-v1.0.0 -R vanillartwork/safe-passage-robots -D models -p collision.onnx -p collision_config.json -p person.onnx
bash run_mac.sh
```

The launcher uses Python 3 (3.12 recommended) to create a local virtual environment and install the dependencies in `requirements.txt`. Allow Terminal to use the camera under System Settings → Privacy & Security → Camera. To use another camera, pass `--camera 1`. To play a recording, pass `--source clip.mp4`.

## Controls

| Key | Action |
|---|---|
| `c`, `p` | Toggle the collision or person branch |
| `t` | Switch between the 95% and 90% collision recall targets |
| `m`, `f` | Mirror the input or toggle fullscreen |
| `r` | Start or finish a recording in `recordings/` |
| `q` or Esc | Quit |

For a smaller person detector input, download `person_320.onnx` or `person_480.onnx` to `models/` and pass `--imgsz 320` or `--imgsz 480`. The published fusion results use 640 pixels. `--coreml` requests CoreML for the person branch on supported installations. The collision branch uses CPU fp32 at both operating points.

## Distance demonstration

For a laptop facing a standing person, `bash run_mac.sh --person-rule distance --no-collision` displays a rough distance based on the person's bounding box. Turn off Center Stage, stand alone at 2 m and press `k` to calibrate. Use `[` and `]` to change the stop distance from its default of 1.5 m. Pose, body size and partial visibility affect this estimate. The [recorded evaluation](../results/fused/) uses the trapezoidal path rule.

Model licenses and credits accompany the release. See the [third-party notices](../THIRD_PARTY_NOTICES.md).
