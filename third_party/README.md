# Optional DroNet reference weights

The released DroNet Keras weights provide a reference for comparison with the
retrained collision models. They are not required to train a new model or evaluate
the checkpoint included in this repository.

## Download

Place `model_weights.h5` from the
[DroNet repository](https://github.com/uzh-rpg/rpg_public_dronet/tree/master/model)
at `third_party/dronet/model_weights.h5`.

From the repository root, on Linux or macOS:

```bash
mkdir -p third_party/dronet
curl -L -o third_party/dronet/model_weights.h5 \
  https://github.com/uzh-rpg/rpg_public_dronet/raw/master/model/model_weights.h5
```

On Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force third_party/dronet
curl.exe -L -o third_party/dronet/model_weights.h5 https://github.com/uzh-rpg/rpg_public_dronet/raw/master/model/model_weights.h5
```

## Convert and evaluate

After [preparing the dataset](../data/README.md), run from the repository root:

```bash
cd collision_model
python convert_keras_weights.py
python evaluate.py --ckpt runs/dronet_keras/dronet_keras.pt --holdout 0
```

The converter maps convolution, batch-normalization, and dense-layer weights into
the PyTorch model, including the change in flattening order. It retains both
original output heads; evaluation uses only the collision output. The conversion
script does not run a Keras/PyTorch numerical equivalence test.

`--holdout 0` uses the official validation split because the reference weights were
trained on the official training data. Its validation-selected threshold is
therefore not directly comparable with thresholds from the retrained models,
which use an expanded validation split.

The upstream repository is released under the
[MIT License](https://github.com/uzh-rpg/rpg_public_dronet/blob/master/LICENSE),
copyright 2018 Robotics and Perception Group, University of Zurich. Downloaded
reference weights are excluded from version control.
