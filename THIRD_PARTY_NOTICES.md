# Third-party notices

## DroNet

The collision architecture, preprocessing conventions, and reference-weight
conversion follow DroNet by the Robotics and Perception Group, University of
Zurich. The upstream copyright and MIT license are preserved in
[third_party/LICENSE-DroNet](third_party/LICENSE-DroNet).

- Source: [uzh-rpg/rpg_public_dronet](https://github.com/uzh-rpg/rpg_public_dronet)
- Paper: [DroNet: Learning to Fly by Driving](https://doi.org/10.1109/LRA.2018.2795643)
- Copyright: 2018 Robotics and Perception Group

The DroNet dataset and released reference weights are obtained separately and
are not included in this repository. This project's MIT license does not
relicense externally downloaded data or weights; their upstream terms apply.
The included `checkpoints/resnet8_s1.pt` was trained for this project on the
DroNet collision dataset and is distinct from the released reference weights.

## PULP-Dronet v3 and ImageNet weights

The [PULP-Dronet v3 dataset](https://zenodo.org/records/13348430) is distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The [collision model release](https://github.com/vanillartwork/safe-passage-robots/releases/tag/collision-v1.0.0) uses the same license for the project's fine-tuned weights, ONNX export and threshold configuration. The repository's MIT license applies to project code, and third-party materials retain their upstream terms.

The ResNet-18 and MobileNetV3-Small experiments use the ImageNet-1K V1 weights provided by torchvision. The training scripts obtain those weights through torchvision. See the [torchvision model documentation](https://docs.pytorch.org/vision/stable/models.html) for attribution and usage information.

## Dependencies

The packages listed in `requirements.txt` are installed separately and retain
their respective licenses.
