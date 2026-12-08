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

## Fusion release

The [fusion release](https://github.com/vanillartwork/safe-passage-robots/releases/tag/fused-v1.0.0) includes the following separately licensed materials.

| Files | Source and terms |
|---|---|
| `collision.onnx`, `collision_config.json` | Project MobileNetV3-Small trained on DroNet and PULP-Dronet v3 with ImageNet initialization. CC BY-NC-SA 4.0, for noncommercial use only. The ONNX graph matches the collision release. The configuration adds the optional 90% recall operating point. |
| `best.pt`, `person.onnx`, `person_480.onnx`, `person_320.onnx` | The team's fine-tuned Ultralytics YOLO11n person detector and its three fixed-size exports. AGPL-3.0. This also applies to the copy of `person_detector/best.pt` in earlier commits. [Ultralytics licensing](https://www.ultralytics.com/license) · [Upstream source](https://github.com/ultralytics/ultralytics) |
| `demo_fused.mp4` | Project overlays on DroNet test sequences GOPR0382, DSCN2571 and GOPR0386. Original bicycle footage by the Robotics and Perception Group, University of Zurich. [DroNet dataset and citation](https://rpg.ifi.uzh.ch/dronet.html) |

The person exports use Ultralytics 8.4.226. To reproduce an export from `best.pt`, run `yolo export model=best.pt format=onnx imgsz=640 opset=17 simplify=False dynamic=False nms=False`. Use 480 or 320 for the smaller graphs and rename the output before starting the next export. The release supplies the full AGPL-3.0 and CC BY-NC-SA 4.0 texts with the models.

## COCO photographs

The 30 images previously committed under `final_test/` come from Flickr via COCO train2017. The photographers retain their rights, and the license varies by photograph. The [image manifest](final_test/sources.csv) identifies each original, its Flickr page and its license as recorded by COCO. The project supplies the STOP/GO labels separately. [COCO terms of use](https://cocodataset.org/#termsofuse)

## Dependencies

The packages listed in `requirements.txt` are installed separately and retain
their respective licenses.
