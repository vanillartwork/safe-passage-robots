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

## Dependencies

The packages listed in `requirements.txt` are installed separately and retain
their respective licenses.
