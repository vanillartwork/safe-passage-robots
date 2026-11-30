"""ImageNet backbones (torchvision) with the same interface as model.ResNet8.

Input (B, 1, 200, 200) in [0, 1]; the grey channel is repeated to RGB and ImageNet-normalized.
Output: collision logit (B,), float32. Default precision is fp32 everywhere; amp=True enables bfloat16
autocast on CUDA during TRAINING only (model.train()); eval-mode forward passes -- validation, checkpoint
selection, thresholds, reloads -- are always fp32. The first, superseded bf16 runs (runs/cv_*_imagenet,
runs/cv_resnet18_scratch) predate this gate and selected epochs/thresholds with bf16 forward passes.
load_any() always returns an fp32 model, so a reloaded checkpoint scores like CPU deployment.

    load_any(path)  ->  ResNet8 for old checkpoints, Backbone when the checkpoint stores "arch".
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torchvision.models as tv


ARCHS = ("resnet18", "mnv3s")


class Backbone(nn.Module):
    def __init__(self, arch: str, pretrained: bool, amp: bool = False):
        super().__init__()
        if arch == "resnet18":
            net = tv.resnet18(weights=tv.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            net.fc = nn.Linear(net.fc.in_features, 1)
        elif arch == "mnv3s":
            net = tv.mobilenet_v3_small(weights=tv.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
            net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, 1)
        else:
            raise ValueError(arch)
        self.arch, self.net, self.amp = arch, net, amp
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        with torch.autocast(x.device.type, torch.bfloat16, enabled=x.is_cuda and self.training and self.amp):
            z = self.net(x)
        return z.float().squeeze(1)

    def l2_params(self):
        return [p for p in self.parameters() if p.ndim > 1]


def load_any(ckpt: Path, device) -> nn.Module:
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    if "arch" not in state:
        from evaluate import load_model
        return load_model(ckpt, device)
    m = Backbone(state["arch"], pretrained=False, amp=False)  # inference in fp32, whatever training used
    m.load_state_dict(state["model"])
    return m.to(device).eval()
