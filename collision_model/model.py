"""PyTorch re-implementation of DroNet's ResNet-8 (rpg_public_dronet/cnn_models.py).

Layer order, BatchNorm settings (eps=1e-3, momentum=0.99) and TensorFlow-style
'same' padding match the Keras original, so the released Keras weights can be
loaded with convert_keras_weights.py.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv2dSame(nn.Conv2d):
    """Conv2d with TensorFlow 'same' padding (extra pixel goes bottom/right)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ih, iw = x.shape[-2:]
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph = max((math.ceil(ih / sh) - 1) * sh + kh - ih, 0)
        pw = max((math.ceil(iw / sw) - 1) * sw + kw - iw, 0)
        if ph or pw:
            x = F.pad(x, [pw // 2, pw - pw // 2, ph // 2, ph - ph // 2])
        return F.conv2d(x, self.weight, self.bias, self.stride, 0, self.dilation, self.groups)


def _bn(c: int) -> nn.BatchNorm2d:
    # Keras momentum 0.99 == PyTorch momentum 0.01
    return nn.BatchNorm2d(c, eps=1e-3, momentum=0.01)


class ResBlock(nn.Module):
    """Pre-activation residual block: BN-ReLU-Conv(s2)-BN-ReLU-Conv + 1x1(s2) skip."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.bn1 = _bn(cin)
        self.conv1 = Conv2dSame(cin, cout, 3, stride=2)
        self.bn2 = _bn(cout)
        self.conv2 = Conv2dSame(cout, cout, 3, stride=1)
        self.skip = Conv2dSame(cin, cout, 1, stride=2)
        for conv in (self.conv1, self.conv2):
            nn.init.kaiming_normal_(conv.weight, nonlinearity="relu")
            nn.init.zeros_(conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(F.relu(self.bn1(x)))
        y = self.conv2(F.relu(self.bn2(y)))
        return self.skip(x) + y

    def l2_params(self):
        """Weights that carry the Keras l2(1e-4) regularizer."""
        return [self.conv1.weight, self.conv2.weight]


class ResNet8(nn.Module):
    """Input: (B, 1, 200, 200) in [0, 1]. Output: collision logit (B,), plus steering if enabled."""

    def __init__(self, in_channels: int = 1, with_steering: bool = False, dropout: float = 0.5):
        super().__init__()
        self.conv1 = Conv2dSame(in_channels, 32, 5, stride=2)
        self.pool = nn.MaxPool2d(3, stride=2)
        self.block1 = ResBlock(32, 32)
        self.block2 = ResBlock(32, 64)
        self.block3 = ResBlock(64, 128)
        self.dropout = nn.Dropout(dropout)
        feat = 128 * 7 * 7  # for 200x200 input
        self.coll = nn.Linear(feat, 1)
        self.steer = nn.Linear(feat, 1) if with_steering else None

    def features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.conv1(x))
        x = self.block3(self.block2(self.block1(x)))
        return self.dropout(F.relu(torch.flatten(x, 1)))

    def forward(self, x: torch.Tensor):
        f = self.features(x)
        logit = self.coll(f).squeeze(1)
        if self.steer is None:
            return logit
        return logit, self.steer(f).squeeze(1)

    def l2_params(self):
        return [p for b in (self.block1, self.block2, self.block3) for p in b.l2_params()]


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    m = ResNet8()
    out = m(torch.zeros(2, 1, 200, 200))
    print(out.shape, f"{count_params(m):,} parameters")
