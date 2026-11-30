"""Numerical precision helpers.

Training may use TF32 (cuDNN default); every score used for model selection, thresholds or reported
metrics is computed in strict fp32 (TF32 off), which matches CPU fp32 deployment closely.
"""
from contextlib import contextmanager

import torch


@contextmanager
def strict_fp32():
    prev = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = prev
