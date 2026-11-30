"""Causal temporal filters for the per-frame collision logit, parameterized in SECONDS.

The same class is used for offline evaluation (filter_eval.py) and online deployment (predictor.py), so
what is evaluated is exactly what runs. Time constants are in seconds rather than frames because the
frame rate differs between PULP (~24 fps), DroNet videos and a demo camera.

    raw          score = logit
    ema:TAU      exponential moving average of the logit with time constant TAU s:
                 a = 1 - exp(-dt / TAU), score <- a * logit + (1 - a) * score
    hold:T       causal running maximum of the logit over the last T s. Thresholding it means:
                 STOP as soon as one frame crosses the threshold, PROCEED again only after T s with no
                 frame above it ("fast attack, slow release"). It can only add STOP frames, never
                 delay a STOP, at a given threshold.

A gap longer than RESET_GAP_S between frames resets the filter (new sequence).
"""
from __future__ import annotations

import math
from collections import deque

RESET_GAP_S = 0.5


class TemporalFilter:
    def __init__(self, spec: str = "raw"):
        kind, _, p = spec.partition(":")
        if kind not in ("raw", "ema", "hold") or (kind != "raw") != bool(p):
            raise ValueError(f"bad filter spec {spec!r}; use raw, ema:<seconds> or hold:<seconds>")
        self.spec, self.kind, self.param = spec, kind, float(p) if p else 0.0
        if kind != "raw" and (not math.isfinite(self.param) or self.param <= 0):
            raise ValueError("filter duration must be finite and positive")
        self.reset()

    def reset(self) -> None:
        self.t_last, self.state, self.win = None, None, deque()

    def update(self, z: float, t: float) -> float:
        """Logit z of the frame at time t (seconds, increasing) -> filtered score."""
        if self.t_last is not None and (t - self.t_last > RESET_GAP_S or t < self.t_last):
            self.reset()
        dt = 0.0 if self.t_last is None else t - self.t_last
        self.t_last = t
        if self.kind == "raw":
            return z
        if self.kind == "ema":
            a = 1.0 if self.state is None else 1.0 - math.exp(-dt / self.param)
            self.state = z if self.state is None else a * z + (1 - a) * self.state
            return self.state
        # hold: monotone deque of (t, z) with decreasing z -> running max over (t - T, t]
        while self.win and self.win[-1][1] <= z:
            self.win.pop()
        self.win.append((t, z))
        while len(self.win) > 1 and self.win[0][0] <= t - self.param:  # newest frame always stays
            self.win.popleft()
        return self.win[0][1]


def apply(spec: str, z, t, segs):
    """Batch version for evaluation: z, t (seconds) arrays; segs = list of index arrays in time order."""
    import numpy as np
    out = np.empty(len(z))
    for s in segs:
        f = TemporalFilter(spec)
        for i in s:
            out[i] = f.update(float(z[i]), float(t[i]))
    return out
