"""Student compression for ESP32-S3 (docs/16 §7): post-training int8 quantisation with an exact
integer-arithmetic reference (TFLM-style: int8 weights/activations, int32 accumulators, per-
tensor scales) plus memory accounting. A ``.tflite`` export via ONNX → TFLite is the next
step once the toolchain (onnx2tf / ai-edge-torch) is installed; this module defines the numerics
that export must reproduce.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class QLayer:
    w_q: np.ndarray  # int8 [out, in]
    b_q: np.ndarray  # int32 [out]
    w_scale: float
    in_scale: float
    out_scale: float
    relu: bool


@dataclass
class QModel:
    layers: list[QLayer]
    in_scale: float

    def flash_bytes(self) -> int:
        return sum(lyr.w_q.size + 4 * lyr.b_q.size + 12 for lyr in self.layers)

    def arena_bytes(self, in_dim: int) -> int:
        widths = [in_dim] + [lyr.w_q.shape[0] for lyr in self.layers]
        return 2 * max(widths) + 4 * max(widths)  # ping-pong int8 buffers + int32 accumulator

    def __call__(self, x: np.ndarray) -> np.ndarray:
        q = np.clip(np.round(x / self.in_scale), -128, 127).astype(np.int8)
        for lyr in self.layers:
            acc = q.astype(np.int32) @ lyr.w_q.T.astype(np.int32) + lyr.b_q  # int32 accumulate
            real = acc.astype(np.float64) * (lyr.in_scale * lyr.w_scale)
            if lyr.relu:
                real = np.maximum(real, 0.0)
            q = np.clip(np.round(real / lyr.out_scale), -128, 127).astype(np.int8)
        return q.astype(np.float32) * self.layers[-1].out_scale


def _linear_layers(model: nn.Module) -> list[nn.Linear]:
    return [m for m in model.modules() if isinstance(m, nn.Linear)]


def quantize(model: nn.Module, calib: np.ndarray) -> QModel:
    """PTQ with activation ranges from a calibration set (max-abs per tensor)."""
    model.eval()
    lins = _linear_layers(model)
    acts = [calib]
    x = torch.tensor(calib)
    with torch.no_grad():
        for i, lin in enumerate(lins):
            x = lin(x)
            if i < len(lins) - 1:
                x = torch.relu(x)
            acts.append(x.numpy())
    scales = [max(float(np.abs(a).max()), 1e-6) / 127.0 for a in acts]
    layers = []
    for i, lin in enumerate(lins):
        w = lin.weight.detach().numpy()
        ws = max(float(np.abs(w).max()), 1e-8) / 127.0
        w_q = np.clip(np.round(w / ws), -127, 127).astype(np.int8)
        b_q = np.round(lin.bias.detach().numpy() / (scales[i] * ws)).astype(np.int32)
        layers.append(QLayer(w_q, b_q, ws, scales[i], scales[i + 1], relu=i < len(lins) - 1))
    return QModel(layers, scales[0])
