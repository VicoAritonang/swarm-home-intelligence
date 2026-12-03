"""M2 activity models: teacher (Pi) and student (ESP32-sized MLP 64-64-32, docs/11 M2-S)."""

from __future__ import annotations

import torch
from torch import nn

from homeswarm.core.constants import N_ACT_CLASSES


class Student(nn.Module):
    """M2-S: 3-layer MLP (64-64-32) → 32-d embedding + K-way head; ~10–40k params."""

    def __init__(self, in_dim: int, k: int = N_ACT_CLASSES):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 32),
                                  nn.ReLU())
        self.head = nn.Linear(32, k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


class Teacher(nn.Module):
    """Pi-side teacher (wider/deeper MLP stand-in for the M2-T transformer)."""

    def __init__(self, in_dim: int, k: int = N_ACT_CLASSES, h: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(0.1), nn.Linear(h, h),
                                 nn.LayerNorm(h), nn.ReLU(), nn.Dropout(0.1), nn.Linear(h, k))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
