"""Federated and gossip learning strategies (docs/03 §3, docs/16 §6).

Implemented directly in PyTorch (a Flower strategy wrapper is a thin layer on top; the
simulation here keeps the exchange explicit so bytes and topology are measured exactly).
"""

from __future__ import annotations

import copy
from collections.abc import Callable

import numpy as np
import torch
from torch import nn

State = dict[str, torch.Tensor]


def get_state(m: nn.Module) -> State:
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def weighted_avg(states: list[State], weights: list[float]) -> State:
    tot = float(sum(weights))
    return {k: sum(s[k] * (w / tot) for s, w in zip(states, weights, strict=True)) for k in states[0]}


def quantize_int8(s: State) -> tuple[State, int]:
    """Per-tensor symmetric int8 with stochastic rounding; returns dequantised state + bytes."""
    out, nbytes = {}, 0
    for k, v in s.items():
        scale = v.abs().max().clamp(min=1e-8) / 127.0
        q = torch.floor(v / scale + torch.rand_like(v)).clamp(-127, 127)
        out[k] = q * scale
        nbytes += v.numel() + 4
    return out, nbytes


def state_bytes(s: State) -> int:
    return sum(v.numel() * 4 for v in s.values())


def local_train(model: nn.Module, x: torch.Tensor, y: torch.Tensor, epochs: int, lr: float, batch: int,
                prox_mu: float = 0.0, global_state: State | None = None, gen: torch.Generator | None = None,
                class_w: torch.Tensor | None = None) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(weight=class_w)
    n = len(x)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, batch):
            b = perm[i : i + batch]
            loss = loss_fn(model(x[b]), y[b])
            if prox_mu > 0 and global_state is not None:
                loss = loss + prox_mu / 2 * sum(((p - global_state[k]) ** 2).sum()
                                                for k, p in model.named_parameters())
            opt.zero_grad()
            loss.backward()
            opt.step()


def fedavg_round(global_model: nn.Module, clients: list[tuple[torch.Tensor, torch.Tensor]], local: Callable,
                 participate: list[bool]) -> tuple[nn.Module, int]:
    states, weights, nbytes = [], [], 0
    g = get_state(global_model)
    for (x, y), on in zip(clients, participate, strict=True):
        if not on or len(x) == 0:
            continue
        m = copy.deepcopy(global_model)
        local(m, x, y, g)
        states.append(get_state(m))
        weights.append(len(x))
        nbytes += 2 * state_bytes(g)  # download + upload
    if states:
        global_model.load_state_dict(weighted_avg(states, weights))
    return global_model, nbytes


def gossip_round(models: list[nn.Module], sizes: list[int], neighbors: Callable[[int], list[int]],
                 rng: np.random.Generator, int8: bool, participate: list[bool]) -> int:
    """Push-pull with one random neighbour per node; merge weighted by sample counts."""
    states = [get_state(m) for m in models]
    nbytes = 0
    order = rng.permutation(len(models))
    for i in order:
        if not participate[i]:
            continue
        cand = [j for j in neighbors(i) if participate[j]]
        if not cand:
            continue
        j = int(rng.choice(cand))
        si, sj = states[i], states[j]
        if int8:
            si, b1 = quantize_int8(si)
            sj, b2 = quantize_int8(sj)
            nbytes += b1 + b2
        else:
            nbytes += state_bytes(si) + state_bytes(sj)
        merged = weighted_avg([si, sj], [sizes[i], sizes[j]])
        states[i] = merged
        states[j] = {k: v.clone() for k, v in merged.items()}
    for m, s in zip(models, states, strict=True):
        m.load_state_dict(s)
    return nbytes
