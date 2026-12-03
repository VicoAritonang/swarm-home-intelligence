"""NumPy re-implementation of the trained actor for compute peers (no JAX/PyTorch on the Pi).

Artifact format (``export_actor``): flat npz with ``layers/<i>/{w,b,g,beta}``, ``head/{w,b}``,
``obs_mean``, ``obs_var`` and a JSON ``__meta__`` (variant, sim version). A test asserts the
numpy forward pass equals the JAX one.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from homeswarm.core.constants import MAX_DEV_PER_ZONE, MAX_ZONES, N_ACTIONS, OBS_DIM


def _ln(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g + b


class NumpyPolicy:
    def __init__(self, layers: list[dict[str, np.ndarray]], head: dict[str, np.ndarray], obs_mean: np.ndarray,
                 obs_var: np.ndarray, meta: dict[str, Any]):
        self.layers, self.head = layers, head
        self.obs_mean, self.obs_var = obs_mean, obs_var
        self.meta = meta
        self.variant = meta.get("variant", "mappo")

    @classmethod
    def load(cls, path: str | Path) -> NumpyPolicy:
        z = np.load(path)
        meta = json.loads(bytes(z["__meta__"]).decode())
        n = 1 + max(int(k.split("/")[1]) for k in z.files if k.startswith("layers/"))
        layers = [{f: z[f"layers/{i}/{f}"] for f in ("w", "b", "g", "beta")} for i in range(n)]
        head = {"w": z["head/w"], "b": z["head/b"]}
        return cls(layers, head, z["obs_mean"], z["obs_var"], meta)

    def logits(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """obs [Z, OBS_DIM] (all zones of the house for 'central', else any batch) → [.., D, A]."""
        if self.meta.get("reward_w") is not None:  # same preference conditioning as in training
            obs = obs.copy()
            obs[..., 12:18] = np.asarray(self.meta["reward_w"], dtype=obs.dtype)
        x = np.clip((obs - self.obs_mean) / np.sqrt(self.obs_var + 1e-8), -10, 10)
        if self.variant == "central":
            assert obs.shape == (MAX_ZONES, OBS_DIM)
            x = np.concatenate([np.broadcast_to(x.reshape(1, -1), (MAX_ZONES, MAX_ZONES * OBS_DIM)),
                                np.eye(MAX_ZONES)], -1)
        for lyr in self.layers:
            x = np.maximum(_ln(x @ lyr["w"] + lyr["b"], lyr["g"], lyr["beta"]), 0.0)
        out = (x @ self.head["w"] + self.head["b"]).reshape(x.shape[:-1] + (MAX_DEV_PER_ZONE, N_ACTIONS))
        return np.where(mask, out, -1e9)

    def act(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return self.logits(obs, mask).argmax(-1).astype(np.int32)


def export_actor(ckpt_path: str | Path, out_path: str | Path) -> dict[str, Any]:
    from homeswarm.agents.mappo import load_checkpoint

    meta, params, norms = load_checkpoint(ckpt_path)
    flat: dict[str, np.ndarray] = {}
    for i, lyr in enumerate(params["actor"]["layers"]):
        for f in ("w", "b", "g", "beta"):
            flat[f"layers/{i}/{f}"] = np.asarray(lyr[f], np.float32)
    flat["head/w"] = np.asarray(params["actor"]["head"]["w"], np.float32)
    flat["head/b"] = np.asarray(params["actor"]["head"]["b"], np.float32)
    flat["obs_mean"] = np.asarray(norms["obs"]["mean"], np.float32)
    flat["obs_var"] = np.asarray(norms["obs"]["var"], np.float32)
    m = {"variant": meta["config"]["variant"], "sim_version": meta["sim_version"], "obs_dim": OBS_DIM,
         "n_slots": MAX_DEV_PER_ZONE, "n_actions": N_ACTIONS, "seed": meta["config"]["seed"],
         "reward_w": meta["config"].get("house_overrides", {}).get("reward_w")}
    np.savez(out_path, __meta__=np.frombuffer(json.dumps(m).encode(), dtype=np.uint8), **flat)
    return m
