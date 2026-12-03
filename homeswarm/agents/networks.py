"""Tiny pure-JAX networks (param dicts) so the exact same forward pass can be re-implemented
in numpy on the peers (``policy_np.py``) without a DL framework (docs/14 §6 Tier G: LayerNorm
everywhere, orthogonal init)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from homeswarm.core.constants import MAX_DEV_PER_ZONE, N_ACTIONS


def _ortho(key, shape, gain):
    return jax.nn.initializers.orthogonal(gain)(key, shape, jnp.float32)


def init_mlp(key, sizes, out_dim, out_gain):
    keys = jax.random.split(key, len(sizes))
    layers = []
    for i in range(len(sizes) - 1):
        layers.append({
            "w": _ortho(keys[i], (sizes[i], sizes[i + 1]), np.sqrt(2)),
            "b": jnp.zeros(sizes[i + 1]),
            "g": jnp.ones(sizes[i + 1]),
            "beta": jnp.zeros(sizes[i + 1]),
        })
    head = {"w": _ortho(keys[-1], (sizes[-1], out_dim), out_gain), "b": jnp.zeros(out_dim)}
    return {"layers": layers, "head": head}


def layer_norm(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / jnp.sqrt(var + eps) * g + b


def mlp(params, x):
    for lyr in params.get("layers", ()):  # empty layer lists vanish in npz checkpoints
        x = jax.nn.relu(layer_norm(x @ lyr["w"] + lyr["b"], lyr["g"], lyr["beta"]))
    return x @ params["head"]["w"] + params["head"]["b"]


def init_actor(key, in_dim, hidden=(256, 256)):
    return init_mlp(key, (in_dim, *hidden), MAX_DEV_PER_ZONE * N_ACTIONS, 0.01)


def init_critic(key, in_dim, hidden=(256, 256)):
    return init_mlp(key, (in_dim, *hidden), 1, 1.0)


def actor_logits(params, x, mask):
    logits = mlp(params, x).reshape(x.shape[:-1] + (MAX_DEV_PER_ZONE, N_ACTIONS))
    return jnp.where(mask, logits, -1e9)  # masking before softmax (docs/16 §5)


def critic_value(params, x):
    return mlp(params, x)[..., 0]


class RunningNorm:
    """Running mean/var (Welford, batched). Stored with the model and frozen at export."""

    @staticmethod
    def init(dim):
        return {"mean": jnp.zeros(dim), "var": jnp.ones(dim), "count": jnp.float32(1e-4)}

    @staticmethod
    def update(stats, x, w):
        """x [..., dim], w [...] sample weights (agent mask)."""
        x = x.reshape(-1, x.shape[-1])
        w = w.reshape(-1).astype(jnp.float32)
        n = w.sum()
        mean_b = (x * w[:, None]).sum(0) / jnp.maximum(n, 1.0)
        var_b = (((x - mean_b) ** 2) * w[:, None]).sum(0) / jnp.maximum(n, 1.0)
        tot = stats["count"] + n
        delta = mean_b - stats["mean"]
        mean = stats["mean"] + delta * n / tot
        m2 = stats["var"] * stats["count"] + var_b * n + delta**2 * stats["count"] * n / tot
        return {"mean": mean, "var": m2 / tot, "count": tot}

    @staticmethod
    def apply(stats, x, clip=10.0):
        return jnp.clip((x - stats["mean"]) / jnp.sqrt(stats["var"] + 1e-8), -clip, clip)
