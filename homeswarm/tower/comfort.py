"""ComfortNet (model T1): occupant thermal sensation from *real* field votes (docs/21 §4.1).

Trained by ``scripts/tower/train_comfortnet.py`` on the ASHRAE Global Thermal Comfort Database II
(109k votes, 393 multifamily buildings, CC-BY-4.0). The same tiny MLP is used in three places:

* in TowerSwarm-Sim as the occupant model: P(dissatisfied) drives complaints / overrides,
* as a reward term (dissatisfied person-minutes) — the RL agents optimise a *data-driven* comfort
  definition instead of a hand-made band,
* on the edge (≈5k params, numpy forward identical to :func:`predict`).

Inputs are the features the building can actually sense or infer: air temperature, RH, air speed
(fan on/off), metabolic rate (zone activity), clothing (season/context), outdoor temperature and the
cooling mode (AC vs naturally ventilated). "Dissatisfied" = |TSV| ≥ 2 (the classic PPD definition).
"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

FEATURES = ("ta", "rh", "vel", "met", "clo", "t_out", "ac_mode", "residential")
TSV_CLASSES = 7  # -3..+3
PREF_CLASSES = 3  # cooler / no change / warmer
MODEL_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "comfortnet.npz"


def _ln(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / jnp.sqrt(var + eps) * g + b


def forward(params, x):
    """x [..., 8] raw features → (tsv_logits [..., 7], pref_logits [..., 3])."""
    h = (x - params["mu"]) / params["sd"]
    for lyr in params["layers"]:
        h = jax.nn.relu(_ln(h @ lyr["w"] + lyr["b"], lyr["g"], lyr["beta"]))
    out = h @ params["head"]["w"] + params["head"]["b"]
    return out[..., :TSV_CLASSES], out[..., TSV_CLASSES:]


def predict(params, x):
    """Returns dict of P(dissatisfied), expected TSV, P(want cooler), P(want warmer)."""
    tl, pl = forward(params, x)
    pt = jax.nn.softmax(tl, -1)
    pp = jax.nn.softmax(pl, -1)
    k = jnp.arange(TSV_CLASSES) - 3
    return {
        "p_dissat": pt[..., 0:2].sum(-1) + pt[..., 5:7].sum(-1),
        "p_hot": pt[..., 5:7].sum(-1),
        "p_cold": pt[..., 0:2].sum(-1),
        "tsv": (pt * k).sum(-1),
        "p_cooler": pp[..., 0],
        "p_warmer": pp[..., 2],
    }


def save(params, path: Path = MODEL_PATH, meta: dict | None = None) -> None:
    import json

    flat = {"mu": np.asarray(params["mu"]), "sd": np.asarray(params["sd"]),
            "head_w": np.asarray(params["head"]["w"]), "head_b": np.asarray(params["head"]["b"])}
    for i, lyr in enumerate(params["layers"]):
        for k, v in lyr.items():
            flat[f"l{i}_{k}"] = np.asarray(v)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, __meta__=np.frombuffer(json.dumps(meta or {}).encode(), dtype=np.uint8), **flat)


def load(path: Path = MODEL_PATH):
    """Load trained ComfortNet; falls back to an analytic PMV-like surrogate if not trained yet."""
    if not path.exists():
        return None
    z = np.load(path)
    n = len({k.split("_")[0] for k in z.files if k.startswith("l")})
    layers = [{k: jnp.asarray(z[f"l{i}_{k}"]) for k in ("w", "b", "g", "beta")} for i in range(n)]
    return {"mu": jnp.asarray(z["mu"]), "sd": jnp.asarray(z["sd"]), "layers": layers,
            "head": {"w": jnp.asarray(z["head_w"]), "b": jnp.asarray(z["head_b"])}}


def surrogate_p_dissat(ta, rh, vel, met, clo, t_out, ac_mode):
    """Fallback when ComfortNet is not trained (CI): logistic around an adaptive neutral temp."""
    t_n = jnp.where(ac_mode > 0.5, 24.5, 17.8 + 0.31 * jnp.clip(t_out, 10.0, 33.5))
    t_eff = ta + 0.03 * (rh - 50.0) - 2.0 * jnp.sqrt(jnp.maximum(vel - 0.1, 0.0)) + 3.0 * (met - 1.1) + 4.0 * (clo - 0.5)
    d = jnp.abs(t_eff - t_n)
    return jax.nn.sigmoid(1.2 * (d - 3.0))


def p_dissat(params, ta, rh, vel, met, clo, t_out, ac_mode, residential=1.0):
    """Broadcasting convenience used by the simulator."""
    if params is None:
        return surrogate_p_dissat(ta, rh, vel, met, clo, t_out, ac_mode)
    shape = jnp.broadcast_shapes(*(jnp.shape(v) for v in (ta, rh, vel, met, clo, t_out, ac_mode)))
    x = jnp.stack([jnp.broadcast_to(jnp.asarray(v, jnp.float32), shape)
                   for v in (ta, rh, vel, met, clo, t_out, ac_mode, residential)], -1)
    return predict(params, x)["p_dissat"]
