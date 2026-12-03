"""MF-MAPPO / IPPO for TowerSwarm in pure JAX (docs/22 §3).

* **One shared actor for every agent in the tower** (≈100–135 per building): public zones, demand-flex
  units and the plant agent. Heterogeneity comes from the agent-type one-hot and per-type action masks;
  the actor only sees its local observation + stigmergic neighbour/map features → decentralised execution.
* **Mean-field centralised critic** (``mfmappo``): own observation ⊕ 16 building-level aggregates. It scales
  to hundreds of agents where a concatenated global state would not (Yang et al. 2018, mean-field MARL).
  ``ippo`` = critic on the local observation only.
* **Per-agent-type advantage normalisation**: reward scales differ ~10× between a studio and the lobby.
* Same PPO checklist as ``homeswarm.agents.mappo`` (obs/value normalisation, LayerNorm MLPs, masked
  softmax, clipped objective, linear LR decay, whole rollout under ``lax.scan``).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from homeswarm.agents import networks as nn
from homeswarm.agents.mappo import _flatten, _unflatten
from homeswarm.tower import building_gen as bg
from homeswarm.tower import spec as S
from homeswarm.tower.env import OBS_DIM, WS_DIM, Obs, TowerEnv

Z, H, O = S.MAX_Z, S.N_HEADS, S.N_OPT
TYPE_SLICE = slice(22, 22 + S.N_AGENT_TYPES)  # agent-type one-hot inside the observation
K_ACT = 160  # learner works on the active agent slots only (≤ ~155 per tower), gathered per building


def active_idx(amask):
    """[N, Z] agent mask → [N, K_ACT] slot indices, active slots first (stable)."""
    return jnp.argsort(~amask, axis=-1, stable=True)[:, :K_ACT]


def gather(x, idx):
    return jax.vmap(lambda a, i: a[i])(x, idx)


@dataclass
class TowerPPOConfig:
    variant: str = "mfmappo"  # or "ippo"
    n_envs: int = 8
    rollout: int = 96
    total_agent_steps: int = 40_000_000
    train_days: int = 2
    gamma: float = 0.98
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatches: int = 4
    lr: float = 3e-4
    ent_start: float = 0.01
    ent_end: float = 0.002
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: tuple[int, ...] = (256, 256)
    seed: int = 0
    split: str = "train"
    eval_every: int = 20
    eval_buildings: int = 8
    eval_days: int = 2


class Batch(NamedTuple):
    obs: jnp.ndarray
    world: jnp.ndarray
    mask: jnp.ndarray
    agent_mask: jnp.ndarray
    action: jnp.ndarray
    logp: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    done: jnp.ndarray


def critic_dim(variant: str) -> int:
    return OBS_DIM + WS_DIM if variant == "mfmappo" else OBS_DIM


def init_actor(key, hidden):
    return nn.init_mlp(key, (OBS_DIM, *hidden), H * O, 0.01)


def init_critic(key, variant, hidden):
    return nn.init_mlp(key, (critic_dim(variant), *hidden), 1, 1.0)


def logits_fn(actor, norms, obs, mask):
    x = nn.RunningNorm.apply(norms["obs"], obs)
    lg = nn.mlp(actor, x).reshape(obs.shape[:-1] + (H, O))
    return jnp.where(mask, lg, -1e9)


def value_fn(critic, norms, variant, obs, world):
    x = nn.RunningNorm.apply(norms["world"], world) if variant == "mfmappo" else nn.RunningNorm.apply(norms["obs"], obs)
    return nn.mlp(critic, x)[..., 0]


def sample_buildings(cfg: TowerPPOConfig, round_idx: int):
    p = bg.batch(cfg.split, cfg.n_envs, days=cfg.train_days, start=cfg.seed * 7919 + round_idx * cfg.n_envs)
    return jax.tree_util.tree_map(jnp.asarray, p)


def make_train(cfg: TowerPPOConfig, env: TowerEnv):
    v_reset = jax.vmap(env.reset)
    v_step = jax.vmap(env.step)
    tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm),
                     optax.adam(optax.linear_schedule(cfg.lr, cfg.lr * 0.1, 10_000), eps=1e-5))

    def init(key):
        k1, k2 = jax.random.split(key)
        params = {"actor": init_actor(k1, cfg.hidden), "critic": init_critic(k2, cfg.variant, cfg.hidden)}
        norms = {"obs": nn.RunningNorm.init(OBS_DIM), "world": nn.RunningNorm.init(OBS_DIM + WS_DIM),
                 "ret": {"mean": jnp.float32(0.0), "var": jnp.float32(1.0), "count": jnp.float32(1e-4)}}
        return params, tx.init(params), norms

    @jax.jit
    def rollout(params, norms, st, obs, bld, idx, key):
        n_idx = jnp.arange(cfg.n_envs)[:, None]

        def one(carry, _):
            st, obs, k = carry
            k, ka, ke = jax.random.split(k, 3)
            o, w, m, am = (gather(x, idx) for x in (obs.obs, obs.world, obs.mask, obs.agent_mask))
            lg = logits_fn(params["actor"], norms, o, m)
            a = jax.random.categorical(ka, lg, axis=-1)
            logp = (jax.nn.log_softmax(lg, -1) * jax.nn.one_hot(a, O)).sum((-1, -2))
            v = value_fn(params["critic"], norms, cfg.variant, o, w)
            v = v * jnp.sqrt(norms["ret"]["var"] + 1e-8) + norms["ret"]["mean"]
            a_full = jnp.zeros((cfg.n_envs, Z, H), jnp.int32).at[n_idx, idx].set(a.astype(jnp.int32))
            obs2, st2, r, done, info = v_step(jax.random.split(ke, cfg.n_envs), st, a_full, bld)
            tr = Batch(o, w, m, am, a, logp, v, gather(r, idx), done)
            return (st2, obs2, k), (tr, info["cost"], info["dissat_ph"], info["p_grid"])

        (st, obs, _), (traj, cost, dis, pg) = jax.lax.scan(one, (st, obs, key), None, cfg.rollout)
        last_v = value_fn(params["critic"], norms, cfg.variant, gather(obs.obs, idx), gather(obs.world, idx))
        last_v = last_v * jnp.sqrt(norms["ret"]["var"] + 1e-8) + norms["ret"]["mean"]
        return st, obs, traj, last_v, {"cost_day": cost.sum(0).mean() * S.STEPS_PER_DAY / cfg.rollout,
                                      "dissat_day": dis.sum(0).mean() * S.STEPS_PER_DAY / cfg.rollout,
                                      "peak": pg.max()}

    def gae(traj, last_v):
        def back(carry, x):
            adv_n, v_n = carry
            r, v, d = x
            nt = 1.0 - d[..., None].astype(jnp.float32)
            delta = r + cfg.gamma * v_n * nt - v
            adv = delta + cfg.gamma * cfg.gae_lambda * nt * adv_n
            return (adv, v), adv

        _, adv = jax.lax.scan(back, (jnp.zeros_like(last_v), last_v), (traj.reward, traj.value, traj.done), reverse=True)
        return adv, adv + traj.value

    @jax.jit
    def update(params, opt_state, norms, traj: Batch, last_v, key, frac):
        adv, ret = gae(traj, last_v)
        w = traj.agent_mask.astype(jnp.float32)
        rn = norms["ret"]
        n = w.sum()
        bm = (ret * w).sum() / n
        bv = (((ret - bm) ** 2) * w).sum() / n
        tot = rn["count"] + n
        d = bm - rn["mean"]
        nm = rn["mean"] + d * n / tot
        nv = (rn["var"] * rn["count"] + bv * n + d**2 * rn["count"] * n / tot) / tot
        norms = {**norms, "ret": {"mean": nm, "var": nv, "count": tot}}
        ret_n = (ret - nm) / jnp.sqrt(nv + 1e-8)
        # per-agent-type advantage normalisation
        types = traj.obs[..., TYPE_SLICE]  # [T, N, Z, nT]
        wt = types * w[..., None]
        cnt = jnp.maximum(wt.sum((0, 1, 2)), 1.0)
        mu = (wt * adv[..., None]).sum((0, 1, 2)) / cnt
        var = (wt * (adv[..., None] - mu) ** 2).sum((0, 1, 2)) / cnt
        adv = (adv - (types * mu).sum(-1)) / jnp.sqrt((types * var).sum(-1) + 1e-8)
        ent_coef = cfg.ent_start + frac * (cfg.ent_end - cfg.ent_start)
        M = traj.reward.size
        data = {"obs": traj.obs.reshape(M, -1), "world": traj.world.reshape(M, -1), "mask": traj.mask.reshape(M, H, O),
                "w": w.reshape(M), "a": traj.action.reshape(M, H), "logp": traj.logp.reshape(M),
                "adv": adv.reshape(M), "ret": ret_n.reshape(M)}

        def loss_fn(p, mb):
            lg = logits_fn(p["actor"], norms, mb["obs"], mb["mask"])
            lp_all = jax.nn.log_softmax(lg, -1)
            logp = (lp_all * jax.nn.one_hot(mb["a"], O)).sum((-1, -2))
            ent = -(jnp.where(mb["mask"], jnp.exp(lp_all) * lp_all, 0.0)).sum((-1, -2))
            ratio = jnp.exp(logp - mb["logp"])
            ww = mb["w"]
            nn_ = jnp.maximum(ww.sum(), 1.0)
            pg = -(jnp.minimum(ratio * mb["adv"], jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * mb["adv"]) * ww).sum() / nn_
            v = value_fn(p["critic"], norms, cfg.variant, mb["obs"], mb["world"])
            vl = (((v - mb["ret"]) ** 2) * ww).sum() / nn_
            entropy = (ent * ww).sum() / nn_
            kl = (((ratio - 1) - jnp.log(ratio)) * ww).sum() / nn_
            return pg + cfg.vf_coef * vl - ent_coef * entropy, (pg, vl, entropy, kl)

        def epoch(carry, k):
            p, os_ = carry
            perm = jax.random.permutation(k, M)
            mbs = jax.tree_util.tree_map(lambda x: x[perm].reshape((cfg.minibatches, -1) + x.shape[1:]), data)

            def mb_step(c, mb):
                p_, o_ = c
                (loss, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p_, mb)
                upd, o_ = tx.update(g, o_, p_)
                return (optax.apply_updates(p_, upd), o_), (loss, *aux)

            return jax.lax.scan(mb_step, (p, os_), mbs)

        (params, opt_state), stats = jax.lax.scan(epoch, (params, opt_state), jax.random.split(key, cfg.epochs))
        stats = jax.tree_util.tree_map(lambda x: x.mean(), stats)
        norms = {**norms, "obs": nn.RunningNorm.update(norms["obs"], traj.obs, traj.agent_mask),
                 "world": nn.RunningNorm.update(norms["world"], traj.world, traj.agent_mask)}
        return params, opt_state, norms, stats

    return init, rollout, update, v_reset


def greedy_policy(params, norms):
    def f(key, obs: Obs, st, p):
        return jnp.argmax(logits_fn(params["actor"], norms, obs.obs, obs.mask), -1).astype(jnp.int32)

    return f


def stochastic_policy(params, norms):
    def f(key, obs: Obs, st, p):
        return jax.random.categorical(key, logits_fn(params["actor"], norms, obs.obs, obs.mask), -1).astype(jnp.int32)

    return f


def train(cfg: TowerPPOConfig, out_dir: str | Path, log=print, eval_fn=None) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = TowerEnv()
    init, rollout, update, v_reset = make_train(cfg, env)
    key = jax.random.PRNGKey(cfg.seed)
    key, k0 = jax.random.split(key)
    params, opt_state, norms = init(k0)
    bld = sample_buildings(cfg, 0)
    idx = active_idx(bld.amask)
    agents_per_env = float(np.asarray(bld.amask).sum(1).mean())
    n_updates = max(1, int(cfg.total_agent_steps / (cfg.n_envs * cfg.rollout * agents_per_env)))
    refresh = max(1, (cfg.train_days * S.STEPS_PER_DAY) // cfg.rollout)
    key, kr = jax.random.split(key)
    obs, st = v_reset(jax.random.split(kr, cfg.n_envs), bld)
    hist, agent_steps, t0, best = [], 0, time.time(), (-np.inf, None)
    for u in range(n_updates):
        if u > 0 and u % refresh == 0:
            bld = sample_buildings(cfg, u // refresh)
            idx = active_idx(bld.amask)
            key, kr = jax.random.split(key)
            obs, st = v_reset(jax.random.split(kr, cfg.n_envs), bld)
        key, k1, k2 = jax.random.split(key, 3)
        st, obs, traj, last_v, rs = rollout(params, norms, st, obs, bld, idx, k1)
        params, opt_state, norms, stats = update(params, opt_state, norms, traj, last_v, k2, u / n_updates)
        agent_steps += int(traj.agent_mask.sum())
        row = {"update": u, "agent_steps": agent_steps, "wall_s": round(time.time() - t0, 1),
               "loss": float(stats[0]), "pg": float(stats[1]), "vloss": float(stats[2]), "entropy": float(stats[3]),
               "kl": float(stats[4]),
               "reward_mean": float((traj.reward * traj.agent_mask).sum() / traj.agent_mask.sum()),
               "train_cost_day": float(rs["cost_day"]), "train_dissat_day": float(rs["dissat_day"])}
        if eval_fn is not None and (u % cfg.eval_every == 0 or u == n_updates - 1):
            ev = eval_fn(greedy_policy(params, norms))
            row.update(ev)
            if ev["val_return_day"] > best[0]:
                best = (ev["val_return_day"], u)
                save_checkpoint(out / "best.npz", cfg, params, norms)
        hist.append(row)
        if u % 5 == 0 or u == n_updates - 1:
            log(json.dumps(row))
    save_checkpoint(out / "checkpoint.npz", cfg, params, norms)
    (out / "history.json").write_text(json.dumps(hist, indent=1))
    return {"params": params, "norms": norms, "history": hist, "best_update": best[1]}


def save_checkpoint(path, cfg: TowerPPOConfig, params, norms):
    flat = _flatten({"params": params, "norms": norms})
    meta = {"config": {**asdict(cfg), "hidden": list(cfg.hidden)}, "obs_dim": OBS_DIM, "kind": "tower"}
    np.savez(path, __meta__=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8), **flat)


def load_checkpoint(path):
    z = np.load(path)
    meta = json.loads(bytes(z["__meta__"]).decode())
    tree = _unflatten({k: z[k] for k in z.files if k != "__meta__"})
    return meta, jax.tree_util.tree_map(jnp.asarray, tree["params"]), jax.tree_util.tree_map(jnp.asarray, tree["norms"])
