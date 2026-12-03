"""MAPPO / IPPO / centralised PPO in pure JAX (PureJaxRL style, docs/14 Tier B, docs/16 §5).

Variants (E1):
* ``mappo``   — shared actor on the *local* observation, centralised critic on the global
                state (CTDE). Execution is fully decentralised.
* ``ippo``    — shared actor and critic both on the local observation.
* ``central`` — one controller that sees *all* zones' observations (single-agent PPO with
                factored per-zone heads; parameters shared across the per-zone heads).

Checklist from docs/16 §5 implemented: running obs normalisation (stored with the model),
value normalisation, orthogonal init + LayerNorm, grad clipping, linear lr decay, Adam ε=1e-5,
masking before softmax with masks stored in the buffer, whole rollout under ``lax.scan``.
Not yet: GRU memory (feed-forward policy + memory-proxy features), PLR (DR uniform).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from homeswarm import SIM_VERSION
from homeswarm.agents import networks as nn
from homeswarm.core.constants import MAX_ZONES, OBS_DIM
from homeswarm.sim import house_gen
from homeswarm.sim.env import WS_DIM, HomeSwarmEnv, Obs


@dataclass
class PPOConfig:
    variant: str = "mappo"
    n_envs: int = 32
    rollout: int = 128
    total_agent_steps: int = 10_000_000
    train_days: int = 2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatches: int = 4
    lr: float = 5e-4
    ent_start: float = 0.01
    ent_end: float = 0.001
    vf_coef: float = 1.0
    max_grad_norm: float = 0.5
    hidden: tuple[int, ...] = (256, 256)
    seed: int = 0
    split: str = "train"
    eval_every: int = 25
    eval_houses: int = 16
    eval_days: int = 2
    house_overrides: dict[str, Any] = field(default_factory=dict)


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


def actor_in_dim(variant: str) -> int:
    return OBS_DIM * MAX_ZONES + MAX_ZONES if variant == "central" else OBS_DIM


def critic_in_dim(variant: str) -> int:
    return OBS_DIM if variant == "ippo" else WS_DIM


def actor_input(variant, obs_n):
    """obs_n [..., Z, OBS_DIM] (normalised) → actor input [..., Z, in_dim]."""
    if variant != "central":
        return obs_n
    lead = obs_n.shape[:-2]
    flat = obs_n.reshape(lead + (1, MAX_ZONES * OBS_DIM))
    flat = jnp.broadcast_to(flat, lead + (MAX_ZONES, MAX_ZONES * OBS_DIM))
    ids = jnp.broadcast_to(jnp.eye(MAX_ZONES), lead + (MAX_ZONES, MAX_ZONES))
    return jnp.concatenate([flat, ids], -1)


def critic_input(variant, obs_n, world_n):
    return obs_n if variant == "ippo" else world_n


def sample_houses(cfg: PPOConfig, round_idx: int):
    params, _ = house_gen.batch(cfg.split, cfg.n_envs, days=cfg.train_days,
                                start=(cfg.seed * 7919 + round_idx * cfg.n_envs) % 1000)
    if cfg.house_overrides:
        params = house_gen.replace(params, **cfg.house_overrides)
    return jax.tree_util.tree_map(jnp.asarray, params)


def make_train(cfg: PPOConfig, env: HomeSwarmEnv | None = None):
    env = env or HomeSwarmEnv()
    v_reset = jax.vmap(env.reset)
    v_step = jax.vmap(env.step)
    n_updates = max(1, cfg.total_agent_steps // (cfg.n_envs * cfg.rollout * 5))  # ≈5 active agents/house
    refresh_every = max(1, (cfg.train_days * 1440) // cfg.rollout - 1)
    tx = optax.chain(
        optax.clip_by_global_norm(cfg.max_grad_norm),
        optax.adam(optax.linear_schedule(cfg.lr, 0.0, n_updates * cfg.epochs * cfg.minibatches), eps=1e-5),
    )

    def init(key):
        k1, k2 = jax.random.split(key)
        actor = nn.init_actor(k1, actor_in_dim(cfg.variant), cfg.hidden)
        critic = nn.init_critic(k2, critic_in_dim(cfg.variant), cfg.hidden)
        params = {"actor": actor, "critic": critic}
        norms = {"obs": nn.RunningNorm.init(OBS_DIM), "world": nn.RunningNorm.init(WS_DIM),
                 "ret": {"mean": jnp.float32(0.0), "var": jnp.float32(1.0), "count": jnp.float32(1e-4)}}
        return params, tx.init(params), norms

    def policy_dist(params, norms, obs: Obs):
        x = actor_input(cfg.variant, nn.RunningNorm.apply(norms["obs"], obs.obs))
        return nn.actor_logits(params["actor"], x, obs.mask)

    def value(params, norms, obs: Obs):
        on = nn.RunningNorm.apply(norms["obs"], obs.obs)
        wn = nn.RunningNorm.apply(norms["world"], obs.world)
        return nn.critic_value(params["critic"], critic_input(cfg.variant, on, wn))

    @jax.jit
    def rollout(params, norms, env_state, last_obs, houses, key):
        def one(carry, _):
            st, obs, k = carry
            k, ka, ke = jax.random.split(k, 3)
            logits = policy_dist(params, norms, obs)
            a = jax.random.categorical(ka, logits, axis=-1)
            logp = (jax.nn.log_softmax(logits, -1) * jax.nn.one_hot(a, logits.shape[-1])).sum((-1, -2))
            v_n = value(params, norms, obs)
            v = v_n * jnp.sqrt(norms["ret"]["var"] + 1e-8) + norms["ret"]["mean"]
            obs2, st2, r, done, info = v_step(jax.random.split(ke, cfg.n_envs), st, a, houses)
            tr = Batch(obs.obs, obs.world, obs.mask, obs.agent_mask, a, logp, v, r, done)
            return (st2, obs2, k), (tr, info["tdh"], info["energy_kwh"], info["overrides"])

        (st, obs, _), (traj, tdh, ekwh, ov) = jax.lax.scan(one, (env_state, last_obs, key), None, cfg.rollout)
        last_v = value(params, norms, obs) * jnp.sqrt(norms["ret"]["var"] + 1e-8) + norms["ret"]["mean"]
        return st, obs, traj, last_v, {"tdh": tdh.sum(0).mean(), "kwh": ekwh.sum(0).mean(), "ov": ov.sum(0).mean()}

    def gae(traj: Batch, last_v):
        def back(carry, x):
            adv_next, v_next = carry
            r, v, d = x
            nonterm = 1.0 - d[..., None].astype(jnp.float32)
            delta = r + cfg.gamma * v_next * nonterm - v
            adv = delta + cfg.gamma * cfg.gae_lambda * nonterm * adv_next
            return (adv, v), adv

        _, adv = jax.lax.scan(back, (jnp.zeros_like(last_v), last_v), (traj.reward, traj.value, traj.done),
                              reverse=True)
        return adv, adv + traj.value

    @jax.jit
    def update(params, opt_state, norms, traj: Batch, last_v, key, frac):
        adv, ret = gae(traj, last_v)
        w = traj.agent_mask.astype(jnp.float32)
        # value normalisation (running stats of returns)
        rn = norms["ret"]
        n = w.sum()
        bm = (ret * w).sum() / n
        bv = (((ret - bm) ** 2) * w).sum() / n
        tot = rn["count"] + n
        d = bm - rn["mean"]
        new_mean = rn["mean"] + d * n / tot
        new_var = (rn["var"] * rn["count"] + bv * n + d**2 * rn["count"] * n / tot) / tot
        norms = {**norms, "ret": {"mean": new_mean, "var": new_var, "count": tot}}
        ret_n = (ret - new_mean) / jnp.sqrt(new_var + 1e-8)
        adv_mean = (adv * w).sum() / n
        adv_std = jnp.sqrt((((adv - adv_mean) ** 2) * w).sum() / n + 1e-8)
        adv = (adv - adv_mean) / adv_std
        ent_coef = cfg.ent_start + frac * (cfg.ent_end - cfg.ent_start)

        flat = lambda x: x.reshape((-1,) + x.shape[3:]) if x.ndim > 3 else x.reshape(-1)  # noqa: E731
        T, N = traj.reward.shape[:2]
        # minibatch over (T, N) envs-time, keeping all zones of a house together (central variant needs them)
        data = {
            "obs": traj.obs.reshape(T * N, MAX_ZONES, -1),
            "world": traj.world.reshape(T * N, MAX_ZONES, -1),
            "mask": traj.mask.reshape((T * N,) + traj.mask.shape[2:]),
            "w": w.reshape(T * N, MAX_ZONES),
            "a": traj.action.reshape((T * N,) + traj.action.shape[2:]),
            "logp": traj.logp.reshape(T * N, MAX_ZONES),
            "adv": adv.reshape(T * N, MAX_ZONES),
            "ret": ret_n.reshape(T * N, MAX_ZONES),
        }
        del flat

        def loss_fn(p, mb):
            o = Obs(mb["obs"], mb["mask"], mb["world"], mb["w"] > 0)
            logits = policy_dist(p, norms, o)
            logp_all = jax.nn.log_softmax(logits, -1)
            logp = (logp_all * jax.nn.one_hot(mb["a"], logits.shape[-1])).sum((-1, -2))
            probs = jnp.exp(logp_all)
            ent = -(jnp.where(mb["mask"], probs * logp_all, 0.0)).sum((-1, -2))
            ratio = jnp.exp(logp - mb["logp"])
            s1 = ratio * mb["adv"]
            s2 = jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * mb["adv"]
            ww = mb["w"]
            nn_ = jnp.maximum(ww.sum(), 1.0)
            pg = -(jnp.minimum(s1, s2) * ww).sum() / nn_
            v = value(p, norms, o)
            vl = (((v - mb["ret"]) ** 2) * ww).sum() / nn_
            entropy = (ent * ww).sum() / nn_
            approx_kl = (((ratio - 1) - jnp.log(ratio)) * ww).sum() / nn_
            clipfrac = ((jnp.abs(ratio - 1) > cfg.clip) * ww).sum() / nn_
            return pg + cfg.vf_coef * vl - ent_coef * entropy, (pg, vl, entropy, approx_kl, clipfrac)

        def epoch(carry, k):
            p, os_ = carry
            perm = jax.random.permutation(k, T * N)
            mbs = jax.tree_util.tree_map(lambda x: x[perm].reshape((cfg.minibatches, -1) + x.shape[1:]), data)

            def mb_step(c, mb):
                p_, o_ = c
                (loss, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p_, mb)
                upd, o_ = tx.update(g, o_, p_)
                return (optax.apply_updates(p_, upd), o_), (loss, *aux)

            (p, os_), stats = jax.lax.scan(mb_step, (p, os_), mbs)
            return (p, os_), stats

        (params, opt_state), stats = jax.lax.scan(epoch, (params, opt_state), jax.random.split(key, cfg.epochs))
        stats = jax.tree_util.tree_map(lambda x: x.mean(), stats)
        # observation statistics are updated *after* the update (fixed during it)
        norms = {**norms, "obs": nn.RunningNorm.update(norms["obs"], traj.obs, traj.agent_mask),
                 "world": nn.RunningNorm.update(norms["world"], traj.world, traj.agent_mask)}
        return params, opt_state, norms, stats

    return init, rollout, update, v_reset, n_updates, refresh_every, policy_dist


W_SLICE = slice(12, 18)  # objective-weight vector w inside the global token (core/obs_index.W)


def greedy_policy_fn(cfg_variant: str, params, norms, train_w=None):
    """(key, Obs) → actions [Z, D] (argmax, deterministic) for evaluation.

    ``train_w``: the preference vector the policy was trained with; it is written into the
    observation so evaluation sees the same conditioning as training (KPIs do not depend on w)."""

    def f(key, obs: Obs):
        o = obs.obs if train_w is None else obs.obs.at[..., W_SLICE].set(jnp.asarray(train_w))
        x = actor_input(cfg_variant, nn.RunningNorm.apply(norms["obs"], o))
        logits = nn.actor_logits(params["actor"], x, obs.mask)
        return jnp.argmax(logits, -1).astype(jnp.int32)

    return f


def train(cfg: PPOConfig, out_dir: str | Path, log=print, eval_fn=None) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = HomeSwarmEnv()
    init, rollout, update, v_reset, n_updates, refresh_every, _ = make_train(cfg, env)
    key = jax.random.PRNGKey(cfg.seed)
    key, k0 = jax.random.split(key)
    params, opt_state, norms = init(k0)
    houses = sample_houses(cfg, 0)
    key, kr = jax.random.split(key)
    last_obs, env_state = v_reset(jax.random.split(kr, cfg.n_envs), houses)
    hist = []
    t0 = time.time()
    agent_steps = 0
    for u in range(n_updates):
        if u > 0 and u % refresh_every == 0:
            houses = sample_houses(cfg, u // refresh_every)
            key, kr = jax.random.split(key)
            last_obs, env_state = v_reset(jax.random.split(kr, cfg.n_envs), houses)
        key, k1, k2 = jax.random.split(key, 3)
        env_state, last_obs, traj, last_v, rstats = rollout(params, norms, env_state, last_obs, houses, k1)
        params, opt_state, norms, stats = update(params, opt_state, norms, traj, last_v, k2, u / n_updates)
        agent_steps += int(traj.agent_mask.sum())
        row = {"update": u, "agent_steps": agent_steps, "wall_s": round(time.time() - t0, 1),
               "loss": float(stats[0]), "pg": float(stats[1]), "vloss": float(stats[2]), "entropy": float(stats[3]),
               "kl": float(stats[4]), "clipfrac": float(stats[5]),
               "reward_mean": float((traj.reward * traj.agent_mask).sum() / traj.agent_mask.sum()),
               "tdh_per_house": float(rstats["tdh"]), "kwh_per_house": float(rstats["kwh"]),
               "ov_per_house": float(rstats["ov"])}
        if eval_fn is not None and (u % cfg.eval_every == 0 or u == n_updates - 1):
            row.update(eval_fn(greedy_policy_fn(cfg.variant, params, norms, cfg.house_overrides.get("reward_w"))))
        hist.append(row)
        if u % 5 == 0 or u == n_updates - 1:
            log(json.dumps(row))
    save_checkpoint(out / "checkpoint.npz", cfg, params, norms)
    (out / "history.json").write_text(json.dumps(hist, indent=1))
    return {"params": params, "norms": norms, "history": hist}


# ---------------------------------------------------------------- checkpoint / export
def _flatten(tree, prefix=""):
    out = {}
    if isinstance(tree, dict):
        for k, v in tree.items():
            out.update(_flatten(v, f"{prefix}{k}/"))
    elif isinstance(tree, list):
        for i, v in enumerate(tree):
            out.update(_flatten(v, f"{prefix}{i}/"))
    else:
        out[prefix[:-1]] = np.asarray(tree)
    return out


def _unflatten(flat: dict[str, np.ndarray]):
    root: dict = {}
    for k, v in flat.items():
        parts = k.split("/")
        cur = root
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = v

    def fix(node):
        if isinstance(node, dict):
            if node and all(k.isdigit() for k in node):
                return [fix(node[str(i)]) for i in range(len(node))]
            return {k: fix(v) for k, v in node.items()}
        return node

    return fix(root)


def save_checkpoint(path, cfg: PPOConfig, params, norms):
    flat = _flatten({"params": params, "norms": norms})
    meta = {"config": {**asdict(cfg), "hidden": list(cfg.hidden)}, "sim_version": SIM_VERSION}
    np.savez(path, __meta__=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8), **flat)


def train_w_of(meta) -> list[float] | None:
    return meta["config"].get("house_overrides", {}).get("reward_w")


def load_checkpoint(path):
    z = np.load(path)
    meta = json.loads(bytes(z["__meta__"]).decode())
    tree = _unflatten({k: z[k] for k in z.files if k != "__meta__"})
    params = jax.tree_util.tree_map(jnp.asarray, tree["params"])
    norms = jax.tree_util.tree_map(jnp.asarray, tree["norms"])
    return meta, params, norms
