"""Swarm learning for the Hive architecture (docs/24).

Modes
-----
``central``  one parameter copy shared by every agent of every tower (CTDE-style parameter sharing; the
             architecture ablation of the swarm).
``dec``      **truly decentralised training**: each edge peer of each tower owns a full copy of the
             network (params, observation statistics, value normalisation, Adam state) and computes its
             PPO update only from the agents it hosts. After every update peers *gossip* with their ring
             neighbours inside the tower (doubly-stochastic mixing, no server); every ``xtower_every``
             updates peers with the same *role* (core / podium / floor-group) federate across towers.
             Messages are differentiable: the gradient of a receiver's loss flows back to the sender's
             encoder (DIAL-style back-channel on the same peer links).

Ablations: ``msg=False`` (no learned messages), ``gossip=False, xtower_every=0`` (isolated peers: each
node learns alone).

Copies are stored with leading dims ``[CN, G]`` (CN = towers in the batch, G = edge peers); ``central``
uses ``[1, 1]``.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from homeswarm.agents.mappo import _flatten, _unflatten
from homeswarm.tower import building_gen as bg
from homeswarm.tower import hive
from homeswarm.tower import spec as S
from homeswarm.tower.env import OBS_DIM, TowerEnv

Z, H, O = S.MAX_Z, S.N_HEADS, S.N_OPT
TYPE_SLICE = slice(22, 22 + S.N_AGENT_TYPES)


@dataclass
class HiveConfig:
    variant: str = "hive_dec"
    mode: str = "dec"  # "central" | "dec"
    msg: bool = True
    gossip: bool = True
    xtower_every: int = 5
    msg_drop: float = 0.05  # message dropout during training (robustness to lossy links / dead peers)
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
    seed: int = 0
    split: str = "train"
    eval_every: int = 20
    eval_buildings: int = 8
    eval_days: int = 2
    net: dict = field(default_factory=dict)

    @property
    def dec(self) -> bool:
        return self.mode == "dec"

    @property
    def groups(self) -> int:
        return S.MAX_PEERS if self.dec else 1

    @property
    def kz(self) -> int:
        return hive.KZ_PEER if self.dec else Z

    @property
    def copies_n(self) -> int:
        return self.n_envs if self.dec else 1

    def hive_net(self) -> hive.HiveNet:
        return hive.HiveNet(**{**self.net, "msg": self.msg})


VARIANTS: dict[str, dict] = {
    "hive": {"mode": "central"},
    "hive_dec": {"mode": "dec"},
    "hive_dec_nomsg": {"mode": "dec", "msg": False},
    "hive_dec_isolated": {"mode": "dec", "gossip": False, "xtower_every": 0},
}


class Batch(NamedTuple):
    obs: jnp.ndarray  # [T, N, Z, OBS]
    mask: jnp.ndarray
    agent_mask: jnp.ndarray
    keep: jnp.ndarray
    action: jnp.ndarray
    logp: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    done: jnp.ndarray


def tile(tree, cn, g):
    return jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (cn, g) + x.shape).copy(), tree)


def clip_per_copy(grads, max_norm):
    leaves = jax.tree_util.tree_leaves(grads)
    sq = sum(jnp.sum(x**2, axis=tuple(range(2, x.ndim))) for x in leaves)
    scale = jnp.minimum(1.0, max_norm / (jnp.sqrt(sq) + 1e-6))
    return jax.tree_util.tree_map(lambda x: x * scale.reshape(scale.shape + (1,) * (x.ndim - 2)), grads)


def make_train(cfg: HiveConfig, env: TowerEnv):
    net = cfg.hive_net()
    G, CN = cfg.groups, cfg.copies_n
    C = CN * G
    v_reset = jax.vmap(env.reset)
    v_step = jax.vmap(env.step)
    tx = optax.adam(optax.linear_schedule(cfg.lr, cfg.lr * 0.1, 10_000), eps=1e-5)
    fwd = partial(hive.forward, net=net)
    p_axis = 0 if cfg.dec else None

    def select(tree):  # [CN, G, ...] → per-env params (dec) or the shared [G, ...] copy (central)
        return tree if cfg.dec else jax.tree_util.tree_map(lambda x: x[0], tree)

    def fwd_all(params, norms, obs, mask, bld, slot, keep):
        return jax.vmap(fwd, in_axes=(p_axis, p_axis, 0, 0, 0, 0, 0))(select(params), select(norms), obs, mask, bld,
                                                                      slot, keep)

    def init(key):
        params = tile(hive.init_params(key, net), CN, G)
        norms = tile(hive.init_norms(), CN, G)
        return params, tx.init(params), norms

    def copy_index(bld):
        """[N, Z] copy id of every zone (C = not a zone)."""
        gid = jax.vmap(lambda p: hive.group_of_zone(p, G))(bld)
        n_off = (jnp.arange(cfg.n_envs) * G)[:, None] if cfg.dec else 0
        return jnp.where(gid < G, gid + n_off, C)

    @jax.jit
    def rollout(params, norms, st, obs, bld, slot, key):
        def one(carry, _):
            st, obs, k = carry
            k, kk, ka, ke = jax.random.split(k, 4)
            keep = jax.vmap(hive.message_keep, in_axes=(0, 0, 0, None))(bld, st, jax.random.split(kk, cfg.n_envs),
                                                                       cfg.msg_drop)
            lg, v, _, _ = fwd_all(params, norms, obs.obs, obs.mask, bld, slot, keep)
            a = jax.random.categorical(ka, lg, axis=-1)
            logp = (jax.nn.log_softmax(lg, -1) * jax.nn.one_hot(a, O)).sum((-1, -2))
            obs2, st2, r, done, info = v_step(jax.random.split(ke, cfg.n_envs), st, a.astype(jnp.int32), bld)
            tr = Batch(obs.obs, obs.mask, obs.agent_mask, keep, a, logp, v, r, done)
            return (st2, obs2, k), (tr, info["cost"], info["dissat_ph"])

        (st, obs, k), (traj, cost, dis) = jax.lax.scan(one, (st, obs, key), None, cfg.rollout)
        keep = jax.vmap(hive.message_keep, in_axes=(0, 0, 0, None))(bld, st, jax.random.split(k, cfg.n_envs), 0.0)
        _, last_v, _, _ = fwd_all(params, norms, obs.obs, obs.mask, bld, slot, keep)
        return st, obs, traj, last_v, {"cost_day": cost.sum(0).mean() * S.STEPS_PER_DAY / cfg.rollout,
                                      "dissat_day": dis.sum(0).mean() * S.STEPS_PER_DAY / cfg.rollout}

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

    def per_copy(x):  # [CN, G, ...] → [C, ...]
        return x.reshape((C,) + x.shape[2:])

    def to_copies(x):  # [C, ...] → [CN, G, ...]
        return x.reshape((CN, G) + x.shape[1:])

    @jax.jit
    def update(params, opt_state, norms, traj: Batch, last_v, bld, slot, W, key, frac, do_fed):
        adv, ret = gae(traj, last_v)
        cid = copy_index(bld)  # [N, Z]
        Mc = jax.nn.one_hot(cid, C)  # [N, Z, C] (dummy copy → all zeros)
        w = traj.agent_mask.astype(jnp.float32)  # [T, N, Z]
        # ---- value normalisation, per copy (local statistics)
        rn = jax.tree_util.tree_map(per_copy, norms["ret"])
        cnt = jnp.einsum("tnz,nzc->c", w, Mc)
        s1 = jnp.einsum("tnz,nzc->c", w * ret, Mc)
        mean_b = s1 / jnp.maximum(cnt, 1.0)
        var_b = jnp.einsum("tnz,nzc->c", w * (ret - (Mc @ mean_b)[None]) ** 2, Mc) / jnp.maximum(cnt, 1.0)
        tot = rn["count"] + cnt
        d = mean_b - rn["mean"]
        new_mean = jnp.where(cnt > 0, rn["mean"] + d * cnt / tot, rn["mean"])
        new_var = jnp.where(cnt > 0, (rn["var"] * rn["count"] + var_b * cnt + d**2 * rn["count"] * cnt / tot) / tot, rn["var"])
        ret_stats = {"mean": new_mean, "var": new_var, "count": tot}
        norms = {**norms, "ret": jax.tree_util.tree_map(to_copies, ret_stats)}
        ret_n = (ret - (Mc @ new_mean)[None]) / jnp.sqrt((Mc @ new_var)[None] + 1e-8)
        # ---- advantage normalisation per (copy, agent type)
        types = traj.obs[..., TYPE_SLICE]
        ct = jnp.einsum("tnz,nzc,tnzy->cy", w, Mc, types)
        mu = jnp.einsum("tnz,nzc,tnzy->cy", w * adv, Mc, types) / jnp.maximum(ct, 1.0)
        mu_s = jnp.einsum("nzc,tnzy,cy->tnz", Mc, types, mu)
        var = jnp.einsum("tnz,nzc,tnzy->cy", w * (adv - mu_s) ** 2, Mc, types) / jnp.maximum(ct, 1.0)
        var_s = jnp.einsum("nzc,tnzy,cy->tnz", Mc, types, var)
        adv = (adv - mu_s) / jnp.sqrt(var_s + 1e-8)
        ent_coef = cfg.ent_start + frac * (cfg.ent_end - cfg.ent_start)
        T = traj.reward.shape[0]
        Tm = T // cfg.minibatches
        data = {"obs": traj.obs, "mask": traj.mask, "keep": traj.keep, "w": w, "a": traj.action, "logp": traj.logp,
                "adv": adv, "ret": ret_n}

        def loss_fn(prm, mb):
            lg, _, vn, _ = jax.vmap(lambda o, m, k: fwd_all(prm, norms, o, m, bld, slot, k))(mb["obs"], mb["mask"], mb["keep"])
            lp_all = jax.nn.log_softmax(lg, -1)
            logp = (lp_all * jax.nn.one_hot(mb["a"], O)).sum((-1, -2))
            ent = -(jnp.where(mb["mask"], jnp.exp(lp_all) * lp_all, 0.0)).sum((-1, -2))
            ratio = jnp.exp(logp - mb["logp"])
            cnt_mb = jnp.einsum("tnz,nzc->c", mb["w"], Mc)
            wn = mb["w"] / jnp.maximum(Mc @ cnt_mb, 1.0)[None]  # each copy averages its own samples
            pg = -(jnp.minimum(ratio * mb["adv"], jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * mb["adv"]) * wn).sum()
            vl = (((vn - mb["ret"]) ** 2) * wn).sum()
            entropy = (ent * wn).sum()
            kl = (((ratio - 1) - jnp.log(ratio)) * wn).sum()
            n_cp = jnp.maximum((cnt_mb > 0).sum(), 1)
            return pg + cfg.vf_coef * vl - ent_coef * entropy, (pg / n_cp, vl / n_cp, entropy / n_cp, kl / n_cp)

        def epoch(carry, k):
            prm, os_ = carry
            perm = jax.random.permutation(k, T)[: Tm * cfg.minibatches]
            mbs = jax.tree_util.tree_map(lambda x: x[perm].reshape((cfg.minibatches, Tm) + x.shape[1:]), data)

            def mb_step(c, mb):
                p_, o_ = c
                (loss, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p_, mb)
                g = clip_per_copy(g, cfg.max_grad_norm)
                upd, o_ = tx.update(g, o_, p_)
                return (optax.apply_updates(p_, upd), o_), (loss, *aux)

            return jax.lax.scan(mb_step, (prm, os_), mbs)

        (params, opt_state), stats = jax.lax.scan(epoch, (params, opt_state), jax.random.split(key, cfg.epochs))
        stats = jax.tree_util.tree_map(lambda x: x.mean(), stats)
        # ---- observation statistics per copy (all existing zones feed their own peer's encoder)
        ex = (cid < C).astype(jnp.float32)
        ob = norms["obs"]
        mo, vo, co = per_copy(ob["mean"]), per_copy(ob["var"]), per_copy(ob["count"])
        n_b = jnp.einsum("nz,nzc->c", ex, Mc) * T
        m_b = jnp.einsum("tnzd,nz,nzc->cd", traj.obs, ex, Mc) / jnp.maximum(n_b, 1.0)[:, None]
        v_b = jnp.einsum("tnzd,nz,nzc->cd", (traj.obs - jnp.einsum("nzc,cd->nzd", Mc, m_b)[None]) ** 2, ex, Mc) / jnp.maximum(n_b, 1.0)[:, None]
        tot = co + n_b
        dd = m_b - mo
        has = (n_b > 0)[:, None]
        mo2 = jnp.where(has, mo + dd * (n_b / tot)[:, None], mo)
        vo2 = jnp.where(has, (vo * co[:, None] + v_b * n_b[:, None] + dd**2 * (co * n_b / tot)[:, None]) / tot[:, None], vo)
        norms = {**norms, "obs": {"mean": to_copies(mo2), "var": to_copies(vo2), "count": to_copies(tot)}}
        # ---- swarm communication of parameters (no server)
        if cfg.dec and cfg.gossip:
            params = hive.gossip(params, W)
            norms = hive.gossip(norms, W)
        if cfg.dec and cfg.xtower_every > 0:
            params = jax.lax.cond(do_fed, hive.federate_roles, lambda x: x, params)
            norms = jax.lax.cond(do_fed, hive.federate_roles, lambda x: x, norms)
        return params, opt_state, norms, stats

    return init, rollout, update, v_reset


def sample_buildings(cfg: HiveConfig, round_idx: int):
    p = bg.batch(cfg.split, cfg.n_envs, days=cfg.train_days, start=cfg.seed * 7919 + round_idx * cfg.n_envs)
    pj = jax.tree_util.tree_map(jnp.asarray, p)
    slot = jax.vmap(lambda q: hive.layout(q, cfg.groups, cfg.kz))(pj)
    ex = np.asarray(p.zmask | p.amask)
    active = np.stack([[ex[n][np.asarray(p.peer[n]) == g].any() for g in range(cfg.groups)] for n in range(cfg.n_envs)])
    W = jnp.asarray(np.stack([hive.ring_mixing(a) for a in active])) if cfg.dec else jnp.zeros((cfg.n_envs, 1, 1))
    return pj, slot, W


def deploy_copy(params, norms, n: int = 0):
    """The parameter set one tower's edge peers would run (copy n, all its peers): leaves [G, ...]."""
    return (jax.tree_util.tree_map(lambda x: x[n], params), jax.tree_util.tree_map(lambda x: x[n], norms))


def consensus_copy(params, norms):
    """Swarm mean (all towers, all peers) as a single shared parameter set: leaves [1, ...]."""
    f = lambda x: x.mean((0, 1))[None]  # noqa: E731
    return jax.tree_util.tree_map(f, params), jax.tree_util.tree_map(f, norms)


def train(cfg: HiveConfig, out_dir: str | Path, log=print, eval_fn=None) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = TowerEnv()
    init, rollout, update, v_reset = make_train(cfg, env)
    key = jax.random.PRNGKey(cfg.seed)
    key, k0 = jax.random.split(key)
    params, opt_state, norms = init(k0)
    bld, slot, W = sample_buildings(cfg, 0)
    agents_per_env = float(np.asarray(bld.amask).sum(1).mean())
    n_updates = max(1, int(cfg.total_agent_steps / (cfg.n_envs * cfg.rollout * agents_per_env)))
    refresh = max(1, (cfg.train_days * S.STEPS_PER_DAY) // cfg.rollout)
    key, kr = jax.random.split(key)
    obs, st = v_reset(jax.random.split(kr, cfg.n_envs), bld)
    net = cfg.hive_net()
    hist, agent_steps, t0, best = [], 0, time.time(), (-np.inf, None)
    log(json.dumps({"n_updates": n_updates, "copies": cfg.copies_n * cfg.groups, "mode": cfg.mode, "msg": cfg.msg,
                    "gossip": cfg.gossip, "xtower_every": cfg.xtower_every}))
    for u in range(n_updates):
        if u > 0 and u % refresh == 0:
            bld, slot, W = sample_buildings(cfg, u // refresh)
            key, kr = jax.random.split(key)
            obs, st = v_reset(jax.random.split(kr, cfg.n_envs), bld)
        key, k1, k2 = jax.random.split(key, 3)
        st, obs, traj, last_v, rs = rollout(params, norms, st, obs, bld, slot, k1)
        do_fed = jnp.asarray(cfg.xtower_every > 0 and (u + 1) % max(cfg.xtower_every, 1) == 0)
        params, opt_state, norms, stats = update(params, opt_state, norms, traj, last_v, bld, slot, W, k2,
                                                 u / n_updates, do_fed)
        agent_steps += int(traj.agent_mask.sum())
        row = {"update": u, "agent_steps": agent_steps, "wall_s": round(time.time() - t0, 1),
               "loss": float(stats[0]), "pg": float(stats[1]), "vloss": float(stats[2]), "entropy": float(stats[3]),
               "kl": float(stats[4]),
               "reward_mean": float((traj.reward * traj.agent_mask).sum() / traj.agent_mask.sum()),
               "train_cost_day": float(rs["cost_day"]), "train_dissat_day": float(rs["dissat_day"]),
               "consensus_dist": float(hive.consensus_distance(params)) if cfg.dec else 0.0}
        if eval_fn is not None and (u % cfg.eval_every == 0 or u == n_updates - 1):
            pd_, nd_ = deploy_copy(params, norms)
            ev = eval_fn(hive.make_policy(pd_, nd_, net, cfg.groups, cfg.kz))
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


def save_checkpoint(path, cfg: HiveConfig, params, norms):
    flat = _flatten({"params": params, "norms": norms})
    meta = {"config": asdict(cfg), "obs_dim": OBS_DIM, "kind": "hive", "groups": cfg.groups, "kz": cfg.kz}
    np.savez(path, __meta__=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8), **flat)


def load_checkpoint(path):
    z = np.load(path)
    meta = json.loads(bytes(z["__meta__"]).decode())
    tree = _unflatten({k: z[k] for k in z.files if k != "__meta__"})
    params = jax.tree_util.tree_map(jnp.asarray, tree["params"])
    norms = jax.tree_util.tree_map(jnp.asarray, tree["norms"])
    return meta, params, norms


def policies_from_checkpoint(path) -> dict[str, Any]:
    """{'deploy': per-peer parameters of tower copy 0, 'consensus': swarm mean} (central: both identical)."""
    meta, params, norms = load_checkpoint(path)
    cfg = meta["config"]
    net = hive.HiveNet(**{**cfg.get("net", {}), "msg": cfg.get("msg", True)})
    pd_, nd_ = deploy_copy(params, norms)
    out = {"deploy": hive.make_policy(pd_, nd_, net, meta["groups"], meta["kz"])}
    if meta["groups"] > 1:
        pc, nc = consensus_copy(params, norms)
        out["consensus"] = hive.make_policy(pc, nc, net, 1, Z)
    return out
