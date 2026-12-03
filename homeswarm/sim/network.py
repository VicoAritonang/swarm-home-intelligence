"""Network & compute-node model (docs/04 §3.8, docs/15 §8).

Step-based with per-step delivery (latency ≪ 60 s step): Poisson/scheduled peer crashes,
HRW placement + failover (same ranking as ``homeswarm.core.placement``), partitions, packet
loss, and per-peer replicas of the Home Field Map fields that each agent reads its
neighbours from (LWW per zone by timestamp — the JAX twin of ``core/field_map.py``).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

CELL_BYTES = 48  # msgpack cell (zone, field, source, value, conf, hlc) ≈ 40–60 B


def peers_alive(key, p, t, alive, down_until):
    n = alive.shape[0]
    k1, k2 = jax.random.split(key)
    rate = jnp.where(p.fault_training, p.crash_rate_day, 0.0) / 1440.0
    crash = alive & (jax.random.uniform(k1, (n,)) < rate)
    dur = jax.random.randint(k2, (n,), 30, 121)
    down_until = jnp.where(crash, t + dur, down_until)
    sched = (p.crash_sched[:, 0] >= 0) & (t >= p.crash_sched[:, 0]) & (t < p.crash_sched[:, 1])
    exists = jnp.arange(n) < p.n_peers
    new_alive = (t >= down_until) & ~sched & exists
    return new_alive, down_until


def owners(p, alive):
    """Owner peer per zone for the three architectures (0 failover, 1 no failover, 2 central)."""
    ranked_alive = alive[p.rank]  # [Z, P]
    first = jnp.argmax(ranked_alive, axis=-1)
    any_alive = ranked_alive.any(-1)
    own_failover = jnp.where(any_alive, p.rank[jnp.arange(p.rank.shape[0]), first], -1)
    own_fixed = jnp.where(alive[p.rank[:, 0]], p.rank[:, 0], -1)
    own_central = jnp.where(alive[0], 0, -1) * jnp.ones_like(own_fixed)
    own = jnp.where(p.arch == 0, own_failover, jnp.where(p.arch == 1, own_fixed, own_central))
    return jnp.where(p.zone_mask, own, -1)


def gossip(key, p, t, alive, owner, rep_val, rep_ts, published):
    """Owner writes its zones' fields, then one push round between peers. Returns (val, ts, bytes)."""
    n_p, n_z, _ = rep_val.shape
    w = (owner[None, :] == jnp.arange(n_p)[:, None]) & p.zone_mask[None, :]  # [P, Z]
    rep_val = jnp.where(w[..., None], published[None], rep_val)
    rep_ts = jnp.where(w, t, rep_ts)
    in_part = (p.partition_sched[0] >= 0) & (t >= p.partition_sched[0]) & (t < p.partition_sched[1])
    same_group = p.peer_group[:, None] == p.peer_group[None, :]
    link = alive[:, None] & alive[None, :] & (~in_part | same_group)
    deliver = link & (jax.random.uniform(key, (n_p, n_p)) >= p.p_loss)
    deliver = deliver & ~jnp.eye(n_p, dtype=bool)
    # candidate ts from each source p for each destination q: [P_src, P_dst, Z]
    cand = jnp.where(deliver[..., None], rep_ts[:, None, :], -1)
    best_src = jnp.argmax(cand, axis=0)  # [P_dst, Z]
    best_ts = jnp.max(cand, axis=0)
    newer = best_ts > rep_ts
    src_val = rep_val[best_src, jnp.arange(n_z)[None, :]]  # [P_dst, Z, F]
    rep_val = jnp.where(newer[..., None], src_val, rep_val)
    rep_ts = jnp.where(newer, best_ts, rep_ts)
    n_bytes = (deliver.sum() * w.any(0).sum()) * CELL_BYTES * published.shape[-1]
    return rep_val, rep_ts, n_bytes


def neighbor_view(p, t, owner, rep_val, rep_ts, half_life_s):
    """Each zone agent reads neighbours from its owner peer's replica. Returns (vals[Z,N,F], age_s[Z,N])."""
    o = jnp.maximum(owner, 0)
    nb = jnp.maximum(p.neighbors, 0)
    vals = rep_val[o[:, None], nb]  # [Z, N, F]
    ts = rep_ts[o[:, None], nb]
    age_s = jnp.where(ts >= 0, (t - ts) * 60.0, 1e6)
    del half_life_s
    return vals, age_s
