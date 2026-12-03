"""Hive — the swarm architecture of TowerSwarm (docs/24).

Two meanings of "swarm" are combined in one network:

* **Device swarms ("species").** Every controllable device class has its own policy head that is shared by
  *all* devices of that class in the tower (and, through federation, across towers): all public-zone ACs
  form one swarm, all luminaire groups another, all fresh-air dampers/fans, all demand-flex unit
  controllers, and the plant devices (battery, pumps, EV chargers, flex beacon, lifts). 9 species.
* **Area swarms ("hive").** Every physical zone — including uncontrolled units, which still have sensors —
  runs an area encoder and emits a learned 16-d *message*. A zone reads the mean message of its graph
  neighbours (adjacent units, corridor, floor above/below), of its floor, and of the whole tower. Messages
  travel on the same lossy Building Field Map as the stigmergic fields: dropped packets and crashed edge
  peers simply remove senders (training uses message dropout, so the swarm degrades gracefully).

Execution is per zone on the edge peer that hosts it: a peer needs only its own zones' observations and
the messages it receives. In *decentralised* mode (see ``hive_train``) every edge peer also holds its own
copy of all parameters, trains it on its own agents' experience and gossips it with neighbouring peers —
there is no parameter server and no global critic.

Parameter copies are laid out as ``[G, ...]`` (G = groups = edge peers, or 1 when shared). Zones are
gathered per group into ``[G, KZ]`` slots so each group's network runs only on its own zones.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from homeswarm.agents import networks as nn
from homeswarm.tower import spec as S
from homeswarm.tower.env import OBS_DIM

Z, H, O = S.MAX_Z, S.N_HEADS, S.N_OPT
SPECIES = ("ac", "light", "vent", "unit_flex", "bess", "pump", "ev", "flex_signal", "lift")
N_SP = len(SPECIES)
N_FLOOR_BUCKETS = 25  # floors −2 … 22
KZ_PEER = 48  # max zones hosted by one edge peer (4 floors × (10 units + corridor + lift lobby))


def species_table() -> np.ndarray:
    """[agent_type, head] → species id (−1 = head unused for that agent type)."""
    t = -np.ones((S.N_AGENT_TYPES, H), np.int32)
    for ty in range(1, S.N_ZT):
        t[ty, :3] = (0, 1, 2)  # AC, light, vent
    t[S.TZ["unit"], 0] = 3
    t[S.N_ZT] = (4, 5, 6, 7, 8)  # plant agent
    return t


SPECIES_OF = jnp.asarray(species_table())


@dataclass(frozen=True)
class HiveNet:
    enc: tuple[int, ...] = (192, 128)
    msg_dim: int = 16
    fuse: int = 128
    head_hidden: int = 64
    critic: tuple[int, ...] = (192, 128)
    msg: bool = True

    @property
    def agg_dim(self) -> int:
        return 3 * self.msg_dim


def _ortho(key, shape, gain):
    return jax.nn.initializers.orthogonal(gain)(key, shape, jnp.float32)


def init_params(key, net: HiveNet):
    ks = jax.random.split(key, 6)
    h = net.enc[-1]
    heads_w1 = jnp.stack([_ortho(k, (net.fuse, net.head_hidden), np.sqrt(2)) for k in jax.random.split(ks[3], N_SP)])
    heads_w2 = jnp.stack([_ortho(k, (net.head_hidden, O), 0.01) for k in jax.random.split(ks[4], N_SP)])
    return {
        "enc": nn.init_mlp(ks[0], (OBS_DIM, *net.enc[:-1]), h, np.sqrt(2)),
        "msg": {"w": _ortho(ks[1], (h, net.msg_dim), 1.0), "b": jnp.zeros(net.msg_dim)},
        "fuse": nn.init_mlp(ks[2], (h + net.agg_dim,), net.fuse, np.sqrt(2)),
        "heads": {"w1": heads_w1, "b1": jnp.zeros((N_SP, net.head_hidden)), "w2": heads_w2, "b2": jnp.zeros((N_SP, O))},
        "critic": nn.init_mlp(ks[5], (OBS_DIM + net.agg_dim, *net.critic), 1, 1.0),
    }


def init_norms():
    return {"obs": nn.RunningNorm.init(OBS_DIM),
            "ret": {"mean": jnp.float32(0.0), "var": jnp.float32(1.0), "count": jnp.float32(1e-4)}}


def exists_mask(p):
    return p.zmask | p.amask


def layout(p, n_groups: int, kz: int):
    """Slot table [G, kz] of zone indices (Z = empty slot) for one tower; zones grouped by edge peer.

    With ``n_groups == 1`` every existing zone goes to group 0 (shared-parameter mode)."""
    ex = exists_mask(p)
    g = jnp.where(ex, p.peer if n_groups > 1 else 0, n_groups)
    order = jnp.argsort(g * Z + jnp.arange(Z))
    gs = g[order]
    start = jnp.searchsorted(gs, jnp.arange(n_groups + 1))
    rank = jnp.arange(Z) - start[jnp.minimum(gs, n_groups)]
    slot = jnp.full((n_groups, kz), Z, jnp.int32)
    return slot.at[gs, rank].set(order.astype(jnp.int32), mode="drop")


def group_of_zone(p, n_groups: int):
    ex = exists_mask(p)
    return jnp.where(ex, p.peer if n_groups > 1 else 0, n_groups)


def message_keep(p, st, key, p_drop):
    """Zones whose message reaches the swarm this step: existing, peer alive, packet not lost."""
    crashed = (p.crash_peer >= 0) & (st.t >= p.crash_sched[0]) & (st.t < p.crash_sched[1])
    down = crashed & (p.peer == p.crash_peer)
    lost = jax.random.uniform(key, (Z,)) < p_drop
    return exists_mask(p) & ~down & ~lost


def _mlp_relu(prm, x):
    return jax.nn.relu(nn.mlp(prm, x))


def forward(params_g, norms_g, obs, mask, p, slot, keep, net: HiveNet):
    """One tower, one time step. params_g / norms_g leaves have a leading group dim G.

    Returns logits [Z, H, O] (masked), denormalised value [Z], messages [Z, M]."""
    G, kz = slot.shape
    ex = exists_mask(p)
    xg = jnp.concatenate([obs, jnp.zeros((1, OBS_DIM))])[slot]  # [G, kz, OBS]
    xg = jax.vmap(nn.RunningNorm.apply)(norms_g["obs"], xg)
    hg = jax.vmap(lambda pr, x: _mlp_relu(pr["enc"], x))(params_g, xg)
    mg = jnp.tanh(jnp.einsum("gkh,ghm->gkm", hg, params_g["msg"]["w"]) + params_g["msg"]["b"][:, None])
    m = jnp.zeros((Z + 1, net.msg_dim)).at[slot.reshape(-1)].set(mg.reshape(-1, net.msg_dim))[:Z]
    send = (ex & keep).astype(jnp.float32) * float(net.msg)
    m = m * send[:, None]
    # neighbourhood, floor and tower means of received messages
    nb = jnp.maximum(p.nb_idx, 0)
    valid = (p.nb_idx >= 0) * send[nb]
    a_nb = (m[nb] * valid[..., None]).sum(1) / jnp.maximum(valid.sum(1), 1.0)[:, None]
    fid = jnp.clip(p.floor + 2, 0, N_FLOOR_BUCKETS - 1)
    f_sum = jax.ops.segment_sum(m, fid, N_FLOOR_BUCKETS)
    f_cnt = jax.ops.segment_sum(send, fid, N_FLOOR_BUCKETS)
    a_fl = f_sum[fid] / jnp.maximum(f_cnt[fid], 1.0)[:, None]
    a_bd = jnp.broadcast_to(m.sum(0) / jnp.maximum(send.sum(), 1.0), (Z, net.msg_dim))
    agg = jnp.concatenate([a_nb, a_fl, a_bd], -1)
    ag = jnp.concatenate([agg, jnp.zeros((1, net.agg_dim))])[slot]  # [G, kz, 3M]
    zg = jax.vmap(lambda pr, h_, a_: _mlp_relu(pr["fuse"], jnp.concatenate([h_, a_], -1)))(params_g, hg, ag)
    hd = params_g["heads"]
    hid = jax.nn.relu(jnp.einsum("gkd,gsde->gkse", zg, hd["w1"]) + hd["b1"][:, None])
    lo = jnp.einsum("gkse,gseo->gkso", hid, hd["w2"]) + hd["b2"][:, None]  # [G, kz, S, O]
    vg = jax.vmap(lambda pr, x, a_: nn.mlp(pr["critic"], jnp.concatenate([x, jax.lax.stop_gradient(a_)], -1))[..., 0])(
        params_g, xg, ag)
    rn = norms_g["ret"]
    vg = vg * jnp.sqrt(rn["var"] + 1e-8)[:, None] + rn["mean"][:, None]
    flat = slot.reshape(-1)
    lo_z = jnp.zeros((Z + 1, N_SP, O)).at[flat].set(lo.reshape(-1, N_SP, O))[:Z]
    v_z = jnp.zeros(Z + 1).at[flat].set(vg.reshape(-1))[:Z]
    vn_z = jnp.zeros(Z + 1).at[flat].set(((vg - rn["mean"][:, None]) / jnp.sqrt(rn["var"] + 1e-8)[:, None]).reshape(-1))[:Z]
    atype = jnp.where(jnp.arange(Z) == S.BUILDING_SLOT, S.N_ZT, p.ztype)
    sp = SPECIES_OF[atype]  # [Z, H]
    logits = lo_z[jnp.arange(Z)[:, None], jnp.maximum(sp, 0)]  # [Z, H, O]
    logits = jnp.where((sp >= 0)[..., None], logits, 0.0)
    return jnp.where(mask, logits, -1e9), v_z, vn_z, m


# ---------------------------------------------------------------------------------------- gossip
def ring_mixing(active: np.ndarray) -> np.ndarray:
    """Doubly-stochastic gossip matrix over the *active* peers of one tower (ring in peer-id order).

    Inactive peers (no zones) copy the active mean so they never drag the swarm."""
    G = len(active)
    W = np.zeros((G, G), np.float32)
    ids = [i for i in range(G) if active[i]]
    n = len(ids)
    for j, i in enumerate(ids):
        nbrs = {i, ids[(j - 1) % n], ids[(j + 1) % n]}
        for k in nbrs:
            W[i, k] = 1.0 / len(nbrs)
    for i in range(G):
        if not active[i]:
            W[i, ids] = 1.0 / n
    return W


def gossip(tree, W):
    """tree leaves [N, G, ...]; W [N, G, G] → x_i ← Σ_j W_ij x_j within each tower."""
    return jax.tree_util.tree_map(lambda x: jnp.einsum("ngh,nh...->ng...", W, x), tree)


def federate_roles(tree):
    """Cross-tower FedAvg per peer *role* (peer 0 = core, 1 = podium, 2.. = floor groups)."""
    return jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x.mean(0, keepdims=True), x.shape), tree)


def consensus_distance(tree) -> jnp.ndarray:
    """Mean squared distance of every copy to the swarm mean (0 = full consensus)."""
    leaves = jax.tree_util.tree_leaves(tree)
    num = sum(((x - x.mean((0, 1), keepdims=True)) ** 2).sum() for x in leaves)
    cnt = leaves[0].shape[0] * leaves[0].shape[1]
    return num / cnt


# ---------------------------------------------------------------------------------------- policies
def make_policy(params, norms, net: HiveNet, n_groups: int, kz: int, greedy: bool = True, p_drop: float | None = None):
    """Runner policy ``(key, obs, st, p) → actions`` for one tower. params/norms leaves: [G, ...]."""

    def f(key, obs, st, p):
        k1, k2 = jax.random.split(key)
        slot = layout(p, n_groups, kz)
        keep = message_keep(p, st, k1, p.p_loss if p_drop is None else p_drop)
        lg, _, _, _ = forward(params, norms, obs.obs, obs.mask, p, slot, keep, net)
        a = jnp.argmax(lg, -1) if greedy else jax.random.categorical(k2, lg, -1)
        return a.astype(jnp.int32)

    return f
