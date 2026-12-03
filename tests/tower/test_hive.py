"""Hive swarm architecture & decentralised swarm learning (docs/24)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from homeswarm.tower import building_gen as bg
from homeswarm.tower import hive, hive_train
from homeswarm.tower import spec as S
from homeswarm.tower.env import TowerEnv


@pytest.fixture(scope="module")
def towers():
    return jax.tree_util.tree_map(jnp.asarray, bg.batch("train", 6, days=1))


def _one(tree, i):
    return jax.tree_util.tree_map(lambda x: x[i], tree)


def test_layout_places_every_zone_once_on_its_peer(towers):
    for i in range(6):
        p = _one(towers, i)
        slot = np.asarray(hive.layout(p, S.MAX_PEERS, hive.KZ_PEER))
        ex = np.asarray(hive.exists_mask(p))
        placed = slot[slot < S.MAX_Z]
        assert sorted(placed.tolist()) == np.nonzero(ex)[0].tolist(), "no zone dropped or duplicated"
        for g in range(S.MAX_PEERS):
            zs = slot[g][slot[g] < S.MAX_Z]
            assert (np.asarray(p.peer)[zs] == g).all()


def test_species_and_masks(towers):
    p = _one(towers, 0)
    env = TowerEnv()
    obs, st = env.reset(jax.random.PRNGKey(0), p)
    net = hive.HiveNet()
    params = hive_train.tile(hive.init_params(jax.random.PRNGKey(1), net), 1, S.MAX_PEERS)
    norms = hive_train.tile(hive.init_norms(), 1, S.MAX_PEERS)
    params, norms = hive_train.deploy_copy(params, norms)
    slot = hive.layout(p, S.MAX_PEERS, hive.KZ_PEER)
    keep = hive.exists_mask(p)
    lg, v, vn, m = hive.forward(params, norms, obs.obs, obs.mask, p, slot, keep, net)
    assert lg.shape == (S.MAX_Z, S.N_HEADS, S.N_OPT)
    assert bool((jnp.where(obs.mask, 0.0, lg) <= -1e8).sum() == (~obs.mask).sum())
    assert np.isfinite(np.asarray(v)).all()
    sp = np.asarray(hive.SPECIES_OF)
    assert sp[S.N_ZT].tolist() == [4, 5, 6, 7, 8] and sp[S.TZ["unit"], 0] == 3 and sp[S.TZ["lobby"], :3].tolist() == [0, 1, 2]
    # messages only from existing zones
    assert float(jnp.abs(m[~hive.exists_mask(p)]).sum()) == 0.0


def test_dead_peer_sends_no_messages(towers):
    p = _one(towers, 0)
    p = p._replace(crash_peer=jnp.int32(3), crash_sched=jnp.array([0, 100]))
    env = TowerEnv()
    _, st = env.reset(jax.random.PRNGKey(0), p)
    keep = hive.message_keep(p, st, jax.random.PRNGKey(2), 0.0)
    on3 = np.asarray(p.peer) == 3
    assert not np.asarray(keep)[on3].any()
    assert np.asarray(keep)[np.asarray(hive.exists_mask(p)) & ~on3].all()


def test_gossip_is_mean_preserving_and_contracting():
    active = np.array([1, 1, 1, 1, 1, 0, 1, 0], bool)
    W = hive.ring_mixing(active)
    assert np.allclose(W.sum(1), 1.0)
    act = np.nonzero(active)[0]
    assert np.allclose(W[np.ix_(act, act)].sum(0), 1.0), "doubly stochastic on active peers"
    x = {"a": jax.random.normal(jax.random.PRNGKey(0), (2, 8, 5))}
    Wn = jnp.asarray(np.stack([W, W]))
    y = hive.gossip(x, Wn)
    assert np.allclose(np.asarray(x["a"])[:, act].mean(1), np.asarray(y["a"])[:, act].mean(1), atol=1e-5)
    d0 = float(hive.consensus_distance({"a": x["a"][:, act]}))
    d1 = float(hive.consensus_distance({"a": y["a"][:, act]}))
    assert d1 < d0


@pytest.mark.slow
def test_decentralised_update_runs_and_keeps_copies_separate():
    cfg = hive_train.HiveConfig(n_envs=2, rollout=8, minibatches=2, epochs=1, gossip=False, xtower_every=0)
    env = TowerEnv()
    init, rollout, update, v_reset = hive_train.make_train(cfg, env)
    params, opt, norms = init(jax.random.PRNGKey(0))
    bld, slot, W = hive_train.sample_buildings(cfg, 0)
    obs, st = v_reset(jax.random.split(jax.random.PRNGKey(1), 2), bld)
    st, obs, traj, last_v, _ = rollout(params, norms, st, obs, bld, slot, jax.random.PRNGKey(2))
    p2, _, n2, stats = update(params, opt, norms, traj, last_v, bld, slot, W, jax.random.PRNGKey(3), 0.0,
                              jnp.asarray(False))
    assert all(np.isfinite(float(s)) for s in stats)
    w = np.asarray(p2["fuse"]["head"]["w"])  # [CN, G, ...]
    assert w.shape[:2] == (2, S.MAX_PEERS)
    assert not np.allclose(w[0, 0], w[0, 2]), "isolated peers learn different parameters"
    assert float(hive.consensus_distance(p2)) > 0.0
