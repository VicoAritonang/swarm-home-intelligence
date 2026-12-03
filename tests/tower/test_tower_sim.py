"""Invariants of TowerSwarm-Sim, its shield and baselines (docs/22)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from homeswarm.tower import building_gen as bg
from homeswarm.tower import comfort, rbc, runner
from homeswarm.tower import spec as S
from homeswarm.tower.env import OBS_DIM, TowerEnv, time_features


@pytest.fixture(scope="module")
def env():
    return TowerEnv()


@pytest.fixture(scope="module")
def ref():
    return bg.reference(days=1)


def test_reference_building_layout(ref):
    assert int(ref.zmask[: S.MAX_UNITS].sum()) == 200  # 20 floors × 10 units
    assert int(ref.zmask[S.MAX_UNITS:].sum()) == 4 + 3 + 5 + 2 * 20
    assert bool(ref.amask[S.BUILDING_SLOT]) and not bool(ref.zmask[S.BUILDING_SLOT])
    assert int(ref.rmask.sum()) > 300
    # deterministic reference
    assert np.array_equal(np.asarray(bg.reference(days=1).t_pref), np.asarray(ref.t_pref))


def test_generated_buildings_differ_between_splits():
    a = bg.batch("train", 2, days=1)
    b = bg.batch("test_iid", 2, days=1)
    assert not np.array_equal(np.asarray(a.area), np.asarray(b.area))
    assert np.asarray(a.zmask).sum(1).min() > 60


def test_step_invariants(env, ref):
    p = jax.tree_util.tree_map(jnp.asarray, ref)
    obs, st = env.reset(jax.random.PRNGKey(0), p)
    assert obs.obs.shape == (S.MAX_Z, OBS_DIM)
    step = jax.jit(env.step)
    key = jax.random.PRNGKey(1)
    for _ in range(24):
        key, ka, ks = jax.random.split(key, 3)
        # random actions, including invalid ones — the shield must project them
        a = jax.random.randint(ka, (S.MAX_Z, S.N_HEADS), 0, S.N_OPT)
        obs, st, r, done, info = step(ks, st, a, p)
        assert bool(obs.mask.any(-1)[np.asarray(p.amask)].all()), "every head keeps a valid option"
        assert np.isfinite(np.asarray(r)).all()
        assert float(info["p_grid"]) >= 0.0
        assert 0.0 <= float(st.tank) <= float(p.tank_m3) + 1e-3
        assert float(st.soc) >= 0.0
        assert (np.asarray(st.people) >= -1e-6).all()
        assert (np.asarray(st.t_air)[np.asarray(p.zmask)] > 10).all()
        # egress lighting never fully off
        eg = np.asarray(p.egress) & np.asarray(p.zmask)
        assert (np.asarray(st.light)[eg] != 0).all()
    assert int(st.t) == 24


def test_rbc_actions_are_mostly_valid(env, ref):
    p = jax.tree_util.tree_map(jnp.asarray, ref)
    obs, st = env.reset(jax.random.PRNGKey(0), p)
    a = rbc.smart_rbc(p, st, time_features(p, st.t))
    valid = jnp.take_along_axis(obs.mask, a[..., None], -1)[..., 0]
    assert float(valid[np.asarray(p.amask)].mean()) > 0.95


def test_comfortnet_is_u_shaped():
    cp = comfort.load()
    ta = jnp.arange(18.0, 36.0, 1.0)
    pdv = np.asarray(comfort.p_dissat(cp, ta, 60.0, 0.1, 1.1, 0.5, 28.0, 1.0))
    i = int(pdv.argmin())
    assert 0 < i < len(ta) - 1
    assert pdv[-1] > pdv[i] + 0.1 and pdv[0] > pdv[i]


@pytest.mark.slow
def test_smart_rbc_cheaper_than_schedule(ref):
    pb = bg.stack([ref])
    k_s = runner.evaluate(runner.rbc_policy("bms_schedule"), pb, S.STEPS_PER_DAY)
    k_r = runner.evaluate(runner.rbc_policy("smart_rbc"), pb, S.STEPS_PER_DAY)
    assert k_r["Cost_day"][0] < k_s["Cost_day"][0]
    assert k_r["E_light_kwh_day"][0] < 0.6 * k_s["E_light_kwh_day"][0]
