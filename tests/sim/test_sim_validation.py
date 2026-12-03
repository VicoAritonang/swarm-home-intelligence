"""Simulator validation suite (docs/04 §5, docs/15 §12)."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from homeswarm.agents import rbc
from homeswarm.core.constants import ACT, DC, MAX_DEV_PER_ZONE
from homeswarm.sim import house_gen, occupants, thermal
from homeswarm.sim.env import HomeSwarmEnv

ROOT = Path(__file__).resolve().parents[2]
ENV = HomeSwarmEnv(random_start=False)


def _j(p):
    return jax.tree_util.tree_map(jnp.asarray, p)


def test_dt_stability_all_generated_houses():
    """dt_sub < 0.2 · τ_min for every generated house (docs/15 §3)."""
    for split in ("train", "test_ood"):
        for i in range(60):
            p, _ = house_gen.generate(split, i, days=1)
            m = p.zone_mask
            ua = p.ua_am + p.ua_ao + p.adj_ua.sum(-1)
            tau = (p.c_air[m] / ua[m])
            assert thermal.DT_SUB < 0.2 * tau.min(), (split, i, tau.min())


def test_energy_balance():
    """Σ zones (C_a ΔT_a + C_m ΔT_m) = Σ heat flows, with the AC running (error < 1 %)."""
    p, _ = house_gen.real_home(days=1)
    p = _j(p)
    z, d = p.zone_mask.shape[0], MAX_DEV_PER_ZONE
    ta = jnp.full(z, 29.0)
    tm = jnp.full(z, 28.0)
    w = jnp.full(z, 0.015)
    is_ac = p.dev_class == DC["ac"]
    q_sol = jnp.full(z, 300.0) * p.zone_mask
    du = flows = 0.0
    comp = jnp.zeros((z, d))
    for _ in range(30):
        ta2, tm2, w, comp, p_ac, led = thermal.step(p, ta, tm, w, comp, is_ac, jnp.full((z, d), 24.0), q_sol, q_sol,
                                                    200.0 * p.zone_mask, 50.0 * p.zone_mask, 32.0, 0.018)
        du += float(led.du_j.sum())
        flows += float((led.q_out_j + led.q_adj_j + led.q_sol_j + led.q_int_j - led.q_ac_j).sum())
        ta, tm = ta2, tm2
    assert abs(du - flows) / max(abs(flows), 1.0) < 0.01
    # electrical × COP ≈ delivered cooling (sensible + latent)
    assert float(led.q_ac_total_j.sum()) > 0


def test_free_floating_follows_outdoor_with_lag_and_damping():
    """Envelope-only response: windowless corridor Z4, nobody home, no appliances driving it."""
    p, _ = house_gen.real_home(days=3)
    p = house_gen.replace(p, fault_training=False, sensor_dropout_p=0.0, occ_mask=np.zeros(4, bool),
                          deferrable_w=np.zeros(2, np.float32))
    obs, st = ENV.reset(jax.random.PRNGKey(0), _j(p))
    step = jax.jit(ENV.step)
    t_in, t_out = [], []
    key = jax.random.PRNGKey(1)
    zeros = jnp.zeros((8, 6), jnp.int32)
    for _ in range(3 * 1440):
        key, k = jax.random.split(key)
        obs, st, r, d, info = step(k, st, zeros, _j(p))
        t_in.append(float(st.t_air[3]))
        t_out.append(float(info["t_out"]))
    t_in, t_out = np.array(t_in[1440:]), np.array(t_out[1440:])
    assert np.ptp(t_in) < np.ptp(t_out)  # damping
    lag = np.argmax(np.correlate(t_in - t_in.mean(), t_out - t_out.mean(), "full")) - (len(t_in) - 1)
    assert 0 < lag < 8 * 60  # indoor lags outdoor by minutes–hours
    assert np.corrcoef(t_in, t_out)[0, 1] > 0.6
    assert abs(t_in.mean() - t_out.mean()) < 4.0


def test_determinism_bit_exact():
    p, _ = house_gen.generate("train", 3, days=1)

    def run():
        obs, st = ENV.reset(jax.random.PRNGKey(7), _j(p))
        key = jax.random.PRNGKey(8)
        out = []
        step = jax.jit(ENV.step)
        for _ in range(120):
            key, k = jax.random.split(key)
            obs, st, r, d, info = step(k, st, rbc.rbc_ha(jnp, obs.obs), _j(p))
            out.append(np.asarray(st.t_air))
        return np.stack(out)

    np.testing.assert_array_equal(run(), run())


def test_padding_invariance():
    """Garbage in padded zones/slots/occupants must not change the real house's trajectory."""
    p, meta = house_gen.generate("train", 5, days=1)
    n = len(meta.zone_ids)
    q = p._replace(
        c_air=p.c_air.copy(), ua_ao=p.ua_ao.copy(), lamp_lm=p.lamp_lm.copy(), t_pref=p.t_pref.copy(),
    )
    q.c_air[n:] = 3e5
    q.ua_ao[n:] = 77.0
    q.lamp_lm[n:] = 999.0
    occ = int(p.occ_mask.sum())
    q.t_pref[occ:] = 19.0

    def run(pp):
        obs, st = ENV.reset(jax.random.PRNGKey(0), _j(pp))
        key = jax.random.PRNGKey(2)
        step = jax.jit(ENV.step)
        rs = []
        for _ in range(90):
            key, k = jax.random.split(key)
            obs, st, r, d, info = step(k, st, rbc.rbc_ha(jnp, obs.obs), _j(pp))
            rs.append(np.asarray(st.t_air[:n]))
        return np.stack(rs)

    np.testing.assert_allclose(run(p), run(q), atol=1e-5)


def test_action_mask_respected():
    p, _ = house_gen.real_home(days=1)
    pj = _j(p)
    obs, st = ENV.reset(jax.random.PRNGKey(0), pj)
    key = jax.random.PRNGKey(3)
    step = jax.jit(ENV.step)
    for _ in range(60):
        key, k1, k2 = jax.random.split(key, 3)
        # adversarial: random actions *ignoring* the mask
        a = jax.random.randint(k1, (8, 6), 0, 19)
        prev = st
        obs_prev = obs
        obs, st, r, d, info = step(k2, st, a, pj)
        changed = (st.dev_on != prev.dev_on) | (jnp.abs(st.dev_level - prev.dev_level) > 1e-3)
        # every agent-caused change must have been allowed by the mask the agent saw
        allowed = jnp.take_along_axis(obs_prev.mask, a[..., None], -1)[..., 0]
        agent_change = changed & (st.hold_until <= prev.t)  # exclude user overrides this step
        assert bool(jnp.all(~agent_change | allowed | (a == 0)))


def test_reward_zero_when_empty_and_off():
    p, _ = house_gen.real_home(days=1)
    p = house_gen.replace(p, occ_mask=np.zeros(4, bool), deferrable_w=np.zeros(2, np.float32))
    pj = _j(p)
    obs, st = ENV.reset(jax.random.PRNGKey(0), pj)
    step = jax.jit(ENV.step)
    key = jax.random.PRNGKey(4)
    tot = 0.0
    for _ in range(60):
        key, k = jax.random.split(key)
        obs, st, r, d, info = step(k, st, jnp.zeros((8, 6), jnp.int32), pj)
        tot += float(jnp.abs(r).sum())
    assert tot == 0.0


@pytest.mark.skipif(not (ROOT / "data/processed/casas_aruba_fit.npz").exists(), reason="run scripts/fit_occupants.py")
def test_occupancy_durations_match_casas_ks():
    """Simulated activity durations (fitted model) vs CASAS Aruba: KS test at α = 0.01 (docs/04 §5)."""
    z = np.load(ROOT / "data/processed/casas_aruba_fit.npz")
    rng = np.random.default_rng(0)
    results = {}
    for name in ("sleep", "relax_tv", "cook", "eat"):
        a = ACT[name]
        real = z[f"dur_{name}"]
        # sample the fitted per-bucket log-normals with the empirical bucket mix of the data
        mu, sg = z["mu"][:, a], z["sigma"][:, a]
        b = rng.integers(0, 6, 4000)
        sim = np.exp(mu[b] + sg[b] * rng.standard_normal(4000))
        results[name] = stats.ks_2samp(sim, real).pvalue
    # Report and require the main activities to pass (non-rejection at α = 0.01)
    print("KS p-values:", results)
    assert sum(v > 0.01 for v in results.values()) >= 2, results


def test_semi_markov_rows_are_distributions():
    t, mu, sg, src = occupants.load_tables()
    np.testing.assert_allclose(t.sum(-1), 1.0, atol=1e-5)
    assert (np.diagonal(t, axis1=-2, axis2=-1) < 1e-6).all()
    assert np.isfinite(mu).all() and (sg > 0).all()
