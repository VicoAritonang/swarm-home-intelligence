from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from homeswarm.agents import mappo, rbc
from homeswarm.agents import networks as nn
from homeswarm.agents.policy_np import NumpyPolicy, export_actor
from homeswarm.agents.preference_bandit import BayesLinear, features
from homeswarm.core.constants import MAX_DEV_PER_ZONE, MAX_ZONES, N_ACTIONS, OBS_DIM
from homeswarm.runtime.registry import Registry, RegistryError, generate_keypair, load_private, load_public


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    d = tmp_path_factory.mktemp("ck")
    cfg = mappo.PPOConfig(n_envs=4, rollout=8, hidden=(32, 32))
    init, *_ = mappo.make_train(cfg)
    params, _opt, norms = init(jax.random.PRNGKey(0))
    norms["obs"]["mean"] = jnp.linspace(-1, 1, OBS_DIM)
    norms["obs"]["var"] = jnp.linspace(0.5, 2, OBS_DIM)
    mappo.save_checkpoint(d / "ck.npz", cfg, params, norms)
    return d / "ck.npz", params, norms


def test_numpy_policy_matches_jax(ckpt, tmp_path):
    path, params, norms = ckpt
    export_actor(path, tmp_path / "actor.npz")
    pol = NumpyPolicy.load(tmp_path / "actor.npz")
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(MAX_ZONES, OBS_DIM)).astype(np.float32)
    mask = rng.random((MAX_ZONES, MAX_DEV_PER_ZONE, N_ACTIONS)) > 0.3
    mask[..., 0] = True
    lj = nn.actor_logits(params["actor"], nn.RunningNorm.apply(norms["obs"], jnp.asarray(obs)), jnp.asarray(mask))
    ln = pol.logits(obs, mask)
    valid = mask
    np.testing.assert_allclose(ln[valid], np.asarray(lj)[valid], rtol=1e-4, atol=1e-4)
    assert (pol.act(obs, mask) == np.asarray(jnp.argmax(lj, -1))).all()


def test_registry_signature_and_tamper(ckpt, tmp_path):
    path, *_ = ckpt
    generate_keypair(tmp_path / "k.key", tmp_path / "learner.pub")
    export_actor(path, tmp_path / "a.npz")
    reg = Registry(tmp_path / "reg", {"learner": load_public(tmp_path / "learner.pub")})
    reg.publish("M6", "0.1.0", tmp_path / "a.npz", "learner", load_private(tmp_path / "k.key"))
    art, man = reg.latest("M6")
    assert man["version"] == "0.1.0" and art.exists()
    # tamper with the artifact → rejected
    data = bytearray(art.read_bytes())
    data[-10] ^= 0xFF
    art.write_bytes(bytes(data))
    with pytest.raises(RegistryError):
        reg.latest("M6")
    # unknown signer → rejected
    with pytest.raises(RegistryError):
        Registry(tmp_path / "reg", {}).verify(art.parent)


def test_rbc_numpy_and_jax_agree():
    rng = np.random.default_rng(1)
    obs = rng.normal(size=(5, OBS_DIM)).astype(np.float32)
    obs[:, 76:76 + 6] = 0
    obs[:, 76 + 1] = 1  # slot 0 is a lamp
    np.testing.assert_array_equal(rbc.rbc_ha(np, obs), np.asarray(rbc.rbc_ha(jnp, jnp.asarray(obs))))


def test_bandit_learns_preference():
    m = BayesLinear(rng=np.random.default_rng(0))
    phi = features(21.0, False, 30.0, False)
    for _ in range(15):
        m.update(phi, 23.0)
    mean, sd = m.predict(phi)
    assert abs(mean - 23.0) < 0.3 and sd < 0.5
