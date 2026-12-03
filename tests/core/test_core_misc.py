from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from homeswarm.core import obs_builder as ob
from homeswarm.core import placement, schemas, shield
from homeswarm.core.constants import AC_SETPOINTS_C, DC, MAX_DEV_PER_ZONE, N_ACTIONS
from homeswarm.core.devices import DeviceState, command_to_dps, decode_action, dps_to_state, load_devices
from homeswarm.sim.house_gen import ROOT

PEERS = {"peer_a": 2.0, "peer_b": 1.5, "peer_c": 1.0}
AGENTS = [f"room:Z{i}" for i in range(1, 9)]


# ------------------------------------------------------------------ placement
def test_hrw_deterministic_and_failover_minimal_disruption():
    a1 = placement.assign(AGENTS, PEERS)
    assert a1 == placement.assign(AGENTS, dict(reversed(list(PEERS.items()))))
    alive = ["peer_a", "peer_c"]
    a2 = placement.assign(AGENTS, PEERS, alive)
    for ag in AGENTS:
        assert a2[ag] in alive
        if a1[ag] != "peer_b":
            assert a2[ag] == a1[ag]  # only the dead peer's agents move
        else:
            assert a2[ag] == placement.rank(ag, PEERS)[1] or placement.rank(ag, PEERS)[1] == "peer_b"


def test_hrw_capacity_weighting():
    agents = [f"a{i}" for i in range(3000)]
    counts = {p: 0 for p in PEERS}
    for a in agents:
        counts[placement.owner(a, PEERS)] += 1
    assert counts["peer_a"] > counts["peer_b"] > counts["peer_c"]
    assert placement.owner("x", PEERS, alive=[]) is None


# ------------------------------------------------------------------ schemas
def test_schema_roundtrip_and_version_reject():
    raw = schemas.encode(schemas.HEARTBEAT, {"node": "peer_a", "seq": 3})
    assert schemas.decode(raw, schemas.HEARTBEAT)["node"] == "peer_a"
    import msgpack

    bad = msgpack.packb({"v": 99, "k": "hb"})
    with pytest.raises(schemas.SchemaError):
        schemas.decode(bad)
    with pytest.raises(schemas.SchemaError):
        schemas.decode(b"\xff\x00garbage")


# ------------------------------------------------------------------ shield
def _mask(cls, since=30.0, on=False, presence=0.0, minute=12 * 60, sleep=False, hold=False, over=False, avail=True):
    cfg = shield.ShieldConfig.from_yaml()
    dc = np.full((1, MAX_DEV_PER_ZONE), 0)
    dc[0, 0] = DC[cls]
    f = lambda v, dt=bool: np.full((1, MAX_DEV_PER_ZONE), v, dtype=dt)  # noqa: E731
    return shield.action_mask(np, cfg, dc, f(avail), f(hold), f(since, float), f(on), np.array([presence]),
                              np.array([minute]), np.array([sleep]), np.array([over]))[0, 0]


def test_shield_rules():
    assert _mask("lamp").sum() == 19 and _mask("ac").sum() == 9 and _mask("none").sum() == 1
    m = _mask("ac", since=3.0, on=True)  # min-on 5 min: cannot switch off
    assert not m[1] and m[2:9].all()
    m = _mask("ac", since=2.5, on=False)  # min-off 3 min: cannot switch on
    assert not m[2:9].any() and m[1]
    assert _mask("ac", since=1.0).sum() == 1  # rate limit: only no-op
    assert _mask("ac", over=True)[2:9].sum() == 0  # power cap
    assert _mask("curtain", since=4.0).sum() == 1
    assert _mask("curtain", sleep=True).sum() == 1
    m = _mask("lamp", presence=0.9, minute=21 * 60)  # occupied at night → no darkness
    assert not m[1:4].any() and m[4:].all()
    assert _mask("lamp", presence=0.9, minute=21 * 60, sleep=True)[1:4].all()
    assert _mask("lamp", hold=True).sum() == 1 and _mask("lamp", avail=False).sum() == 1
    for m in (_mask("lamp"), _mask("ac", since=0.0)):
        assert m[0]  # no-op always allowed
    acts = np.array([[1, 5]])
    mask = np.ones((1, 2, N_ACTIONS), bool)
    mask[0, 1, 5] = False
    safe, iv = shield.project(np, acts, mask)
    assert safe.tolist() == [[1, 0]] and iv.tolist() == [[False, True]]


# ------------------------------------------------------------------ devices / DP mapping
def test_dp_mapping_roundtrip():
    specs = {s.id: s for s in load_devices(ROOT / "configs/home/real_home_v1/devices.yaml")}
    lamp = specs["lamp_z1_a"]
    for a in range(1, 19):
        cmd = decode_action("lamp", a)
        st = dps_to_state(lamp, command_to_dps(lamp, cmd), DeviceState())
        assert st.on == (cmd["bri_pct"] > 0)
        if cmd["bri_pct"] > 0:
            assert abs(st.level * 100 - cmd["bri_pct"]) < 1.0
            assert abs(2700 + st.aux * 3300 - cmd["cct_k"]) < 10
    ac = specs["ac_z2"]
    for a in range(1, 9):
        cmd = decode_action("ac", a)
        st = dps_to_state(ac, command_to_dps(ac, cmd), DeviceState(on=True, level=0.5))
        assert st.on == cmd["on"]
        if cmd["on"]:
            assert round(22 + st.level * 6) in AC_SETPOINTS_C and round(22 + st.level * 6) == cmd["setpoint_c"]
    cur = specs["curtain_z1"]
    st = dps_to_state(cur, {"3": 25})
    assert abs(st.level - 0.75) < 1e-6  # 25 % open = 75 % closed


# ------------------------------------------------------------------ obs builder identical in numpy and JAX
def test_obs_builder_numpy_equals_jax():
    rng = np.random.default_rng(0)
    args = dict(minute_of_day=rng.uniform(0, 1440, 3), day_of_week=rng.integers(0, 7, 3), tariff_mult=np.ones(3),
                price_mult=np.ones(3), t_out_c=rng.normal(30, 2, 3), ghi_wm2=rng.uniform(0, 900, 3),
                t_out_fc_c=rng.normal(30, 2, 3), ghi_fc_wm2=rng.uniform(0, 900, 3), rh_out=rng.uniform(50, 90, 3),
                w=np.ones((3, 6)))
    g_np = ob.global_features(np, **args)
    g_j = ob.global_features(jnp, **{k: jnp.asarray(v) for k, v in args.items()})
    np.testing.assert_allclose(g_np, np.asarray(g_j), rtol=1e-5, atol=1e-6)
    dc = rng.integers(0, 6, (3, 6))
    d_np = ob.device_features(np, dc, rng.random((3, 6)) > 0.5, rng.random((3, 6)), rng.random((3, 6)),
                              np.ones((3, 6), bool), rng.uniform(0, 60, (3, 6)), rng.uniform(0, 900, (3, 6)))
    assert d_np.shape == (3, 6, 13)
