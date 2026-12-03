"""Tier-A non-learning baselines (docs/05 E0, docs/14 Tier A).

All policies read only the agent's observation (same partial observability as RL agents)
and are written with an ``xp`` array namespace so the runtime can run them in numpy (as the
fallback controller L-C / RBC used during shadow mode).

* ``rbc_ha``   — "Home Assistant style": lamp follows motion (dark rooms), 5-min-ish timeout
                 via presence decay, AC thermostat 25 °C while occupied, curtains by clock.
* ``rbc_sched`` — fixed timetable (lights 18–23, AC 20–06, curtains by clock).
* ``random_policy`` — uniform over shield-valid actions.
"""

from __future__ import annotations

from typing import Any

from homeswarm.core import obs_index as I
from homeswarm.core.constants import ACT, DC, MAX_DEV_PER_ZONE

LAMP_DAY = 1 + 4 * 3 + 1  # 75 % @ 4000 K
LAMP_NIGHT = 1 + 4 * 3 + 0  # 75 % @ 2700 K
LAMP_OFF = 1
AC_OFF = 1
AC_25 = 2 + 3
CURTAIN_OPEN = 1
CURTAIN_CLOSED = 5
FAN_OFF, FAN_ON = 1, 2


def _hour(xp: Any, obs: Any) -> Any:
    ang = xp.arctan2(obs[..., I.SIN_H], obs[..., I.COS_H])
    return (ang / (2 * xp.pi) * 24.0) % 24.0


def _slot_class(xp: Any, obs: Any, d: int) -> Any:
    onehot = obs[..., I.dev(d, 0) : I.dev(d, 0) + 6]
    return xp.argmax(onehot, axis=-1) * (onehot.sum(-1) > 0)


def rbc_ha(xp: Any, obs: Any) -> Any:
    """obs [..., OBS_DIM] → actions [..., D]."""
    hour = _hour(xp, obs)
    night = (hour >= 18) | (hour < 6)
    pres = obs[..., I.PRESENCE]
    temp = obs[..., I.TEMP] * 4.0 + 26.0
    lux = xp.expm1(obs[..., I.LUX] * 7.0)
    sleep = obs[..., I.ACT_P + ACT["sleep"]] > 0.5
    acts = []
    for d in range(MAX_DEV_PER_ZONE):
        cls = _slot_class(xp, obs, d)
        on = obs[..., I.dev(d, I.DEV_ON)] > 0.5
        level = obs[..., I.dev(d, I.DEV_LEVEL)]
        lamp_want_on = (pres > 0.5) & ~sleep & ((lux < 150) | night)
        lamp_want_off = (pres < 0.3) | sleep
        lamp = xp.where(
            lamp_want_on & ~(on & (xp.abs(level - 0.75) < 0.01)),
            xp.where(night, LAMP_NIGHT, LAMP_DAY),
            xp.where(lamp_want_off & on, LAMP_OFF, 0),
        )
        ac_want_on = (pres > 0.5) & (temp > 25.5)
        ac_want_off = pres < 0.15
        ac = xp.where(ac_want_on & ~on, AC_25, xp.where(ac_want_off & on, AC_OFF, 0))
        closed = level > 0.9
        curtain = xp.where(night & ~closed, CURTAIN_CLOSED, xp.where(~night & (level > 0.1), CURTAIN_OPEN, 0))
        fan = xp.where((pres > 0.5) & (temp > 28) & ~on, FAN_ON, xp.where((pres < 0.15) & on, FAN_OFF, 0))
        a = xp.where(cls == DC["lamp"], lamp, xp.where(cls == DC["ac"], ac, xp.where(cls == DC["curtain"], curtain,
                     xp.where(cls == DC["fan"], fan, 0))))
        acts.append(a)
    return xp.stack(acts, axis=-1).astype(xp.int32)


def rbc_sched(xp: Any, obs: Any) -> Any:
    hour = _hour(xp, obs)
    night = (hour >= 18) | (hour < 6)
    lights = (hour >= 18) & (hour < 23)
    ac_time = (hour >= 20) | (hour < 6)
    acts = []
    for d in range(MAX_DEV_PER_ZONE):
        cls = _slot_class(xp, obs, d)
        on = obs[..., I.dev(d, I.DEV_ON)] > 0.5
        level = obs[..., I.dev(d, I.DEV_LEVEL)]
        lamp = xp.where(lights & ~on, LAMP_NIGHT, xp.where(~lights & on, LAMP_OFF, 0))
        ac = xp.where(ac_time & ~on, AC_25, xp.where(~ac_time & on, AC_OFF, 0))
        curtain = xp.where(night & (level < 0.9), CURTAIN_CLOSED, xp.where(~night & (level > 0.1), CURTAIN_OPEN, 0))
        a = xp.where(cls == DC["lamp"], lamp, xp.where(cls == DC["ac"], ac, xp.where(cls == DC["curtain"], curtain, 0)))
        acts.append(a)
    return xp.stack(acts, axis=-1).astype(xp.int32)


def random_policy(key: Any, mask: Any) -> Any:
    import jax

    logits = jax.numpy.where(mask, 0.0, -1e9)
    return jax.random.categorical(key, logits, axis=-1).astype(jax.numpy.int32)


def noop_policy(xp: Any, obs: Any) -> Any:
    return xp.zeros(obs.shape[:-1] + (MAX_DEV_PER_ZONE,), dtype=xp.int32)
