"""Actuator model (docs/04 §3.9, docs/12 §5).

Applies decoded per-slot actions to device state: Tuya command loss, IR open-loop AC (the
agent's *belief* is updated even when the IR frame is lost → desync), curtain travel.
Tuya LAN latency (0.1–0.8 s) is far below the 60 s step and is only modelled in the sandbox.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from homeswarm.core.constants import AC_SETPOINTS_C, DC, LAMP_BRI_PCT, LAMP_CCT_K

CMD_FAIL_P = 0.02
AC_DESYNC_PER_DAY = 0.3

_BRI = jnp.array(LAMP_BRI_PCT, dtype=jnp.float32) / 100.0
_CCT = (jnp.array(LAMP_CCT_K, dtype=jnp.float32) - 2700.0) / 3300.0
_SP = (jnp.array(AC_SETPOINTS_C, dtype=jnp.float32) - 22.0) / 6.0


def decode(dev_class, a):
    """Per-slot action → (has_cmd, on, level, aux) targets."""
    lamp_bi = jnp.clip((a - 1) // 3, 0, 5)
    lamp_ci = jnp.clip((a - 1) % 3, 0, 2)
    is_l = dev_class == DC["lamp"]
    is_c = dev_class == DC["curtain"]
    is_a = dev_class == DC["ac"]
    is_f = dev_class == DC["fan"]
    has = a > 0
    on = jnp.where(is_l, _BRI[lamp_bi] > 0, jnp.where(is_c, a > 1, jnp.where(is_a | is_f, a >= 2, False)))
    level = jnp.where(
        is_l, _BRI[lamp_bi], jnp.where(is_c, (jnp.clip(a - 1, 0, 4)) * 0.25, jnp.where(is_a, _SP[jnp.clip(a - 2, 0, 6)], on * 1.0))
    )
    aux = jnp.where(is_l, _CCT[lamp_ci], 0.0)
    return has & (dev_class > 0), on, level, aux


def apply(key, p, actions, dev_on, dev_level, dev_aux, bel_on, bel_level, since_switch):
    """Returns updated (dev_on, dev_level, dev_aux, bel_on, bel_level, since_switch, n_switch[Z])."""
    has, on, level, aux = decode(p.dev_class, actions)
    k1, _ = jax.random.split(key)
    lost = jax.random.uniform(k1, actions.shape) < CMD_FAIL_P
    is_ac = p.dev_class == DC["ac"]
    exec_ = has & ~lost
    is_l = p.dev_class == DC["lamp"]
    changed = exec_ & ((on != dev_on) | (jnp.abs(level - dev_level) > 1e-3) | (is_l & (jnp.abs(aux - dev_aux) > 1e-3)))
    n_on, n_level, n_aux = (
        jnp.where(exec_, on, dev_on),
        jnp.where(exec_, jnp.where(is_ac & ~on, dev_level, level), dev_level),
        jnp.where(exec_, aux, dev_aux),
    )
    # IR open loop: belief follows the *command* for AC, actual state for verifiable devices
    b_on = jnp.where(is_ac, jnp.where(has, on, bel_on), n_on)
    b_level = jnp.where(is_ac, jnp.where(has & on, level, bel_level), n_level)
    since = jnp.where(changed, 0.0, since_switch + 1.0)
    return n_on, n_level, n_aux, b_on, b_level, since, changed.sum(-1)


def ac_desync(key, p, dev_on, bel_on):
    """Physical remote used without the system noticing (unmetered AC only)."""
    k1, _ = jax.random.split(key)
    is_ac = p.dev_class == DC["ac"]
    ev = is_ac & (jax.random.uniform(k1, dev_on.shape) < AC_DESYNC_PER_DAY / 1440.0)
    new_on = jnp.where(ev, ~dev_on, dev_on)
    new_bel = jnp.where(is_ac & p.ac_metered, new_on, bel_on)
    return new_on, new_bel
