"""Real → sim calibration rehearsal (docs/04 §6): fit the M5 twin on 7 days of *sensor-level* logs
from the simulator (stand-in for the 2–4 weeks of passive logging in Phase 5a) and evaluate on a
held-out 3rd week day range, reporting 1 h / 6 h-ahead RMSE vs the docs/16 §9 gate (≤ 0.7 °C).
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from homeswarm.agents import rbc
from homeswarm.eval import runner
from homeswarm.sim import house_gen
from homeswarm.sim.env import HomeSwarmEnv
from homeswarm.twin import sysid

ROOT = Path(__file__).resolve().parents[1]
ZONE = 1  # Z2 bedroom (AC#1 with plug monitor)


def logs(days: int, seed: int) -> sysid.Logs:
    p, _ = house_gen.real_home(days=days, seed=0)
    env = HomeSwarmEnv(random_start=False)
    fn = runner.make_eval(lambda k, o: rbc.rbc_ha(jnp, o.obs), days * 1440, env,
                          record=("raw_temp", "t_out", "ghi", "p_ac_z", "sense_block"))
    p1 = jax.tree_util.tree_map(lambda a: jnp.asarray(a)[None], p)
    _, rec = fn(jax.random.split(jax.random.PRNGKey(seed), 1), p1)
    r = {k: np.asarray(v)[0] for k, v in rec.items()}
    return sysid.Logs(r["raw_temp"][:, ZONE], r["t_out"], r["ghi"], r["p_ac_z"][:, ZONE], r["sense_block"][:, ZONE, 3])


def main() -> None:
    train = logs(7, 1)
    test = logs(3, 2)
    theta, info = sysid.fit(train)
    res = {"zone": "Z2", "fit": info, "params": dict(zip(sysid.PARAMS, np.round(theta, 4).tolist(), strict=True)),
           "rmse_1h_train": round(sysid.rmse_ahead(theta, train, 60), 3),
           "rmse_6h_train": round(sysid.rmse_ahead(theta, train, 360), 3),
           "rmse_1h_holdout": round(sysid.rmse_ahead(theta, test, 60), 3),
           "rmse_6h_holdout": round(sysid.rmse_ahead(theta, test, 360), 3),
           "gate_rmse_c": 0.7, "note": "logs are sensor-level (σ=0.2 °C noise, quantised) from HomeSwarm-Sim"}
    res["gate_passed"] = res["rmse_6h_holdout"] <= 0.7
    out = ROOT / "reports" / "raw" / "twin"
    out.mkdir(parents=True, exist_ok=True)
    (out / "sysid_z2.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
