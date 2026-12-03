"""Summarise a HIL sandbox session and compare it with the pure simulator (docs/16 §8).

Reads deploy/compose/.sandbox/data/world_truth.jsonl (world ground truth) and the peers'
telemetry, then runs the same policy in pure simulation on the same house/seed/duration.

    python scripts/sandbox/hil_summary.py --ckpt reports/raw/train/mappo_s0/checkpoint.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from homeswarm.agents import rbc
from homeswarm.agents.mappo import greedy_policy_fn, load_checkpoint, train_w_of
from homeswarm.eval import runner
from homeswarm.sim import house_gen

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "deploy" / "compose" / ".sandbox" / "data"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    data = Path(a.data)
    rows = [json.loads(line) for line in (data / "world_truth.jsonl").open()]
    last = rows[-1]
    minutes = last["sim_min"]
    days = minutes / 1440
    k = last["kpi"]
    hil = {"sim_minutes": minutes, "E_kwh_day": k["energy_kwh"] / days, "TDH_day": k["tdh"] / days,
           "VDH_day": k["vdh"] / days, "Override_day": k["overrides"] / days, "LAN_cmds_day": k["lan_switches"] / days,
           "IR_frames_lost": k["ir_lost"], "Peak15_w": k["peak_w"]}
    tele = {}
    for f in (data / "telemetry").glob("*.jsonl"):
        lines = f.read_text().splitlines()
        if lines:
            t = json.loads(lines[-1])
            tele[t["node"]] = {"tuya_p50_ms": t["tuya_latency_ms_p50"], "tuya_p99_ms": t["tuya_latency_ms_p99"],
                               "minutes_late": t["stats"]["steps_late"], "failovers": t["stats"]["failovers"],
                               "commands": t["bridge"]["cmd"], "cmd_fail": t["bridge"]["cmd_fail"],
                               "retries": t["bridge"]["retries"], "zenoh_bytes": t["zenoh_bytes_out"],
                               "policy": t["policy"], "mode": t.get("mode"),
                               "shadow_slots": sum(a.get("shadow_slots", 0) for a in t["agents"].values()),
                               "shadow_agree": sum(a.get("shadow_agree", 0) for a in t["agents"].values()),
                               "shadow_would_shield": sum(a.get("shadow_would_shield", 0) for a in t["agents"].values()),
                               "overrides_detected": sum(a.get("overrides", 0) for a in t["agents"].values()),
                               "shield_interventions": sum(a.get("shield", 0) for a in t["agents"].values())}
    # pure-sim twin of the same session
    p, _ = house_gen.real_home(days=max(1, int(np.ceil(days))), seed=0)
    p = house_gen.replace(p, fault_training=False, p_loss=0.0, sensor_dropout_p=0.0)
    if a.ckpt:
        meta, prm, nrm = load_checkpoint(ROOT / a.ckpt)
        pol = greedy_policy_fn(meta["config"]["variant"], prm, nrm, train_w_of(meta))
    else:
        pol = lambda k_, o: rbc.rbc_ha(jnp, o.obs)  # noqa: E731
    p1 = jax.tree_util.tree_map(lambda x: jnp.asarray(x)[None], p)
    fn = runner.make_eval(pol, int(minutes))
    acc, _ = fn(jax.random.split(jax.random.PRNGKey(0), 1), p1)
    s = runner.summarize(acc, int(minutes))
    sim = {k2: float(np.asarray(v)[0]) for k2, v in s.items() if k2 in ("E_kwh_day", "TDH_day", "VDH_day",
                                                                      "Override_day")}
    slots = sum(v["shadow_slots"] for v in tele.values())
    if slots:
        hil["shadow_agreement_pct"] = round(100 * sum(v["shadow_agree"] for v in tele.values()) / slots, 1)
        hil["shadow_would_be_shielded"] = sum(v["shadow_would_shield"] for v in tele.values())
    out = {"hil": hil, "pure_sim_same_policy": sim, "peers": tele,
           "note": "single stochastic HIL session vs single sim run; differences include real network latency, "
                   "Tuya command loss/retries, IR loss, peer scheduling jitter."}
    d = ROOT / "reports" / "raw" / "hil"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"summary{'_' + a.tag if a.tag else ''}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
