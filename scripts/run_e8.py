"""E8 (sim) robustness + E5/E9 map ablations, evaluated on a trained policy and RBC.

  E8: SC-05/SC-05a peer crash × architecture {decentral+failover, decentral no failover,
      centralised}; packet-loss sweep; sensor-dropout sweep.
  E5: map mode {none, map no decay, map + decay}.  E9: decay half-life sweep.
Ablations are *evaluation-time* (the policy was trained with map+decay and faults on); a full E5/E9
retrains per variant (docs/05) — listed as follow-up.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(eid: str, policies: list[str], tag: str, *extra: str) -> dict:
    cmd = [PY, "scripts/run_eval.py", "--eid", eid, "--policies", *policies, "--tag", tag, *extra]
    print(">>", " ".join(cmd[2:]), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)
    return json.loads((ROOT / "reports" / "raw" / eid / f"summary_{tag}.json").read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--houses", type=int, default=32)
    a = ap.parse_args()
    pol = ["rbc_ha", f"ckpt:{a.ckpt}"]
    h = str(a.houses)
    for sc in ("sc01", "sc05", "sc05a", "sc06", "sc07"):
        for arch, name in ((0, "failover"), (1, "nofailover"), (2, "central")):
            run("e8", pol, f"{sc}_{name}", "--scenario", sc, "--houses", h, "--set", f"arch={arch}")
    for loss in (0.0, 0.05, 0.15, 0.3):
        run("e8", pol, f"loss{int(loss * 100)}", "--houses", h, "--days", "2", "--set", f"p_loss={loss}")
    for drop in (0.0, 0.01, 0.05):
        run("e8", pol, f"dropout{int(drop * 100)}", "--houses", h, "--days", "2", "--set", f"sensor_dropout_p={drop}")
    for mode in (0, 1, 2):
        run("e5", pol, f"map{mode}", "--houses", h, "--days", "2", "--set", f"map_mode={mode}")
    for hl in (30, 120, 300, 900, 1800):
        run("e9", pol, f"hl{hl}", "--scenario", "sc07", "--houses", h, "--set", "map_mode=2", f"map_half_life_s={hl}")


if __name__ == "__main__":
    main()
