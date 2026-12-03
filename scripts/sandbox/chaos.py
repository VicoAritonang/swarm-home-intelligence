"""Chaos controller for the Docker sandbox (docs/16 §8): real fault injection + measurements.

    python scripts/sandbox/chaos.py kill peer_b            # docker kill, measure failover
    python scripts/sandbox/chaos.py start peer_b
    python scripts/sandbox/chaos.py netem peer_c --loss 30 --delay-ms 50
    python scripts/sandbox/chaos.py partition peer_c --seconds 30
    python scripts/sandbox/chaos.py sensor-off node-b --seconds 120
    python scripts/sandbox/chaos.py all-peers-down --seconds 30     # graceful degradation L-C
    python scripts/sandbox/chaos.py suite                           # runs the E8-HIL suite, writes a report

Failover time is measured from the moment the container is killed to the first takeover
event that the dashboard (a read-only swarm member) observes, plus the agent's first action.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NET = "homeswarm_iot"
DASH = "http://localhost:8080/api/state"


def sh(*args: str, check: bool = True) -> str:
    r = subprocess.run(list(args), capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def state() -> dict:
    with urllib.request.urlopen(DASH, timeout=5) as r:
        return json.load(r)


def wait_takeover(dead: str, t_kill: float, timeout: float = 30.0) -> dict:
    """Poll the dashboard until every agent of the dead peer has a new owner."""
    t_end = time.time() + timeout
    seen: dict[str, float] = {}
    roles_before = None
    while time.time() < t_end:
        s = state()
        if roles_before is None:
            roles_before = s["peers"].get(dead, {}).get("roles", [])
        for e in s["events"]:
            if e["kind"] == "failover" and e["ts"] >= t_kill and dead in e.get("dead", []):
                seen.setdefault(e["agent"], e["ts"])
        if roles_before and all(a in seen for a in roles_before):
            break
        time.sleep(0.2)
    return {"agents": roles_before or [], "takeover_s": {a: round(t - t_kill, 2) for a, t in seen.items()},
            "failover_s_max": round(max(seen.values()) - t_kill, 2) if seen else None}


def kill(peer: str) -> dict:
    before = state()["peers"].get(peer, {}).get("roles", [])
    t0 = time.time()
    sh("docker", "kill", f"hs-{peer}")
    res = wait_takeover(peer, t0)
    res["agents"] = res["agents"] or before
    res["kill_ts"] = t0
    print(json.dumps(res, indent=1))
    return res


def start(peer: str) -> None:
    sh("docker", "start", f"hs-{peer}")


def netem(peer: str, loss: float, delay_ms: float) -> None:
    sh("docker", "exec", f"hs-{peer}", "tc", "qdisc", "replace", "dev", "eth0", "root", "netem",
       "loss", f"{loss}%", "delay", f"{delay_ms}ms")


def netem_clear(peer: str) -> None:
    sh("docker", "exec", f"hs-{peer}", "tc", "qdisc", "del", "dev", "eth0", "root", check=False)


def partition(peer: str, seconds: float) -> dict:
    t0 = time.time()
    sh("docker", "network", "disconnect", NET, f"hs-{peer}")
    time.sleep(seconds)
    sh("docker", "network", "connect", "--alias", peer, NET, f"hs-{peer}")
    # measure time for the shared map to converge again: dashboard replica sees fresh cells from the peer
    t_back = time.time()
    conv = None
    for _ in range(100):
        s = state()
        if s["peers"].get(peer, {}).get("alive"):
            conv = round(time.time() - t_back, 2)
            break
        time.sleep(0.2)
    res = {"peer": peer, "partition_s": seconds, "rejoin_s": conv, "start": t0}
    print(json.dumps(res))
    return res


def suite(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
    s0 = state()
    report["baseline"] = {p: i["roles"] for p, i in s0["peers"].items()}
    fails = []
    for peer in ("peer_b", "peer_a", "peer_c"):
        r = kill(peer)
        fails.append({"peer": peer, **r})
        time.sleep(20)
        start(peer)
        time.sleep(15)
    report["kill"] = fails
    netem("peer_c", 30, 50)
    time.sleep(30)
    report["netem_30pct_peer_c"] = {p: i["alive"] for p, i in state()["peers"].items()}
    netem_clear("peer_c")
    report["partition"] = partition("peer_c", 30)
    time.sleep(10)
    # graceful degradation L-C: every compute peer down
    for p in ("peer_a", "peer_b", "peer_c"):
        sh("docker", "stop", "-t", "1", f"hs-{p}")
    time.sleep(25)
    report["all_peers_down_nodes"] = state()["nodes"]
    for p in ("peer_a", "peer_b", "peer_c"):
        start(p)
    time.sleep(15)
    report["after_recovery"] = {p: i["roles"] for p, i in state()["peers"].items()}
    (out / "chaos_report.json").write_text(json.dumps(report, indent=1))
    print("wrote", out / "chaos_report.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action")
    ap.add_argument("target", nargs="?")
    ap.add_argument("--loss", type=float, default=30)
    ap.add_argument("--delay-ms", type=float, default=50)
    ap.add_argument("--seconds", type=float, default=30)
    a = ap.parse_args()
    if a.action == "kill":
        kill(a.target)
    elif a.action == "start":
        start(a.target)
    elif a.action == "netem":
        netem(a.target, a.loss, a.delay_ms)
    elif a.action == "netem-clear":
        netem_clear(a.target)
    elif a.action == "partition":
        partition(a.target, a.seconds)
    elif a.action == "sensor-off":
        sh("docker", "stop", f"hs-{a.target}")
        time.sleep(a.seconds)
        sh("docker", "start", f"hs-{a.target}")
    elif a.action == "all-peers-down":
        for p in ("peer_a", "peer_b", "peer_c"):
            sh("docker", "stop", "-t", "1", f"hs-{p}")
        time.sleep(a.seconds)
        print(json.dumps(state()["nodes"], indent=1))
        for p in ("peer_a", "peer_b", "peer_c"):
            start(p)
    elif a.action == "suite":
        suite(ROOT / "reports" / "raw" / "e8_hil")
    else:
        raise SystemExit(f"unknown action {a.action}")


if __name__ == "__main__":
    main()
