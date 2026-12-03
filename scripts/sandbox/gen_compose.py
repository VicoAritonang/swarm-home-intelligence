"""Generate the Docker sandbox (deploy/compose/sandbox.yml) from the house's device catalogue.

One container per Tuya device (own hostname/IP on the IoT network), one per virtual ESP32
node, three compute peers, the HIL world, Mosquitto and the dashboard. Sandbox-only Tuya local
keys are derived deterministically and written to deploy/compose/.sandbox/tuya_keys.json.

    python scripts/sandbox/gen_compose.py [--speed 30] [--policy auto|rbc] [--scenario sc01]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from homeswarm.core.devices import load_devices
from homeswarm.sandbox.tuya_device import sandbox_local_key

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / "configs" / "home" / "real_home_v1"
OUT = ROOT / "deploy" / "compose"
PEERS = {"peer_a": 2.0, "peer_b": 1.5, "peer_c": 1.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=30.0)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--policy", default="auto")
    ap.add_argument("--scenario", default="")
    args = ap.parse_args()
    home = yaml.safe_load((HOME / "home.yaml").read_text(encoding="utf-8"))
    specs = load_devices(HOME / "devices.yaml")
    sb = OUT / ".sandbox"
    (sb / "data").mkdir(parents=True, exist_ok=True)
    keys = {s.backend["device_id"]: sandbox_local_key(s.backend["device_id"]) for s in specs}
    (sb / "tuya_keys.json").write_text(json.dumps(keys, indent=1))
    (sb / "mosquitto.conf").write_text("listener 1883\nallow_anonymous true\npersistence false\n")
    common_env = {"MQTT_HOST": "mosquitto", "LOG_LEVEL": "INFO"}
    rt = {"image": "homeswarm-runtime:latest", "restart": "unless-stopped", "networks": ["iot"]}
    services: dict[str, dict] = {
        "mosquitto": {"image": "eclipse-mosquitto:2", "container_name": "hs-mosquitto", "networks": ["iot"],
                      "volumes": ["./.sandbox/mosquitto.conf:/mosquitto/config/mosquitto.conf:ro"],
                      "ports": ["1883:1883"]},
        "world": {"image": "homeswarm-sim:latest", "container_name": "hs-world", "networks": ["iot"],
                  "restart": "unless-stopped", "depends_on": ["mosquitto"],
                  "command": ["python", "-m", "homeswarm.sandbox.world"],
                  "environment": {**common_env, "SPEED": str(args.speed), "DAYS": str(args.days), "SEED": "0",
                                  "SCENARIO": args.scenario, "OUT_DIR": "/data"},
                  "volumes": ["./.sandbox/data:/data"]},
    }
    for s in specs:
        services[f"dev_{s.id}"] = {
            **rt, "container_name": f"hs-dev-{s.id}", "hostname": s.backend["ip"],
            "networks": {"iot": {"aliases": [s.backend["ip"]]}},
            "command": ["python", "-m", "homeswarm.sandbox.tuya_device"], "depends_on": ["mosquitto"],
            "environment": {**common_env, "DEVICE_ID": s.id}, "mem_limit": "96m"}
    for z in home["zones"]:
        node = z.get("node")
        if not node:
            continue
        key = node.replace("-", "_")
        if key in services:
            services[key]["environment"]["ZONES"] += f",{z['id']}"
            continue
        services[key] = {**rt, "container_name": f"hs-{node}", "hostname": node, "depends_on": ["mosquitto"],
                         "command": ["python", "-m", "homeswarm.sandbox.sensor_node"],
                         "environment": {**common_env, "NODE_ID": node, "ZONES": z["id"],
                                         "TUYA_KEYS": "/secrets/tuya_keys.json"},
                         "volumes": ["./.sandbox/tuya_keys.json:/secrets/tuya_keys.json:ro"], "mem_limit": "128m"}
    for p in PEERS:
        others = ",".join(f"tcp/{o}:7447" for o in PEERS if o != p)
        services[p] = {**rt, "container_name": f"hs-{p}", "hostname": p, "depends_on": ["mosquitto", "world"],
                       "command": ["python", "-m", "homeswarm.runtime.peer"], "cap_add": ["NET_ADMIN"],
                       "environment": {**common_env, "NODE_ID": p, "PEERS": json.dumps(PEERS),
                                       "ZENOH_CONNECT": others, "TUYA_KEYS": "/secrets/tuya_keys.json",
                                       "REGISTRY_DIR": "/models", "TRUSTED_KEYS": "/keys", "POLICY": args.policy,
                                       "TELEMETRY_DIR": "/data/telemetry"},
                       "volumes": ["./.sandbox/tuya_keys.json:/secrets/tuya_keys.json:ro",
                                   "./.sandbox/models:/models:ro", "./.sandbox/keys/trusted:/keys:ro",
                                   "./.sandbox/data:/data"], "mem_limit": "256m"}
    services["dashboard"] = {**rt, "container_name": "hs-dashboard", "depends_on": ["mosquitto"],
                             "command": ["uvicorn", "dashboard.app:app", "--host", "0.0.0.0", "--port", "8080"],
                             "environment": {**common_env, "ZENOH_CONNECT": ",".join(f"tcp/{p}:7447" for p in PEERS)},
                             "ports": ["8080:8080"]}
    compose = {"name": "homeswarm", "services": services,
               "networks": {"iot": {"driver": "bridge", "ipam": {"config": [{"subnet": "172.30.0.0/24"}]}}}}
    (OUT / "sandbox.yml").write_text("# GENERATED by scripts/sandbox/gen_compose.py — do not edit by hand\n"
                                     + yaml.safe_dump(compose, sort_keys=False, width=120))
    print(f"wrote {OUT / 'sandbox.yml'}: {len(services)} services ({len(specs)} Tuya devices)")


if __name__ == "__main__":
    main()
