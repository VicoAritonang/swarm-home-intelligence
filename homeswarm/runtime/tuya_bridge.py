"""Tuya LAN bridge (docs/02 §4, docs/12 §5) on top of ``tinytuya``.

Retry 2× + state verification, offline masking, and canonical DeviceState via the shared DP
mapping in ``homeswarm.core.devices``. The same code drives real devices and the sandbox
emulators — only ``ip`` and ``local_key`` differ.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import tinytuya

from homeswarm.core.devices import CommandResult, DeviceSpec, DeviceState, command_to_dps, dps_to_state

log = logging.getLogger("tuya")


class TuyaBridge:
    def __init__(self, specs: list[DeviceSpec], keys: dict[str, str], timeout_s: float = 2.0, retries: int = 2):
        self.specs = {s.id: s for s in specs}
        self.keys = keys
        self.timeout_s = timeout_s
        self.retries = retries
        self.state: dict[str, DeviceState] = {s.id: DeviceState() for s in specs}
        self.available: dict[str, bool] = {s.id: True for s in specs}
        self.fail_count: dict[str, int] = {s.id: 0 for s in specs}
        self.stats = {"cmd": 0, "cmd_fail": 0, "retries": 0, "reads": 0, "read_fail": 0, "latency_ms": []}
        self._locks: dict[str, threading.Lock] = {s.id: threading.Lock() for s in specs}
        self._devs: dict[str, tinytuya.Device] = {}

    @staticmethod
    def load_keys(path: str | Path) -> dict[str, str]:
        return json.loads(Path(path).read_text())

    def _dev(self, spec: DeviceSpec) -> tinytuya.Device:
        d = self._devs.get(spec.id)
        if d is None:
            be = spec.backend
            dev_id = be.get("device_id", spec.id)
            d = tinytuya.Device(dev_id, be.get("ip"), self.keys[dev_id], version=float(be.get("version", "3.3")),
                                port=int(be.get("port", 6668)))
            d.set_socketTimeout(self.timeout_s)
            d.set_socketRetryLimit(1)
            d.set_socketPersistent(False)
            self._devs[spec.id] = d
        return d

    def apply(self, device_id: str, cmd: dict[str, Any]) -> CommandResult:
        spec = self.specs[device_id]
        dps = command_to_dps(spec, cmd)
        if not dps:
            return CommandResult(True, self.state[device_id])
        self.stats["cmd"] += 1
        for attempt in range(self.retries + 1):
            t0 = time.perf_counter()
            try:
                with self._locks[device_id]:
                    resp = self._dev(spec).set_multiple_values(dps)
            except Exception as e:  # noqa: BLE001 - network errors are expected and counted
                resp = {"Error": str(e)}
            ok = isinstance(resp, dict) and "Error" not in resp
            if ok:
                self.stats["latency_ms"].append((time.perf_counter() - t0) * 1000)
                self.stats["latency_ms"] = self.stats["latency_ms"][-500:]
                got = resp.get("dps", {}) if isinstance(resp, dict) else {}
                new = dps_to_state(spec, {**dps, **got}, self.state[device_id])
                self.state[device_id] = new
                self.available[device_id] = True
                self.fail_count[device_id] = 0
                return CommandResult(True, new)
            if attempt < self.retries:
                self.stats["retries"] += 1
        self.stats["cmd_fail"] += 1
        self.fail_count[device_id] += 1
        if self.fail_count[device_id] >= 3:
            self.available[device_id] = False  # masked until it answers again
        return CommandResult(False, self.state[device_id], error=str(resp))

    def read(self, device_id: str) -> DeviceState | None:
        spec = self.specs[device_id]
        self.stats["reads"] += 1
        try:
            with self._locks[device_id]:
                resp = self._dev(spec).status()
        except Exception as e:  # noqa: BLE001
            resp = {"Error": str(e)}
        if not isinstance(resp, dict) or "Error" in resp or "dps" not in resp:
            self.stats["read_fail"] += 1
            self.fail_count[device_id] += 1
            if self.fail_count[device_id] >= 3:
                self.available[device_id] = False
            return None
        self.fail_count[device_id] = 0
        self.available[device_id] = True
        st = dps_to_state(spec, resp["dps"], self.state[device_id])
        self.state[device_id] = st
        return st
