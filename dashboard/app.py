"""Home Field Map dashboard (docs/02 §7, docs/15 §13): FastAPI + WebSocket.

Joins the swarm as a *read-only Zenoh peer* (it keeps its own CRDT replica from the gossip, so
what you see is literally the shared map) and reads the sandbox ground truth from MQTT to show
"map vs. reality" side by side.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import time
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

from homeswarm.core import schemas
from homeswarm.core.field_map import FieldMap, delta_from_wire
from homeswarm.core.hlc import HLClock
from homeswarm.core.schemas import Topics
from homeswarm.runtime.bus import MqttBus, ZenohBus

STATIC = Path(__file__).resolve().parent / "static"
app = FastAPI(title="HomeSwarm dashboard")


class State:
    def __init__(self) -> None:
        self.fmap = FieldMap("dashboard", HLClock("dashboard"))
        self.truth: dict[str, Any] = {}
        self.peers: dict[str, dict[str, Any]] = {}
        self.tele: dict[str, dict[str, Any]] = {}
        self.nodes: dict[str, dict[str, Any]] = {}
        self.intents: dict[str, dict[str, Any]] = {}
        self.price: dict[str, Any] = {}
        self.events: deque[dict[str, Any]] = deque(maxlen=60)
        self.power: deque[tuple[int, float]] = deque(maxlen=720)
        self.bytes = {"map": 0, "sense": 0}

    def event(self, kind: str, text: str, **kw: Any) -> None:
        self.events.appendleft({"ts": time.time(), "kind": kind, "text": text, **kw})


S = State()
BUSES: dict[str, Any] = {}


def _zenoh_handlers(z: ZenohBus) -> None:
    def hb(k: str, p: bytes) -> None:
        m = schemas.decode(p)
        S.peers[m["node"]] = {**m, "seen": time.time()}

    def mp(k: str, p: bytes) -> None:
        m = schemas.decode(p)
        S.bytes["map"] += len(p)
        S.fmap.merge(delta_from_wire(m["rows"]))

    def place(k: str, p: bytes) -> None:
        m = schemas.decode(p)
        if m["event"] == "takeover":
            S.event("failover", f"{m['node']} took over {m['agent']} ({'warm' if m.get('warm') else 'cold'}, "
                                f"owner silent {m.get('silent_s')} s)", **m)

    def audit(k: str, p: bytes) -> None:
        m = schemas.decode(p)
        S.event("shield", f"shield on {m['device']}: {m['rule']} ({m['node']})")

    def intent(k: str, p: bytes) -> None:
        m = schemas.decode(p)
        S.intents[m["zone"]] = {**m, "seen": time.time()}
        if m.get("overrides"):
            S.event("override", f"user override detected in {m['zone']} by {m['node']}")

    def tele(k: str, p: bytes) -> None:
        m = schemas.decode(p)
        S.tele[m["node"]] = m

    def price(k: str, p: bytes) -> None:
        S.price = schemas.decode(p)

    z.subscribe(Topics.HEARTBEAT_ALL, hb)
    z.subscribe(Topics.MAP_DELTA, mp)
    z.subscribe(Topics.PLACEMENT, place)
    z.subscribe(Topics.AUDIT, audit)
    z.subscribe("hs/agent/*/intent", intent)
    z.subscribe(Topics.TELEMETRY, tele)
    z.subscribe(Topics.ENERGY_PRICE, price)


def _mqtt_handlers(m: MqttBus) -> None:
    def truth(k: str, p: bytes) -> None:
        S.truth = json.loads(p)
        S.power.append((S.truth["sim_min"], S.truth["p_total_w"]))

    def node_hb(k: str, p: bytes) -> None:
        try:
            msg = schemas.decode(p)
        except schemas.SchemaError:
            return
        if msg.get("kind") == "esp32-s3-virtual":
            S.nodes[msg["node"]] = {**msg, "seen": time.time()}

    def sense(k: str, p: bytes) -> None:
        S.bytes["sense"] += len(p)

    def mode(k: str, p: bytes) -> None:
        node = k.rsplit("/", 1)[-1]
        if json.loads(p)["fallback"]:
            S.event("fallback", f"{node}: no compute peer → local L-C rules")

    m.subscribe("sandbox/truth", truth)
    m.subscribe("hs/sys/heartbeat/+", node_hb)
    m.subscribe("hs/sense/+/+/event", sense)
    m.subscribe("hs/sys/node_mode/+", mode)


@app.on_event("startup")
async def startup() -> None:
    connect = [e for e in os.environ.get("ZENOH_CONNECT", "").split(",") if e]
    # keep strong references: a garbage-collected zenoh session silently drops its subscribers
    BUSES["zenoh"] = z = ZenohBus(listen=["tcp/0.0.0.0:7447"], connect=connect)
    _zenoh_handlers(z)
    BUSES["mqtt"] = m = MqttBus(os.environ.get("MQTT_HOST", "mosquitto"), client_id="dashboard")
    _mqtt_handlers(m)


def snapshot() -> dict[str, Any]:
    now = time.time()
    zones: dict[str, Any] = {}
    for zid in ("Z1", "Z2", "Z3", "Z4", "Z5"):
        z: dict[str, Any] = {}
        r = S.fmap.read(zid, "zone_summary")
        if r is not None and isinstance(r.value, tuple):
            z["map"] = {"presence": r.value[0], "temp": r.value[1], "debt": r.value[2], "next_zone_p": r.value[3],
                        "cooling": r.value[4], "light": r.value[5], "age_s": r.age_s, "conf": r.confidence,
                        "sources": r.n_sources}
        s = S.fmap.read(zid, "sense")
        if s is not None and isinstance(s.value, tuple):
            act = list(s.value[8:18])
            z["sense"] = {"temp": s.value[0], "lux": s.value[2], "presence": s.value[3], "age_s": s.age_s,
                          "act": act, "sources": s.n_sources}
        zones[zid] = z
    peers = {}
    for p, info in S.peers.items():
        t = S.tele.get(p, {})
        peers[p] = {"alive": now - info["seen"] < 3.0, "silent_s": round(now - info["seen"], 1),
                    "roles": info.get("roles", []), "load1": info.get("load1"), "policy": info.get("policy"),
                    "lat_p50": t.get("tuya_latency_ms_p50"), "lat_p99": t.get("tuya_latency_ms_p99"),
                    "failovers": t.get("stats", {}).get("failovers"), "map_cells": t.get("map_cells")}
    nodes = {n: {"alive": now - i["seen"] < 12, "events": i.get("events_sent"), "fallback": i.get("fallback")}
             for n, i in S.nodes.items()}
    return {"truth": S.truth, "zones": zones, "peers": peers, "nodes": nodes, "price": S.price,
            "events": list(S.events)[:25], "power": list(S.power)[-240:], "bytes": S.bytes,
            "intents": {z: {"node": i["node"], "actions": i["actions"], "step_ms": i.get("step_ms")}
                        for z, i in S.intents.items()}, "ts": now}


def _clean(o: Any) -> Any:
    """NaN/inf (e.g. a zone without a temperature sensor) → null, recursively."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_clean(v) for v in o]
    return o


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/state")
async def api_state() -> JSONResponse:
    return JSONResponse(_clean(snapshot()))


@app.websocket("/ws")
async def ws(sock: WebSocket) -> None:
    await sock.accept()
    try:
        while True:
            await sock.send_text(json.dumps(_clean(snapshot()), default=float))
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        return
