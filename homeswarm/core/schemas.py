"""Versioned message schemas and topic names (docs/02 §4, docs/12 §3).

Messages are MessagePack maps carrying ``"v"`` (schema version). Peers reject messages
with a different major version instead of mis-parsing them (docs/07 §3).
"""

from __future__ import annotations

from typing import Any

import msgpack

SCHEMA_VERSION = 1
PREFIX = "hs"


class Topics:
    """Topic / key-expression builders. Zenoh uses ``/`` separators like MQTT."""

    @staticmethod
    def sense(zone: str, node: str) -> str:
        return f"{PREFIX}/sense/{zone}/{node}/event"

    SENSE_ALL = f"{PREFIX}/sense/+/+/event"  # MQTT wildcard
    MAP_DELTA = f"{PREFIX}/map/delta"
    MAP_SYNC_REQ = f"{PREFIX}/map/sync"

    @staticmethod
    def intent(zone: str) -> str:
        return f"{PREFIX}/agent/{zone}/intent"

    @staticmethod
    def agent_msg(zone: str) -> str:
        return f"{PREFIX}/agent/{zone}/msg"

    ENERGY_PRICE = f"{PREFIX}/energy/price"

    @staticmethod
    def act(device: str) -> str:
        return f"{PREFIX}/act/{device}/cmd"

    USER_OVERRIDE = f"{PREFIX}/user/override"

    @staticmethod
    def gossip(model: str) -> str:
        return f"{PREFIX}/learn/gossip/{model}"

    @staticmethod
    def heartbeat(node: str) -> str:
        return f"{PREFIX}/sys/heartbeat/{node}"

    HEARTBEAT_ALL = f"{PREFIX}/sys/heartbeat/*"
    PLACEMENT = f"{PREFIX}/sys/placement"
    AUDIT = f"{PREFIX}/sys/audit"
    TELEMETRY = f"{PREFIX}/sys/telemetry"


class SchemaError(ValueError):
    pass


def encode(kind: str, body: dict[str, Any]) -> bytes:
    msg = {"v": SCHEMA_VERSION, "k": kind, **body}
    out: bytes = msgpack.packb(msg, use_bin_type=True)
    return out


def decode(raw: bytes, expect_kind: str | None = None) -> dict[str, Any]:
    try:
        msg = msgpack.unpackb(raw, raw=False)
    except Exception as e:  # noqa: BLE001 - malformed payloads are a schema error
        raise SchemaError(f"undecodable payload: {e}") from e
    if not isinstance(msg, dict):
        raise SchemaError("payload is not a map")
    if msg.get("v") != SCHEMA_VERSION:
        raise SchemaError(f"schema version mismatch: got {msg.get('v')}, want {SCHEMA_VERSION}")
    if expect_kind is not None and msg.get("k") != expect_kind:
        raise SchemaError(f"unexpected kind {msg.get('k')!r}, want {expect_kind!r}")
    return msg


# Message kinds (documented field sets; enforced by producers/consumers + tests)
SEMANTIC_EVENT = "sem"  # node, zone, ts(hlc), presence_p, n_est[4], act_p[10], temp_c, rh, lux, pir, door, anomaly, model
MAP_DELTA = "map"  # node, rows: [[zone, field, source, cell_wire], ...]
HEARTBEAT = "hb"  # node, seq, cpu, ram_free_mb, soc_temp_c, capacity, roles[], sim_ts
INTENT = "intent"  # zone, agent, actions{device: cmd}
PRICE = "price"  # level, multiplier, tariff, ts
OVERRIDE = "ovr"  # zone, device, attr, value, ts
PLACEMENT = "place"  # node, view{agent: peer}, alive[]
AUDIT = "audit"  # node, zone, device, proposed, executed, rule, policy_ver
TELEMETRY = "tele"  # node, payload{}
