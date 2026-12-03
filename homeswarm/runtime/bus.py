"""Messaging abstraction: Zenoh (peer ↔ peer, ADR-004), MQTT (ESP32 → peers), in-memory (tests).

Key expressions use ``/`` separators. Wildcards: Zenoh ``*`` / ``**``; MQTT ``+`` / ``#``.
Callbacks receive ``(key: str, payload: bytes)`` and run on the transport's thread.
"""

from __future__ import annotations

import fnmatch
import json
import logging
import threading
from collections.abc import Callable
from typing import Protocol

log = logging.getLogger("bus")
Callback = Callable[[str, bytes], None]


class Bus(Protocol):
    def publish(self, key: str, payload: bytes) -> None: ...

    def subscribe(self, key: str, cb: Callback) -> None: ...

    def close(self) -> None: ...


class ZenohBus:
    """Zenoh in *peer* mode: no broker, every peer listens and connects to the others."""

    def __init__(self, listen: list[str] | None = None, connect: list[str] | None = None, mode: str = "peer",
                 multicast: bool = False):
        import zenoh

        conf = zenoh.Config()
        conf.insert_json5("mode", json.dumps(mode))
        if listen:
            conf.insert_json5("listen/endpoints", json.dumps(listen))
        if connect:
            conf.insert_json5("connect/endpoints", json.dumps(connect))
        conf.insert_json5("scouting/multicast/enabled", json.dumps(multicast))
        self.session = zenoh.open(conf)
        self._subs: list[object] = []
        self.bytes_out = 0

    def publish(self, key: str, payload: bytes) -> None:
        self.bytes_out += len(payload)
        self.session.put(key, payload)

    def subscribe(self, key: str, cb: Callback) -> None:
        def handler(sample) -> None:  # type: ignore[no-untyped-def]
            try:
                cb(str(sample.key_expr), sample.payload.to_bytes())
            except Exception:  # noqa: BLE001 - never kill the zenoh callback thread
                log.exception("handler failed for %s", sample.key_expr)

        self._subs.append(self.session.declare_subscriber(key, handler))

    def close(self) -> None:
        self.session.close()


class MqttBus:
    def __init__(self, host: str, port: int = 1883, client_id: str = ""):
        import paho.mqtt.client as mqtt

        self._subs: list[tuple[str, Callback]] = []
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self.client.reconnect_delay_set(1, 5)
        self.client.connect_async(host, port, keepalive=10)
        self.client.loop_start()
        self.bytes_out = 0

    def _on_connect(self, client, *_):  # type: ignore[no-untyped-def]
        for topic, _cb in self._subs:
            client.subscribe(topic, qos=0)

    def _on_message(self, _c, _u, msg) -> None:  # type: ignore[no-untyped-def]
        import paho.mqtt.client as mqtt

        for topic, cb in self._subs:
            if mqtt.topic_matches_sub(topic, msg.topic):
                try:
                    cb(msg.topic, msg.payload)
                except Exception:  # noqa: BLE001
                    log.exception("handler failed for %s", msg.topic)

    def publish(self, key: str, payload: bytes, qos: int = 0, retain: bool = False) -> None:
        self.bytes_out += len(payload)
        self.client.publish(key, payload, qos=qos, retain=retain)

    def subscribe(self, key: str, cb: Callback) -> None:
        self._subs.append((key, cb))
        if self.client.is_connected():
            self.client.subscribe(key, qos=0)

    def close(self) -> None:
        self.client.loop_stop()
        self.client.disconnect()


class InMemoryHub:
    """Shared fabric for :class:`InMemoryBus` instances (unit tests, single-process demos)."""

    def __init__(self) -> None:
        self.subs: list[tuple[str, Callback, InMemoryBus]] = []
        self.lock = threading.Lock()
        self.partitioned: set[str] = set()
        self.drop: Callable[[str, str], bool] | None = None


class InMemoryBus:
    def __init__(self, hub: InMemoryHub, name: str):
        self.hub, self.name = hub, name
        self.bytes_out = 0

    @staticmethod
    def _match(pattern: str, key: str) -> bool:
        pat = pattern.replace("**", "\x00").replace("#", "\x00").replace("+", "*")
        return fnmatch.fnmatchcase(key, pat.replace("\x00", "*"))

    def publish(self, key: str, payload: bytes) -> None:
        self.bytes_out += len(payload)
        if self.name in self.hub.partitioned:
            return
        with self.hub.lock:
            subs = list(self.hub.subs)
        for pat, cb, bus in subs:
            if bus.name in self.hub.partitioned:
                continue
            if self.hub.drop is not None and self.hub.drop(self.name, bus.name):
                continue
            if self._match(pat, key):
                cb(key, payload)

    def subscribe(self, key: str, cb: Callback) -> None:
        with self.hub.lock:
            self.hub.subs.append((key, cb, self))

    def close(self) -> None:
        with self.hub.lock:
            self.hub.subs = [s for s in self.hub.subs if s[2] is not self]
