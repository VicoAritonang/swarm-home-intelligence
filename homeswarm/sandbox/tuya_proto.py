"""Tuya LAN protocol v3.3 framing (device side), compatible with the ``tinytuya`` client.

Frame: ``000055AA | seq | cmd | len | [retcode] payload | crc32 | 0000AA55`` (big endian).
v3.3 payloads are AES-128-ECB (PKCS7) with the device ``local_key``; CONTROL/STATUS payloads
carry a ``b"3.3" + 12 x 00`` header in front of the ciphertext, queries/heartbeats do not.
Protocols 3.4/3.5 (session-key negotiation, HMAC/GCM) are not emulated.
"""

from __future__ import annotations

import binascii
import hashlib
import json
import struct
from dataclasses import dataclass

from cryptography.hazmat.primitives import padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

PREFIX = 0x000055AA
SUFFIX = 0x0000AA55
HEADER_33 = b"3.3" + b"\x00" * 12

CONTROL = 0x07
STATUS = 0x08
HEART_BEAT = 0x09
DP_QUERY = 0x0A
CONTROL_NEW = 0x0D
DP_QUERY_NEW = 0x10
UPDATEDPS = 0x12
UDP_NEW = 0x13

UDP_KEY = hashlib.md5(b"yGAdlopoPVldABfn").digest()


def aes_encrypt(key: bytes, raw: bytes) -> bytes:
    padder = padding.PKCS7(128).padder()
    data = padder.update(raw) + padder.finalize()
    enc = Cipher(algorithms.AES(key), modes.ECB()).encryptor()  # noqa: S305 - protocol mandated
    return enc.update(data) + enc.finalize()


def aes_decrypt(key: bytes, data: bytes) -> bytes:
    dec = Cipher(algorithms.AES(key), modes.ECB()).decryptor()  # noqa: S305
    raw = dec.update(data) + dec.finalize()
    unpadder = padding.PKCS7(128).unpadder()
    return unpadder.update(raw) + unpadder.finalize()


@dataclass
class Frame:
    seq: int
    cmd: int
    payload: bytes
    retcode: int | None = None


def pack(frame: Frame) -> bytes:
    body = (struct.pack(">I", frame.retcode) if frame.retcode is not None else b"") + frame.payload
    header = struct.pack(">4I", PREFIX, frame.seq, frame.cmd, len(body) + 8)
    data = header + body
    crc = binascii.crc32(data) & 0xFFFFFFFF
    return data + struct.pack(">2I", crc, SUFFIX)


def unpack_stream(buf: bytearray) -> list[Frame]:
    """Consume complete frames from ``buf`` (client → device frames have no retcode)."""
    out = []
    while len(buf) >= 24:
        start = buf.find(struct.pack(">I", PREFIX))
        if start < 0:
            buf.clear()
            break
        if start > 0:
            del buf[:start]
        if len(buf) < 16:
            break
        _p, seq, cmd, length = struct.unpack(">4I", buf[:16])
        total = 16 + length
        if len(buf) < total:
            break
        raw = bytes(buf[:total])
        del buf[:total]
        crc, suffix = struct.unpack(">2I", raw[-8:])
        if suffix != SUFFIX or crc != (binascii.crc32(raw[:-8]) & 0xFFFFFFFF):
            continue
        out.append(Frame(seq, cmd, raw[16:-8]))
    return out


def decode_client_payload(key: bytes, payload: bytes) -> dict:
    if payload.startswith(b"3.3"):
        payload = payload[15:]
    if not payload:
        return {}
    return json.loads(aes_decrypt(key, payload).decode())


def encode_device_payload(key: bytes, obj: dict, with_header: bool) -> bytes:
    enc = aes_encrypt(key, json.dumps(obj, separators=(",", ":")).encode())
    return (HEADER_33 + enc) if with_header else enc


def discovery_packet(dev_id: str, ip: str, product_key: str = "sandbox", seq: int = 0) -> bytes:
    msg = {"ip": ip, "gwId": dev_id, "active": 2, "ability": 0, "mode": 0, "encrypt": True,
           "productKey": product_key, "version": "3.3"}
    payload = aes_encrypt(UDP_KEY, json.dumps(msg).encode())
    return pack(Frame(seq, UDP_NEW, payload, retcode=0))
