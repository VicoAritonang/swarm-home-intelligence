"""Local model registry with ed25519 signatures (docs/02 §7).

Layout::

    <root>/<model_id>/<version>/artifact.npz
    <root>/<model_id>/<version>/manifest.json   # sha256, metrics, sim version, signer
    <root>/<model_id>/<version>/manifest.sig    # ed25519(manifest.json bytes)

Peers only load artifacts whose manifest is signed by a trusted key and whose sha256 matches.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey


class RegistryError(RuntimeError):
    pass


def generate_keypair(priv_path: Path, pub_path: Path) -> None:
    key = Ed25519PrivateKey.generate()
    priv_path.parent.mkdir(parents=True, exist_ok=True)
    priv_path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                            serialization.NoEncryption()))
    pub_path.write_bytes(key.public_key().public_bytes(serialization.Encoding.PEM,
                                                       serialization.PublicFormat.SubjectPublicKeyInfo))


def load_private(path: Path) -> Ed25519PrivateKey:
    k = serialization.load_pem_private_key(path.read_bytes(), password=None)
    assert isinstance(k, Ed25519PrivateKey)
    return k


def load_public(path: Path) -> Ed25519PublicKey:
    k = serialization.load_pem_public_key(path.read_bytes())
    assert isinstance(k, Ed25519PublicKey)
    return k


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Registry:
    def __init__(self, root: str | Path, trusted: dict[str, Ed25519PublicKey] | None = None):
        self.root = Path(root)
        self.trusted = trusted or {}

    def publish(self, model_id: str, version: str, artifact: Path, signer: str, key: Ed25519PrivateKey,
                metrics: dict[str, Any] | None = None, extra: dict[str, Any] | None = None) -> Path:
        d = self.root / model_id / version
        d.mkdir(parents=True, exist_ok=True)
        dst = d / "artifact.npz"
        shutil.copyfile(artifact, dst)
        manifest = {"model_id": model_id, "version": version, "sha256": _sha256(dst), "signer": signer,
                    "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "metrics": metrics or {}, **(extra or {})}
        raw = json.dumps(manifest, indent=1, sort_keys=True).encode()
        (d / "manifest.json").write_bytes(raw)
        (d / "manifest.sig").write_bytes(key.sign(raw))
        return d

    def verify(self, d: Path) -> dict[str, Any]:
        raw = (d / "manifest.json").read_bytes()
        sig = (d / "manifest.sig").read_bytes()
        manifest = json.loads(raw)
        pub = self.trusted.get(manifest.get("signer", ""))
        if pub is None:
            raise RegistryError(f"untrusted signer {manifest.get('signer')!r}")
        try:
            pub.verify(sig, raw)
        except InvalidSignature as e:
            raise RegistryError("bad signature") from e
        if _sha256(d / "artifact.npz") != manifest["sha256"]:
            raise RegistryError("artifact hash mismatch")
        return manifest

    def latest(self, model_id: str) -> tuple[Path, dict[str, Any]]:
        base = self.root / model_id
        versions = sorted((p for p in base.iterdir() if p.is_dir()), key=lambda p: p.name) if base.exists() else []
        for d in reversed(versions):
            try:
                return d / "artifact.npz", self.verify(d)
            except (RegistryError, FileNotFoundError, json.JSONDecodeError):
                continue
        raise RegistryError(f"no valid signed version of {model_id}")
