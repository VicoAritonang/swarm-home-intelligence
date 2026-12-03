"""Download helpers: streamed download + checksum + manifest (docs/08 §6, docs/13 §2)."""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "data" / "manifest.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, retries: int = 5, expected_size: int | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and (expected_size is None or dest.stat().st_size == expected_size):
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "homeswarm-data/0.1"})
            with urllib.request.urlopen(req, timeout=120) as r, tmp.open("wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            if expected_size is not None and tmp.stat().st_size != expected_size:
                raise OSError(f"truncated: {tmp.stat().st_size} != {expected_size} bytes")
            tmp.replace(dest)
            return dest
        except OSError as e:
            print(f"  retry {attempt + 1}/{retries}: {e}")
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"failed to download {url}")


def record(name: str, path: Path, **meta: object) -> None:
    man = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    man[name] = {"file": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256(path),
                 "bytes": path.stat().st_size, "downloaded": time.strftime("%Y-%m-%d"), **meta}
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(man, indent=2))
