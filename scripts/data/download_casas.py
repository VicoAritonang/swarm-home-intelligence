"""Download CASAS free-living (Aruba, Cairo, Milan, Tulum) from Zenodo and verify checksums.

License: CC-BY-4.0 (Zenodo record 17180309) — copied to data/LICENSES/CASAS.txt.
"""

from __future__ import annotations

import json
import sys
import urllib.request
import zipfile

from _common import RAW, ROOT, download, md5, record

RECORD = "17180309"


def main() -> None:
    meta = json.load(urllib.request.urlopen(f"https://zenodo.org/api/records/{RECORD}", timeout=60))
    lic = meta["metadata"].get("license", {}).get("id", "unknown")
    out_dir = RAW / "casas"
    for f in meta["files"]:
        dest = out_dir / f["key"]
        print(f"downloading {f['key']} ({f['size'] / 1e6:.1f} MB)")
        download(f["links"]["self"], dest, expected_size=f["size"])
        algo, _, expect = f.get("checksum", "md5:").partition(":")
        if algo == "md5" and expect and md5(dest) != expect:
            sys.exit(f"checksum mismatch for {dest}")
        record(f"casas/{f['key']}", dest, source=f"zenodo:{RECORD}", license=lic, md5_ok=True)
        if dest.suffix == ".zip":
            with zipfile.ZipFile(dest) as z:
                z.extractall(out_dir)
    lic_dir = ROOT / "data" / "LICENSES"
    lic_dir.mkdir(parents=True, exist_ok=True)
    (lic_dir / "CASAS.txt").write_text(
        f"CASAS Smart Home dataset — {meta['metadata']['title']}\n"
        f"Source: https://zenodo.org/records/{RECORD}\nLicense: {lic}\n"
        "Cite: D. Cook et al., CASAS: A Smart Home in a Box, IEEE Computer 2013.\n", encoding="utf-8")
    print("done:", sorted(p.name for p in out_dir.rglob("*") if p.is_dir())[:20])


if __name__ == "__main__":
    main()
