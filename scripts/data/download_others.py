"""Datasets that are large or behind a license click-through (docs/13 §1).

These are *not* fetched automatically; this script prints exact instructions and verifies
files once you placed them under data/raw/<name>/ (checksums go to data/manifest.json).
"""

from __future__ import annotations

from _common import RAW, record

DATASETS = {
    "aras": ("ARAS (Boğaziçi University) — 2 houses, multi-resident",
             "Request/download from the ARAS project page (search 'ARAS human activity dataset'); unzip into "
             "data/raw/aras/"),
    "ukdale": ("UK-DALE (CC-BY 4.0), ~6 GB for the 1/6 Hz HDF5",
               "https://data.ukedc.rl.ac.uk/browse/edc/efficiency/residential/EnergyConsumption/Domestic/UK-DALE-2017"
               " → place ukdale.h5 in data/raw/ukdale/"),
    "refit": ("REFIT cleaned (CC-BY 4.0)", "https://doi.org/10.15129/9ab14b0e-19ac-4279-938f-27f643078cec"
              " → data/raw/refit/"),
    "ecobee_dyd": ("ecobee Donate Your Data subset (OSTI 1854924)",
                   "https://www.osti.gov/biblio/1854924 → data/raw/ecobee_dyd/"),
    "esc50": ("ESC-50 (CC BY-NC 3.0)", "https://github.com/karolpiczak/ESC-50 → data/raw/esc50/"),
}


def main() -> None:
    for name, (desc, how) in DATASETS.items():
        d = RAW / name
        files = [p for p in d.rglob("*") if p.is_file()] if d.exists() else []
        if files:
            for p in files:
                record(f"{name}/{p.relative_to(d).as_posix()}", p, note=desc)
            print(f"[ok] {name}: {len(files)} files recorded")
        else:
            print(f"[todo] {name}: {desc}\n       {how}")


if __name__ == "__main__":
    main()
