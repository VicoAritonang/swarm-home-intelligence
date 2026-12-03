"""Hourly ERA5 weather for Indonesian cities from the Open-Meteo archive API (docs/13 §1.3).

Writes data/weather/<city>_<year>.csv with temperature_2m, relative_humidity_2m,
shortwave_radiation (local time Asia/Jakarta). Free for non-commercial use; attribution:
"Weather data by Open-Meteo.com (ERA5, Copernicus)".
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _common import ROOT, record  # noqa: E402

from homeswarm.sim.weather import CITIES, SPLIT_WEATHER  # noqa: E402

API = ("https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date={y}-01-01"
       "&end_date={y}-12-31&hourly=temperature_2m,relative_humidity_2m,shortwave_radiation"
       "&timezone=Asia%2FJakarta")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-splits", action="store_true", default=True)
    args = ap.parse_args()
    del args
    out = ROOT / "data" / "weather"
    out.mkdir(parents=True, exist_ok=True)
    pairs = sorted({cy for v in SPLIT_WEATHER.values() for cy in v})
    for city, year in pairs:
        dest = out / f"{city}_{year}.csv"
        if dest.exists():
            continue
        lat, lon = CITIES[city]
        url = API.format(lat=lat, lon=lon, y=year)
        print("fetching", city, year)
        data = json.load(urllib.request.urlopen(url, timeout=120))
        h = data["hourly"]
        with dest.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time", "temperature_2m", "relative_humidity_2m", "shortwave_radiation"])
            for row in zip(h["time"], h["temperature_2m"], h["relative_humidity_2m"], h["shortwave_radiation"],
                           strict=True):
                w.writerow(row)
        record(f"weather/{city}_{year}", dest, source="open-meteo archive (ERA5)", license="CC-BY 4.0 (Open-Meteo)")
    lic = ROOT / "data" / "LICENSES"
    lic.mkdir(parents=True, exist_ok=True)
    (lic / "OPEN_METEO.txt").write_text("Weather data by Open-Meteo.com (ERA5 reanalysis, Copernicus C3S). "
                                        "CC BY 4.0. https://open-meteo.com/en/license\n", encoding="utf-8")


if __name__ == "__main__":
    main()
