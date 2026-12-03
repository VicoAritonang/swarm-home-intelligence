"""Weather for the simulator (docs/04 §3, docs/13 §1.3).

Sources, in order of preference:
1. Open-Meteo historical (ERA5) CSVs downloaded by ``scripts/data/download_weather.py``
   into ``data/weather/<city>_<year>.csv`` (hourly T, RH, shortwave radiation).
2. A synthetic tropical generator (diurnal cycle + day-to-day cloudiness) used when no file
   is available, e.g. in CI.

Splits use different (city, year) pairs: train ≠ test (docs/15 §9).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "weather"

CITIES: dict[str, tuple[float, float]] = {
    "jakarta": (-6.2, 106.85),
    "surabaya": (-7.25, 112.75),
    "denpasar": (-8.65, 115.22),
    "bandung": (-6.9, 107.6),  # cooler highland city → used for test_ood
}

SPLIT_WEATHER: dict[str, list[tuple[str, int]]] = {
    "train": [("jakarta", 2021), ("jakarta", 2022), ("surabaya", 2021), ("surabaya", 2022)],
    "val": [("denpasar", 2022)],
    "test_iid": [("jakarta", 2023), ("surabaya", 2023), ("denpasar", 2023)],
    "test_ood": [("bandung", 2023)],
}


@dataclass
class WeatherYear:
    city: str
    year: int
    lat: float
    lon: float
    hourly: np.ndarray  # [8760+, 3] T_out, GHI, RH
    synthetic: bool


def _clear_sky_ghi(doy: np.ndarray, hour: np.ndarray, lat: float, lon: float) -> np.ndarray:
    decl = math.radians(23.45) * np.sin(2 * np.pi * (284 + doy) / 365.0)
    solar_hour = hour + (lon - 105.0) / 15.0
    omega = np.radians(15.0 * (solar_hour - 12.0))
    phi = math.radians(lat)
    cosz = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(omega)
    return np.where(cosz > 0, 1098.0 * cosz * np.exp(-0.057 / np.maximum(cosz, 1e-3)), 0.0)


def synthetic_year(city: str, year: int, seed: int = 0) -> WeatherYear:
    lat, lon = CITIES.get(city, CITIES["jakarta"])
    rng = np.random.default_rng(hash((city, year, seed)) % (2**32))
    n_days = 366
    hours = np.arange(n_days * 24)
    doy = hours // 24 + 1
    hod = (hours % 24).astype(float) + 0.5
    base = 27.3 if city != "bandung" else 22.5
    amp = 3.6 if city != "bandung" else 4.5
    # rainy season Nov–Mar: cooler, cloudier
    season = np.cos(2 * np.pi * (doy - 15) / 365.0)  # +1 in January
    day_off = rng.normal(0.0, 0.7, n_days)
    cloud = np.clip(rng.beta(2.0, 3.0, n_days) + 0.25 * np.maximum(season[::24][:n_days], 0), 0, 1)
    t = (
        base
        - 0.4 * season
        + day_off[doy - 1]
        + amp * np.sin(2 * np.pi * (hod - 9.0) / 24.0) * (1.0 - 0.4 * cloud[doy - 1])
    )
    ghi = _clear_sky_ghi(doy.astype(float), hod, lat, lon) * (1.0 - 0.72 * cloud[doy - 1] ** 2)
    ghi *= np.clip(1.0 + rng.normal(0, 0.12, len(hours)), 0.3, 1.3)
    rh = np.clip(78 + 12 * season * 0.3 - 2.6 * (t - base) + rng.normal(0, 3, len(hours)), 40, 100)
    return WeatherYear(city, year, lat, lon, np.stack([t, ghi, rh], -1).astype(np.float32), True)


def load_year(city: str, year: int) -> WeatherYear:
    f = DATA_DIR / f"{city}_{year}.csv"
    if not f.exists():
        return synthetic_year(city, year)
    import csv

    rows = []
    with f.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                rows.append(
                    [
                        float(r["temperature_2m"]),
                        float(r["shortwave_radiation"]),
                        float(r["relative_humidity_2m"]),
                    ]
                )
            except (ValueError, KeyError):
                rows.append(rows[-1] if rows else [27.0, 0.0, 80.0])
    lat, lon = CITIES[city]
    return WeatherYear(city, year, lat, lon, np.asarray(rows, dtype=np.float32), False)


_CACHE: dict[tuple[str, int], WeatherYear] = {}


def sample_window(
    split: str, rng: np.random.Generator, days: int, t_offset_c: float = 0.0
) -> tuple[np.ndarray, float, float, int, str]:
    """Pick a (city, year) for the split and a random window of ``days + 2`` days.

    Returns (hourly[H,3], lat, lon, day_of_year0, label)."""
    city, year = SPLIT_WEATHER[split][rng.integers(len(SPLIT_WEATHER[split]))]
    key = (city, year)
    if key not in _CACHE:
        _CACHE[key] = load_year(city, year)
    wy = _CACHE[key]
    n_h = (days + 2) * 24
    start_day = int(rng.integers(0, max(1, len(wy.hourly) // 24 - days - 3)))
    win = wy.hourly[start_day * 24 : start_day * 24 + n_h].copy()
    win[:, 0] += t_offset_c
    return win, wy.lat, wy.lon, start_day + 1, f"{city}-{year}{'-syn' if wy.synthetic else ''}"
