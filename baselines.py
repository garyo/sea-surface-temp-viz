# SPDX-License-Identifier: MIT
"""Alternative anomaly baselines, expressed as additive offsets.

Every anomaly the pipeline publishes is relative to 1971–2000 (OISST's own
climatology, or our ERA5 daily climatology for ERA5 and GFS). Moving to another
baseline B doesn't need the data reprocessed, because the difference is
additive and the same every year:

    anomaly_vs_B(cell, t) = anomaly_vs_1971–2000(cell, t) + Δ_B(cell, day of year)
    Δ_B = climatology over 1971–2000 − climatology over B

Δ_B exists in two forms, one per consumer (doc/baselines.md has the method):

- **Regional daily tables** for the time-series graphs, in ``offsets.json``:
  366 values per region, one per leap-aligned day of year (0 = 1 January,
  59 = 29 February, 365 = 31 December). The 1991–2020 table is exact: the
  difference of the region's two daily climatologies, so the re-baselined
  series equals the region's temperature minus its 1991–2020 daily
  climatology. Pre-industrial adds the reconstructions' 1850–1900 → 1991–2020
  step, a smooth seasonal curve, to that table.
- **Per-cell seasonal fields** for the globe, ``fields/delta-{field}-{baseline}.nc``
  (by ``scripts/build_baseline_deltas.py``): 12 monthly values per 0.25° cell,
  reduced to a mean plus two annual harmonics, so the globe's shader carries
  five coefficients per cell and evaluates

      Δ(τ) = a0 + a1·cos 2πτ + b1·sin 2πτ + a2·cos 4πτ + b2·sin 4πτ

  at τ = (day of year + ½)/366. Month m's mean sits at τ = (m − ½)/12.

A regional mean of a sum is the sum of regional means only over the *same*
cells, so each source's offsets are averaged over that source's own valid cells
(OISST's land mask, ERA5's SST land mask, or everywhere for air temperature).
"""

from __future__ import annotations

import datetime
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import regions

BASELINE_DIR = Path(__file__).parent / "baselines"
FIELD_DIR = BASELINE_DIR / "fields"
OFFSETS_PATH = BASELINE_DIR / "offsets.json"

REFERENCE_YEARS = (1971, 2000)


@dataclass(frozen=True)
class Baseline:
    id: str
    label: str
    years: tuple[int, int]


BASELINES: dict[str, Baseline] = {
    b.id: b
    for b in (
        Baseline("1991-2020", "1991–2020", (1991, 2020)),
        Baseline("preindustrial", "pre-industrial (1850–1900)", (1850, 1900)),
    )
}

# Which physical variable's Δ applies to each published anomaly dataset. GFS
# daily max/min anomalies reuse the daily-mean Δ: no reconstruction resolves
# the diurnal range back to 1850, and its change is small next to the mean's.
ANOMALY_VARIABLE: dict[tuple[str, str], str] = {
    ("oisst", "anom"): "sst",
    ("era5", "sst_anom"): "sst",
    ("era5", "t2m_anom"): "t2m",
    ("gfs", "t2m_mean_anom"): "t2m",
    ("gfs", "t2m_max_anom"): "t2m",
    ("gfs", "t2m_min_anom"): "t2m",
}

# OISST publishes daily climatologies for both 1971–2000 (what its anomalies
# use) and 1991–2020, so its 1991–2020 Δ comes from those rather than ERA5 —
# matching how others (e.g. Climate Reanalyzer) show OISST vs 1991–2020 — and
# its pre-industrial Δ builds on that one (see build_baseline_deltas.py).
FIELD_OVERRIDES: dict[tuple[str, str], str] = {
    ("1991-2020", "oisst"): "oisst",
    ("preindustrial", "oisst"): "oisst",
}


def delta_field(baseline_id: str, source: str, dataset: str) -> str:
    """Which Δ field (``sst``, ``t2m``, or a source-specific one) applies."""
    return FIELD_OVERRIDES.get(
        (baseline_id, source), ANOMALY_VARIABLE[(source, dataset)]
    )


# Valid-cell mask each source's regional means are taken over, matching what
# regions.aggregate() sees in the daily data. None = every cell.
SOURCE_MASK: dict[tuple[str, str], str | None] = {
    ("oisst", "sst"): "valid-oisst-sst.npy",
    ("era5", "sst"): "valid-era5-sst.npy",
    ("era5", "t2m"): None,
    ("gfs", "t2m"): None,
}

OffsetTable = dict[str, dict[str, dict[str, dict[str, list[float]]]]]
"""baseline → source → dataset → region → 366 daily offsets (°C), indexed by
leap-aligned day of year."""

SEASONAL_HARMONICS = 2

# The leap-aligned day-of-year axis, and where 29 February sits on it.
DAYS = 366
FEB_29 = 59

# Daily climatologies keep the annual cycle's first eight harmonics: the mean of
# each calendar day over the 30 years, truncated in Fourier space. This is
# Copernicus's method for its ERA5 1991–2020 daily climatology (it reproduces
# their published one to 0.0003 °C). The eighth harmonic has a period of about
# 46 days, short enough to keep sharp seasonal features such as polar winter's
# flat floor, while what it drops is mostly the weather left in 30 samples.
DAILY_CLIMATOLOGY_HARMONICS = 8


def seasonal_basis(tau: np.ndarray) -> np.ndarray:
    """(len(tau), 5) design matrix: 1, cos 2πτ, sin 2πτ, cos 4πτ, sin 4πτ."""
    cols = [np.ones_like(tau)]
    for j in range(1, SEASONAL_HARMONICS + 1):
        cols += [np.cos(2 * np.pi * j * tau), np.sin(2 * np.pi * j * tau)]
    return np.stack(cols, axis=1)


MONTH_TAU = (np.arange(12) + 0.5) / 12
DAY_TAU = (np.arange(DAYS) + 0.5) / DAYS


def seasonal_coefficients(monthly: np.ndarray) -> np.ndarray:
    """Least-squares [a0, a1, b1, a2, b2] (leading axis) for 12 monthly values.

    Δ fields are already reduced to these harmonics, so the fit is exact.
    """
    coefficients, *_ = np.linalg.lstsq(
        seasonal_basis(MONTH_TAU), monthly.reshape(12, -1), rcond=None
    )
    return coefficients.reshape(-1, *monthly.shape[1:])


def seasonal_daily(coefficients: np.ndarray) -> np.ndarray:
    """[a0, a1, b1, a2, b2] evaluated on every day of the leap-aligned year."""
    return seasonal_basis(DAY_TAU) @ np.asarray(coefficients)


def daily_seasonal_fit(table: list[float]) -> list[float]:
    """Least-squares [a0, a1, b1, a2, b2] for a 366-day table."""
    coefficients, *_ = np.linalg.lstsq(
        seasonal_basis(DAY_TAU), np.asarray(table), rcond=None
    )
    return [round(float(c), 4) for c in coefficients]


def day_of_year(date: datetime.date) -> int:
    """Leap-aligned day of year: 0 = 1 January, 59 = 29 February, 365 = 31 December."""
    return (datetime.date(2000, date.month, date.day) - datetime.date(2000, 1, 1)).days


def daily_climatology(
    values: dict[datetime.date, float], years: tuple[int, int]
) -> np.ndarray:
    """A daily climatology over ``years`` on the 366-day leap-aligned axis.

    Each calendar day's mean over the years, then that 365-day cycle (29
    February left out) truncated to its first DAILY_CLIMATOLOGY_HARMONICS
    harmonics, then 29 February set to the mean of its neighbours. Every day of
    the period must be present.
    """
    y0, y1 = years
    sums, counts = np.zeros(DAYS), np.zeros(DAYS, dtype=int)
    day = datetime.date(y0, 1, 1)
    while day.year <= y1:
        if day not in values:
            raise KeyError(f"no value for {day}; need every day of {y0}–{y1}")
        sums[day_of_year(day)] += values[day]
        counts[day_of_year(day)] += 1
        day += datetime.timedelta(days=1)
    cycle = np.delete(sums / np.maximum(counts, 1), FEB_29)
    spectrum = np.fft.rfft(cycle)
    spectrum[DAILY_CLIMATOLOGY_HARMONICS + 1 :] = 0
    smooth = np.fft.irfft(spectrum, n=DAYS - 1)
    return np.insert(smooth, FEB_29, (smooth[FEB_29 - 1] + smooth[FEB_29]) / 2)


def delta_path(baseline_id: str, field: str) -> Path:
    return FIELD_DIR / f"delta-{field}-{baseline_id}.nc"


def load_delta(baseline_id: str, field: str) -> np.ndarray:
    """Return Δ as a (12, 720, 1440) float32 array in °C."""
    import xarray as xr

    path = delta_path(baseline_id, field)
    if not path.exists():
        raise FileNotFoundError(
            f"No Δ field at {path}. Run scripts/build_baseline_deltas.py "
            f"--baseline {baseline_id}."
        )
    with xr.open_dataset(path) as ds:
        return np.asarray(ds["delta"].values, dtype=np.float32)


def load_valid_mask(source: str, variable: str) -> np.ndarray | None:
    name = SOURCE_MASK[(source, variable)]
    if name is None:
        return None
    path = FIELD_DIR / name
    if not path.exists():
        raise FileNotFoundError(
            f"No valid-cell mask at {path}. Run scripts/build_baseline_deltas.py."
        )
    return np.load(path)


def region_cells(
    variable: str, valid: np.ndarray | None, lat_2d: np.ndarray, lon_2d: np.ndarray
) -> dict[str, np.ndarray]:
    """Each region's cells on the grid, restricted to the source's valid cells."""
    out = {}
    for rid in regions.region_ids_for(variable):
        cells = regions.contains(rid, lat_2d, lon_2d)
        out[rid] = cells if valid is None else cells & valid
    return out


def regional_seasonal(
    delta: np.ndarray, cells: dict[str, np.ndarray], lat_2d: np.ndarray
) -> dict[str, np.ndarray]:
    """Seasonal coefficients of each region's cos-lat-weighted mean Δ."""
    weights = np.cos(np.radians(lat_2d))
    return {
        rid: seasonal_coefficients(
            np.array([np.average(month[c], weights=weights[c]) for month in delta])
        )
        for rid, c in cells.items()
    }


def load_offsets(path: Path = OFFSETS_PATH) -> OffsetTable:
    if not path.exists():
        return {}
    with path.open() as f:
        return json.load(f)


def offsets_for(
    table: OffsetTable, source: str, dataset: str, region: str
) -> dict[str, list[float]]:
    """``{baseline: 366 daily offsets}`` for one series; empty if none apply."""
    return {
        baseline: by_source[source][dataset][region]
        for baseline, by_source in table.items()
        if region in by_source.get(source, {}).get(dataset, {})
    }
