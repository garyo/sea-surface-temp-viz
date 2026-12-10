#!/usr/bin/env -S uv run --script
# SPDX-License-Identifier: MIT
"""Build the Δ fields and regional offsets for alternative anomaly baselines.

See ``baselines.py`` for what Δ means and how it's applied, and
``doc/baselines.md`` for the full method. This script writes:

    baselines/fields/delta-{field}-{baseline}.nc   (month=12, 720×1440, °C)
    baselines/fields/valid-{oisst,era5}-sst.npy    (valid-cell masks)
    baselines/offsets.json                         (committed; regional daily tables)
    {publish dir}/baselines/delta-*.webp, manifest.json   (the globe's copy)

``fields/`` is gitignored (the Δ grids are also uploaded to S3 for the globe);
``offsets.json`` is committed, so the nightly export needs neither. Downloads
are cached under ``baselines/raw/`` (~7 GB in all), so re-runs are fast; delete
a file there to fetch its newest release.

**Δ fields (the globe).** 1991–2020: ERA5 and GFS anomalies are measured against
ERA5, so their Δ comes from ERA5 monthly means (CDS ``reanalysis-era5-single-
levels-monthly-means``, a decade per request); OISST's comes from NOAA PSL's
daily OISST climatologies for 1971–2000 (the one its anomalies use) and
1991–2020. Pre-industrial: each source's 1991–2020 Δ plus the 1850–1900 →
1991–2020 step from long-record gridded reconstructions (see
PREINDUSTRIAL_ANCHOR for why 1991–2020), averaged across datasets because their
spread is the dominant uncertainty:

- 2 m air temperature: Berkeley Earth (air temperature over sea ice), HadCRUT5
  analysis, and NOAAGlobalTemp — the trio Copernicus averages for its global
  pre-industrial offset.
- SST: ERSSTv6 and COBE-SST2, both infilled back to 1850. HadSST4 (not
  infilled) is printed as a cross-check but not averaged in.

Per dataset and calendar month, a cell's period mean counts only if at least
70% of the period's years have data there. On a common 1° grid, a cell a
dataset observed in 1991–2020 but not 1850–1900 is taken to have been at the
dataset's global-mean anomaly then, and the dataset's global-mean step is held
to the one its producers publish (see fill_unobserved). The datasets are
averaged, any cell still empty takes its 5° latitude band's mean,
and the field is smoothed with a ~500 km Gaussian. All fields are reduced to a
mean plus two annual harmonics across the 12 months and written on the OISST
grid.

**Regional daily tables (the graphs).** For each region and series, the
1991–2020 offset is the region's 1971–2000 daily climatology (read back from
the cache as absolute minus anomaly) minus its 1991–2020 daily climatology
(``baselines.daily_climatology`` of the cached absolute values).
OISST's comes from NOAA's two daily climatologies. The pre-industrial table is
the 1991–2020 table plus the region mean of the reconstructions' step.

Usage:
    uv run scripts/build_baseline_deltas.py                # everything
    uv run scripts/build_baseline_deltas.py --baseline preindustrial  # after 1991-2020
    uv run scripts/build_baseline_deltas.py --offsets-only
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import shutil
import sys
import tempfile
import urllib.request
import warnings
import zipfile
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import baselines
import cache_io
import regions
from sources.era5 import _OISST_LATS, _OISST_LONS, _resample_to_oisst_grid
from textures import Rg16, save_lossless_webp

if TYPE_CHECKING:
    import xarray as xr

RAW_DIR = baselines.BASELINE_DIR / "raw"

# CDS variable name → the short name it comes back as in the NetCDF.
ERA5_VARIABLES = {"sst": "sea_surface_temperature", "t2m": "2m_temperature"}
KELVIN = 273.15
DECADE = 10

PSL = "https://downloads.psl.noaa.gov/Datasets"
OISST_LTM_URL = PSL + "/noaa.oisst.v2.highres/sst.day.mean.ltm.{y0}-{y1}.nc"

# One final (non-preliminary) OISST day, read only for its land mask, which is
# fixed across the record.
OISST_DAY_URL = (
    "https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation"
    "/v2.1/access/avhrr/202401/oisst-avhrr-v02r01.20240101.nc"
)

# Fraction of a period's years that must have data for a cell's monthly mean.
MIN_COVERAGE = 0.7
# Intermediate grid the reconstructions are combined on, and the latitude
# bands used to fill cells none of them cover.
COMBINE_RES = 1.0
FILL_BAND_DEG = 5.0
SMOOTHING_KM = 500.0
KM_PER_DEG = 111.2
SEASONAL_HARMONICS = 2


MonthlySeries = tuple[np.ndarray, np.ndarray, np.ndarray]
"""(year, month, value) arrays of a monthly time series."""


def parse_hadcrut_csv(path: Path) -> MonthlySeries:
    """HadCRUT5 summary series: ``YYYY-MM,anomaly,lower,upper`` after a header."""
    rows = np.genfromtxt(path, delimiter=",", skip_header=1, dtype=str)
    return (
        np.array([int(t[:4]) for t in rows[:, 0]]),
        np.array([int(t[5:7]) for t in rows[:, 0]]),
        rows[:, 1].astype(float),
    )


def parse_noaa_aravg(path: Path) -> MonthlySeries:
    """NOAAGlobalTemp ``aravg.mon``: year, month, anomaly, then error terms."""
    rows = np.loadtxt(path)
    return rows[:, 0].astype(int), rows[:, 1].astype(int), rows[:, 2]


def parse_berkeley_complete(path: Path) -> MonthlySeries:
    """Berkeley Earth ``Land_and_Ocean_complete.txt``, first table only.

    The file holds two versions one after the other; the first infers
    temperature over sea ice from land air temperature, matching the gridded
    ``Land_and_Ocean_*`` files (the second, from water temperature, matches the
    ``Alternate`` grids).
    """
    rows: list[list[float]] = []
    tables = 0
    for line in path.read_text().splitlines():
        if "Sea Ice Temperature Inferred from" in line:
            tables += 1
            if tables > 1:
                break
        elif tables and line.strip() and not line.startswith("%"):
            rows.append([float(x) for x in line.split()[:3]])
    data = np.array(rows)
    return data[:, 0].astype(int), data[:, 1].astype(int), data[:, 2]


@dataclass(frozen=True)
class GlobalSeries:
    """A dataset's own published global-mean monthly series."""

    url: str  # a trailing "/" means: the newest file matching `pattern` there
    parse: Callable[[Path], MonthlySeries]
    pattern: str | None = None


@dataclass(frozen=True)
class Reconstruction:
    name: str
    url: str  # a trailing "/" means: the newest .nc in that directory listing
    var: str
    field: str  # which Δ field it feeds: "sst" or "t2m"
    averaged: bool = True  # False = printed as a cross-check only
    # The global series the dataset's producers publish from the same release
    # as its grid. Where present, the dataset's global-mean step is held to
    # this series (see fill_unobserved).
    published: GlobalSeries | None = None
    # For absolute temperatures, the period anomalies are measured from when
    # filling unobserved cells; None for data that are already anomalies from
    # the producer's own reference period.
    reference: tuple[int, int] | None = None


BERKELEY = "https://storage.googleapis.com/berkeley-earth-temperature/Global/"
HADCRUT = "https://www.metoffice.gov.uk/hadobs/hadcrut5/data/HadCRUT.5.2.0.0/analysis/"
NOAAGLOBALTEMP = (
    "https://www.ncei.noaa.gov/data/noaa-global-surface-temperature/v6.1/access/"
)

# HadSST4's reference period, well observed by every SST reconstruction.
SST_REFERENCE = (1961, 1990)

RECONSTRUCTIONS = (
    Reconstruction(
        "ERSSTv6",
        f"{PSL}/noaa.ersst.v6/sst.mnmean.nc",
        "sst",
        "sst",
        reference=SST_REFERENCE,
    ),
    Reconstruction(
        "COBE-SST2",
        f"{PSL}/COBE2/sst.mon.mean.nc",
        "sst",
        "sst",
        reference=SST_REFERENCE,
    ),
    Reconstruction(
        "HadSST4",
        "https://www.metoffice.gov.uk/hadobs/hadsst4/data/data/HadSST.4.2.0.0_median.nc",
        "tos",
        "sst",
        averaged=False,
    ),
    # Berkeley's native equal-area grid, not its 1° LatLong1 resampling, whose
    # polar means fall short of the native grid's (Arctic 1991–2020 anomaly
    # +1.36 against +1.48 °C).
    Reconstruction(
        "Berkeley Earth",
        BERKELEY + "Gridded/Land_and_Ocean_EqualArea.nc",
        "temperature",
        "t2m",
        published=GlobalSeries(
            BERKELEY + "Land_and_Ocean_complete.txt", parse_berkeley_complete
        ),
    ),
    Reconstruction(
        "HadCRUT5",
        HADCRUT + "HadCRUT.5.2.0.0.analysis.anomalies.ensemble_mean.nc",
        "tas_mean",
        "t2m",
        published=GlobalSeries(
            HADCRUT + "diagnostics/"
            "HadCRUT.5.2.0.0.analysis.summary_series.global.monthly.csv",
            parse_hadcrut_csv,
        ),
    ),
    Reconstruction(
        "NOAAGlobalTemp",
        NOAAGLOBALTEMP + "gridded/",
        "anom",
        "t2m",
        published=GlobalSeries(
            NOAAGLOBALTEMP + "timeseries/",
            parse_noaa_aravg,
            r"aravg\.mon\.land_ocean\.90S\.90N\.v[\d.]+\.\d{6}\.asc",
        ),
    ),
)
# Copernicus's daily whole-globe ERA5 2 m temperature and its anomaly against
# 1991–2020 (Climate Pulse): the same data averaged the same way as our world
# region, so the build holds our values to it (check_against_copernicus).
C3S_GLOBAL_T2M_URL = (
    "https://sites.ecmwf.int/data/climatepulse/data/series/"
    "era5_daily_series_2t_global.csv"
)


# ---------------------------------------------------------------- downloads


def download(url: str, pattern: str = r"[^\"/]+\.nc") -> Path:
    """Fetch ``url`` into RAW_DIR once; a directory URL picks the newest file
    in its listing whose name matches ``pattern``."""
    if url.endswith("/"):
        with urllib.request.urlopen(url, timeout=60) as resp:
            listing = resp.read().decode()
        url += max(re.findall(f'href="({pattern})"', listing))
    out = RAW_DIR / url.rsplit("/", 1)[1]
    if not out.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        part = out.with_name(out.name + ".part")
        print(f"↓ {url}")
        urllib.request.urlretrieve(url, part)
        part.rename(out)
    return out


def fetch_era5_monthly(variable: str, first_year: int, last_year: int) -> Path:
    """Download (or reuse) one CDS request of ERA5 monthly means."""
    out = RAW_DIR / f"era5-moda-{variable}-{first_year}-{last_year}.nc"
    if out.exists():
        return out
    import cdsapi

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    request = {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": [ERA5_VARIABLES[variable]],
        "year": [str(y) for y in range(first_year, last_year + 1)],
        "month": [f"{m:02}" for m in range(1, 13)],
        "time": ["00:00"],
        "data_format": "netcdf",
        "download_format": "unarchived",
    }
    with tempfile.TemporaryDirectory(dir=RAW_DIR) as tmp:
        response = Path(tmp) / "response"
        cdsapi.Client().retrieve(
            "reanalysis-era5-single-levels-monthly-means", request, str(response)
        )
        if zipfile.is_zipfile(response):
            with zipfile.ZipFile(response) as zf:
                (member,) = [n for n in zf.namelist() if n.endswith(".nc")]
                zf.extract(member, tmp)
                response = Path(tmp) / member
        response.rename(out)
    print(f"✓ {out}")
    return out


# ------------------------------------------------------------ field helpers


def fill_nearest(field: np.ndarray) -> np.ndarray:
    """Replace NaNs in each 2D slice with the nearest finite cell's value."""
    from scipy import ndimage

    out = field.copy()
    for month in out:
        missing = np.isnan(month)
        if missing.any():
            _, (ii, jj) = ndimage.distance_transform_edt(missing, return_indices=True)
            month[missing] = month[ii[missing], jj[missing]]
    return out


def smooth_seasonal(delta: np.ndarray) -> np.ndarray:
    """Least-squares fit of a mean + SEASONAL_HARMONICS harmonics to 12 months."""
    spectrum = np.fft.rfft(delta, axis=0)
    spectrum[SEASONAL_HARMONICS + 1 :] = 0
    return np.fft.irfft(spectrum, n=12, axis=0).astype(np.float32)


def global_mean(field: np.ndarray, lats: np.ndarray) -> float:
    """Cos-lat-weighted mean of the annual-mean field over cells with data."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN cells
        annual = np.nanmean(field, axis=0) if field.ndim == 3 else field
    w = np.broadcast_to(np.cos(np.radians(lats))[:, None], annual.shape)
    ok = np.isfinite(annual)
    return float(np.average(annual[ok], weights=w[ok]))


def to_grid(
    field: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    new_lats: np.ndarray,
    new_lons: np.ndarray,
) -> np.ndarray:
    """Bilinearly regrid (…, lat, lon) data, wrapping in longitude.

    ``lats`` must ascend and ``lons`` ascend within [0, 360). Beyond the
    outermost source rows, each column's edge value carries on to the pole, so
    a coarse grid (5° centres stop at ±87.5°) leaves no empty polar cap.
    """
    import xarray as xr

    lead = [f"d{i}" for i in range(field.ndim - 2)]
    da = xr.DataArray(
        field, dims=(*lead, "lat", "lon"), coords={"lat": lats, "lon": lons}
    )
    da = xr.concat(
        [
            da.isel(lon=[-1]).assign_coords(lon=lons[-1:] - 360),
            da,
            da.isel(lon=[0]).assign_coords(lon=lons[:1] + 360),
        ],
        dim="lon",
    )
    da = xr.concat(
        [
            da.isel(lat=[0]).assign_coords(lat=[-90.0]),
            da,
            da.isel(lat=[-1]).assign_coords(lat=[90.0]),
        ],
        dim="lat",
    )
    return da.interp(lat=new_lats, lon=new_lons).values.astype(np.float32)


def nearest_to_grid(
    field: np.ndarray,
    point_lats: np.ndarray,
    point_lons: np.ndarray,
    new_lats: np.ndarray,
    new_lons: np.ndarray,
) -> np.ndarray:
    """Map (…, point) data at cell centres onto a lat/lon grid, each new cell
    taking the value of the source cell whose centre is nearest to its own.

    Onto a finer grid this is the source cell the new one lies in, so a
    dataset keeps exactly its own coverage and area means: no interpolation
    weight reaches across a missing neighbour and drops real data.
    """
    from scipy.spatial import KDTree

    def unit(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        phi, lam = np.radians(lat), np.radians(lon)
        return np.stack(
            [np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)], axis=-1
        )

    lon_2d, lat_2d = np.meshgrid(new_lons, new_lats)
    _, nearest = KDTree(unit(point_lats, point_lons)).query(unit(lat_2d, lon_2d))
    return field[..., nearest].astype(np.float32)


def write_delta(baseline_id: str, field: str, delta: np.ndarray) -> None:
    import xarray as xr

    delta = smooth_seasonal(fill_nearest(delta))
    path = baselines.delta_path(baseline_id, field)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds = xr.Dataset(
        {"delta": (("month", "latitude", "longitude"), delta)},
        coords={
            "month": np.arange(1, 13),
            "latitude": _OISST_LATS,
            "longitude": _OISST_LONS,
        },
        attrs={
            "description": (
                f"{field} mean over {baselines.REFERENCE_YEARS} minus mean over "
                f"{baselines.BASELINES[baseline_id].years}, per calendar month; "
                "add to a 1971–2000 anomaly to re-baseline it"
            ),
            "units": "degC",
            "created": datetime.datetime.now(datetime.UTC).isoformat(),
        },
    )
    ds.to_netcdf(path, encoding={"delta": {"zlib": True, "complevel": 4}})
    print(f"✓ {path} (global mean {global_mean(delta, _OISST_LATS):+.3f})")


# ------------------------------------------------------------ 1991–2020


def era5_period_means(
    variable: str, periods: dict[str, tuple[int, int]]
) -> dict[str, xr.DataArray]:
    """Per-calendar-month means (°C) over each period, on ERA5's native grid.

    Accumulates a file (decade) at a time, so peak memory is one decade of
    fields plus the float64 sums.
    """
    import xarray as xr

    first = min(y0 for y0, _ in periods.values())
    last = max(y1 for _, y1 in periods.values())
    chunks = [(y, min(y + DECADE - 1, last)) for y in range(first, last + 1, DECADE)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(lambda c: fetch_era5_monthly(variable, *c), chunks))

    sums: dict[str, np.ndarray] = {}
    counts = {name: np.zeros(12, dtype=np.int64) for name in periods}
    for path in paths:
        with xr.open_dataset(path) as ds:
            da = ds[variable]
            coords = {"latitude": da["latitude"], "longitude": da["longitude"]}
            values = da.values.astype(np.float64) - KELVIN
            years = da["valid_time"].dt.year.values
            months = da["valid_time"].dt.month.values
        for name, (y0, y1) in periods.items():
            total = sums.setdefault(name, np.zeros((12, *values.shape[1:])))
            for i in np.flatnonzero((years >= y0) & (years <= y1)):
                total[months[i] - 1] += values[i]
                counts[name][months[i] - 1] += 1

    expected = {name: y1 - y0 + 1 for name, (y0, y1) in periods.items()}
    for name, n in counts.items():
        if (n != expected[name]).any():
            raise RuntimeError(
                f"{variable} {name}: month counts {n}, expected {expected[name]}"
            )
    return {
        name: xr.DataArray(
            (sums[name] / counts[name][:, None, None]).astype(np.float32),
            dims=("month", "latitude", "longitude"),
            coords={"month": np.arange(1, 13), **coords},
        )
        for name in periods
    }


def build_era5_1991_2020() -> None:
    target = baselines.BASELINES["1991-2020"].years
    baselines.FIELD_DIR.mkdir(parents=True, exist_ok=True)
    for variable in ERA5_VARIABLES:
        means = era5_period_means(
            variable, {"ref": baselines.REFERENCE_YEARS, "target": target}
        )
        native = (means["ref"] - means["target"]).rename({"month": "valid_time"})
        delta = _resample_to_oisst_grid(native.to_dataset(name="delta"))["delta"]
        delta = np.asarray(delta.values, dtype=np.float32)
        if variable == "sst":
            # Same interpolation as the daily ERA5 textures, so the same cells
            # come out NaN as in the data the offsets are added to.
            np.save(
                baselines.FIELD_DIR / "valid-era5-sst.npy",
                ~np.isnan(delta).all(axis=0),
            )
        write_delta("1991-2020", variable, delta)


@contextmanager
def oisst_climatologies() -> Generator[tuple[xr.DataArray, xr.DataArray]]:
    """NOAA's daily OISST SST climatologies for 1971–2000 and 1991–2020, on the
    OISST grid with latitude ascending."""
    import xarray as xr

    ref, target = (
        download(OISST_LTM_URL.format(y0=y0, y1=y1))
        for y0, y1 in (
            baselines.REFERENCE_YEARS,
            baselines.BASELINES["1991-2020"].years,
        )
    )
    with (
        xr.open_dataset(ref, decode_times=False) as a,
        xr.open_dataset(target, decode_times=False) as b,
    ):
        n_days = a.sizes["time"]
        if (
            b.sizes["time"] != n_days
            or n_days not in (365, 366)
            or a["sst"].shape[1:] != (720, 1440)
        ):
            raise RuntimeError(f"Unexpected OISST climatologies: {a}, {b}")
        yield a["sst"].sortby("lat"), b["sst"].sortby("lat")


def build_oisst_1991_2020() -> None:
    """Monthly means of NOAA's daily OISST climatology difference."""
    with oisst_climatologies() as (ref, target):
        n_days = ref.sizes["time"]
        # Climatology files carry a nominal year; recover months by position.
        year = 2000 if n_days == 366 else 2001
        months = np.array(
            [
                (datetime.date(year, 1, 1) + datetime.timedelta(days=d)).month
                for d in range(n_days)
            ]
        )
        delta = np.stack(
            [
                np.mean(
                    ref.isel(time=np.flatnonzero(months == m)).values
                    - target.isel(time=np.flatnonzero(months == m)).values,
                    axis=0,
                )
                for m in range(1, 13)
            ]
        )
    write_delta("1991-2020", "oisst", delta)


def build_1991_2020() -> None:
    build_era5_1991_2020()
    build_oisst_1991_2020()


# -------------------------------------------------------- pre-industrial


def open_monthly(path: Path, var: str) -> tuple[xr.DataArray, np.ndarray, np.ndarray]:
    """A reconstruction plus each time step's year and month.

    Lat/lon grids come back as (time, lat↑, lon 0–360↑). Berkeley Earth's
    equal-area grid comes back as (time, map_points), with each point's
    ``latitude`` and ``longitude`` as coordinates.
    """
    import xarray as xr

    ds = xr.open_dataset(path, decode_times=False)
    da = ds[var].squeeze(drop=True)
    t = ds["time"]
    if str(t.attrs.get("units", "")).startswith("year"):
        # Berkeley Earth: decimal years at mid-month (1850.0417 = Jan 1850).
        years = np.floor(t.values).astype(int)
        months = np.floor((t.values - years) * 12).astype(int) + 1
    else:
        dates = xr.decode_cf(ds[["time"]])["time"].dt
        years, months = dates.year.values, dates.month.values
    if "map_points" in da.dims:
        return (
            da.assign_coords(latitude=ds["latitude"], longitude=ds["longitude"] % 360),
            years,
            months,
        )
    da = da.rename(
        {k: v for k, v in (("lat", "latitude"), ("lon", "longitude")) if k in da.dims}
    )
    da = da.assign_coords(longitude=da["longitude"] % 360).sortby(
        ["latitude", "longitude"]
    )
    return da, years, months


def native_global_mean(field: np.ndarray, da: xr.DataArray) -> float:
    """Area-weighted mean over cells with data, on the dataset's own grid."""
    if "map_points" in da.dims:  # equal-area cells: a plain mean
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            annual = np.nanmean(field, axis=0)
        return float(np.nanmean(annual))
    return global_mean(field, da["latitude"].values)


def regrid_native(
    field: np.ndarray, da: xr.DataArray, lats: np.ndarray, lons: np.ndarray
) -> np.ndarray:
    """A field on the dataset's own grid, moved to the common 1° grid (which is
    finer than every reconstruction's) by nearest cell."""
    if "map_points" in da.dims:
        point_lats, point_lons = da["latitude"].values, da["longitude"].values
    else:
        lon_2d, lat_2d = np.meshgrid(da["longitude"].values, da["latitude"].values)
        point_lats, point_lons = lat_2d.ravel(), lon_2d.ravel()
        field = field.reshape(*field.shape[:-2], -1)
    return nearest_to_grid(field, point_lats, point_lons, lats, lons)


def published_monthly_step(
    series: GlobalSeries, period: tuple[int, int], anchor: tuple[int, int]
) -> np.ndarray:
    """A published global series' mean over ``anchor`` minus over ``period``,
    per calendar month."""
    path = (
        download(series.url, series.pattern) if series.pattern else download(series.url)
    )
    years, months, values = series.parse(path)

    def mean(p: tuple[int, int], m: int) -> float:
        sel = (years >= p[0]) & (years <= p[1]) & (months == m) & np.isfinite(values)
        if sel.sum() != p[1] - p[0] + 1:
            raise RuntimeError(f"{path.name}: {sel.sum()} values for month {m} of {p}")
        return float(values[sel].mean())

    return np.array([mean(anchor, m) - mean(period, m) for m in range(1, 13)])


def period_monthly_mean(
    da: xr.DataArray, years: np.ndarray, months: np.ndarray, period: tuple[int, int]
) -> np.ndarray:
    """(12, lat, lon) means; NaN where under MIN_COVERAGE of the years have data."""
    y0, y1 = period
    need = MIN_COVERAGE * (y1 - y0 + 1)
    out = []
    for m in range(1, 13):
        values = da.isel(
            time=np.flatnonzero((years >= y0) & (years <= y1) & (months == m))
        ).values
        n = np.isfinite(values).sum(axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN cells
            mean = np.nanmean(values, axis=0)
        out.append(np.where(n >= need, mean, np.nan))
    return np.stack(out).astype(np.float32)


def fill_from_bands(
    field: np.ndarray, domain: np.ndarray, lats: np.ndarray
) -> np.ndarray:
    """Fill domain cells lacking data with their latitude band's mean, per month."""
    out = field.copy()
    bands = np.floor((lats + 90) / FILL_BAND_DEG).astype(int)
    for month in out:
        for band in np.unique(bands):
            rows = bands == band
            block = month[rows]
            have = np.isfinite(block)
            gaps = domain[rows] & ~have
            if gaps.any() and have.any():
                block[gaps] = block[have].mean()
                month[rows] = block
    return out


def smooth_spatial(
    field: np.ndarray, domain: np.ndarray, lats: np.ndarray
) -> np.ndarray:
    """~SMOOTHING_KM Gaussian over the domain (normalized, so coasts aren't
    pulled toward zero), wrapping in longitude, widening in degrees of
    longitude toward the poles to stay roughly isotropic in distance."""
    from scipy.ndimage import gaussian_filter1d

    sigma_lat = SMOOTHING_KM / (KM_PER_DEG * COMBINE_RES)
    cos_lat = np.maximum(np.cos(np.radians(lats)), 0.05)

    def smooth(a: np.ndarray) -> np.ndarray:
        a = gaussian_filter1d(a, sigma_lat, axis=0, mode="nearest")
        return np.stack(
            [
                gaussian_filter1d(row, min(sigma_lat / c, a.shape[1] / 4), mode="wrap")
                for row, c in zip(a, cos_lat, strict=True)
            ]
        )

    out = np.empty_like(field)
    for i, month in enumerate(field):
        have = domain & np.isfinite(month)
        with np.errstate(invalid="ignore", divide="ignore"):
            smoothed = smooth(np.where(have, month, 0.0)) / smooth(have.astype(float))
        out[i] = np.where(domain, smoothed, np.nan)
    return out


def fill_unobserved(
    deltas: list[np.ndarray],
    anomalies: list[np.ndarray],
    published: list[np.ndarray | None],
    names: list[str],
    lats: np.ndarray,
) -> np.ndarray:
    """Stack the datasets, giving each a step where it has 1991–2020 data but
    no 1850–1900 data.

    Such a cell is taken to have been at the dataset's global-mean anomaly in
    1850–1900, which is how the producers' own global series treat it: HadCRUT5
    averages the cells it observes, and Berkeley Earth's kriging relaxes to the
    global mean away from observations. Its step is then its 1991–2020 anomaly
    minus the dataset's 1991–2020 global mean, plus the global step: the
    published one where the dataset has a published series, else the mean
    over the cells it observes. The pattern comes from the dataset's own data,
    never another dataset's.

    A published series may still differ from the filled grid (Berkeley Earth's
    by 0.04 °C). That remainder is spread evenly over the filled cells, so the
    dataset's global-mean step equals its producers' estimate.
    """
    stack = np.stack(deltas)
    weights = np.broadcast_to(np.cos(np.radians(lats))[:, None], stack.shape[2:])
    for name, member, anomaly, target in zip(
        names, stack, anomalies, published, strict=True
    ):
        shifts, empty = [], []
        for m, (month, modern) in enumerate(zip(member, anomaly, strict=True)):
            observed = np.isfinite(month)
            gaps = ~observed & np.isfinite(modern)
            # Where the step is global, so is the 1991–2020 mean it's taken from.
            basis = np.isfinite(modern) if target is not None else observed
            global_anomaly = np.average(modern[basis], weights=weights[basis])
            global_step = (
                target[m]
                if target is not None
                else np.average(month[observed], weights=weights[observed])
            )
            month[gaps] = modern[gaps] - global_anomaly + global_step
            filled = np.isfinite(month)
            shift = 0.0
            if target is not None:
                level = np.average(month[filled], weights=weights[filled])
                if gaps.any():
                    shift = (
                        (target[m] - level)
                        * weights[filled].sum()
                        / weights[gaps].sum()
                    )
                elif abs(target[m] - level) > 0.02:
                    raise RuntimeError(
                        f"{name} month {m + 1}: grid step {level:+.3f} but published "
                        f"{target[m]:+.3f}, and no empty cells to reconcile them in"
                    )
            month[gaps] += shift
            shifts.append(shift)
            empty.append(weights[gaps].sum() / weights[filled].sum())
        complete = np.isfinite(member).all(axis=0)
        level = np.average(member[:, complete].mean(axis=0), weights=weights[complete])
        pinned = f", published {target.mean():+.3f}" if target is not None else ""
        print(
            f"    {name:15} {np.mean(empty):5.1%} of area filled, then shifted "
            f"{np.mean(shifts):+.3f} °C on average; global step {level:+.3f}{pinned}"
        )
    return stack


# Reconstructions reach pre-industrial from 1991–2020, the period every source
# covers fully, and each source reaches 1991–2020 by its own Δ. That keeps the
# chain off OISST's "1971–2000" climatology, which predates OISST and is only
# partly built from it (its 1991–2020 anomaly mean is +0.09 °C globally, vs
# ERA5's +0.24) — and it's how Copernicus links ERA5 to 1850–1900.
PREINDUSTRIAL_ANCHOR = "1991-2020"
# Reconstruction field → the source Δ fields it's added to.
PREINDUSTRIAL_FIELDS = {"sst": ("sst", "oisst"), "t2m": ("t2m",)}


def build_preindustrial() -> None:
    period = baselines.BASELINES["preindustrial"].years
    anchor = baselines.BASELINES[PREINDUSTRIAL_ANCHOR].years
    lats = np.arange(-90 + COMBINE_RES / 2, 90, COMBINE_RES)
    lons = np.arange(COMBINE_RES / 2, 360, COMBINE_RES)

    for field, targets in PREINDUSTRIAL_FIELDS.items():
        print(f"── {field}: {PREINDUSTRIAL_ANCHOR} minus {period[0]}–{period[1]}")
        deltas, anomalies, published, names = [], [], [], []
        domain = np.zeros((lats.size, lons.size), dtype=bool)
        for rec in (r for r in RECONSTRUCTIONS if r.field == field):
            da, years, months = open_monthly(download(rec.url), rec.var)
            ref = period_monthly_mean(da, years, months, anchor)
            delta = ref - period_monthly_mean(da, years, months, period)
            covered = np.isfinite(delta).all(axis=0).mean()
            role = "" if rec.averaged else "  (cross-check only)"
            print(
                f"  {rec.name:15} global {native_global_mean(delta, da):+.3f} °C over "
                f"cells with data, {covered:.0%} of cells covered{role}"
            )
            if not rec.averaged:
                continue
            deltas.append(regrid_native(delta, da, lats, lons))
            anomaly = ref
            if rec.reference:
                anomaly = ref - period_monthly_mean(da, years, months, rec.reference)
            anomalies.append(regrid_native(anomaly, da, lats, lons))
            domain |= np.isfinite(anomalies[-1]).any(axis=0)
            names.append(rec.name)
            published.append(
                published_monthly_step(rec.published, period, anchor)
                if rec.published
                else None
            )

        stack = fill_unobserved(deltas, anomalies, published, names, lats)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # cells no dataset has
            combined = np.nanmean(stack, axis=0)
        if field == "t2m":
            domain[:] = True
        gaps = domain & ~np.isfinite(combined).all(axis=0)
        print(f"  filled {gaps.sum() / domain.sum():.1%} of cells from latitude bands")
        combined = smooth_spatial(fill_from_bands(combined, domain, lats), domain, lats)
        print(f"  {'combined':15} global {global_mean(combined, lats):+.3f} °C")
        combined = to_grid(combined, lats, lons, _OISST_LATS, _OISST_LONS)
        for target in targets:
            to_anchor = baselines.load_delta(PREINDUSTRIAL_ANCHOR, target)
            write_delta("preindustrial", target, to_anchor + fill_nearest(combined))


# ---------------------------------------------------------------- offsets


def ensure_oisst_mask() -> None:
    path = baselines.FIELD_DIR / "valid-oisst-sst.npy"
    if path.exists():
        return
    import h5py

    with h5py.File(download(OISST_DAY_URL), "r") as hdf:
        land = hdf["sst"][0, 0] == -999
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, ~land)
    print(f"✓ {path}")


CacheSeries = dict[datetime.date, float]


def cache_series(cache: dict[str, float]) -> dict[str, CacheSeries]:
    """The cache regrouped as ``{"source-dataset-region": {date: value}}``."""
    out: dict[str, CacheSeries] = {}
    for key, value in cache.items():
        out.setdefault(key[11:], {})[datetime.date.fromisoformat(key[:10])] = value
    return out


def cached_climatology(absolute: CacheSeries, anomaly: CacheSeries) -> np.ndarray:
    """The 1971–2000 daily climatology a cached anomaly series was computed
    against: absolute minus anomaly, which is the same on a given day every year."""
    by_day: dict[int, list[float]] = {}
    for date, value in absolute.items():
        if date in anomaly:
            by_day.setdefault(baselines.day_of_year(date), []).append(
                value - anomaly[date]
            )
    if len(by_day) != baselines.DAYS:
        raise RuntimeError(f"only {len(by_day)} days of the year in the cache")
    spread = max(np.ptp(v) for v in by_day.values())
    if spread > 1e-3:
        raise RuntimeError(f"absolute − anomaly varies by {spread:.4f} between years")
    return np.array([np.mean(by_day[d]) for d in range(baselines.DAYS)])


def check_against_copernicus(
    series: dict[str, CacheSeries], to_1991_2020: np.ndarray
) -> None:
    """Stop unless our whole-globe ERA5 air temperature matches Copernicus's
    Climate Pulse series, both absolute and against 1991–2020 (cached anomaly
    plus ``to_1991_2020``, the world region's daily offset table). The two
    agree to the rounding of Copernicus's figures, so a larger difference means
    a processing error in the cache or the tables."""
    rows = [
        line.split(",")
        for line in download(C3S_GLOBAL_T2M_URL).read_text().splitlines()
        if line[:1].isdigit()
    ]
    published = {
        datetime.date.fromisoformat(r[0]): (float(r[1]), float(r[3])) for r in rows
    }
    absolute, anomaly = series["era5-t2m-world"], series["era5-t2m_anom-world"]
    days = [d for d in anomaly if d in absolute and d in published]
    for label, diff in (
        ("absolute", [absolute[d] - published[d][0] for d in days]),
        (
            "vs 1991–2020",
            [
                anomaly[d] + to_1991_2020[baselines.day_of_year(d)] - published[d][1]
                for d in days
            ],
        ),
    ):
        diff = np.array(diff)
        summary = f"{diff.mean():+.4f} °C (s.d. {diff.std():.4f}) over {len(days)} days"
        if len(days) < 10_000 or abs(diff.mean()) > 0.002 or diff.std() > 0.005:
            raise RuntimeError(
                f"whole-globe t2m {label} differs from Copernicus by {summary}"
            )
        print(f"  era5.t2m world {label} matches Copernicus to {summary}")


def era5_daily_offsets(
    series: dict[str, CacheSeries], variable: str, years: tuple[int, int]
) -> dict[str, np.ndarray]:
    """Each region's 1971–2000 minus ``years`` daily climatology, from the cache."""
    out = {}
    for rid in regions.region_ids_for(variable):
        absolute = series[f"era5-{variable}-{rid}"]
        reference = cached_climatology(absolute, series[f"era5-{variable}_anom-{rid}"])
        out[rid] = reference - baselines.daily_climatology(absolute, years)
    return out


def check_gfs_climatology(series: dict[str, CacheSeries]) -> None:
    """GFS's daily-mean anomaly must be against ERA5's 1971–2000 climatology,
    since GFS reuses ERA5's tables."""
    for rid in regions.region_ids_for("t2m"):
        if f"gfs-t2m_mean-{rid}" not in series:
            continue
        gfs = cached_climatology(
            series[f"gfs-t2m_mean-{rid}"], series[f"gfs-t2m_mean_anom-{rid}"]
        )
        era5 = cached_climatology(
            series[f"era5-t2m-{rid}"], series[f"era5-t2m_anom-{rid}"]
        )
        if np.abs(gfs - era5).max() > 1e-3:
            raise RuntimeError(f"GFS {rid}: climatology differs from ERA5's")


def oisst_daily_offsets(
    cells: dict[str, np.ndarray], lat_2d: np.ndarray
) -> dict[str, np.ndarray]:
    """Each region's mean of NOAA's daily OISST climatology difference,
    1971–2000 minus 1991–2020."""
    weights = np.cos(np.radians(lat_2d))
    with oisst_climatologies() as (ref, target):
        n_days = ref.sizes["time"]
        days = np.empty((n_days, len(cells)))
        for d in range(n_days):
            delta = ref.isel(time=d).values - target.isel(time=d).values
            for j, c in enumerate(cells.values()):
                ok = c & np.isfinite(delta)
                days[d, j] = np.average(delta[ok], weights=weights[ok])
    if n_days == 365:
        f = baselines.FEB_29
        days = np.insert(days, f, (days[f - 1] + days[f]) / 2, axis=0)
    return {rid: days[:, j] for j, rid in enumerate(cells)}


def compact_lists(text: str) -> str:
    """Put each JSON list of numbers on one line."""
    return re.sub(
        r"\[([^\[\]{}]*)\]",
        lambda m: "[" + ", ".join(x.strip() for x in m.group(1).split(",")) + "]",
        text,
    )


def write_offsets(cache_path: Path) -> None:
    """Write every anomaly series' daily offset table for each baseline.

    1991–2020 tables come from the regions' daily climatologies (see
    era5_daily_offsets, oisst_daily_offsets). Pre-industrial adds the region
    mean of the reconstructions' step, which is the pre-industrial Δ field
    minus the 1991–2020 one.
    """
    ensure_oisst_mask()
    lon_2d, lat_2d = np.meshgrid(_OISST_LONS, _OISST_LATS)
    anchor = baselines.BASELINES[PREINDUSTRIAL_ANCHOR].years
    series = cache_series(cache_io.load_cache(cache_path))
    check_gfs_climatology(series)
    era5 = {v: era5_daily_offsets(series, v, anchor) for v in ("t2m", "sst")}
    check_against_copernicus(series, era5["t2m"]["world"])

    table: baselines.OffsetTable = {}
    for (source, dataset), variable in baselines.ANOMALY_VARIABLE.items():
        cells = baselines.region_cells(
            variable, baselines.load_valid_mask(source, variable), lat_2d, lon_2d
        )
        # GFS is measured against ERA5's climatologies, so it shares ERA5's tables.
        to_anchor = (
            oisst_daily_offsets(cells, lat_2d) if source == "oisst" else era5[variable]
        )
        seasonal = {
            b: baselines.regional_seasonal(
                baselines.load_delta(b, baselines.delta_field(b, source, dataset)),
                cells,
                lat_2d,
            )
            for b in baselines.BASELINES
        }
        tables = {
            PREINDUSTRIAL_ANCHOR: to_anchor,
            "preindustrial": {
                rid: to_anchor[rid]
                + baselines.seasonal_daily(
                    seasonal["preindustrial"][rid] - seasonal[PREINDUSTRIAL_ANCHOR][rid]
                )
                for rid in cells
            },
        }
        for baseline_id, by_region in tables.items():
            table.setdefault(baseline_id, {}).setdefault(source, {})[dataset] = {
                rid: [round(float(v), 4) for v in days]
                for rid, days in by_region.items()
            }
    baselines.OFFSETS_PATH.write_text(compact_lists(json.dumps(table, indent=1)) + "\n")
    print(f"✓ {baselines.OFFSETS_PATH}")
    for baseline_id, by_source in table.items():
        for source, by_dataset in by_source.items():
            for dataset, by_region in by_dataset.items():
                means = ", ".join(
                    f"{rid} {np.mean(by_region[rid]):+.3f}"
                    for rid in ("global", "world")
                    if rid in by_region
                )
                print(f"  {baseline_id:>14} {source}.{dataset}: annual mean {means}")


# The globe's copy of each Δ field: its five seasonal coefficients at full
# resolution, stacked as tiles in one 1440×3600 image. A 0.002 °C step keeps
# any day's Δ (five rounded terms) within 0.005 °C. Coarser grids save little
# and miss sharp features at coasts and sea-ice edges by >0.1 °C.
DELTA_ENCODING = Rg16(scale=0.002, offset=-32.768)


def write_atlases(publish_dir: Path) -> None:
    """Publish each Δ field's seasonal coefficients as an RG16 atlas + manifest.

    Written to ``{publish_dir}/baselines/`` (upload-to-s3.py publishes it as
    ``sea-surface-temp/baselines/``). Tile k from the top holds coefficient k
    of [a0, a1, b1, a2, b2] (see baselines.py); each tile is north up with
    longitude 0→360° left to right, like the data textures. The manifest maps
    every (baseline, source, anomaly dataset) to its atlas, so the site needn't
    know which sources share a field.
    """
    out_dir = publish_dir / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)
    fields: dict[str, dict[str, dict[str, str]]] = {}
    for baseline_id in baselines.BASELINES:
        for source, dataset in baselines.ANOMALY_VARIABLE:
            field = baselines.delta_field(baseline_id, source, dataset)
            if not baselines.delta_path(baseline_id, field).exists():
                continue
            name = f"delta-{field}-{baseline_id}.webp"
            fields.setdefault(baseline_id, {}).setdefault(source, {})[dataset] = name
            if (out_dir / name).exists():
                continue
            coefficients = baselines.seasonal_coefficients(
                baselines.load_delta(baseline_id, field)
            )
            # encode() flips rows (south→north in, north up out), so stack the
            # tiles bottom-first to land tile 0 on top.
            atlas = np.concatenate(list(coefficients[::-1]), axis=0)
            save_lossless_webp(DELTA_ENCODING.encode(atlas), out_dir / name)
            print(f"✓ {out_dir / name}")
    manifest = {
        "encoding": DELTA_ENCODING.as_metadata(),
        "terms": ["a0", "a1", "b1", "a2", "b2"],
        "tile_width": len(_OISST_LONS),
        "tile_height": len(_OISST_LATS),
        "fields": fields,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"✓ {out_dir / 'manifest.json'}")


BUILDERS = {"1991-2020": build_1991_2020, "preindustrial": build_preindustrial}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--baseline", choices=sorted(BUILDERS), action="append")
    parser.add_argument(
        "--offsets-only",
        action="store_true",
        help="Skip building Δ fields; just recompute offsets.json and atlases",
    )
    parser.add_argument(
        "--cache-file",
        type=Path,
        default=Path("data-cache.json.gz"),
        help="Cache whose 1991–2020 regional values build the daily tables",
    )
    parser.add_argument(
        "--publish-dir",
        type=Path,
        default=Path("./maps"),
        help="Where to write the globe's Δ atlases (under baselines/)",
    )
    args = parser.parse_args(argv)

    if not args.offsets_only:
        for baseline_id in args.baseline or sorted(BUILDERS):
            BUILDERS[baseline_id]()
        shutil.rmtree(args.publish_dir / "baselines", ignore_errors=True)
    write_offsets(args.cache_file)
    write_atlases(args.publish_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
