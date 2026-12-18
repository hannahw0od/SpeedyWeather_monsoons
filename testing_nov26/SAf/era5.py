"""Small ERA5 loaders for comparing with the SpeedyWeather runs (southern Africa notebooks).

All loaders open the files lazily, crop to the box/point BEFORE loading, and return DataArrays with
dims named (time, lat, lon) [or (time, pressure)] in the same units as the model notebooks:
  CAPE [J/kg], rain [mm/day], soil moisture [m3/m3] (or 0-1 normalised), temperature [K].

Source: /network/group/aopp/met_data/MET001_ERA5 (see its README.txt).
"""
import glob
import os

import numpy as np
import pandas as pd
import xarray as xr

ROOT = "/network/group/aopp/met_data/MET001_ERA5/data"


def _file(var, freq, grid, year, sub="", name=None):
    """Path of the one-file-per-year ERA5 file."""
    name = name or var
    pat = os.path.join(ROOT, var, freq, sub, f"{name}_{freq}_ERA5_{grid}_{year}01-{year}12.nc")
    hits = glob.glob(pat)
    if not hits:
        raise FileNotFoundError(pat)
    return hits[0]


def _crop(da, lat_range=None, lon_range=None, point=None):
    """Rename to lat/lon and crop (lazy). `point=(lat, lon)` takes the nearest grid point instead of a box."""
    da = da.rename({"latitude": "lat", "longitude": "lon"}) if "latitude" in da.dims else da
    if point is not None:
        return da.sel(lat=point[0], lon=point[1] % 360, method="nearest")
    lat0, lat1 = sorted(lat_range)
    lon0, lon1 = lon_range[0] % 360, lon_range[1] % 360
    lon = da["lon"].values
    mask = (lon >= lon0) & (lon <= lon1) if lon0 <= lon1 else (lon >= lon0) | (lon <= lon1)
    lat = da["lat"].values
    return da.isel(lon=np.where(mask)[0], lat=np.where((lat >= lat0) & (lat <= lat1))[0])


def _years(years):
    return [years] if isinstance(years, (int, np.integer)) else list(years)


def _sixhr_sum_to_mm_day(da, time_bnds):
    """ERA5 6-hourly precipitation sum [m] -> mm/day. Timestamp moved to the END of the accumulation window
    (as in the model, where a value is the accumulation since the previous output)."""
    t_end = pd.DatetimeIndex(time_bnds.isel(bnds=1).values).round("h")
    # the 18-24 UTC window is labelled 23:00 in the files; it ends at 00:00 of the next day
    t_end = t_end.where(t_end.hour != 23, t_end + pd.Timedelta(hours=1))
    return (da * 1000.0 * 24.0 / 6.0).assign_coords(time=t_end)


def load_cape(lat_range=None, lon_range=None, years=2001, point=None, grid="0.5x0.5"):
    """CAPE [J/kg], instantaneous at 00/06/12/18 UTC."""
    parts = [_crop(xr.open_dataset(_file("cape", "6hr", grid, y))["cape"], lat_range, lon_range, point)
             for y in _years(years)]
    return xr.concat(parts, "time").load().rename("CAPE")


def _load_prc_pr(var, lat_range, lon_range, years, point, grid):
    parts = []
    for y in _years(years):
        ds = xr.open_dataset(_file(var, "6hr", grid, y))
        parts.append(_sixhr_sum_to_mm_day(_crop(ds[var], lat_range, lon_range, point), ds["time_bnds"]).load())
    return xr.concat(parts, "time")


def load_rain(kind, lat_range=None, lon_range=None, years=2001, point=None, grid="0.5x0.5"):
    """Rain rate [mm/day] as 6 h means ending at 06/12/18/24 UTC.
    kind='conv': ERA5 convective precipitation (prc).  kind='cond': large-scale = total (pr) - convective (prc)."""
    prc = _load_prc_pr("prc", lat_range, lon_range, years, point, grid)
    if kind == "conv":
        return prc.rename("rain_conv")
    pr = _load_prc_pr("pr", lat_range, lon_range, years, point, grid)
    return (pr - prc).clip(min=0).rename("rain_cond")


def load_soil(lat_range=None, lon_range=None, years=2001, point=None, layer=1, normalise=True, grid="1x1"):
    """Daily volumetric soil water [m3/m3] (layer 1 = 0-7 cm, 2 = 7-28 cm); daily only, no 6-hourly in ERA5 here.
    normalise=True rescales each grid point to 0-1 over the loaded period (rough 'availability'-like pattern,
    NOT the model's sma). Returns daily values stamped at 12:00."""
    var = "mrsosLut" if layer == 1 else "mrsosLut2"
    parts = [_crop(xr.open_dataset(_file(var, "day", grid, y))[var], lat_range, lon_range, point)
             for y in _years(years)]
    da = xr.concat(parts, "time").load()
    da = da.assign_coords(time=pd.DatetimeIndex(da.time.values).normalize() + pd.Timedelta(hours=12))
    if normalise:
        lo, hi = da.min("time"), da.max("time")
        da = (da - lo) / (hi - lo)
    return da.rename("sma")


def temp_levels(lo=100, hi=1000):
    """Pressure levels [hPa] available at 6-hourly 1x1 for temperature."""
    d = os.path.join(ROOT, "ta", "6hr")
    lv = sorted(int(n[:-3]) for n in os.listdir(d) if n.endswith("hPa") and n[:-3].isdigit())
    return [p for p in lv if lo <= p <= hi]


def load_temp_profiles(lat_range, lon_range, times, levels=None, grid="1x1"):
    """Area-mean (cos-lat weighted) T [K] at the given times, DataArray (time, pressure).
    If lat_range[0] == lat_range[1] the nearest grid point is used instead of a box mean."""
    times = pd.DatetimeIndex(times)
    levels = levels or temp_levels()
    point = (lat_range[0], lon_range[0]) if lat_range[0] == lat_range[1] else None
    profs = []
    for p in levels:
        parts = []
        for y in sorted(set(times.year)):
            da = xr.open_dataset(_file("ta", "6hr", grid, y, sub=f"{p}hPa", name=f"ta{p}"))["ta"]
            parts.append(_crop(da, lat_range, lon_range, point).sel(time=times[times.year == y]))
        da = xr.concat(parts, "time")
        if point is None:
            da = da.weighted(np.cos(np.deg2rad(da.lat))).mean(("lat", "lon"))
        profs.append(da.load().expand_dims(pressure=[float(p)]))
    return xr.concat(profs, "pressure").transpose("time", "pressure")
