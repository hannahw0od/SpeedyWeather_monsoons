## 1. Open dataset
import argparse
import os
import xarray as xr
import numpy as np

BASE = "/network/group/aopp/predict/MK001_WOOD_NDVI/sw_sims/convtests_nov26"

# Usage: python SW_seasonal_diagnostics.py --levels 32 [--variant BettsMiller|DryBettsMiller|NoConv]
parser = argparse.ArgumentParser()
parser.add_argument("--levels", type=int, required=True)
parser.add_argument("--variant", default="BettsMiller", choices=["BettsMiller", "DryBettsMiller", "NoConv"])
args = parser.parse_args()

SUFFIX = {"BettsMiller": "", "DryBettsMiller": "_dry", "NoConv": "_noconv"}[args.variant]
RUN_DIR = f"CAPE_preslev_{args.levels}levs{SUFFIX}_2yrs"
RUN = f"{args.variant}_{args.levels}levs"

run_path = os.path.join(BASE, RUN_DIR, "output.nc")
if not os.path.exists(run_path):
    raise FileNotFoundError(run_path)
print(f"Run: {RUN_DIR}  ->  seasonal averages written to seasonal_averages/{RUN}")

common_kwargs = dict(engine="h5netcdf", chunks={"time": 124})
ds_full = xr.open_dataset(run_path, **common_kwargs)

# Crop dataset to only include the last year of data
ds_crop = ds_full.sel(time=slice("2001-01-01T00:00", "2001-12-30T18:00"))  # 1456 steps = 364 days

ds_crop = ds_crop.assign_coords(month=ds_crop["time"].dt.month)

## 2. Compute seasonally averaged rain rate
# Sum large-scale and convective precipitation
ds_rain = ds_crop["rain_conv"] + ds_crop["rain_cond"]

# Calculate cumulative rain in each season for a given year
def season_sum(da, months):
    return da.where(da["month"].isin(months), drop=True).sum("time")

precip_ndjfm = season_sum(ds_rain, [11, 12, 1, 2, 3])
precip_mjjas = season_sum(ds_rain, [5, 6, 7, 8, 9])
precip_tot = ds_rain.sum("time")

mjjas_rate = precip_mjjas / 153
ndjfm_rate = precip_ndjfm / 150 # no leap year in speedyweather and 31st dec not computed


## 3. Create a general function to compute seasonal averages
def season_avg(da, months):
    return da.where(da["month"].isin(months), drop=True).mean("time")

## 4. Compute seasonal averages for specified variables
# Variables to compute:

# Select the top level for surface variables
sm = ds_crop["sm"].isel(soil_layer=0)

# Select the surface level, 850, and 200 hPa for multi-layer atmospheric variables
v = ds_crop["v"].sel(pressure=[1000, 800, 200])
u = ds_crop["u"].sel(pressure=[1000, 800, 200])
humid = ds_crop["humid"].sel(pressure=[1000, 800, 200])

# Variables that dont have levels:
cloud_cover = ds_crop["cloud_cover"]
cloud_top = ds_crop["cloud_top"]
olr = ds_crop["olr"]
sst = ds_crop["sst"]
CAPE = ds_crop["CAPE"]
sma = ds_crop["sma"]
shuf = ds_crop["shuf"]
shf = ds_crop["shf"]

variables_to_compute = {
    "sma": sma, "sm": sm, "shuf": shuf, "shf": shf,
    "v": v, "u": u, "humid": humid,
    "cloud_cover": cloud_cover, "cloud_top": cloud_top, "olr": olr, "sst": sst, "CAPE": CAPE,
}

# Compute seasonal averages for each variable in the dict
seasonal_averages = {}
for var, da in variables_to_compute.items():
    seasonal_averages[var] = {
        "mjjas": season_avg(da, [5, 6, 7, 8, 9]),
        "ndjfm": season_avg(da, [11, 12, 1, 2, 3])
    }

# Add rain rate to the seasonal averages
seasonal_averages["rain_rate"] = {
    "mjjas": mjjas_rate,
    "ndjfm": ndjfm_rate
}

## 5. Convert seasonal averages to a netcdf file for output
output_path_seasonal = os.path.join(BASE, "seasonal_averages", RUN)
os.makedirs(output_path_seasonal, exist_ok=True)

# One netcdf file per variable
for var, seasons in seasonal_averages.items():
    # have mjjas and ndjfm as 2 variables in the same netcdf file
    ds_out = xr.Dataset()
    for season, da in seasons.items():
        ds_out[season] = da
    ds_out.to_netcdf(os.path.join(output_path_seasonal, f"seasonal_{var}.nc"))

