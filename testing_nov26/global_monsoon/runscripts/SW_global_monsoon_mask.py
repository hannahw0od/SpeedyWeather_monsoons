## 1. Open dataset
import argparse
import os
import xarray as xr

BASE = "/network/group/aopp/predict/MK001_WOOD_NDVI/sw_sims/convtests_nov26"

# Usage: python SW_global_monsoon_mask.py --levels 32 [--variant BettsMiller|DryBettsMiller|NoConv]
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
print(f"Run: {RUN_DIR}  ->  masks written to monsoon_masks/{RUN}")

ds_full = xr.open_dataset(run_path)

# Crop dataset to only include the last year of data
ds_crop = ds_full.sel(time=slice("2001-01-01T00:00", "2001-12-30T18:00"))  # 1456 steps = 364 days

ds_crop = ds_crop.assign_coords(month=ds_crop["time"].dt.month)

## 2. Compute rain rate
# Sum large-scale and convective precipitation
ds_rain = ds_crop["rain_conv"] + ds_crop["rain_cond"]

# Calculate cumulative rain in each season for a given year
def season_sum(da, months):
    return da.where(da["month"].isin(months), drop=True).sum("time")

precip_ndjfm = season_sum(ds_rain, [11, 12, 1, 2, 3])
precip_mjjas = season_sum(ds_rain, [5, 6, 7, 8, 9])
precip_tot = ds_rain.sum("time")

# Criterion 1
# Local summer precip > 55% total
n_hem1 = precip_mjjas > 0.55 * precip_tot
s_hem1 = precip_ndjfm > 0.55 * precip_tot
global_monsoon1 = xr.where(precip_mjjas["lat"] >= 0, n_hem1, s_hem1)

# Criterion 2
# Local summer rate - local winter rate > 2.5 mm/day from IPCC, Wang (2011), Kitoh (2013)
mjjas_rate = precip_mjjas / 153
ndjfm_rate = precip_ndjfm / 150 # no leap year in speedyweather and 31st dec not computed
nhem2 = mjjas_rate - ndjfm_rate
shem2 = ndjfm_rate - mjjas_rate
global_monsoon2 = xr.where(precip_mjjas["lat"] >= 0, nhem2 > 2.5, shem2 > 2.5)

# Combine both criteria to create the global monsoon mask
global_monsoon_mask = global_monsoon1 & global_monsoon2

# Save the global monsoon mask to a NetCDF file
output_path = os.path.join(BASE, "monsoon_masks", RUN)
os.makedirs(output_path, exist_ok=True)
# output_path = os.path.join(BASE, RUNS[RUN])

global_monsoon_mask.to_netcdf(os.path.join(output_path, "global_monsoon_mask.nc"))
global_monsoon1.to_netcdf(os.path.join(output_path, "monsoon_mask_55percent.nc"))
global_monsoon2.to_netcdf(os.path.join(output_path, "monsoon_mask_2.5mm.nc"))
mjjas_rate.to_netcdf(os.path.join(output_path, "mjjas_rate.nc"))
ndjfm_rate.to_netcdf(os.path.join(output_path, "ndjfm_rate.nc"))