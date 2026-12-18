import xarray as xr, numpy as np, os

BASE = "/network/group/aopp/predict/MK001_WOOD_NDVI/sw_sims/convtests_nov26/monsoon_masks/"
RUN = "ERA"          # choose a key of RUNS

#  Use ERA5 monthly precip to calculate seasonal and total precipitation climatology
f = "/network/group/aopp/met_data/MET001_ERA5/data/pr/mon/pr_mon_ERA5_0.5x0.5_197901-202512.nc"
pr = xr.open_dataset(f)["pr"] * 1000                 # mm/day
days = pr["time"].dt.days_in_month                   # number of days in each month
tot = (pr * days)                                    # accumulated precipitation in mm per month

def season(months):
    return tot.where(tot["time"].dt.month.isin(months), drop=True)

# Use the same average as IMERG: 2001-2024
clim = tot.sel(time=slice("2001", "2024")).groupby("time.month").mean("time")   # mm per month
precip_mjjas = clim.sel(month=[5, 6, 7, 8, 9]).sum("month")
precip_ndjfm = clim.sel(month=[11, 12, 1, 2, 3]).sum("month")
precip_tot = clim.sum("month")

# Criterion 1
# Local summer precip > 55% total
n_hem1 = precip_mjjas > 0.55 * precip_tot
s_hem1 = precip_ndjfm > 0.55 * precip_tot
global_monsoon1 = xr.where(precip_mjjas["latitude"] >= 0, n_hem1, s_hem1)

# Criterion 2
# Local summer rate - local winter rate > 2.5 mm/day from IPCC, Wang (2011), Kitoh (2013)
mjjas_rate = precip_mjjas / 153
ndjfm_rate = precip_ndjfm / 151.25 # 6/24 years are leap
nhem2 = mjjas_rate - ndjfm_rate
shem2 = ndjfm_rate - mjjas_rate
global_monsoon2 = xr.where(precip_mjjas["latitude"] >= 0, nhem2 > 2.5, shem2 > 2.5)

# Combine both criteria to create the global monsoon mask
global_monsoon_mask = global_monsoon1 & global_monsoon2

# Save the global monsoon mask to a NetCDF file
output_path = os.path.join(BASE, RUN)

global_monsoon_mask.to_netcdf(os.path.join(output_path, "global_monsoon_mask.nc"))
global_monsoon1.to_netcdf(os.path.join(output_path, "monsoon_mask_55percent.nc"))
global_monsoon2.to_netcdf(os.path.join(output_path, "monsoon_mask_2.5mm.nc"))
mjjas_rate.to_netcdf(os.path.join(output_path, "mjjas_rate.nc"))
ndjfm_rate.to_netcdf(os.path.join(output_path, "ndjfm_rate.nc"))