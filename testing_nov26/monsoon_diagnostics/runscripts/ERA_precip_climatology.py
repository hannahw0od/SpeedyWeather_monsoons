import xarray as xr, os

ERA = "/network/group/aopp/met_data/MET001_ERA5/data"
OUT = "/network/group/aopp/predict/MK001_WOOD_NDVI/sw_sims/convtests_nov26/ERA/"
out_file = os.path.join(OUT, "ERA_precip_climatology_6hr_2000-2019.nc")
os.makedirs(OUT, exist_ok=True)
assert not os.path.exists(out_file), out_file     # never overwrite

# 6-hourly 0.5 deg ERA5, 2000-2019 (only years available); pr = total, prc = convective, in m per 6 h
files = lambda v: [f"{ERA}/{v}/6hr/{v}_6hr_ERA5_0.5x0.5_{y}01-{y}12.nc" for y in range(2000, 2020)]
ds = xr.merge([xr.open_mfdataset(files(v))[v] for v in ["pr", "prc"]])
ds = ds.chunk({"time": -1, "latitude": 5})

# Mean annual cycle: average over all years for each calendar date (month-day, so 29 Feb is kept) and 6-hourly slot
label = ds["time"].dt.strftime("%m-%d %H")
clim = ds.groupby(label.rename("dayhour")).mean("time") * 1000 * 4      # convert after averaging: m per 6 h -> mm/day (4 steps per day)
clim["prl"] = clim["pr"] - clim["prc"]                                       # large-scale = total - convective
clim["pr"].attrs = {"long_name": "Total precipitation", "units": "mm/day"}
clim["prc"].attrs = {"long_name": "Convective precipitation", "units": "mm/day"}
clim["prl"].attrs = {"long_name": "Large-scale precipitation (pr - prc)", "units": "mm/day"}

clim.to_netcdf(out_file)
