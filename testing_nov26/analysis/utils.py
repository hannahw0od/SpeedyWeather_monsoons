import numpy as np
import xarray as xr
import pandas as pd
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt

def plot_global_snapshots(datasets, variable, region='all', times_per_year=2, layer=0, start_year=None, end_year=None):
    """
    Plot global snapshots of a variable at regular intervals

    Parameters:
    -----------
    datasets : list
        List of datasets to plot
    variable : str
        Variable to plot
    times_per_year : int
        Number of snapshots per year (2 = Jan/Jul, 4 = Jan/Apr/Jul/Oct)
    layer : int
        Layer index for variables with multiple layers (default: 0)
    start_year : int, optional
        First year to include (default: last 2 years in dataset)
    end_year : int, optional
        Last year to include (default: last 2 years in dataset)
    """

    dataset_names = ['aqua', 'halfland', 'earth']

    # Define target months for snapshots
    if times_per_year == 2:
        target_months = [1, 7]  # January and July
    elif times_per_year == 4:
        target_months = [1, 4, 7, 10]  # Jan, Apr, Jul, Oct
    else:
        target_months = list(range(1, 13, 12 // times_per_year))

    for ds_idx, (ds_name, ds) in enumerate(zip(dataset_names, datasets)):
        # Get unique years
        years = ds.time.dt.year.values
        unique_years = np.unique(years)

        # Filter by year range (use local variables to avoid scope issues)
        if start_year is None and end_year is None:
            # Default: only last 2 years
            unique_years = unique_years[-2:]
        else:
            min_yr = unique_years.min() if start_year is None else start_year
            max_yr = unique_years.max() if end_year is None else end_year
            unique_years = unique_years[(unique_years >= min_yr) & (unique_years <= max_yr)]
        
        # Create figure with subplots using cartopy projection
        fig = plt.figure(figsize=(12, 3*times_per_year))


        long_name = ds[variable].attrs.get('long_name', variable)

        layer_label = ""
        if 'soil_layer' in ds[variable].dims:
            layer_value = ds[variable]['soil_layer'].values[layer]
            data = ds[variable].isel(soil_layer=layer)
            layer_label = f" - Soil layer: {layer_value}"

        elif 'layer' in ds[variable].dims:
            layer_value = ds[variable]['layer'].values[layer]
            data = ds[variable].isel(layer=layer)
            layer_label = f" - Layer: {layer_value}"
        
        fig.suptitle(f'{ds_name.upper()} - {variable.upper()}{layer_label}', fontsize=16, y=0.995)
        
        # Get variable data
        data = ds[variable]
        if 'soil_layer' in data.dims:
            data = data.isel(soil_layer=layer)
        elif 'level' in data.dims:
            data = data.isel(level=layer)
        elif 'layer' in data.dims:
            data = data.isel(layer=layer)

        # Define mask
        if region == 'ocean':
            mask = ds["lsm"] < 0.5
        elif region == 'land':
            mask = ds["lsm"] >= 0.5
        elif region == 'all':
            mask = None
        else:
            raise ValueError(
                f"Region '{region}' not recognized. Use 'ocean', 'land', or 'all'")

        # Apply mask
        if mask is not None:
            masked_data = data.where(mask)
        else:
            masked_data = data
        
        # Calculate global min/max for consistent color scaling
        vmin = float(masked_data.min().values)
        vmax = float(masked_data.max().values)
        
        # Select snapshots at target months
        plot_idx = 1
        im = None
        for year_idx, year in enumerate(unique_years):
            # Get data for this year
            year_data = masked_data.sel(time=masked_data.time.dt.year == year)
            
            for snap_idx, month in enumerate(target_months):
                # Find the closest time to this month
                month_data = year_data.sel(time=year_data.time.dt.month == month)
                
                if len(month_data.time) > 1:
                    # Skip the first timestep and use the second one
                    snapshot = month_data.isel(time=1)
                elif len(month_data.time) == 1:
                    # If only one timestep, use it
                    snapshot = month_data.isel(time=0)
                else:
                    # If month doesn't exist, skip
                    continue
                
                ax = fig.add_subplot(times_per_year, len(unique_years), plot_idx,
                                    projection=ccrs.Robinson())
                plot_idx += 1
                
                time_str = pd.to_datetime(snapshot.time.values).strftime('%Y-%m-%d')
                
                # Plot with global min/max for consistent scaling
                im = ax.contourf(snapshot.lon, snapshot.lat, snapshot.values,
                                cmap='RdYlBu_r', levels=20,
                                vmin=vmin, vmax=vmax,
                                transform=ccrs.PlateCarree())
                
                # Add orography contours as outline
                if 'lsm' in ds.data_vars:
                    lsm = ds['lsm']
                    ax.contour(lsm.lon, lsm.lat, lsm.values,
                              colors='black', alpha=0.8, levels=[0.5],
                              linewidths=1.5,
                              transform=ccrs.PlateCarree())

                # Add lat/lon grid with ticks
                gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.3)
                gl.top_labels = False
                gl.right_labels = False

                ax.set_title(f'{time_str}', fontsize=10)
        
        # Add colorbar
        if im is not None:
            cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
            cbar = plt.colorbar(im, cax=cbar_ax)

            # Get units from variable attributes
            long_name = ds[variable].attrs.get('long_name', variable)
            units = ds[variable].attrs.get('units', '')
            label = f'{long_name} ({units})' if units else long_name
            cbar.set_label(label, fontsize=12)
        
        # plt.tight_layout(rect=[0, 0, 0.9, 1])
        plt.show()



# TOA ENERGY BALANCE
def toa_timeseries(ds, region='all', start_year=None, end_year=None):
    """
    Calculate top-of-atmosphere energy balance timeseries
    TOA = SW_in - OLR - OSR

    Parameters:
    -----------
    ds : xarray.Dataset
        Dataset containing olr and osr variables
    region : str
        Region to average over: 'ocean', 'land', or 'all' (default: 'all')
    start_year : int, optional
        First year to include (default: first year in dataset)
    end_year : int, optional
        Last year to include (default: last year in dataset)

    Returns:
    --------
    numpy.ndarray
        TOA energy balance values
    """

    olr = ds["olr"]
    osr = ds["osr"]

    # Filter by year range if specified
    if start_year is not None or end_year is not None:
        years = olr.time.dt.year.values
        min_year = years.min() if start_year is None else start_year
        max_year = years.max() if end_year is None else end_year
        olr = olr.sel(time=(olr.time.dt.year >= min_year) & (olr.time.dt.year <= max_year))
        osr = osr.sel(time=(osr.time.dt.year >= min_year) & (osr.time.dt.year <= max_year))
    
    # Calculate latitude weights
    lat = olr["lat"]
    weights = np.cos(np.deg2rad(lat))
    weights = weights.where(np.isfinite(weights), 0)
    weights_2d, _ = xr.broadcast(weights, olr)
    
    # Apply region mask
    if region == 'ocean':
        mask = 1.0 - ds["lsm"]  # Ocean fraction
    elif region == 'land':
        mask = ds["lsm"]  # Land fraction
    elif region == 'all':
        mask = 1.0  # No mask, everywhere
    else:
        raise ValueError(f"Region '{region}' not recognized. Use 'ocean', 'land', or 'all'")
    
    # Calculate OLR
    num_olr = (olr * mask * weights_2d).sum(dim=["lat", "lon"])
    den_olr = (mask * weights_2d).sum(dim=["lat", "lon"])
    result_olr = num_olr / den_olr.where(den_olr != 0, np.nan)
    
    # Calculate OSR
    num_osr = (osr * mask * weights_2d).sum(dim=["lat", "lon"])
    den_osr = (mask * weights_2d).sum(dim=["lat", "lon"])
    result_osr = num_osr / den_osr.where(den_osr != 0, np.nan)
    
    # Solar constant
    sw_in = 1365 * 1.25 / 4
    
    # Calculate TOA balance
    toa = sw_in - result_olr - result_osr
    
    return toa.values


def plot_rain_snapshots(datasets, region='all', dataset_names=None):
    """
    Plot rain snapshots (last simulation day) for all datasets in one
    figure, stacked vertically (one row per dataset), each with its own
    colorbar.

    Parameters
    ----------
    datasets : list
        List of datasets to plot.
    region : str
        Region to plot: 'all', 'land', or 'ocean'.
    dataset_names : list of str, optional
        Labels for each dataset. Defaults to ['moist_conv', 'dry_conv', ...]
        for the first two, then 'Dataset N' for any beyond that.
    """

    default_names = ['BettsMiller', 'DryBettsMiller', 'Nothing']
    if dataset_names is None:
        dataset_names = [
            default_names[i] if i < len(default_names) else f'Dataset {i + 1}'
            for i in range(len(datasets))
        ]

    n = len(datasets)

    fig = plt.figure(figsize=(15, 4 * n))
    gs = fig.add_gridspec(nrows=n, ncols=1, hspace=0.4)
    axes = [fig.add_subplot(gs[i], projection=ccrs.PlateCarree()) for i in range(n)]

    fig.suptitle('Total Rain Rate - Last simulation day', fontsize=16, fontweight='bold')

    for ax, ds_name, ds in zip(axes, dataset_names, datasets):

        # Get the total rain rate - check if rain_conv_rate exists
        if 'rain_conv_rate' not in ds.data_vars:
            data = ds['rain_cond_rate']
        else:
            data = ds['rain_conv_rate'] + ds['rain_cond_rate']

        # Define mask
        if region == 'ocean':
            mask = ds['lsm'] < 0.5
        elif region == 'land':
            mask = ds['lsm'] >= 0.5
        elif region == 'all':
            mask = None
        else:
            raise ValueError(
                f"Region '{region}' not recognized. "
                "Use 'ocean', 'land', or 'all'."
            )

        masked_data = data.where(mask) if mask is not None else data

        # Select ONLY the final simulation timestep
        snapshot = masked_data.isel(time=-1)
        time_str = pd.to_datetime(snapshot.time.values).strftime('%Y-%m-%d')

        # Use this dataset's own min/max for its colour scale
        vmin = float(snapshot.min().values)
        vmax = float(snapshot.max().values)

        im = ax.contourf(
            snapshot.lon,
            snapshot.lat,
            snapshot.values,
            cmap='RdYlBu_r',
            levels=20,
            vmin=vmin,
            vmax=vmax,
            transform=ccrs.PlateCarree()
        )

        # Add land/sea boundary
        if 'lsm' in ds.data_vars:
            lsm = ds['lsm']

            ax.contour(
                lsm.lon,
                lsm.lat,
                lsm.values,
                colors='black',
                alpha=0.8,
                levels=[0.5],
                linewidths=1.5,
                transform=ccrs.PlateCarree()
            )

        # Add lat/lon grid
        gl = ax.gridlines(
            draw_labels=True,
            linewidth=0.5,
            color='gray',
            alpha=0.3
        )

        gl.top_labels = False
        gl.right_labels = False

        ax.set_title(f'{ds_name.upper()} - {time_str}', fontsize=12)

        # Individual colorbar for this row
        cbar = fig.colorbar(im, ax=ax, orientation='vertical', pad=0.05, shrink=0.8)

        long_name = ds['rain_cond_rate'].attrs.get('long_name', 'Total Rain Rate')
        units = ds['rain_cond_rate'].attrs.get('units', '')

        label = (
            f'Rain Rate ({units})'
            if units else long_name
        )

        cbar.set_label(label, fontsize=12)

    plt.show()