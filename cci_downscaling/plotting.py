import glob
import itertools
import os

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
from matplotlib import ticker
import seaborn as sns
import cartopy.crs as ccrs
import pandas as pd
import xarray as xr
from pathlib import Path

from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error

from cci_downscaling import reader
from cci_downscaling.preprocess import preprocess

datapath = os.path.join("../..", "datasets")


def plot(data_xr, output_dir, filename, sup_title, title=None, cbar_title=None, cbar_reversed=False, cbar_maxticks=True, cmap='plasma'):
    fig, ax = plt.subplots(1, 1, subplot_kw=dict(projection=ccrs.PlateCarree()))

    cbar_kwargs = {'label': '', 'orientation': 'horizontal', 'shrink': 0.65, 'aspect': 30, 'pad': 0.12}
    cmap = mpl.colormaps.get_cmap(cmap) if isinstance(cmap, str) else cmap  # cmap.set_bad(color='black')
    if cbar_reversed:
        cmap = cmap.reversed()

    data_xr.plot(ax=ax, transform=ccrs.PlateCarree(), cbar_kwargs=cbar_kwargs, cmap=cmap)

    cbar = ax.collections[-1].colorbar
    cbar.ax.tick_params(labelsize=8)
    cbar.ax.set_title('Soil Moisture [$m^3m^{-3}$]' if cbar_title is None else cbar_title, fontsize=9)
    #cbar.locator = ticker.FixedLocator([0.22, 0.26, 0.30, 0.34, 0.38])
    if cbar_maxticks:
        cbar.locator = ticker.MaxNLocator(nbins=5)
    cbar.update_ticks()

    gls = ax.gridlines(draw_labels=True, color="grey", linewidth=0.5, alpha=0.5, linestyle='--')  # lat/lon labels
    gls.top_labels = False
    gls.right_labels = False
    #gls.ylocator = ticker.FixedLocator([44, 45, 46])
    #gls.xlocator = ticker.FixedLocator([7, 8, 9, 10, 11])
    gls.ylabels_bottom = True
    gls.xlabel_style = {'size': 8}
    gls.ylabel_style = {'size': 8}

    ax.coastlines(linewidth=0.7)
    ax.set_title(filename if title is None else title, fontsize=10, fontweight='bold' if sup_title is None else 'normal')
    if sup_title is not None:
        fig.suptitle(sup_title, fontsize=11, fontweight='bold')
    fig.tight_layout()
    fig.savefig(output_dir / f"{filename}.png", bbox_inches='tight', dpi=750)


def plot_daily(data_dir, output_dir, col_name, sup_title, file_name=None, time_index=-1):
    if file_name:
        data = xr.open_dataset(data_dir / file_name)
    else:
        filenames = glob.glob(str(data_dir) + "/*.nc")
        data = xr.open_mfdataset(filenames, concat_dim="time", combine="nested")

    data_xr = data[col_name].isel(time=time_index)

    plot(data_xr, output_dir, file_name, sup_title, cbar_reversed=True, cmap='plasma')


def plot_annual_mean(spatial_res, data_dir, output_dir, sup_title):
    filenames = glob.glob(str(data_dir) + "/*.nc")
    data = xr.open_mfdataset(filenames, concat_dim="time", combine="nested")

    data = data.sortby('time')
    data = data.resample(time='1Y').mean(dim='time')

    for year in data.time.values:
        data_xr = data[f'sm_{spatial_res}'].sel(time=year)
        year_str = pd.to_datetime(year).year

        plot(data_xr, output_dir, year_str, sup_title, f'Annual mean {year_str}', cbar_reversed=True, cmap='plasma')


def plot_sm_coverage(version_dir, spatial_res):
    data_dir = Path(f'{version_dir}/datasets/{spatial_res}')
    filenames = glob.glob(str(data_dir) + "/*.nc")
    data = xr.open_mfdataset(filenames, concat_dim="time", combine="nested")[f'sm_{spatial_res}']

    coverage = data.notnull().sum(dim='time') / len(data.time) * 100

    output_dir = Path(f'{version_dir}/plots/coverage')
    output_dir.mkdir(parents=True, exist_ok=True)

    plot(
        coverage,
        output_dir, f"sm_coverage_{spatial_res}",
        None, f'Downscaled SM DATA COVERAGE', cbar_title='DATA COVERAGE [%]',
        cbar_maxticks=False,
        cmap='inferno'
    )


def plot_sm_results(version_dir, spatial_res):
    sup_title = f'ESA CCI SM (0.0{"1" if spatial_res == "high_res" else "5"}°)'
    data_dir = Path(f'{version_dir}/datasets/{spatial_res}')

    daily = True
    if daily:
        output_dir = Path(f'{version_dir}/plots/daily/{spatial_res}')
        output_dir.mkdir(parents=True, exist_ok=True)
        filenames = os.listdir(Path(f'{version_dir}/datasets/{spatial_res}'))
        days = filenames[:3] + filenames[-3:]
        for day in days:
            plot_daily(data_dir, output_dir, f'sm_{spatial_res}', sup_title, file_name=day)

    annual = True
    if annual:
        output_dir = Path(f'{version_dir}/plots/annual/{spatial_res}')
        output_dir.mkdir(parents=True, exist_ok=True)
        plot_annual_mean(spatial_res, data_dir, output_dir, sup_title)


def plot_esa_cci_sm_mean():
    output_dir = Path(f'{datapath}/ESA_CCI_SM_GAPFILLED/plots')
    data = xr.open_dataset(f'{datapath}/ESA_CCI_SM_GAPFILLED/esa_cci_sm_gapfilled.nc')
    sup_title = f'ESA CCI SM (0.25°)'

    bbox = {
        'region': 'Ebro',
        'min_lon': -6,
        'max_lon': 3.5,
        'min_lat': 40,
        'max_lat': 44
    }
    data = preprocess.spatial_masking_to_bbox(data, bbox)

    min_year, max_year = 2015, 2018
    data = data.sel(time=data.time.dt.year.isin(range(min_year, max_year + 1)))

    data = data.sortby('time').resample(time='Y').mean('time').mean(dim='time')

    data_xr = data[f'sm']
    title = f'Mean {min_year} - {max_year}'
    filename = f'{title} {bbox["region"]}'

    plot(data_xr, output_dir, filename, sup_title, title, cbar_reversed=True)


def plot_sm_timeseries(version_dir, spatial_res):
    data_dir = f'{version_dir}/datasets/{spatial_res}'
    filenames = glob.glob(data_dir + "/*.nc")

    cci_sm_downscaled = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby('time')
    cci_sm = xr.open_dataset(f'{datapath}/ESA_CCI_SM_GAPFILLED/esa_cci_sm_gapfilled.nc')

    lat = 41
    lon = 0

    cci_sm_downscaled_ts = cci_sm_downscaled.sel(lat=lat, lon=lon, method='nearest')[f'sm_{spatial_res}']
    cci_sm_ts = cci_sm.sel(lat=lat, lon=lon, method='nearest')['sm']

    # align time series to overlapping data
    cci_sm_ts, cci_sm_downscaled_ts = xr.align(cci_sm_ts, cci_sm_downscaled_ts.dropna('time'), join="inner")

    fig, ax = plt.subplots()

    # plot downscaled SM
    plt.plot(
        cci_sm_downscaled_ts.time, cci_sm_downscaled_ts,
        label='0.01° SM' if spatial_res == 'high_res' else '0.05° SM', color='cornflowerblue', linewidth=0.6
    )

    # plot original SM
    plt.plot(cci_sm_ts.time, cci_sm_ts, label='0.25° SM', color='mediumseagreen', linewidth=0.6)

    corr = pearsonr(cci_sm_ts, cci_sm_downscaled_ts)[0]
    rmse = mean_squared_error(cci_sm_ts, cci_sm_downscaled_ts, squared=False)

    # Adding labels and title
    plt.xlabel('Time')
    plt.xticks(rotation=45)
    plt.ylabel('SM [m³/m³]')
    plt.suptitle(f"Downscaled vs ESA CCI SM ({version_dir.split('_', 1)[1]}, {lat}°N, {lon}°E)")
    plt.title(f'Pearson correlation: {corr:.2f}, RMSE: {rmse:.2f}', fontsize=8)

    plt.legend()
    plt.grid(True)

    output_dir = Path(f'{version_dir}/plots/Timeseries')
    output_dir.mkdir(parents=True, exist_ok=True)

    lat_str, lon_str = str(lat).replace('.', ','), str(lon).replace('.', ',')
    fig.savefig(output_dir / f"ts_{spatial_res}_{lat_str}N_{lon_str}E.png", bbox_inches='tight', dpi=750)


def plot_sm_temporal_metrics_with_coarse(version_dir, spatial_res):
    data_dir = f'{version_dir}/datasets/{spatial_res}'
    filenames = glob.glob(data_dir + "/*.nc")

    cci_sm_downscaled = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby('time')
    cci_sm = xr.open_dataset(f'{datapath}/ESA_CCI_SM_GAPFILLED/esa_cci_sm_gapfilled.nc')

    coarse_res = 0.25
    downscaled_res = 0.01 if spatial_res == 'high_res' else 0.05

    bbox = {
        'min_lon': min(cci_sm_downscaled.lon.values),
        'max_lon': max(cci_sm_downscaled.lon.values) + downscaled_res,
        'min_lat': min(cci_sm_downscaled.lat.values),
        'max_lat': max(cci_sm_downscaled.lat.values) + downscaled_res
    }

    cci_sm_downscaled = cci_sm_downscaled[f'sm_{spatial_res}'].compute()
    cci_sm = preprocess.spatial_masking_to_bbox(cci_sm, bbox)['sm'].compute()

    lat_025, lon_025 = reader.get_coords_range(bbox, 0.25)
    lat_001, lon_001 = reader.get_coords_range(bbox, 0.01)
    cci_sm = cci_sm.interp(lat=lat_025, lon=lon_025)
    cci_sm_downscaled = cci_sm_downscaled.interp(lat=lat_001, lon=lon_001)

    metrics_xr = xr.Dataset({
        "corr": xr.DataArray(
            data=np.nan,
            dims=["lat", "lon"],
            coords={"lat": cci_sm.lat.values,
                    "lon": cci_sm.lon.values}
        ),
        "rmse": xr.DataArray(
            data=np.nan,
            dims=["lat", "lon"],
            coords={"lat": cci_sm.lat.values,
                    "lon": cci_sm.lon.values}
        )
    })

    lat_lon_pairs = itertools.product(lat_025, lon_025)

    for lat, lon in lat_lon_pairs:
        ts_coarse = cci_sm.sel(lat=lat, lon=lon, method='nearest')
        ts_downscaled_mean = preprocess.spatial_masking_to_bbox(
            cci_sm_downscaled,
            {'min_lon': lon, 'max_lon': lon + coarse_res, 'min_lat': lat, 'max_lat': lat + coarse_res}
        ).mean(dim=['lat', 'lon'])

        # align time series to overlapping data
        ts_coarse, ts_downscaled_mean = xr.align(ts_coarse, ts_downscaled_mean.dropna('time'), join="inner")
        try:
            if ts_downscaled_mean.size > 0:
                corr = pearsonr(ts_coarse, ts_downscaled_mean)[0]
                rmse = mean_squared_error(ts_coarse, ts_downscaled_mean, squared=False)
            else:
                print(f'Empty timeseries at {lat}, {lon}')
                continue
        except Exception as e:
            print(f'Error at {lat}, {lon}:')
            print(e)
            continue

        metrics_xr['corr'].loc[lat, lon] = corr
        metrics_xr['rmse'].loc[lat, lon] = rmse

        print(f'{lat}, {lon}')

    output_dir = Path(f'{version_dir}/plots/Timeseries')
    output_dir.mkdir(parents=True, exist_ok=True)

    plot(
        metrics_xr['corr'], output_dir, f'corr_{spatial_res}',
        None, f'Correlation between {spatial_res} and coarse SM',
        cbar_title='Pearson R', cmap='viridis'
    )
    plot(
        metrics_xr['rmse'], output_dir, f'rmse_{spatial_res}',
        None, f'RMSE between {spatial_res} and coarse SM',
        cbar_title='RMSE', cbar_reversed=True, cmap='viridis'
    )


def plot_nc():
    data_dir = Path(f'{datapath}/ESA_CCI_SM_GAPFILLED')
    output_dir = data_dir

    plot_daily(data_dir, output_dir, 'sm', 'esa_cci_sm_gapfilled.nc')


def main():
    sns.set_theme()

    version_dir = '../../results/v29_po_gapfilled_lst_day'
    spatial_res = 'high_res'
    plot_sm_results(version_dir, spatial_res)
    plot_sm_coverage(version_dir, spatial_res)
    plot_sm_timeseries(version_dir, spatial_res)
    plot_sm_temporal_metrics_with_coarse(version_dir, spatial_res)


if __name__ == '__main__':
    main()
