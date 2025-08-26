import glob
import os

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
from matplotlib import ticker, colors
import seaborn as sns
import cartopy.crs as ccrs
import pandas as pd
import xarray as xr
from pathlib import Path

from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error

from cci_downscaling.preprocess import preprocess
from cci_downscaling.validation.ismn_validation import get_median_metric_station_ts

datapath = os.path.join("../..", "datasets")


def plot(data_xr, output_dir, filename, sup_title, title=None,
         cbar_title=None, cbar_reversed=False, cbar_maxticks=False, cmap='smecv_sm',
         **kwargs):
    fig, ax = plt.subplots(1, 1, subplot_kw=dict(projection=ccrs.PlateCarree()))

    cbar_kwargs = {'label': '', 'orientation': 'horizontal', 'shrink': 0.65, 'aspect': 30, 'pad': 0.12}
    cmap = mpl.colormaps.get_cmap(cmap) if isinstance(cmap, str) else cmap  # cmap.set_bad(color='black')
    if cbar_reversed:
        cmap = cmap.reversed()

    data_xr.plot(ax=ax, transform=ccrs.PlateCarree(), cbar_kwargs=cbar_kwargs, cmap=cmap, **kwargs)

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


def plot_annual_mean(col_name, data_dir, output_dir, sup_title):
    filenames = glob.glob(str(data_dir) + "/*.nc")
    data = xr.open_mfdataset(filenames, concat_dim="time", combine="nested")

    data = data.sortby('time')
    data = data.resample(time='1Y').mean(dim='time')

    for year in data.time.values:
        data_xr = data[col_name].sel(time=year)
        year_str = pd.to_datetime(year).year

        plot(data_xr, output_dir, year_str, sup_title, f'Annual mean {year_str}', cbar_reversed=True, cmap='plasma')


def plot_sm_coverage(version_dir, spatial_res):
    data_dir = Path(f'{version_dir}/datasets/{spatial_res}')
    col_name = "sm_" + '_'.join(spatial_res.split('_')[:2])
    filenames = glob.glob(str(data_dir) + "/*.nc")
    data = xr.open_mfdataset(filenames, concat_dim="time", combine="nested")[col_name]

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
    col_name = "sm_" + '_'.join(spatial_res.split('_')[:2])
    sup_title = f'ESA CCI SM (0.0{"1" if col_name == "sm_high_res" else "5"}°)'
    data_dir = Path(f'{version_dir}/datasets/{spatial_res}')

    daily = True
    if daily:
        output_dir = Path(f'{version_dir}/plots/daily/{spatial_res}')
        output_dir.mkdir(parents=True, exist_ok=True)
        filenames = sorted(os.listdir(data_dir))
        days = filenames[:3] + filenames[-3:]
        for day in days:
            plot_daily(data_dir, output_dir, col_name, sup_title, file_name=day)

    annual = True
    if annual:
        output_dir = Path(f'{version_dir}/plots/annual/{spatial_res}')
        output_dir.mkdir(parents=True, exist_ok=True)
        plot_annual_mean(col_name, data_dir, output_dir, sup_title)


def plot_downscaling_comparison(version_dir):
    cci_sm = xr.open_dataset(f'{datapath}/ESA_CCI_SM_GAPFILLED/esa_cci_sm_gapfilled.nc')

    bbox = {
        'region': 'Ebro_east2',
        'min_lon': -0.75,
        'max_lon': 1.25,
        'min_lat': 41.75,
        'max_lat': 43.75
    }

    cci_sm = preprocess.spatial_masking_to_bbox(cci_sm, bbox)
    min_year, max_year = 2015, 2018
    cci_sm = cci_sm.sel(time=cci_sm.time.dt.year.isin(range(min_year, max_year + 1)))
    cci_sm = cci_sm['sm'].mean(dim='time')

    data_dir = f'{version_dir}/datasets/medium_res'
    filenames = glob.glob(data_dir + "/*.nc")
    cci_sm_medium = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby('time')
    cci_sm_medium = preprocess.spatial_masking_to_bbox(cci_sm_medium, bbox)
    cci_sm_medium = cci_sm_medium['sm_medium_res'].mean(dim='time')

    data_dir = f'{version_dir}/datasets/high_res'
    filenames = glob.glob(data_dir + "/*.nc")
    cci_sm_high = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby('time')
    cci_sm_high = preprocess.spatial_masking_to_bbox(cci_sm_high, bbox)
    cci_sm_high = cci_sm_high['sm_high_res'].mean(dim='time')

    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(12, 4), subplot_kw={"projection": ccrs.PlateCarree()},
                             constrained_layout=True)

    # Define colormap limits
    vmin, vmax = 0.15, 0.40
    cmap = "plasma_r"

    # Function to plot each DataArray
    def plot_data(ax, data, title):
        im = ax.pcolormesh(data.lon, data.lat, data, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.coastlines()
        ax.set_title(title)
        gls = ax.gridlines(draw_labels=True, color="grey", linewidth=0.5, alpha=0.5, linestyle='--')  # lat/lon labels
        gls.top_labels = False
        gls.right_labels = False
        gls.ylabels_bottom = False
        return im

    # Plot each resolution
    im1 = plot_data(axes[0], cci_sm, "Coarse Resolution (0.25°)")
    im2 = plot_data(axes[1], cci_sm_medium, "Medium Resolution (0.05°)")
    im3 = plot_data(axes[2], cci_sm_high, "High Resolution (0.01°)")

    fig.tight_layout()

    # Add colorbar
    cbar = fig.colorbar(im2, ax=axes, orientation="vertical", fraction=0.02, pad=0.02, shrink=0.8,
                        label="Soil Moisture [$m^3 m^{-3}$]")
    cbar.locator = ticker.MaxNLocator(nbins=4)

    output_dir = Path(f'{version_dir}/plots/CMH')
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"CMH_average_{bbox['region']}.png", bbox_inches='tight', dpi=750)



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


def plot_esa_cci_sm_mean_timeseries():
    output_dir = Path(f'{datapath}/ESA_CCI_SM_GAPFILLED/plots')
    cci_sm = xr.open_dataset(f'{datapath}/ESA_CCI_SM_GAPFILLED/esa_cci_sm_gapfilled.nc')

    bbox_list = [
        {
            'region': 'Po',
            'color': 'cornflowerblue',
            'min_lon': 6,
            'max_lon': 12,
            'min_lat': 43,
            'max_lat': 47
        },
        {
            'region': 'Ebro',
            'color': 'mediumseagreen',
            'min_lon': -6,
            'max_lon': 3.5,
            'min_lat': 40,
            'max_lat': 44
        }
    ]

    min_year, max_year = 2015, 2018

    fig, ax = plt.subplots(figsize=(9, 3))
    sns.set_theme()

    for bbox in bbox_list:
        data = preprocess.spatial_masking_to_bbox(cci_sm, bbox)
        data = data.sel(time=data.time.dt.year.isin(range(min_year, max_year + 1)))
        data = data.sortby('time').mean(dim=['lat', 'lon'])
        data_xr = data['sm']
        plt.plot(data_xr.time, data_xr, label=bbox['region'], color=bbox['color'], linewidth=1)

    plt.xticks(rotation=45)
    plt.ylabel('SM [m³/m³]')
    plt.title(f'Timeseries (spatial mean) for Study Areas', fontweight='bold')
    plt.legend()
    plt.grid(True)

    fig.savefig(output_dir / f"ts_study_areas.png", bbox_inches='tight', dpi=750)


def plot_sm_timeseries(version_dir, spatial_res):
    ismn_path = Path(f'../../datasets/ISMN/v20240314')
    lon, lat, ismn_ts, sensor_id = get_median_metric_station_ts(version_dir, spatial_res, ismn_path)

    # resample ismn_ts to daily
    ismn_ts = ismn_ts.resample('D').mean()
    ismn_ts.index.rename(name='time', inplace=True)

    data_dir = f'{version_dir}/datasets/{spatial_res}'
    filenames = glob.glob(data_dir + "/*.nc")

    cci_sm_downscaled = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby('time')
    cci_sm = xr.open_dataset(f'{datapath}/ESA_CCI_SM_GAPFILLED/esa_cci_sm_gapfilled.nc')

    cci_sm_downscaled_ts = cci_sm_downscaled.sel(lat=lat, lon=lon, method='nearest')[f'sm_{spatial_res}']
    cci_sm_ts = cci_sm.sel(lat=lat, lon=lon, method='nearest')['sm']

    # align time series to overlapping data
    cci_sm_ts, cci_sm_downscaled_ts, ismn_ts = xr.align(cci_sm_ts,
                                                        cci_sm_downscaled_ts.dropna('time'),
                                                        ismn_ts.to_xarray(),
                                                        join="inner")

    fig, ax = plt.subplots(figsize=(9, 3))
    sns.set_theme()

    # plot downscaled SM
    plt.plot(cci_sm_downscaled_ts.time, cci_sm_downscaled_ts, label='Downscaled', color='cornflowerblue', linewidth=0.7)

    # plot original SM
    plt.plot(cci_sm_ts.time, cci_sm_ts, label='CCI', color='mediumseagreen', linewidth=0.7)

    # plot ISMN SM
    plt.plot(ismn_ts.time, ismn_ts, label='In-situ', color='lightcoral', linewidth=0.7, linestyle='--')

    # Adding labels and title
    plt.xticks(rotation=45)
    plt.ylabel('SM [m³/m³]')
    plt.title(f'Timeseries at In-situ station with median R ({lat}°N, {lon}°E)', fontweight='bold')
    plt.legend()
    plt.grid(True)

    output_dir = Path(f'{version_dir}/plots/Timeseries')
    output_dir.mkdir(parents=True, exist_ok=True)

    lat_str, lon_str = str(lat).replace('.', ','), str(lon).replace('.', ',')
    fig.savefig(output_dir / f"ts_median_station_{lat_str}N_{lon_str}E.png", bbox_inches='tight', dpi=750)


def plot_nc():
    data_dir = Path(f'{datapath}/ESA_CCI_SM_GAPFILLED')
    output_dir = data_dir

    plot_daily(data_dir, output_dir, 'sm', 'esa_cci_sm_gapfilled.nc')


def smecv_sm(N: int = 256, set_over_under: bool = True) \
        -> colors.LinearSegmentedColormap:
    """
    Default Colormap for soil moisture in CCI and C3S
    Brown-Yellow-Blue
    """
    steps = np.array([[134, 80, 16],
                      [164, 117, 13],
                      [219, 190, 24],
                      [250, 249, 156],
                      [144, 202, 240],
                      [4, 145, 251],
                      [8, 83, 211],
                      [13, 37, 161]]) / 255.
    cmap = colors.LinearSegmentedColormap.from_list('smecv_sm', steps, N=N)

    if set_over_under:
        cmap.set_under(np.array([112, 65, 12]) / 255)
        cmap.set_over(np.array([7, 25, 106]) / 255)

    return cmap


def main():
    sns.set_theme()
    smecv_sm_cmap = smecv_sm()
    plt.colormaps.register(cmap=smecv_sm_cmap, name='smecv_sm')

    version_dir = '../../results/v52_ebro_east_test'
    spatial_res = 'medium_res'
    plot_sm_results(version_dir, spatial_res)
    plot_sm_coverage(version_dir, spatial_res)
    #plot_sm_timeseries(version_dir, spatial_res)


if __name__ == '__main__':
    main()
