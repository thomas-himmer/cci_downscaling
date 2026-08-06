import glob
import os

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
from matplotlib import ticker, colors
from shapely.geometry import box
import seaborn as sns
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import pandas as pd
import xarray as xr
from pathlib import Path

from cci_downscaling.preprocess import preprocess
from cci_downscaling.validation.ismn_validation import get_median_metric_station_ts

datapath = os.path.join("../..", "datasets")

# define SM colormap
def smecv_sm(N: int = 256, set_over_under: bool = True) -> colors.LinearSegmentedColormap:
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

sns.set_theme()
smecv_sm_cmap = smecv_sm()
plt.colormaps.register(cmap=smecv_sm_cmap, name='smecv_sm')


def plot(data_xr, output_dir, filename, sup_title, title=None,
         cbar_title=None, cbar_reversed=False, cbar_maxticks=False, cmap='smecv_sm',
         plot_lat_lon_location=None, add_rivers=False, add_lat_labels=True,
         **kwargs):
    fig, ax = plt.subplots(1, 1, subplot_kw=dict(projection=ccrs.PlateCarree()))

    cbar_kwargs = {'label': '', 'orientation': 'horizontal', 'shrink': 0.65, 'aspect': 30, 'pad': 0.12}
    cmap = mpl.colormaps.get_cmap(cmap) if isinstance(cmap, str) else cmap  # cmap.set_bad(color='black')
    if cbar_reversed:
        cmap = cmap.reversed()

    data_xr.plot(ax=ax, transform=ccrs.PlateCarree(), cbar_kwargs=cbar_kwargs, cmap=cmap, **kwargs)

    cbar = ax.collections[-1].colorbar
    cbar.ax.tick_params(labelsize=8)
    cbar.ax.set_title('Soil Moisture [m³/m³]' if cbar_title is None else cbar_title, fontsize=9)
    #cbar.locator = ticker.FixedLocator([0.22, 0.26, 0.30, 0.34, 0.38])
    if cbar_maxticks:
        cbar.locator = ticker.MaxNLocator(nbins=5)
    cbar.update_ticks()

    gls = ax.gridlines(draw_labels=True, color="grey", linewidth=0.5, alpha=0.5, linestyle='--')  # lat/lon labels
    gls.top_labels = False
    gls.right_labels = False
    gls.left_labels = add_lat_labels
    #gls.ylocator = ticker.FixedLocator([44, 45, 46])
    #gls.xlocator = ticker.FixedLocator([7, 8, 9, 10, 11])
    gls.ylabels_bottom = True
    gls.xlabel_style = {'size': 8}
    gls.ylabel_style = {'size': 8}

    ax.coastlines(linewidth=0.7)

    if add_rivers:
        ax.add_feature(cfeature.RIVERS)

    ax.set_title(filename if title is None else title, fontsize=10, fontweight='bold' if sup_title is None else 'normal')

    if plot_lat_lon_location:
        ax.plot(plot_lat_lon_location['lon'], plot_lat_lon_location['lat'], 'ro', markersize=4, transform=ccrs.PlateCarree())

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

    plot(data_xr, output_dir, file_name, sup_title)


def plot_annual_mean(col_name, data_dir, output_dir, sup_title):
    filenames = glob.glob(str(data_dir) + "/*.nc")
    data = xr.open_mfdataset(filenames, concat_dim="time", combine="nested")

    data = data.sortby('time')
    data = data.resample(time='1Y').mean(dim='time')

    for year in data.time.values:
        data_xr = data[col_name].sel(time=year)
        year_str = pd.to_datetime(year).year

        plot(data_xr, output_dir, year_str, sup_title, f'Annual mean {year_str}')


def plot_monthly_mean(version_dir, spatial_res, month):
    file_pattern = f'*-{month}-*'
    data_dir = Path(f'{version_dir}/datasets/{spatial_res}')
    col_name = "sm_" + '_'.join(spatial_res.split('_')[:2])

    filenames = glob.glob(str(data_dir) + f"/{file_pattern}.nc")
    data = xr.open_mfdataset(filenames, concat_dim="time", combine="nested")[col_name]

    data = data.mean(dim='time')

    output_dir = Path(f'{version_dir}/plots/monthly/{spatial_res}')
    output_dir.mkdir(parents=True, exist_ok=True)
    plot(data, output_dir, f'monthly_mean_{month}', None, f'Monthly mean {month}', vmin=0.1, vmax=0.3)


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
        idx = np.round(np.linspace(0, len(filenames) - 1, 10)).astype(int)  # select N evenly spaced days
        days = [filenames[i] for i in idx]
        for day in days:
            plot_daily(data_dir, output_dir, col_name, sup_title, file_name=day)

    annual = True
    if annual:
        output_dir = Path(f'{version_dir}/plots/annual/{spatial_res}')
        output_dir.mkdir(parents=True, exist_ok=True)
        plot_annual_mean(col_name, data_dir, output_dir, sup_title)


def plot_downscaling_comparison(version_dir, rescaled=False, plot_shape=False):
    cci_sm = xr.open_dataset(f'{datapath}/ESA_CCI_SM_GAPFILLED/esa_cci_sm_v9-1_gapfilled_combined.nc')

    bbox = {
        'region': 'Ebro',
        'min_lon': -4,
        'max_lon': 2,
        'min_lat': 40,
        'max_lat': 43,
    }

    cci_sm = preprocess.spatial_masking_to_bbox(cci_sm, bbox)
    min_year, max_year = 2014, 2020
    cci_sm = cci_sm.sel(time=cci_sm.time.dt.year.isin(range(min_year, max_year + 1)))
    cci_sm = cci_sm['sm'].groupby('time.month').mean(dim='time')

    data_dir = f'{version_dir}/datasets/medium_res' + ('' if rescaled else '_no_rescaling')
    filenames = glob.glob(data_dir + "/*.nc")
    cci_sm_medium = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby('time')
    cci_sm_medium = preprocess.spatial_masking_to_bbox(cci_sm_medium, bbox)
    cci_sm_medium = cci_sm_medium['sm_medium_res'].groupby('time.month').mean(dim='time')

    data_dir = f'{version_dir}/datasets/high_res' + ('' if rescaled else '_no_rescaling')
    filenames = glob.glob(data_dir + "/*.nc")
    cci_sm_high = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby('time')
    cci_sm_high = preprocess.spatial_masking_to_bbox(cci_sm_high, bbox)
    cci_sm_high = cci_sm_high['sm_high_res'].groupby('time.month').mean(dim='time')

    # plot irrigated area
    shp_path = '../../validation/irrigation_ebro/shapefiles/ir_area_EBRO.shp'
    gdf = gpd.read_file(shp_path)

    sns.set_theme(font_scale=1.1)
    for month in range(1, 13):  # Months 1 (Jan) to 12 (Dec)
        month_cci_sm = cci_sm.sel(month=month)
        month_cci_sm_medium = cci_sm_medium.sel(month=month)
        month_cci_sm_high = cci_sm_high.sel(month=month)

        fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(12, 4), subplot_kw={"projection": ccrs.PlateCarree()},
                                 constrained_layout=True)

        # Define colormap limits
        vmin, vmax = 0.1, 0.3
        cmap = "smecv_sm"

        # Function to plot each DataArray
        def plot_data(ax, data, title, left_labels=False):
            im = ax.pcolormesh(data.lon, data.lat, data, cmap=cmap)
            ax.coastlines()
            ax.set_title(title)
            gls = ax.gridlines(draw_labels=True, color="grey", linewidth=0.5, alpha=0.5, linestyle='--')  # lat/lon labels
            gls.top_labels = False
            gls.right_labels = False
            gls.left_labels = left_labels
            gls.ylabels_bottom = False

            if plot_shape:
                gdf.boundary.plot(ax=ax, edgecolor='red', linewidth=0.8, alpha=0.8, transform=ccrs.PlateCarree())

            return im

        # Plot each resolution
        im1 = plot_data(axes[0], month_cci_sm, "Coarse Resolution (0.25°)", left_labels=True)
        im2 = plot_data(axes[1], month_cci_sm_medium, "Medium Resolution (0.05°)")
        im3 = plot_data(axes[2], month_cci_sm_high, "High Resolution (0.01°)")

        fig.tight_layout()

        # Add colorbar
        cbar = fig.colorbar(im2, ax=axes, orientation="vertical", fraction=0.02, pad=0.02, shrink=0.5,
                            label="Soil Moisture [m³/m³]")
        cbar.locator = ticker.MaxNLocator(nbins=4)

        output_dir = Path(f"{version_dir}/plots/CMH/monthly_{bbox['region']}+shape-large")
        output_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_dir / f"CMH_average_{bbox['region']}_{month}.png", bbox_inches='tight', dpi=750)


def plot_HR_comparison_CCI_CGLS_SMAP(version_dir, spatial_res, var_name):
    bbox = {
        'region': 'Iberia',
        'min_lon': -10,
        'max_lon': 4,
        'min_lat': 36,
        'max_lat': 44
    }

    file_pattern = "*-08-*"

    data_dir = f'{datapath}/HR_ref_SM/SMAP_1km_ssm_d'
    filenames = glob.glob(data_dir + f"/{file_pattern}.nc")
    smap_1km = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby('time')
    smap_1km = preprocess.spatial_masking_to_bbox(smap_1km, bbox)
    smap_1km['time'] = smap_1km['time'].astype('datetime64[D]')

    data_dir = f'{datapath}/HR_ref_SM/CGLS_SSM1km'
    filenames = glob.glob(data_dir + f"/{file_pattern}.nc")
    cgls_1km = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby('time')
    cgls_1km = preprocess.spatial_masking_to_bbox(cgls_1km, bbox)

    data_dir = f'{version_dir}/datasets/{spatial_res}'
    filenames = glob.glob(data_dir + f"/{file_pattern}.nc")
    cci_sm_high = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby('time')
    cci_sm_high = preprocess.spatial_masking_to_bbox(cci_sm_high, bbox)

    smap_1km, cgls_1km, cci_sm_high = xr.align(smap_1km, cgls_1km, cci_sm_high, join='inner', exclude=["lat", "lon"])

    smap_1km_mean = smap_1km['sm'].mean(dim='time').compute()
    cgls_1km_mean = cgls_1km['sm'].mean(dim='time').compute()
    cci_sm_high_mean = cci_sm_high[var_name].mean(dim='time').compute()

    sns.set_theme(font_scale=1.1)
    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(14, 4), subplot_kw={"projection": ccrs.PlateCarree()},
                             constrained_layout=True)

    # Function to plot each DataArray
    def plot_data(ax, data, title, annotation_str, left_labels=False, cmap="GnBu"):
        im = ax.pcolormesh(data.lon, data.lat, data, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.coastlines()
        ax.set_title(title)
        gls = ax.gridlines(draw_labels=True,
                           xlocs=list(range(bbox['min_lon'] + 1, bbox['max_lon'])),
                           ylocs=list(range(bbox['min_lat'] + 1, bbox['max_lat'])),
                           color="grey", linewidth=0.5, alpha=0.5, linestyle='--')  # lat/lon labels
        gls.top_labels = False
        gls.right_labels = False
        gls.left_labels = left_labels
        gls.ylabels_bottom = False
        gls.xlabel_style = {'size': 10}
        gls.ylabel_style = {'size': 10}

        # Add annotation above subplot
        ax.text(
            0.01,  # Horizontal position (left edge)
            1.02,  # Vertical position (above subplot)
            annotation_str,
            transform=ax.transAxes,  # Use axes coordinate system
            fontsize=14,
            fontweight='bold',
            verticalalignment='bottom',  # Anchor text at bottom
            horizontalalignment='left',
            clip_on=False  # Allow text to appear outside axes
        )

        return im

    # Define colormap limits
    vmin, vmax = 0.05, 0.3
    ticks = [0.1, 0.2, 0.3, 0.4]

    # Plot each resolution
    im1 = plot_data(axes[0], cci_sm_high_mean, "CCI SM 1km", "a)", left_labels=True)
    im2 = plot_data(axes[1], smap_1km_mean, "SMAP 1km", "b)")

    cbar1 = fig.colorbar(im1, ax=axes[0], orientation="horizontal", fraction=0.1, pad=0.05, shrink=0.8,
                         label="SM [m³/m³]", ticks=ticks)
    cbar2 = fig.colorbar(im2, ax=axes[1], orientation="horizontal", fraction=0.1, pad=0.05, shrink=0.8,
                         label="SM [m³/m³]", ticks=ticks)

    vmin, vmax = 30, 90
    ticks = [30, 50, 70, 90]

    im3 = plot_data(axes[2], cgls_1km_mean, "CGLS 1km", "c)")

    cbar3 = fig.colorbar(im3, ax=axes[2], orientation="horizontal", fraction=0.1, pad=0.05, shrink=0.8,
                         label="SM [% saturation]", ticks=ticks)

    # plot irrigated area
    shp_path = '../../validation/irrigation_ebro/shapefiles/ir_area_EBRO.shp'
    gdf = gpd.read_file(shp_path)
    gdf.boundary.plot(ax=axes[0], edgecolor='red', linewidth=0.8, alpha=0.8, transform=ccrs.PlateCarree())
    gdf.boundary.plot(ax=axes[1], edgecolor='red', linewidth=0.8, alpha=0.8, transform=ccrs.PlateCarree())
    gdf.boundary.plot(ax=axes[2], edgecolor='red', linewidth=0.8, alpha=0.8, transform=ccrs.PlateCarree())

    #fig.tight_layout()

    output_dir = Path(f"{version_dir}/plots/HR_comparison")
    output_dir.mkdir(parents=True, exist_ok=True)

    fig.suptitle(f"Mean SM for epoch {file_pattern}")
    fig.savefig(output_dir / f"mean_sm_{bbox['region']}_vminmax_{file_pattern.replace('*', '')}+shape.png", bbox_inches='tight', dpi=750)

    plt.show()



def plot_esa_cci_sm_mean():
    output_dir = Path(f'{datapath}/ESA_CCI_SM_GAPFILLED/plots')
    data = xr.open_dataset(f'{datapath}/ESA_CCI_SM_GAPFILLED/esa_cci_sm_v9-2_MR_combined.nc')
    sup_title = f'ESA CCI SM (0.25°)'

    bbox = {
        'region': 'Iberia',
        'min_lon': -10,
        'max_lon': 4,
        'min_lat': 36,
        'max_lat': 44
    }
    data = preprocess.spatial_masking_to_bbox(data, bbox)

    min_year, max_year = 2014, 2020
    data = data.sel(time=data.time.dt.year.isin(range(min_year, max_year + 1)))

    # filter months
    data = data.sel(time=data.time.dt.month.isin([8]))

    data = data.sortby('time').mean(dim='time')

    data_xr = data[f'sm']
    title = f'Mean SM in August ({min_year} - {max_year})'
    filename = f'{title} {bbox["region"]} v9-2_MR vminmax Spectral'

    vmin, vmax = 0.05, 0.3

    plot(data_xr, output_dir, filename, None, "", vmin=vmin, vmax=vmax, cmap="Spectral")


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


def plot_bbox_subsets(outpath, bbox_area, subsets, info):
    # Convert to Polygons
    geometries = [
        box(s['min_lon'], s['min_lat'], s['max_lon'], s['max_lat'])
        for s in subsets
    ]
    gdf = gpd.GeoDataFrame(geometry=geometries, crs="EPSG:4326")

    # Plot
    fig, ax = plt.subplots(figsize=(10, 10))

    # Load world boundaries
    world = gpd.read_file(gpd.datasets.get_path("naturalearth_lowres"))
    # Plot world background
    world.plot(ax=ax, color="lightgrey", edgecolor="white")

    gdf.plot(ax=ax, facecolor='skyblue', edgecolor='black', alpha=0.4, linewidth=1)

    # Plot full boundary for reference
    boundary = box(bbox_area['min_lon'], bbox_area['min_lat'],
                   bbox_area['max_lon'], bbox_area['max_lat'])
    gpd.GeoSeries(boundary).plot(ax=ax, facecolor='none', edgecolor='red', linestyle='--', linewidth=2)

    # Iterate through the geometries and add text at their centroid
    for idx, geom in enumerate(gdf.geometry):
        # Calculate the center of the box
        centroid_x = geom.centroid.x
        centroid_y = geom.centroid.y

        # Add the text (idx + 1 to start numbering at 1)
        ax.text(
            centroid_x,
            centroid_y,
            str(idx + 1),
            ha='center',  # Horizontal alignment
            va='center',  # Vertical alignment
            fontsize=9,
            fontweight='bold',
            color='black',
            bbox=dict(
                boxstyle='round,pad=0.3',
                edgecolor='black',
                facecolor='white',
                alpha=0.8
            )
        )

    ax.set_title(info)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(True, linestyle=':', alpha=0.6)

    ax.set_xlim(bbox_area['min_lon'] - 1, bbox_area['max_lon'] + 1)
    ax.set_ylim(bbox_area['min_lat'] - 1, bbox_area['max_lat'] + 1)

    fig.tight_layout()
    fig.savefig(outpath / "bbox_subsets.png", bbox_inches='tight', dpi=750)


def plot_rescaling_comparison(version_dir):
    filename = "2015-08-15"
    outpath = Path(version_dir + f"/plots/rescaling_comparison/{filename}")
    outpath.mkdir(parents=True, exist_ok=True)
    data_dir = version_dir + "/datasets"
    for version in os.listdir(data_dir):
        data = xr.open_dataset(data_dir + f"/{version}/{filename}.nc")
        data = data["sm_high_res"]

        plot(data, outpath, f"{version}.png", filename, version, vmin=0.1, vmax=0.3)


def main():
    version_dir = '../../results/Iberia_v9-2_MR_1km'
    spatial_res = 'high_res_no_rescaling'
    var_name = 'sm_high_res'

    plot_esa_cci_sm_mean()
    #plot_monthly_mean(version_dir, spatial_res, month='08')
    #plot_HR_comparison_CCI_CGLS_SMAP(version_dir, spatial_res, var_name)
    #plot_downscaling_comparison(version_dir, rescaled=True, plot_shape=True)
    #plot_sm_results(version_dir, spatial_res)
    #plot_sm_coverage(version_dir, spatial_res)
    #plot_sm_timeseries(version_dir, spatial_res)


if __name__ == '__main__':
    main()
