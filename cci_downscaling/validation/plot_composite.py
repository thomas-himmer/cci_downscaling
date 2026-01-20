import glob
import os
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import seaborn as sns
import cartopy.crs as ccrs
import geopandas as gpd
import pandas as pd
import xarray as xr

from cci_downscaling.plotting import smecv_sm
from cci_downscaling.preprocess import preprocess
from cci_downscaling.validation.extract_ts_from_shp import plot_sm_and_precip_ts
from cci_downscaling.validation.ismn_validation import get_nearest_station_ts

datapath = os.path.join("../../..", "datasets")


def plot_composite(version_dir, filename, bbox, shp_region, xr_dict, ts_dict, ismn_lon, ismn_lat, plot_insitu=True):
    """
    Creates a composite plot with
        1) image comparison of 3 products (CCI, SMAP, CGLS)
        2) timeseries comparison for shapefile (SM and precipitation)
        3) timeseries comparison for in-situ station
    """
    
    # Create figure with GridSpec
    fig = plt.figure(figsize=(11, 15))
    gs = gridspec.GridSpec(3, 3, figure=fig, wspace=0, hspace=0.3)

    # First row: 3 equally large subplots
    ax1 = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())  # a)
    ax2 = fig.add_subplot(gs[0, 1], projection=ccrs.PlateCarree())  # b)
    ax3 = fig.add_subplot(gs[0, 2], projection=ccrs.PlateCarree())  # c)

    # Second row: one subplot spanning the entire width
    ax4 = fig.add_subplot(gs[1, :])  # d)
    
    def annotate(ax, annotation_str):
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

    annotate(ax4, "d)")

    # Function to plot each DataArray
    def plot_data(ax, data, title, annotation_str, left_labels=False, cmap="smecv_sm"):
        im = ax.pcolormesh(data.lon, data.lat, data, cmap=cmap, vmin=vmin, vmax=vmax, transform=ccrs.PlateCarree())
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

        annotate(ax, annotation_str)

        if plot_insitu:
            ax.plot(ismn_lon, ismn_lat, 'ro', markersize=4, transform=ccrs.PlateCarree())

        return im

    # Define colormap limits
    vmin, vmax = 0.1, 0.3
    ticks = [0.1, 0.2, 0.3]

    # Plot each xarray image
    im1 = plot_data(ax1, xr_dict['cci_sm_high'], "CCI SM 1km", "a)", left_labels=True)
    im2 = plot_data(ax2, xr_dict['smap_1km'], "SMAP 1km", "b)")

    cbar1 = fig.colorbar(im1, ax=ax1, orientation="horizontal", fraction=0.1, pad=0.1, shrink=0.8,
                         label="SM [m³/m³]", ticks=ticks)
    cbar2 = fig.colorbar(im2, ax=ax2, orientation="horizontal", fraction=0.1, pad=0.1, shrink=0.8,
                         label="SM [m³/m³]", ticks=ticks)

    vmin, vmax = 30, 90
    ticks = [30, 50, 70, 90]

    im3 = plot_data(ax3, xr_dict['cgls_1km'], "CGLS 1km", "c)")

    cbar3 = fig.colorbar(im3, ax=ax3, orientation="horizontal", fraction=0.1, pad=0.1, shrink=0.8,
                         label="SM [% saturation]", ticks=ticks)

    # plot irrigated area
    shp_path = f'../../../validation/irrigation_ebro/shapefiles/{shp_region}.shp'
    gdf = gpd.read_file(shp_path)
    gdf.boundary.plot(ax=ax1, edgecolor='red', linewidth=0.8, alpha=0.8, transform=ccrs.PlateCarree())
    gdf.boundary.plot(ax=ax2, edgecolor='red', linewidth=0.8, alpha=0.8, transform=ccrs.PlateCarree())
    gdf.boundary.plot(ax=ax3, edgecolor='red', linewidth=0.8, alpha=0.8, transform=ccrs.PlateCarree())

    # ---------- plot timeseries over shapefile region ----------
    plot_sm_and_precip_ts(ax4, shp_region)

    # ---------- plot timeseries at in-situ station ----------
    if plot_insitu:
        # Third row: one subplot spanning the entire width
        ax5 = fig.add_subplot(gs[2, :])  # e)
        annotate(ax5, "e)")

        cci_sm_line, = ax5.plot(ts_dict['cci_sm'].time, ts_dict['cci_sm'], label='CCI 25km', color='lightgreen', linewidth=1.2)
        cci_sm_ds_line, = ax5.plot(ts_dict['cci_sm_ds'].time, ts_dict['cci_sm_ds'], label='CCI 1km', color='seagreen', linewidth=1.2)
        smap_line, = ax5.plot(ts_dict['smap'].time, ts_dict['smap'], ".", label='SMAP 1km', color='cornflowerblue', markersize=3)
        ismn_line, = ax5.plot(ts_dict['ismn'].time, ts_dict['ismn'], label='in-situ', color='lightcoral', linewidth=1.2, linestyle='--')

        ax5.set_ylabel('SM [m³/m³]')
        ax5.set_ylim(0, 0.4)
        ax5.set_yticks([0.1, 0.2, 0.3])
        ax5.grid(True, alpha=0.5)

        # plot CGLS SSM with separate axes
        ax5_twin = ax5.twinx()
        cgls_line, = ax5_twin.plot(ts_dict['cgls'].time, ts_dict['cgls'], ".", label='CGLS 1km [%]', color='navy', markersize=3)
        ax5_twin.grid(visible=False)

        # Configure twin axis
        ax5_twin.set_ylabel('SM [% saturation]', color='navy')
        ax5_twin.tick_params(axis='y', labelcolor='navy', labelsize=10)
        ax5_twin.set_ylim(0, 100)  # Percentage range

        # Adding labels and title
        ax5.set_title(f'SM timeseries at in-situ station ({ismn_lat:.2f}°N, {ismn_lon:.2f}°E)')

        lines = [cci_sm_line, cci_sm_ds_line, smap_line, cgls_line, ismn_line]
        labels = [line.get_label() for line in lines]
        leg = ax5.legend(lines, labels, loc='upper left', frameon=True, ncol=5, fontsize=10.5)
        for line in leg.get_lines():
            line.set_linewidth(2.5)
            line.set_markersize(6)

    # Adjust the overall layout
    plt.show()

    output_dir = Path(f"{version_dir}/plots/composite")
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / filename, bbox_inches='tight', dpi=750)


def main():
    version_dir = '../../../results/Ebro_v0_v9-1_combined'

    bbox = {
        'region': 'Ebro',
        'min_lon': -4,
        'max_lon': 2,
        'min_lat': 40,
        'max_lat': 43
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

    data_dir = f'{version_dir}/datasets/high_res_no_rescaling'
    filenames = glob.glob(data_dir + f"/{file_pattern}.nc")
    cci_sm_high = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby('time')
    cci_sm_high = preprocess.spatial_masking_to_bbox(cci_sm_high, bbox)

    smap_1km, cgls_1km, cci_sm_high = xr.align(smap_1km, cgls_1km, cci_sm_high, join='inner', exclude=["lat", "lon"])

    smap_1km_mean = smap_1km['sm'].mean(dim='time').compute()
    cgls_1km_mean = cgls_1km['sm'].mean(dim='time').compute()
    cci_sm_high_mean = cci_sm_high['sm_high_res'].mean(dim='time').compute()

    xr_dict = {
        'smap_1km': smap_1km_mean,
        'cgls_1km': cgls_1km_mean,
        'cci_sm_high': cci_sm_high_mean,
    }

    shp_region = 'ir_area_EBRO_small'

    # where to extract ts:
    #lon, lat = -5.38049, 41.26504  # Carretoro
    # lon, lat = 1.0196, 42.218   # Pessonada
    lon, lat = -0.8056, 42.30873   # Aguero
    # lon, lat = -5.38049, 41.26504   # Carretoro
    #lon, lat = -0.72168, 41.78263   # Penaflor
    # lon, lat = 0.8939, 42.2112   # SerradeCostaAmpla
    #lon, lat = 0.9255, 42.1554   # CamidelsNerets
    # lon, lat = 1.1244, 42.42841  # BatlliudeSort

    ismn_path = Path(f'../../../datasets/ISMN/v20240314')
    lon, lat, ismn_ts, sensor_id = get_nearest_station_ts(lon, lat, ismn_path)

    # resample ismn_ts to daily
    ismn_ts = ismn_ts.resample('D').mean()
    ismn_ts.index.rename(name='time', inplace=True)

    cci_sm = xr.open_dataset(f'{datapath}/ESA_CCI_SM_GAPFILLED/esa_cci_sm_v9-1_gapfilled_combined.nc')
    min_year, max_year = 2015, 2020
    cci_sm = cci_sm.sel(time=cci_sm.time.dt.year.isin(range(min_year, max_year + 1)))

    cci_sm_ts = cci_sm.sel(lat=lat, lon=lon, method='nearest')['sm']
    cci_sm_ds_ts = cci_sm_high.sel(lat=lat, lon=lon, method='nearest')['sm_high_res']
    smap_ts = smap_1km.sel(lat=lat, lon=lon, method='nearest')['sm']
    cgls_ts = cgls_1km.sel(lat=lat, lon=lon, method='nearest')['sm']

    # align time series to overlapping data

    cci_sm_ts, cci_sm_ds_ts, smap_ts, cgls_ts, ismn_ts = xr.align(cci_sm_ts, cci_sm_ds_ts, smap_ts, cgls_ts,
                                                                  ismn_ts.to_xarray(), join="inner")

    ts_dict = {
        'cci_sm': cci_sm_ts,
        'cci_sm_ds': cci_sm_ds_ts,
        'smap': smap_ts,
        'cgls': cgls_ts,
        'ismn': ismn_ts,
    }

    filename = f"{bbox['region']}_{shp_region}_{file_pattern.replace('*', '')}_{min_year}-{max_year}"

    plot_composite(version_dir, filename, bbox, shp_region, xr_dict, ts_dict, ismn_lon=lon, ismn_lat=lat, plot_insitu=True)


if __name__ == '__main__':
    main()