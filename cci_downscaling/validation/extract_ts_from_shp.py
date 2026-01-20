import glob
from pathlib import Path

from pygeogrids.netcdf import load_grid, save_grid
from pygeogrids.shapefile import \
    subgrid_for_shp  # needs unreleased pygeogrids version `pip install git+https://github.com/TUW-GEO/pygeogrids@master`
# from smecv_grid.grid import SMECV_Grid_v052
from pynetcf.time_series import GriddedNcOrthoMultiTs

import os
import pandas as pd
import rioxarray
import geopandas as gpd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns


path = Path(r"C:\Users\thimmer\Documents\cci_downscaling\downscaling_europe\validation\irrigation_ebro")


def create_subgrids():
    shp_path = path / 'shapefiles' / 'ir_area_EBRO_small.shp'   # requires also .shx file

    era5_path = r"M:\Datapool\ECMWF_reanalysis\02_processed\ERA5-Land\datasets\sm_precip_lai"
    grid = load_grid(os.path.join(era5_path, "grid.nc"))
    subgrid = subgrid_for_shp(grid, shp_path=str(shp_path), values=None)
    save_grid(str(path / 'subgrids' / f'era5land_{shp_path.stem}_grid.nc'), subgrid)

    grid = SMECV_Grid_v052()
    subgrid = subgrid_for_shp(grid, shp_path=str(shp_path), values=None)
    save_grid(str(path / 'subgrids' / f'cci025_{shp_path.stem}_grid.nc'), subgrid)


def extract_era5_precipitation():
    era5land_path = r"M:\Datapool\ECMWF_reanalysis\02_processed\ERA5-Land\datasets\sm_precip_lai"
    reader = GriddedNcOrthoMultiTs(era5land_path, grid=load_grid(os.path.join(era5land_path, "grid.nc")),
                                   ioclass_kws={'read_bulk': True})

    subgrid = path / 'subgrids' / 'era5land_ir_area_EBRO_grid.nc'
    irrigated_gpis = load_grid(subgrid)

    dfs = []
    for i, gpi in enumerate(irrigated_gpis.activegpis):
        print(i, len(irrigated_gpis.activegpis))
        ts = reader.read(gpi)['tp'] * 1000  # conversion to mm
        # The data at 0:00 are the accumulated rainfall from the previous day
        # see https://confluence.ecmwf.int/pages/viewpage.action?pageId=197702790
        ts = ts[ts.index.hour == 0]
        ts.index = ts.index.shift(-1, freq='D')
        ts.name = gpi
        dfs.append(ts)

    tp_daily_grid = pd.concat(dfs, axis=1)
    tp_daily_area_mean = tp_daily_grid.mean(axis=1)
    tp_daily_area_mean.to_csv(path / 'timeseries' / (subgrid.stem.replace('grid', 'precip_ts') + '.csv'))

    # monthly sum of all daily precipitation, maybe you want to keep daily
    total_precip_ebro_monthly = tp_daily_area_mean.resample('MS').sum()


def extract_era5_sm():
    era5land_path = r"M:\Datapool\ECMWF_reanalysis\02_processed\ERA5-Land\datasets\sm_precip_lai"
    reader = GriddedNcOrthoMultiTs(era5land_path, grid=load_grid(os.path.join(era5land_path, "grid.nc")),
                                   ioclass_kws={'read_bulk': True})

    subgrid = path / 'subgrids' / 'era5land_ir_area_EBRO_grid.nc'
    irrigated_gpis = load_grid(subgrid)

    dfs = []
    for i, gpi in enumerate(irrigated_gpis.activegpis):
        print(i, len(irrigated_gpis.activegpis))
        ts = reader.read(gpi)['swvl1']
        ts = ts.resample('D').mean()
        ts.name = gpi
        dfs.append(ts)

    sm_daily_grid = pd.concat(dfs, axis=1)
    sm_daily_area_mean = sm_daily_grid.mean(axis=1)
    sm_daily_area_mean.to_csv(path / 'timeseries' / (subgrid.stem.replace('grid', 'sm_ts') + '.csv'))


def extract_cci025_sm():
    cci_path = r"M:\Projects\CCIplus_Soil_Moisture\07_data\ESA_CCI_SM_v08.1_GAPFILLED\08_img2ts"
    grid = SMECV_Grid_v052()
    reader = GriddedNcOrthoMultiTs(cci_path, grid=grid, ioclass_kws={'read_bulk': True})

    subgrid = path / 'subgrids' / 'cci025_ir_area_EBRO_small_grid.nc'
    irrigated_gpis = load_grid(subgrid)

    dfs = []
    for i, gpi in enumerate(irrigated_gpis.activegpis):
        print(i, len(irrigated_gpis.activegpis))
        ts = reader.read(gpi)['sm']
        ts.name = gpi
        dfs.append(ts)

    sm_daily_grid = pd.concat(dfs, axis=1)
    sm_daily_area_mean = sm_daily_grid.mean(axis=1)
    sm_daily_area_mean.to_csv(path / 'timeseries' / (subgrid.stem.replace('grid', 'ts') + '.csv'))


def extract_HR_sm(ds_name, data_dir, data_var):
    # clip xr images to shp-file and save mean ts

    shp_path = path / 'shapefiles' / 'ir_area_EBRO_small.shp'

    # Load shapefile and set CRS
    gdf = gpd.read_file(shp_path)
    gdf = gdf.set_crs("EPSG:4326")

    # Load dataset and set CRS
    filenames = glob.glob(data_dir + "/*.nc")
    ds = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby("time")
    ds = ds.compute()
    ds = ds.rio.set_spatial_dims('lon', 'lat')
    ds = ds.rio.write_crs("EPSG:4326")

    # Clip dataset
    ds_clipped = ds.rio.clip(gdf.geometry, all_touched=True)

    # Save the clipped dataset
    ds_clipped.to_netcdf(path / f"{ds_name}_clipped_{shp_path.stem}.nc")

    # compute spatial mean and save timeseries to csv
    sm_daily = xr.open_dataset(path / f"{ds_name}_clipped_{shp_path.stem}.nc")
    sm_daily_area_mean = sm_daily[data_var].mean(dim=['lat', 'lon']).to_series()
    sm_daily_area_mean.to_csv(path / 'timeseries' / f"{ds_name}_{shp_path.stem}_ts.csv")


def plot_sm_and_precip_ts(external_axis=None, region='ir_area_EBRO_small'):
    input_dir = path / 'timeseries'  # Directory containing CSV files

    products = {
        'CCI 25km': {'file': f'cci025_{region}_ts.csv', 'type': 'sm', 'color': 'lightgreen'},
        'CCI 1km': {'file': f'cci001v9-1_{region}_ts.csv', 'type': 'sm', 'color': 'seagreen'},
        #'SMAP 1km': {'file': f'smap_{region}_ts.csv', 'type': 'sm', 'color': 'cornflowerblue'},
        #'CGLS 1km [%]': {'file': f'cgls_{region}_ts.csv', 'type': 'sm', 'color': 'navy'},
        'ERA5-Land SM': {'file': f'era5land_{region}_sm_ts.csv', 'type': 'sm', 'color': 'lightcoral'},
        'ERA5-Land TP': {'file': f'era5land_{region}_precip_ts.csv', 'type': 'precip'},
    }
    start_date = '2015-01-01'  # Start of common period
    end_date = '2020-12-31'  # End of common period
    output_file = f'{region}_{start_date}-{end_date}_sm+tp_10D_cci9-1.png'  # Output figure filename
    output_path = path / 'plots' / output_file

    # Read and process specified files
    all_data = {}
    for display_name, product_info in products.items():
        file_path = input_dir / product_info['file']
        data_type = product_info['type']

        if not file_path.exists():
            print(f"Warning: File not found - {file_path}. Skipping.")
            continue

        # Read CSV with datetime parsing
        df = pd.read_csv(
            file_path,
            index_col=0,  # First column is index
            parse_dates=True,  # Parse index as dates
        )

        # Validate data format
        if len(df.columns) != 1:
            print(f"Warning: {file_path.name} has {len(df.columns)} columns. Using first column.")

        # Extract data series and filter to common period
        series = df.iloc[:, 0]
        filtered = series.loc[start_date:end_date]

        # Resample to monthly frequency
        if data_type == 'sm':
            monthly = filtered.resample('10D').mean()  # Monthly start, mean value
        elif data_type == 'precip':
            monthly = filtered.resample('10D').sum()  # Monthly start, cumulative sum

        # Store in dictionary
        all_data[display_name] = {
            'data': monthly,
            'type': data_type
        }

    sns.set_theme(font_scale=1.1)

    if external_axis is None:
        fig, ax1 = plt.subplots(figsize=(14, 8))
    else:
        ax1 = external_axis


    # Plot soil moisture timeseries (left axis)
    for name, data_info in all_data.items():
        if data_info['type'] == 'sm':
            if name == 'CGLS 1km [%]':
                # plot CGLS SSM with separate axes
                ax1_twin = ax1.twinx()
                ax1_twin.grid(visible=False)
                ax1_twin.plot(data_info['data'].index, data_info['data'].values,
                              label=name, alpha=0.6, linewidth=1.5, color=products[name]['color'])
                # Configure twin axis
                ax1_twin.grid(visible=False)
                ax1_twin.set_ylabel('SM [% saturation]', color=products[name]['color'])
                ax1_twin.tick_params(axis='y', labelcolor='navy', labelsize=10)
                #ax1_twin.set_yticks([10, 35, 55, 75])
                ax1_twin.set_ylim(0, 100)  # Percentage range
                # Add CGLS to legend
                ax1.plot([], [], alpha=0.9, color=products[name]['color'], linewidth=1.5, label=name)
            else:
                ax1.plot(data_info['data'].index, data_info['data'].values,
                         label=name, alpha=0.9, linewidth=1.5, color=products[name]['color'])

    # Format left axis (soil moisture)
    ax1.set_title('SM and Precipitation timeseries for irrigated area')
    ax1.set_ylabel('SM [m³/m³]')
    #ax1.set_ylim(0, 0.4)
    #ax1.set_yticks([0.1, 0.2, 0.3])
    ax1.grid(True, alpha=0.5)

    # Plot precipitation as bar chart
    precip_data = None
    for name, data_info in all_data.items():
        if data_info['type'] == 'precip':
            # Create second axis for precipitation
            ax2 = ax1.twinx()
            ax2.grid(visible=False)
            # Bar plot with reduced bar width and gap between bars
            precip_data = data_info['data']
            ax2.bar(precip_data.index, precip_data.values, width=9,
                    alpha=0.5, color='gray', label=name)

            # Format right axis (precipitation)
            ax2.set_ylabel('Total Precipitation [mm]', color='gray', labelpad=30)
            ax2.tick_params(axis='y', labelcolor='gray', labelsize=10)
            ax2.set_yticks([10, 30, 50, 65, 85])
            # Add precipitation to legend
            ax1.plot([], [], alpha=0.5, color='gray', linewidth=10, label='Precip.')

    # Set date formatting
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    ax1.xaxis.set_minor_locator(mdates.MonthLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax1.set_xlim(pd.to_datetime(start_date), pd.to_datetime(end_date))

    # Combine legends from both axes
    lines1, labels1 = ax1.get_legend_handles_labels()
    ax1.legend(lines1, labels1, loc='upper left', frameon=True, ncol=len(products), fontsize=10.5)

    if external_axis is None:
        # Adjust layout
        fig.tight_layout()

        # Save figure
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {output_path}")

        # Optional: Display plot
        plt.show()


def main():
    plot_sm_and_precip_ts()

    #extract_HR_sm('cci001v9-1', '../../../results/Ebro_v0_v9-1_combined/datasets/high_res_no_rescaling', 'sm_high_res')


if __name__ == '__main__':
    main()
