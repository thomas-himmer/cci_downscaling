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

    subgrid = path / 'subgrids' / 'era5land_ir_area_EBRO_small_grid.nc'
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

    subgrid = path / 'subgrids' / 'era5land_ir_area_EBRO_small_grid.nc'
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


def extract_cci001_sm():
    shp_path = path / 'shapefiles' / 'ir_area_EBRO_small.shp'

    # Load shapefile and set CRS
    gdf = gpd.read_file(shp_path)
    gdf = gdf.set_crs("EPSG:4326")

    # Load dataset and set CRS
    data_dir = f'../../../results/Mediterranean_v1/datasets/high_res'
    filenames = glob.glob(data_dir + "/*.nc")
    ds = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby("time")
    ds = ds.rio.set_spatial_dims('lon', 'lat')
    ds = ds.rio.write_crs("EPSG:4326")

    # Clip dataset
    ds_clipped = ds.rio.clip(gdf.geometry, all_touched=True)

    # Save the clipped dataset
    ds_clipped.to_netcdf(path / f"cci001_clipped_{shp_path.stem}.nc")

    # compute spatial mean and save timeseries to csv
    sm_daily = xr.open_dataset(path / f"cci001_clipped_{shp_path.stem}.nc")
    sm_daily_area_mean = sm_daily['sm_high_res'].mean(dim=['lat', 'lon']).to_series()
    sm_daily_area_mean.to_csv(path / 'timeseries' / f"cci001_{shp_path.stem}_ts.csv")


def main():
    extract_cci001_sm()


if __name__ == '__main__':
    main()
