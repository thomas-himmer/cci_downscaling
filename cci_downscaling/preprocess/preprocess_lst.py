import datetime
import glob
import os

from esa_climate_toolbox.core import list_ecv_datasets
from xcube.core.store import new_data_store
from pathlib import Path
import pandas as pd
import xarray as xr
from osgeo import gdal

from cci_downscaling import reader

datapath = Path('../../../datasets/LST')


def list_datasets():
    lst_datasets = list_ecv_datasets('LST')
    sensor = 'MODIS'
    lst_datasets_for_sensor = [x for x in lst_datasets if sensor in x[0].upper()]
    print(*lst_datasets_for_sensor, sep='\n')


def subset_dataset(dataset_id, bbox, time_range):
    cci_store = new_data_store('esa-cci')
    cci_store.describe_data(dataset_id)

    bbox = (bbox['min_lon'], bbox['min_lat'], bbox['max_lon'], bbox['max_lat'])

    cube = cci_store.open_data(
        dataset_id,
        variable_names=['lst'],
        bbox=bbox,
        time_range=time_range,
    )

    return cube


def load_subset_save_dataset():
    MODIS = 'esacci.LST.day.L3C.LST.MODIS.Terra.MODIST.3-00.DAY'
    SLSTR = 'esacci.LST.day.L3C.LST.SLSTR.Sentinel-3A.SLSTRA.3-00.DAY'

    dataset_id = MODIS
    time_range = ['2015-01-01', '2018-12-31']

    bbox = {
        'region': 'Ebro',
        'min_lon': -6,
        'max_lon': 3.5,
        'min_lat': 40,
        'max_lat': 44
    }

    cube = subset_dataset(dataset_id, bbox, time_range)

    outpath = datapath / dataset_id / bbox['region']
    outpath.mkdir(parents=True, exist_ok=True)

    for date in cube.lst.time.values:
        try:
            lst_daily = cube.lst.sel(time=date).compute()
            lst_daily.to_netcdf(outpath / f'{pd.to_datetime(date).strftime("%Y-%m-%d")}.nc')
        except Exception as e:
            print(e)


def compute_day_night_flux():
    region = 'Ebro'
    dataset_id = 'esacci.LST.day.L3C.LST.MODIS.Terra.MODIST.3-00.'

    filenames_lst_day = glob.glob(f"{datapath}/{dataset_id}DAY/{region}/*.nc")
    filenames_lst_night = glob.glob(f"{datapath}/{dataset_id}NIGHT/{region}/*.nc")

    lst_xr_day = xr.open_mfdataset(filenames_lst_day,
                                   preprocess=reader.add_time_dim_lst, concat_dim="time", combine="nested")
    lst_xr_night = xr.open_mfdataset(filenames_lst_night,
                                     preprocess=reader.add_time_dim_lst, concat_dim="time", combine="nested")

    lst_xr_flux = lst_xr_day - lst_xr_night

    outpath = datapath / (dataset_id + 'FLUX') / region
    outpath.mkdir(parents=True, exist_ok=True)

    for date in lst_xr_flux.lst.time.values:
        try:
            lst_daily = lst_xr_flux.lst.sel(time=date).compute()
            lst_daily.to_netcdf(outpath / f'{pd.to_datetime(date).strftime("%Y-%m-%d")}.nc')
        except Exception as e:
            print(e)


def preprocess_gapfilled_lst():
    bbox = {
        'region': 'Po',
        'min_lon': 6,
        'max_lon': 12,
        'min_lat': 43,
        'max_lat': 47
    }
    bb_coarse = (bbox['min_lon'] - 2, bbox['max_lat'] + 2, bbox['max_lon'] + 2, bbox['min_lat'] - 2)
    bb_exact = (bbox['min_lon'], bbox['max_lat'], bbox['max_lon'], bbox['min_lat'])

    min_year, max_year = 2015, 2018

    outpath = datapath / 'gapfilled' / f'seamless_1km_{bbox["region"]}_daytime_LST_{min_year}-{max_year}'
    outpath.mkdir(parents=True, exist_ok=True)

    for year_path in range(min_year, max_year + 1):
        inpath = datapath / 'gapfilled' / f'seamless_1km_global_daytime_LST_{year_path}'

        filepaths = glob.glob(f"{inpath}/*.tif")

        for filepath in filepaths:
            filename = Path(filepath).stem
            year, doy = filename[6:].split('_')
            date = datetime.datetime(int(year), 1, 1) + datetime.timedelta(int(doy) - 1)
            date_str = date.strftime("%Y-%m-%d")

            cropped = outpath / f'{date_str}_cropped.tif'

            ds = gdal.Translate(cropped, filepath, projWin=bb_coarse, projWinSRS="+proj=longlat +datum=WGS84 +no_defs")
            del ds

            warped = outpath / f'{date_str}_warped.tif'

            ds = gdal.Warp(warped, cropped, dstSRS="+proj=longlat +datum=WGS84 +no_defs")
            del ds

            converted = outpath / f'{date_str}_converted.nc'

            ds = gdal.Translate(converted, warped, projWin=bb_exact, format='NetCDF')
            del ds

            with xr.open_dataset(converted) as ds:
                ds = ds.rename({'Band1': 'lst'})
                ds['lst'] = ds['lst'] / 10 + 273.15  # adjust unit to kelvin (original data is in 0.1°C)
                ds['lst'] = ds['lst'].assign_attrs(units="Kelvin", long_name="Land surface temperature")
                ds.to_netcdf(outpath / f'{date_str}.nc')

            os.remove(cropped)
            os.remove(warped)
            os.remove(converted)

            print(date_str)


def crop_gapfilled_lst_to_europe():
    bbox = {
        'region': 'Europe',
        'min_lon': -11,
        'max_lon': 40,
        'min_lat': 35,
        'max_lat': 72
    }
    bb_coarse = (bbox['min_lon'] - 2, bbox['max_lat'] + 2, bbox['max_lon'] + 2, bbox['min_lat'] - 2)

    inpath = datapath / 'gapfilled' / 'seamless_1km_global_daytime_LST_2018'
    outpath = Path(str(inpath).replace('global', bbox['region']))
    outpath.mkdir(parents=True, exist_ok=True)

    filepaths = glob.glob(f"{inpath}/*.tif")

    for filepath in filepaths:
        filename = Path(filepath).stem
        cropped = outpath / f'{filename}.tif'

        ds = gdal.Translate(cropped, filepath, projWin=bb_coarse, projWinSRS="+proj=longlat +datum=WGS84 +no_defs")
        del ds

        print(filename)


def main():
    preprocess_gapfilled_lst()


if __name__ == '__main__':
    main()
