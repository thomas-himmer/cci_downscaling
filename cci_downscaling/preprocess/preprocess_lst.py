from esa_climate_toolbox.core import list_ecv_datasets
from xcube.core.store import new_data_store
from pathlib import Path
import pandas as pd
import xarray as xr
import traceback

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

    parameters = cci_store.get_open_data_params_schema(dataset_id)
    print(*parameters.properties, sep='\n')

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
    bbox = {
        'region': 'Po',
        'min_lon': 6,
        'max_lon': 12,
        'min_lat': 43,
        'max_lat': 47
    }
    time_range = ['2015-01-01', '2018-12-31']

    cube = subset_dataset(dataset_id, bbox, time_range)

    outpath = datapath / dataset_id / bbox['region']
    outpath.mkdir(parents=True, exist_ok=True)

    for date in cube.lst.time.values:
        try:
            lst_daily = cube.lst.sel(time=date).compute()

            """
            lst_xr = xr.Dataset({"lst": xr.DataArray(
                data=lst_daily,
                dims=["lat", "lon"],
                coords={"lat": lst_daily.lat,
                        "lon": lst_daily.lon})})
            """

            lst_daily.to_netcdf(outpath / f'{pd.to_datetime(date).strftime("%Y-%m-%d")}.nc')
        except Exception as e:
            print(e)
            print(traceback.format_exc())


def main():
    # list_datasets()
    load_subset_save_dataset()


if __name__ == '__main__':
    main()
