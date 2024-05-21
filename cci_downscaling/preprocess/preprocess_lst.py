from esa_climate_toolbox.core import list_ecv_datasets
from xcube.core.store import new_data_store
from pathlib import Path

datapath = Path('../../../datasets/LST')


def list_datasets():
    lst_datasets = list_ecv_datasets('LST')
    sensor = 'SLSTR'
    lst_datasets_for_sensor = [x for x in lst_datasets if sensor in x[0].upper()]
    print(*lst_datasets_for_sensor, sep='\n')


def subset_dataset(dataset_id, bbox):
    cci_store = new_data_store('esa-cci')
    cci_store.describe_data(dataset_id)

    bbox = (bbox['min_lon'], bbox['min_lat'], bbox['max_lon'], bbox['max_lat'])

    parameters = cci_store.get_open_data_params_schema(dataset_id)
    print(*parameters.properties, sep='\n')

    cube = cci_store.open_data(
        dataset_id,
        variable_names=['lst'],
        bbox=bbox,
        # time_range=['2016-01-01', '2020-12-31']
    )

    return cube


def load_subset_save_dataset():
    dataset_id = 'esacci.LST.day.L3C.LST.SLSTR.Sentinel-3A.SLSTRA.3-00.DAY'
    bbox = {
        'region': 'Po',
        'min_lon': 6,
        'max_lon': 12,
        'min_lat': 43,
        'max_lat': 47
    }
    cube = subset_dataset(dataset_id, bbox)

    outpath = datapath / dataset_id / bbox['region']
    outpath.mkdir(parents=True, exist_ok=True)

    date = '2016-01-01'
    cube.lst.sel(time=date, method='nearest').to_netcdf(outpath / f'{date}.nc')


def main():
    # list_datasets()
    load_subset_save_dataset()


if __name__ == '__main__':
    main()
