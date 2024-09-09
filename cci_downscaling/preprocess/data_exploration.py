import glob
from pathlib import Path
import xarray as xr

from cci_downscaling import reader
from cci_downscaling.plotting import plot


datapath = Path('../../../datasets')
output_dir = Path(f'{datapath}/LST/plots')

bbox = {
        'region': 'Ebro',
        'min_lon': -6,
        'max_lon': 3.5,
        'min_lat': 40,
        'max_lat': 44
    }

def plot_mean_lst(lst, obs_time):
    lst_mean = lst.mean(dim='time')

    min_year = lst.time.dt.year.min().values
    max_year = lst.time.dt.year.max().values

    plot(
        lst_mean,
        output_dir, f"lst_mean_{bbox['region']}_{obs_time}",
        None, f'MODIS ({obs_time}) LST {min_year} - {max_year} mean', cbar_title='LST [K]'
    )


def plot_coverage(lst, obs_time):
    coverage = lst.notnull().sum(dim='time') / len(lst.time) * 100

    min_year = lst.time.dt.year.min().values
    max_year = lst.time.dt.year.max().values

    plot(
        coverage,
        output_dir, f"lst_coverage_{bbox['region']}_{obs_time}",
        None, f'MODIS ({obs_time}) LST {min_year} - {max_year} DATA COVERAGE', cbar_title='DATA COVERAGE [%]',
        cbar_maxticks=False
    )


if __name__ == '__main__':
    lst_dataset = 'esacci.LST.day.L3C.LST.MODIS.Terra.MODIST.3-00.NIGHT'
    filenames_lst = glob.glob(f"{datapath}/LST/{lst_dataset}/{bbox['region']}/*.nc")
    lst_xr = xr.open_mfdataset(filenames_lst, preprocess=reader.add_time_dim_lst, concat_dim="time", combine="nested")

    lst_xr = lst_xr.lst
    obs_time = lst_dataset.split('.')[-1].lower()


    plot_coverage(lst_xr, obs_time)
    plot_mean_lst(lst_xr, obs_time)
