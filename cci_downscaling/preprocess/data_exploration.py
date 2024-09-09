import glob
from pathlib import Path
import xarray as xr
import seaborn as sns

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

def plot_mean_lst(lst):
    lst_mean = lst.mean(dim='time')

    min_year = lst.time.dt.year.min().values
    max_year = lst.time.dt.year.max().values

    plot(
        lst_mean,
        output_dir, f"lst_mean_{bbox['region']}",
        None, f'MODIS (night) LST {min_year} - {max_year} mean', cbar_title='LST [K]'
    )


def plot_missing_data_heatmap(lst):
    missing_data = lst.isnull()
    heatmap = sns.heatmap(missing_data, cbar=False)
    fig = heatmap.get_figure()
    fig.savefig(output_dir / "heatmap.png")


if __name__ == '__main__':
    lst_dataset = 'esacci.LST.day.L3C.LST.MODIS.Terra.MODIST.3-00.NIGHT'
    filenames_lst = glob.glob(f"{datapath}/LST/{lst_dataset}/{bbox['region']}/*.nc")
    lst_xr = xr.open_mfdataset(filenames_lst, preprocess=reader.add_time_dim_lst, concat_dim="time", combine="nested")

    lst_xr = lst_xr.lst

    plot_mean_lst(lst_xr)
