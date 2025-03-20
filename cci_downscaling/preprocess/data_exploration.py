import glob
from pathlib import Path
import xarray as xr
import cmocean.cm as cmo
import seaborn as sns

from cci_downscaling import reader
from cci_downscaling.plotting import plot
from cci_downscaling.preprocess import preprocess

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
        None, f'MODIS ({obs_time}) LST {min_year} - {max_year} mean', cbar_title='LST [K]',
        cmap=cmo.balance if obs_time == 'flux' else cmo.thermal
    )


def plot_mean_ndvi():
    ndvi_dataset = 'NDVI_Copernicus_1km_ts_interp_noext.nc'
    ndvi_xr = xr.open_dataset(datapath / 'NDVI' / ndvi_dataset)

    ndvi_xr = preprocess.spatial_masking_to_bbox(ndvi_xr, bbox)

    ndvi_mean = ndvi_xr["ndvi"].mean(dim='time')

    min_year = ndvi_xr.time.dt.year.min().values
    max_year = ndvi_xr.time.dt.year.max().values

    plot(
        ndvi_mean,
        output_dir, f"ndvi_mean_{bbox['region']}",
        None, f'Copernicus NDVI {min_year} - {max_year} mean', cbar_title='NDVI [-]',
        cmap=cmo.algae
    )


def plot_lst_coverage(lst, obs_time):
    coverage = lst.notnull().sum(dim='time') / len(lst.time) * 100

    min_year = lst.time.dt.year.min().values
    max_year = lst.time.dt.year.max().values

    plot(
        coverage,
        output_dir, f"lst_coverage_{bbox['region']}_{obs_time}",
        None, f'MODIS ({obs_time}) LST {min_year} - {max_year} DATA COVERAGE', cbar_title='DATA COVERAGE [%]',
        cbar_maxticks=False,
        cmap='inferno'
    )


def plot_sm_coverage():
    filename = 'cci_coverage_europe_2015-01-01_2018-12-31'
    out_dir = datapath / 'ESA_CCI_SM_GAPFILLED' / 'coverage'
    coverage = xr.open_dataset(out_dir / f'{filename}.nc')

    start, end = [s[:4] for s in filename.split('_')[-2:]]

    plot(
        coverage.rel_coverage,
        out_dir, filename,
        None,
        f'Percent of days with valid observations before gap-filling ({start}-{end})',
        cbar_title='Relative coverage [%]',
        cmap='cividis',
        vmin=0, vmax=100
    )


def plot_ndvi_correlation(lst_xr, obs_time):
    out_file = output_dir / 'lst-ndvi_corr.nc'
    if out_file.is_file():
        corr = xr.open_dataset(out_file).to_dataarray()
    else:
        ndvi_dataset = 'NDVI_Copernicus_1km_ts_interp_noext.nc'
        ndvi_xr = xr.open_dataset(datapath / 'NDVI' / ndvi_dataset)

        ndvi_xr = preprocess.spatial_masking_to_bbox(ndvi_xr, bbox)

        lat_001, lon_001 = reader.get_coords_range(bbox, 0.01)
        ndvi_xr = ndvi_xr.interp(lat=lat_001, lon=lon_001)
        lst_xr = lst_xr.interp(lat=lat_001, lon=lon_001)

        ndvi_xr = preprocess.get_daily_observations(ndvi_xr["ndvi"])

        # temporal masking NDVI to LST
        tmin = max(ndvi_xr.time[0].values, lst_xr.time[0].values)
        tmax = min(ndvi_xr.time[-1].values, lst_xr.time[-1].values)
        ndvi_xr = ndvi_xr.loc[dict(time=slice(tmin, tmax))]

        corr = xr.corr(lst_xr, ndvi_xr, dim='time')
        corr.to_netcdf(output_dir / 'lst-ndvi_corr.nc')

    cmap = 'Spectral'
    plot(
        corr,
        output_dir, f"lst-ndvi_corr_{bbox['region']}_{cmap}",
        None, f'CORRELATION between MODIS ({obs_time}) LST and NDVI', cbar_title='Pearson correlation [-]',
        cbar_maxticks=False,
        cmap=cmap
    )


def explore_lst_ndvi():
    lst_dataset = 'seamless_1km_Ebro_daytime_LST_2015-2018'
    filenames_lst = glob.glob(f"{datapath}/LST/gapfilled/{lst_dataset}/*.nc")
    lst_xr = xr.open_mfdataset(filenames_lst, preprocess=reader.add_time_dim_lst, concat_dim="time", combine="nested")

    lst_xr = lst_xr.lst
    obs_time = 'day'

    plot_lst_coverage(lst_xr, obs_time)
    plot_mean_lst(lst_xr, obs_time)
    plot_mean_ndvi()
    plot_ndvi_correlation(lst_xr, obs_time)


if __name__ == '__main__':
    sns.set_theme()
    explore_lst_ndvi()
