import glob
import itertools
import os

import numpy as np
import xarray as xr
import seaborn as sns
from pathlib import Path

from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error

from cci_downscaling import reader
from cci_downscaling.plotting import plot
from cci_downscaling.preprocess import preprocess

datapath = os.path.join("../../..", "datasets")


def plot_ts_metrics_downscaled_mean_with_coarse(version_dir, spatial_res):
    data_dir = f'{version_dir}/datasets/{spatial_res}'
    filenames = glob.glob(data_dir + "/*.nc")

    cci_sm_downscaled = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby('time')
    cci_sm = xr.open_dataset(f'{datapath}/ESA_CCI_SM_GAPFILLED/esa_cci_sm_gapfilled.nc')

    coarse_res = 0.25
    downscaled_res = 0.01 if spatial_res == 'high_res' else 0.05

    bbox = {
        'min_lon': min(cci_sm_downscaled.lon.values),
        'max_lon': max(cci_sm_downscaled.lon.values) + downscaled_res,
        'min_lat': min(cci_sm_downscaled.lat.values),
        'max_lat': max(cci_sm_downscaled.lat.values) + downscaled_res
    }

    cci_sm_downscaled = cci_sm_downscaled[f'sm_{spatial_res}'].compute()
    cci_sm = preprocess.spatial_masking_to_bbox(cci_sm, bbox)['sm'].compute()

    lat_025, lon_025 = reader.get_coords_range(bbox, 0.25)
    lat_001, lon_001 = reader.get_coords_range(bbox, 0.01)
    cci_sm = cci_sm.interp(lat=lat_025, lon=lon_025)
    cci_sm_downscaled = cci_sm_downscaled.interp(lat=lat_001, lon=lon_001)

    metrics_xr = xr.Dataset({
        "corr": xr.DataArray(
            data=np.nan,
            dims=["lat", "lon"],
            coords={"lat": cci_sm.lat.values,
                    "lon": cci_sm.lon.values}
        ),
        "rmse": xr.DataArray(
            data=np.nan,
            dims=["lat", "lon"],
            coords={"lat": cci_sm.lat.values,
                    "lon": cci_sm.lon.values}
        )
    })

    lat_lon_pairs = itertools.product(lat_025, lon_025)

    for lat, lon in lat_lon_pairs:
        ts_coarse = cci_sm.sel(lat=lat, lon=lon, method='nearest')
        ts_downscaled_mean = preprocess.spatial_masking_to_bbox(
            cci_sm_downscaled,
            {'min_lon': lon, 'max_lon': lon + coarse_res, 'min_lat': lat, 'max_lat': lat + coarse_res}
        ).mean(dim=['lat', 'lon'])

        # align time series to overlapping data
        ts_coarse, ts_downscaled_mean = xr.align(ts_coarse, ts_downscaled_mean.dropna('time'), join="inner")
        try:
            if ts_downscaled_mean.size > 0:
                corr = pearsonr(ts_coarse, ts_downscaled_mean)[0]
                rmse = mean_squared_error(ts_coarse, ts_downscaled_mean, squared=False)
            else:
                print(f'Empty timeseries at {lat}, {lon}')
                continue
        except Exception as e:
            print(f'Error at {lat}, {lon}:')
            print(e)
            continue

        metrics_xr['corr'].loc[lat, lon] = corr
        metrics_xr['rmse'].loc[lat, lon] = rmse

        print(f'{lat}, {lon}')

    output_dir = Path(f'{version_dir}/plots/Timeseries')
    output_dir.mkdir(parents=True, exist_ok=True)

    plot(
        metrics_xr['corr'], output_dir, f'corr_{spatial_res}',
        None, f'Correlation between {spatial_res} and coarse SM',
        cbar_title='Pearson R', cmap='viridis'
    )
    plot(
        metrics_xr['rmse'], output_dir, f'rmse_{spatial_res}',
        None, f'RMSE between {spatial_res} and coarse SM',
        cbar_title='RMSE', cbar_reversed=True, cmap='viridis'
    )


def plot_ts_metrics_downscaled_pixel_with_coarse(version_dir, spatial_res):
    data_dir = f'{version_dir}/datasets/{spatial_res}'
    filenames = glob.glob(data_dir + "/*.nc")

    cci_sm_downscaled = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby('time')
    cci_sm = xr.open_dataset(f'{datapath}/ESA_CCI_SM_GAPFILLED/esa_cci_sm_gapfilled.nc')

    coarse_res = 0.25
    downscaled_res = 0.01 if spatial_res == 'high_res' else 0.05

    bbox = {
        'min_lon': min(cci_sm_downscaled.lon.values),
        'max_lon': max(cci_sm_downscaled.lon.values) + downscaled_res,
        'min_lat': min(cci_sm_downscaled.lat.values),
        'max_lat': max(cci_sm_downscaled.lat.values) + downscaled_res
    }

    cci_sm_downscaled = cci_sm_downscaled[f'sm_{spatial_res}'].compute()
    cci_sm = preprocess.spatial_masking_to_bbox(cci_sm, bbox)['sm'].compute()

    lat_025, lon_025 = reader.get_coords_range(bbox, 0.25)
    lat_001, lon_001 = reader.get_coords_range(bbox, 0.01)
    cci_sm = cci_sm.interp(lat=lat_025, lon=lon_025)
    cci_sm_downscaled = cci_sm_downscaled.interp(lat=lat_001, lon=lon_001)

    metrics_xr = xr.Dataset({
        "corr": xr.DataArray(
            data=np.nan,
            dims=["lat", "lon"],
            coords={"lat": cci_sm_downscaled.lat.values,
                    "lon": cci_sm_downscaled.lon.values}
        ),
        "rmse": xr.DataArray(
            data=np.nan,
            dims=["lat", "lon"],
            coords={"lat": cci_sm_downscaled.lat.values,
                    "lon": cci_sm_downscaled.lon.values}
        )
    })

    lat_lon_pairs = itertools.product(lat_001, lon_001)

    for lat, lon in lat_lon_pairs:
        ts_coarse = cci_sm.sel(lat=lat, lon=lon, method='nearest')
        ts_downscaled = cci_sm_downscaled.sel(lat=lat, lon=lon, method='nearest')

        # align time series to overlapping data
        ts_coarse, ts_downscaled = xr.align(ts_coarse, ts_downscaled.dropna('time'), join="inner")
        try:
            if ts_downscaled.size > 0:
                corr = pearsonr(ts_coarse, ts_downscaled)[0]
                rmse = mean_squared_error(ts_coarse, ts_downscaled, squared=False)
            else:
                print(f'Empty timeseries at {lat}, {lon}')
                continue
        except Exception as e:
            print(f'Error at {lat}, {lon}:')
            print(e)
            continue

        metrics_xr['corr'].loc[lat, lon] = corr
        metrics_xr['rmse'].loc[lat, lon] = rmse

        print(f'{lat}, {lon}')

    output_dir = Path(f'{version_dir}/plots/Timeseries')
    output_dir.mkdir(parents=True, exist_ok=True)

    plot(
        metrics_xr['corr'], output_dir, f'corr_{spatial_res}_all',
        None, f'Correlation between {spatial_res} and coarse SM',
        cbar_title='Pearson R', cmap='viridis'
    )
    plot(
        metrics_xr['rmse'], output_dir, f'rmse_{spatial_res}_all',
        None, f'RMSE between {spatial_res} and coarse SM',
        cbar_title='RMSE', cbar_reversed=True, cmap='viridis'
    )


def plot_ts_metrics_downscaled_pixel_with_coarse_vectorized(version_dir, spatial_res):
    data_dir = f'{version_dir}/datasets/{spatial_res}'
    filenames = glob.glob(data_dir + "/*.nc")

    cci_sm_downscaled = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby('time')
    cci_sm = xr.open_dataset(f'{datapath}/ESA_CCI_SM_GAPFILLED/esa_cci_sm_gapfilled.nc')

    tmin = max(cci_sm_downscaled.time[0].values, cci_sm.time[0].values)
    tmax = min(cci_sm_downscaled.time[-1].values, cci_sm.time[-1].values)
    cci_sm = cci_sm.loc[dict(time=slice(tmin, tmax))]

    cci_sm_downscaled = cci_sm_downscaled[f'sm_{spatial_res}'].compute()
    cci_sm = cci_sm.interp(lon=cci_sm_downscaled.lon, lat=cci_sm_downscaled.lat, method='nearest')['sm'].compute()

    def pearson_func(x, y):
        mask = ~np.isnan(x) & ~np.isnan(y)
        x, y = x[mask], y[mask]
        if x.size == 0 or y.size == 0:
            return np.nan
        corr, _ = pearsonr(x, y)
        return corr

    correlations = xr.apply_ufunc(
        pearson_func,
        cci_sm_downscaled, cci_sm,
        input_core_dims=[["time"], ["time"]],
        vectorize=True,
        join='inner'
    )

    output_dir = Path(f'{version_dir}/plots/Timeseries')
    output_dir.mkdir(parents=True, exist_ok=True)

    plot(
        correlations, output_dir, f'corr_{spatial_res}_all_v2',
        None, f'Correlation between {spatial_res} and coarse SM',
        cbar_title='Pearson R', cmap='viridis'
    )


def main():
    sns.set_theme()

    version_dir = '../../../results/v24_ebro_lst_day'
    spatial_res = 'high_res'

    plot_ts_metrics_downscaled_pixel_with_coarse_vectorized(version_dir, spatial_res)


if __name__ == '__main__':
    main()