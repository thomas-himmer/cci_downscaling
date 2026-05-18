import glob
import itertools
import os

import numpy as np
import xarray as xr
import seaborn as sns
from pathlib import Path

from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error
from metrics import aad, bias, rmsd, ubrmsd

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


def plot_ts_metric_downscaled_pixel_with_coarse_vectorized(version_dir, spatial_res, var_name, metric, months=None, coarsegrid=False):
    output_dir = Path(f'{version_dir}/plots/Timeseries')

    if months:
        output_dir = output_dir / f"months_{months[0]}-{months[-1]}"

    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{metric}_{spatial_res}{'_coarsegrid' if coarsegrid else ''}.nc"
    if out_file.is_file():
        metric_values = xr.open_dataset(out_file).to_dataarray()
    else:
        file_pattern = "*"
        data_dir = f'{version_dir}/datasets/{spatial_res}'
        filenames = glob.glob(data_dir + f"/{file_pattern}.nc")

        cci_sm_downscaled = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby('time')
        cci_sm = xr.open_dataset(f'{datapath}/ESA_CCI_SM_GAPFILLED/esa_cci_sm_v9-2_MR_combined.nc')

        cci_sm = preprocess.spatial_masking(cci_sm, cci_sm_downscaled)

        if months:
            cci_sm_downscaled = cci_sm_downscaled.sel(time=cci_sm_downscaled.time.dt.month.isin(months))

        cci_sm_downscaled, cci_sm = xr.align(cci_sm_downscaled, cci_sm, join='inner', exclude=["lat", "lon"])

        cci_sm_downscaled = cci_sm_downscaled[var_name].compute()

        if coarsegrid:
            # Aggregate high-resolution downscaled data to coarse grid
            factor = 10
            cci_sm_downscaled = (
                cci_sm_downscaled
                .coarsen(lat=factor, lon=factor, boundary="trim", coord_func="mean")
                .mean()
                .compute()
            )
        cci_sm = cci_sm.interp(lon=cci_sm_downscaled.lon, lat=cci_sm_downscaled.lat, method='nearest')['sm'].compute()

        def metric_func(y_pred, y_true):
            mask = ~np.isnan(y_pred) & ~np.isnan(y_true)
            y_pred, y_true = y_pred[mask], y_true[mask]
            if y_pred.size == 0 or y_true.size == 0:
                return np.nan

            match metric:
                case 'pearson_r':
                    metric_val, _ = pearsonr(y_pred, y_true)
                case 'bias':
                    metric_val = bias(y_true, y_pred)
                case 'aad':
                    metric_val = aad(y_true, y_pred)
                case 'ubrmsd':
                    metric_val = ubrmsd(y_true, y_pred)
                case 'rmsd':
                    metric_val = rmsd(y_true, y_pred)
                case _:
                    raise ValueError(f'Unknown metric: {metric}')

            return metric_val

        metric_values = xr.apply_ufunc(
            metric_func,
            cci_sm_downscaled, cci_sm,
            input_core_dims=[["time"], ["time"]],
            vectorize=True,
            join='inner'
        )

        metric_values.to_netcdf(out_file)

    plot(
        metric_values, output_dir, f"{metric}_{spatial_res}{'_coarsegrid' if coarsegrid else ''}",
        None, f'{metric} between {spatial_res} and coarse SM',
        cbar_title=metric, cmap=('RdBu' if metric == 'bias' else 'viridis'), add_rivers=False
    )


def plot_ts_mean_uncertainty_and_difference_with_bias(
    version_dir, spatial_res, var_name, metric="bias", months=None
):
    output_dir = Path(f'{version_dir}/plots/Timeseries')

    if months:
        output_dir = output_dir / f"months_{months[0]}-{months[-1]}"

    output_dir.mkdir(parents=True, exist_ok=True)

    # New filename to distinguish coarse-grid metric maps
    out_file = output_dir / f'{metric}_{spatial_res}_coarsegrid.nc'

    if out_file.is_file():
        metric_values = xr.open_dataset(out_file).to_dataarray().squeeze()

        file_pattern = "*"
        data_dir = f'{version_dir}/datasets/{spatial_res}'
        filenames = glob.glob(data_dir + f"/{file_pattern}.nc")

        cci_sm_downscaled = (
            xr.open_mfdataset(filenames, concat_dim="time", combine="nested")
            .sortby("time")
        )

        cci_sm = xr.open_dataset(
            f'{datapath}/ESA_CCI_SM_GAPFILLED/esa_cci_sm_v9-2_MR_combined+uncertainty.nc'
        )

        cci_sm = preprocess.spatial_masking(cci_sm, cci_sm_downscaled)

        cci_sm_downscaled, cci_sm = xr.align(
            cci_sm_downscaled,
            cci_sm,
            join="inner",
            exclude=["lat", "lon"]
        )

        sm_uncertainty = cci_sm["sm_uncertainty"]
        sm_uncertainty_mean = sm_uncertainty.mean(dim="time").compute()

        sm_uncertainty_mean = sm_uncertainty_mean.interp(
            lat=metric_values.lat,
            lon=metric_values.lon,
            method="nearest"
        )

        plot(
            sm_uncertainty_mean,
            output_dir,
            f'cci_sm_uncertainty',
            None,
            f'Mean uncertainty of CCI SM (0.1°) over downscaling period',
            cbar_title="SM uncertainty [m³/m³]",
            cmap="viridis",
        )

        abs_bias = np.abs(metric_values)

        diff = sm_uncertainty_mean - abs_bias

        plot(
            diff,
            output_dir,
            f'diff_uncertainty-bias_PRGn',
            None,
            f'Mean CCI SM uncertainty minus abs. bias',
            cbar_title="SM uncertainty - abs(bias) [m³/m³]",
            cmap="PRGn",
        )


def main():
    sns.set_theme()

    version_dir = '../../../results/Iberia_v9-2_MR_1km'
    spatial_res = 'high_res_no_rescaling'
    var_name = 'sm_high_res'

    plot_ts_metric_downscaled_pixel_with_coarse_vectorized(version_dir, spatial_res, var_name, 'bias', coarsegrid=True)
    plot_ts_mean_uncertainty_and_difference_with_bias(version_dir, spatial_res, var_name, 'bias')


if __name__ == '__main__':
    main()