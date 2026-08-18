import glob
import itertools
import os

import numpy as np
import xarray as xr
import seaborn as sns
from pathlib import Path

from matplotlib import pyplot as plt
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


def plot_ts_mean_uncertainty_and_difference_with_bias_composite(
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

        abs_bias = np.abs(metric_values)

        diff = sm_uncertainty_mean - abs_bias

        import matplotlib.pyplot as plt
        import cartopy.crs as ccrs


        sns.set_theme()

        projection = ccrs.PlateCarree()

        fig, axes = plt.subplots(
            1, 3,
            figsize=(13, 4.8),
            subplot_kw={"projection": projection},
            constrained_layout=True
        )

        # Color limits
        bias_limit = float(np.nanmax(np.abs(metric_values.values)))
        diff_limit = float(np.nanmax(np.abs(diff.values)))

        # ------------------------------------------------------------
        # Plot 1: bias
        # ------------------------------------------------------------

        im1 = axes[0].pcolormesh(
            metric_values.lon,
            metric_values.lat,
            metric_values,
            cmap="RdBu",
            vmin=-bias_limit,
            vmax=bias_limit,
            shading="auto",
            transform=projection
        )

        axes[0].coastlines(linewidth=0.8)
        axes[0].set_title(r"a) Bias: SM$_{0.01^\circ}$ - SM$_{0.1^\circ}$", fontsize=11)

        gl0 = axes[0].gridlines(
            crs=projection,
            draw_labels=True,
            color="0.7",
            linewidth=0.5,
            linestyle="--",
            alpha=0.5,
            x_inline=False,
            y_inline=False
        )
        gl0.top_labels = False
        gl0.right_labels = False
        gl0.left_labels = True
        gl0.bottom_labels = True
        gl0.xlabel_style = {"size": 9}
        gl0.ylabel_style = {"size": 9}

        cbar1 = fig.colorbar(
            im1,
            ax=axes[0],
            orientation="horizontal",
            pad=0.07,
            fraction=0.05
        )
        cbar1.set_label(r"Bias [m$^3$ m$^{-3}$]", fontsize=9)
        cbar1.ax.tick_params(labelsize=8)

        # ------------------------------------------------------------
        # Plot 2: mean uncertainty
        # ------------------------------------------------------------

        im2 = axes[1].pcolormesh(
            sm_uncertainty_mean.lon,
            sm_uncertainty_mean.lat,
            sm_uncertainty_mean,
            cmap="viridis",
            shading="auto",
            transform=projection
        )

        axes[1].coastlines(linewidth=0.8)
        axes[1].set_title(r"b) Mean uncertainty at 0.1°", fontsize=11)

        gl1 = axes[1].gridlines(
            crs=projection,
            draw_labels=True,
            color="0.7",
            linewidth=0.5,
            linestyle="--",
            alpha=0.5,
            x_inline=False,
            y_inline=False
        )
        gl1.top_labels = False
        gl1.right_labels = False
        gl1.left_labels = False
        gl1.bottom_labels = True
        gl1.xlabel_style = {"size": 9}
        gl1.ylabel_style = {"size": 9}

        cbar2 = fig.colorbar(
            im2,
            ax=axes[1],
            orientation="horizontal",
            pad=0.07,
            fraction=0.05
        )
        cbar2.set_label(r"Mean uncertainty [m$^3$ m$^{-3}$]", fontsize=9)
        cbar2.ax.tick_params(labelsize=8)

        # ------------------------------------------------------------
        # Plot 3: uncertainty - absolute bias
        # ------------------------------------------------------------

        im3 = axes[2].pcolormesh(
            diff.lon,
            diff.lat,
            diff,
            cmap="BrBG",
            vmin=-diff_limit,
            vmax=diff_limit,
            shading="auto",
            transform=projection
        )

        axes[2].coastlines(linewidth=0.8)
        axes[2].set_title(r"c) Mean uncertainty - |Bias|", fontsize=11)

        gl2 = axes[2].gridlines(
            crs=projection,
            draw_labels=True,
            color="0.7",
            linewidth=0.5,
            linestyle="--",
            alpha=0.5,
            x_inline=False,
            y_inline=False
        )
        gl2.top_labels = False
        gl2.right_labels = False
        gl2.left_labels = False
        gl2.bottom_labels = True
        gl2.xlabel_style = {"size": 9}
        gl2.ylabel_style = {"size": 9}

        cbar3 = fig.colorbar(
            im3,
            ax=axes[2],
            orientation="horizontal",
            pad=0.07,
            fraction=0.05
        )
        cbar3.set_label(r"Uncertainty - |Bias| [m$^3$ m$^{-3}$]", fontsize=9)
        cbar3.ax.tick_params(labelsize=8)

        output_dir = Path(f'{version_dir}/plots/Timeseries')

        plt.savefig(
            output_dir / "iberia_bias_uncertainty_composite8.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.show()


def plot_ts_mean_uncertainty_bias_and_histogram_composite(
    version_dir, spatial_res, var_name, metric="bias", months=None, print_percentage=True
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

        # calculate and print percentage of pixels where the absolute bias is within the uncertainty
        if print_percentage:
            # Ensure exact coordinate alignment
            uncertainty, signed_bias = xr.align(
                sm_uncertainty_mean,
                metric_values,
                join="inner"
            )

            # Pixels with valid values in both DataArrays
            valid = uncertainty.notnull() & signed_bias.notnull()

            # True where the absolute signed bias is within the uncertainty
            within_uncertainty = abs(signed_bias) <= uncertainty

            # Pixel counts
            n_valid = valid.sum().item()
            n_within = (within_uncertainty & valid).sum().item()
            n_outside = n_valid - n_within

            # Percentage of valid pixels within the uncertainty
            percentage_within_uncertainty = (
                n_within / n_valid * 100
                if n_valid > 0
                else float("nan")
            )

            print(f"Valid pixels: {n_valid}")
            print(f"Pixels with |signed bias| ≤ uncertainty: {n_within}")
            print(f"Pixels with |signed bias| > uncertainty: {n_outside}")
            print(f"Percentage within uncertainty: {percentage_within_uncertainty:.2f}%")

            uncertainty_valid = uncertainty.where(valid)
            abs_bias_valid = abs(signed_bias.where(valid))

            # ------------------------------------------------------------
            # 95th percentile of uncertainty
            # ------------------------------------------------------------
            uncertainty_p95 = uncertainty_valid.quantile(0.95).item()

            # Number and percentage of bias values below this threshold
            n_valid = valid.sum().item()

            n_bias_below_p95_unc = (
                (abs_bias_valid <= uncertainty_p95)
                .where(valid)
                .sum()
                .item()
            )

            percentage_bias_below_p95_unc = (
                    n_bias_below_p95_unc / n_valid * 100
            )

            print(f"95th percentile of uncertainty: {uncertainty_p95:.4f} m³ m⁻³")
            print(
                f"|Bias| ≤ uncertainty P95: "
                f"{n_bias_below_p95_unc} / {n_valid} pixels "
                f"({percentage_bias_below_p95_unc:.2f}%)"
            )

        import cartopy.crs as ccrs
        from mpl_toolkits.axes_grid1.inset_locator import inset_axes

        sns.set_theme()

        projection = ccrs.PlateCarree()

        # ------------------------------------------------------------
        # Create two map axes and one regular histogram axis
        # ------------------------------------------------------------

        fig = plt.figure(
            figsize=(13, 4.8),
        )
        fig.subplots_adjust(
            left=0.06,
            right=0.98,
            top=0.90,
            bottom=0.18,
            wspace=0.08
        )

        gs = fig.add_gridspec(1, 3)

        ax1 = fig.add_subplot(gs[0, 0], projection=projection)
        ax2 = fig.add_subplot(gs[0, 1], projection=projection)
        ax3 = fig.add_subplot(gs[0, 2])

        # ============================================================
        # Plot 1: bias map
        # ============================================================

        im1 = ax1.pcolormesh(
            metric_values.lon,
            metric_values.lat,
            metric_values,
            cmap="RdBu",
            vmin=-0.1,
            vmax=0.1,
            shading="auto",
            transform=projection
        )

        ax1.coastlines(linewidth=0.8)

        ax1.set_title(
            r"a) Bias: SM$_{0.01^\circ}$ - SM$_{0.1^\circ}$",
            fontsize=11
        )

        gl1 = ax1.gridlines(
            crs=projection,
            draw_labels=True,
            color="0.7",
            linewidth=0.5,
            linestyle="--",
            alpha=0.5,
            x_inline=False,
            y_inline=False
        )

        gl1.top_labels = False
        gl1.right_labels = False
        gl1.left_labels = True
        gl1.bottom_labels = True
        gl1.xlabel_style = {"size": 9}
        gl1.ylabel_style = {"size": 9}

        # ------------------------------------------------------------
        # Inset colorbar for subplot 1
        # ------------------------------------------------------------

        cax1 = inset_axes(
            ax1,
            width="95%",
            height="6%",
            loc="lower center",
            bbox_to_anchor=(0, -0.2, 1, 1),
            bbox_transform=ax1.transAxes,
            borderpad=0
        )

        cbar1 = fig.colorbar(
            im1,
            cax=cax1,
            orientation="horizontal",
            extend="both"
        )

        cbar1.set_label(
            r"Bias [m$^3$ m$^{-3}$]",
            fontsize=10
        )

        cbar1.ax.tick_params(labelsize=8)

        # ============================================================
        # Plot 2: mean uncertainty map
        # ============================================================

        im2 = ax2.pcolormesh(
            sm_uncertainty_mean.lon,
            sm_uncertainty_mean.lat,
            sm_uncertainty_mean,
            cmap="viridis",
            vmin=0,
            vmax=0.03,
            shading="auto",
            transform=projection
        )

        ax2.coastlines(linewidth=0.8)

        ax2.set_title(
            r"b) Mean uncertainty at 0.1°",
            fontsize=11
        )

        gl2 = ax2.gridlines(
            crs=projection,
            draw_labels=True,
            color="0.7",
            linewidth=0.5,
            linestyle="--",
            alpha=0.5,
            x_inline=False,
            y_inline=False
        )

        gl2.top_labels = False
        gl2.right_labels = False
        gl2.left_labels = False
        gl2.bottom_labels = True
        gl2.xlabel_style = {"size": 9}
        gl2.ylabel_style = {"size": 9}

        # ------------------------------------------------------------
        # Inset colorbar for subplot 2
        # ------------------------------------------------------------

        cax2 = inset_axes(
            ax2,
            width="90%",
            height="6%",
            loc="lower center",
            bbox_to_anchor=(0, -0.2, 1, 1),
            bbox_transform=ax2.transAxes,
            borderpad=0
        )

        cbar2 = fig.colorbar(
            im2,
            cax=cax2,
            orientation="horizontal",
            extend="max"
        )

        cbar2.set_label(
            r"Mean uncertainty [m$^3$ m$^{-3}$]",
            fontsize=10
        )

        cbar2.ax.tick_params(labelsize=8)

        # ============================================================
        # Plot 3: histogram of absolute bias and uncertainty
        # ============================================================

        absolute_bias = np.abs(metric_values.values).ravel()
        uncertainty = sm_uncertainty_mean.values.ravel()

        absolute_bias = absolute_bias[np.isfinite(absolute_bias)]
        uncertainty = uncertainty[np.isfinite(uncertainty)]

        sns.kdeplot(
            absolute_bias,
            clip=(0, None),
            cut=0,
            linewidth=2,
            color="#5A5A5A",
            fill=True,
            label="Absolute bias",
            ax=ax3
        )

        sns.kdeplot(
            uncertainty,
            clip=(0, None),
            linewidth=2,
            color="#7B6FD0",
            fill=True,
            label="Mean uncertainty",
            ax=ax3
        )

        ax3.set_xlim(0, 0.035)

        ax3.set_title(
            "c) Distribution of bias and mean uncertainty at 0.1°",
            fontsize=11
        )

        ax3.set_xlabel(
            r"Soil moisture [m$^3$ m$^{-3}$]",
            fontsize=10
        )

        ax3.set_ylabel("Density", fontsize=9)

        ax3.yaxis.tick_right()
        ax3.yaxis.set_label_position("right")

        ax3.tick_params(
            axis="y",
            left=False,
            labelleft=False,
            right=True,
            labelright=True,
            labelsize=9
        )

        ax3.tick_params(
            axis="x",
            labelsize=9
        )

        ax3.grid(
            True,
            color="0.7",
            linewidth=0.5,
            linestyle="--",
            alpha=0.5
        )

        ax3.legend(
            fontsize=10,
            frameon=True
        )

        # Let constrained_layout determine the final axis positions first
        fig.canvas.draw()

        pos1 = ax1.get_position()
        pos3 = ax3.get_position()

        ax3.set_position([
            pos3.x0,  # keep histogram's horizontal position
            pos1.y0,  # align its bottom with the map
            pos3.width,  # keep histogram's width
            pos1.height  # match the map height
        ])

        # ============================================================
        # Save figure
        # ============================================================

        output_dir = Path(f"{version_dir}/plots/Timeseries")
        output_dir.mkdir(parents=True, exist_ok=True)

        plt.savefig(
            output_dir / "iberia_bias_uncertainty_kde3_inset_.png",
            dpi=600,
            bbox_inches="tight"
        )

        plt.show()


def main():
    sns.set_theme()

    version_dir = '../../../results/Iberia_v9-2_MR_1km'
    spatial_res = 'high_res_no_rescaling'
    var_name = 'sm_high_res'

    #plot_ts_metric_downscaled_pixel_with_coarse_vectorized(version_dir, spatial_res, var_name, 'bias', coarsegrid=True)
    plot_ts_mean_uncertainty_bias_and_histogram_composite(version_dir, spatial_res, var_name, 'bias', print_percentage=True)


if __name__ == '__main__':
    main()