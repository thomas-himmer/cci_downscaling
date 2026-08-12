import glob
import os
from pathlib import Path

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import seaborn as sns
import cartopy.crs as ccrs

from cci_downscaling.preprocess import preprocess


datapath = os.path.join("../../..", "datasets")


# ============================================================
# Helper functions
# ============================================================

def get_daily_validity(da):
    """
    Convert a DataArray to daily valid/invalid information.

    Returns
    -------
    xr.DataArray
        Boolean DataArray with True where at least one valid
        observation exists for a given pixel and day.
    """

    # Convert timestamps to daily resolution
    da = da.assign_coords(
        time=da.time.astype("datetime64[D]")
    )

    # If there are multiple observations on the same day,
    # a day is valid if at least one observation is valid.
    valid = (
        da.notnull()
        .groupby("time")
        .any()
        .sortby("time")
    )

    return valid


def calculate_coverage(valid, daily_time):
    """
    Calculate temporal data coverage [%].

    Pixels that have no valid data at all are returned as NaN
    instead of 0 %.
    """

    # Add potentially completely missing days
    valid = valid.reindex(
        time=daily_time,
        fill_value=False
    )

    n_valid = valid.sum(dim="time")
    n_total = len(daily_time)

    coverage = n_valid / n_total * 100.0

    # Pixels with no data at all should remain NaN
    coverage = coverage.where(n_valid > 0)

    return coverage


# ============================================================
# Calculate coverage
# ============================================================

def calc_coverage_CCI_CGLS_SMAP(
    version_dir,
    spatial_res,
    var_name,
):
    bbox = {
        "region": "Iberia",
        "min_lon": -10,
        "max_lon": 4,
        "min_lat": 36,
        "max_lat": 44,
    }

    file_pattern = "*"

    # ========================================================
    # Load data
    # ========================================================

    # --------------------------------------------------------
    # SMAP
    # --------------------------------------------------------
    data_dir = f"{datapath}/HR_ref_SM/SMAP_1km_ssm_d"

    filenames = sorted(
        glob.glob(data_dir + f"/{file_pattern}.nc")
    )

    smap_1km = xr.open_mfdataset(
        filenames,
        concat_dim="time",
        combine="nested"
    ).sortby("time")

    smap_1km = preprocess.spatial_masking_to_bbox(
        smap_1km,
        bbox
    )

    smap_1km = smap_1km["sm"]

    # --------------------------------------------------------
    # CGLS
    # --------------------------------------------------------
    data_dir = f"{datapath}/HR_ref_SM/CGLS_SSM1km"

    filenames = sorted(
        glob.glob(data_dir + f"/{file_pattern}.nc")
    )

    cgls_1km = xr.open_mfdataset(
        filenames,
        concat_dim="time",
        combine="nested"
    ).sortby("time")

    cgls_1km = preprocess.spatial_masking_to_bbox(
        cgls_1km,
        bbox
    )

    cgls_1km = cgls_1km["sm"]

    # --------------------------------------------------------
    # CCI
    # --------------------------------------------------------
    data_dir = f"{version_dir}/datasets/{spatial_res}"

    filenames = sorted(
        glob.glob(data_dir + f"/{file_pattern}.nc")
    )

    cci_sm_high = xr.open_mfdataset(
        filenames,
        concat_dim="time",
        combine="nested"
    ).sortby("time")

    cci_sm_high = preprocess.spatial_masking_to_bbox(
        cci_sm_high,
        bbox
    )

    cci_sm_high = cci_sm_high[var_name]

    # ========================================================
    # Convert to daily validity
    # ========================================================

    print("Determining daily data availability...")

    cci_valid = get_daily_validity(cci_sm_high)
    cgls_valid = get_daily_validity(cgls_1km)
    smap_valid = get_daily_validity(smap_1km)

    # ========================================================
    # Determine common time period
    # ========================================================

    common_start = max(
        cci_valid.time.min().values,
        cgls_valid.time.min().values,
        smap_valid.time.min().values,
    )

    common_end = min(
        cci_valid.time.max().values,
        cgls_valid.time.max().values,
        smap_valid.time.max().values,
    )

    print(f"Common period: {common_start} to {common_end}")

    # Complete daily time axis
    daily_time = np.arange(
        common_start,
        common_end + np.timedelta64(1, "D"),
        np.timedelta64(1, "D"),
    )

    print(f"Number of days: {len(daily_time)}")

    # ========================================================
    # Calculate coverage
    # ========================================================

    print("Calculating CCI coverage...")
    cci_coverage = calculate_coverage(
        cci_valid,
        daily_time
    )

    print("Calculating CGLS coverage...")
    cgls_coverage = calculate_coverage(
        cgls_valid,
        daily_time
    )

    print("Calculating SMAP coverage...")
    smap_coverage = calculate_coverage(
        smap_valid,
        daily_time
    )

    # ========================================================
    # Add metadata
    # ========================================================

    for coverage, dataset_name in [
        (cci_coverage, "CCI SM"),
        (cgls_coverage, "CGLS SSM"),
        (smap_coverage, "SMAP"),
    ]:
        coverage.name = "coverage"

        coverage.attrs = {
            "long_name": "Temporal data coverage",
            "units": "%",
            "dataset": dataset_name,
            "start_date": str(common_start),
            "end_date": str(common_end),
            "number_of_days": int(len(daily_time)),
        }

    # ========================================================
    # Save
    # ========================================================

    output_dir = Path(
        f"{version_dir}/plots/coverage/nc_files"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    cci_coverage.to_netcdf(
        output_dir / "coverage_CCI.nc"
    )

    cgls_coverage.to_netcdf(
        output_dir / "coverage_CGLS.nc"
    )

    smap_coverage.to_netcdf(
        output_dir / "coverage_SMAP.nc"
    )

    print(f"Coverage files saved to:\n{output_dir}")


# ============================================================
# Plot coverage
# ============================================================

def plot_coverage_CCI_CGLS_SMAP(
    version_dir,
    spatial_res,
    var_name,
):
    bbox = {
        "min_lon": -10,
        "max_lon": 4,
        "min_lat": 36,
        "max_lat": 44,
    }

    # ========================================================
    # Load pre-calculated coverage
    # ========================================================

    input_dir = Path(
        f"{version_dir}/plots/coverage/nc_files"
    )

    cci_coverage = xr.open_dataarray(
        input_dir / "coverage_CCI.nc"
    )

    cgls_coverage = xr.open_dataarray(
        input_dir / "coverage_CGLS.nc"
    )

    smap_coverage = xr.open_dataarray(
        input_dir / "coverage_SMAP.nc"
    )

    datasets = [
        cci_coverage,
        smap_coverage,
        cgls_coverage,
    ]

    titles = [
        "a) CCI SM 1km",
        "b) SMAP 1km",
        "c) CGLS 1km",
    ]

    # ========================================================
    # Figure
    # ========================================================

    projection = ccrs.PlateCarree()

    sns.set_theme()

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(14, 4.5),
        subplot_kw={"projection": projection},
        constrained_layout=True,
    )

    # Viridis gives a clear distinction between low values
    # (dark purple) and NaNs (light gray)
    cmap = plt.get_cmap("mako").copy()
    cmap.set_bad("lightgray")

    for ax, coverage, title in zip(
        axes,
        datasets,
        titles,
    ):
        im = ax.pcolormesh(
            coverage.lon,
            coverage.lat,
            coverage,
            transform=projection,
            cmap=cmap,
            vmin=0,
            vmax=100,
        )

        ax.set_extent(
            [
                bbox["min_lon"],
                bbox["max_lon"],
                bbox["min_lat"],
                bbox["max_lat"],
            ],
            crs=projection,
        )

        ax.coastlines(
            resolution="10m",
            linewidth=0.7
        )

        ax.set_title(
            title,
            fontsize=12
        )

        # Optional gridlines
        gl = ax.gridlines(
            draw_labels=True,
            linewidth=0.4,
            alpha=0.5,
        )

        gl.top_labels = False
        gl.right_labels = False
        gl.left_labels = True if title=="a) CCI SM 1km" else False

    # ========================================================
    # Shared colorbar
    # ========================================================

    cbar = fig.colorbar(
        im,
        ax=axes,
        orientation="horizontal",
        fraction=0.06,
        pad=0.08,
        aspect=45,
    )

    cbar.set_label(
        "Temporal data coverage [%]"
    )

    # ========================================================
    # Save
    # ========================================================

    output_dir = Path(
        f"{version_dir}/plots/coverage"
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        output_dir / "data_coverage_CCI_CGLS_SMAP_mako.png",
        bbox_inches="tight",
        dpi=750,
    )

    plt.show()


# ============================================================
# Main
# ============================================================

def main():
    version_dir = "../../../results/Iberia_v9-2_MR_1km"
    spatial_res = "high_res_no_rescaling"
    var_name = "sm_high_res"

    calc_coverage_CCI_CGLS_SMAP(
        version_dir=version_dir,
        spatial_res=spatial_res,
        var_name=var_name,
    )

    plot_coverage_CCI_CGLS_SMAP(
        version_dir=version_dir,
        spatial_res=spatial_res,
        var_name=var_name,
    )


if __name__ == "__main__":
    main()