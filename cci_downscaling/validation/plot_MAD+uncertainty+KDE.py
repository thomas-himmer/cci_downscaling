import glob
import os

import numpy as np
import xarray as xr
import seaborn as sns
from pathlib import Path

from matplotlib import pyplot as plt
from cci_downscaling.preprocess import preprocess

datapath = os.path.join("../../..", "datasets")


def plot_ts_mean_uncertainty_bias_and_histogram_composite(
    version_dir, spatial_res, var_name, metric="bias", months=None, print_percentage=True
):
    output_dir = Path(f'{version_dir}/plots/Timeseries')
    output_dir.mkdir(parents=True, exist_ok=True)

    file_pattern = "*"
    data_dir = f'{version_dir}/datasets/{spatial_res}'
    filenames = glob.glob(data_dir + f"/{file_pattern}.nc")

    cci_sm_downscaled = (
        xr.open_mfdataset(filenames, concat_dim="time", combine="nested")
        .sortby("time")
    )
    cci_sm_downscaled = cci_sm_downscaled[var_name]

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

    # Aggregate high-resolution downscaled data to coarse grid
    factor = 10
    cci_sm_downscaled = (
        cci_sm_downscaled
        .coarsen(lat=factor, lon=factor, boundary="trim", coord_func="mean")
        .mean()
        .compute()
    )
    cci_sm = cci_sm.interp(lon=cci_sm_downscaled.lon, lat=cci_sm_downscaled.lat, method='nearest')['sm'].compute()

    diff = cci_sm_downscaled - cci_sm
    abs_diff = np.abs(diff)
    mean_abs_diff = abs_diff.mean(dim="time").compute()

    sm_uncertainty = sm_uncertainty.interp(
        lat=cci_sm_downscaled.lat,
        lon=cci_sm_downscaled.lon,
        method="nearest"
    )

    sm_uncertainty_mean = sm_uncertainty.mean(dim="time").compute()

    # calculate and print percentage of pixels where the MAD is within the uncertainty
    if print_percentage:
        # Ensure exact coordinate alignment
        uncertainty, abs_diff = xr.align(
            sm_uncertainty,
            abs_diff,
            join="inner"
        )

        # Pixels with valid values in both DataArrays
        valid = uncertainty.notnull() & abs_diff.notnull()

        # True where abs_diff is within the uncertainty
        within_uncertainty = abs_diff <= uncertainty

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

        print(f"Valid samples: {n_valid}")
        print(f"samples with abs_diff ≤ uncertainty: {n_within}")
        print(f"samples with abs_diff > uncertainty: {n_outside}")
        print(f"Percentage within uncertainty: {percentage_within_uncertainty:.2f}%")

        uncertainty_valid = uncertainty.where(valid)
        abs_diff_valid = abs_diff.where(valid)

        # ------------------------------------------------------------
        # 95th percentile of uncertainty
        # ------------------------------------------------------------
        uncertainty_p95 = uncertainty_valid.quantile(0.95).item()

        # Number and percentage of abs_diff values below this threshold
        n_valid = valid.sum().item()

        n_abs_diff_below_p95_unc = (
            (abs_diff_valid <= uncertainty_p95)
            .where(valid)
            .sum()
            .item()
        )

        percentage_abs_diff_below_p95_unc = (
                n_abs_diff_below_p95_unc / n_valid * 100
        )

        print(f"95th percentile of uncertainty: {uncertainty_p95:.4f} m³ m⁻³")
        print(
            f"abs_diff ≤ uncertainty P95: "
            f"{n_abs_diff_below_p95_unc} / {n_valid} samples "
            f"({percentage_abs_diff_below_p95_unc:.2f}%)"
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
        mean_abs_diff.lon,
        mean_abs_diff.lat,
        mean_abs_diff,
        cmap="cividis",
        vmin=0.0,
        vmax=0.08,
        shading="auto",
        transform=projection
    )

    ax1.coastlines(linewidth=0.8)

    ax1.set_title(
        r"a) Mean absolute difference ($SM_{0.01^\circ} - SM_{0.1^\circ}$)",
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
        width="85%",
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
        extend="max"
    )
    cbar1.outline.set_edgecolor("slategrey")
    cbar1.outline.set_linewidth(1.0)

    cbar1.set_label(
        r"[m$^3$ m$^{-3}$]",
        fontsize=10
    )
    cbar1.ax.tick_params(labelsize=10)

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
        width="85%",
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
    cbar2.outline.set_edgecolor("slategrey")
    cbar2.outline.set_linewidth(1.0)

    cbar2.set_label(
        r"[m$^3$ m$^{-3}$]",
        fontsize=10
    )
    cbar2.ax.tick_params(labelsize=10)

    # ============================================================
    # Plot 3: histogram of absolute bias and uncertainty
    # ============================================================

    abs_diff = abs_diff.values.ravel()
    uncertainty = sm_uncertainty.values.ravel()

    abs_diff = abs_diff[np.isfinite(abs_diff)]
    uncertainty = uncertainty[np.isfinite(uncertainty)]

    print(f"N abs_diff: {len(abs_diff)}")
    print(f"N uncertainty: {len(uncertainty)}")

    sns.kdeplot(
        abs_diff,
        clip=(0, None),
        cut=0,
        linewidth=2,
        color="#5A5A5A",
        fill=True,
        label="Absolute difference at 0.1°",
        ax=ax3
    )

    sns.kdeplot(
        uncertainty,
        clip=(0, None),
        linewidth=2,
        color="#7B6FD0",
        fill=True,
        label="Uncertainty at 0.1°",
        ax=ax3
    )

    ax3.set_xlim(0.0015, 0.04)

    ax3.set_title(
        "c) Distribution of absolute difference and uncertainty",
        fontsize=11
    )

    ax3.set_xlabel(
        r"[m$^3$ m$^{-3}$]",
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

    ax3.text(
        0.85, 0.24,
        r"$N \sim 17 \cdot 10^6$",
        transform=ax3.transAxes,
        ha="center",
        va="center",
        fontsize=10,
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

    output_dir = Path(f"{version_dir}/plots/Timeseries/new")
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        output_dir / "mae_uncertainty_kde.png",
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