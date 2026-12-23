
from pathlib import Path

import xarray as xr
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib import transforms
import seaborn as sns

# ------------------------------------------------------------------
# Load QA4SM result files
# ------------------------------------------------------------------

in_dir = Path("../../../validation/ISMN/qa4sm_results")

ds_temporal = xr.open_dataset(
    in_dir / "qa4sm_CCI_SMAP_CLMS_temporal.nc"
)

spatial_datasets = {
    "All networks": xr.open_dataset(
        in_dir / "qa4sm_CCI_SMAP_CLMS_spatial.nc"
    ),
    "REMEDHUS": xr.open_dataset(
        in_dir / "qa4sm_CCI_SMAP_CLMS_spatial_REMEDHUS.nc"
    ),
    "SMOSMANIA": xr.open_dataset(
        in_dir / "qa4sm_CCI_SMAP_CLMS_spatial_SMOSMANIA.nc"
    ),
}

products = {
    "1-ESA_CCI_SM_combined_medium_res": "CCI SM 10km",
    "2-CCI_MR_1km": "CCI SM 1km",
    "3-SMAP_1km_ssm_d": "SMAP 1km",
    "4-CLMS_1km_vol": "CLMS 1km",
}

product_order = list(products.values())
network_order = list(spatial_datasets.keys())

product_labels_short = [
    "CCI\n10km",
    "CCI\n1km",
    "SMAP\n1km",
    "CLMS\n1km",
]

# ------------------------------------------------------------------
# Colors
# ------------------------------------------------------------------

sns.set_theme(style="whitegrid", context="notebook")

gnbu = sns.color_palette("GnBu", n_colors=6)

network_colors = {
    "All networks": gnbu[5],
    "REMEDHUS": gnbu[3],
    "SMOSMANIA": gnbu[1],
}

temporal_color = network_colors["All networks"]

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def metrics_to_dataframe(ds, metric):
    """
    Extract one QA4SM metric for all products.

    N is calculated from the number of finite metric values.
    """
    frames = []

    for qa4sm_name, display_name in products.items():
        variable = f"{metric}_between_0-ISMN_and_{qa4sm_name}"

        if variable not in ds:
            raise KeyError(f"Variable not found: {variable}")

        values = np.asarray(ds[variable].squeeze()).ravel()
        values = values[np.isfinite(values)]

        frames.append(
            pd.DataFrame({
                "Product": display_name,
                "Value": values,
            })
        )

    return pd.concat(frames, ignore_index=True)


def spatial_metrics_to_dataframe(metric):
    """Combine spatial metric results from the three datasets."""
    frames = []

    for network, ds in spatial_datasets.items():
        df = metrics_to_dataframe(ds, metric)
        df["Network"] = network
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def get_temporal_arrays(df):
    arrays = []

    for product in product_order:
        values = df.loc[
            df["Product"] == product, "Value"
        ].dropna().values

        arrays.append(values)

    return arrays


def get_spatial_arrays(df):
    arrays = []
    labels = []

    for product in product_order:
        for network in network_order:
            values = df.loc[
                (df["Product"] == product)
                & (df["Network"] == network),
                "Value"
            ].dropna().values

            arrays.append(values)
            labels.append((product, network))

    return arrays, labels


# ------------------------------------------------------------------
# Median annotations
# ------------------------------------------------------------------

def add_median_annotations(
    ax, positions, arrays, colors, y_ax=1.08, fontsize=11
):
    """
    Annotate medians outside the plotting area.
    Annotation borders match the corresponding network colors.
    """
    trans = transforms.blended_transform_factory(
        ax.transData, ax.transAxes
    )

    for x, values, color in zip(positions, arrays, colors):

        label = (
            f"{np.median(values):.3f}"
            if len(values) > 0
            else "n/a"
        )

        ax.text(
            x, y_ax, label,
            transform=trans,
            ha="center",
            va="center",
            fontsize=fontsize,
            clip_on=False,
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="white",
                edgecolor=color,
                linewidth=1.6,
                alpha=1.0,
            ),
        )


# ------------------------------------------------------------------
# Draw metric row
# ------------------------------------------------------------------

def draw_metric_row(
    ax, temporal_df, spatial_df, panel_label, ylabel,
    ymax=None
):
    """
    Draw one full-width subplot:
    temporal block on the left, spatial block on the right.
    """

    # --------------------------------------------------------------
    # X positions
    # --------------------------------------------------------------

    temporal_positions = np.array([
        0.00, 0.72, 1.44, 2.16
    ])

    spatial_centers = np.array([
        4.15, 5.70, 7.25, 8.80
    ])

    spatial_offsets = np.array([
        -0.42, 0.00, 0.42
    ])

    spatial_positions = [
        center + offset
        for center in spatial_centers
        for offset in spatial_offsets
    ]

    # --------------------------------------------------------------
    # Data arrays
    # --------------------------------------------------------------

    temporal_arrays = get_temporal_arrays(temporal_df)
    spatial_arrays, spatial_labels = get_spatial_arrays(spatial_df)

    temporal_colors = [temporal_color] * len(temporal_arrays)

    spatial_colors = [
        network_colors[network]
        for product, network in spatial_labels
    ]

    # --------------------------------------------------------------
    # Common boxplot style
    # --------------------------------------------------------------

    box_style = dict(
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.6},
        boxprops={"edgecolor": "black", "linewidth": 1.0},
        whiskerprops={"color": "black", "linewidth": 1.0},
        capprops={"color": "black", "linewidth": 1.0},
    )

    box_width = 0.30

    # --------------------------------------------------------------
    # Temporal boxplots
    # --------------------------------------------------------------

    bp_temp = ax.boxplot(
        temporal_arrays,
        positions=temporal_positions,
        widths=box_width,
        **box_style
    )

    for box in bp_temp["boxes"]:
        box.set_facecolor(temporal_color)

    # --------------------------------------------------------------
    # Spatial boxplots
    # --------------------------------------------------------------

    bp_spat = ax.boxplot(
        spatial_arrays,
        positions=spatial_positions,
        widths=box_width,
        **box_style
    )

    for box, color in zip(bp_spat["boxes"], spatial_colors):
        box.set_facecolor(color)

    # --------------------------------------------------------------
    # Axis formatting
    # --------------------------------------------------------------

    xticks = list(temporal_positions) + list(spatial_centers)
    xticklabels = product_labels_short + product_labels_short

    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels, fontsize=11.5)

    ax.set_ylabel(ylabel)
    ax.set_xlabel("")

    ax.set_xlim(-0.5, 9.55)

    # Correlation: fixed maximum of 1.0
    # ubRMSD: automatic y-axis limits
    if ymax is not None:
        ax.set_ylim(top=ymax)

    # Horizontal gridlines
    ax.grid(axis="y", alpha=0.3)

    # Disable default vertical gridlines
    ax.grid(axis="x", visible=False)

    # Vertical gridlines for every individual boxplot
    for x in list(temporal_positions) + spatial_positions:
        ax.axvline(
            x,
            color="0.83",
            linewidth=0.8,
            alpha=0.65,
            zorder=0,
        )

    ax.set_axisbelow(True)

    # --------------------------------------------------------------
    # Separator between temporal and spatial blocks
    # --------------------------------------------------------------

    separator_x = ((
        temporal_positions[-1] + spatial_centers[0]
    ) / 2) - 0.2

    ax.axvline(
        separator_x,
        color="0.65",
        linewidth=2.5,
        linestyle="--",
    )

    # --------------------------------------------------------------
    # Panel title and block headers
    # --------------------------------------------------------------

    trans = transforms.blended_transform_factory(
        ax.transData, ax.transAxes
    )

    temporal_center = np.mean(temporal_positions)
    spatial_center = np.mean(spatial_centers)

    # Panel title
    ax.text(
        0.5, 1.25,
        panel_label,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=14,
        fontweight="bold",
        clip_on=False,
    )

    # Block headers
    ax.text(
        temporal_center, 1.18,
        "Temporal",
        transform=trans,
        ha="center",
        va="bottom",
        fontsize=13,
        fontweight="bold",
        clip_on=False,
    )

    ax.text(
        spatial_center, 1.18,
        "Spatial",
        transform=trans,
        ha="center",
        va="bottom",
        fontsize=13,
        fontweight="bold",
        clip_on=False,
    )

    # --------------------------------------------------------------
    # Median label (far left)
    # --------------------------------------------------------------

    ax.text(
        0.02, 1.08,
        "Median",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=11,
        fontstyle="italic",
        clip_on=False,
    )

    # --------------------------------------------------------------
    # Median annotations (outside plotting area)
    # --------------------------------------------------------------

    add_median_annotations(
        ax,
        temporal_positions,
        temporal_arrays,
        temporal_colors,
        y_ax=1.08,
        fontsize=11,
    )

    add_median_annotations(
        ax,
        spatial_positions,
        spatial_arrays,
        spatial_colors,
        y_ax=1.08,
        fontsize=11,
    )


# ------------------------------------------------------------------
# Extract metrics
# QA4SM calls unbiased RMSD "urmsd"
# ------------------------------------------------------------------

temporal_r = metrics_to_dataframe(ds_temporal, "R")
temporal_ubrmsd = metrics_to_dataframe(ds_temporal, "urmsd")

spatial_r = spatial_metrics_to_dataframe("R")
spatial_ubrmsd = spatial_metrics_to_dataframe("urmsd")

# ------------------------------------------------------------------
# Sample sizes
# ------------------------------------------------------------------

station_counts = {
    "All networks": len(get_temporal_arrays(temporal_r)[0]),
    "REMEDHUS": 20,
    "SMOSMANIA": 28,
}

epoch_counts = {
    network: len(
        spatial_r.loc[
            (spatial_r["Product"] == product_order[0])
            & (spatial_r["Network"] == network),
            "Value"
        ]
    )
    for network in network_order
}

# ------------------------------------------------------------------
# Plot
# ------------------------------------------------------------------

fig, axes = plt.subplots(
    2, 1,
    figsize=(14, 10.0)
)

draw_metric_row(
    axes[0],
    temporal_r,
    spatial_r,
    "(a) Correlation results",
    "R",
    ymax=1.0,
)

draw_metric_row(
    axes[1],
    temporal_ubrmsd,
    spatial_ubrmsd,
    "(b) ubRMSD results",
    r"ubRMSD [m$^3$ m$^{-3}$]",
)

# Extra space between subplots for external annotations
fig.subplots_adjust(
    left=0.08,
    right=0.98,
    top=0.88,
    bottom=0.18,
    hspace=0.6,
)

# ------------------------------------------------------------------
# Legend
# ------------------------------------------------------------------

legend_handles = []

for network in network_order:
    n_stations = station_counts[network]
    n_epochs = epoch_counts[network]

    label = (
        f"{network} "
        f"({n_stations:,} stations, {n_epochs:,} epochs)"
    )

    legend_handles.append(
        Patch(
            facecolor=network_colors[network],
            edgecolor="black",
            label=label,
        )
    )

fig.legend(
    handles=legend_handles,
    loc="lower center",
    ncol=3,
    frameon=False,
    fontsize=12,
    bbox_to_anchor=(0.5, 0.07),
)

# ------------------------------------------------------------------
# Save
# ------------------------------------------------------------------

version_dir = "../../../results/Iberia_v9-2_MR_1km"
output_dir = Path(f"{version_dir}/plots/qa4sm/new")
output_dir.mkdir(parents=True, exist_ok=True)

fig.savefig(
    output_dir / "validation_metrics_no_scaling.png",
    dpi=750,
    bbox_inches="tight",
)

plt.show()

# ------------------------------------------------------------------
# Close datasets
# ------------------------------------------------------------------

ds_temporal.close()

for ds in spatial_datasets.values():
    ds.close()
