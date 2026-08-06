from pathlib import Path

import xarray as xr
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------------------------------------------
# Load QA4SM result files
# ------------------------------------------------------------------

in_dir = Path("../../../validation/ISMN/qa4sm_results")

ds_temporal = xr.open_dataset(
    in_dir / "qa4sm_CCI10km_CCI1km_CGLS_SMAP_temporal.nc"
)
ds_spatial = xr.open_dataset(
    in_dir / "qa4sm_CCI10km_CCI1km_CGLS_SMAP_spatial.nc"
)

# QA4SM dataset identifiers and desired display names
products = {
    "1-CCI_MR_1km": "CCI SM 1km",
    "2-ESA_CCI_SM_combined_medium_res": "CCI SM 10km",
    "4-SMAP_1km": "SMAP 1km",
    "3-CGLS_CSAR_SSM1km": "CGLS 1km",
}

product_order = list(products.values())

# One distinct GnBu color per product
product_colors = dict(
    zip(product_order, sns.color_palette("GnBu", n_colors=6)[1:5])
)


def metrics_to_dataframe(ds, metric):
    """
    Extract one QA4SM metric for all products.

    N is calculated from the number of finite metric values:
    stations for temporal results and time steps for spatial results.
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


def draw_boxplot(ax, data, title, ylabel):
    sns.boxplot(
        data=data,
        x="Product",
        y="Value",
        order=product_order,
        hue="Product",
        hue_order=product_order,
        palette=product_colors,
        dodge=False,
        legend=False,
        ax=ax,
        width=0.42,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.6},
        boxprops={"edgecolor": "black"},
        whiskerprops={"color": "black"},
        capprops={"color": "black"},
    )

    # Add median and N below each product name
    tick_labels = []

    for product in product_order:
        values = data.loc[
            data["Product"] == product, "Value"
        ].dropna()

        tick_labels.append(
            f"{product}\n"
            f"Median = {values.median():.3f}\n"
            f"N = {len(values)}"
        )

    ax.set_xticks(range(len(product_order)))
    ax.set_xticklabels(tick_labels, fontsize=10)

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------
# Extract metrics
# QA4SM calls unbiased RMSD "urmsd"
# ------------------------------------------------------------------
temporal_r = metrics_to_dataframe(ds_temporal, "R")
temporal_ubrmsd = metrics_to_dataframe(ds_temporal, "urmsd")

spatial_r = metrics_to_dataframe(ds_spatial, "R")
spatial_ubrmsd = metrics_to_dataframe(ds_spatial, "urmsd")

# ------------------------------------------------------------------
# Plot
# ------------------------------------------------------------------
sns.set_theme(style="whitegrid", context="notebook")

fig, axes = plt.subplots(
    2, 2,
    figsize=(11, 8),
    constrained_layout=True,
)

draw_boxplot(
    axes[0, 0], temporal_r,
    "(a) Temporal correlation", "R"
)

draw_boxplot(
    axes[0, 1], temporal_ubrmsd,
    "(b) Temporal ubRMSD",
    r"ubRMSD [m$^3$ m$^{-3}$]"
)

draw_boxplot(
    axes[1, 0], spatial_r,
    "(c) Spatial correlation", "R"
)

draw_boxplot(
    axes[1, 1], spatial_ubrmsd,
    "(d) Spatial ubRMSD",
    r"ubRMSD [m$^3$ m$^{-3}$]"
)

version_dir = '../../../results/Iberia_v9-2_MR_1km'
output_dir = Path(f"{version_dir}/plots/qa4sm")
output_dir.mkdir(parents=True, exist_ok=True)

fig.savefig(
        output_dir / f"spatial_and_temporal_R_and_ubRMSD.png",
        dpi=750
    )

plt.show()

ds_temporal.close()
ds_spatial.close()