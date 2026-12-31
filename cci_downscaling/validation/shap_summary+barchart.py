from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import shap


def plot_summary(model, X, output_dir):
    shap_values_path = output_dir / "shap_values.csv"

    # ============================================================
    # Load / calculate SHAP values
    # ============================================================
    if shap_values_path.is_file():
        shap_values = np.loadtxt(shap_values_path, delimiter=",")
    else:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
        np.savetxt(shap_values_path, shap_values, delimiter=",")

    # Remove coarse CCI from plot
    shap_values = shap_values[:, :-1]
    X = X.iloc[:, :-1].copy()

    N = shap_values.shape[0]
    print(f"N = {N:,}")

    # ============================================================
    # Rename features
    # ============================================================
    X = X.rename(columns={
        "lst": "LST [°C]",
        "ndvi": "NDVI [-]",
        "elevation": "elevation [m]",
        "oc": "organic carbon content [dg/kg]",
        "clay": "clay content [g/kg]",
        "sand": "sand content [g/kg]",
        "forest": "forest fraction [%]",
        "cropland": "cropland fraction [%]",
        "herbaceous": "herbaceous fraction [%]",
    })

    feature_names = X.columns.to_list()

    # Global feature importance
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    mean_abs_shap_dict = dict(zip(feature_names, mean_abs_shap))

    # ============================================================
    # Beeswarm plot
    # ============================================================
    shap.summary_plot(
        shap_values,
        X,
        show=False,
        plot_size=(10, 5),
    )

    fig = plt.gcf()

    # First axis = beeswarm, second axis = SHAP colorbar
    ax_swarm = fig.axes[0]
    ax_cbar = fig.axes[1]

    for collection in ax_swarm.collections:
        collection.set_sizes([12])

    # ------------------------------------------------------------
    # General formatting
    # ------------------------------------------------------------
    ax_swarm.set_xlabel(
        r"SHAP value [m$^3$ m$^{-3}$]",
        fontsize=12
    )
    ax_swarm.tick_params(axis="x", labelsize=10)
    ax_swarm.tick_params(axis="y", labelsize=11)

    # add number of samples N
    ax_swarm.text(
        0.99,
        0.02,
        f"N = {N:,}",
        transform=ax_swarm.transAxes,
        ha="right",
        va="bottom",
        fontsize=10
    )

    # SHAP colorbar
    ax_cbar.tick_params(labelsize=10)
    ax_cbar.set_ylabel(
        "Feature value",
        fontsize=12,
        labelpad=8
    )

    # ============================================================
    # Retrieve actual feature order used by SHAP
    # ============================================================
    yticklabels = [
        tick.get_text()
        for tick in ax_swarm.get_yticklabels()
    ]

    yticks = ax_swarm.get_yticks()

    bar_values = np.array([
        mean_abs_shap_dict[label]
        for label in yticklabels
    ])

    # ============================================================
    # Adjust layout
    # ============================================================
    swarm_pos = ax_swarm.get_position()
    cbar_pos = ax_cbar.get_position()

    # Width of bar plot relative to complete figure
    bar_width = 0.105

    # Space between beeswarm and bar plot
    gap_swarm_bar = 0.018

    # Space between bar plot and colorbar
    gap_bar_cbar = 0.025

    # New right edge of beeswarm
    swarm_right = (
        cbar_pos.x0
        - gap_bar_cbar
        - bar_width
        - gap_swarm_bar
    )

    ax_swarm.set_position([
        swarm_pos.x0,
        swarm_pos.y0,
        swarm_right - swarm_pos.x0,
        swarm_pos.height
    ])

    # ============================================================
    # Mean absolute SHAP bar chart
    # ============================================================
    ax_bar = fig.add_axes([
        swarm_right + gap_swarm_bar,
        swarm_pos.y0,
        bar_width,
        swarm_pos.height
    ])

    ax_bar.barh(
        yticks,
        bar_values,
        height=0.62,
        color="0.45",
        edgecolor="none"
    )

    # Exactly align bars with beeswarm rows
    ax_bar.set_ylim(ax_swarm.get_ylim())

    # No repeated feature labels
    ax_bar.set_yticks([])

    ax_bar.set_xlabel(
        r"Mean $|\mathrm{SHAP}|$",
        fontsize=11,
        labelpad=6
    )

    # Leave some extra room on the right for text labels
    xmax = bar_values.max() * 1.30
    ax_bar.set_xlim(0, xmax)

    # Remove x-axis tick labels and tick marks
    ax_bar.set_xticks([])
    ax_bar.tick_params(axis="x", length=0)

    # Minimal appearance
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.spines["left"].set_visible(False)
    ax_bar.spines["bottom"].set_visible(False)

    # Add value annotations at the end of each bar
    x_offset = bar_values.max() * 0.03
    for y, val in zip(yticks, bar_values):
        ax_bar.text(
            val + x_offset,
            y,
            f"{val:.3f}",
            va="center",
            ha="left",
            fontsize=8.5,
            color="0.25"
        )

    # ============================================================
    # Save
    # ============================================================
    plt.savefig(
        output_dir / "shap_summary+barchart_unit+N_dots12_v1.png",
        dpi=600,
        bbox_inches="tight"
    )

    plt.close()


def read_data(spatial_res, outpath, predictors, filename):
    data_path = outpath / "csv" / spatial_res / filename
    all_data = pd.read_csv(data_path)
    print(f"csv file used: {filename}")

    return all_data[predictors]


def main():
    predictors = [
        "ndvi", "lst", "elevation", "clay", "sand",
        "oc", "cropland", "forest", "herbaceous", "coarse_cci"
    ]

    outpath = Path("/data-write/USERS/thimmer/downscaling_MR/Iberia_v9-2_MR_1km")
    spatial_res = "high_res"

    data_file = "training_data_not_used"
    X = read_data(spatial_res, outpath, predictors, data_file + ".csv")
    rf_regr = joblib.load(outpath / "downscaling_models" / spatial_res / "RFregressor.sav")

    output_dir = Path(f"{outpath}/plots/ML_downscaling/shapley/{spatial_res}/{data_file}")
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_summary(rf_regr, X, output_dir)


if __name__ == "__main__":
    main()