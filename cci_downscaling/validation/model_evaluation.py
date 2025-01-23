import glob
from pathlib import Path

import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import r2_score


def plot_ds_pred_vs_ds_true(ds_pred, ds_true, output_dir, scatter=False):
    """
    plot predicted SM (1.25° --> 0.25°) vs original SM (0.25°) and calculate R2 score
    """

    # Align the datasets to ensure they have the same coordinates
    ds_pred_aligned, ds_true_aligned = xr.align(ds_pred, ds_true)

    predicted_values = ds_pred_aligned.values
    true_values = ds_true_aligned.values

    # Flatten the arrays to 1D
    predicted_values_flat = predicted_values.ravel()
    true_values_flat = true_values.ravel()

    # Remove NaN values, as they cannot be plotted
    mask = ~np.isnan(predicted_values_flat) & ~np.isnan(true_values_flat)
    predicted_values_clean = predicted_values_flat[mask]
    true_values_clean = true_values_flat[mask]

    # calculate total R2 score
    r2 = r2_score(true_values_clean, predicted_values_clean)

    plt.figure(figsize=(8, 6))

    if scatter:
        # scatter plot of individual data points
        plt.scatter(true_values_clean, predicted_values_clean, alpha=0.5, s=10, label='Data points')
    else:
        # density plot of binned data points
        plt.hexbin(true_values_clean, predicted_values_clean, gridsize=100, cmap='viridis', mincnt=1)
        plt.colorbar(label='Point Density')

    plt.xlabel('Original 0.25° SM')
    plt.ylabel('Predicted 0.25° SM')
    plt.title(f'Predicted SM vs Original SM (0.25°) [$R^2$ = {round(r2, 3)}]')
    plt.plot([true_values_clean.min(), true_values_clean.max()],
             [true_values_clean.min(), true_values_clean.max()],
             color='red', linestyle='dashed', label='1:1 line')
    plt.legend(loc='upper left')

    plt.tight_layout()
    plt.savefig(output_dir / 'model_accuracy_coarse_res_hexbin.png', bbox_inches='tight', dpi=750)


def main():
    version_dir = '../../../results/v33_ebro_gapfilled_LST+NDVI'
    data_dir = f'{version_dir}/datasets/coarse_res'

    filenames = glob.glob(data_dir + "/*.nc")
    sm_xr_025_pred = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby('time')
    sm_xr_025_pred = sm_xr_025_pred['sm_coarse_res'].compute()

    cci_path = Path('../../../datasets/ESA_CCI_SM_GAPFILLED/esa_cci_sm_gapfilled.nc')
    sm_xr_025 = xr.open_dataset(cci_path).sortby('lat')

    sm_xr_025 = sm_xr_025.interp(lat=sm_xr_025_pred.lat.values, lon=sm_xr_025_pred.lon.values)
    sm_xr_025 = sm_xr_025['sm']

    output_dir = Path(f'{version_dir}/plots/ML_downscaling')

    sns.set_theme()

    plot_ds_pred_vs_ds_true(sm_xr_025_pred, sm_xr_025, output_dir)


if __name__ == '__main__':
    main()
