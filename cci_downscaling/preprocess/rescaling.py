import os
import traceback
from pathlib import Path

import xarray as xr

from cci_downscaling.preprocess import preprocess


def rescale_to_coarse_values(sm_xr_coarse_res, sm_xr_downscaled):
    """
    performs `bias correction`/`rescaling` of the downscaled SM values to the original coarse values
    :param sm_xr_coarse_res: xr.DataArray
    :param sm_xr_downscaled: xr.DataArray
    :return: sm_xr_rescaled: xr.DataArray
    """

    window_size = 5
    epsilon = 1e-10  # A small constant to prevent division by zero

    # 1. Create a smoothed version of the high-res prediction using a moving average
    smoothed_pred = sm_xr_downscaled.rolling(
        {"lon": window_size, "lat": window_size},
        center=True,
        min_periods=1
    ).mean()

    # 2. Interpolate the coarse "truth" data to the high-res grid ('linear' for a smooth transition)
    truth_hr = sm_xr_coarse_res.interp(
        lat=sm_xr_downscaled.lat,
        lon=sm_xr_downscaled.lon,
        method="nearest"
    )

    # 3. Calculate the bias factor map
    bias_factors = truth_hr / (smoothed_pred + epsilon)

    # 4. Apply the bias correction to the original, detailed prediction
    sm_xr_rescaled = sm_xr_downscaled * bias_factors

    return sm_xr_rescaled.astype('float32')


def rescale_to_coarse_values_blockwise(
    sm_xr_coarse_res: xr.DataArray,
    sm_xr_downscaled: xr.DataArray,
    factor_lat: int = 10,
    factor_lon: int = 10,
    method: str = "multiplicative",
    epsilon: float = 1e-10,
    clip_min: float | None = 0.0,
    clip_max: float | None = 1.0,
) -> xr.DataArray:
    """
    Rescale high-resolution predictions so that their aggregated coarse-cell mean
    matches the original coarse-resolution value exactly.

    Parameters
    ----------
    sm_xr_coarse_res : xr.DataArray
        Coarse-resolution reference field (e.g. 0.1°).
    sm_xr_downscaled : xr.DataArray
        High-resolution prediction field (e.g. 0.01°).
    factor_lat, factor_lon : int
        Number of high-res pixels per coarse pixel along lat/lon.
    method : {"multiplicative", "additive"}
        Type of correction.
    epsilon : float
        Small constant to avoid division by zero.
    clip_min, clip_max : float or None
        Optional clipping after correction.

    Returns
    -------
    xr.DataArray
        Rescaled high-resolution field.
    """

    # 1) Aggregate HR prediction back to coarse grid
    pred_coarse = sm_xr_downscaled.coarsen(
        lat=factor_lat,
        lon=factor_lon,
        boundary="trim"
    ).mean()

    # 2. Put original coarse field onto the aggregated-prediction grid
    coarse_aligned = sm_xr_coarse_res.interp(
        lat=pred_coarse.lat,
        lon=pred_coarse.lon,
        method="nearest"
    )

    # 3) Compute coarse-scale correction
    if method == "multiplicative":
        correction_coarse = coarse_aligned / (pred_coarse + epsilon)
    elif method == "additive":
        correction_coarse = coarse_aligned - pred_coarse
    else:
        raise ValueError("method must be 'multiplicative' or 'additive'")

    # 4) Broadcast correction back to HR grid
    correction_hr = correction_coarse.interp(
        lat=sm_xr_downscaled.lat,
        lon=sm_xr_downscaled.lon,
        method="nearest"
    )

    # 5) Apply correction
    if method == "multiplicative":
        sm_xr_rescaled = sm_xr_downscaled * correction_hr
    else:
        sm_xr_rescaled = sm_xr_downscaled + correction_hr

    # 6) Optional clipping for soil moisture
    if clip_min is not None or clip_max is not None:
        sm_xr_rescaled = sm_xr_rescaled.clip(min=clip_min, max=clip_max)

    return sm_xr_rescaled.astype("float32")


def rescale_to_coarse_values_anomaly_damping(
    sm_xr_coarse_res: xr.DataArray,
    sm_xr_downscaled: xr.DataArray,
    factor_lat: int = 10,
    factor_lon: int = 10,
    alpha: float = 1.0,
    clip_min: float | None = 0.0,
    clip_max: float | None = 1.0,
) -> xr.DataArray:
    """
    Rescale high-resolution predictions using an anomaly-preserving correction.

    The corrected field is calculated as:

        SM_final = SM_coarse_hr + alpha * (SM_pred - mean(SM_pred)_coarse_hr)

    This ensures that the mean of the high-resolution values within each coarse
    pixel is close to the original coarse-resolution value, while preserving the
    fine-scale spatial anomaly pattern of the downscaled prediction.

    Parameters
    ----------
    sm_xr_coarse_res : xr.DataArray
        Original coarse-resolution soil moisture field, e.g. 0.1°.
    sm_xr_downscaled : xr.DataArray
        Downscaled high-resolution soil moisture prediction, e.g. 0.01°.
    factor_lat, factor_lon : int
        Number of high-resolution pixels per coarse pixel.
        For 0.1° -> 0.01°, this is usually 10 and 10.
    alpha : float
        Damping factor for fine-scale anomalies.

        alpha = 1.0 keeps the full fine-scale anomaly amplitude.
        alpha = 0.5 keeps 50% of the predicted anomaly amplitude.
        alpha = 0.0 removes all fine-scale detail and returns only the coarse field
        mapped to the high-resolution grid.

    clip_min, clip_max : float or None
        Optional physical clipping range. For volumetric soil moisture, 0 to 1
        is usually reasonable. Set to None to disable either bound.

    Returns
    -------
    xr.DataArray
        Bias-corrected high-resolution soil moisture field.
    """

    if not 0 <= alpha:
        raise ValueError("alpha should usually be >= 0.")

    # 1. Aggregate the high-resolution prediction back to the coarse scale.
    pred_coarse = sm_xr_downscaled.coarsen(
        lat=factor_lat,
        lon=factor_lon,
        boundary="trim"
    ).mean()

    # 2. Put original coarse field onto the coarsened prediction grid.
    #    Nearest-neighbor is used because we want block assignment, not smoothing.
    coarse_on_pred_grid = sm_xr_coarse_res.interp(
        lat=pred_coarse.lat,
        lon=pred_coarse.lon,
        method="nearest"
    )

    # 3. Broadcast both coarse fields back to the high-resolution grid.
    pred_coarse_hr = pred_coarse.interp(
        lat=sm_xr_downscaled.lat,
        lon=sm_xr_downscaled.lon,
        method="nearest"
    )

    coarse_hr = coarse_on_pred_grid.interp(
        lat=sm_xr_downscaled.lat,
        lon=sm_xr_downscaled.lon,
        method="nearest"
    )

    # 4. Calculate the fine-scale anomaly of the prediction.
    pred_anomaly_hr = sm_xr_downscaled - pred_coarse_hr

    # 5. Add the damped anomaly to the original coarse value.
    sm_xr_rescaled = coarse_hr + alpha * pred_anomaly_hr

    # 6. Optional physical clipping.
    if clip_min is not None or clip_max is not None:
        sm_xr_rescaled = sm_xr_rescaled.clip(min=clip_min, max=clip_max)

    return sm_xr_rescaled.astype("float32")


def apply_rescaling():
    """
    use this function to apply rescaling to the downscaled SM images post-processing
    """
    cci_sm_dataset = 'esa_cci_sm_v9-2_MR_combined.nc'
    cci_sm_path = Path('../../../datasets/ESA_CCI_SM_GAPFILLED')
    sm_xr_coarse_res = xr.open_dataset(cci_sm_path / cci_sm_dataset).sortby('lat')

    version_dir = '../../../results/Iberia_v9-2_MR_1km'
    data_dir = Path(f'{version_dir}/datasets/high_res_no_rescaling')
    filenames = sorted(os.listdir(data_dir))
    sm_var = 'sm_high_res'
    output_dir = Path(f'{version_dir}/datasets/high_res_rescaled_blockwise')
    output_dir.mkdir(parents=True, exist_ok=True)

    sm_xr_downscaled_sample = xr.open_dataset(data_dir / filenames[0])
    sm_xr_coarse_res = preprocess.spatial_masking(sm_xr_coarse_res, sm_xr_downscaled_sample)

    for filename in filenames:
        try:
            sm_xr_downscaled = xr.open_dataset(data_dir / filename)
            sm_xr_coarse_res_t = sm_xr_coarse_res.sel(time=filename.split('.')[0])
            sm_xr_coarse_res_t = sm_xr_coarse_res_t['sm']

            sm_xr_downscaled[sm_var] = rescale_to_coarse_values_blockwise(sm_xr_coarse_res_t, sm_xr_downscaled[sm_var])
            sm_xr_downscaled.to_netcdf(output_dir / filename, encoding={sm_var: {'zlib': True, 'complevel': 6}})
        except Exception as e:
            print(f"Skipping {filename} due to error: {e}")
            print(traceback.format_exc())


def main():
    apply_rescaling()


if __name__ == "__main__":
    main()
