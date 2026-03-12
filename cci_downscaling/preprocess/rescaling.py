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
        method="linear"
    )

    # 3. Calculate the bias factor map
    bias_factors = truth_hr / (smoothed_pred + epsilon)

    # 4. Apply the bias correction to the original, detailed prediction
    sm_xr_rescaled = sm_xr_downscaled * bias_factors

    return sm_xr_rescaled.astype('float32')


def apply_rescaling():
    """
    use this function to apply rescaling to the downscaled SM images post-processing
    """
    cci_sm_dataset = 'esa_cci_sm_v9-1_gapfilled_combined.nc'
    cci_sm_path = Path('../../../datasets/ESA_CCI_SM_GAPFILLED')
    sm_xr_coarse_res = xr.open_dataset(cci_sm_path / cci_sm_dataset).sortby('lat')

    version_dir = '../../../results/Ebro_v4_v9-1_combined'
    data_dir = Path(f'{version_dir}/datasets/high_res_no_rescaling')
    filenames = sorted(os.listdir(data_dir))
    sm_var = 'sm_high_res'
    output_dir = Path(f'{version_dir}/datasets/high_res_rescaled')
    output_dir.mkdir(parents=True, exist_ok=True)

    sm_xr_downscaled_sample = xr.open_dataset(data_dir / filenames[0])
    sm_xr_coarse_res = preprocess.spatial_masking(sm_xr_coarse_res, sm_xr_downscaled_sample)

    for filename in filenames:
        try:
            sm_xr_downscaled = xr.open_dataset(data_dir / filename)
            sm_xr_coarse_res_t = sm_xr_coarse_res.sel(time=filename.split('.')[0])
            sm_xr_coarse_res_t = sm_xr_coarse_res_t['sm']

            sm_xr_downscaled[sm_var] = rescale_to_coarse_values(sm_xr_coarse_res_t, sm_xr_downscaled[sm_var])
            sm_xr_downscaled.to_netcdf(output_dir / filename, encoding={sm_var: {'zlib': True, 'complevel': 6}})
        except Exception as e:
            print(f"Skipping {filename} due to error: {e}")
            print(traceback.format_exc())


def main():
    apply_rescaling()


if __name__ == "__main__":
    main()
