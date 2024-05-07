import glob
import os
import c_reader
import c_preprocess
import b_ML_downscaling_esaccism_europe
import numpy as np
import xarray as xr
import rsroot
import pandas as pd
import joblib
from joblib import Parallel, delayed
import matplotlib.pyplot as plt
from pathlib import Path
import traceback
from h_utils import get_time, print_time

# datapath
datapath = os.path.join("..", "datasets")

# outpath depending on version
outpath = os.path.join("..", "results", "v13_po")

if not os.path.exists(outpath):
    os.makedirs(outpath)

predictors = ["ndvi", "elevation", "clay", "sand", "oc", "cropland", "forest", "herbaceous", "coarsecci"]


def downscale_sm(rf_regr, ndvi_xr, lc_xr, soil_xr, dem_xr, sm_xr_2downscale, sm_xr_coarse_res, t, spatial_res):

    try:
        if spatial_res == "high_res":
            sm_2downscale_daily = sm_xr_2downscale.isel(time=t)
            ndvi_xr_subset = ndvi_xr.sel(
                time=slice(sm_xr_2downscale.isel(time=t).time.values - np.timedelta64(15, "D"),
                           sm_xr_2downscale.isel(time=t).time.values + np.timedelta64(15, "D")))
            ndvi_ts = ndvi_xr_subset.mean("time")["ndvi"].to_series()

        else:
            sm_2downscale_daily = sm_xr_2downscale.isel(time=t)
            ndvi_ts = ndvi_xr.isel(time=t).to_series()

        tmp_df = pd.DataFrame({
            "ndvi": ndvi_ts,
            "elevation": dem_xr.to_series(),
            "clay": soil_xr["clay"].to_series(),
            "sand": soil_xr["sand"].to_series(),
            "oc": soil_xr["oc"].to_series(),
            "cropland": lc_xr["cropland"].to_series(),
            "forest": lc_xr["forest"].to_series(),
            "herbaceous": lc_xr["herbaceous"].to_series(),
            "coarsecci": sm_2downscale_daily.to_series()
        })

        date = pd.Timestamp(sm_xr_2downscale.time[t].values)
        tmp_df_2downscale = tmp_df.dropna(axis=0)

        if tmp_df_2downscale.size == 0:
            print("tmp_df_2downscale.size == 0")
            return

        # create empty xr dataset
        downscaled_sm_xr = xr.Dataset({
            "sm_"+spatial_res: xr.DataArray(
                data=np.nan,
                dims=["lat", "lon", "time"],
                coords={"lat": sm_2downscale_daily.lat.values,
                        "lon": sm_2downscale_daily.lon.values,
                        "time": [date]})})

        # apply RandomForestRegressor
        downscaled_sm = rf_regr.predict(tmp_df_2downscale)

        downscaled_sm = pd.Series(data=downscaled_sm.flatten(), index=tmp_df_2downscale.index)

        # mask extreme values
        downscaled_sm[downscaled_sm > 0.65] = 0.65
        downscaled_sm[downscaled_sm < 0] = 0

        downscaled_sm_full = pd.Series(index=tmp_df.index, dtype="float64")
        downscaled_sm_full[downscaled_sm.index] = downscaled_sm
        downscaled_sm_full = downscaled_sm_full.unstack(level=1)
        downscaled_sm_full = downscaled_sm_full.sort_index(ascending=False)

        downscaled_sm_xr["sm_"+spatial_res] = downscaled_sm_full

        # make sure that the average of high-resolution data is equal to coarse resolution
        new_lon = sm_xr_coarse_res.lon.values
        new_lat = sm_xr_coarse_res.lat.values

        resampled_xr = downscaled_sm_xr["sm_"+spatial_res].rolling({"lon": 5, "lat": 5}, center=True, min_periods=1).mean()
        resampled_xr = resampled_xr.interp(lat=new_lat, lon=new_lon, method="nearest")
        resampled_xr = resampled_xr.interp(lat=downscaled_sm_xr["sm_"+spatial_res].lat.values, lon=downscaled_sm_xr["sm_"+spatial_res].lon.values, method="nearest")
        rescaling_factors2 = (downscaled_sm_xr["sm_"+spatial_res] / resampled_xr)

        # TODO: fix and include rescaling factor
        """
        rescaling_factors = (sm_xr_coarse_res / resampled_xr)
        new_lon = downscaled_sm_xr["sm_"+spatial_res].lon.values
        new_lat = downscaled_sm_xr["sm_"+spatial_res].lat.values
        rescaling_factors = rescaling_factors.interp(lat=new_lat, lon=new_lon, method="nearest",
                                                     kwargs={"fill_value": "extrapolate"})

        rescaling_factors = rescaling_factors.transpose("lat", "lon")
        """

        downscaled_sm_xr["sm_" + spatial_res] = downscaled_sm_xr["sm_"+spatial_res].rolling({"lon": 5, "lat": 5}, center=True, min_periods=1).mean()
        downscaled_sm_xr["sm_" + spatial_res] = downscaled_sm_xr["sm_" + spatial_res] * rescaling_factors2 # * rescaling_factors TODO: fix and include rescaling factor

        downscaled_sm_xr["sm_"+spatial_res] = xr.where(downscaled_sm_xr["sm_"+spatial_res] > 0.65, 0.65, downscaled_sm_xr["sm_"+spatial_res])
        downscaled_sm_xr["sm_"+spatial_res] = xr.where(downscaled_sm_xr["sm_"+spatial_res] < 0, 0, downscaled_sm_xr["sm_"+spatial_res])

        # mask pixels with high % of water/urban (/ice)
        lc_mask = xr.DataArray(
            data=(lc_xr["urban"].values > 0.5) | (lc_xr["water"].values > 0.5) | (lc_xr["ice"].values > 0.5),
            dims=["lat", "lon"],
            coords={"lat": downscaled_sm_xr.lat.values,
                    "lon": downscaled_sm_xr.lon.values}
        )

        downscaled_sm_xr = xr.where(lc_mask == 1, np.nan, downscaled_sm_xr)
        downscaled_sm_xr = downscaled_sm_xr.rio.set_spatial_dims("lon", "lat")
        downscaled_sm_xr = downscaled_sm_xr.rio.write_crs(4326)

        output_dir = Path(f'{outpath}/datasets/{spatial_res}')
        output_dir.mkdir(parents=True, exist_ok=True)

        # save netcdf of downscaled SM
        downscaled_sm = downscaled_sm_xr["sm_" + spatial_res]
        downscaled_sm = downscaled_sm.expand_dims({"time": [date]})
        downscaled_sm.to_netcdf(output_dir / f"{str(date)[0:10]}.nc")

    except Exception as ex:
        print("error at time: " + str(t))
        print(ex)
        print(traceback.format_exc())
    return None


def downscale_C2M():
    # 1) ------------------------------------ downscaling to intermediate resolution --------------------------------- #
    # ---------------------------------------------------------------------------------------------------------------- #
    # 1.1) training model -------------------------------------------------------------------------------------------- #
    spatial_resolution = "medium_res"

    cci025_xr = xr.open_dataset(os.path.join(datapath, "ESA_CCI_SM_GAPFILLED", "esa_cci_sm_gapfilled.nc")).sortby('lat')
    cci125_xr = xr.open_dataset(os.path.join(datapath, "ESA_CCI_SM_GAPFILLED", "esa_cci_sm_gapfilled_coarse.nc")).sortby('lat')

    lc_xr = c_reader.read_lc(Path(f'{datapath}/CLC/europe'), spatial_resolution)
    soil_xr = c_reader.read_soil_properties(os.path.join(datapath, "SOIL"), spatial_resolution)
    dem_xr = c_reader.read_dem(os.path.join(datapath, "CopDEM"), spatial_resolution)

    filenames_cop = glob.glob(f'{datapath}/NDVI/NEW/NDVI_Copernicus_1km/*.nc')
    ndvi_xr = xr.open_mfdataset(filenames_cop, preprocess=c_reader.add_time_dim, concat_dim="time", combine="nested")

    bbox = {
        'min_lon': 6,
        'max_lon': 12,
        'min_lat': 43,
        'max_lat': 47
    }
    crop = True
    if crop:
        # ----- crop to test region -----
        cci025_xr = c_preprocess.spatial_masking_to_bbox(cci025_xr, bbox)
        cci125_xr = c_preprocess.spatial_masking_to_bbox(cci125_xr, bbox)
        lc_xr = c_preprocess.spatial_masking_to_bbox(lc_xr, bbox)
        soil_xr = c_preprocess.spatial_masking_to_bbox(soil_xr, bbox)
        dem_xr = c_preprocess.spatial_masking_to_bbox(dem_xr, bbox)
        ndvi_xr = c_preprocess.spatial_masking_to_bbox(ndvi_xr, bbox)
        # -------------------------------

    lc_xr = c_preprocess.upscale(lc_xr, dem_xr)

    ndvi_xr = c_preprocess.upscale(ndvi_xr, dem_xr)
    ndvi_xr = c_preprocess.get_daily_observations(ndvi_xr["ndvi"])

    # temporal masking NDVI - to match CCI-SM temporal coverage
    tmin = max(cci025_xr.time[0].values, ndvi_xr.time[0].values)
    tmax = min(cci025_xr.time[-1].values, ndvi_xr.time[-1].values)
    ndvi_xr = ndvi_xr.loc[dict(time=slice(tmin, tmax))]
    cci025_xr = cci025_xr.loc[dict(time=slice(tmin, tmax))]
    cci125_xr = cci125_xr.loc[dict(time=slice(tmin, tmax))]

    train = True

    if train:

        # resample predictors to CCI SM spatial resolution, and upscale CCI SM of a 5x factor
        ndvi_resampled_xr, dem_resampled_xr, soil_resampled_xr, lc_resampled_xr = c_preprocess.upscaling_predictors(
            ndvi_xr, dem_xr, soil_xr, lc_xr, cci025_xr)  # now all predictors have a resolution of 0.25°

        # train the RF model, and save it for future use
        b_ML_downscaling_esaccism_europe.extract_training_data(ndvi_resampled_xr, dem_resampled_xr, soil_resampled_xr,
                                                               lc_resampled_xr,
                                                               cci025_xr, cci125_xr, spatial_resolution, outpath)

        b_ML_downscaling_esaccism_europe.train_downscaling_models(spatial_resolution, outpath)

    # ---------------------------------------------------------------------------------------------------------------- #
    # 1.2) deploying the model (to be run independently from 1.1) ----------------------------------------------------

    rf_regr = joblib.load(os.path.join(outpath, "downscaling_models", spatial_resolution, "RFregressor.sav"))

    cci_resampled_xr = c_preprocess.resample_to_higher_res(dem_xr, cci025_xr, "soil_moisture", spatial_resolution)
    cci_resampled_xr = cci_resampled_xr["sm"]

    t_downscale = get_time()

    # parallel processing - downscaling to 0.05°
    all_timestamps = range(len(cci_resampled_xr.time))
    parallel_process = Parallel(n_jobs=25, prefer="threads") \
        (delayed(downscale_sm)(rf_regr, ndvi_xr, lc_xr, soil_xr, dem_xr, cci_resampled_xr,
                               cci025_xr["sm"].isel(time=t), t, "medium_res") for t in all_timestamps)

    print_time(t_downscale, 'downscale_sm', outpath)


def downscale_M2H():
    # 2) ----------------------------------------- downscaling to high resolution ------------------------------------ #
    # 2.1) training the model ---------------------------------------------------------------------------------------- #
    spatial_resolution = "high_res"

    cci025_xr = xr.open_dataset(os.path.join(datapath, "ESA_CCI_SM_GAPFILLED", "esa_cci_sm_gapfilled.nc")).sortby('lat')

    cci005_xr = c_reader.read_cci005_sm(os.path.join(outpath, "datasets", "medium_res"))
    cci005_xr = cci005_xr["sm_medium_res"]

    lc_xr = c_reader.read_lc(Path(f'{datapath}/CLC/europe'), "medium_res")
    soil_xr = c_reader.read_soil_properties(os.path.join(datapath, "SOIL"), "medium_res")
    dem_xr = c_reader.read_dem(os.path.join(datapath, "CopDEM"), "medium_res")

    filenames_cop = glob.glob(f'{datapath}/NDVI/NEW/NDVI_Copernicus_1km/*.nc')
    ndvi_xr = xr.open_mfdataset(filenames_cop, preprocess=c_reader.add_time_dim, concat_dim="time", combine="nested")

    bbox = {
        'min_lon': 6,
        'max_lon': 12,
        'min_lat': 43,
        'max_lat': 47
    }
    crop = True
    if crop:
        # ----- crop to test region -----
        cci025_xr = c_preprocess.spatial_masking_to_bbox(cci025_xr, bbox)
        lc_xr = c_preprocess.spatial_masking_to_bbox(lc_xr, bbox)
        soil_xr = c_preprocess.spatial_masking_to_bbox(soil_xr, bbox)
        dem_xr = c_preprocess.spatial_masking_to_bbox(dem_xr, bbox)
        ndvi_xr = c_preprocess.spatial_masking_to_bbox(ndvi_xr, bbox)
        # -------------------------------

    lc_xr = c_preprocess.upscale(lc_xr, dem_xr)

    ndvi_xr = c_preprocess.upscale(ndvi_xr, dem_xr)
    ndvi_xr = c_preprocess.get_daily_observations(ndvi_xr["ndvi"])

    # spatial masking
    cci005_xr = c_preprocess.spatial_masking(cci005_xr, dem_xr)

    # temporal masking NDVI - to match CCI-SM temporal coverage
    tmin = max(cci005_xr.time[0].values, ndvi_xr.time[0].values)
    tmax = min(cci005_xr.time[-1].values, ndvi_xr.time[-1].values)
    ndvi_xr = ndvi_xr.loc[dict(time=slice(tmin, tmax))]
    cci025_xr = cci025_xr.loc[dict(time=slice(tmin, tmax))]
    cci005_xr = cci005_xr.loc[dict(time=slice(tmin, tmax))]

    # train the RF model, and save it for future use
    b_ML_downscaling_esaccism_europe.extract_training_data(ndvi_xr, dem_xr, soil_xr, lc_xr,
                                                           cci005_xr, cci025_xr, spatial_resolution, outpath)

    b_ML_downscaling_esaccism_europe.train_downscaling_models(spatial_resolution, outpath)

    # 1.2) deploying the model --------------------------------------------------------------------------------------- #

    lc_xr = c_reader.read_lc(Path(f'{datapath}/CLC/europe'), "high_res")
    soil_xr = c_reader.read_soil_properties(os.path.join(datapath, "SOIL"), "high_res")
    dem_xr = c_reader.read_dem(os.path.join(datapath, "CopDEM"), "high_res")

    ndvi_xr = xr.open_mfdataset(filenames_cop, preprocess=c_reader.add_time_dim, concat_dim="time", combine="nested")

    crop = True
    if crop:
        # ----- crop to test region -----
        lc_xr = c_preprocess.spatial_masking_to_bbox(lc_xr, bbox)
        soil_xr = c_preprocess.spatial_masking_to_bbox(soil_xr, bbox)
        dem_xr = c_preprocess.spatial_masking_to_bbox(dem_xr, bbox)
        ndvi_xr = c_preprocess.spatial_masking_to_bbox(ndvi_xr, bbox)
        # -------------------------------

    lc_xr = c_preprocess.upscale(lc_xr, dem_xr)

    ndvi_xr = c_preprocess.upscale(ndvi_xr, dem_xr)

    # spatial masking
    cci005_xr = c_preprocess.spatial_masking(cci005_xr, dem_xr)
    cci_cropped_xr = c_preprocess.spatial_masking(cci005_xr, dem_xr)

    # temporal masking - it only interests NDVI and CCI-SM
    tmin = max(cci005_xr.time[0].values, ndvi_xr.time[0].values)
    tmax = min(cci005_xr.time[-1].values, ndvi_xr.time[-1].values)
    ndvi_xr = ndvi_xr.loc[dict(time=slice(tmin, tmax))]
    cci005_xr = cci005_xr.loc[dict(time=slice(tmin, tmax))]
    cci_cropped_xr = cci_cropped_xr.loc[dict(time=slice(tmin, tmax))]

    cci_resampled_xr = c_preprocess.resample_to_higher_res(dem_xr, cci_cropped_xr, "cci",
                                                           "high_res")  # why here cci and in C2M "soil_moisture"?

    rf_regr = joblib.load(os.path.join(outpath, "downscaling_models", "high_res", "RFregressor.sav"))

    all_timestamps = range(len(cci_cropped_xr.time))
    parallel_process = Parallel(n_jobs=25, prefer="threads") \
        (delayed(downscale_sm)(rf_regr, ndvi_xr, lc_xr, soil_xr, dem_xr, cci_resampled_xr,
                               cci_cropped_xr.isel(time=t), t, "high_res") for t in all_timestamps)


if __name__ == "__main__":
    t_program = get_time()
    downscale_M2H()
    print_time(t_program, 'downscale_M2H', outpath)
