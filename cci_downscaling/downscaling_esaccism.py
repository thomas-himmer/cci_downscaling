import glob
import reader
from cci_downscaling.preprocess import preprocess
import ML_downscaling_esaccism
import numpy as np
import xarray as xr
import pandas as pd
import joblib
from joblib import Parallel, delayed
from pathlib import Path
import traceback
from cci_downscaling.utils import get_time, print_time, log_ancillary_data

# datapath
datapath = Path('../../datasets')

# outpath depending on version
outpath = Path('../../results/v33_ebro_gapfilled_LST+NDVI')
outpath.mkdir(parents=True, exist_ok=True)

# bounding box for cropping
bbox = {
        'region': 'Ebro',
        'min_lon': -6,
        'max_lon': 3.5,
        'min_lat': 40,
        'max_lat': 44
    }

# define exact coordinates for interpolation
lat_001, lon_001 = reader.get_coords_range(bbox, 0.01)
lat_005, lon_005 = reader.get_coords_range(bbox, 0.05)
lat_025, lon_025 = reader.get_coords_range(bbox, 0.25)
lat_125, lon_125 = reader.get_coords_range(bbox, 1.25)


predictors = ["ndvi", "lst", "elevation", "clay", "sand", "oc", "cropland", "forest", "herbaceous", "coarsecci"]


def downscale_sm(rf_regr, ndvi_xr, lst_xr, lc_xr, soil_xr, dem_xr, sm_xr_2downscale, sm_xr_coarse_res, t, spatial_res):

    try:
        if spatial_res == "high_res":
            ndvi_xr_subset = ndvi_xr.sel(
                time=slice(sm_xr_2downscale.isel(time=t).time.values - np.timedelta64(15, "D"),
                           sm_xr_2downscale.isel(time=t).time.values + np.timedelta64(15, "D")))
            ndvi_ts = ndvi_xr_subset.mean("time").to_series()

        else:
            ndvi_ts = ndvi_xr.isel(time=t).to_series()

        sm_2downscale_daily = sm_xr_2downscale.isel(time=t)
        lst_ts = lst_xr.isel(time=t).to_series()

        tmp_df = pd.DataFrame({
            "ndvi": ndvi_ts,
            "lst": lst_ts,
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

        rescaling_factors = (sm_xr_coarse_res / resampled_xr)
        new_lon = downscaled_sm_xr["sm_"+spatial_res].lon.values
        new_lat = downscaled_sm_xr["sm_"+spatial_res].lat.values
        rescaling_factors = rescaling_factors.interp(lat=new_lat, lon=new_lon, method="nearest",
                                                     kwargs={"fill_value": "extrapolate"})

        rescaling_factors = rescaling_factors.transpose("lat", "lon")

        downscaled_sm_xr["sm_" + spatial_res] = downscaled_sm_xr["sm_"+spatial_res].rolling({"lon": 5, "lat": 5}, center=True, min_periods=1).mean()
        downscaled_sm_xr["sm_" + spatial_res] = downscaled_sm_xr["sm_" + spatial_res] * rescaling_factors2 * rescaling_factors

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
        downscaled_sm.to_netcdf(
            output_dir / f"{str(date)[0:10]}.nc",
            encoding={v: {'zlib': True, 'complevel': 6} for v in downscaled_sm.data_vars}
        )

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

    sm_xr_025 = xr.open_dataset(datapath / 'ESA_CCI_SM_GAPFILLED' / 'esa_cci_sm_gapfilled.nc').sortby('lat')
    sm_xr_125 = xr.open_dataset(datapath / 'ESA_CCI_SM_GAPFILLED' / 'esa_cci_sm_gapfilled_coarse.nc').sortby('lat')

    lc_xr = reader.read_lc(datapath / 'CLC' / 'europe', spatial_resolution)
    soil_xr = reader.read_soil_properties(datapath / 'SOIL', spatial_resolution)
    dem_xr = reader.read_dem(datapath / 'CopDEM', spatial_resolution)

    ndvi_dataset = 'NDVI_Copernicus_1km_ts_interp_noext.nc'
    ndvi_xr = xr.open_dataset(datapath / 'NDVI' / ndvi_dataset)

    #lst_dataset = 'esacci.LST.day.L3C.LST.MODIS.Terra.MODIST.3-00.DAY'
    #filenames_lst = glob.glob(f"{datapath}/LST/{lst_dataset}/{bbox['region']}/*.nc")
    lst_dataset = 'seamless_1km_Ebro_daytime_LST_2015-2018'
    filenames_lst = glob.glob(f"{datapath}/LST/gapfilled/{lst_dataset}/*.nc")
    lst_xr = xr.open_mfdataset(filenames_lst, preprocess=reader.add_time_dim_lst, concat_dim="time", combine="nested")

    log_ancillary_data(ndvi_dataset, outpath)
    log_ancillary_data(lst_dataset, outpath)

    crop = True
    if crop:
        # ----- crop to bounding box -----
        sm_xr_025 = preprocess.spatial_masking_to_bbox(sm_xr_025, bbox)
        sm_xr_125 = preprocess.spatial_masking_to_bbox(sm_xr_125, bbox)
        lc_xr = preprocess.spatial_masking_to_bbox(lc_xr, bbox)
        soil_xr = preprocess.spatial_masking_to_bbox(soil_xr, bbox)
        dem_xr = preprocess.spatial_masking_to_bbox(dem_xr, bbox)
        ndvi_xr = preprocess.spatial_masking_to_bbox(ndvi_xr, bbox)
        lst_xr = preprocess.spatial_masking_to_bbox(lst_xr, bbox)
        # -------------------------------

    # interpolate datasets to exact coordinates
    ndvi_xr = ndvi_xr.interp(lat=lat_001, lon=lon_001)
    lst_xr = lst_xr.interp(lat=lat_001, lon=lon_001)
    lc_xr = lc_xr.interp(lat=lat_005, lon=lon_005)
    soil_xr = soil_xr.interp(lat=lat_005, lon=lon_005)
    dem_xr = dem_xr.interp(lat=lat_005, lon=lon_005)
    sm_xr_025 = sm_xr_025.interp(lat=lat_025, lon=lon_025)
    sm_xr_125 = sm_xr_125.interp(lat=lat_125, lon=lon_125)

    lst_xr = lst_xr["lst"]
    ndvi_xr = preprocess.get_daily_observations(ndvi_xr["ndvi"])

    # temporal masking NDVI and LST - to match CCI-SM temporal coverage
    tmin = max(sm_xr_025.time[0].values, ndvi_xr.time[0].values, lst_xr.time[0].values)
    tmax = min(sm_xr_025.time[-1].values, ndvi_xr.time[-1].values, lst_xr.time[-1].values)
    ndvi_xr = ndvi_xr.loc[dict(time=slice(tmin, tmax))]
    lst_xr = lst_xr.loc[dict(time=slice(tmin, tmax))]
    sm_xr_025 = sm_xr_025.loc[dict(time=slice(tmin, tmax))]
    sm_xr_125 = sm_xr_125.loc[dict(time=slice(tmin, tmax))]

    # coarsen predictors for training and deployment of the model
    lst_xr_005 = preprocess.coarsen_by_factor_5(lst_xr)
    ndvi_xr_005 = preprocess.coarsen_by_factor_5(ndvi_xr)
    lst_xr_025 = preprocess.coarsen_by_factor_5(lst_xr_005)
    ndvi_xr_025 = preprocess.coarsen_by_factor_5(ndvi_xr_005)
    lc_xr_025 = preprocess.coarsen_by_factor_5(lc_xr)
    soil_xr_025 = preprocess.coarsen_by_factor_5(soil_xr)
    dem_xr_025 = preprocess.coarsen_by_factor_5(dem_xr)

    train = True
    if train:
        # train the RF model, and save it for future use
        ML_downscaling_esaccism.extract_training_data(ndvi_xr_025, lst_xr_025,
                                                      dem_xr_025, soil_xr_025, lc_xr_025,
                                                      sm_xr_025, sm_xr_125,
                                                      spatial_resolution, outpath)

        ML_downscaling_esaccism.train_downscaling_models(spatial_resolution, outpath)

    # ---------------------------------------------------------------------------------------------------------------- #
    # 1.2) deploying the model (to be run independently from 1.1) ----------------------------------------------------

    rf_regr = joblib.load(outpath / 'downscaling_models' / spatial_resolution / 'RFregressor.sav')

    model_eval = True
    if model_eval:
        # downscaling 1.25° to 0.25° for evaluation of model accuracy (optional)
        t_downscale = get_time()
        all_timestamps = range(len(sm_xr_025.time))
        parallel_process = Parallel(n_jobs=25, prefer="threads") \
            (delayed(downscale_sm)(rf_regr, ndvi_xr_025, lst_xr_025, lc_xr_025, soil_xr_025, dem_xr_025, sm_xr_025["sm"],
                                   sm_xr_125["sm"].isel(time=t), t, "coarse_res") for t in all_timestamps)

        print_time(t_downscale, 'downscale_COARSE', outpath)

    sm_xr_005 = sm_xr_025.interp(lat=lat_005, lon=lon_005)
    sm_xr_005 = sm_xr_005["sm"]

    t_downscale = get_time()

    # parallel processing - downscaling to 0.05°
    all_timestamps = range(len(sm_xr_005.time))
    parallel_process = Parallel(n_jobs=25, prefer="threads") \
        (delayed(downscale_sm)(rf_regr, ndvi_xr_005, lst_xr_005, lc_xr, soil_xr, dem_xr, sm_xr_005,
                               sm_xr_025["sm"].isel(time=t), t, "medium_res") for t in all_timestamps)

    print_time(t_downscale, 'downscale_sm', outpath)


def downscale_M2H():
    # 2) ----------------------------------------- downscaling to high resolution ------------------------------------ #
    # 2.1) training the model ---------------------------------------------------------------------------------------- #
    spatial_resolution = "high_res"

    sm_xr_025 = xr.open_dataset(datapath / 'ESA_CCI_SM_GAPFILLED' / 'esa_cci_sm_gapfilled.nc').sortby('lat')

    sm_xr_005 = reader.read_cci005_sm(outpath / 'datasets' / 'medium_res')
    sm_xr_005 = sm_xr_005["sm_medium_res"]

    lc_xr = reader.read_lc(Path(f'{datapath}/CLC/europe'), "medium_res")
    soil_xr = reader.read_soil_properties(datapath / 'SOIL', 'medium_res')
    dem_xr = reader.read_dem(datapath / 'CopDEM', 'medium_res')

    ndvi_dataset = 'NDVI_Copernicus_1km_ts_interp_noext.nc'
    ndvi_xr = xr.open_dataset(datapath / 'NDVI' / ndvi_dataset)

    #lst_dataset = 'esacci.LST.day.L3C.LST.MODIS.Terra.MODIST.3-00.DAY'
    #filenames_lst = glob.glob(f"{datapath}/LST/{lst_dataset}/{bbox['region']}/*.nc")
    lst_dataset = 'seamless_1km_Ebro_daytime_LST_2015-2018'
    filenames_lst = glob.glob(f"{datapath}/LST/gapfilled/{lst_dataset}/*.nc")
    lst_xr = xr.open_mfdataset(filenames_lst, preprocess=reader.add_time_dim_lst, concat_dim="time", combine="nested")

    log_ancillary_data(ndvi_dataset, outpath)
    log_ancillary_data(lst_dataset, outpath)

    crop = True
    if crop:
        # ----- crop to bounding box -----
        sm_xr_025 = preprocess.spatial_masking_to_bbox(sm_xr_025, bbox)
        lc_xr = preprocess.spatial_masking_to_bbox(lc_xr, bbox)
        soil_xr = preprocess.spatial_masking_to_bbox(soil_xr, bbox)
        dem_xr = preprocess.spatial_masking_to_bbox(dem_xr, bbox)
        ndvi_xr = preprocess.spatial_masking_to_bbox(ndvi_xr, bbox)
        lst_xr = preprocess.spatial_masking_to_bbox(lst_xr, bbox)
        # -------------------------------

    # interpolate datasets to exact coordinates
    ndvi_xr = ndvi_xr.interp(lat=lat_001, lon=lon_001)
    lst_xr = lst_xr.interp(lat=lat_001, lon=lon_001)
    lc_xr = lc_xr.interp(lat=lat_005, lon=lon_005)
    soil_xr = soil_xr.interp(lat=lat_005, lon=lon_005)
    dem_xr = dem_xr.interp(lat=lat_005, lon=lon_005)
    sm_xr_025 = sm_xr_025.interp(lat=lat_025, lon=lon_025)

    lst_xr = lst_xr["lst"]
    ndvi_xr = preprocess.get_daily_observations(ndvi_xr["ndvi"])

    # temporal masking NDVI and LST - to match CCI-SM temporal coverage
    tmin = max(sm_xr_005.time[0].values, ndvi_xr.time[0].values, lst_xr.time[0].values)
    tmax = min(sm_xr_005.time[-1].values, ndvi_xr.time[-1].values, lst_xr.time[-1].values)
    ndvi_xr = ndvi_xr.loc[dict(time=slice(tmin, tmax))]
    lst_xr = lst_xr.loc[dict(time=slice(tmin, tmax))]
    sm_xr_025 = sm_xr_025.loc[dict(time=slice(tmin, tmax))]
    sm_xr_005 = sm_xr_005.loc[dict(time=slice(tmin, tmax))]

    # coarsen predictors for training and deployment of the model
    lst_xr_005 = preprocess.coarsen_by_factor_5(lst_xr)
    ndvi_xr_005 = preprocess.coarsen_by_factor_5(ndvi_xr)

    # train the RF model, and save it for future use
    ML_downscaling_esaccism.extract_training_data(ndvi_xr_005, lst_xr_005,
                                                  dem_xr, soil_xr, lc_xr,
                                                  sm_xr_005, sm_xr_025,
                                                  spatial_resolution, outpath)

    ML_downscaling_esaccism.train_downscaling_models(spatial_resolution, outpath)

    # 1.2) deploying the model --------------------------------------------------------------------------------------- #

    lc_xr = reader.read_lc(Path(f'{datapath}/CLC/europe'), "high_res")
    soil_xr = reader.read_soil_properties(datapath / 'SOIL', 'high_res')
    dem_xr = reader.read_dem(datapath / 'CopDEM', 'high_res')

    crop = True
    if crop:
        # ----- crop to bounding box -----
        lc_xr = preprocess.spatial_masking_to_bbox(lc_xr, bbox)
        soil_xr = preprocess.spatial_masking_to_bbox(soil_xr, bbox)
        dem_xr = preprocess.spatial_masking_to_bbox(dem_xr, bbox)
        # -------------------------------

    lc_xr = lc_xr.interp(lat=lat_001, lon=lon_001)
    soil_xr = soil_xr.interp(lat=lat_001, lon=lon_001)
    dem_xr = dem_xr.interp(lat=lat_001, lon=lon_001)

    sm_xr_001 = sm_xr_005.interp(lat=lat_001, lon=lon_001)
    # smooth sm_xr_001 here? See preprocess.resample_to_higher_res.

    rf_regr = joblib.load(outpath / 'downscaling_models' / 'high_res' / 'RFregressor.sav')

    t_downscale = get_time()

    all_timestamps = range(len(sm_xr_005.time))
    parallel_process = Parallel(n_jobs=25, prefer="threads") \
        (delayed(downscale_sm)(rf_regr, ndvi_xr, lst_xr, lc_xr, soil_xr, dem_xr, sm_xr_001,
                               sm_xr_005.isel(time=t), t, "high_res") for t in all_timestamps)

    print_time(t_downscale, 'downscale_sm', outpath)


if __name__ == "__main__":
    t_program = get_time()
    downscale_C2M()
    print_time(t_program, 'downscale_C2M', outpath)
