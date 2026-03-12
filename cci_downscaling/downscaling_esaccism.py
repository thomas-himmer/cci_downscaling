import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
import cmocean.cm as cmo
import joblib
from joblib import Parallel, delayed
from pathlib import Path
import traceback

import reader
import ML_downscaling_esaccism
from cci_downscaling.plotting import plot, plot_bbox_subsets
from cci_downscaling.preprocess import preprocess
from cci_downscaling.preprocess.rescaling import rescale_to_coarse_values
from cci_downscaling.utils import get_time, print_time, log_ancillary_data

# paths for data and results
datapath = Path('../../datasets')
results_path = Path('../../results')

# time range for downscaling
start_date = "2014-01-01"
end_date = "2020-12-30"

# config variables
plot_ancillary = False   # whether to plot ancillary datasets for bbox
train = True    # whether to train the downscaling model or use the existing one
model_eval = True   # whether to downscale 1.25° to 0.25° for evaluation of model accuracy
rescale_to_coarse = False    # whether to rescale the downscaled average to coarse resolution
sample_training_data_M2H = True    # whether to reduce training data size in the M2H model by sampling

# predictors to use for training and deploying the downscaling model
predictors = ["ndvi", "lst", "elevation", "clay", "sand", "oc", "cropland", "forest", "herbaceous", "coarse_cci"]

# CCI SM .nc to downscale
cci_sm_dataset = 'esa_cci_sm_v9-1_gapfilled_combined.nc'

# directory or .nc-file to use for NDVI dataset
ndvi_dataset = 'NDVI_Copernicus_1km_ts_interp_noext_landmasked_cropped'

# directory to use for LST dataset
lst_dataset = 'seamless_1km_Mediterranean_daytime_LST_2014-2020'

lc_path = Path('CLC/europe_landmasked_cropped')


def downscale_sm(outpath, rf_regr, ndvi_xr, lst_xr, lc_xr, soil_xr, dem_xr, sm_xr_2downscale, sm_xr_coarse_res, t, spatial_res):
    sm_var = "sm_" + spatial_res
    try:
        sm_2downscale_daily = sm_xr_2downscale.isel(time=t)

        tmp_df = pd.DataFrame({
            "elevation": dem_xr.to_series(),
            "clay": soil_xr["clay"].to_series(),
            "sand": soil_xr["sand"].to_series(),
            "oc": soil_xr["oc"].to_series(),
            "cropland": lc_xr["cropland"].to_series(),
            "forest": lc_xr["forest"].to_series(),
            "herbaceous": lc_xr["herbaceous"].to_series(),
            "coarse_cci": sm_2downscale_daily.to_series()
        })

        if 'lst' in predictors:
            lst_ts = lst_xr.isel(time=t).to_series()
            tmp_df.insert(0, 'lst', lst_ts)

        if 'ndvi' in predictors:
            if spatial_res == "high_res":
                ndvi_xr_subset = ndvi_xr.sel(
                    time=slice(sm_xr_2downscale.isel(time=t).time.values - np.timedelta64(15, "D"),
                               sm_xr_2downscale.isel(time=t).time.values + np.timedelta64(15, "D")))
                ndvi_ts = ndvi_xr_subset.mean("time").to_series()
            else:
                ndvi_ts = ndvi_xr.isel(time=t).to_series()
            tmp_df.insert(0, 'ndvi', ndvi_ts)

        date = pd.Timestamp(sm_xr_2downscale.time[t].values)
        tmp_df_2downscale = tmp_df.dropna(axis=0)

        if tmp_df_2downscale.size == 0:
            print("tmp_df_2downscale.size == 0")
            return

        # create empty xr dataset
        downscaled_sm_xr = xr.Dataset({
            sm_var: xr.DataArray(
                data=np.nan,
                dims=["lat", "lon", "time"],
                coords={"lat": sm_2downscale_daily.lat.values,
                        "lon": sm_2downscale_daily.lon.values,
                        "time": [date]})})

        # apply RandomForestRegressor
        downscaled_sm = rf_regr.predict(tmp_df_2downscale)

        # cast to float32
        downscaled_sm = downscaled_sm.astype("float32")

        downscaled_sm = pd.Series(data=downscaled_sm.flatten(), index=tmp_df_2downscale.index)

        # mask extreme values
        downscaled_sm[downscaled_sm > 0.65] = 0.65
        downscaled_sm[downscaled_sm < 0] = 0

        downscaled_sm_full = pd.Series(index=tmp_df.index, dtype="float32")
        downscaled_sm_full[downscaled_sm.index] = downscaled_sm
        downscaled_sm_full = downscaled_sm_full.unstack(level=1)
        downscaled_sm_full = downscaled_sm_full.sort_index(ascending=False)

        downscaled_sm_xr[sm_var] = downscaled_sm_full

        if rescale_to_coarse:
            downscaled_sm_xr[sm_var] = rescale_to_coarse_values(sm_xr_coarse_res, downscaled_sm_xr[sm_var])

        downscaled_sm_xr[sm_var] = xr.where(downscaled_sm_xr[sm_var] > 0.65, 0.65, downscaled_sm_xr[sm_var])
        downscaled_sm_xr[sm_var] = xr.where(downscaled_sm_xr[sm_var] < 0, 0, downscaled_sm_xr[sm_var])

        # mask pixels with high % of water/urban/ice
        lc_mask = xr.DataArray(
            data=(lc_xr["urban"].values > 0.5) | (lc_xr["water"].values > 0.5) | (lc_xr["ice"].values > 0.5),
            dims=["lat", "lon"],
            coords={"lat": downscaled_sm_xr.lat.values,
                    "lon": downscaled_sm_xr.lon.values}
        )

        downscaled_sm_xr = xr.where(lc_mask == 1, np.nan, downscaled_sm_xr)
        downscaled_sm_xr = downscaled_sm_xr.rio.set_spatial_dims("lon", "lat")
        downscaled_sm_xr = downscaled_sm_xr.rio.write_crs(4326)

        output_dir = Path(f'{outpath}/datasets/{spatial_res}' + ('' if rescale_to_coarse else '_no_rescaling'))
        output_dir.mkdir(parents=True, exist_ok=True)

        # save netcdf of downscaled SM
        downscaled_sm = downscaled_sm_xr[sm_var]
        downscaled_sm = downscaled_sm.expand_dims({"time": [date]})
        downscaled_sm.to_netcdf(output_dir / f"{str(date)[0:10]}.nc", encoding={sm_var: {'zlib': True, 'complevel': 6}})

    except Exception as ex:
        print("error at time: " + str(t))
        print(ex)
        print(traceback.format_exc())
    return None


def downscale_C2M(outpath, bbox):
    # 1) downscaling to intermediate resolution ------------------------------------------------------------------------
    print(f"downscaling to medium resolution.")

    # 1.1) open and preprocess SM and dynamic ancillary data -----------------------------------------------------------

    spatial_resolution = "medium_res"

    sm_xr_025 = xr.open_dataset(datapath / 'ESA_CCI_SM_GAPFILLED' / cci_sm_dataset).sortby('lat')
    sm_xr_025 = preprocess.spatial_masking_to_bbox(sm_xr_025["sm"], bbox).sel(time=slice(start_date, end_date))
    log_ancillary_data(cci_sm_dataset, outpath)

    lon_005, lat_005 = reader.get_coords_range_xr(sm_xr_025, 0.05)
    lon_001, lat_001 = reader.get_coords_range_xr(sm_xr_025, 0.01)

    # coarsen CCI SM to 1.25° for training the C2M model
    sm_xr_125 = preprocess.coarsen_by_factor_5(sm_xr_025)

    ndvi_xr = lst_xr = xr.DataArray(dims=["time"], coords={"time": sm_xr_025.time.values})
    ndvi_xr_005 = ndvi_xr_025 = lst_xr_005 = lst_xr_025 = None

    if 'ndvi' in predictors:
        ndvi_xr = reader.read_ndvi(datapath, ndvi_dataset, outpath, bbox, sm_xr_025.time.values, lat_001, lon_001)
        ndvi_xr_005 = preprocess.coarsen_by_factor_5(ndvi_xr)
        ndvi_xr_025 = preprocess.coarsen_by_factor_5(ndvi_xr_005)
        print("NDVI read.")

    if 'lst' in predictors:
        lst_xr = reader.read_lst(datapath, lst_dataset, outpath, bbox, start_date, end_date, lat_001, lon_001)
        lst_xr_005 = preprocess.coarsen_by_factor_5(lst_xr)
        lst_xr_025 = preprocess.coarsen_by_factor_5(lst_xr_005)
        print("LST read.")

    # Temporal masking NDVI and LST to match CCI-SM temporal coverage
    ndvi_xr, lst_xr, sm_xr_025 = xr.align(ndvi_xr, lst_xr, sm_xr_025, join='inner', exclude=["lat", "lon"])

    # 1.2) open and preprocess static ancillary data -------------------------------------------------------------------

    # open ancillary datasets
    lc_xr = reader.read_lc(datapath / lc_path, spatial_resolution)
    soil_xr = reader.read_soil_properties(datapath / 'SOIL', spatial_resolution)
    dem_xr = reader.read_dem(datapath / 'CopDEM', spatial_resolution)

    # crop datasets to bounding box
    lc_xr = preprocess.spatial_masking_to_bbox(lc_xr, bbox)
    soil_xr = preprocess.spatial_masking_to_bbox(soil_xr, bbox)
    dem_xr = preprocess.spatial_masking_to_bbox(dem_xr, bbox)

    # interpolate datasets to exact coordinates
    lc_xr = lc_xr.interp(lat=lat_005, lon=lon_005)
    soil_xr = soil_xr.interp(lat=lat_005, lon=lon_005)
    dem_xr = dem_xr.interp(lat=lat_005, lon=lon_005)

    # coarsen datasets for training and deployment of the model
    lc_xr_025 = preprocess.coarsen_by_factor_5(lc_xr)
    soil_xr_025 = preprocess.coarsen_by_factor_5(soil_xr)
    dem_xr_025 = preprocess.coarsen_by_factor_5(dem_xr)

    ancillary_plots_path = outpath / 'plots' / 'ancillary'
    ancillary_plots_path.mkdir(parents=True, exist_ok=True)
    if plot_ancillary:
        plot(sm_xr_025.mean('time'), ancillary_plots_path, 'sm_xr_025', None)
        plot(sm_xr_125.mean('time'), ancillary_plots_path, 'sm_xr_125', None)
        plot(ndvi_xr.mean('time'), ancillary_plots_path, 'ndvi_xr', None, cbar_title='NDVI [-]', cmap=cmo.algae)
        plot(ndvi_xr_005.mean('time'), ancillary_plots_path, 'ndvi_xr_005', None, cbar_title='NDVI [-]', cmap=cmo.algae)
        plot(ndvi_xr_025.mean('time'), ancillary_plots_path, 'ndvi_xr_025', None, cbar_title='NDVI [-]', cmap=cmo.algae)
        plot(lst_xr.mean('time'), ancillary_plots_path, 'lst_xr', None, cbar_title='LST [°C]', cmap=cmo.thermal)
        plot(lst_xr_005.mean('time'), ancillary_plots_path, 'lst_xr_005', None, cbar_title='LST [°C]', cmap=cmo.thermal)
        plot(lst_xr_025.mean('time'), ancillary_plots_path, 'lst_xr_025', None, cbar_title='LST [°C]', cmap=cmo.thermal)
        plot(dem_xr, ancillary_plots_path, 'dem_xr', None, cbar_title='Elevation [m]', cmap='YlGnBu', vmin=0)
        plot(dem_xr_025, ancillary_plots_path, 'dem_xr_025', None, cbar_title='Elevation [m]', cmap='YlGnBu', vmin=0)

        for var in lc_xr.data_vars:
            plot(lc_xr[var], ancillary_plots_path, f'lc_xr.{var}', None, cbar_title=f'{var} coverage [%]', cmap='viridis')
        for var in lc_xr_025.data_vars:
            plot(lc_xr_025[var], ancillary_plots_path, f'lc_xr_025.{var}', None, cbar_title=f'{var} coverage [%]', cmap='viridis')
        for var in soil_xr.data_vars:
            plot(soil_xr[var], ancillary_plots_path, f'soil_xr.{var}', None, cbar_title=f'{var} fraction', cmap='viridis')
        for var in soil_xr_025.data_vars:
            plot(soil_xr_025[var], ancillary_plots_path, f'soil_xr_025.{var}', None, cbar_title=f'{var} fraction', cmap='viridis')

        plt.close('all')

    # 1.3) training the model ------------------------------------------------------------------------------------------
    if train:
        # train the RF model, and save it for future use
        ML_downscaling_esaccism.extract_training_data(ndvi_xr_025, lst_xr_025,
                                                      dem_xr_025, soil_xr_025, lc_xr_025,
                                                      sm_xr_025, sm_xr_125,
                                                      spatial_resolution, outpath)

        ML_downscaling_esaccism.train_downscaling_models(spatial_resolution, outpath)

    # 1.4) deploying the model -----------------------------------------------------------------------------------------

    rf_regr = joblib.load(outpath / 'downscaling_models' / spatial_resolution / 'RFregressor.sav')

    if model_eval:
        # downscaling 1.25° to 0.25° for evaluation of model accuracy (optional)
        t_downscale = get_time()
        all_timestamps = range(len(sm_xr_025.time))
        parallel_process = Parallel(n_jobs=15, prefer="threads") \
            (delayed(downscale_sm)(outpath, rf_regr, ndvi_xr_025, lst_xr_025, lc_xr_025, soil_xr_025, dem_xr_025, sm_xr_025,
                                   sm_xr_125.isel(time=t), t, "coarse_res") for t in all_timestamps)

        print_time(t_downscale, 'downscale_COARSE', outpath)

    # interpolate CCI SM to 0.05° grid as the downscaling target
    sm_xr_005 = sm_xr_025.interp(lat=lat_005, lon=lon_005, method="nearest")
    plot(sm_xr_005.mean('time'), ancillary_plots_path, 'sm_xr_005', None)

    t_downscale = get_time()

    # parallel processing - downscaling to 0.05°
    all_timestamps = range(len(sm_xr_005.time))
    parallel_process = Parallel(n_jobs=15, prefer="threads") \
        (delayed(downscale_sm)(outpath, rf_regr, ndvi_xr_005, lst_xr_005, lc_xr, soil_xr, dem_xr, sm_xr_005,
                               sm_xr_025.isel(time=t), t, "medium_res") for t in all_timestamps)

    print_time(t_downscale, 'downscale_sm', outpath)


def downscale_M2H(outpath, bbox):
    # 2) downscaling to high resolution --------------------------------------------------------------------------------
    print(f"downscaling to high resolution.")

    # 2.1) open and preprocess SM and dynamic ancillary data -----------------------------------------------------------

    spatial_resolution = "high_res"

    sm_xr_025 = xr.open_dataset(datapath / 'ESA_CCI_SM_GAPFILLED' / cci_sm_dataset).sortby('lat')
    sm_xr_025 = preprocess.spatial_masking_to_bbox(sm_xr_025["sm"], bbox).sel(time=slice(start_date, end_date))
    log_ancillary_data(cci_sm_dataset, outpath)

    lon_005, lat_005 = reader.get_coords_range_xr(sm_xr_025, 0.05)
    lon_001, lat_001 = reader.get_coords_range_xr(sm_xr_025, 0.01)

    sm_xr_005 = reader.read_cci005_sm(outpath / 'datasets' / ('medium_res' + ('' if rescale_to_coarse else '_no_rescaling')))
    sm_xr_005 = sm_xr_005["sm_medium_res"]

    ndvi_xr = lst_xr = xr.DataArray(dims=["time"], coords={"time": sm_xr_025.time.values})
    ndvi_xr_005 = lst_xr_005 = None

    if 'ndvi' in predictors:
        ndvi_xr = reader.read_ndvi(datapath, ndvi_dataset, outpath, bbox, sm_xr_025.time.values, lat_001, lon_001)
        ndvi_xr_005 = preprocess.coarsen_by_factor_5(ndvi_xr)

    if 'lst' in predictors:
        lst_xr = reader.read_lst(datapath, lst_dataset, outpath, bbox, start_date, end_date, lat_001, lon_001)
        lst_xr_005 = preprocess.coarsen_by_factor_5(lst_xr)

    # Temporal masking NDVI and LST to match CCI-SM temporal coverage
    ndvi_xr, lst_xr, sm_xr_025, sm_xr_005 = xr.align(ndvi_xr, lst_xr, sm_xr_025, sm_xr_005,
                                                     join='inner', exclude=["lat", "lon"])

    # 2.2) open and preprocess static ancillary data -------------------------------------------------------------------
    if train:
        # open ancillary datasets
        lc_xr = reader.read_lc(datapath / lc_path, "medium_res")
        soil_xr = reader.read_soil_properties(datapath / 'SOIL', 'medium_res')
        dem_xr = reader.read_dem(datapath / 'CopDEM', 'medium_res')

        # crop datasets to bounding box
        lc_xr = preprocess.spatial_masking_to_bbox(lc_xr, bbox)
        soil_xr = preprocess.spatial_masking_to_bbox(soil_xr, bbox)
        dem_xr = preprocess.spatial_masking_to_bbox(dem_xr, bbox)

        # interpolate datasets to exact coordinates
        lc_xr = lc_xr.interp(lat=lat_005, lon=lon_005)
        soil_xr = soil_xr.interp(lat=lat_005, lon=lon_005)
        dem_xr = dem_xr.interp(lat=lat_005, lon=lon_005)

        # 2.3) training the model --------------------------------------------------------------------------------------
        ML_downscaling_esaccism.extract_training_data(ndvi_xr_005, lst_xr_005,
                                                      dem_xr, soil_xr, lc_xr,
                                                      sm_xr_005, sm_xr_025,
                                                      spatial_resolution, outpath)

        ML_downscaling_esaccism.train_downscaling_models(spatial_resolution, outpath, sample_training_data_M2H)

    # 2.4) deploying the model -----------------------------------------------------------------------------------------

    # open ancillary datasets in high_res
    lc_xr = reader.read_lc(datapath / lc_path, "high_res")
    soil_xr = reader.read_soil_properties(datapath / 'SOIL', 'high_res')
    dem_xr = reader.read_dem(datapath / 'CopDEM', 'high_res')

    # crop datasets to bounding box
    lc_xr = preprocess.spatial_masking_to_bbox(lc_xr, bbox)
    soil_xr = preprocess.spatial_masking_to_bbox(soil_xr, bbox)
    dem_xr = preprocess.spatial_masking_to_bbox(dem_xr, bbox)

    # interpolate datasets to exact coordinates
    lc_xr = lc_xr.interp(lat=lat_001, lon=lon_001)
    soil_xr = soil_xr.interp(lat=lat_001, lon=lon_001)
    dem_xr = dem_xr.interp(lat=lat_001, lon=lon_001)

    # interpolate CCI SM to 0.01° grid as the downscaling target
    sm_xr_001 = sm_xr_005.interp(lat=lat_001, lon=lon_001, method="nearest")
    # smooth sm_xr_001 here? See preprocess.resample_to_higher_res.

    rf_regr = joblib.load(outpath / 'downscaling_models' / 'high_res' / 'RFregressor.sav')

    t_downscale = get_time()

    all_timestamps = range(len(sm_xr_005.time))
    parallel_process = Parallel(n_jobs=15, prefer="threads") \
        (delayed(downscale_sm)(outpath, rf_regr, ndvi_xr, lst_xr, lc_xr, soil_xr, dem_xr, sm_xr_001,
                               sm_xr_005.isel(time=t), t, "high_res") for t in all_timestamps)

    print_time(t_downscale, 'downscale_sm', outpath)


def downscale_C2H(outpath, bbox):
    # downscaling from coarse to high resolution directly --------------------------------------------------------------
    # the medium_res model must exist already (outpath/downscaling_models/medium_res/RFregressor.sav)
    print(f"downscaling to high resolution.")

    # open and preprocess SM and dynamic ancillary data ----------------------------------------------------------------

    sm_xr_025 = xr.open_dataset(datapath / 'ESA_CCI_SM_GAPFILLED' / cci_sm_dataset).sortby('lat')
    sm_xr_025 = preprocess.spatial_masking_to_bbox(sm_xr_025["sm"], bbox).sel(time=slice(start_date, end_date))
    log_ancillary_data(cci_sm_dataset, outpath)

    lon_001, lat_001 = reader.get_coords_range_xr(sm_xr_025, 0.01)

    ndvi_xr = lst_xr = xr.DataArray(dims=["time"], coords={"time": sm_xr_025.time.values})

    if 'ndvi' in predictors:
        ndvi_xr = reader.read_ndvi(datapath, ndvi_dataset, outpath, bbox, sm_xr_025.time.values, lat_001, lon_001)

    if 'lst' in predictors:
        lst_xr = reader.read_lst(datapath, lst_dataset, outpath, bbox, start_date, end_date, lat_001, lon_001)

    # Temporal masking NDVI and LST to match CCI-SM temporal coverage
    ndvi_xr, lst_xr, sm_xr_025 = xr.align(ndvi_xr, lst_xr, sm_xr_025, join='inner', exclude=["lat", "lon"])

    # open ancillary datasets in high_res
    lc_xr = reader.read_lc(datapath / lc_path, "high_res")
    soil_xr = reader.read_soil_properties(datapath / 'SOIL', 'high_res')
    dem_xr = reader.read_dem(datapath / 'CopDEM', 'high_res')

    # crop datasets to bounding box
    lc_xr = preprocess.spatial_masking_to_bbox(lc_xr, bbox)
    soil_xr = preprocess.spatial_masking_to_bbox(soil_xr, bbox)
    dem_xr = preprocess.spatial_masking_to_bbox(dem_xr, bbox)

    # interpolate datasets to exact coordinates
    lc_xr = lc_xr.interp(lat=lat_001, lon=lon_001)
    soil_xr = soil_xr.interp(lat=lat_001, lon=lon_001)
    dem_xr = dem_xr.interp(lat=lat_001, lon=lon_001)

    # interpolate CCI SM to 0.01° grid as the downscaling target
    sm_xr_001 = sm_xr_025.interp(lat=lat_001, lon=lon_001, method="nearest")

    rf_regr = joblib.load(outpath / 'downscaling_models' / 'medium_res' / 'RFregressor.sav')

    t_downscale = get_time()

    all_timestamps = range(len(sm_xr_025.time))
    parallel_process = Parallel(n_jobs=15, prefer="threads") \
        (delayed(downscale_sm)(outpath, rf_regr, ndvi_xr, lst_xr, lc_xr, soil_xr, dem_xr, sm_xr_001,
                               sm_xr_025.isel(time=t), t, "high_res") for t in all_timestamps)

    print_time(t_downscale, 'downscale_sm', outpath)


def downscale_bbox(outpath, bbox):
    outpath.mkdir(parents=True, exist_ok=True)

    t_program = get_time()
    downscale_C2M(outpath, bbox)
    print_time(t_program, 'downscale_C2M', outpath)

    t_program = get_time()
    downscale_M2H(outpath, bbox)
    print_time(t_program, 'downscale_M2H', outpath)


def downscale_multiple_subsets():
    # bounding box for the area which is split up in subsets
    bbox_area = {
        'region': 'Spain',
        'min_lon': -10,
        'max_lon': 1.5,
        'min_lat': 36,
        'max_lat': 42.5
    }

    subsets, info = reader.get_bbox_subsets(bbox_area)

    region_path = results_path / f"{bbox_area['region']}_subsets_v1"
    region_path.mkdir(parents=True, exist_ok=True)
    plot_bbox_subsets(region_path, bbox_area, subsets, info)

    for idx, subset in enumerate(subsets):
        try:
            print(f"----- Downscaling subset {idx+1} out of {len(subsets)} for region {bbox_area['region']} -----")
            outpath = region_path / f"subset_{idx+1}"
            downscale_bbox(outpath, subset)
        except Exception as ex:
            print(f"error while downscaling subset {idx+1}.")
            print(ex)
            print(traceback.format_exc())


def downscale_subset():
    # bounding box for subset
    bbox = {
        'region': 'Ebro_irr',
        'min_lon': -4,
        'max_lon': 2,
        'min_lat': 40,
        'max_lat': 43
    }

    # output directory for results
    outpath = results_path / 'Ebro_v3_v9-1_combined'

    downscale_bbox(outpath, bbox)


def main():
    downscale_multiple_subsets()


if __name__ == "__main__":
    main()
