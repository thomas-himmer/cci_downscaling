import pandas as pd
import numpy as np
import rsroot
import os
import glob
import xarray as xr
import rioxarray
import datetime
import c_reader
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from ismn.interface import ISMN_Interface
import matplotlib.pyplot as plt


def spatial_masking(to_mask, reference):
    mask_lon = (to_mask.lon >= reference.lon.min()) & (to_mask.lon <= reference.lon.max())
    mask_lat = (to_mask.lat >= reference.lat.min()) & (to_mask.lat <= reference.lat.max())
    cropped = to_mask.where(mask_lon & mask_lat, drop=True)
    return cropped


def spatial_masking_to_bbox(to_mask, bbox):
    mask_lon = (to_mask.lon >= bbox['min_lon']) & (to_mask.lon <= bbox['max_lon'])
    mask_lat = (to_mask.lat >= bbox['min_lat']) & (to_mask.lat <= bbox['max_lat'])
    cropped = to_mask.where(mask_lon & mask_lat, drop=True)
    return cropped


def temporal_masking(to_mask, reference):
    cropped = to_mask.loc[dict(time=slice(reference.time.min(), reference.time.max()))]
    return cropped


def upscaling_predictors(xr1, xr2, xr3, xr4, xr_ref):
    xr1 = upscale(xr1, xr_ref)
    xr2 = upscale(xr2, xr_ref)
    xr3 = upscale(xr3, xr_ref)
    xr4 = upscale(xr4, xr_ref)

    return xr1, xr2, xr3, xr4


def upscale(to_upscale, ref, kwargs=None):
    new_lon = ref.lon.values
    new_lat = ref.lat.values
    upscaled = to_upscale.interp(lat=new_lat, lon=new_lon, kwargs=kwargs)
    return upscaled


def resample_cci_to_eumetsat(eumetsat_dc, ccism_cropped):
    new_lon = eumetsat_dc.lon.values
    new_lat = eumetsat_dc.lat.values
    cci_resampled = ccism_cropped.interp(lat=new_lat, lon=new_lon, method="nearest")
    return cci_resampled


def resample_to_higher_res(reference_xr, other_xr, dataset, spatial_res):
    new_lon = reference_xr.lon.values
    new_lat = reference_xr.lat.values
    if dataset=="cci":
        resampled_xr = other_xr.interp(lat=new_lat, lon=new_lon, method="nearest")
        smoothed_xr = resampled_xr.rolling({"lat":5, "lon":5}, center=True, min_periods=5).mean(skipna=True)
        smoothed_xr = xr.where(resampled_xr.isnull()==0, smoothed_xr, resampled_xr)

        if spatial_res == "medium_res":
            smoothed_xr = smoothed_xr.chunk((len(smoothed_xr.time), len(smoothed_xr.lat), len(smoothed_xr.lon)))
    else:
        smoothed_xr = other_xr.interp(lat=new_lat, lon=new_lon, method="nearest")
    return smoothed_xr


def upscale_cci(ccism_cropped):
    cci_rolling = ccism_cropped.rolling(lat=5, lon=5, center=True, min_periods=5).mean()
    return cci_rolling


def coarsen_cci(ccism_cropped):
    cci_coarse = ccism_cropped.coarsen(lon=5, lat=5).mean()
    return cci_coarse


def get_daily_observations(dataset_xr):
    dataset_xr = xr.DataArray(
        data=dataset_xr.values,
        dims=["time", "lat", "lon"],
        coords={"time": dataset_xr.time.values,
                "lat": dataset_xr.lat.values,
                "lon": dataset_xr.lon.values}
    ).sortby('time')

    dataset_xr = dataset_xr.interpolate_na(dim="time")

    dataset_xr = dataset_xr.resample(time="1D").interpolate().interpolate_na(dim="time").rolling(time=30, center=True).mean()
    return dataset_xr


def crop_datasets_to_aoi(cci_rolling, eumetsat_resampled, clc_resampled, shp, ccism_cropped=None):
    shp_extent = shp.total_bounds
    # get boundaries
    min_lon = shp_extent[0]
    min_lat = shp_extent[1]
    max_lon = shp_extent[2]
    max_lat = shp_extent[3]

    # subset cci to test area extent
    if ccism_cropped != None:
        mask_lon = (ccism_cropped.lon >= min_lon) & (ccism_cropped.lon <= max_lon)
        mask_lat = (ccism_cropped.lat >= min_lat) & (ccism_cropped.lat <= max_lat)
    else:
        mask_lon = (cci_rolling.lon >= min_lon) & (cci_rolling.lon <= max_lon)
        mask_lat = (cci_rolling.lat >= min_lat) & (cci_rolling.lat <= max_lat)
    cci_predictor = cci_rolling.where(mask_lon & mask_lat, drop=True)
    cci_predictor = cci_predictor.rename("sm")

    # subset eumetsat dc to test area extent
    mask_lon = (eumetsat_resampled.lon >= min_lon) & (eumetsat_resampled.lon <= max_lon)
    mask_lat = (eumetsat_resampled.lat >= min_lat) & (eumetsat_resampled.lat <= max_lat)
    eumetsat_predictor = eumetsat_resampled.where(mask_lon & mask_lat, drop=True)

    # read clc-derived fractional coverages and subset to test area extent
    mask_lon = (clc_resampled.lon >= min_lon) & (clc_resampled.lon <= max_lon)
    mask_lat = (clc_resampled.lat >= min_lat) & (clc_resampled.lat <= max_lat)
    clc_predictor = clc_resampled.where(mask_lon & mask_lat, drop=True)

    if ccism_cropped != None:
        cci_target = ccism_cropped.where(mask_lon & mask_lat, drop=True)
        return cci_predictor, cci_target, eumetsat_predictor, clc_predictor

    else:
        return cci_predictor, eumetsat_predictor, clc_predictor


def convert_xr_to_pd(eumetsat_predictor, clc_predictor, cci_predictor, cci_target=None):
    # convert netcdf data into pandas df - necessary for RF
    eumetsat_predictor["lat"] = eumetsat_predictor.lat.astype(np.float64)
    eumetsat_predictor["lon"] = eumetsat_predictor.lon.astype(np.float64)
    eumetsat_predictor = eumetsat_predictor.assign_coords({"lat": np.round(eumetsat_predictor.lat,3).values,
                                      "lon": np.round(eumetsat_predictor.lon,3).values})

    clc_predictor["lat"] = clc_predictor.lat.astype(np.float64)
    clc_predictor["lon"] = clc_predictor.lon.astype(np.float64)
    clc_predictor = clc_predictor.assign_coords({"lat": np.round(clc_predictor.lat,3).values,
                                      "lon": np.round(clc_predictor.lon,3).values})

    cci_predictor["lat"] = cci_predictor.lat.astype(np.float64)
    cci_predictor["lon"] = cci_predictor.lon.astype(np.float64)
    cci_predictor = cci_predictor.assign_coords({"lat": np.round(cci_predictor.lat,3).values,
                                      "lon": np.round(cci_predictor.lon,3).values})

    sis_df = eumetsat_predictor["rsds"].to_dataframe(dim_order=("lat", "lon", "time")).unstack()
    lai_df = eumetsat_predictor["lai"].to_dataframe(dim_order=("lat", "lon", "time")).unstack()
    et0_df = eumetsat_predictor["metref"].to_dataframe(dim_order=("lat", "lon", "time")).unstack()

    clc_agricultural_df = clc_predictor["clc_fraction_agricultural"].to_dataframe(dim_order=("lat", "lon"))
    clc_artificial_df = clc_predictor["clc_fraction_artificial"].to_dataframe(dim_order=("lat", "lon"))
    clc_natural_df = clc_predictor["clc_fraction_natural"].to_dataframe(dim_order=("lat", "lon"))
    clc_water_df = clc_predictor["clc_fraction_water"].to_dataframe(dim_order=("lat", "lon"))
    clc_wetland_df = clc_predictor["clc_fraction_wetland"].to_dataframe(dim_order=("lat", "lon"))

    cci_predictor_df = cci_predictor.to_dataframe(dim_order=("lat", "lon", "time")).unstack()
    all_cells = lai_df.index

    if cci_target != None:
        cci_target_df = cci_target["sm"].to_dataframe(dim_order=("lat", "lon", "time")).unstack()

        all_data = pd.DataFrame(columns=["sm", "sis", "lai", "et0", "agricultural_perc", "artificial_perc", "natural_perc",
                                         "water_perc", "wetland_perc", "coarsecci", "coarsecci_previousday", "lat",
                                         "lon", "gridcell", "doy"])
        for cell in all_cells:
            tmp_df = pd.DataFrame({"sm": cci_target_df.loc[cell].values,
                                   "sis": sis_df.loc[cell].values,
                                   "lai": lai_df.loc[cell].values,
                                   "et0": et0_df.loc[cell].values,
                                   "agricultural_perc": clc_agricultural_df.loc[cell].values,
                                   "artificial_perc": clc_artificial_df.loc[cell].values,
                                   "natural_perc": clc_natural_df.loc[cell].values,
                                   "water_perc": clc_water_df.loc[cell].values,
                                   "wetland_perc": clc_wetland_df.loc[cell].values,
                                   "coarsecci": cci_predictor_df.loc[cell].values,
                                   "coarsecci_previousday": cci_predictor_df.loc[cell].shift(1).values,
                                   "lat": cell[0],
                                   "lon": cell[1],
                                   "gridcell": str(cell),
                                   }, index=pd.date_range(cci_predictor.time.min().to_pandas(),
                                                          cci_predictor.time.max().to_pandas(), freq="D"))
            tmp_df["doy"] = tmp_df.index.dayofyear
            tmp_df = tmp_df.dropna(axis=0)
            all_data = all_data.append(tmp_df)

    else:
        all_data = pd.DataFrame(columns=["sis", "lai", "et0", "agricultural_perc", "artificial_perc", "natural_perc",
                                         "water_perc", "wetland_perc", "coarsecci", "coarsecci_previousday", "lat",
                                         "lon", "gridcell", "doy"])
        for cell in all_cells:
            tmp_df = pd.DataFrame({"sis": sis_df.loc[cell].values,
                                   "lai": lai_df.loc[cell].values,
                                   "et0": et0_df.loc[cell].values,
                                   "agricultural_perc": clc_agricultural_df.loc[cell].values,
                                   "artificial_perc": clc_artificial_df.loc[cell].values,
                                   "natural_perc": clc_natural_df.loc[cell].values,
                                   "water_perc": clc_water_df.loc[cell].values,
                                   "wetland_perc": clc_wetland_df.loc[cell].values,
                                   "coarsecci": cci_predictor_df.loc[cell].values,
                                   "coarsecci_previousday": cci_predictor_df.loc[cell].shift(1).values,
                                   "lat": cell[0],
                                   "lon": cell[1],
                                   "gridcell": str(cell),
                                   }, index=pd.date_range(cci_predictor.time.min().to_pandas(),
                                                          cci_predictor.time.max().to_pandas(), freq="D"))
            tmp_df["doy"] = tmp_df.index.dayofyear
            tmp_df = tmp_df.dropna(axis=0)
            all_data = all_data.append(tmp_df)

    return all_data


def mask_outliers(lai_xr, etref_xr=None, lst_xr=None, cci_cropped_xr=None):
    mean_lai = lai_xr.mean(dim="time")
    std_lai = lai_xr.std(dim="time")
    min_lai = mean_lai - (3 * std_lai)
    max_lai = mean_lai + (3 * std_lai)

    if etref_xr:
        mean_etref = etref_xr.mean(dim="time")
        std_etref = etref_xr.std(dim="time")
        mean_lst = lst_xr.mean(dim="time")
        std_lst = lst_xr.std(dim="time")
        mean_cci = cci_cropped_xr["sm"].mean(dim="time")
        std_cci = cci_cropped_xr["sm"].std(dim="time")

        min_etref = mean_etref - (3 * std_etref)
        max_etref = mean_etref + (3 * std_etref)
        min_lst = mean_lst - (3 * std_lst)
        max_lst = mean_lst + (3 * std_lst)
        min_cci = mean_cci - (3 * std_cci)
        max_cci = mean_cci + (3 * std_cci)

        etref_xr = etref_xr.where((etref_xr > min_etref) & (etref_xr < max_etref), drop=True)
        lst_xr = lst_xr.where((lst_xr > min_lst) & (lst_xr < max_lst), drop=True)
        cci_cropped_xr_2 = cci_cropped_xr.where((cci_cropped_xr["sm"] > min_cci) & (cci_cropped_xr["sm"] < max_cci),
                                                drop=True)

    lai_xr = lai_xr.where((lai_xr>min_lai) & (lai_xr<max_lai), drop=True)

    if etref_xr:
        return lai_xr, etref_xr, lst_xr, cci_cropped_xr_2
    else:
        return lai_xr


def check_acquisition_time(cci_xr, etref_xr, lst_xr):

    example_ts_lonlat = [(45.3,11.3),(46.6,10.15),(37.4,34.3),(39.4,34,3),(56.6,25.9),
                         (38.8,-4.4),(47.9,0.5),(52.3,-2),(44.1,25.5),(48.6,30)]

    for p in example_ts_lonlat:
        #sm_ts = cci_xr["sm"].sel(lon=p[1],lat=p[0], method="nearest").to_series()
        acquisition_ts = cci_xr["acquisition_hour"].sel(lon=p[1],lat=p[0], method="nearest").to_series()

        # create a mask with all available timestamps (not nan)
        nan_mask = acquisition_ts.dropna()
        old_mask = pd.Series(nan_mask.index, nan_mask.index)

        # mask observations acquired early in the morning, hence require LST and ETREF of previous day
        early_morning_mask = acquisition_ts[acquisition_ts < 12]
        early_morning_mask = pd.Series(early_morning_mask.index, early_morning_mask.index-datetime.timedelta(days=1))
        # later acquisitions
        afternoon_mask = acquisition_ts[acquisition_ts >= 12]
        afternoon_mask = pd.Series(afternoon_mask.index, afternoon_mask.index)
        new_mask = pd.concat([early_morning_mask,afternoon_mask]).sort_index()

        # compare "traditional" (i.e. current day) and updated (depending on CCI acquisition time) indexing
        etref_ts = etref_xr.sel(lon=p[1],lat=p[0], method="nearest").to_series()
        etref_old = etref_ts.reindex(old_mask.values)
        etref_new = etref_ts.reindex(new_mask.values)
        etref_df = pd.concat([etref_old, etref_new], axis=1).dropna()

        lst_ts = lst_xr.sel(lon=p[1], lat=p[0], method="nearest").to_series()
        lst_old = lst_ts.reindex(old_mask.values)
        lst_new = lst_ts.reindex(new_mask.values)
        lst_df = pd.concat([lst_old, lst_new], axis=1).dropna()

        fig, axs = plt.subplots(1,2, figsize=(6,3))
        axs[0].scatter(etref_old, etref_new, s=2, alpha=.3)
        axs[0].set_title("ETREF")
        axs[0].set_xlabel("old")
        axs[0].set_ylabel("new")
        axs[0].grid(ls=":",color="gray")

        axs[1].scatter(lst_old, lst_new, s=2, alpha=.3)
        axs[1].set_title("LST diff")
        axs[1].set_xlabel("old")
        axs[1].set_ylabel("new")
        axs[1].grid(ls=":",color="gray")

        plt.suptitle(str(p[0]) +"  -  " + str(p[1]))

        plt.tight_layout()
        plt.savefig(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results", "intermediate_res",
                                 "plots", "t0_acquisition_time_CCI", str(p[0]) +"_" + str(p[1]) +".png"), dpi=350)
        plt.close()

    return None


def agreement_sm_lst_et(cci_xr, etref_xr, lst_xr):

    example_ts_lonlat = [(45.3,11.3),(46.6,10.15),(37.4,34.3),(39.4,34,3),(56.6,25.9),
                         (38.8,-4.4),(47.9,0.5),(52.3,-2),(44.1,25.5),(48.6,30)]

    for p in example_ts_lonlat:
        sm_ts = cci_xr.sel(lon=p[1],lat=p[0], method="nearest").to_series()
        lst_ts = lst_xr.sel(lon=p[1],lat=p[0], method="nearest").to_series()
        etref_ts = etref_xr.sel(lon=p[1],lat=p[0], method="nearest").to_series()

        ax1 = plt.subplot(2,2,(1,2))
        ax1.plot(sm_ts,label="sm", color="blue",alpha=.5)
        ax1.plot(lst_ts/100,label="lst/100",color="red",alpha=.5)
        ax1_2 = ax1.twinx()
        ax1_2.plot(etref_ts,label="etref",color="green",alpha=.5)
        ax1.legend()
        ax1_2.legend()

        ax2 = plt.subplot(223)
        ax2.scatter(pd.concat([sm_ts, lst_ts], axis=1).iloc[:, 0], pd.concat([sm_ts, lst_ts], axis=1).iloc[:, 1],c="red",s=2,alpha=.3)
        ax2.set_xlabel("CCI SM")
        ax2.set_ylabel("LSTdiff")

        ax3 = plt.subplot(224)
        ax3.scatter(pd.concat([sm_ts, etref_ts], axis=1).iloc[:, 0], pd.concat([sm_ts, etref_ts], axis=1).iloc[:, 1],c="green",s=2,alpha=.3)
        ax3.set_xlabel("CCI SM")
        ax3.set_ylabel("ETREF")

        plt.suptitle(str(p[0]) +"  -  " + str(p[1]))

        plt.tight_layout()
        plt.savefig(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results", "intermediate_res",
                                 "plots", "agreement_sm_lst_et", str(p[0]) +"_" + str(p[1]) +".png"), dpi=200)
        plt.close()
    return None


def filling_temporal_gaps(cci_xr, etref_xr, lst_xr):
    regr = RandomForestRegressor(oob_score=True)
    cci_filled = cci_xr.copy(deep=True)

    # create a mask in order to consider only valid pixels over land
    cci_spatial_mask = cci_xr.count(dim="time")
    cci_spatial_mask = cci_spatial_mask.where(cci_spatial_mask > 0)
    xr_stacked = cci_spatial_mask.stack(x=["lat", "lon"])
    coords_array = xr_stacked[xr_stacked.notnull()]
    for c in coords_array:
        lat = c.coords["x"].values.flatten()[0][0]
        lon = c.coords["x"].values.flatten()[0][1]

        local_sm_ts = cci_xr.sel(lat=lat, lon=lon)
        local_sm_ts_df = local_sm_ts.to_dataframe(name="sm")
        # create timeseries with number of consecutive NAN
        nan_ts = local_sm_ts_df.sm.isnull().astype(int).groupby(local_sm_ts_df.sm.notnull().astype(int).cumsum()).cumsum()

        # select only timestamps with ONE nan (either the first of consecutive ones, or the only nan)
        timestamps = nan_ts[nan_ts==1].index
        if len(timestamps) > 0:
            # TODO: create regression between SM and LST / ETREF
            sm_ts = local_sm_ts.to_series()
            etref_ts = etref_xr.sel(lat=lat, lon=lon).to_series()
            lst_ts = lst_xr.sel(lat=lat, lon=lon).to_series()

            all_data_df = pd.concat([sm_ts.shift(1), etref_ts, lst_ts, sm_ts], axis=1).dropna()

            if all_data_df.shape[0] > 100:

                x_df = all_data_df.iloc[:,0:3]
                y_df = all_data_df.iloc[:,3]

                regr.fit(x_df, y_df)

                # apply the RF model to predict SM at missing timestamps
                sm_previous_day = sm_ts.reindex(timestamps-pd.DateOffset(1))
                sm_previous_day.index = sm_previous_day.index + pd.DateOffset(1)
                etref_ts = etref_ts.reindex(timestamps)
                lst_ts = lst_ts.reindex(timestamps)

                x_df = pd.concat([sm_previous_day, etref_ts,lst_ts], axis=1).dropna()
                predicted_sm = regr.predict(x_df)
                predicted_sm = pd.Series(index=x_df.index, data=predicted_sm)

                plt.figure(figsize=(14,3))
                plt.plot(sm_ts, marker=".",ls="",color="blue",label="CCI")
                plt.plot(predicted_sm, marker=".",ls="",color="red",label="filled")
                #plt.ylim(0,.6)
                plt.ylabel("soil moisture")
                plt.grid(ls=":",color="gray",alpha=.5)
                plt.title("lat: " + str(lat) + "  -  lon: "+ str(lon))

                plt.tight_layout()
                plt.savefig(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results", "intermediate_res",
                                         "plots", "filling_temporal_gaps", str(lat) + "_" + str(lon) + ".png"), dpi=200)
                plt.close()

                cci_filled.loc[dict(lat=lat, lon=lon, time=x_df.index)] = predicted_sm

    fis, axs = plt.subplots(1,3, figsize=(15,4), sharex=True, sharey=True)
    cci_xr.count(dim="time").plot(ax=axs[0], vmin=0, vmax=6200)
    cci_filled.count(dim="time").plot(ax=axs[1], vmin=0, vmax=6200)
    (cci_filled.count(dim="time") - cci_xr.count(dim="time")).plot(ax=axs[2], vmin=0, vmax=1200)
    axs[0].set_title("CCI")
    axs[1].set_title("after filling 1 day gaps")
    axs[2].set_title("difference")
    plt.suptitle("n observations")
    plt.tight_layout()
    plt.savefig(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results", "intermediate_res",
                             "plots", "filling_temporal_gaps", "n_observations.png"), dpi=300)
    plt.close()


    fis, axs = plt.subplots(1,3, figsize=(15,4), sharex=True, sharey=True)
    cci_xr.mean(dim="time").plot(ax=axs[0])
    cci_filled.mean(dim="time").plot(ax=axs[1])
    (cci_filled.mean(dim="time") - cci_xr.mean(dim="time")).plot(ax=axs[2])
    axs[0].set_title("CCI")
    axs[1].set_title("after filling 1 day gaps")
    axs[2].set_title("difference")
    plt.suptitle("mean soil moisture")
    plt.tight_layout()
    plt.savefig(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results", "intermediate_res",
                             "plots", "filling_temporal_gaps", "mean_soil_moisture.png"), dpi=300)
    plt.close()

    return cci_filled


def scaling_predictors(all_data):
    if all_data.columns.__contains__("sm"):
        variables_to_rescale = ["ndvi", "elevation", "clay", "sand", "oc", "coarsecci", "sm"]
    else:
        variables_to_rescale = ["ndvi", "elevation", "clay", "sand", "oc", "coarsecci"]
    all_data_rescaled = all_data.copy()
    scaler = MinMaxScaler()
    for v in variables_to_rescale:
        scaler.fit(all_data[v].values.reshape(-1, 1))
        all_data_rescaled[v] = scaler.transform(all_data[v].values.reshape(-1, 1))
    all_data_rescaled["doy"] = all_data["doy"]/366
    return all_data_rescaled

