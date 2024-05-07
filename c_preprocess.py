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


def filling_temporal_gaps_4variables(sm_xr, lai_xr, et_xr, lstdiff_xr, lst_avg_xr):
    regr = RandomForestRegressor(oob_score=True)
    cci_filled = sm_xr.copy(deep=True)

    # create a mask in order to consider only valid pixels over land
    cci_spatial_mask = sm_xr.count(dim="time").load()
    #cci_spatial_mask = cci_spatial_mask.where(cci_spatial_mask > 0)
    #xr_stacked = cci_spatial_mask.stack(x=["lat", "lon"])
    #coords_array = xr_stacked[xr_stacked.notnull()]

    xy_tuples = cci_spatial_mask.to_dataframe()
    xy_tuples[xy_tuples == 0] = np.nan
    xy_tuples = xy_tuples.dropna().index

    for c in xy_tuples:
        lat = c[0]
        lon = c[1]

        local_sm_ts = sm_xr.sel(lat=lat, lon=lon)
        local_sm_ts_df = local_sm_ts.to_dataframe(name="sm")
        # create timeseries with number of consecutive NAN
        nan_ts = local_sm_ts_df.sm.isnull().astype(int).groupby(local_sm_ts_df.sm.notnull().astype(int).cumsum()).cumsum()

        # select only timestamps with ONE nan (either the first of consecutive ones, or the only nan)
        timestamps = nan_ts[nan_ts==1].index
        if len(timestamps) > 0:
            sm_ts = local_sm_ts.to_series()

            lai_ts = lai_xr.sel(lat=lat, lon=lon).to_series()
            etref_ts = et_xr.sel(lat=lat, lon=lon).to_series()
            lst_avg_ts = lst_avg_xr.sel(lat=lat, lon=lon).to_series()
            lstdiff_ts = lstdiff_xr.sel(lat=lat, lon=lon).to_series()

            all_data_df = pd.concat([sm_ts.shift(1), lai_ts, etref_ts, lst_avg_ts, lstdiff_ts, sm_ts], axis=1).dropna()

            if all_data_df.shape[0] > 200:

                x_df = all_data_df.iloc[:,0:-1]
                y_df = all_data_df.iloc[:,-1]

                regr.fit(x_df, y_df)

                # apply the RF model to predict SM at missing timestamps
                sm_previous_day = sm_ts.reindex(timestamps-pd.DateOffset(1))
                sm_previous_day.index = sm_previous_day.index + pd.DateOffset(1)
                lai_ts = lai_ts.reindex(timestamps)
                etref_ts = etref_ts.reindex(timestamps)
                lst_avg_ts = lst_avg_ts.reindex(timestamps)
                lstdiff_ts = lstdiff_ts.reindex(timestamps)

                x_df = pd.concat([sm_previous_day, lai_ts, etref_ts, lst_avg_ts, lstdiff_ts], axis=1).dropna()
                predicted_sm = regr.predict(x_df)
                predicted_sm = pd.Series(index=x_df.index, data=predicted_sm)

                """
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
                """

                cci_filled.loc[dict(lat=lat, lon=lon, time=x_df.index)] = predicted_sm

    """
    fis, axs = plt.subplots(1,3, figsize=(15,4), sharex=True, sharey=True)
    sm_xr.count(dim="time").plot(ax=axs[0], vmin=0, vmax=6200)
    cci_filled.count(dim="time").plot(ax=axs[1], vmin=0, vmax=6200)
    (cci_filled.count(dim="time") - sm_xr.count(dim="time")).plot(ax=axs[2], vmin=0, vmax=1200)
    axs[0].set_title("CCI")
    axs[1].set_title("after filling 1 day gaps")
    axs[2].set_title("difference")
    plt.suptitle("n observations")
    plt.tight_layout()
    plt.savefig(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results", "intermediate_res",
                             "plots", "filling_temporal_gaps", "n_observations.png"), dpi=300)
    plt.close()
    """

    return None



def TEST_filling_temporal_gaps_4variables(sm_xr, lai_xr, et_xr, lstdiff_xr, lst_avg_xr):
    regr = RandomForestRegressor(oob_score=True)

    # create a mask in order to consider only valid pixels over land
    cci_spatial_mask = sm_xr.count(dim="time").load()

    xy_tuples = cci_spatial_mask.to_dataframe()
    xy_tuples[xy_tuples == 0] = np.nan
    xy_tuples = xy_tuples.dropna().index

    results_df = pd.DataFrame(index=xy_tuples, columns=["R","bias"])

    plt.figure(figsize=(4, 4))
    for c in xy_tuples:
        lat = c[0]
        lon = c[1]

        local_sm_ts = sm_xr.sel(lat=lat, lon=lon)

        sm_ts = local_sm_ts.to_series()
        lai_ts = lai_xr.sel(lat=lat, lon=lon).to_series()
        etref_ts = et_xr.sel(lat=lat, lon=lon).to_series()
        lst_avg_ts = lst_avg_xr.sel(lat=lat, lon=lon).to_series()
        lstdiff_ts = lstdiff_xr.sel(lat=lat, lon=lon).to_series()

        all_data_df = pd.concat([sm_ts.shift(1), lai_ts, etref_ts, lst_avg_ts, lstdiff_ts, sm_ts], axis=1).dropna()

        if all_data_df.shape[0] > 1000:

            test_set = all_data_df.sample(n=int(all_data_df.shape[0]*10/100))
            train_set = all_data_df[~all_data_df.index.isin(test_set.index)]

            x_train = train_set.iloc[:, 0:-1]
            y_train = train_set.iloc[:, -1]
            x_test = test_set.iloc[:, 0:-1]
            y_test = test_set.iloc[:, -1]

            regr.fit(x_train, y_train)

            predicted_sm = regr.predict(x_test)
            predicted_sm = pd.Series(index=y_test.index, data=predicted_sm)

            plt.scatter(y_test.values, predicted_sm.values, edgecolors="none", c="gray", alpha=.5)
            results_df.loc[c,"R"] = np.corrcoef(y_test.values, predicted_sm.values)[0,1]
            results_df.loc[c,"bias"] = y_test.mean() - predicted_sm.mean()
    plt.plot([0.05,.45],[0.05,.45], ls=":",c="r")
    plt.grid(ls=":", color="gray", alpha=.5)
    plt.xlabel("actual soil moisture")
    plt.ylabel("estimated soil moisture")
    plt.tight_layout()
    plt.savefig(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results", "intermediate_results",
                             "plots", "filling_temporal_gaps", "TEST_scatterplot.png"), dpi=350)
    plt.close()


    results_df.plot.box(subplots=True, figsize=(4, 4))
    plt.tight_layout()
    plt.savefig(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results", "intermediate_results",
                             "plots", "filling_temporal_gaps", "TEST_boxplot.png"), dpi=350)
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


def extract_downscaled_sm_timeseries():
    # read in-situ SM
    insitu_path = os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "insitu",
                               "validation_insitu")
    ismn_reader = ISMN_Interface(insitu_path)

    ids = ismn_reader.get_dataset_ids(variable="soil moisture", min_depth=0, max_depth=0.1)
    info_df = pd.DataFrame(columns=["network", "station", "lon", "lat", "depth_from", "depth_to", "lc", "climate"],
                           index=ids)

    for idx in ids:
        metadata = ismn_reader.metadata[idx]
        info_df.loc[idx] = [metadata["network"], metadata["station"], metadata["longitude"], metadata["latitude"],
                            metadata["depth_from"], metadata["depth_to"], metadata[12], metadata[14]]

    # consider only the uppermost sensor !!!!!!!!!!!
    info_df = info_df.drop_duplicates("station")
    info_df[info_df["climate"] == ""] = np.nan
    info_df = info_df.dropna()

    validation_period = pd.date_range("2015-01-01", "2020-12-31")
    high_res_path = os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results", "high_res")
    scatsar_path = os.path.join(rsroot.r, "Datapool", "CGLS", "01_raw", "SWI1km", "geotiff")
    s1ssm_path = os.path.join(rsroot.r, "Datapool", "CGLS", "01_raw", "SSM1km", "geotiff")

    downscaled_sm_df = pd.DataFrame(index=validation_period, columns=info_df["station"].values)
    scatsar_sm_df = pd.DataFrame(index=validation_period, columns=info_df["station"].values)
    s1_sm_df = pd.DataFrame(index=validation_period, columns=info_df["station"].values)
    insitu_sm_df = pd.DataFrame(index=validation_period, columns=info_df["station"].values)

    for t in validation_period:
        try:
            downscaled_sm_t = xr.open_dataset(os.path.join(high_res_path, str(t)[0:10]+".nc"))["sm_high_res"]
            scatsar_sm_t = rioxarray.open_rasterio(os.path.join(scatsar_path, "c_gls_SWI1km_" + str(t)[0:10].replace("-","") + "1200_CEURO_SCATSAR_V1.0.1.tiff"))
            s1_sm_t = rioxarray.open_rasterio(os.path.join(s1ssm_path, "c_gls_SSM1km_" + str(t)[0:10].replace("-","") + "0000_CEURO_S1CSAR_V1.1.1.tiff"))
        except:
            continue

        for i in info_df.index:
            downscaled_sm_df.loc[t, info_df.loc[i].station] = downscaled_sm_t.sel(lat=info_df.loc[i].lat, lon=info_df.loc[i].lon, method="nearest").values
            scatsar_sm_df.loc[t, info_df.loc[i].station] = (scatsar_sm_t.sel(y=info_df.loc[i].lat, x=info_df.loc[i].lon, method="nearest").values[0])/2
            s1_sm_df.loc[t, info_df.loc[i].station] = (s1_sm_t.sel(y=info_df.loc[i].lat, x=info_df.loc[i].lon, method="nearest").values[0])/2

    scatsar_sm_df[scatsar_sm_df > 100] = np.nan
    s1_sm_df[s1_sm_df > 100] = np.nan
    downscaled_sm_df.to_csv(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results",
                                   "intermediate_results", "csv", "timeseries_4_validation", "high_res", "downscaled.csv"))
    scatsar_sm_df.to_csv(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results",
                                   "intermediate_results", "csv", "timeseries_4_validation", "high_res", "scatsar.csv"))
    s1_sm_df.to_csv(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results",
                                   "intermediate_results", "csv", "timeseries_4_validation", "high_res", "s1.csv"))

    for i in info_df.index:
        insitu_sm_ts = ismn_reader.read_ts(i)
        insitu_sm_ts = insitu_sm_ts.loc[insitu_sm_ts["soil moisture_flag"] == "G", "soil moisture"]
        insitu_sm_ts.index = insitu_sm_ts.index.tz_localize(None)
        insitu_sm_ts[insitu_sm_ts < 0.01] = np.nan
        insitu_sm_ts = insitu_sm_ts.resample("D").mean()
        insitu_sm_df.loc[:, info_df.loc[i].station] = insitu_sm_ts

    insitu_sm_df.to_csv(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results",
                                   "intermediate_results", "csv", "timeseries_4_validation", "high_res", "insitu.csv"))

    return None
# ------------------------------------------------------------------------------------------------------------------


def extract_cci_downscaled_sm_timeseries():
    # read in-situ SM
    insitu_path = os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "insitu",
                               "validation_insitu")
    ismn_reader = ISMN_Interface(insitu_path)

    ids = ismn_reader.get_dataset_ids(variable="soil moisture", min_depth=0, max_depth=0.1)
    info_df = pd.DataFrame(columns=["network", "station", "lon", "lat", "depth_from", "depth_to", "lc", "climate"],
                           index=ids)

    for idx in ids:
        metadata = ismn_reader.metadata[idx]
        info_df.loc[idx] = [metadata["network"], metadata["station"], metadata["longitude"], metadata["latitude"],
                            metadata["depth_from"], metadata["depth_to"], metadata[12], metadata[14]]

    # consider only the uppermost sensor !!!!!!!!!!!
    info_df = info_df.drop_duplicates("station")
    info_df[info_df["climate"] == ""] = np.nan
    info_df = info_df.dropna()

    validation_period = pd.date_range("2008-01-01", "2020-11-27")
    high_res_path = os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results", "high_res")
    medium_res_path = os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results", "medium_res")
    ccism_path = os.path.join(rsroot.r, "Projects", "CCIplus_Soil_Moisture", "07_data", "ESA_CCI_SM_v07.1",
                          "060_daily_images", "combined")
    ccism_path = ccism_path.replace("radar", "climers")

    downscaled_sm_df = pd.DataFrame(index=validation_period, columns=info_df["station"].values)
    medium_sm_df = pd.DataFrame(index=validation_period, columns=info_df["station"].values)
    cci_sm_df = pd.DataFrame(index=validation_period, columns=info_df["station"].values)
    insitu_sm_df = pd.DataFrame(index=validation_period, columns=info_df["station"].values)

    for t in validation_period:
        try:
            downscaled_sm_t = xr.open_dataset(os.path.join(high_res_path, str(t)[0:10]+".nc"))["sm_high_res"]
            medium_sm_t = xr.open_dataset(os.path.join(medium_res_path, str(t)[0:10]+".nc"))["sm_medium_res"]
            cci_sm_t = xr.open_dataset(os.path.join(ccism_path, str(t)[0:4], "ESACCI-SOILMOISTURE-L3S-SSMV-COMBINED-" +
                                                    str(t)[0:10].replace("-","") + "000000-fv07.1.nc"))["sm"]
        except:
            continue

        for i in info_df.index:
            downscaled_sm_df.loc[t, info_df.loc[i].station] = downscaled_sm_t.sel(lat=info_df.loc[i].lat, lon=info_df.loc[i].lon, method="nearest").values
            medium_sm_df.loc[t, info_df.loc[i].station] = medium_sm_t.sel(lat=info_df.loc[i].lat, lon=info_df.loc[i].lon, method="nearest").values
            cci_sm_df.loc[t, info_df.loc[i].station] = cci_sm_t.sel(lat=info_df.loc[i].lat, lon=info_df.loc[i].lon, method="nearest").values[0]

    downscaled_sm_df.to_csv(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results",
                                   "intermediate_results", "csv", "timeseries_4_validation", "downscaled.csv"))
    medium_sm_df.to_csv(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results",
                                         "intermediate_results", "csv", "timeseries_4_validation", "downscaled_medium_res.csv"))
    cci_sm_df.to_csv(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results",
                                   "intermediate_results", "csv", "timeseries_4_validation", "cci.csv"))

    for i in info_df.index:
        insitu_sm_ts = ismn_reader.read_ts(i)
        insitu_sm_ts = insitu_sm_ts.loc[insitu_sm_ts["soil moisture_flag"] == "G", "soil moisture"]
        insitu_sm_ts.index = insitu_sm_ts.index.tz_localize(None)
        insitu_sm_ts[insitu_sm_ts < 0.01] = np.nan
        insitu_sm_ts = insitu_sm_ts.resample("D").mean()
        insitu_sm_df.loc[:, info_df.loc[i].station] = insitu_sm_ts

    insitu_sm_df.to_csv(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results",
                                   "intermediate_results", "csv", "timeseries_4_validation", "insitu.csv"))

    return None



def extract_sm_timeseries_from_downscaled_sm_4_spatial_heterogeneity():
    # read in-situ SM
    insitu_path = os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "insitu",
                               "validation_insitu")
    ismn_reader = ISMN_Interface(insitu_path)

    ids = ismn_reader.get_dataset_ids(variable="soil moisture", min_depth=0, max_depth=0.1)
    info_df = pd.DataFrame(columns=["network", "station", "lon", "lat", "depth_from", "depth_to", "lc", "climate"],
                           index=ids)

    for idx in ids:
        metadata = ismn_reader.metadata[idx]
        info_df.loc[idx] = [metadata["network"], metadata["station"], metadata["longitude"], metadata["latitude"],
                            metadata["depth_from"], metadata["depth_to"], metadata[12], metadata[14]]

    # consider only the uppermost sensor !!!!!!!!!!!
    info_df = info_df.drop_duplicates("station")
    info_df[info_df["climate"] == ""] = np.nan
    info_df = info_df.dropna()

    validation_period = pd.date_range("2008-01-01", "2020-12-31")
    high_res_path = os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results", "high_res")

    sm_df_01 = pd.DataFrame(index=validation_period, columns=info_df["station"].values)
    sm_df_05 = pd.DataFrame(index=validation_period, columns=info_df["station"].values)
    sm_df_10 = pd.DataFrame(index=validation_period, columns=info_df["station"].values)
    sm_df_25 = pd.DataFrame(index=validation_period, columns=info_df["station"].values)
    sm_df_50 = pd.DataFrame(index=validation_period, columns=info_df["station"].values)

    for t in validation_period:
        try:
            downscaled_sm_t = xr.open_dataset(os.path.join(high_res_path, str(t)[0:10]+".nc"))["sm_high_res"]
        except:
            continue

        for i in info_df.index:
            sm_df_01.loc[t, info_df.loc[i].station] = downscaled_sm_t.sel(lat=info_df.loc[i].lat, lon=info_df.loc[i].lon, method="nearest").values
            sm_df_05.loc[t, info_df.loc[i].station] = downscaled_sm_t.coarsen(lat=5,lon=5).mean().sel(lat=info_df.loc[i].lat, lon=info_df.loc[i].lon, method="nearest").values
            sm_df_10.loc[t, info_df.loc[i].station] = downscaled_sm_t.coarsen(lat=10,lon=10).mean().sel(lat=info_df.loc[i].lat, lon=info_df.loc[i].lon, method="nearest").values
            sm_df_25.loc[t, info_df.loc[i].station] = downscaled_sm_t.coarsen(lat=25,lon=25).mean().sel(lat=info_df.loc[i].lat, lon=info_df.loc[i].lon, method="nearest").values
            sm_df_50.loc[t, info_df.loc[i].station] = downscaled_sm_t.coarsen(lat=50,lon=50).mean().sel(lat=info_df.loc[i].lat, lon=info_df.loc[i].lon, method="nearest").values

    sm_df_01.to_csv(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results",
                                   "intermediate_results", "csv", "timeseries_4_validation", "4_spatial_heterogeneity", "sm_01.csv"))
    sm_df_05.to_csv(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results",
                                   "intermediate_results", "csv", "timeseries_4_validation", "4_spatial_heterogeneity", "sm_05.csv"))
    sm_df_10.to_csv(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results",
                                   "intermediate_results", "csv", "timeseries_4_validation", "4_spatial_heterogeneity", "sm_10.csv"))
    sm_df_25.to_csv(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results",
                                   "intermediate_results", "csv", "timeseries_4_validation", "4_spatial_heterogeneity", "sm_25.csv"))
    sm_df_50.to_csv(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results",
                                   "intermediate_results", "csv", "timeseries_4_validation", "4_spatial_heterogeneity", "sm_50.csv"))

    return None

def extract_spatial_heterogeneity_metrics():
    landcover_classes = [0,1,2,3,4,5,6]
    # read in-situ SM
    insitu_path = os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "insitu",
                               "validation_insitu")
    datasets_path = os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets")

    ismn_reader = ISMN_Interface(insitu_path)
    ids = ismn_reader.get_dataset_ids(variable="soil moisture", min_depth=0, max_depth=0.1)
    info_df = pd.DataFrame(columns=["network", "station", "lon", "lat", "depth_from", "depth_to", "lc", "climate"],
                           index=ids)
    for idx in ids:
        metadata = ismn_reader.metadata[idx]
        info_df.loc[idx] = [metadata["network"], metadata["station"], metadata["longitude"], metadata["latitude"],
                            metadata["depth_from"], metadata["depth_to"], metadata[12], metadata[14]]
    info_df = info_df.drop_duplicates("station")
    info_df[info_df["climate"] == ""] = np.nan
    info_df = info_df.dropna()

    surrounding_windows_dict = {"25": 0.25,
                                "05": 0.05,
                                "01": 0.01}

    datasets_dict = {"LC": os.path.join("CLC", "LC_cropped.nc"),
                     "DEM": os.path.join("DEM", "dem.nc"),
                     "CLAY": os.path.join("SOIL", "clay.nc"),
                     "SAND": os.path.join("SOIL", "sand.nc"),
                     "OC": os.path.join("SOIL", "oc.nc")}

    cci025_xr = xr.open_dataset(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets",
                                             "ESA_CCI_SM", "cci_sm.nc"))
    cmh_1km = xr.open_dataset(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results",
                                                    "high_res", "2008-01-01.nc"))["sm_high_res"]
    cmh_5km = xr.open_dataset(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results",
                                                    "medium_res", "2008-01-01.nc"))["sm_medium_res"]

    spatial_heterogeneity_df = pd.DataFrame(columns=["value", "metric", "spatial_res", "dataset", "station_name", "station_lon", "station_lat"])
    for d_name, d_path in datasets_dict.items():
        dataset_tmp = xr.open_dataset(os.path.join(datasets_path, d_path))

        for i in info_df.index:
            lon_tmp = info_df.loc[i, "lon"]
            lat_tmp = info_df.loc[i, "lat"]

            for surrounding_window_size, surrounding_window_tmp in surrounding_windows_dict.items():

                if surrounding_window_size == "25":
                    lon_tmp_satellite = cci025_xr.sel(lon=lon_tmp, lat=lat_tmp, method="nearest").isel(time=0).lon.values
                    lat_tmp_satellite = cci025_xr.sel(lon=lon_tmp, lat=lat_tmp, method="nearest").isel(time=0).lat.values
                elif surrounding_window_size == "05":
                    lon_tmp_satellite = cmh_5km.sel(lon=lon_tmp, lat=lat_tmp, method="nearest").isel(time=0).lon.values
                    lat_tmp_satellite = cmh_5km.sel(lon=lon_tmp, lat=lat_tmp, method="nearest").isel(time=0).lat.values
                else:
                    lon_tmp_satellite = cmh_1km.sel(lon=lon_tmp, lat=lat_tmp, method="nearest").isel(time=0).lon.values
                    lat_tmp_satellite = cmh_1km.sel(lon=lon_tmp, lat=lat_tmp, method="nearest").isel(time=0).lat.values


                dataset_subset = dataset_tmp.sel(
                    lon=slice(lon_tmp_satellite - surrounding_window_tmp / 2, lon_tmp_satellite + surrounding_window_tmp / 2),
                    lat=slice(lat_tmp_satellite + surrounding_window_tmp / 2, lat_tmp_satellite - surrounding_window_tmp / 2))

                if d_name == "LC":
                    # "water"
                    dataset_subset = xr.where((dataset_subset == 200) | (dataset_subset == 80), 0, dataset_subset)
                    #"forest"
                    dataset_subset = xr.where((dataset_subset > 110) & (dataset_subset < 200), 1, dataset_subset)
                    # "herbaceous"
                    dataset_subset = xr.where(
                            (dataset_subset == 20) | (dataset_subset == 30) | (dataset_subset == 90) | (
                                        dataset_subset == 100), 2, dataset_subset)
                    # "bare_soil"
                    dataset_subset = xr.where((dataset_subset == 60), 3, dataset_subset)
                    # "cropland"
                    dataset_subset = xr.where((dataset_subset == 40), 4, dataset_subset)
                    # "urban
                    dataset_subset = xr.where((dataset_subset == 50), 5, dataset_subset)
                    #"ice"
                    dataset_subset = xr.where((dataset_subset == 70), 6, dataset_subset)

                    lc_counts_df = dataset_subset.__xarray_dataarray_variable__.to_dataframe()[
                        "__xarray_dataarray_variable__"].value_counts()

                    relative_probabilities_df = lc_counts_df / lc_counts_df.sum()
                    H_shannon_entropy = -(relative_probabilities_df * np.log(relative_probabilities_df)).sum()

                    spatial_heterogeneity_tmp = pd.DataFrame({"value": H_shannon_entropy,
                                                              "metric": "entropy",
                                                             "spatial_res": surrounding_window_size,
                                                             "dataset": d_name,
                                                              "station_name": info_df.loc[i,"station"],
                                                             "station_lon": lon_tmp,
                                                             "station_lat": lat_tmp}, index=[0])
                else:

                    std_tmp = np.std(dataset_subset.__xarray_dataarray_variable__.values)
                    avg_tmp = np.average(dataset_subset.__xarray_dataarray_variable__.values)
                    cv_tmp = std_tmp / avg_tmp

                    spatial_heterogeneity_tmp = pd.DataFrame({"value": [std_tmp, avg_tmp, cv_tmp],
                                                              "metric": ["std","avg","cv"],
                                                             "spatial_res": surrounding_window_size,
                                                             "dataset": d_name,
                                                              "station_name": info_df.loc[i,"station"],
                                                             "station_lon": lon_tmp,
                                                             "station_lat": lat_tmp})
                spatial_heterogeneity_df = spatial_heterogeneity_df.append(spatial_heterogeneity_tmp)
    spatial_heterogeneity_df.to_csv(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results",
                                                 "intermediate_results", "spatial_heterogeneity.csv"))

    fig, axs = plt.subplots(1,5, figsize=(15,3))
    axs[0].scatter(spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "entropy") &
                                             (spatial_heterogeneity_df["spatial_res"] == "25") &
                                             (spatial_heterogeneity_df["dataset"] == "LC"), "value"],
                spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "entropy") &
                                             (spatial_heterogeneity_df["spatial_res"] == "01") &
                                             (spatial_heterogeneity_df["dataset"] == "LC"), "value"],
                     s=40, alpha=.3, edgecolors="none", c="black")
    axs[0].plot([spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "entropy") &
                                             (spatial_heterogeneity_df["dataset"] == "LC"),"value"].min(),
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "entropy") &
                                                (spatial_heterogeneity_df["dataset"] == "LC"), "value"].max()],
                  [spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "entropy") &
                                                (spatial_heterogeneity_df["dataset"] == "LC"), "value"].min(),
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "entropy") &
                                                (spatial_heterogeneity_df["dataset"] == "LC"), "value"].max()],
                  ls=":", c="r" )
    axs[1].scatter(spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                             (spatial_heterogeneity_df["spatial_res"] == "25") &
                                             (spatial_heterogeneity_df["dataset"] == "DEM"), "value"],
                spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                             (spatial_heterogeneity_df["spatial_res"] == "01") &
                                             (spatial_heterogeneity_df["dataset"] == "DEM"), "value"],
                     s=40, alpha=.3, edgecolors="none", c="black")
    axs[1].plot([spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                             (spatial_heterogeneity_df["dataset"] == "DEM"),"value"].min(),
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["dataset"] == "DEM"), "value"].max()],
                  [spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["dataset"] == "DEM"), "value"].min(),
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["dataset"] == "DEM"), "value"].max()],
                  ls=":", c="r" )
    axs[2].scatter(spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                             (spatial_heterogeneity_df["spatial_res"] == "25") &
                                             (spatial_heterogeneity_df["dataset"] == "CLAY"), "value"],
                spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                             (spatial_heterogeneity_df["spatial_res"] == "01") &
                                             (spatial_heterogeneity_df["dataset"] == "CLAY"), "value"],
                     s=40, alpha=.3, edgecolors="none", c="black")
    axs[2].plot([spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                             (spatial_heterogeneity_df["dataset"] == "CLAY"),"value"].min(),
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["dataset"] == "CLAY"), "value"].max()],
                  [spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["dataset"] == "CLAY"), "value"].min(),
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["dataset"] == "CLAY"), "value"].max()],
                  ls=":", c="r" )
    axs[3].scatter(spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                             (spatial_heterogeneity_df["spatial_res"] == "25") &
                                             (spatial_heterogeneity_df["dataset"] == "SAND"), "value"],
                spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                             (spatial_heterogeneity_df["spatial_res"] == "01") &
                                             (spatial_heterogeneity_df["dataset"] == "SAND"), "value"],
                     s=40, alpha=.3, edgecolors="none", c="black")
    axs[3].plot([spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                             (spatial_heterogeneity_df["dataset"] == "SAND"),"value"].min(),
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["dataset"] == "SAND"), "value"].max()],
                  [spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["dataset"] == "SAND"), "value"].min(),
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["dataset"] == "SAND"), "value"].max()],
                  ls=":", c="r" )
    axs[4].scatter(spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                             (spatial_heterogeneity_df["spatial_res"] == "25") &
                                             (spatial_heterogeneity_df["dataset"] == "OC"), "value"],
                spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                             (spatial_heterogeneity_df["spatial_res"] == "01") &
                                             (spatial_heterogeneity_df["dataset"] == "OC"), "value"],
                     s=40, alpha=.3, edgecolors="none", c="black")
    axs[4].plot([spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                             (spatial_heterogeneity_df["dataset"] == "OC"),"value"].min(),
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["dataset"] == "OC"), "value"].max()],
                  [spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["dataset"] == "OC"), "value"].min(),
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["dataset"] == "OC"), "value"].max()],
                  ls=":", c="r" )


    axs[0].set_xlim(0,
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "entropy") &
                                                (spatial_heterogeneity_df["spatial_res"] == "25") &
                                                (spatial_heterogeneity_df["dataset"] == "LC"), "value"].quantile(.975))
    axs[0].set_ylim(0,
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "entropy") &
                                                (spatial_heterogeneity_df["spatial_res"] == "01") &
                                                (spatial_heterogeneity_df["dataset"] == "LC"), "value"].quantile(.975))
    axs[1].set_xlim(0,
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["spatial_res"] == "25") &
                                                (spatial_heterogeneity_df["dataset"] == "DEM"), "value"].quantile(.975))
    axs[1].set_ylim(0,
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["spatial_res"] == "01") &
                                                (spatial_heterogeneity_df["dataset"] == "DEM"), "value"].quantile(.975))
    axs[2].set_xlim(0,
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["spatial_res"] == "25") &
                                                (spatial_heterogeneity_df["dataset"] == "CLAY"), "value"].quantile(.975))
    axs[2].set_ylim(0,
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["spatial_res"] == "01") &
                                                (spatial_heterogeneity_df["dataset"] == "CLAY"), "value"].quantile(.975))
    axs[3].set_xlim(0,
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["spatial_res"] == "25") &
                                                (spatial_heterogeneity_df["dataset"] == "SAND"), "value"].quantile(.975))
    axs[3].set_ylim(0,
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["spatial_res"] == "01") &
                                                (spatial_heterogeneity_df["dataset"] == "SAND"), "value"].quantile(.975))
    axs[4].set_xlim(0,
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["spatial_res"] == "25") &
                                                (spatial_heterogeneity_df["dataset"] == "OC"), "value"].quantile(.975))
    axs[4].set_ylim(0,
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["spatial_res"] == "01") &
                                                (spatial_heterogeneity_df["dataset"] == "OC"), "value"].quantile(.975))
    axs[0].set_title("LC (Entropy)")
    axs[1].set_title("DEM (Coeff.Var)")
    axs[2].set_title("CLAY (Coeff.Var)")
    axs[3].set_title("SAND (Coeff.Var)")
    axs[4].set_title("OC (Coeff.Var)")

    axs[0].set_xlabel("CCI SM (0.25°)")
    axs[1].set_xlabel("CCI SM (0.25°)")
    axs[2].set_xlabel("CCI SM (0.25°)")
    axs[3].set_xlabel("CCI SM (0.25°)")
    axs[4].set_xlabel("CCI SM (0.25°)")

    axs[0].set_ylabel("CMH SM (0.01°)")

    axs[0].set_yticks([])
    axs[1].set_yticks([])
    axs[2].set_yticks([])
    axs[3].set_yticks([])
    axs[4].set_yticks([])

    plt.tight_layout()

    plt.savefig(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results", "intermediate_results",
                             "plots", "spatial_heterogeneity_at_ISMN.png"), dpi=350)
    plt.close()

    """
    
    axs[0].set_xlim(spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "entropy") &
                                                 (spatial_heterogeneity_df["spatial_res"] == "25") &
                                                 (spatial_heterogeneity_df["dataset"] == "LC"), "value"].quantile(.025),
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "entropy") &
                                                (spatial_heterogeneity_df["spatial_res"] == "25") &
                                                (spatial_heterogeneity_df["dataset"] == "LC"), "value"].quantile(.975))
    axs[0].set_ylim(spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "entropy") &
                                                 (spatial_heterogeneity_df["spatial_res"] == "01") &
                                                 (spatial_heterogeneity_df["dataset"] == "LC"), "value"].quantile(.025),
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "entropy") &
                                                (spatial_heterogeneity_df["spatial_res"] == "01") &
                                                (spatial_heterogeneity_df["dataset"] == "LC"), "value"].quantile(.975))
    axs[1].set_xlim(spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                 (spatial_heterogeneity_df["spatial_res"] == "25") &
                                                 (spatial_heterogeneity_df["dataset"] == "DEM"), "value"].quantile(.025),
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["spatial_res"] == "25") &
                                                (spatial_heterogeneity_df["dataset"] == "DEM"), "value"].quantile(.975))
    axs[1].set_ylim(spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                 (spatial_heterogeneity_df["spatial_res"] == "01") &
                                                 (spatial_heterogeneity_df["dataset"] == "DEM"), "value"].quantile(.025),
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["spatial_res"] == "01") &
                                                (spatial_heterogeneity_df["dataset"] == "DEM"), "value"].quantile(.975))
    axs[2].set_xlim(spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                 (spatial_heterogeneity_df["spatial_res"] == "25") &
                                                 (spatial_heterogeneity_df["dataset"] == "CLAY"), "value"].quantile(.025),
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["spatial_res"] == "25") &
                                                (spatial_heterogeneity_df["dataset"] == "CLAY"), "value"].quantile(.975))
    axs[2].set_ylim(spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                 (spatial_heterogeneity_df["spatial_res"] == "01") &
                                                 (spatial_heterogeneity_df["dataset"] == "CLAY"), "value"].quantile(.025),
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["spatial_res"] == "01") &
                                                (spatial_heterogeneity_df["dataset"] == "CLAY"), "value"].quantile(.975))
    axs[3].set_xlim(spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                 (spatial_heterogeneity_df["spatial_res"] == "25") &
                                                 (spatial_heterogeneity_df["dataset"] == "SAND"), "value"].quantile(.025),
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["spatial_res"] == "25") &
                                                (spatial_heterogeneity_df["dataset"] == "SAND"), "value"].quantile(.975))
    axs[3].set_ylim(spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                 (spatial_heterogeneity_df["spatial_res"] == "01") &
                                                 (spatial_heterogeneity_df["dataset"] == "SAND"), "value"].quantile(.025),
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["spatial_res"] == "01") &
                                                (spatial_heterogeneity_df["dataset"] == "SAND"), "value"].quantile(.975))
    axs[4].set_xlim(spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                 (spatial_heterogeneity_df["spatial_res"] == "25") &
                                                 (spatial_heterogeneity_df["dataset"] == "OC"), "value"].quantile(.025),
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["spatial_res"] == "25") &
                                                (spatial_heterogeneity_df["dataset"] == "OC"), "value"].quantile(.975))
    axs[4].set_ylim(spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                 (spatial_heterogeneity_df["spatial_res"] == "01") &
                                                 (spatial_heterogeneity_df["dataset"] == "OC"), "value"].quantile(.025),
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["spatial_res"] == "01") &
                                                (spatial_heterogeneity_df["dataset"] == "OC"), "value"].quantile(.975))
    """

    return None


def extract_spatial_heterogeneity_metrics_test_v02():
    landcover_classes = [0, 1, 2, 3, 4, 5, 6]
    # read in-situ SM
    insitu_path = os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "insitu",
                               "validation_insitu")
    datasets_path = os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets")

    ismn_reader = ISMN_Interface(insitu_path)
    ids = ismn_reader.get_dataset_ids(variable="soil moisture", min_depth=0, max_depth=0.1)
    info_df = pd.DataFrame(columns=["network", "station", "lon", "lat", "depth_from", "depth_to", "lc", "climate"],
                           index=ids)
    for idx in ids:
        metadata = ismn_reader.metadata[idx]
        info_df.loc[idx] = [metadata["network"], metadata["station"], metadata["longitude"], metadata["latitude"],
                            metadata["depth_from"], metadata["depth_to"], metadata[12], metadata[14]]
    info_df = info_df.drop_duplicates("station")
    info_df[info_df["climate"] == ""] = np.nan
    info_df = info_df.dropna()

    surrounding_windows_dict = {"50": 0.50,
                                "25": 0.25,
                                "05": 0.10,
                                "01": 0.01}

    datasets_dict = {"LC": os.path.join("CLC", "LC_cropped.nc"),
                     "DEM": os.path.join("DEM", "dem.nc"),
                     "CLAY": os.path.join("SOIL", "clay.nc"),
                     "SAND": os.path.join("SOIL", "sand.nc"),
                     "OC": os.path.join("SOIL", "oc.nc")}

    cmh_1km = xr.open_dataset(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results",
                                           "high_res", "2008-01-01.nc"))["sm_high_res"]



    spatial_heterogeneity_df = pd.DataFrame(
        columns=["value", "metric", "spatial_res", "dataset", "station_name", "station_lon", "station_lat"])
    for d_name, d_path in datasets_dict.items():
        dataset_tmp = xr.open_dataset(os.path.join(datasets_path, d_path))

        for i in info_df.index:
            lon_tmp = info_df.loc[i, "lon"]
            lat_tmp = info_df.loc[i, "lat"]

            for surrounding_window_size, surrounding_window_tmp in surrounding_windows_dict.items():

                if surrounding_window_size == "25":
                    lon_tmp_satellite = cci025_xr.sel(lon=lon_tmp, lat=lat_tmp, method="nearest").isel(
                        time=0).lon.values
                    lat_tmp_satellite = cci025_xr.sel(lon=lon_tmp, lat=lat_tmp, method="nearest").isel(
                        time=0).lat.values
                elif surrounding_window_size == "05":
                    lon_tmp_satellite = cmh_5km.sel(lon=lon_tmp, lat=lat_tmp, method="nearest").isel(time=0).lon.values
                    lat_tmp_satellite = cmh_5km.sel(lon=lon_tmp, lat=lat_tmp, method="nearest").isel(time=0).lat.values
                else:
                    lon_tmp_satellite = cmh_1km.sel(lon=lon_tmp, lat=lat_tmp, method="nearest").isel(time=0).lon.values
                    lat_tmp_satellite = cmh_1km.sel(lon=lon_tmp, lat=lat_tmp, method="nearest").isel(time=0).lat.values

                dataset_subset = dataset_tmp.sel(
                    lon=slice(lon_tmp_satellite - surrounding_window_tmp / 2,
                              lon_tmp_satellite + surrounding_window_tmp / 2),
                    lat=slice(lat_tmp_satellite + surrounding_window_tmp / 2,
                              lat_tmp_satellite - surrounding_window_tmp / 2))

                if d_name == "LC":
                    # "water"
                    dataset_subset = xr.where((dataset_subset == 200) | (dataset_subset == 80), 0, dataset_subset)
                    # "forest"
                    dataset_subset = xr.where((dataset_subset > 110) & (dataset_subset < 200), 1, dataset_subset)
                    # "herbaceous"
                    dataset_subset = xr.where(
                        (dataset_subset == 20) | (dataset_subset == 30) | (dataset_subset == 90) | (
                                dataset_subset == 100), 2, dataset_subset)
                    # "bare_soil"
                    dataset_subset = xr.where((dataset_subset == 60), 3, dataset_subset)
                    # "cropland"
                    dataset_subset = xr.where((dataset_subset == 40), 4, dataset_subset)
                    # "urban
                    dataset_subset = xr.where((dataset_subset == 50), 5, dataset_subset)
                    # "ice"
                    dataset_subset = xr.where((dataset_subset == 70), 6, dataset_subset)

                    lc_counts_df = dataset_subset.__xarray_dataarray_variable__.to_dataframe()[
                        "__xarray_dataarray_variable__"].value_counts()

                    relative_probabilities_df = lc_counts_df / lc_counts_df.sum()
                    H_shannon_entropy = -(relative_probabilities_df * np.log(relative_probabilities_df)).sum()

                    spatial_heterogeneity_tmp = pd.DataFrame({"value": H_shannon_entropy,
                                                              "metric": "entropy",
                                                              "spatial_res": surrounding_window_size,
                                                              "dataset": d_name,
                                                              "station_name": info_df.loc[i, "station"],
                                                              "station_lon": lon_tmp,
                                                              "station_lat": lat_tmp}, index=[0])
                else:

                    std_tmp = np.std(dataset_subset.__xarray_dataarray_variable__.values)
                    avg_tmp = np.average(dataset_subset.__xarray_dataarray_variable__.values)
                    cv_tmp = std_tmp / avg_tmp

                    spatial_heterogeneity_tmp = pd.DataFrame({"value": [std_tmp, avg_tmp, cv_tmp],
                                                              "metric": ["std", "avg", "cv"],
                                                              "spatial_res": surrounding_window_size,
                                                              "dataset": d_name,
                                                              "station_name": info_df.loc[i, "station"],
                                                              "station_lon": lon_tmp,
                                                              "station_lat": lat_tmp})
                spatial_heterogeneity_df = spatial_heterogeneity_df.append(spatial_heterogeneity_tmp)
    spatial_heterogeneity_df.to_csv(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results",
                                                 "intermediate_results", "spatial_heterogeneity.csv"))

    fig, axs = plt.subplots(1, 5, figsize=(15, 3))
    axs[0].scatter(spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "entropy") &
                                                (spatial_heterogeneity_df["spatial_res"] == "25") &
                                                (spatial_heterogeneity_df["dataset"] == "LC"), "value"],
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "entropy") &
                                                (spatial_heterogeneity_df["spatial_res"] == "01") &
                                                (spatial_heterogeneity_df["dataset"] == "LC"), "value"],
                   s=40, alpha=.3, edgecolors="none", c="black")
    axs[0].plot([spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "entropy") &
                                              (spatial_heterogeneity_df["dataset"] == "LC"), "value"].min(),
                 spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "entropy") &
                                              (spatial_heterogeneity_df["dataset"] == "LC"), "value"].max()],
                [spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "entropy") &
                                              (spatial_heterogeneity_df["dataset"] == "LC"), "value"].min(),
                 spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "entropy") &
                                              (spatial_heterogeneity_df["dataset"] == "LC"), "value"].max()],
                ls=":", c="r")
    axs[1].scatter(spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["spatial_res"] == "25") &
                                                (spatial_heterogeneity_df["dataset"] == "DEM"), "value"],
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["spatial_res"] == "01") &
                                                (spatial_heterogeneity_df["dataset"] == "DEM"), "value"],
                   s=40, alpha=.3, edgecolors="none", c="black")
    axs[1].plot([spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                              (spatial_heterogeneity_df["dataset"] == "DEM"), "value"].min(),
                 spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                              (spatial_heterogeneity_df["dataset"] == "DEM"), "value"].max()],
                [spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                              (spatial_heterogeneity_df["dataset"] == "DEM"), "value"].min(),
                 spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                              (spatial_heterogeneity_df["dataset"] == "DEM"), "value"].max()],
                ls=":", c="r")
    axs[2].scatter(spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["spatial_res"] == "25") &
                                                (spatial_heterogeneity_df["dataset"] == "CLAY"), "value"],
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["spatial_res"] == "01") &
                                                (spatial_heterogeneity_df["dataset"] == "CLAY"), "value"],
                   s=40, alpha=.3, edgecolors="none", c="black")
    axs[2].plot([spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                              (spatial_heterogeneity_df["dataset"] == "CLAY"), "value"].min(),
                 spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                              (spatial_heterogeneity_df["dataset"] == "CLAY"), "value"].max()],
                [spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                              (spatial_heterogeneity_df["dataset"] == "CLAY"), "value"].min(),
                 spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                              (spatial_heterogeneity_df["dataset"] == "CLAY"), "value"].max()],
                ls=":", c="r")
    axs[3].scatter(spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["spatial_res"] == "25") &
                                                (spatial_heterogeneity_df["dataset"] == "SAND"), "value"],
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["spatial_res"] == "01") &
                                                (spatial_heterogeneity_df["dataset"] == "SAND"), "value"],
                   s=40, alpha=.3, edgecolors="none", c="black")
    axs[3].plot([spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                              (spatial_heterogeneity_df["dataset"] == "SAND"), "value"].min(),
                 spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                              (spatial_heterogeneity_df["dataset"] == "SAND"), "value"].max()],
                [spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                              (spatial_heterogeneity_df["dataset"] == "SAND"), "value"].min(),
                 spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                              (spatial_heterogeneity_df["dataset"] == "SAND"), "value"].max()],
                ls=":", c="r")
    axs[4].scatter(spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["spatial_res"] == "25") &
                                                (spatial_heterogeneity_df["dataset"] == "OC"), "value"],
                   spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                (spatial_heterogeneity_df["spatial_res"] == "01") &
                                                (spatial_heterogeneity_df["dataset"] == "OC"), "value"],
                   s=40, alpha=.3, edgecolors="none", c="black")
    axs[4].plot([spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                              (spatial_heterogeneity_df["dataset"] == "OC"), "value"].min(),
                 spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                              (spatial_heterogeneity_df["dataset"] == "OC"), "value"].max()],
                [spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                              (spatial_heterogeneity_df["dataset"] == "OC"), "value"].min(),
                 spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                              (spatial_heterogeneity_df["dataset"] == "OC"), "value"].max()],
                ls=":", c="r")

    axs[0].set_xlim(0,
                    spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "entropy") &
                                                 (spatial_heterogeneity_df["spatial_res"] == "25") &
                                                 (spatial_heterogeneity_df["dataset"] == "LC"), "value"].quantile(.975))
    axs[0].set_ylim(0,
                    spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "entropy") &
                                                 (spatial_heterogeneity_df["spatial_res"] == "01") &
                                                 (spatial_heterogeneity_df["dataset"] == "LC"), "value"].quantile(.975))
    axs[1].set_xlim(0,
                    spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                 (spatial_heterogeneity_df["spatial_res"] == "25") &
                                                 (spatial_heterogeneity_df["dataset"] == "DEM"), "value"].quantile(
                        .975))
    axs[1].set_ylim(0,
                    spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                 (spatial_heterogeneity_df["spatial_res"] == "01") &
                                                 (spatial_heterogeneity_df["dataset"] == "DEM"), "value"].quantile(
                        .975))
    axs[2].set_xlim(0,
                    spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                 (spatial_heterogeneity_df["spatial_res"] == "25") &
                                                 (spatial_heterogeneity_df["dataset"] == "CLAY"), "value"].quantile(
                        .975))
    axs[2].set_ylim(0,
                    spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                 (spatial_heterogeneity_df["spatial_res"] == "01") &
                                                 (spatial_heterogeneity_df["dataset"] == "CLAY"), "value"].quantile(
                        .975))
    axs[3].set_xlim(0,
                    spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                 (spatial_heterogeneity_df["spatial_res"] == "25") &
                                                 (spatial_heterogeneity_df["dataset"] == "SAND"), "value"].quantile(
                        .975))
    axs[3].set_ylim(0,
                    spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                 (spatial_heterogeneity_df["spatial_res"] == "01") &
                                                 (spatial_heterogeneity_df["dataset"] == "SAND"), "value"].quantile(
                        .975))
    axs[4].set_xlim(0,
                    spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                 (spatial_heterogeneity_df["spatial_res"] == "25") &
                                                 (spatial_heterogeneity_df["dataset"] == "OC"), "value"].quantile(.975))
    axs[4].set_ylim(0,
                    spatial_heterogeneity_df.loc[(spatial_heterogeneity_df["metric"] == "cv") &
                                                 (spatial_heterogeneity_df["spatial_res"] == "01") &
                                                 (spatial_heterogeneity_df["dataset"] == "OC"), "value"].quantile(.975))
    axs[0].set_title("LC (Entropy)")
    axs[1].set_title("DEM (Coeff.Var)")
    axs[2].set_title("CLAY (Coeff.Var)")
    axs[3].set_title("SAND (Coeff.Var)")
    axs[4].set_title("OC (Coeff.Var)")

    axs[0].set_xlabel("CCI SM (0.25°)")
    axs[1].set_xlabel("CCI SM (0.25°)")
    axs[2].set_xlabel("CCI SM (0.25°)")
    axs[3].set_xlabel("CCI SM (0.25°)")
    axs[4].set_xlabel("CCI SM (0.25°)")

    axs[0].set_ylabel("CMH SM (0.01°)")

    axs[0].set_yticks([])
    axs[1].set_yticks([])
    axs[2].set_yticks([])
    axs[3].set_yticks([])
    axs[4].set_yticks([])

    plt.tight_layout()

    plt.savefig(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "results", "intermediate_results",
                             "plots", "spatial_heterogeneity_at_ISMN.png"), dpi=350)
    plt.close()


    return None


def preprocess_save_esaccism(ccism_path, srtm_path, eumetsatdc_path, datapath):
    cci_xr = c_reader.read_cci_sm(ccism_path)
    dem_xr = c_reader.read_dem(srtm_path, "medium_res")
    cci_cropped_xr = spatial_masking(cci_xr, dem_xr)
    ndvi_xr = c_reader.read_eumetsat_ndvi(eumetsatdc_path)
    ndvi_xr = upscale(ndvi_xr, dem_xr)
    ndvi_xr = get_daily_observations(ndvi_xr)
    tmin = max(cci_cropped_xr.time[0].values, ndvi_xr.time[0].values)
    tmax = min(cci_cropped_xr.time[-1].values, ndvi_xr.time[-1].values)
    ndvi_xr = ndvi_xr.loc[dict(time=slice(tmin, tmax))]
    cci_cropped_xr = cci_cropped_xr.loc[dict(time=slice(tmin, tmax))]
    cci_cropped_xr.to_netcdf(os.path.join(datapath, "ESA_CCI_SM", "cci_sm.nc"))

    cci_cropped_xr = xr.open_dataset(os.path.join(datapath, "ESA_CCI_SM", "cci_sm.nc"))
    cci_coarse_res = cci_cropped_xr["sm"].rolling({"lat": 5, "lon": 5}, min_periods=1, center=True).mean()
    cci_coarse_res.to_netcdf(os.path.join(datapath, "ESA_CCI_SM", "cci_sm_coarse_res_1-25.nc"))
    return None


def preprocess_save_datasets_for_carolina_summerstudent(srtm_path):
    import geopandas as gpd

    inpath = os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets")
    outpath = os.path.join(rsroot.x, "staff", "lz", "waterline", "summer_student", "datasets")

    # 1) read shp aoi
    shp_aoi = gpd.read_file(os.path.join(outpath, "shp", "shp_aoi.shp"))

    # 2) read and crop ancillary datasets
    ancillary_variables = ["CLC", "DEM", "SOIL"]
    for variable in ancillary_variables:
        if variable == "CLC":
            filenames = glob.glob(inpath + "/" + variable + "/fraction_*.nc")
        elif variable == "DEM":
            filenames = glob.glob(inpath + "/" + variable + "/dem_*res.nc")
        elif variable == "SOIL":
            filenames = glob.glob(inpath + "/" + variable + "/*_res.nc")
        else:
            print("error")

        for f in filenames:
            tmp_f = xr.open_dataset(f)
            tmp_f = tmp_f.rio.set_spatial_dims(x_dim="lon", y_dim="lat")
            tmp_f = tmp_f.rio.write_crs("epsg:4326")

            tmp_f = tmp_f.rio.clip(shp_aoi.geometry.values, all_touched=True)

            tmp_f.to_netcdf(os.path.join(outpath, variable, f.split("/")[-1]))


    # 3) read and crop NDVI
    eumetsatdc_path = os.path.join(rsroot.r, "Datapool", "EUM_DC", "01_raw", "datasets", "vegetation_drought")
    ndvi_xr = c_reader.read_eumetsat_ndvi(eumetsatdc_path, time_limit = True)
    ndvi_xr = ndvi_xr.rio.set_spatial_dims(x_dim="lon", y_dim="lat")
    ndvi_xr = ndvi_xr.rio.write_crs("epsg:4326")
    ndvi_xr = ndvi_xr.rio.clip(shp_aoi.geometry.values, all_touched=True)

    ndvi_xr.to_netcdf(os.path.join(outpath, "EUMETSAT_DC", "ndvi.nc"))

    # 4) read and crop ESA CCI SM
    srtm_path = os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "DEM")
    ccism_path = os.path.join(rsroot.r, "Projects", "CCIplus_Soil_Moisture", "07_data", "ESA_CCI_SM_v08.1_GAPFILLED",
                              "07_ts2img")
    ccism_path = ccism_path.replace("/radar/", "/climers/")
    cci_xr = c_reader.read_cci_sm(ccism_path, gapfilled=True)
    dem_xr = c_reader.read_dem(srtm_path, "medium_res")
    cci_cropped_xr = spatial_masking(cci_xr, dem_xr)

    cci_cropped_xr = cci_cropped_xr.rio.set_spatial_dims(x_dim="lon", y_dim="lat")
    cci_cropped_xr = cci_cropped_xr.rio.write_crs("epsg:4326")
    cci_cropped_xr = cci_cropped_xr.rio.clip(shp_aoi.geometry.values, all_touched=True)

    cci_cropped_xr.to_netcdf(os.path.join(outpath, "ESA_CCI_SM_GAPFILLED", "cci_sm_gapfilled.nc"))
    cci_cropped_xr = xr.open_dataset(os.path.join(outpath, "ESA_CCI_SM_GAPFILLED", "cci_sm_gapfilled.nc"))
    cci_coarse_res = cci_cropped_xr["sm"].rolling({"lat": 5, "lon": 5}, min_periods=1, center=True).mean()
    cci_coarse_res.to_netcdf(os.path.join(outpath, "ESA_CCI_SM_GAPFILLED", "cci_sm_gapfilled_coarse_res_1-25.nc"))
    return None

