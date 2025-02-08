import pandas as pd
import numpy as np
from skopt import BayesSearchCV
from skopt.space import Categorical, Integer
import itertools
from sklearn.ensemble import RandomForestRegressor
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from pathlib import Path
from cci_downscaling.utils import get_time, print_time

predictors = ["ndvi", "lst", "elevation", "clay", "sand", "oc", "cropland", "forest", "herbaceous", "coarsecci"]
target = ["sm"]
scores = ["r2", "neg_root_mean_squared_error"]


param_grid_rf = {
    'max_features': Categorical(["sqrt", "log2", None]),  # "auto" is deprecated
    'n_estimators': Integer(5,200),
    'min_samples_split': Integer(2,50),
    'min_samples_leaf': Integer(2,50),
    'criterion': Categorical(['absolute_error', 'squared_error']),
}


def extract_training_data(ndvi_resampled_xr, lst_resampled_xr, dem_resampled_xr, soil_resampled_xr, lc_resampled_xr, sm_xr, sm_coarse_xr, spatial_res, outpath=False):
    tmin = sm_xr.time.min().values
    tmax = sm_xr.time.max().values

    if spatial_res == "medium_res":
        # select every 3-rd grid cell, and then randomly select one year, to use as training data
        lat_values = lc_resampled_xr.lat.values[::3]
        lon_values = lc_resampled_xr.lon.values[::3]
    else:
        # select every 6-th grid cell, and then randomly select one year, to use as training data - to reduce computational time
        lat_values = lc_resampled_xr.lat.values[::6]
        lon_values = lc_resampled_xr.lon.values[::6]

    lon_lat_values = list(itertools.product(lon_values, lat_values))
    year_min = pd.DatetimeIndex([tmin]).year[0]
    year_max = pd.DatetimeIndex([tmax]).year[0]
    years = np.resize(list(range(year_min,year_max + 1)), len(lon_lat_values))
    np.random.shuffle(years)
    all_data = pd.DataFrame(columns=target+predictors+["lat","lon","year"])

    print("len:", len(lon_lat_values))
    for i in range(len(lon_lat_values)):
        print("i:", i)
        tmp_cell = lon_lat_values[i]
        tmp_year = years[i]

        tmp_year_dates = sm_xr.sel(time=(sm_xr.time.dt.year==tmp_year))
        tmp_year_min = tmp_year_dates.time[0].values
        tmp_year_max = tmp_year_dates.time[-1].values
        training_period = slice(pd.to_datetime(tmp_year_min).strftime("%Y-%m-%d"), pd.to_datetime(tmp_year_max).strftime("%Y-%m-%d"))

        tmp_clc = lc_resampled_xr.sel(lon=tmp_cell[0], lat=tmp_cell[1])

        if ((tmp_clc["urban"].values > 0.5) | (tmp_clc["water"].values > 0.5)
                | (tmp_clc["ice"].values > 0.5)):
            continue
        else:
            tmp_dem = dem_resampled_xr.sel(lon=tmp_cell[0], lat=tmp_cell[1])
            tmp_soil = soil_resampled_xr.sel(lon=tmp_cell[0], lat=tmp_cell[1])

            tmp_ndvi = ndvi_resampled_xr.sel(lon=tmp_cell[0], lat=tmp_cell[1], time=training_period)
            tmp_ndvi = tmp_ndvi.chunk(chunks=len(tmp_ndvi))

            if len(tmp_ndvi.time) < 37:
                tmp_ndvi_daily = tmp_ndvi.to_series().resample("D").interpolate().rolling(30,center=True).mean()  # why?
            else:
                tmp_ndvi = tmp_ndvi.compute()
                tmp_ndvi_daily = tmp_ndvi.to_series()

            tmp_lst = lst_resampled_xr.sel(lon=tmp_cell[0], lat=tmp_cell[1], time=training_period)
            tmp_lst = tmp_lst.chunk(chunks=len(tmp_lst))
            tmp_lst = tmp_lst.compute()
            tmp_lst_daily = tmp_lst.to_series()

            if spatial_res == "medium_res":
                tmp_sm_target = sm_xr["sm"].sel(lon=tmp_cell[0], lat=tmp_cell[1], time=training_period)
                tmp_sm_coarse_predictor = sm_coarse_xr["sm"].sel(lon=tmp_cell[0], lat=tmp_cell[1], method="nearest").sel(time=training_period)
            else:
                tmp_sm_target = sm_xr.sel(lon=tmp_cell[0], lat=tmp_cell[1], method="nearest").sel(time=training_period)
                tmp_sm_coarse_predictor = sm_coarse_xr["sm"].sel(lon=tmp_cell[0], lat=tmp_cell[1], method="nearest").sel(time=training_period)

            tmp_df = pd.DataFrame({"sm": tmp_sm_target.to_series(),
                                   "ndvi": tmp_ndvi_daily,
                                   "lst": tmp_lst_daily,
                                   "elevation": tmp_dem.values,
                                   "clay": tmp_soil["clay"].values,
                                   "sand": tmp_soil["sand"].values,
                                   "oc": tmp_soil["oc"].values,
                                   "bare_soil": tmp_clc["bare_soil"].values,
                                   "cropland": tmp_clc["cropland"].values,
                                   "forest": tmp_clc["forest"].values,
                                   "herbaceous": tmp_clc["herbaceous"].values,
                                   "ice": tmp_clc["ice"].values,
                                   "urban": tmp_clc["urban"].values,
                                   "water": tmp_clc["water"].values,
                                   "coarsecci": tmp_sm_coarse_predictor.to_series(),
                                   "lat": tmp_cell[1],
                                   "lon": tmp_cell[0],
                                   "year": tmp_year
                                   }, index=pd.date_range(tmp_sm_target.time.min().to_pandas(),
                                                          tmp_sm_target.time.max().to_pandas(), freq="D"))

            tmp_df = tmp_df.dropna(axis=0)
            all_data = pd.concat([all_data, tmp_df])

    all_data = all_data.dropna()

    output_dir = Path(f'{outpath}/csv/{spatial_res}')
    output_dir.mkdir(parents=True, exist_ok=True)

    all_data.to_csv(output_dir / "training_data.csv")

    # plot distribution of predictors and target

    output_dir = Path(f'{outpath}/plots/ML_downscaling/{spatial_res}')
    output_dir.mkdir(parents=True, exist_ok=True)

    for var in all_data.columns:
        plt.figure(figsize=(4,3))
        sns.histplot(
            pd.Series(all_data[var]), kde=True,
            color='darkblue', line_kws={'linewidth': 2},
            stat="density", kde_kws=dict(cut=3),
            alpha=.3, edgecolor=(1, 1, 1, .3)
        )
        #plt.title(var)
        plt.tight_layout()
        plt.savefig(output_dir / f"distribution_training_set_{var}.png", dpi=350)
        plt.close()

    import cartopy.crs as ccrs

    fig, axs = plt.subplots(1, 1, figsize=(10, 5), subplot_kw={'projection': ccrs.PlateCarree()})

    sc = plt.scatter(all_data["lon"], all_data["lat"],  s=1.5, c=all_data["year"], marker="o")
    plt.colorbar(sc)
    axs.coastlines()

    plt.title("training samples | "+spatial_res)
    plt.tight_layout()
    plt.savefig(output_dir / "spatial_distribution_training_set.png", dpi=350)
    plt.close()

    return None


def read_training_data(spatial_res, inpath):
    all_data = pd.read_csv(inpath / 'csv' / spatial_res / 'training_data.csv')
    return all_data


def train_downscaling_models(spatial_res, outpath):

    all_data = read_training_data(spatial_res, outpath)

    # when dealing with the medium-to-high resolution (0.05° to 0.01°) downscaling, select only 33% of the data because of computational time
    if spatial_res == "high_res":
        all_data = all_data.sample(frac=.33)

        output_dir = Path(f'{outpath}/csv/{spatial_res}')
        all_data.to_csv(output_dir / "training_data_sampled.csv")   # save sampled training data for SHAP values

    X = all_data[predictors]
    Y = all_data[target]
    Y_r = np.ravel(Y)

    # -------------------------- random forest --------------------------
    # 1) hyperparameter tuning
    hp_opt_rf = BayesSearchCV(RandomForestRegressor(n_jobs=12), param_grid_rf, n_iter=30, scoring="r2", cv=3, n_jobs=3)

    t_opt = get_time()
    hp_opt_rf.fit(X, Y_r)
    print_time(t_opt, 'BayesSearchCV.fit', outpath)


    output_dir = Path(f'{outpath}/downscaling_models/{spatial_res}')
    output_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(hp_opt_rf.best_params_, index=[0]).to_csv(output_dir / "RF_best_params.csv")
    joblib.dump(hp_opt_rf.best_params_, output_dir / "RF_best_params.sav")


    # read best hyperparameter setting for each model
    # -------------------------- random forest --------------------------
    rf_regr = joblib.load(outpath / 'downscaling_models' / spatial_res / 'RF_best_params.sav')
    rf_regr = RandomForestRegressor(criterion=rf_regr["criterion"], max_features=rf_regr["max_features"],
                                    min_samples_leaf=rf_regr["min_samples_leaf"],
                                    min_samples_split=rf_regr["min_samples_split"],
                                    n_estimators=rf_regr["n_estimators"],
                                    n_jobs=30)

    # ------------------------------------------------------------------------------------------------------------------
    # train the RF model using all available data, and save them for later use

    t_train = get_time()
    rf_regr.fit(X, Y)
    print_time(t_train, 'RandomForestRegressor.fit', outpath)

    pd.DataFrame(rf_regr.get_params(), index=[0]).to_csv(output_dir / "RF_used_params.csv")
    joblib.dump(rf_regr, outpath / 'downscaling_models' / spatial_res / 'RFregressor.sav')

    rf_regr = joblib.load(outpath / 'downscaling_models' / spatial_res / 'RFregressor.sav')
    # plot Permutation Importance --------------------------------------------------------------------------------------
    # (from https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance.html)
    # 1) using the entire training dataset
    result = permutation_importance(rf_regr, X=X, y=Y, scoring=scores, n_jobs=20)
    fig, axs = plt.subplots(1, 2, figsize=(12,5))
    for i in range(len(scores)):
        tmp_result = result[list(result.keys())[i]]

        sorted_importances_idx = tmp_result.importances_mean.argsort()
        importances = pd.DataFrame(tmp_result.importances[sorted_importances_idx].T,
                                   columns=X.columns[sorted_importances_idx])

        importances.plot.box(vert=False, whis=10, ax=axs[i])
        axs[i].set_title("Permutation Importances (training set) - "+list(result.keys())[i])
        axs[i].axvline(x=0, color="k", linestyle="--")
        axs[i].set_xlabel("Decrease in accuracy score")

    output_dir = Path(f'{outpath}/plots/ML_downscaling/{spatial_res}')
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.subplots_adjust(wspace=0.4)
    plt.savefig(output_dir / "permutation_importance", dpi=350)
    plt.close()

    # plot feature importance ------------------------------------------------------------------------------------------
    predictors_pdp = predictors.copy()
    predictors_pdp.append(("ndvi", "lst"))  # tuple for 2-way pdp between ndvi and lst
    predictors_pdp.append(("coarsecci", "lst"))  # tuple for 2-way pdp between coarse-scale sm and lst

    fig, axs = plt.subplots(1,1, figsize=(4,4))

    pd.Series(
        rf_regr.feature_importances_,
        index=rf_regr.feature_names_in_
    ).sort_values(ascending=True).plot(kind="barh", color="tomato")

    plt.grid(ls=":",color="gray",alpha=.5)
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance", dpi=350)
    plt.close()

    # plot partial dependences -----------------------------------------------------------------------------------------
    fig, axs = plt.subplots(figsize=(14, 10))
    display = PartialDependenceDisplay.from_estimator(rf_regr, X, predictors_pdp,
                                                      line_kw={"color":"tomato"},
                                                      ax=axs,
                                                      n_cols=4,
                                                      percentiles=(0,1))
    plt.tight_layout()
    plt.savefig(output_dir / "partial_dependences", dpi=350)
    plt.close()

    return None
