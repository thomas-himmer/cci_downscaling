import traceback

import pandas as pd
import numpy as np
from skopt import BayesSearchCV
from skopt.space import Categorical, Integer
import itertools
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from pathlib import Path
from cci_downscaling.utils import get_time, print_time
from cci_downscaling.downscaling_esaccism import predictors


target = ["sm"]


def extract_training_data(ndvi_resampled_xr, lst_resampled_xr, dem_resampled_xr, soil_resampled_xr, lc_resampled_xr, sm_xr, sm_coarse_xr, spatial_res, outpath=False):
    tmin = sm_xr.time.min().values
    tmax = sm_xr.time.max().values

    if spatial_res == "medium_res":
        # select every 3-rd grid cell, and then randomly select one year, to use as training data
        lat_values = sm_xr.lat.values[::3]
        lon_values = sm_xr.lon.values[::3]
    else:
        # select every 6-th grid cell, and then randomly select one year, to use as training data - to reduce computational time
        lat_values = sm_xr.lat.values[::6]
        lon_values = sm_xr.lon.values[::6]

    lon_lat_values = list(itertools.product(lon_values, lat_values))
    year_min = pd.DatetimeIndex([tmin]).year[0]
    year_max = pd.DatetimeIndex([tmax]).year[0]
    years = np.resize(list(range(year_min,year_max + 1)), len(lon_lat_values))
    np.random.shuffle(years)
    all_data = pd.DataFrame(columns=target+predictors+["lat","lon","year"])

    print(f"extracting training data for {len(lon_lat_values)} pixels.")
    for i in range(len(lon_lat_values)):
        tmp_cell = lon_lat_values[i]
        tmp_year = years[i]

        tmp_year_dates = sm_xr.sel(time=(sm_xr.time.dt.year==tmp_year))
        tmp_year_min = tmp_year_dates.time[0].values
        tmp_year_max = tmp_year_dates.time[-1].values
        training_period = slice(pd.to_datetime(tmp_year_min).strftime("%Y-%m-%d"), pd.to_datetime(tmp_year_max).strftime("%Y-%m-%d"))

        tmp_clc = lc_resampled_xr.sel(lon=tmp_cell[0], lat=tmp_cell[1])

        # skip pixels with high % of water/urban/ice
        if (tmp_clc["urban"].values > 0.5) | (tmp_clc["water"].values > 0.5) | (tmp_clc["ice"].values > 0.5):
            continue
        else:
            tmp_dem = dem_resampled_xr.sel(lon=tmp_cell[0], lat=tmp_cell[1])
            tmp_soil = soil_resampled_xr.sel(lon=tmp_cell[0], lat=tmp_cell[1])

            tmp_sm_target = sm_xr.sel(lon=tmp_cell[0], lat=tmp_cell[1], time=training_period)
            tmp_sm_coarse_predictor = sm_coarse_xr.sel(lon=tmp_cell[0], lat=tmp_cell[1], method="nearest").sel(time=training_period)

            tmp_df = pd.DataFrame({"sm": tmp_sm_target.to_series(),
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
                                   "coarse_cci": tmp_sm_coarse_predictor.to_series(),
                                   "lat": tmp_cell[1],
                                   "lon": tmp_cell[0],
                                   "year": tmp_year
                                   }, index=pd.date_range(tmp_sm_target.time.min().to_pandas(),
                                                          tmp_sm_target.time.max().to_pandas(), freq="D"))

            if 'lst' in predictors:
                tmp_lst = lst_resampled_xr.sel(lon=tmp_cell[0], lat=tmp_cell[1], time=training_period)
                tmp_lst = tmp_lst.chunk(chunks=len(tmp_lst))
                tmp_lst = tmp_lst.compute()
                tmp_lst_daily = tmp_lst.to_series()
                tmp_df.insert(1, 'lst', tmp_lst_daily)

            if 'ndvi' in predictors:
                tmp_ndvi = ndvi_resampled_xr.sel(lon=tmp_cell[0], lat=tmp_cell[1], time=training_period)
                tmp_ndvi = tmp_ndvi.chunk(chunks=len(tmp_ndvi))
                tmp_ndvi = tmp_ndvi.compute()
                tmp_ndvi_daily = tmp_ndvi.to_series()
                tmp_df.insert(1, 'ndvi', tmp_ndvi_daily)

            tmp_df = tmp_df.dropna(axis=0)
            all_data = pd.concat([all_data, tmp_df])

    all_data = all_data.dropna()

    output_dir = Path(f'{outpath}/csv/{spatial_res}')
    output_dir.mkdir(parents=True, exist_ok=True)

    all_data.to_csv(output_dir / "training_data.csv")

    # plot distribution of predictors and target

    output_dir = Path(f'{outpath}/plots/ML_downscaling/{spatial_res}')
    output_dir.mkdir(parents=True, exist_ok=True)
    dist_training_set_dir = output_dir / 'distribution_training_set'
    dist_training_set_dir.mkdir(parents=True, exist_ok=True)

    for var in all_data.columns:
        try:
            plt.figure(figsize=(4,3))
            sns.histplot(
                pd.Series(all_data[var]), kde=True,
                color='darkblue', line_kws={'linewidth': 2},
                stat="density", kde_kws=dict(cut=3),
                alpha=.3, edgecolor=(1, 1, 1, .3)
            )
            #plt.title(var)
            plt.tight_layout()
            plt.savefig(dist_training_set_dir / f"distribution_{var}.png", dpi=350)
            plt.close()
        except Exception as ex:
            print(ex)
            print(traceback.format_exc())

    import cartopy.crs as ccrs

    fig, axs = plt.subplots(1, 1, figsize=(10, 5), subplot_kw={'projection': ccrs.PlateCarree()})

    sc_size = 3 if spatial_res == "medium_res" else 2
    sc = plt.scatter(all_data["lon"], all_data["lat"],  s=sc_size, c=all_data["year"], marker="o")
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


def train_downscaling_models(spatial_res, outpath, sample_training_data=False):

    all_data = read_training_data(spatial_res, outpath)

    # when dealing with the medium-to-high resolution (0.05° to 0.01°) downscaling, select only 33% of the data because of computational time
    if sample_training_data:
        print("sampling 33% of training data.")
        all_data = all_data.sample(frac=.33)

        output_dir = Path(f'{outpath}/csv/{spatial_res}')
        all_data.to_csv(output_dir / "training_data_sampled.csv")   # save sampled training data for SHAP values

    X = all_data[predictors]
    Y = all_data[target]
    Y_r = np.ravel(Y)

    n_est_fixed = 300  # static value of n_estimators to use for tuning as well as training

    output_dir = Path(f'{outpath}/downscaling_models/{spatial_res}')
    best_params_file = output_dir / 'RF_best_params.sav'
    if not best_params_file.is_file():
        # hyperparameter tuning
        print("tuning hyperparameters.")

        # Create spatial groups for GroupKFold
        num_groups = 5
        X['spatial_group'] = pd.cut(all_data['lon'], bins=num_groups, labels=False) + \
                             pd.cut(all_data['lat'], bins=num_groups, labels=False) * num_groups
        groups = X['spatial_group'].values
        X.drop(columns=['spatial_group'], inplace=True)

        # define parameter grid
        param_grid_rf = {
            'max_depth': Integer(10, 100),
            'min_samples_leaf': Integer(1, 50),
            'max_features': Categorical(["sqrt", "log2"]),
            'criterion': Categorical(['absolute_error', 'squared_error']),
        }

        # set up parameter search
        hp_opt_rf = BayesSearchCV(
            estimator=RandomForestRegressor(n_estimators=n_est_fixed, n_jobs=3, random_state=42),
            search_spaces=param_grid_rf,
            n_iter=50,
            scoring="r2",
            cv=GroupKFold(n_splits=num_groups),
            random_state=42,
            n_jobs=15,
            verbose=1,
        )

        # start parameter search
        t_opt = get_time()
        hp_opt_rf.fit(X, Y_r, groups=groups)
        print_time(t_opt, 'BayesSearchCV.fit', outpath)

        output_dir.mkdir(parents=True, exist_ok=True)

        pd.DataFrame(hp_opt_rf.best_params_, index=[0]).to_csv(output_dir / "RF_best_params.csv")
        joblib.dump(hp_opt_rf.best_params_, output_dir / "RF_best_params.sav")

    # read the best hyperparameters and create RF model
    params = joblib.load(best_params_file)
    rf_regr = RandomForestRegressor(n_estimators=n_est_fixed,
                                    max_depth=params["max_depth"],
                                    min_samples_leaf=params["min_samples_leaf"],
                                    max_features=params["max_features"],
                                    criterion=params["criterion"],
                                    n_jobs=15,
                                    random_state=42)

    # train the RF model using all available data
    print("training RF regressor.")
    t_train = get_time()
    rf_regr.fit(X, Y)
    print_time(t_train, 'RandomForestRegressor.fit', outpath)

    # save the trained model
    pd.DataFrame(rf_regr.get_params(), index=[0]).to_csv(output_dir / "RF_used_params.csv")
    joblib.dump(rf_regr, outpath / 'downscaling_models' / spatial_res / 'RFregressor.sav')

    rf_regr = joblib.load(outpath / 'downscaling_models' / spatial_res / 'RFregressor.sav')

    # plot Permutation Importance using the entire training dataset
    # from https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance.html)
    scores = ["r2", "neg_root_mean_squared_error"]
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

    fig, axs = plt.subplots(1,1, figsize=(4,4))

    # plot feature importance
    pd.Series(
        rf_regr.feature_importances_,
        index=rf_regr.feature_names_in_
    ).sort_values(ascending=True).plot(kind="barh", color="tomato")

    plt.grid(ls=":",color="gray",alpha=.5)
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance", dpi=350)
    plt.close()

    # plot partial dependences
    fig, axs = plt.subplots(figsize=(14, 10))
    display = PartialDependenceDisplay.from_estimator(rf_regr, X, predictors,
                                                      line_kw={"color":"tomato"},
                                                      ax=axs,
                                                      n_cols=5,
                                                      percentiles=(0,1))
    plt.tight_layout()
    plt.savefig(output_dir / "partial_dependences", dpi=350)
    plt.close()
