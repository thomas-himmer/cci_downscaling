from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


def plot_summary(model, X, output_dir):
    shap_values_path = output_dir / 'shap_values.csv'

    if shap_values_path.is_file():
        shap_values = np.loadtxt(shap_values_path, delimiter=',')
    else:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
        np.savetxt(shap_values_path, shap_values, delimiter=',')

    X = X.iloc[:, :-1]  # remove 'coarse_cci' column
    shap.summary_plot(shap_values[:, :-1], X, show=False)
    plt.savefig(output_dir / 'summary_plot_no_coarse_cci.png')
    plt.close()


def plot_waterfall(model, X, output_dir):
    explainer = shap.Explainer(model)
    shap_values = explainer(X)

    i = 0
    # visualize the ith prediction's explanation
    shap.plots.waterfall(shap_values[i], show=False)
    plt.savefig(output_dir / f'waterfall_plot_i{i}.png')
    plt.close()


def read_train_data(spatial_res, outpath, predictors):
    data_path = outpath / 'csv' / spatial_res
    if (data_path / 'training_data_sampled.csv').is_file():
        all_data = pd.read_csv(data_path / 'training_data_sampled.csv')
    else:
        all_data = pd.read_csv(data_path / 'training_data.csv')

    return all_data[predictors]


def main():
    predictors = ["ndvi", "lst", "elevation", "clay", "sand", "oc", "cropland", "forest", "herbaceous", "coarse_cci"]
    outpath = Path('../../../results/Spain_south_irr_v1')
    spatial_res = 'medium_res'

    X = read_train_data(spatial_res, outpath, predictors)
    rf_regr = joblib.load(outpath / 'downscaling_models' / spatial_res / 'RFregressor.sav')

    output_dir = Path(f'{outpath}/plots/ML_downscaling/shapley/{spatial_res}')
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_summary(rf_regr, X, output_dir)

if __name__ == '__main__':
    main()