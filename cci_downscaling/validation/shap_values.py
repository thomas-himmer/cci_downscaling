from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import shap

from cci_downscaling.ML_downscaling_esaccism import read_training_data


def plot_summary(model, X, output_dir):
    shap_values_path = output_dir / 'shap_values.csv'

    if shap_values_path.is_file():
        shap_values = np.loadtxt(shap_values_path, delimiter=',')
    else:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
        np.savetxt(shap_values_path, shap_values, delimiter=',')

    shap.summary_plot(shap_values, X, show=False)
    plt.savefig(output_dir / 'summary_plot.png')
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
    all_data = read_training_data(spatial_res, outpath)

    # when dealing with the medium-to-high resolution (0.05° to 0.01°) downscaling, select only 33% of the data because of computational time
    if spatial_res == "high_res":
        all_data = all_data.sample(frac=.33)

    return all_data[predictors]

def main():
    predictors = ["ndvi", "lst", "elevation", "clay", "sand", "oc", "cropland", "forest", "herbaceous", "coarsecci"]
    outpath = Path('../../../results/v33_ebro_gapfilled_LST+NDVI')
    spatial_res = 'medium_res'

    X = read_train_data(spatial_res, outpath, predictors)
    rf_regr = joblib.load(outpath / 'downscaling_models' / spatial_res / 'RFregressor.sav')

    output_dir = Path(f'{outpath}/plots/ML_downscaling/shapley/{spatial_res}')
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_summary(rf_regr, X, output_dir)

if __name__ == '__main__':
    main()