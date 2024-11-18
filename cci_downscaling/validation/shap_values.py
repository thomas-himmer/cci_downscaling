from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import shap

from cci_downscaling.ML_downscaling_esaccism import read_training_data


predictors = ["ndvi", "lst", "elevation", "clay", "sand", "oc", "cropland", "forest", "herbaceous", "coarsecci"]


def plot_shapley(model, X, output_dir):
    explainer = shap.Explainer(model)
    shap_values = explainer(X)

    # visualize the first prediction's explanation
    shap.plots.waterfall(shap_values[0], show=False)
    plt.savefig(output_dir / 'waterfall_plot.png')
    plt.close()

    shap_values = shap.TreeExplainer(model).shap_values(X)
    shap.summary_plot(shap_values, X, show=False)
    plt.savefig(output_dir / 'summary_plot.png')
    plt.close()


def read_train_data(spatial_res, outpath):
    all_data = read_training_data(spatial_res, outpath)

    # when dealing with the medium-to-high resolution (0.05° to 0.01°) downscaling, select only 33% of the data because of computational time
    if spatial_res == "high_res":
        all_data = all_data.sample(frac=.33)

    return all_data[predictors]

def main():
    outpath = Path('../../../results/v30_po_lst_day_static_estimators_v2')
    spatial_res = 'high_res'

    X = read_train_data(spatial_res, outpath)
    rf_regr = joblib.load(outpath / 'downscaling_models' / spatial_res / 'RFregressor.sav')

    output_dir = Path(f'{outpath}/plots/ML_downscaling/shapley/{spatial_res}')
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_shapley(rf_regr, X, output_dir)

if __name__ == '__main__':
    main()