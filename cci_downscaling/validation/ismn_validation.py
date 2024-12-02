import glob

import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np
import pandas as pd
import xarray as xr
import seaborn as sns
from pathlib import Path

from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error
from ismn.interface import ISMN_Interface


SPAIN_NETWORKS = ["IPE", "REMEDHUS", "SMOSMANIA", "VAS", "XMS-CAT"]
PO_NETWORKS = ["UMSOL", "STEMS", "LABFLUX"]

path_ismn = Path('../../../datasets/ISMN/v20240314/Spain')

# There are 2 ways to find the relevant data for your application:

def read_ismn_by_filters(reader):
    # 1) Simple: Use the available filters described in https://github.com/TUW-GEO/ismn/blob/862f4d8ff2e7e218a8da1b71adadc14b384ca736/src/ismn/components.py#L244
    # eg read only soil moisture in 0-10 cm depth

    sensor_data_all = []

    for network, station, sensor in reader.collection.iter_sensors(
            variable='soil_moisture', depth=(0, 0.1)):
        # use coords to then read the collocated satellite time series
        lon, lat = station.lon, station.lat
        print(network.name, '>>',
              station.name, f"[Lon:{lon}, Lat:{lat}]", '>>',
              sensor.instrument, f"[{sensor.depth[0]}:{sensor.depth[1]}]")

        sensor_data = sensor.data
        # Keep only reliable values
        sensor_data.loc[sensor_data['soil_moisture_flag'] != 'G', 'soil_moisture'] = np.nan
        # store metadata with your results for stratification, some metadata is depth-specific
        sensor_metadata = sensor.metadata.to_pd()

        sensor_data_all.append([lon, lat, sensor_data['soil_moisture']])

    return sensor_data_all


def read_ismn_by_metadata(reader):
    # 2) Advanced: Use the metadata table to find relevant ids and read them
    # e.g read only TheaProbe instrument soil moisture data in 0-10 cm depth
    metadata_table = reader.metadata
    cond1 = (metadata_table['variable'].val == 'soil_moisture')
    cond2 = (metadata_table['instrument'].depth_from >= 0)
    cond3 = (metadata_table['instrument'].depth_from <= 0.1)
    cond4 = np.array(["ThetaProbe" in s for s in metadata_table['instrument'].val])
    subset = metadata_table.loc[(cond1 & cond2 & cond3 & cond4), :]

    for id in subset.index.values:
        sensor_data, sensor_metadata = reader.read_ts(id, return_meta=True)
        sensor_data.loc[sensor_data['soil_moisture_flag'] != 'G', 'soil_moisture'] = np.nan
        lon, lat = sensor_metadata['lon'].val, sensor_metadata['lat'].val

        depth_from = sensor_metadata['instrument']['depth_from']
        depth_to = sensor_metadata['instrument']['depth_to']

        print(sensor_metadata['network'].val, '>>',
              sensor_metadata['station'].val, f"[Lon:{lon}, Lat:{lat}]", '>>',
              sensor_metadata['instrument'].val, f"Depth [{depth_from}:{depth_to}]")

        # Here goes your code that uses the sensor data


def compute_station_metrics(sm_xr, sensor_data_all, metric_name):
    metrics = []

    for sensor_data in sensor_data_all:
        lon, lat, sensor_ts = sensor_data

        sm_ts = sm_xr.sel(lon=lon, lat=lat, method='nearest')
        sm_ts = sm_ts.to_series()
        sm_ts, sensor_ts = sm_ts.align(sensor_ts, join='inner')
        # sensor_ts = sensor_ts.reindex(sm_ts.time.values, method='nearest')

        # align time series to overlapping data
        mask = ~np.isnan(sm_ts) & ~np.isnan(sensor_ts)
        sm_ts, sensor_ts = sm_ts[mask], sensor_ts[mask]

        # compute metrics
        if len(sm_ts) > 1:
            match metric_name:
                case 'pearson_r':
                    metric, _ = pearsonr(sm_ts, sensor_ts)
                case 'rmse':
                    metric = mean_squared_error(sm_ts, sensor_ts, squared=False)
                case _:
                    raise ValueError(f'Unknown metric: {metric_name}')
        else:
            print(f'Empty timeseries at {lon}, {lat}')
            continue

        metrics.append([lon, lat, metric])

        print(f'{lon}, {lat} - {metric_name}: {metric}')

    return pd.DataFrame(metrics, columns=["lon", "lat", metric_name])


def plot_station_metrics_scatter(metrics_df, metric_name, filename, version_dir, spatial_res):
    lons = metrics_df["lon"].values
    lats = metrics_df["lat"].values
    metric = metrics_df[metric_name].values

    fig, ax = plt.subplots(figsize=(10, 6), subplot_kw={'projection': ccrs.PlateCarree()})

    ax.add_feature(cfeature.COASTLINE)
    ax.add_feature(cfeature.BORDERS, linestyle=':')
    ax.add_feature(cfeature.LAND, edgecolor='black')

    sc = ax.scatter(lons, lats, c=metric, cmap='viridis', s=50, edgecolor='k', transform=ccrs.PlateCarree())

    cb = plt.colorbar(sc, ax=ax, orientation='horizontal', fraction=0.05, pad=0.1, label=metric_name)

    gls = ax.gridlines(draw_labels=True)
    gls.top_labels = False
    gls.right_labels = False

    ax.set_title(f'{metric_name} between ISMN station and {spatial_res} SM', fontweight='bold')

    output_dir = Path(f'{version_dir}/plots/ISMN')
    output_dir.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()
    fig.savefig(output_dir / f"{filename}.png", bbox_inches='tight', dpi=750)


def compute_and_plot_metrics():
    spatial_res = 'coarse_res'

    cci_dir = '../../../datasets/ESA_CCI_SM_GAPFILLED'
    cci_path = f'{cci_dir}/esa_cci_sm_gapfilled.nc'

    version_dir = cci_dir if spatial_res == 'coarse_res' else '../../../results/v32_ebro_lst_day'

    data_dir = f'{version_dir}/datasets/{spatial_res}'
    output_dir = Path(f"{version_dir}/metrics/ISMN")
    output_dir.mkdir(parents=True, exist_ok=True)

    network = 'REMEDHUS'

    metric_name = 'pearson_r'
    metric_path = output_dir / f"{network if isinstance(network, str) else 'all'}_{metric_name}_{spatial_res}.csv"

    compute_metric = True  # set to True to compute the metric
    if compute_metric:
        if spatial_res == 'coarse_res':
            sm_xr = xr.open_dataset(cci_path)['sm']
        else:
            filenames = glob.glob(data_dir + "/*.nc")
            cci_sm_downscaled = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby('time')
            sm_xr = cci_sm_downscaled[f'sm_{spatial_res}']

        reader = ISMN_Interface(path_ismn, network=network)
        sensor_data_all = read_ismn_by_filters(reader)

        metrics_df = compute_station_metrics(sm_xr, sensor_data_all, metric_name)

        metrics_df.to_csv(metric_path, index=False)

    metrics_df = pd.read_csv(metric_path)

    plot_station_metrics_scatter(metrics_df, metric_name, metric_path.stem, version_dir, spatial_res)


def plot_station_metrics_distribution(file_paths, dataset_names, metric_name, filepath):
    # Load the CSVs and rename cols
    df_list = [
        pd.read_csv(file)[["lon", "lat", metric_name]].rename(columns={metric_name: name})
        for file, name in zip(file_paths, dataset_names)
    ]

    # Merge the dataframes
    merged_df = df_list[0]
    for df in df_list[1:]:
        merged_df = pd.merge(merged_df, df, on=["lon", "lat"], how="inner")

    # Melt the data for easier plotting
    melted_df = pd.melt(
        merged_df,
        id_vars=["lon", "lat"],
        value_vars=dataset_names,
        var_name="Dataset",
        value_name=metric_name
    )

    # Create the violin plot
    # replace inner_kws=dict(box_width=10, whis_width=3) with inner='point' to plot every observation
    plt.figure(figsize=(10, 6))
    sns.violinplot(data=melted_df, x="Dataset", y=metric_name, inner_kws=dict(box_width=10, whis_width=3))
    plt.title(f"Comparison of {metric_name} with stations Across Datasets")
    plt.xlabel("Datasets")
    plt.ylabel(metric_name)

    plt.tight_layout()
    plt.savefig(filepath, bbox_inches='tight', dpi=750)


def plot_multiple_ds_metrics():
    spatial_res = 'high_res'
    network = 'REMEDHUS'
    metric_name = 'pearson_r'

    versions = ['v25_ebro_only_lst_day', 'v32_ebro_lst_day', 'v33_ebro_gapfilled_lst_day']
    metric_paths = [f'../../../results/{v}/metrics/ISMN/{network}_{metric_name}_{spatial_res}.csv' for v in versions]

    cci_dir = '../../../datasets/ESA_CCI_SM_GAPFILLED'
    cci_metric_path = f'{cci_dir}/metrics/ISMN/{network}_{metric_name}_coarse_res.csv'

    metric_paths.append(cci_metric_path)
    ds_names = versions + ['cci']

    output_dir = Path(f'../../../validation/plots/ISMN')
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{metric_name}_{network}_cci,{','.join([v.split('_')[0] for v in versions])}_{spatial_res}"
    filepath = output_dir / filename

    plot_station_metrics_distribution(metric_paths, ds_names, metric_name, filepath)



if __name__ == '__main__':
    sns.set_theme()

    plot_multiple_ds_metrics()