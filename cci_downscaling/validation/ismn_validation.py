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
from ismn.interface import ISMN_Interface

from cci_downscaling.preprocess.preprocess import spatial_masking, temporal_masking
from cci_downscaling.validation.metrics import bias, aad, ubrmsd


SPAIN_NETWORKS = ["IPE", "REMEDHUS", "VAS", "XMS-CAT"]
FRANCE_NETWORKS = ["SMOSMANIA", "COSMOS", "FR_Aqui"]
ITALY_NETWORKS = ["UMSOL", "STEMS", "LABFLUX", "UMBRIA", "HYDROL-NET_PERUGIA"]

# There are 2 ways to find the relevant data for your application:

def read_ismn_by_filters(reader, location=None):
    # 1) Simple: Use the available filters described in https://github.com/TUW-GEO/ismn/blob/862f4d8ff2e7e218a8da1b71adadc14b384ca736/src/ismn/components.py#L244
    # eg read only soil moisture in 0-10 cm depth

    sensor_data_all = []

    for network, station, sensor in reader.collection.iter_sensors(
            variable='soil_moisture', depth=(0, 0.1)):
        # use coords to then read the collocated satellite time series
        lon, lat = station.lon, station.lat

        if location is None or location == (lon, lat):
            print(network.name, '>>',
                  station.name, f"[Lon:{lon}, Lat:{lat}]", '>>',
                  sensor.instrument, f"[{sensor.depth[0]}:{sensor.depth[1]}]")

            sensor_data = sensor.data
            # Keep only reliable values
            sensor_data.loc[sensor_data['soil_moisture_flag'] != 'G', 'soil_moisture'] = np.nan
            # store metadata with your results for stratification, some metadata is depth-specific
            sensor_metadata = sensor.metadata.to_pd()

            sensor_id = f'{station.name}_{sensor.name}'
            sensor_data_all.append([lon, lat, sensor_data['soil_moisture'], sensor_id])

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


def get_median_metric_station_ts(version_dir, spatial_res, ismn_path):
    region = Path(version_dir).stem.split('_')[1]
    network = 'Spain' if region == 'ebro' else 'Italy'

    metric_name = 'pearson_r'
    metric_path = f'{version_dir}/metrics/ISMN/{network}_{metric_name}_{spatial_res}.csv'
    metrics = pd.read_csv(metric_path)
    median = np.median(metrics[metric_name])
    median_station = metrics.loc[metrics[metric_name] == median].squeeze()
    lon, lat = median_station.lon, median_station.lat

    reader = ISMN_Interface(ismn_path / network, network=SPAIN_NETWORKS if region == 'ebro' else ITALY_NETWORKS)
    sensor_data_all = read_ismn_by_filters(reader, (lon, lat))

    return [sensor for sensor in sensor_data_all if sensor[-1] == median_station.sensor_id][0]


def get_nearest_station_ts(lon, lat, ismn_path):
    network = "Spain"

    reader = ISMN_Interface(ismn_path / network, network=SPAIN_NETWORKS)
    sensor_data_all = read_ismn_by_filters(reader, (lon, lat))

    return sensor_data_all[0]


def compute_station_metrics(sm_xr, sensor_data_all, metric_name):
    metrics = []

    for sensor_data in sensor_data_all:
        lon, lat, sensor_ts, sensor_id = sensor_data

        sm_ts = sm_xr.sel(lon=lon, lat=lat, method='nearest')
        sm_ts = sm_ts.to_series()

        # resample sensor_ts to daily
        sensor_ts = sensor_ts.resample('D').mean()

        # align time series to overlapping data
        sm_ts, sensor_ts = sm_ts.align(sensor_ts, join='inner')

        # remove nan values
        mask = ~np.isnan(sm_ts) & ~np.isnan(sensor_ts)
        sm_ts, sensor_ts = sm_ts[mask], sensor_ts[mask]

        # compute metrics
        if len(sm_ts) > 1:
            match metric_name:
                case 'pearson_r':
                    metric, p_value = pearsonr(sm_ts, sensor_ts)
                    # check significance
                    if p_value > 0.05:
                        print(f'>>> Non-significant correlation at ({lon}, {lat}) [{sensor_id}]')
                        continue
                case 'bias':
                    metric = bias(sensor_ts, sm_ts)
                case 'aad':
                    metric = aad(sensor_ts, sm_ts)
                case 'ubrmsd':
                    metric = ubrmsd(sensor_ts, sm_ts)
                case _:
                    raise ValueError(f'Unknown metric: {metric_name}')
        else:
            print(f'>>> Empty timeseries at ({lon}, {lat}) [{sensor_id}]')
            continue

        metrics.append([lon, lat, metric, sensor_id])

        print(f'({lon}, {lat}) - {metric_name}: {metric} [{sensor_id}]')

    return pd.DataFrame(metrics, columns=['lon', 'lat', metric_name, 'sensor_id'])


def plot_station_metrics_scatter(metrics_df, metric_name, filename, version_dir, spatial_res):
    lons = metrics_df["lon"].values
    lats = metrics_df["lat"].values
    metric = metrics_df[metric_name].values

    fig, ax = plt.subplots(figsize=(10, 6), subplot_kw={'projection': ccrs.PlateCarree()})

    ax.add_feature(cfeature.COASTLINE)
    ax.add_feature(cfeature.BORDERS, linestyle=':')
    ax.add_feature(cfeature.LAND, edgecolor='black')

    vmin, vmax = (0, 1) if metric_name == 'pearson_r' else (None, None)

    sc = ax.scatter(lons, lats, c=metric, cmap='viridis', vmin=vmin, vmax=vmax, s=50, edgecolor='k', transform=ccrs.PlateCarree())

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
    spatial_res = 'coarse_res'  # use coarse_res for CCI or medium_res/high_res for downscaled versions
    spatial_res_name = spatial_res + ''    # + '_no_rescaling'

    network = SPAIN_NETWORKS + FRANCE_NETWORKS + ITALY_NETWORKS
    network_label = f"{network if isinstance(network, str) else 'Ebro_east'}"  # define label for multiple networks

    metric_name = 'pearson_r'

    compute_metric = True  # set to True to compute the metric

    path_ismn = Path('../../../datasets/ISMN/v20240314/Spain')
    reader = ISMN_Interface(path_ismn, network=network) if compute_metric else None
    sensor_data_all = read_ismn_by_filters(reader) if compute_metric else None

    cci_dir = '../../../datasets/ESA_CCI_SM_GAPFILLED'
    cci_path = f'{cci_dir}/esa_cci_sm_gapfilled.nc'

    versions = ['v47_ebro_east_test']

    for version in ['CCI'] if spatial_res == 'coarse_res' else versions:
        print('\n' + f' VERSION: {version} '.center(50, '*'))

        version_dir = cci_dir if spatial_res == 'coarse_res' else f'../../../results/{version}'

        data_dir = f'{version_dir}/datasets/{spatial_res_name}'
        output_dir = Path(f"{version_dir}/metrics/ISMN")
        output_dir.mkdir(parents=True, exist_ok=True)

        metric_path = output_dir / f"{network_label}_{metric_name}_{spatial_res_name}.csv"

        if compute_metric:
            if spatial_res == 'coarse_res':
                sm_xr = xr.open_dataset(cci_path)['sm']
                filenames_medium = glob.glob(f'../../../results/{versions[0]}/datasets/medium_res/*.nc')
                cci_sm_downscaled = xr.open_mfdataset(filenames_medium, concat_dim="time", combine="nested").sortby('time')
                sm_xr = spatial_masking(sm_xr, cci_sm_downscaled)
                sm_xr = temporal_masking(sm_xr, cci_sm_downscaled)
            else:
                filenames = glob.glob(data_dir + "/*.nc")
                cci_sm_downscaled = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby('time')
                sm_xr = cci_sm_downscaled[f'sm_{spatial_res}'].compute()

            metrics_df = compute_station_metrics(sm_xr, sensor_data_all, metric_name)

            metrics_df.to_csv(metric_path, index=False)

        metrics_df = pd.read_csv(metric_path, index_col='sensor_id')
        plot_station_metrics_scatter(metrics_df, metric_name, metric_path.stem, version_dir, spatial_res)


def compute_and_plot_metrics_HR():
    network = SPAIN_NETWORKS + FRANCE_NETWORKS + ITALY_NETWORKS
    network_label = 'Ebro_east'  # define label for multiple networks

    metric_name = 'pearson_r'

    path_ismn = Path('../../../datasets/ISMN/v20240314/Spain')
    reader = ISMN_Interface(path_ismn, network=network)
    sensor_data_all = read_ismn_by_filters(reader)

    version_dir = f'../../../results/v47_ebro_east_test'
    spatial_res = 'high_res'

    output_dir = Path(f"{version_dir}/metrics/ISMN")
    output_dir.mkdir(parents=True, exist_ok=True)

    metric_path = output_dir / f"{network_label}_{metric_name}_{spatial_res}.csv"

    filenames = glob.glob(f'{version_dir}/datasets/{spatial_res}/*.nc')
    cci_sm_downscaled = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby('time')
    sm_xr = cci_sm_downscaled[f'sm_{spatial_res}'].compute()

    metrics_df = compute_station_metrics(sm_xr, sensor_data_all, metric_name)
    metrics_df.to_csv(metric_path, index=False)

    metrics_df = pd.read_csv(metric_path, index_col='sensor_id')
    plot_station_metrics_scatter(metrics_df, metric_name, metric_path.stem, version_dir, spatial_res)

    compute_CCI_metrics = True
    if compute_CCI_metrics:
        cci_path = f'../../../datasets/ESA_CCI_SM_GAPFILLED/esa_cci_sm_gapfilled.nc'
        metric_path = output_dir / f"{network_label}_{metric_name}_CCI.csv"

        cci_xr = xr.open_dataset(cci_path)['sm']

        # mask to HR reference dataset
        cci_xr = spatial_masking(cci_xr, cci_sm_downscaled)
        cci_xr = temporal_masking(cci_xr, cci_sm_downscaled)

        metrics_df = compute_station_metrics(cci_xr, sensor_data_all, metric_name)
        metrics_df.to_csv(metric_path, index=False)

        metrics_df = pd.read_csv(metric_path, index_col='sensor_id')
        plot_station_metrics_scatter(metrics_df, metric_name, metric_path.stem, version_dir, 'CCI')


def plot_station_metrics_distribution(file_paths, dataset_names, metric_name, metric_title, filepath):
    # Load the CSVs and rename cols
    df_list = [
        pd.read_csv(file, index_col='sensor_id').rename(columns={metric_name: name})
        for file, name in zip(file_paths, dataset_names)
    ]

    # Merge the dataframes
    merged_df = pd.concat(df_list, axis=1, join='inner')
    merged_df = merged_df.loc[:, ~merged_df.columns.duplicated()]

    # Melt the data for easier plotting
    melted_df = pd.melt(
        merged_df,
        id_vars=["lon", "lat"],
        value_vars=dataset_names,
        var_name="Dataset",
        value_name=metric_name
    )

    # Calculate statistics (median) for annotations
    stats = melted_df.groupby("Dataset")[metric_name].median().reset_index()
    stats = stats.sort_values(metric_name)  # Sort by median values

    # Reorder the 'Dataset' category in melted_df
    melted_df["Dataset"] = pd.Categorical(
        melted_df["Dataset"],
        categories=stats["Dataset"],
        ordered=True
    )

    # Create the violin plot
    # replace inner_kws=dict(box_width=10, whis_width=3) with inner='point' to plot every observation
    plt.figure(figsize=(10, 6))
    ax = sns.violinplot(data=melted_df, x="Dataset", y=metric_name, inner_kws=dict(box_width=10, whis_width=3))

    n_digits = 2 if metric_name == 'pearson_r' else 4

    # Annotate the plot with median values
    for i, dataset in enumerate(stats["Dataset"]):
        median = stats.loc[stats["Dataset"] == dataset, metric_name].values[0]
        # Position the annotation
        ax.text(
            x=i + 0.1,
            y=median,
            s=f"{median:.{n_digits}f}",
            ha="left",
            va="center",
            fontsize=12,
            color="white"
        )

    total_observations = len(merged_df)
    plt.title(f"{metric_title} for {total_observations} Stations across Datasets")
    plt.xlabel("")
    plt.ylabel(metric_title + (' [-]' if metric_name == 'pearson_r' else ' [$m^3m^{-3}$]'))

    plt.tight_layout()
    plt.savefig(filepath, bbox_inches='tight', dpi=750)


def plot_multiple_ds_metrics():
    spatial_res = 'high_res'
    network = 'SPAIN'   # either network name or network_label defined in compute_and_plot_metrics()
    metric_title = 'ubRMSD'
    metric_name = metric_title.lower()

    versions = ['v35_ebro_NDVI', 'v33_ebro_gapfilled_LST+NDVI', 'v36_ebro_gapfilled_LST']
    metric_paths = [f'../../../results/{v}/metrics/ISMN/{network}_{metric_name}_{spatial_res}.csv' for v in versions]

    cci_dir = '../../../datasets/ESA_CCI_SM_GAPFILLED'
    cci_metric_path = f'{cci_dir}/metrics/ISMN/{network}_{metric_name}_coarse_res_t_masked.csv'

    metric_paths.append(cci_metric_path)
    ds_names = ['HR_' + v.split('_')[-1] for v in versions] + ['ESA_CCI_SM']

    output_dir = Path(f'../../../validation/plots/ISMN')
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{metric_name}_{network}_cci,{','.join([v.split('_')[0] for v in versions])}_{spatial_res}"
    filepath = output_dir / filename

    plot_station_metrics_distribution(metric_paths, ds_names, metric_name, metric_title, filepath)


def plot_multiple_resolution_metrics():
    resolutions = ['coarse_res', 'medium_res', 'medium_res_no_rescaling', 'high_res', 'high_res_no_rescaling']
    network = 'Ebro_east'
    metric_title = 'Pearson_R'
    metric_name = metric_title.lower()

    version = 'v47_ebro_east_test'
    version_dir = f'../../../results/{version}'
    metric_paths = [f'{version_dir}/metrics/ISMN/{network}_{metric_name}_{res}.csv' for res in resolutions]

    output_dir = Path(f'{version_dir}/plots/ISMN')
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{metric_name}_{network}_multiple_resolution"
    filepath = output_dir / filename

    plot_station_metrics_distribution(metric_paths, resolutions, metric_name, metric_title, filepath)



if __name__ == '__main__':
    sns.set_theme(font_scale=1.2)

    plot_multiple_resolution_metrics()