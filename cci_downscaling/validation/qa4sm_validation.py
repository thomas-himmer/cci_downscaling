import glob
from pathlib import Path

import xarray as xr
import pandas as pd

from pynetcf.time_series import GriddedNcOrthoMultiTs
from pygeogrids.netcdf import load_grid
import os

path = r"M:\Projects\4DHydro\07_data\002_processed-datasets\02_processed_timeseries\SMAP_1km_SM\SMAP1km_downscaled_V1\02_processed\time_series"
grid = load_grid(os.path.join(path, "grid.nc"))
reader = GriddedNcOrthoMultiTs(path, grid=grid)


def extract_timeseries(ismn_list, data, data_var, dataset_name, cci, out_dir):
    # Get unique coordinate pairs
    lon_lat_list = list(set(zip(ismn_list['Longitude [deg]'], ismn_list['Latitude [deg]'])))

    # Loop through each coordinate and extract timeseries
    for idx, (lon, lat) in enumerate(lon_lat_list, start=1):
        if cci:
            # Extract the nearest point in the xarray dataset
            point_data = data.sel(lat=lat, lon=lon, method='nearest')
            # Convert to pandas DataFrame
            df = point_data.to_dataframe()
        else:
            df = reader.read(lon, lat)

        df = df.reset_index(names='time')

        # Drop rows with NaN in the selected variable
        df = df[['time', data_var]].dropna()

        # Skip empty DataFrames
        if df.empty:
            continue

        # Construct the filename
        gpi = f"{idx:03d}"  # 3-digit zero-padded ID
        filename = f"{dataset_name}_gpi={gpi}_lat={lat}_lon={lon}.csv"

        # Save to CSV
        df.to_csv(out_dir / filename, index=False)


def main():
    ismn_list = pd.read_csv('../../../datasets/ISMN/QA4SM/ismn_list.csv')

    cci = True  # CCI or SMAP
    dataset_name = 'CCI_1km_C2H'
    out_dir = Path(f'../../../datasets/ISMN/QA4SM/{dataset_name}')
    out_dir.mkdir(parents=True, exist_ok=True)

    if cci:
        version_dir = f'../../../results/Mediterranean_v1_C2H'
        spatial_res = 'high_res'
        data_var = f'sm_{spatial_res}'
        data_dir = f'{version_dir}/datasets/{spatial_res}'

        filenames = glob.glob(data_dir + "/*.nc")
        data = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby("time")
        data = data.compute()

        # filter ismn_list to the spatial extent of the dataset
        ismn_list = ismn_list[
            (ismn_list['Longitude [deg]'] >= min(data.lon.values)) &
            (ismn_list['Longitude [deg]'] <= max(data.lon.values)) &
            (ismn_list['Latitude [deg]'] >= min(data.lat.values)) &
            (ismn_list['Latitude [deg]'] <= max(data.lat.values))
            ]
    else:
        data_var = 'ssm_d'
        data = None

        # filter ismn_list to bbox
        ismn_list = ismn_list[
            (ismn_list['Longitude [deg]'] >= -10) &
            (ismn_list['Longitude [deg]'] <= 20) &
            (ismn_list['Latitude [deg]'] >= 36) &
            (ismn_list['Latitude [deg]'] <= 46)
            ]

    extract_timeseries(ismn_list, data, data_var, dataset_name, cci, out_dir)


if __name__ == '__main__':
    main()