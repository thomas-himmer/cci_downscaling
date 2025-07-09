import glob

import xarray as xr
import pandas as pd


def extract_timeseries():
    version_dir = f'../../../results/Mediterranean_v1'
    spatial_res = 'high_res'
    data_var = f'sm_{spatial_res}'
    data_dir = f'{version_dir}/datasets/{spatial_res}'
    dataset_name = 'CCI1km'
    out_dir = f'../../../datasets/ISMN/QA4SM/{dataset_name}'

    filenames = glob.glob(data_dir + "/*.nc")
    data = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby("time")
    data = data.compute()

    ismn_list = pd.read_csv('../../../datasets/ISMN/QA4SM/ismn_list.csv')

    # filter ismn_list to the spatial extent of the dataset
    ismn_list = ismn_list[
        (ismn_list['Longitude [deg]'] >= min(data.lon.values)) &
        (ismn_list['Longitude [deg]'] <= max(data.lon.values)) &
        (ismn_list['Latitude [deg]'] >= min(data.lat.values)) &
        (ismn_list['Latitude [deg]'] <= max(data.lat.values))
    ]

    #ismn_list = ismn_list[ismn_list['Depth to [cm]'] <= 0.1]    # filter depth?

    # Get unique coordinate pairs
    lon_lat_list = list(set(zip(ismn_list['Longitude [deg]'], ismn_list['Latitude [deg]'])))

    # Loop through each coordinate and extract timeseries
    for idx, (lon, lat) in enumerate(lon_lat_list, start=1):
        # Extract the nearest point in the xarray dataset
        point_data = data.sel(lat=lat, lon=lon, method='nearest')

        # Convert to pandas DataFrame
        df = point_data.to_dataframe().reset_index()

        # Drop rows with NaN in the selected variable
        df = df[['time', data_var]].dropna()

        # Skip empty DataFrames
        if df.empty:
            continue

        # Construct the filename
        gpi = f"{idx:03d}"  # 3-digit zero-padded ID
        filename = f"{dataset_name}_gpi={gpi}_lat={lat}_lon={lon}.csv"

        # Save to CSV
        df.to_csv(f'{out_dir}/{filename}', index=False)


def main():
    extract_timeseries()


if __name__ == '__main__':
    main()