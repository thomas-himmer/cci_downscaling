import glob
from pathlib import Path

import xarray as xr

from cci_downscaling.preprocess import preprocess


bbox = {
            'region': 'Mediterranean',
            'min_lon': -10,
            'max_lon': 20,
            'min_lat': 36,
            'max_lat': 46
        }


def process_cgls():
    data_dir = r"M:\Projects\4DHydro\07_data\002_processed-datasets\03_extracted_stacks\CGLS\SSM1km\images"
    out_dir = Path(r"C:\Users\thimmer\Documents\cci_downscaling\downscaling_europe\datasets\HR_ref_SM\CGLS_SSM1km")
    out_dir.mkdir(parents=True, exist_ok=True)

    files = glob.glob(f"{data_dir}/*.nc")

    for file in files:
        ds = xr.open_dataset(file)

        ds = preprocess.spatial_masking_to_bbox(ds, bbox)
        ds = ds.astype('float32')

        filename = Path(file).name
        date_str = filename.split('_')[3]
        year, month, day = date_str[:4], date_str[4:6], date_str[6:8]
        filename_new = f'{year}-{month}-{day}.nc'

        ds.to_netcdf(out_dir / filename_new, encoding={v: {'zlib': True, 'complevel': 6} for v in ds.data_vars})


def process_smap():
    data_dir = r"M:\Projects\4DHydro\07_data\002_processed-datasets\03_extracted_stacks\SMAP_1km_SM\SMAP1km_downscaled_V1\02_processed\images"
    out_dir = Path(r"C:\Users\thimmer\Documents\cci_downscaling\downscaling_europe\datasets\HR_ref_SM\SMAP_1km_ssm_d")
    out_dir.mkdir(parents=True, exist_ok=True)

    files = glob.glob(f"{data_dir}/*T060000.nc")

    for file in files:
        ds = xr.open_dataset(file)

        ds = preprocess.spatial_masking_to_bbox(ds, bbox)
        ds = ds.astype('float32')

        filename = Path(file).name
        date_str = filename.split('_')[-1]
        year, month, day = date_str[:4], date_str[4:6], date_str[6:8]
        filename_new = f'{year}-{month}-{day}.nc'

        ds.to_netcdf(out_dir / filename_new, encoding={v: {'zlib': True, 'complevel': 6} for v in ds.data_vars})


if __name__ == '__main__':
    process_cgls()
