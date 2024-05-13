import os
import xarray as xr
import numpy as np

datapath = os.path.join("../../..", "datasets")


def extract_classes(in_path, outpath):
    res = xr.open_dataset(in_path)

    for lc_value, lc_meaning in zip(res.attrs['lc_value'], res.attrs['lc_meaning']):
        lc_mask = res.where(res.lc_2019 == lc_value)
        lc_mask.to_netcdf(os.path.join(outpath, f"{lc_meaning}_resamp10_europe.nc"))


def resample_to_exact_res(in_path, outpath, res):
    new_lat = np.arange(35, 80, res)
    new_lon = np.arange(-11, 40, res)

    for ncfile in os.listdir(in_path):
        old = xr.open_dataset(os.path.join(in_path, ncfile))
        new = old.interp(lat=new_lat, lon=new_lon, method="nearest")
        new.to_netcdf(os.path.join(outpath, ncfile))


def replace_values_with_1(in_path, outpath):
    for ncfile in os.listdir(in_path):
        ds = xr.open_dataset(os.path.join(in_path, ncfile))
        ds = ds.where(ds.isnull(), 1)
        ds.to_netcdf(os.path.join(outpath, ncfile))


def main():
    in_path = f'{datapath}/landcover/resamp10_europe_reclass_cgls_lc.nc'
    outpath = f'{datapath}/landcover/high_res_raw'

    # extract_classes(in_path, outpath)

    in_path = f'{datapath}/landcover/high_res_raw'
    outpath = f'{datapath}/landcover/high_res_resampled'
    # resample_to_exact_res(in_path, outpath, 0.01)

    in_path = f'{datapath}/landcover/medium_res_resampled'
    outpath = f'{datapath}/landcover/medium_res'
    replace_values_with_1(in_path, outpath)


if __name__ == '__main__':
    main()
