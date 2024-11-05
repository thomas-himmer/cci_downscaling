import os
from pathlib import Path

import xarray as xr
import numpy as np

from cci_downscaling import reader
from cci_downscaling.plotting import plot
from cci_downscaling.preprocess import preprocess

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


def plot_lc_mask():
    bbox = {
        'region': 'Ebro',
        'min_lon': -6,
        'max_lon': 3.5,
        'min_lat': 40,
        'max_lat': 44
    }

    spatial_res = 'high_res'
    lc_xr = reader.read_lc(Path(f'{datapath}/CLC/europe'), spatial_res)
    lc_xr = preprocess.spatial_masking_to_bbox(lc_xr, bbox)

    # mask pixels with high % of water/urban (/ice)
    lc_mask = xr.DataArray(
        data=np.nan,
        dims=["lat", "lon"],
        coords={"lat": lc_xr.lat.values,
                "lon": lc_xr.lon.values}
    )

    lc_mask = xr.where(lc_xr["urban"].values > 0.5, 1, lc_mask)
    lc_mask = xr.where(lc_xr["water"].values > 0.5, 2, lc_mask)
    # lc_mask = xr.where(lc_xr["ice"].values > 0.5, 3, lc_mask)

    plot(
        lc_mask,
        Path(f'{datapath}/CLC/europe/plots'), f"lc_mask_{bbox['region']}_{spatial_res}_urban_water",
        None, f'Land cover mask {bbox["region"]} {spatial_res}', cbar_title='Urban=1, Water=2',
        cmap='viridis'
    )


if __name__ == '__main__':
    plot_lc_mask()
