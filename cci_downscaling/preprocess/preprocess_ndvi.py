import os
from pathlib import Path

import xarray as xr
import numpy as np
import pandas as pd
import regionmask

from cci_downscaling.preprocess import preprocess

datapath = os.path.join("../../..", "datasets")

def interpolate_ndvi(ndvi_xr, outpath):
    # 1.1 interpolate nans over time dimension (with extrapolation)
    nodata = ndvi_xr["ndvi"].rio.nodata
    ndvi_xr_i = ndvi_xr.interpolate_na(dim="time", keep_attrs=True)

    # 1.2 remove values which were extrapolated to values < -0.08 or >0.92
    # (Cop. & EUMETSAT NDVI: only values inside this interval are measured)
    # source: EUMETSAT: https://nextcloud.lsasvcs.ipma.pt/s/qqwZSwGC6mAHxZA?path=%2FPUM
    # sources: Copernicus: https://land.copernicus.eu/global/sites/cgls.vito.be/files/products/CGLOPS1_PUM_NDVI300m-V2_I1.20.pdf ,
    #                      https://land.copernicus.eu/global/sites/cgls.vito.be/files/products/GIOGL1_PUM_NDVI300m-V1_I1.11.pdf
    ndvi_xr_mask = (ndvi_xr_i["ndvi"].values > 0.919) | (ndvi_xr_i["ndvi"].values < -0.079)
    ndvi_xr_if = xr.where(ndvi_xr_mask == 1, np.nan, ndvi_xr_i)

    # 1.3 spatial interpolation for the remaining gaps
    ndvi_xr_ndvi = ndvi_xr_if["ndvi"].rio.write_nodata(nodata)

    ndvi_xr_if = xr.Dataset({"ndvi": xr.DataArray(
        data=ndvi_xr_ndvi,
        dims=["time", "lat", "lon"],
        coords={"time": ndvi_xr_if.time.values,
                "lat": ndvi_xr_if.lat.values,
                "lon": ndvi_xr_if.lon.values})})

    ndvi_xr_if = ndvi_xr_if.rio.write_crs("epsg:4326", inplace=True)
    ndvi_xr_if = ndvi_xr_if.rio.set_spatial_dims(x_dim="lon", y_dim="lat", inplace=True)

    ndvi_xr_ifi = ndvi_xr_if.rio.interpolate_na(method="linear")
    ndvi_xr_ifi.to_netcdf(outpath)


def upscale_cop_to_1km(cop_path, outpath):
    new_lat = np.arange(35, 72, 0.01)
    new_lon = np.arange(-11, 40, 0.01)

    count = 1
    for ncfile in os.listdir(cop_path):
        cop_300m = xr.open_dataset(os.path.join(cop_path, ncfile))

        # extract ndvi, lat , lon
        cop_300m = cop_300m.rename({"__xarray_dataarray_variable__": "ndvi"})
        cop_300m = cop_300m["ndvi"].sel(band=1).transpose("y", "x")

        # create new ndvi dataset
        cop_300m_new = xr.Dataset({"ndvi": xr.DataArray(
            data=cop_300m.data,
            dims=["lat", "lon"],
            coords={"lat": cop_300m.y.values,
                    "lon": cop_300m.x.values})})

        cop_1km = cop_300m_new.coarsen(lon=3, lat=3, boundary='pad').mean()
        cop_1km = cop_1km.interp(lat=new_lat, lon=new_lon, method="nearest")
        cop_1km.to_netcdf(os.path.join(outpath, ncfile.replace('NDVI300', 'NDVI1000')))

        print(str(count))
        count += 1


def crop_ndvi(cop_path, outpath):
    count = 1
    for ncfile in os.listdir(cop_path):
        cop_300m = xr.open_dataset(os.path.join(cop_path, ncfile))

        bbox = {
            'min_lon': 4,
            'max_lon': 22,
            'min_lat': 55,
            'max_lat': 72
        }
        ndvi_xr = preprocess.spatial_masking_to_bbox(cop_300m, bbox)

        ndvi_xr.to_netcdf(os.path.join(outpath, ncfile))

        print(str(count))
        count += 1


def split_ndvi():
    ndvi_xr = xr.open_dataset(Path(f'{datapath}/NDVI/NDVI_Copernicus_1km_ts_interp_noext.nc'))
    outpath = Path(f'{datapath}/NDVI/NDVI_Copernicus_1km_ts_interp_noext')
    outpath.mkdir(parents=True, exist_ok=True)

    for date in ndvi_xr.ndvi.time.values:
        try:
            ndvi_daily = ndvi_xr.ndvi.sel(time=date).compute()
            ndvi_daily.to_netcdf(
                outpath / f'{pd.to_datetime(date).strftime("%Y-%m-%d")}.nc',
                encoding={'ndvi': {'zlib': True, 'complevel': 6}}
            )
        except Exception as e:
            print(e)


def mask_oceans():
    ndvi_dir = 'NDVI_Copernicus_1km_ts_interp_noext'
    ndvi_path = Path(datapath) / 'NDVI' / ndvi_dir
    out_dir = ndvi_dir + '_landmasked_cropped'
    out_path = Path(datapath) / 'NDVI' / out_dir
    out_path.mkdir(parents=True, exist_ok=True)

    bbox = {
        'region': 'Mediterranean',
        'min_lon': -10,
        'max_lon': 20,
        'min_lat': 36,
        'max_lat': 46
    }

    for ncfile in os.listdir(ndvi_path):
        ds = xr.open_dataset(ndvi_path / ncfile)

        # Create land mask (True for land, False for ocean)
        land_mask = regionmask.defined_regions.natural_earth_v5_0_0.land_50.mask(ds).notnull()

        # Apply mask to all data variables
        ds_land = ds.where(land_mask)

        ds_cropped = preprocess.spatial_masking_to_bbox(ds_land, bbox)

        # Save masked dataset
        ds_cropped.to_netcdf(out_path / ncfile, encoding={'ndvi': {'zlib': True, 'complevel': 6}})


def preprocess_cop():
    in_path = f'{datapath}/NDVI/NEW/NDVI_Copernicus_1km_skand_test.nc'
    out_path = f'{datapath}/NDVI/NEW/NDVI_Copernicus_1km_skand_test_ts_interp_noext.nc'

    # upscale_cop_to_1km(cop300m_path, cop1km_path)

    # crop_ndvi(in_path, out_path)

    # filenames_cop = glob.glob(f'{in_path}/*.nc')
    # ndvi_xr = xr.open_mfdataset(filenames_cop, preprocess=reader.add_time_dim, concat_dim="time", combine="nested")
    # ndvi_xr.to_netcdf(out_path)

    ndvi_xr = xr.open_dataset(in_path)
    interpolate_ndvi(ndvi_xr, out_path)


if __name__ == '__main__':
    mask_oceans()
