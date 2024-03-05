import os
import xarray as xr
import numpy as np


def spatial_masking(to_mask, reference):
    mask_lon = (to_mask.lon >= reference.lon.min()) & (to_mask.lon <= reference.lon.max())
    mask_lat = (to_mask.lat >= reference.lat.min()) & (to_mask.lat <= reference.lat.max())
    cropped = to_mask.where(mask_lon & mask_lat, drop=True)
    return cropped


def upscale(to_upscale, ref):
    new_lon = ref.lon.values
    new_lat = ref.lat.values
    upscaled = to_upscale.interp(lat=new_lat, lon=new_lon)
    return upscaled


def resample_cci_to_eumetsat(eumetsat_dc, ccism_cropped):
    new_lon = eumetsat_dc.lon.values
    new_lat = eumetsat_dc.lat.values
    cci_resampled = ccism_cropped.interp(lat=new_lat, lon=new_lon, method="nearest")
    return cci_resampled


def upscale_cop_to_eumetsat_1km(cop_path, eumetsat_path, outpath):
    eumetsat_dc = xr.open_dataset(eumetsat_path)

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

        new_lon = eumetsat_dc.lon.values
        new_lat = eumetsat_dc.lat.values

        cop_1km = cop_300m_new.interp(lat=new_lat, lon=new_lon, method="nearest")
        cop_1km.to_netcdf(os.path.join(outpath, ncfile.replace('NDVI300', 'NDVI1000')))

        print(str(count))
        count += 1


def upscale_cop_to_1km(cop_path, outpath):
    new_lat = np.arange(35, 90, 0.01)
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

        cop_1km = cop_300m_new.interp(lat=new_lat, lon=new_lon, method="nearest")
        cop_1km.to_netcdf(os.path.join(outpath, ncfile.replace('NDVI300', 'NDVI1000')))

        print(str(count))
        count += 1


def main():
    cop_path = '../datasets/NDVI_Copernicus_300m/ndvi_v1_v2_NetCDF/europe'

    """
    eumetsat_path = '../datasets/EUMETSAT_DC/ndvi.nc'
    outpath = '../datasets/NDVI_Copernicus_1km'
    upscale_cop_to_eumetsat_1km(cop_path, eumetsat_path, outpath)
    """

    outpath = '../datasets/NDVI_Copernicus_1km'
    upscale_cop_to_1km(cop_path, outpath)


if __name__ == '__main__':
    main()
