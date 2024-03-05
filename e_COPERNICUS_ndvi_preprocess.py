import xarray as xr
import numpy as np
import glob
import os
import rsroot
import gc
import datetime
from shapely.geometry import mapping
import geopandas as gpd

ndvi_datapath = os.path.join(rsroot.d, "datasets", "NDVI_Copernicus_300m", "ndvi_v1_v2_NetCDF", "europe")
ndvi_it_outpath = os.path.join(rsroot.d, "datasets", "NDVI_Copernicus_300m", "ndvi_v1_v2_NetCDF", "italy")
ndvi_it_1km_outpath = os.path.join(rsroot.d, "datasets", "NDVI_Copernicus_300m", "ndvi_v1_v2_NetCDF", "italy_1km_no_flags")


# 1 loop through 10-daily ndvis, clip each file to italy
def clip_each_file_to_italy(ndvi_datapath, ndvi_outpath):
    for ncfile in os.listdir(ndvi_datapath):
        # 1.1 load one ndvi file
        ndvi_nc = xr.open_dataset(os.path.join(ndvi_datapath, ncfile))

        # 1.2 extract ndvi, lat , lon
        ndvi_nc = ndvi_nc.rename({"__xarray_dataarray_variable__": "ndvi"})
        ndvi_xr = ndvi_nc["ndvi"].sel(band=1).transpose("y", "x")
        lat = ndvi_xr.y.values
        lon = ndvi_xr.x.values
        ndvi_data = ndvi_xr.data

        # 1.3 create new ndvi dataset
        ndvi_xr_new = xr.Dataset({"ndvi": xr.DataArray(
            data=ndvi_data,
            dims=["lat", "lon"],
            coords={"lat": lat,
                    "lon": lon})})

        # 1.4 clip new ndvi dataset to italy
        italy_shapefile = gpd.read_file(os.path.join(rsroot.d, "datasets", "shp", "shp_aoi.shp"), crs="epsg:4326")
        italy_geometry = italy_shapefile.geometry

        ndvi_xr_new = ndvi_xr_new.rio.set_spatial_dims(x_dim="lon", y_dim="lat", inplace=True)
        ndvi_xr_new = ndvi_xr_new.rio.write_crs("epsg:4326", inplace=True)
        ndvi_xr_new_it = ndvi_xr_new.rio.clip(italy_geometry.apply(mapping), italy_shapefile.crs, all_touched=True)

        # 1.5 save clipped dataset
        ndvi_xr_new_it.to_netcdf(os.path.join(ndvi_outpath, ncfile.replace(".nc", "_it.nc")))

        # 1.6 close/delete datasets
        ndvi_nc.close()
        del ndvi_nc
        del ndvi_xr
        del ndvi_xr_new
        del ndvi_xr_new_it
        del italy_shapefile
        del ndvi_data
        gc.collect()


# 2 give each ndvi-file a resolution of 1 km
def res1km_for_each_ndvi_it(ndvi_datapath, ndvi_outpath):
    for ncfile in os.listdir(ndvi_datapath):
        # 2.1 load one italy .nc-file
        ndvi_it = xr.open_dataset(os.path.join(ndvi_datapath, ncfile))
        ndvi_it = ndvi_it.rio.write_crs("epsg:4326", inplace=True)

        # 2.2 remove flags
        # sources: https://land.copernicus.eu/global/sites/cgls.vito.be/files/products/CGLOPS1_PUM_NDVI300m-V2_I1.20.pdf ,
        # https://land.copernicus.eu/global/sites/cgls.vito.be/files/products/GIOGL1_PUM_NDVI300m-V1_I1.11.pdf
        ndvi_it_mask = (ndvi_it["ndvi"].values > 0.92) | (ndvi_it["ndvi"].values < -0.08)
        ndvi_it = xr.where(ndvi_it_mask == 1, np.nan, ndvi_it)

        # 2.3 get lat, lon from 1km ndvi
        ndvi_eu_it = xr.open_dataset(os.path.join(rsroot.d, "datasets", "EUMETSAT_DC", "ndvi_italy.nc"))
        lon = ndvi_eu_it.lon.values
        lat = ndvi_eu_it.lat.values
        del ndvi_eu_it

        # 2.4 interpolate for new lat/lon
        ndvi_it_1km = ndvi_it.interp(lat=lat, lon=lon)

        # 2.5 save interpolated ndvi
        ndvi_it_1km.to_netcdf(os.path.join(ndvi_outpath, ncfile.replace(".nc", "_italy_1km.nc")))
        gc.collect()


# 3 load 1km, italy ndvi
def load_cop_ndvi_italy_1km(ndvi_it_1km_path):
    ndvi_it_1km_filenames = glob.glob(ndvi_it_1km_path + "/*.nc")
    ndvi_it_1km_xr = xr.open_mfdataset(ndvi_it_1km_filenames, concat_dim="time", combine="nested")
    ndvi_it_1km_xr = ndvi_it_1km_xr.rio.write_crs("epsg:4326", inplace=True)

    ndvi_it_filenames2 = os.listdir(ndvi_it_1km_path)
    dates_str = [name[19:23] + "-" + name[23:25] + "-" + name[25:27] for name in ndvi_it_filenames2]
    dates_datetime = [datetime.datetime.strptime(date_str, "%Y-%m-%d") for date_str in dates_str]
    ndvi_it_1km_xr = ndvi_it_1km_xr.assign_coords({"time": dates_datetime})
    ndvi_it_1km_xr = ndvi_it_1km_xr.load()
    return ndvi_it_1km_xr



if __name__ == "__main__":
    clip_each_file_to_italy(ndvi_datapath, ndvi_it_outpath)
    res1km_for_each_ndvi_it(ndvi_it_outpath, ndvi_it_1km_outpath)
    ndvi_it_1km_cop = load_cop_ndvi_italy_1km(ndvi_it_1km_outpath)

