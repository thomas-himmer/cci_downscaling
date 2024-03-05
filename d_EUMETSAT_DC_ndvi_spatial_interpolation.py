import os
import c_reader
import rsroot
from shapely.geometry import mapping
import geopandas as gpd
import xarray as xr

datapath = os.path.join(rsroot.d, "datasets")


# 1 read ndvi data
ndvi_xr = c_reader.read_preprocessed_eumetsat_ndvi(os.path.join(datapath, "EUMETSAT_DC"))


# 2 clip to area of italy
italy_shapefile = gpd.read_file(os.path.join(datapath, "shp", "shp_aoi.shp"), crs="epsg:4326")
italy_geometry = italy_shapefile.geometry

ndvi_xr = ndvi_xr.rio.set_spatial_dims(x_dim="lon", y_dim="lat", inplace=True)
ndvi_xr = ndvi_xr.rio.write_crs("epsg:4326", inplace=True)
ndvi_xr_italy = ndvi_xr.rio.clip(italy_geometry.apply(mapping), italy_shapefile.crs)

vars_list = list(ndvi_xr_italy.data_vars)
for var in vars_list:
    del ndvi_xr_italy[var].attrs["grid_mapping"]
ndvi_xr_italy.to_netcdf(os.path.join(datapath, "EUMETSAT_DC", "ndvi_italy.nc"))


# 3 interpolate nans in area inside and around italy
ndvi_xr_italy = xr.open_dataset(os.path.join(datapath,"EUMETSAT_DC", "ndvi_italy.nc"))
ndvi_xr_interp = ndvi_xr_italy.rio.interpolate_na(method="linear")


# 4 clip interpolated ndvi to area of italy
ndvi_xr_interp_italy = ndvi_xr_interp.rio.clip(italy_geometry.apply(mapping), italy_shapefile.crs)
ndvi_xr_interp_italy.to_netcdf(os.path.join(datapath, "EUMETSAT_DC", "ndvi_italy_s_interp.nc"))

