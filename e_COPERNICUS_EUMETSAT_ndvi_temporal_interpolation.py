import xarray as xr
import numpy as np
import os
import rsroot
from e_COPERNICUS_ndvi_preprocesss import load_cop_ndvi_italy_1km
import geopandas as gpd
from shapely.geometry import mapping


# 1 function for interpolation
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

    # 1.4 clip to italy (nans outside of italy were also interpolated)
    italy_shapefile = gpd.read_file(os.path.join(rsroot.d, "datasets", "shp", "shp_aoi.shp"), crs="epsg:4326")
    italy_geometry = italy_shapefile.geometry

    ndvi_xr_ifi = ndvi_xr_ifi.rio.set_spatial_dims(x_dim="lon", y_dim="lat", inplace=True)
    ndvi_xr_ifi = ndvi_xr_ifi.rio.write_crs("epsg:4326", inplace=True)

    ndvi_xr_ifi = ndvi_xr_ifi.rio.clip(italy_geometry.apply(mapping), italy_shapefile.crs, all_touched=True)
    ndvi_xr_ifi.to_netcdf(outpath)



if __name__ == "__main__":
    # 2 apply function on eumetsat ndvi
    ndvi_eu_datapath = os.path.join(rsroot.d, "datasets", "EUMETSAT_DC", "ndvi_italy.nc")
    ndvi_eu = xr.open_dataset(ndvi_eu_datapath)
    outpath_eu = os.path.join(rsroot.d, "datasets", "EUMETSAT_DC", "ndvi_italy_ts_interp_noext.nc")
    interpolate_ndvi(ndvi_eu, outpath_eu)

    # 3 apply function on copernicus ndvi
    ndvi_cop_datapath = os.path.join(rsroot.d, "datasets", "NDVI_Copernicus_300m", "ndvi_v1_v2_NetCDF", "italy_1km_no_flags")
    ndvi_cop = load_cop_ndvi_italy_1km(ndvi_cop_datapath)
    outpath_cop = os.path.join(rsroot.d, "datasets", "NDVI_Copernicus_300m", "ndvi_italy_1km_ts_interp_noext.nc")
    interpolate_ndvi(ndvi_cop, outpath_cop)








#

"""
# try lucas code
datapath = os.path.join(rsroot.d, "datasets")
spatial_resolution = "medium_res"

dem_xr = c_reader.read_dem(os.path.join(datapath, "DEM"), spatial_resolution)
ndvi_xr = c_reader.read_preprocessed_eumetsat_ndvi(os.path.join(datapath, "EUMETSAT_DC"))
ndvi_xr = c_preprocess.upscale(ndvi_xr, dem_xr)

ndvi_xr_new = xr.DataArray(
    data= ndvi_xr["ndvi"].values,
    dims=["time", "lat", "lon"],
    coords={"time": ndvi_xr["ndvi"].time.values,
            "lat": ndvi_xr["ndvi"].lat.values,
            "lon": ndvi_xr["ndvi"].lon.values})

ndvi_xr_in = ndvi_xr_new.interpolate_na(dim="time")
ndvi_xr_in_i = ndvi_xr_in.resample(time="1D").interpolate()
ndvi_xr_in_i_in = ndvi_xr_in_i.interpolate_na(dim="time")
ndvi_xr_in_i_inm = ndvi_xr_in_i_in.rolling(time=30,center=True).mean()


ndvi_xr_in_i_inm.to_netcdf(os.path.join(datapath, "daily_eumetsat_ndvi__rollingmean_0_05.nc"))
ndvi_xr_in_i_in.to_netcdf(os.path.join(datapath, "daily_eumetsat_ndvi__norollingmean_0_05.nc"))

# --> result: through the rolling mean gaps in the temporal interpolated ndvi evolve!
# even with no rolling mean there are still some gaps in the ndvi
"""

