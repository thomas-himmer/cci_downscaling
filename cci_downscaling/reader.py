from datetime import datetime
import pandas as pd
import xarray as xr
import os
import numpy as np
import glob
import rsroot

from cci_downscaling.preprocess import preprocess
from cci_downscaling.utils import log_ancillary_data
from pathlib import Path


def read_cci005_sm(sm_path):
    filenames = glob.glob(str(sm_path) + "/*.nc")
    ccism = xr.open_mfdataset(filenames, combine="nested", concat_dim="time")  # my change! : combine="nested"
    return ccism.sortby("time")


def read_ndvi(datapath, ndvi_dataset, outpath, bbox, time_coords, lat_001, lon_001):
    if '.nc' in ndvi_dataset:
        ndvi_xr = xr.open_dataset(datapath / 'NDVI' / ndvi_dataset)
    else:
        filenames_ndvi = glob.glob(f"{datapath}/NDVI/{ndvi_dataset}/*.nc")
        ndvi_xr = xr.open_mfdataset(filenames_ndvi, preprocess=add_time_dim_ndvi, concat_dim="time", combine="nested")
    log_ancillary_data(ndvi_dataset, outpath)
    ndvi_xr = preprocess.spatial_masking_to_bbox(ndvi_xr["ndvi"], bbox)
    ndvi_xr = ndvi_xr.interp(time=time_coords)  # interpolate to daily resolution
    # ndvi_xr = ndvi_xr.rolling(time=30, center=True).mean()  # smooth with rolling window
    ndvi_xr = ndvi_xr.interp(lat=lat_001, lon=lon_001)
    return ndvi_xr.compute()


def read_lst(datapath, lst_dataset, outpath, bbox, start_date, end_date, lat_001, lon_001):
    filenames_lst = glob.glob(f"{datapath}/LST/gapfilled/{lst_dataset}/*.nc")
    lst_xr = xr.open_mfdataset(filenames_lst, preprocess=add_time_dim_lst, concat_dim="time", combine="nested")
    log_ancillary_data(lst_dataset, outpath)
    lst_xr = preprocess.spatial_masking_to_bbox(lst_xr["lst"], bbox)
    lst_xr = lst_xr.sel(time=slice(start_date, end_date))
    lst_xr = lst_xr.interp(lat=lat_001, lon=lon_001)
    return lst_xr.compute()


def read_lc(clc_path, spatial_res):
    lc = xr.open_dataset(clc_path / f"lc_{spatial_res}.nc")

    keys = list(lc.keys())
    lc = lc.rename({k: v for (k, v) in zip(keys, [x.lower() for x in keys])})

    return lc


def read_soil_properties(soilgrids_path, spatial_res):

    clay = xr.open_dataset(Path(f'{soilgrids_path}/clay_{spatial_res}.nc'))['Band1']
    sand = xr.open_dataset(Path(f'{soilgrids_path}/sand_{spatial_res}.nc'))['Band1']
    oc = xr.open_dataset(Path(f'{soilgrids_path}/soc_{spatial_res}.nc'))['Band1']

    """
    clay = xr.where(clay>0, clay, np.nan)
    clay = xr.where(clay<100, clay, np.nan)
    sand = xr.where(sand>0, sand, np.nan)
    sand = xr.where(sand<100, sand, np.nan)
    oc = xr.where(oc>0, oc, np.nan)
    oc = xr.where(oc<300, oc, np.nan)
    """

    soil = xr.merge([clay.rename("clay"), sand.rename("sand"), oc.rename("oc")])
    return soil


def read_dem(dem_path, spatial_res):
    dem = xr.open_dataset(Path(f'{dem_path}/dem_{spatial_res}.nc'))['Band1']
    dem = dem.rename("dem")
    return dem


def get_coords_range_bbox(bbox, resolution):
    # round to 2 decimals because of floating point errors
    lat_range = np.arange(bbox['min_lat'], bbox['max_lat'], resolution).round(2)
    lon_range = np.arange(bbox['min_lon'], bbox['max_lon'], resolution).round(2)
    return lat_range, lon_range


def get_coords_range_xr(xr_dataset, res):
    # round to 3 decimals because of floating point errors
    lon_range = np.arange(xr_dataset.lon.values.min(), xr_dataset.lon.values.max() + res, res).round(3)
    lat_range = np.arange(xr_dataset.lat.values.min(), xr_dataset.lat.values.max() + res, res).round(3)
    return lon_range, lat_range


def round_coords(data_xr):
    data_xr = data_xr.assign_coords(lon=data_xr.lon.round(2), lat=data_xr.lat.round(2))
    return data_xr


def add_time_dim_ndvi(xda, original_naming=False):
    """Add time dimension from filename when using open_mfdataset."""
    file_path = Path(xda.encoding["source"])
    file_name = file_path.stem
    if original_naming:
        date_str = file_name.split('_')[3]
        year, month, day = date_str[:4], date_str[4:6], date_str[6:8]
        dt = datetime.strptime(f'{year}-{month}-{day}', '%Y-%m-%d')
    else:
        dt = datetime.strptime(file_name, '%Y-%m-%d')

    dt = pd.to_datetime(dt)
    xda = xda.expand_dims(time=[dt])
    return xda


def add_time_dim_lst(xda):
    """Add time dimension from filename when using open_mfdataset."""
    file_path = Path(xda.encoding["source"])
    file_name = file_path.stem
    dt = pd.to_datetime(file_name)

    xda = xda.expand_dims(time=[dt])
    return xda


def get_bbox_subsets(bbox_area):
    """
    Splits up bbox area into smaller subsets with specific size and overlap
    :param bbox_area: dict with min_lon, max_lon, min_lat, max_lat
    :return: subsets: list of subset bboxes, info: string with size and overlap
    """
    subset_lon_size = 6.0  # degrees width
    subset_lat_size = 2.5  # degrees height

    overlap_degrees = 0.25

    # Calculate separate step sizes
    step_lon = subset_lon_size - overlap_degrees
    step_lat = subset_lat_size - overlap_degrees

    subsets = []

    # Generate start points with their respective step sizes
    lon_starts = np.arange(bbox_area['min_lon'], bbox_area['max_lon'], step_lon)
    lat_starts = np.arange(bbox_area['min_lat'], bbox_area['max_lat'], step_lat)

    # Loop to create boxes using specific row/col sizes
    for lat in lat_starts:
        for lon in lon_starts:
            # Calculate extent using the specific dimensions
            max_lon = lon + subset_lon_size
            max_lat = lat + subset_lat_size

            subsets.append({
                'min_lon': float(lon),
                'max_lon': float(max_lon),
                'min_lat': float(lat),
                'max_lat': float(max_lat)
            })

    info = f"Subsets: {subset_lon_size}° Lon x {subset_lat_size}° Lat ({overlap_degrees}° overlap)"
    print(f"Total bbox subsets generated: {len(subsets)}")
    print(info)

    return subsets, info



# ----------------------------------------------------------------------------------------------------------------------
# ---------------------------------------- LEGACY CODE from Luca Zappa -------------------------------------------------
# ----------------------------------------------------------------------------------------------------------------------


def read_eumetsat_4_gapsfilling(eumetsatdc_path):

    lai_nrt = xr.open_dataset(os.path.join(eumetsatdc_path, "lai_icdr.nc"))
    lai_cdr = xr.open_dataset(os.path.join(eumetsatdc_path, "lai_cdr.nc"))
    lai = xr.concat([lai_cdr, lai_nrt], dim="time")
    lai_qc = xr.where(lai["lai_error_limit"]<1.5, lai["lai"], np.nan)
    lai_qc = lai_qc.rolling(time=30, center=True).mean()
    # select unique indices
    _, index = np.unique(lai_qc.time, return_index=True)
    lai_qc = lai_qc.isel(time=index)
    lai_qc = lai_qc.rename("LAI")

    etref_nrt = xr.open_dataset(os.path.join(eumetsatdc_path, "evapotranspiration_nrt.nc"))
    etref_cdr = xr.open_dataset(os.path.join(eumetsatdc_path, "evapotranspiration_cdr.nc"))
    etref = xr.concat([etref_cdr, etref_nrt], dim="time")
    etref_qc = xr.where(etref["metref_qc"]<5, etref["metref"], np.nan)
    # select unique indices
    _, index = np.unique(etref_qc.time, return_index=True)
    etref_qc = etref_qc.isel(time=index)
    etref_qc = etref_qc.rename("ETREF")

    lst_diff = xr.open_dataset(os.path.join(eumetsatdc_path, "LST", "lst_daily_diff.nc"))
    _, index = np.unique(lst_diff.time, return_index=True)
    lst_diff = lst_diff.isel(time=index)
    lst_diff = lst_diff["lst"].rename("LST_diff")

    lst_avg = xr.open_dataset(os.path.join(eumetsatdc_path, "LST", "lst_avg_diff.nc"))
    _, index = np.unique(lst_avg.time, return_index=True)
    lst_avg = lst_avg.isel(time=index)
    lst_avg = lst_avg["lst"].rename("LST_avg")

    # convert np.float32 to np.float64 - it avoids rounding errors at a later stage
    lai_qc["lat"] = lai_qc.lat.astype(np.float64)
    lai_qc["lon"] = lai_qc.lon.astype(np.float64)
    lai_qc = lai_qc.assign_coords({"lat": np.round(lai_qc.lat+0.025,3).values,
                                      "lon": np.round(lai_qc.lon+0.025,3).values})

    etref_qc["lat"] = etref_qc.lat.astype(np.float64)
    etref_qc["lon"] = etref_qc.lon.astype(np.float64)
    etref_qc = etref_qc.assign_coords({"lat": np.round(etref_qc.lat+0.025,3).values,
                                      "lon": np.round(etref_qc.lon+0.025,3).values})

    lst_diff["lat"] = lst_diff.lat.astype(np.float64)
    lst_diff["lon"] = lst_diff.lon.astype(np.float64)
    lst_diff = lst_diff.assign_coords({"lat": np.round(lst_diff.lat+0.025,3).values,
                                      "lon": np.round(lst_diff.lon+0.025,3).values})

    lst_avg["lat"] = lst_avg.lat.astype(np.float64)
    lst_avg["lon"] = lst_avg.lon.astype(np.float64)
    lst_avg = lst_avg.assign_coords({"lat": np.round(lst_avg.lat+0.025,3).values,
                                      "lon": np.round(lst_avg.lon+0.025,3).values})

    return lai_qc, etref_qc, lst_diff, lst_avg


def read_preprocessed_eumetsat_ndvi(ndvi_path):
    ndvi_xr = xr.open_dataset(os.path.join(ndvi_path, "ndvi.nc"))
    ndvi_xr = ndvi_xr.rename({"__xarray_dataarray_variable__": "ndvi"})
    return ndvi_xr


def read_eumetsat_ndvi(eumetsatdc_path, time_limit):

    ndvipath = os.path.join(eumetsatdc_path, "NDVI")
    filenames = glob.glob(ndvipath + "/*/*.nc")

    if time_limit:
        filenames = [x for x in filenames if (int(x.split("/")[-1].split("_")[2][0:4]) > 2015)]

    ndvi = xr.open_mfdataset(filenames, concat_dim="time")
    # consider only observations with status_flag == 200 (following the PUM, i.e. land pixels with at least one cloud-free observation)
    ndvi_qc = xr.where((ndvi["ndvi_status_flag"] == 200) | (ndvi["ndvi_status_flag"] == 192), ndvi["ndvi"], np.nan)

    # convert np.float32 to np.float64 - it avoids rounding errors at a later stage
    ndvi_qc["lat"] = ndvi_qc.lat.astype(np.float64)
    ndvi_qc["lon"] = ndvi_qc.lon.astype(np.float64)
    ndvi_qc = ndvi_qc.assign_coords({"lat": np.round(ndvi_qc.lat+0.025,3).values,
                                      "lon": np.round(ndvi_qc.lon+0.025,3).values})

    return ndvi_qc


def read_cci_sm(ccism_path, gapfilled=False):

    filenames = glob.glob(ccism_path+"/*/*.nc")

    if gapfilled == True:
        filenames = [x for x in filenames if (int(x.split("-")[-2][0:4]) > 2015)]
        ccism = xr.open_mfdataset(filenames, concat_dim="time")

        ccism["lat"] = ccism.lat.astype(np.float64)
        ccism["lon"] = ccism.lon.astype(np.float64)
        ccism = ccism.assign_coords({"lat": np.round(ccism.lat, 3).values,
                                     "lon": np.round(ccism.lon, 3).values})

        ccism = xr.where(ccism["sm"] < 0.65, ccism["sm"], np.nan)

    else:
        filenames = [x for x in filenames if (int(x.split("-")[-2][0:4]) > 2007)]

        ccism = xr.open_mfdataset(filenames, concat_dim="time")
        ccism = ccism.where(ccism["flag"] == 0)

        ccism["lat"] = ccism.lat.astype(np.float64)
        ccism["lon"] = ccism.lon.astype(np.float64)
        ccism = ccism.assign_coords({"lat": np.round(ccism.lat, 3).values,
                                     "lon": np.round(ccism.lon, 3).values})

        ccism = xr.where(ccism["sm"] < 0.65, ccism["sm"], np.nan)

    return ccism


def preprocess_lst():
    lstpath = os.path.join(rsroot.r, "Datapool", "EUM_DC", "01_raw", "datasets", "vegetation_drought", "LST")

    year_list = os.listdir(lstpath)

    for y in year_list:

        filenames = glob.glob(lstpath + "/" + y + "/*.nc")
        lst = xr.open_mfdataset(filenames, concat_dim="time")

        lst = lst.sel(time=slice(y + "-01-01", y + "-12-31"))

        lst_daily_avg= lst["lst"].resample(time="1D").mean()
        lst_daily_avg.to_netcdf(os.path.join(lstpath, y, "LST_avg_daily.nc"))

        lst_daily_max = lst.resample(time="1D").max()
        lst_daily_min = lst.resample(time="1D").min()
        lst_daily_diff = lst_daily_max["lst"] - lst_daily_min["lst"]
        lst_daily_diff = lst_daily_diff.where(lst_daily_diff>=0)
        lst_daily_diff.to_netcdf(os.path.join(lstpath, y, "LST_diff_daily.nc"))

    filenames = glob.glob(lstpath + "/*/*avg_daily.nc")
    lst = xr.open_mfdataset(filenames, concat_dim="time")
    lst.to_netcdf(os.path.join(rsroot.r, "Datapool", "EUM_DC", "01_raw", "datasets", "vegetation_drought", "LST", "lst_avg_diff.nc"))

    filenames = glob.glob(lstpath + "/*/*diff_daily.nc")
    lst = xr.open_mfdataset(filenames, concat_dim="time")
    lst.to_netcdf(os.path.join(rsroot.r, "Datapool", "EUM_DC", "01_raw", "datasets", "vegetation_drought", "LST", "lst_daily_diff.nc"))



    lst2 = lst["lst"]
    n_obs = lst2.count(dim="time")

    n_obs_daily = lst2.resample(time="1D").max().count(dim="time")

    n_obs.to_netcdf(os.path.join(rsroot.x, "staff", "lz", "waterline", "n_obs_LST.nc"))
    n_obs_daily.to_netcdf(os.path.join(rsroot.x, "staff", "lz", "waterline", "n_obs_daily_LST.nc"))


    lst_ts = lst2.isel(lat=250,lon=350).to_series()

    lst_mean = lst_ts.resample("D").mean()
    lst_min = lst_ts.resample("D").min()
    lst_max = lst_ts.resample("D").max()
    lst_diff = lst_ts.resample("D").max()-lst_ts.resample("D").min()
    return


def preprocess_clc_1():
    eumetsatdc_path = os.path.join(rsroot.r, "Datapool", "EUM_DC", "01_raw", "datasets", "vegetation_drought")
    ndvipath = os.path.join(eumetsatdc_path, "NDVI")
    year_list = os.listdir(ndvipath)
    filenames = glob.glob(ndvipath + "/*/*.nc")
    ndvi = xr.open_dataset(filenames[0])

    clc_path = os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "CLC")
    clc_xr = xr.open_rasterio(os.path.join(clc_path,
                                           "PROBAV_LC100_global_v3.0.1_2017-conso_Discrete-Classification-map_EPSG-4326.tif"))
    clc_xr = clc_xr.rename({'x': 'lon', 'y': 'lat'})

    clc_xr_cropped = preprocess.spatial_masking(clc_xr, ndvi)
    clc_xr_cropped.to_netcdf(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "CLC", "LC_cropped.nc"))

    return None


def preprocess_soil_properties_1():
    eumetsatdc_path = os.path.join(rsroot.r, "Datapool", "EUM_DC", "01_raw", "datasets", "vegetation_drought")
    ndvipath = os.path.join(eumetsatdc_path, "NDVI")
    year_list = os.listdir(ndvipath)
    filenames = glob.glob(ndvipath + "/*/*.nc")
    ndvi = xr.open_dataset(filenames[0])

    soilgrids_path = os.path.join(rsroot.r, "Datapool", "ISRIC_SoilGrids", "01_raw")
    clay_xr = xr.open_rasterio(os.path.join(soilgrids_path, "CLYPPT_M_sl1_250m_ll.tif"))
    sand_xr = xr.open_rasterio(os.path.join(soilgrids_path, "SNDPPT_M_sl1_250m_ll.tif"))
    oc_xr = xr.open_rasterio(os.path.join(soilgrids_path, "ORCDRC_M_sl1_250m_ll.tif"))

    clay_xr = clay_xr.rename({'x': 'lon', 'y': 'lat'})
    sand_xr = sand_xr.rename({'x': 'lon', 'y': 'lat'})
    oc_xr = oc_xr.rename({'x': 'lon', 'y': 'lat'})

    clay_xr_cropped = preprocess.spatial_masking(clay_xr, ndvi)
    sand_xr_cropped = preprocess.spatial_masking(sand_xr, ndvi)
    oc_xr_cropped = preprocess.spatial_masking(oc_xr, ndvi)

    clay_xr_cropped.to_netcdf(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "SOIL", "clay.nc"))
    sand_xr_cropped.to_netcdf(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "SOIL", "sand.nc"))
    oc_xr_cropped.to_netcdf(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "SOIL", "oc.nc"))

    return None


def preprocess_dem_1():
    eumetsatdc_path = os.path.join(rsroot.r, "Datapool", "EUM_DC", "01_raw", "datasets", "vegetation_drought")
    ndvipath = os.path.join(eumetsatdc_path, "NDVI")
    year_list = os.listdir(ndvipath)
    filenames = glob.glob(ndvipath + "/*/*.nc")
    ndvi = xr.open_dataset(filenames[0])

    srtm_path = os.path.join(rsroot.r, "Datapool", "SRTM", "02_processed", "CSI_CGIAR", "SRTM3", "mosaics")
    dem_xr = xr.open_rasterio(os.path.join(srtm_path, "SRTM_CSI_CGIAR_voidfilled_global_mosaic_integer.tif"))
    dem_xr = dem_xr.rename({'x': 'lon', 'y': 'lat'})

    dem_xr_cropped = preprocess.spatial_masking(dem_xr, ndvi)
    dem_xr_cropped.to_netcdf(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "DEM", "dem.nc"))
    return None


def preprocess_dem_2():
    high_res_reference = xr.open_rasterio(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "EUMETSAT_DC","ndvi_1km.tif"))
    medium_res_reference = xr.open_rasterio(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "EUMETSAT_DC","lst_5km.tif"))

    dem_xr = xr.open_dataarray (os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "DEM", "dem.nc"))
    dem_xr_2 = dem_xr.squeeze(drop=True)

    # resample to high resolution
    new_lon = high_res_reference.x.values
    new_lat = high_res_reference.y.values
    dem_high_res = dem_xr_2.interp(lat=new_lat, lon=new_lon)

    dem_high_res = xr.where(dem_high_res<5000, dem_high_res, np.nan)
    dem_high_res.to_netcdf(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "DEM", "dem_high_res.nc"))

    # resample to medium resolution
    new_lon = medium_res_reference.x.values
    new_lat = medium_res_reference.y.values
    dem_medium_res = dem_high_res.interp(lat=new_lat, lon=new_lon)

    dem_medium_res = xr.where(dem_medium_res<5000, dem_medium_res, np.nan)
    dem_medium_res.to_netcdf(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "DEM", "dem_medium_res.nc"))
    return None


def preprocess_soil_properties_2():
    high_res_reference = xr.open_rasterio(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "EUMETSAT_DC","ndvi_1km.tif"))
    medium_res_reference = xr.open_rasterio(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "EUMETSAT_DC","lst_5km.tif"))

    variables = ["clay","sand","oc"]

    for v in variables:
        tmp_xr = xr.open_dataarray(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "SOIL", v + ".nc"))
        tmp_xr_2 = tmp_xr.squeeze(drop=True)

        # resample to high resolution
        new_lon = high_res_reference.x.values
        new_lat = high_res_reference.y.values
        tmp_high_res = tmp_xr_2.interp(lat=new_lat, lon=new_lon)

        tmp_high_res = xr.where(tmp_high_res<5000, tmp_high_res, np.nan)
        tmp_high_res.to_netcdf(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "SOIL", v+ "_high_res.nc"))

        # resample to medium resolution
        new_lon = medium_res_reference.x.values
        new_lat = medium_res_reference.y.values
        tmp_medium_res = tmp_high_res.interp(lat=new_lat, lon=new_lon)

        tmp_medium_res = xr.where(tmp_medium_res<5000, tmp_medium_res, np.nan)
        tmp_medium_res.to_netcdf(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "SOIL", v+ "_medium_res.nc"))

    return None


def preprocess_lc_2():
    high_res_reference = xr.open_rasterio(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "EUMETSAT_DC","ndvi_1km.tif"))
    medium_res_reference = xr.open_rasterio(os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "EUMETSAT_DC","lst_5km.tif"))

    lc_xr = xr.open_dataarray (os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "CLC", "LC_cropped.nc"))
    lc_xr2 = lc_xr.squeeze(drop=True)

    landcover_classes = [0,1,2,3,4,5,6]
    for lcc in landcover_classes:
        if lcc == 0:
            lc_name = "water"
            tmp_lc = xr.where((lc_xr2==200)|(lc_xr2==80), 1, 0)
        elif lcc == 1:
            lc_name = "forest"
            tmp_lc = xr.where((lc_xr2>110) & (lc_xr2<200), 1, 0)
        elif lcc == 2:
            lc_name = "herbaceous"
            tmp_lc = xr.where((lc_xr2==20)|(lc_xr2==30)|(lc_xr2==90)|(lc_xr2==100), 1, 0)
        elif lcc == 3:
            lc_name = "bare_soil"
            tmp_lc = xr.where((lc_xr2==60), 1, 0)
        elif lcc == 4:
            lc_name = "cropland"
            tmp_lc = xr.where((lc_xr2==40), 1, 0)
        elif lcc == 5:
            lc_name = "urban"
            tmp_lc = xr.where((lc_xr2==50), 1, 0)
        elif lcc == 6:
            lc_name = "ice"
            tmp_lc = xr.where((lc_xr2==70), 1, 0)

        # resample to high resolution
        new_lon = high_res_reference.x.values
        new_lat = high_res_reference.y.values
        lc_high_res = tmp_lc.interp(lat=new_lat, lon=new_lon)
        lc_high_res = xr.where(lc_high_res>1, 1, lc_high_res)
        lc_high_res = xr.where(lc_high_res<0, 0, lc_high_res)

        lc_high_res.to_netcdf(
            os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "CLC", "fraction_"+lc_name+"_high_res.nc"))

        # resample to medium resolution
        new_lon = medium_res_reference.x.values
        new_lat = medium_res_reference.y.values
        lc_medium_res = lc_high_res.interp(lat=new_lat, lon=new_lon)
        lc_medium_res = xr.where(lc_medium_res>1, 1, lc_medium_res)
        lc_medium_res = xr.where(lc_medium_res<0, 0, lc_medium_res)

        lc_medium_res.to_netcdf(
            os.path.join(rsroot.x, "staff", "lz", "waterline", "downscaling", "datasets", "CLC", "fraction_"+lc_name+"_medium_res.nc"))

    return None

