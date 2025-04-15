import os
import datetime
import tempfile
from pathlib import Path

import xarray as xr
import numpy as np
from osgeo import gdal

# Input/output paths
input_dir = Path(r"M:\Projects\CCIplus_Soil_Moisture\07_data\Downscaled_CCI\downscaling_v2\datasets\LST\gapfilled")
temp_dir = Path(tempfile.gettempdir()) / "gdal_intermediate"
temp_dir.mkdir(parents=True, exist_ok=True)
output_dir = Path("../../../datasets/LST/gapfilled/seamless_1km_Europe_daytime_LST_2014-2020")
output_dir.mkdir(parents=True, exist_ok=True)

# Europe bounding box
bbox = [-11, 35, 40, 72]

def gdal_preprocess(input_path, temp_nc_path):
    """Reproject, crop, convert to NetCDF using GDAL"""
    gdal.Warp(
        destNameOrDestDS=temp_nc_path,
        srcDSOrSrcDSTab=input_path,
        format='NetCDF',
        dstSRS='EPSG:4326',
        outputBounds=bbox,
        xRes=0.01, yRes=0.01,
        resampleAlg='bilinear',
        dstNodata=-9999,
        options=['COMPRESS=DEFLATE']
    )

def xarray_postprocess(temp_nc_path, final_output_path, date_obj):
    """Open NetCDF, adjust units, metadata, and save cleaned version"""
    ds = xr.open_dataset(temp_nc_path)

    # Rename variable (usually 'Band1') to 'lst'
    original_var = list(ds.data_vars)[0]
    ds = ds.rename({original_var: "lst"})

    # Scale from 0.1 °C to °C, excluding no-data values
    ds["lst"] = ds["lst"].where(ds["lst"] != -9999) * 0.1
    ds["lst"].attrs["units"] = "degree_Celsius"
    ds["lst"].attrs["long_name"] = "Land Surface Temperature"
    ds["lst"].attrs["_FillValue"] = -9999

    # Add global attributes
    ds.attrs["title"] = "MODIS Land Surface Temperature"
    ds.attrs["source"] = "Reprojected and processed from MODIS GeoTIFF"
    ds.attrs["date"] = date_obj.strftime("%Y-%m-%d")

    # Save to final NetCDF
    ds.to_netcdf(final_output_path, format="NETCDF4", encoding={"lst": {'zlib': True, 'complevel': 6}})
    ds.close()

def process_file(input_path, output_path, date_obj):
    # 1. GDAL preprocessing step
    temp_nc = temp_dir / "temp.nc"
    gdal_preprocess(input_path, temp_nc)

    # 2. xarray postprocessing
    xarray_postprocess(temp_nc, output_path, date_obj)

    # Clean up intermediate file
    os.remove(temp_nc)

# === Batch Loop ===
for year in range(2014, 2021):
    for doy in range(1, 366):
        try:
            date = datetime.datetime(year, 1, 1) + datetime.timedelta(days=doy - 1)
            date_str = date.strftime("%Y-%m-%d")
            filename = f"gf_Day{year}_{doy:03d}.tif"
            input_path = input_dir / f'seamless_1km_global_daytime_LST_{year}' / filename
            output_path = output_dir / f"{date_str}.nc"

            if input_path.exists():
                print(f"Processing {filename} → {date_str}.nc")
                process_file(input_path, output_path, date)
        except Exception as e:
            print(f"Skipping {year}-{doy:03d} due to error: {e}")
