from pathlib import Path
from datetime import datetime, timezone

import xarray as xr
import numpy as np


# this script adds relevant metadata, renames the SM variable to 'sm', and saves the data in yearly subfolders

# -----------------------------------------------------------------------------
# Settings
# -----------------------------------------------------------------------------

version_dir = '../../../results/Iberia_v9-2_MR_1km'
spatial_res = 'high_res_no_rescaling'

data_dir = f'{version_dir}/datasets/{spatial_res}'

INPUT_DIR = Path(data_dir)
OUTPUT_DIR = Path(f'{version_dir}/datasets/high_res_no_rescaling_final_v1')

FILENAME_PREFIX = "ESACCI-SOILMOISTURE-L3S-DOWNSCALED"
VERSION = "1.0"

GLOBAL_ATTRS = {
    "title": "ESA CCI Surface Soil Moisture DOWNSCALED",
    "creator_name": "Department of Geodesy and Geoinformation, Vienna University of Technology",
    "authors": "Thomas Himmer, Wolfgang Preimesberger, Wouter Dorigo",
    "summary": (
        "Daily volumetric surface soil moisture downscaled "
        "to a spatial sampling of 0.01 degrees."
    ),
    "source": "ESA CCI SM MEDIUM RESOLUTION (0.1 degrees) COMBINED v9.2",
    "product_version": VERSION,
    "crs": "WGS 84",
    "epsg_code": "EPSG:4326",
    "Conventions": "CF-1.8",
    "spatial_extent": "Iberian Peninsula",
    "spatial_coverage": "9.95° W – 3.95° E, 36.05° N – 43.96° N",
    "temporal_coverage": "2014-01-01 to 2020-12-30",
    "spatial_resolution": "0.01 degree",
    "temporal_resolution": "daily",
    "date_created": datetime.now(timezone.utc).isoformat(),
}

SM_ATTRS = {
    "standard_name": "volume_fraction_of_water_in_soil",
    "long_name": "Volumetric Soil Moisture",
    "units": "m3 m-3",
    "valid_range": np.array([0.0, 1.0], dtype=np.float32),
    "dtype": "float32",
}


# -----------------------------------------------------------------------------
# Process daily NetCDF files
# -----------------------------------------------------------------------------

files = sorted(INPUT_DIR.glob("????-??-??.nc"))

for i, file in enumerate(files, start=1):

    date = datetime.strptime(file.stem, "%Y-%m-%d")

    # Create year-specific output directory
    out_dir = OUTPUT_DIR / f"{date:%Y}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Define new filename
    out_file = out_dir / (
        f"{FILENAME_PREFIX}-{date:%Y%m%d}000000-fv{VERSION}.nc"
    )

    with xr.open_dataset(file) as ds:

        # Rename soil moisture variable and remove spatial_ref
        ds = ds.rename({"sm_high_res": "sm"})

        ds["sm"].encoding.pop("grid_mapping", None)
        ds["sm"].attrs["grid_mapping"] = "spatial_ref"

        # Update soil moisture metadata
        ds["sm"].attrs.update(SM_ATTRS)

        # Update coordinate metadata
        ds["lat"].attrs.update({
            "standard_name": "latitude",
            "long_name": "Latitude",
            "units": "degrees_north",
            "axis": "Y",
        })

        ds["lon"].attrs.update({
            "standard_name": "longitude",
            "long_name": "Longitude",
            "units": "degrees_east",
            "axis": "X",
        })

        ds["time"].attrs.update({
            "standard_name": "time",
            "long_name": "Time",
            "axis": "T",
        })

        # Update global metadata
        ds.attrs.update(GLOBAL_ATTRS)

        # Define NetCDF encoding
        encoding = {
            "sm": {
                "dtype": "float32",
                "_FillValue": np.float32(-9999.0),
                "zlib": True,
                "complevel": 4,
                "chunksizes": (1, ds.sizes["lat"], ds.sizes["lon"]),
            },
            "lat": {
                "dtype": "float64",
                "_FillValue": None,
            },
            "lon": {
                "dtype": "float64",
                "_FillValue": None,
            },
        }

        # Write updated NetCDF file
        ds.to_netcdf(
            out_file,
            engine="netcdf4",
            format="NETCDF4",
            encoding=encoding,
        )

    print(f"[{i}/{len(files)}] Processed {out_file.name}")

print("Processing completed.")