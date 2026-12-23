from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import reproject
from rasterio.enums import Resampling
import xarray as xr


# ============================================================
# Settings
# ============================================================

# One representative CLMS file defining the target grid
CLMS_TEMPLATE_FILE = Path(
    "../../../datasets/HR_ref_SM/CGLS_SSM1km/2014-10-03.nc"
)

# Official SoilGrids aggregated 1000 m bulk-density product
SOILGRIDS_URL = (
    "https://files.isric.org/soilgrids/latest/"
    "data_aggregated/1000m/bdod/"
    "bdod_0-5cm_mean_1000.tif"
)

OUTPUT_FILE = Path(
    "../../../datasets/HR_ref_SM/soilgrids_porosity_CLMS_grid.nc"
)

# Particle density for mineral soils [g cm-3]
PARTICLE_DENSITY = 2.65


# ============================================================
# Helpers
# ============================================================

def standardize_coords(ds):
    """
    Rename common latitude/longitude names to lat/lon.
    """

    rename = {}

    if "latitude" in ds.coords:
        rename["latitude"] = "lat"

    if "longitude" in ds.coords:
        rename["longitude"] = "lon"

    if rename:
        ds = ds.rename(rename)

    if "lat" not in ds.coords or "lon" not in ds.coords:
        raise ValueError(
            "Could not find latitude/longitude coordinates."
        )

    return ds


def coordinate_edges(coord):
    """
    Calculate outer pixel edges from regularly spaced
    pixel-center coordinates.
    """

    values = np.asarray(coord)

    if values.ndim != 1:
        raise ValueError(
            "This script expects 1D latitude/longitude coordinates."
        )

    resolution = np.median(np.diff(values))

    first_edge = values[0] - resolution / 2
    last_edge = values[-1] + resolution / 2

    return first_edge, last_edge, resolution


# ============================================================
# Read CLMS grid
# ============================================================

with xr.open_dataset(CLMS_TEMPLATE_FILE) as ds_clms:

    ds_clms = standardize_coords(ds_clms)

    lat = ds_clms["lat"].values
    lon = ds_clms["lon"].values


print(f"CLMS grid: {len(lat)} x {len(lon)}")


# ============================================================
# Determine CLMS grid geometry
# ============================================================

lon_edge_1, lon_edge_2, lon_res = coordinate_edges(lon)
lat_edge_1, lat_edge_2, lat_res = coordinate_edges(lat)

west = min(lon_edge_1, lon_edge_2)
east = max(lon_edge_1, lon_edge_2)

south = min(lat_edge_1, lat_edge_2)
north = max(lat_edge_1, lat_edge_2)

width = len(lon)
height = len(lat)

print(
    f"CLMS extent: "
    f"{west:.4f}, {south:.4f}, "
    f"{east:.4f}, {north:.4f}"
)

print(
    f"CLMS resolution: "
    f"{abs(lon_res):.6f} x {abs(lat_res):.6f} degrees"
)


# ============================================================
# Important raster orientation
# ============================================================

# rasterio expects rows ordered north -> south.
#
# We therefore create the raster in north-to-south order first,
# then flip it afterwards if the xarray latitude coordinate runs
# south -> north.

dst_transform = from_bounds(
    west,
    south,
    east,
    north,
    width,
    height,
)


# ============================================================
# Read SoilGrids and calculate porosity
# ============================================================

print("Opening SoilGrids 1000 m bulk density...")

with rasterio.open(SOILGRIDS_URL) as src:

    print(f"SoilGrids CRS: {src.crs}")
    print(f"SoilGrids resolution: {src.res}")

    # ----------------------------------------------------------
    # Read the full raster virtually
    # ----------------------------------------------------------
    #
    # Because this is a Cloud Optimized GeoTIFF, rasterio/GDAL
    # should only request the required blocks during reprojection.
    #

    bdod = src.read(
        1,
        masked=True,
    ).astype("float32")

    bdod = bdod.filled(np.nan)

    # ----------------------------------------------------------
    # SoilGrids unit conversion
    # ----------------------------------------------------------
    #
    # bdod stored as cg cm-3
    #
    # /100 -> kg dm-3 = g cm-3
    #

    bulk_density = bdod / 100.0

    # ----------------------------------------------------------
    # Porosity
    # ----------------------------------------------------------

    porosity = (
        1.0
        - bulk_density / PARTICLE_DENSITY
    ).astype("float32")

    porosity = np.where(
        (porosity > 0.0)
        & (porosity < 1.0),
        porosity,
        np.nan,
    )

    # ----------------------------------------------------------
    # Reproject directly onto CLMS grid
    # ----------------------------------------------------------

    porosity_clms_raster = np.full(
        (height, width),
        np.nan,
        dtype="float32",
    )

    reproject(
        source=porosity,
        destination=porosity_clms_raster,

        src_transform=src.transform,
        src_crs=src.crs,
        src_nodata=np.nan,

        dst_transform=dst_transform,
        dst_crs="EPSG:4326",
        dst_nodata=np.nan,

        resampling=Resampling.bilinear,
    )


# ============================================================
# Match xarray latitude orientation
# ============================================================

# rasterio output is always north -> south.
#
# If CLMS latitude is ascending, flip vertically so that
# porosity has exactly the same coordinate ordering as CLMS.

if lat[0] < lat[-1]:
    porosity_clms = np.flipud(
        porosity_clms_raster
    )
else:
    porosity_clms = porosity_clms_raster


# ============================================================
# Create xarray Dataset
# ============================================================

ds_porosity = xr.Dataset(
    {
        "porosity": (
            ("lat", "lon"),
            porosity_clms,
        )
    },
    coords={
        "lat": lat,
        "lon": lon,
    },
)


# ============================================================
# Metadata
# ============================================================

ds_porosity["porosity"].attrs = {
    "long_name": "Soil porosity",
    "units": "m3 m-3",
    "source": (
        "SoilGrids bdod 0-5 cm mean, "
        "aggregated 1000 m product"
    ),
    "method": (
        "porosity = 1 - bulk_density / particle_density"
    ),
    "particle_density": PARTICLE_DENSITY,
    "particle_density_units": "g cm-3",
}

ds_porosity["lat"].attrs = {
    "standard_name": "latitude",
    "units": "degrees_north",
}

ds_porosity["lon"].attrs = {
    "standard_name": "longitude",
    "units": "degrees_east",
}

ds_porosity.attrs = {
    "title": (
        "SoilGrids-derived porosity on the "
        "CLMS SSM 1 km grid"
    ),
    "source": (
        "SoilGrids aggregated 1000 m "
        "bulk density, 0-5 cm mean prediction"
    ),
    "target_grid": (
        f"Taken from {CLMS_TEMPLATE_FILE.name}"
    ),
    "crs": "EPSG:4326",
    "particle_density_assumption": (
        "2.65 g cm-3"
    ),
}


# ============================================================
# Check
# ============================================================

print(ds_porosity)

print(
    "Porosity range:",
    float(ds_porosity.porosity.min()),
    "-",
    float(ds_porosity.porosity.max()),
)


# ============================================================
# Save
# ============================================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True,
)

encoding = {
    "porosity": {
        "dtype": "float32",
        "zlib": True,
        "complevel": 4,
        "_FillValue": np.float32(-9999.0),
    }
}

ds_porosity.to_netcdf(
    OUTPUT_FILE,
    engine="netcdf4",
    encoding=encoding,
)

print(f"Saved: {OUTPUT_FILE}")