import glob
from pathlib import Path
import os

from preprocess import preprocess

os.environ["SHAPE_RESTORE_SHX"] = "YES"

import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import regionmask


# ============================================================
# User settings
# ============================================================

# Folder where all shapefiles are stored
shapefile_dir = Path("../../../validation/irrigation_Spain/SHP-Files_Polygone")

# Folder of CCI 1km version
version_dir = "../../../results/Iberia_v9-2_MR_1km"

# Folder where figures should be saved
output_dir = Path(version_dir + "/plots/irr_comparison")
output_dir.mkdir(parents=True, exist_ok=True)

# Output filenames
map_figure_file = output_dir / "summer_mean_sm_maps.png"
timeseries_figure_file = output_dir / "polygon_average_sm_timeseries.png"

map_buffer_frac = 1.0

# year to use for timeseries plots; if None, the average over all years is plotted
ts_year = None

# groupby type to use for averaging over all years (e.g. "month" or "dayofyear")
ts_groupby = "month"


# ============================================================
# read SM datasets
# ============================================================

datapath = Path("../../../datasets")

bbox = {
    'region': 'irr',
    'min_lon': -8,
    'max_lon': -2,
    'min_lat': 38,
    'max_lat': 40.5,
}

smap_1km_dir = f'{datapath}/HR_ref_SM/SMAP_1km_ssm_d'
filenames = glob.glob(smap_1km_dir + f"/*.nc")
smap_1km = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby('time')
smap_1km = preprocess.spatial_masking_to_bbox(smap_1km, bbox).compute()
smap_1km['time'] = smap_1km['time'].astype('datetime64[D]')

cci_sm_1km_dir = f'{version_dir}/datasets/high_res_no_rescaling'
filenames = glob.glob(cci_sm_1km_dir + f"/*.nc")
cci_sm_1km = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby('time')
cci_sm_1km = preprocess.spatial_masking_to_bbox(cci_sm_1km, bbox).compute()

#smap_1km, cgls_1km, cci_sm_1km = xr.align(smap_1km, cgls_1km, cci_sm_1km, join='inner', exclude=["lat", "lon"])


# ============================================================
# Dataset and shapefile definitions
# ============================================================

datasets = {
    "CCI SM 1km": {
        "ds": cci_sm_1km,
        "var": "sm_high_res",
        "unit": r"m$^3$/m$^3$",
        "vmin": 0.05,
        "vmax": 0.30,
        "ylim": (0, 0.5),
    },
    "SMAP 1km": {
        "ds": smap_1km,
        "var": "sm",
        "unit": r"m$^3$/m$^3$",
        "vmin": 0.05,
        "vmax": 0.30,
        "ylim": (0, 0.5),
    },
}

areas = {
    "Spain 1": {
        "irr": shapefile_dir / "spain_1_irr.shp",
        "rain": shapefile_dir / "spain_1_rain.shp",
    },
    "Spain 2": {
        "irr": shapefile_dir / "spain_2_irr.shp",
        "rain": shapefile_dir / "spain_2_rain.shp",
    },
    "Spain 3": {
        "irr": shapefile_dir / "spain_3_irr.shp",
        "rain": shapefile_dir / "spain_3_rain.shp",
    },
}


# ============================================================
# Helper functions
# ============================================================

def read_shape(path, fallback_crs="EPSG:4326"):
    """Read shapefile and convert to EPSG:4326."""
    gdf = gpd.read_file(path)

    if gdf.crs is None:
        print(f"Warning: {path} has no CRS defined.")
        print(f"Bounds are: {gdf.total_bounds}")
        print(f"Assuming {fallback_crs}.")
        gdf = gdf.set_crs(fallback_crs)

    return gdf.to_crs("EPSG:4326")


def get_square_area_extent(gdf_irr, gdf_rain, buffer_frac=map_buffer_frac):
    """
    Get a square extent centered around both shapefiles,
    with extra space around the shapes.
    """
    bounds_irr = gdf_irr.total_bounds
    bounds_rain = gdf_rain.total_bounds

    min_lon = min(bounds_irr[0], bounds_rain[0])
    min_lat = min(bounds_irr[1], bounds_rain[1])
    max_lon = max(bounds_irr[2], bounds_rain[2])
    max_lat = max(bounds_irr[3], bounds_rain[3])

    center_lon = (min_lon + max_lon) / 2
    center_lat = (min_lat + max_lat) / 2

    width = max_lon - min_lon
    height = max_lat - min_lat

    side = max(width, height)
    side = side * (1 + buffer_frac)

    # fallback for very small polygons
    side = max(side, 0.1)

    return [
        center_lon - side / 2,
        center_lon + side / 2,
        center_lat - side / 2,
        center_lat + side / 2,
    ]


def subset_to_extent(da, extent):
    """Subset DataArray to lon/lat extent, independent of coordinate order."""
    min_lon, max_lon, min_lat, max_lat = extent

    lat_slice = (
        slice(min_lat, max_lat)
        if da["lat"][0] < da["lat"][-1]
        else slice(max_lat, min_lat)
    )

    lon_slice = (
        slice(min_lon, max_lon)
        if da["lon"][0] < da["lon"][-1]
        else slice(max_lon, min_lon)
    )

    return da.sel(lat=lat_slice, lon=lon_slice)


def summer_mean(da):
    """Mean soil moisture over all June–August timesteps."""
    da_summer = da.sel(time=da["time"].dt.month.isin([6, 7, 8]))
    return da_summer.mean("time", skipna=True)


def polygon_mean_timeseries(da, gdf):
    """Extract spatial average time series inside polygon(s)."""
    mask = regionmask.mask_geopandas(
        gdf,
        lon_or_obj=da["lon"],
        lat=da["lat"],
    )

    ts = da.where(mask.notnull()).mean(dim=("lat", "lon"), skipna=True)
    return ts


def average_yearly_timeseries(ts):
    """
    Convert a daily/multi-year time series into an average yearly cycle.

    Result has 12 values: average January, average February, ..., average December.
    """
    return ts.groupby(f"time.{ts_groupby}").mean("time", skipna=True)


def shade_summer_months(ax, color="orange", alpha=0.15):
    """Highlight June–August in an average yearly cycle plot."""
    if ts_groupby == "month":
        ax.axvspan(6, 8, color=color, alpha=alpha, linewidth=0)
    else:
        ax.axvspan(152, 243, color=color, alpha=alpha, linewidth=0)


# ============================================================
# Read shapefiles and determine square extents
# ============================================================

area_shapes = {}

for area_name, paths in areas.items():
    gdf_irr = read_shape(paths["irr"])
    gdf_rain = read_shape(paths["rain"])

    extent = get_square_area_extent(gdf_irr, gdf_rain, buffer_frac=map_buffer_frac)

    area_shapes[area_name] = {
        "irr": gdf_irr,
        "rain": gdf_rain,
        "extent": extent,
    }


# ============================================================
# Figure 1: Summer mean spatial maps
# ============================================================

product_names = list(datasets.keys())
area_names = list(areas.keys())

fig, axes = plt.subplots(
    nrows=len(product_names),
    ncols=len(area_names),
    figsize=(12, 7),
    subplot_kw={"projection": ccrs.PlateCarree()},
    constrained_layout=True,
)

for col, area_name in enumerate(area_names):
    gdf_irr = area_shapes[area_name]["irr"]
    gdf_rain = area_shapes[area_name]["rain"]
    extent = area_shapes[area_name]["extent"]

    for row, dataset_name in enumerate(product_names):
        ax = axes[row, col]

        ds_info = datasets[dataset_name]
        da = ds_info["ds"][ds_info["var"]]

        da_mean = summer_mean(da)
        da_plot = subset_to_extent(da_mean, extent)

        im = ax.pcolormesh(
            da_plot["lon"],
            da_plot["lat"],
            da_plot,
            transform=ccrs.PlateCarree(),
            shading="auto",
            cmap="GnBu",
            vmin=ds_info["vmin"],
            vmax=ds_info["vmax"],
        )

        gdf_irr.boundary.plot(
            ax=ax,
            edgecolor="red",
            linewidth=1.5,
            transform=ccrs.PlateCarree(),
            label="Irrigated",
        )

        gdf_rain.boundary.plot(
            ax=ax,
            edgecolor="black",
            linewidth=1.5,
            transform=ccrs.PlateCarree(),
            label="Rainfed",
        )

        ax.set_extent(extent, crs=ccrs.PlateCarree())
        ax.set_box_aspect(1)

        ax.set_xticks([])
        ax.set_yticks([])

        if row == 0:
            ax.set_title(area_name)

        if col == 0:
            ax.text(
                -0.14,
                0.5,
                f"{dataset_name}",
                va="center",
                ha="center",
                rotation=90,
                transform=ax.transAxes,
                fontsize=12,
                fontweight="bold",
            )

        cbar = fig.colorbar(im, ax=ax, shrink=0.75)
        cbar.set_label(f"SM [{ds_info['unit']}]")

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=2,
    frameon=False,
    bbox_to_anchor=(0.5, 1.04),
)

fig.savefig(map_figure_file, dpi=300, bbox_inches="tight")
plt.show()


# ============================================================
# Figure 2: Average yearly polygon-average time series
# ============================================================

fig, axes = plt.subplots(
    nrows=len(product_names),
    ncols=len(area_names),
    figsize=(13, 7),
    sharex=True,
    constrained_layout=True,
)

months = np.arange(1, 13)
month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

for col, area_name in enumerate(area_names):
    gdf_irr = area_shapes[area_name]["irr"]
    gdf_rain = area_shapes[area_name]["rain"]
    extent = area_shapes[area_name]["extent"]

    for row, dataset_name in enumerate(product_names):
        ax = axes[row, col]

        ds_info = datasets[dataset_name]
        da = ds_info["ds"][ds_info["var"]]

        da_sub = subset_to_extent(da, extent)

        ts_irr = polygon_mean_timeseries(da_sub, gdf_irr)
        ts_rain = polygon_mean_timeseries(da_sub, gdf_rain)

        if ts_year is None:
            n_irr = ts_irr.count().item()
            n_rain = ts_rain.count().item()

            ts_irr_yearly = average_yearly_timeseries(ts_irr)
            ts_rain_yearly = average_yearly_timeseries(ts_rain)
        else:
            ts_irr = ts_irr.sel(time=ts_irr["time"].dt.year == ts_year)
            ts_rain = ts_rain.sel(time=ts_rain["time"].dt.year == ts_year)

            n_irr = ts_irr.count().item()
            n_rain = ts_rain.count().item()

            ts_irr_yearly = average_yearly_timeseries(ts_irr)
            ts_rain_yearly = average_yearly_timeseries(ts_rain)

        shade_summer_months(ax)

        ax.plot(
            ts_irr_yearly[ts_groupby],
            ts_irr_yearly,
            label="Irrigated",
            linewidth=1.8,
            color="red",
        )

        ax.plot(
            ts_rain_yearly[ts_groupby],
            ts_rain_yearly,
            label="Rainfed",
            linewidth=1.8,
            color="black",
        )

        ax.text(
            0.02,
            0.95,
            f"N irr = {n_irr}\nN rain = {n_rain}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8,
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"),
        )

        ax.set_ylim(ds_info["ylim"])
        ax.grid(alpha=0.3)

        if row == 0:
            ax.set_title(area_name)

        if col == 0:
            ax.set_ylabel(f"{dataset_name}\nSM [{ds_info['unit']}]", fontweight="bold")

        if row == len(product_names) - 1:
            ax.set_xlabel(ts_groupby)

        if row == 0 and col == 0:
            ax.legend()

fig.savefig(timeseries_figure_file, dpi=300, bbox_inches="tight")
plt.show()