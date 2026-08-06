from pathlib import Path

import numpy as np
import xarray as xr
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import seaborn as sns

import cartopy.crs as ccrs
import cartopy.feature as cfeature

from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter


# ============================================================
# User settings
# ============================================================

DATA_DIR = Path("../../../plots/collage_plot_data")
SHAPE_DIR = DATA_DIR / "shapefiles"
OUTFILE = DATA_DIR / "composite_iberia_5panel.png"

# Shapefiles to overlay in subplot (4)
shape_files = [
    "ir_area_EBRO.shp",
    "spain_1_irr.shp",
    "spain_1_rain.shp",
    "spain_2_irr.shp",
    "spain_2_rain.shp",
    "spain_3_irr.shp",
    "spain_3_rain.shp",
]

# QA4SM file for ISMN station locations
qa_file = DATA_DIR / "qa4sm_CCI10km_CCI1km_CGLS_SMAP_temporal.nc"
qa_metric = "R_between_0-ISMN_and_1-CCI_MR_1km"


# ============================================================
# Helper functions
# ============================================================


def get_lon_lat_names(da):
    """Guess lon/lat coordinate names."""
    lon_candidates = ["lon", "longitude", "x"]
    lat_candidates = ["lat", "latitude", "y"]

    lon_name = next((c for c in da.coords if c.lower() in lon_candidates), None)
    lat_name = next((c for c in da.coords if c.lower() in lat_candidates), None)

    if lon_name is None or lat_name is None:
        raise ValueError("Could not identify lon/lat coordinate names.")

    return lon_name, lat_name


def squeeze_2d(da):
    """Drop singleton dimensions and return 2D DataArray."""
    da = da.squeeze(drop=True)
    if da.ndim != 2:
        raise ValueError(f"Expected 2D data after squeeze, got shape {da.shape}")
    return da


def add_base_map(ax, extent, show_lon=False, show_lat=False, gl_col="gray"):
    ax.set_extent(extent, crs=ccrs.PlateCarree())

    ax.coastlines(resolution="10m", linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, linewidth=0.6)

    # Good tick spacing for Iberia
    lon_ticks = np.arange(-9, 4, 3)
    lat_ticks = np.arange(36, 46, 2)

    ax.set_xticks(lon_ticks, crs=ccrs.PlateCarree())
    ax.set_yticks(lat_ticks, crs=ccrs.PlateCarree())

    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
    ax.yaxis.set_major_formatter(LatitudeFormatter())

    if not show_lon:
        ax.set_xticklabels([])
    if not show_lat:
        ax.set_yticklabels([])

    ax.tick_params(labelsize=9)

    ax.gridlines(
        xlocs=lon_ticks,
        ylocs=lat_ticks,
        draw_labels=False,
        linewidth=0.4,
        color=gl_col,
        alpha=0.35,
        linestyle="--",
    )


def plot_da(
    ax, fig, da, title, cmap, extent,
    cbar_label=None,
    vmin=None, vmax=None, norm=None,
    show_lon=False, show_lat=False,
):
    da = squeeze_2d(da)
    lon_name, lat_name = get_lon_lat_names(da)

    im = ax.pcolormesh(
        da[lon_name].values,
        da[lat_name].values,
        da.values,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        norm=norm,
        shading="auto",
        transform=ccrs.PlateCarree(),
    )

    add_base_map(ax, extent, show_lon=show_lon, show_lat=show_lat)
    ax.set_title(title, fontsize=13, pad=10)

    if cbar_label is not None:
        cax = inset_axes(
            ax,
            width="75%",
            height="5%",
            loc="lower center",
            bbox_to_anchor=(0.0, -0.22, 1.0, 1.0),
            bbox_transform=ax.transAxes,
            borderpad=0,
        )

        cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
        cbar.set_label(cbar_label, fontsize=9, labelpad=4)
        cbar.ax.tick_params(labelsize=8)

    return im


def annotate_panel(ax, label):
    ax.text(
        0.01, 1.02, label,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        ha="left",
        va="bottom"
    )


# ============================================================
# Styling
# ============================================================

sns.set_theme()


# ============================================================
# Load datasets
# ============================================================

sm_ds = xr.open_dataset(DATA_DIR / "august_mean_SM.nc")
lst_ds = xr.open_dataset(DATA_DIR / "august_mean_LST.nc")
ndvi_ds = xr.open_dataset(DATA_DIR / "august_mean_NDVI.nc")
irr_ds = xr.open_dataset(DATA_DIR / "irrigated_surface_Iberia.nc")

sm_da = squeeze_2d(sm_ds["sm"])
lst_da = squeeze_2d(lst_ds["lst"])
ndvi_da = squeeze_2d(ndvi_ds["ndvi"])
irr_da = squeeze_2d(irr_ds["irrigated_surface_pct"])

lc_ds = xr.open_dataset(DATA_DIR / "lc_resamp10_majority.nc")
lc_da = lc_ds["lc_2019"].squeeze(drop=True)

# Ensure consistent dimension order if possible
if "lat" in lc_da.dims and "lon" in lc_da.dims:
    lc_da = lc_da.transpose("lat", "lon")

lc_lon = lc_ds["lon"].values
lc_lat = lc_ds["lat"].values


# Common extent from SM
lon_name, lat_name = get_lon_lat_names(sm_da)
extent = [
    float(sm_da[lon_name].min()),
    float(sm_da[lon_name].max()),
    float(sm_da[lat_name].min()),
    float(sm_da[lat_name].max()),
]


# ============================================================
# ISMN station locations from QA4SM file
# ============================================================

qa_ds = xr.open_dataset(qa_file)

station_lon = qa_ds["lon"].values
station_lat = qa_ds["lat"].values


# ============================================================
# Figure layout
# ============================================================

fig = plt.figure(figsize=(12, 6))

gs = GridSpec(
    2, 6,
    figure=fig,
    wspace=0.25,
    hspace=0.55
)

proj = ccrs.PlateCarree()

# First row: 3 equal-size panels
ax1 = fig.add_subplot(gs[0, 0:2], projection=proj)
ax2 = fig.add_subplot(gs[0, 2:4], projection=proj)
ax3 = fig.add_subplot(gs[0, 4:6], projection=proj)

# Second row: 2 equal-size panels, aligned below a) and b)
ax4 = fig.add_subplot(gs[1, 0:2], projection=proj)
ax5 = fig.add_subplot(gs[1, 2:4], projection=proj)


plot_da(
    ax1, fig, sm_da,
    title="Soil Moisture (0.1°)",
    cmap="GnBu",
    extent=extent,
    cbar_label="SM [m³/m³]",
    vmin=0,
    vmax=float(np.nanpercentile(sm_da.values, 98)),
    show_lon=True,
    show_lat=True,
)
annotate_panel(ax1, "a)")


plot_da(
    ax2, fig, lst_da,
    title="LST (0.01°)",
    cmap="RdYlBu_r",
    extent=extent,
    cbar_label="LST [°C]",
    vmin=float(np.nanpercentile(lst_da.values, 2)),
    vmax=float(np.nanpercentile(lst_da.values, 98)),
    show_lon=True,
    show_lat=False,
)
annotate_panel(ax2, "b)")


plot_da(
    ax3, fig, ndvi_da,
    title="NDVI (0.01°)",
    cmap="YlGn",
    extent=extent,
    cbar_label="NDVI [-]",
    vmin=0,
    vmax=1,
    show_lon=True,
    show_lat=False,
)
annotate_panel(ax3, "c)")


plot_da(
    ax4, fig, irr_da,
    title="Irrigated Surface (0.1°)",
    cmap="YlOrBr",
    extent=extent,
    cbar_label="Irrigated surface [%]",
    vmin=0,
    vmax=100,
    show_lon=True,
    show_lat=True,
)
annotate_panel(ax4, "d)")

for shp_name in shape_files:
    shp_path = SHAPE_DIR / shp_name
    gdf = gpd.read_file(shp_path)

    if gdf.crs is not None:
        gdf = gdf.to_crs(epsg=4326)

    if "_irr" in shp_name:
        edgecolor = "lime"
        lw = 1.0
    elif "_rain" in shp_name:
        edgecolor = "blue"
        lw = 1.0
    else:
        edgecolor = "lime"   # for ir_area_EBRO.shp
        lw = 0.6

    ax4.add_geometries(
        gdf.geometry,
        crs=ccrs.PlateCarree(),
        facecolor="none",
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=4,
    )

shape_legend = [
    Line2D([0], [0], color="lime", lw=1.2, label="irrigated shape"),
    Line2D([0], [0], color="blue", lw=1.2, label="rainfed shape"),
]
ax4.legend(handles=shape_legend, loc="lower right", fontsize=8, frameon=True)


# ============================================================
# Plot (5) Landcover + ISMN stations
# ============================================================

# Landcover class codes and labels
lc_values = np.array([20, 40, 50, 60, 70, 80, 122])

lc_labels = [
    "Herbaceous",
    "Cropland",
    "Urban",
    "Bare_soil",
    "Ice",
    "Water",
    "Forest",
]

# Convert original LC codes to 0, 1, 2, ...
code_to_idx = {code: i for i, code in enumerate(lc_values)}

lc_idx = xr.full_like(lc_da, fill_value=np.nan, dtype=float)

for code, idx in code_to_idx.items():
    lc_idx = xr.where(lc_da == code, idx, lc_idx)

# Colors in same order as lc_labels
lc_colors = [
    "#a6d96a",  # Herbaceous
    "#e6ab02",  # Cropland
    "#d95f02",  # Urban
    "#c2a477",  # Bare soil
    "#d9f0ff",  # Ice
    "#1f78b4",  # Water
    "#1b9e77",  # Forest
]

lc_cmap = mcolors.ListedColormap(lc_colors)

lc_norm = mcolors.BoundaryNorm(
    boundaries=np.arange(-0.5, len(lc_values) + 0.5, 1),
    ncolors=lc_cmap.N,
)

ax5.pcolormesh(
    lc_lon,
    lc_lat,
    lc_idx.values,
    cmap=lc_cmap,
    norm=lc_norm,
    shading="auto",
    transform=ccrs.PlateCarree(),
)

add_base_map(ax5, extent, show_lon=True, show_lat=False, gl_col="lightgray")

ax5.set_title("Land Cover (0.01°)", fontsize=13, pad=10)
annotate_panel(ax5, "e)")

# Plot ISMN station locations
ax5.scatter(
    station_lon,
    station_lat,
    s=15,
    c="black",
    edgecolor="white",
    linewidth=0.4,
    marker="o",
    transform=ccrs.PlateCarree(),
    zorder=5,
)

# ------------------------------------------------------------
# Split landcover legend into training, masking, and stations
# ------------------------------------------------------------

# Define which classes belong to which group
training_classes = ["Cropland", "Forest", "Herbaceous"]
masking_classes = ["Water", "Urban"]

lc_color_dict = dict(zip(lc_labels, lc_colors))

def lc_patch(class_name, label=None):
    return Patch(
        facecolor=lc_color_dict[class_name],
        edgecolor="black",
        label=label if label is not None else class_name.replace("_", " ")
    )

training_handles = [
    lc_patch(name) for name in training_classes
]

masking_handles = [
    lc_patch(name) for name in masking_classes
]

station_handle = Line2D(
    [0], [0],
    marker="o",
    color="w",
    label="ISMN stations (N=60)",
    markerfacecolor="black",
    markeredgecolor="white",
    markersize=7,
    linewidth=0
)

# Legend 1: training classes
leg1 = ax5.legend(
    handles=training_handles,
    title="Training classes",
    loc="upper left",
    bbox_to_anchor=(1.1, 1.00),
    frameon=True,
    fontsize=9,
    title_fontsize=10,
    alignment="left",
)
ax5.add_artist(leg1)

# Legend 2: masking classes
leg2 = ax5.legend(
    handles=masking_handles,
    title="Masking classes",
    loc="upper left",
    bbox_to_anchor=(1.1, 0.50),
    frameon=True,
    fontsize=9,
    title_fontsize=10,
    alignment="left",
)
ax5.add_artist(leg2)

# Legend 3: ISMN stations
leg3 = ax5.legend(
    handles=[station_handle],
    title="Validation data",
    loc="upper left",
    bbox_to_anchor=(1.51, 1.00),
    frameon=True,
    fontsize=9,
    title_fontsize=10
)


# ============================================================
# Save / show
# ============================================================

plt.savefig(OUTFILE, dpi=750, bbox_inches="tight")
plt.show()