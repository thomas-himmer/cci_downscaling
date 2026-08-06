from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LongitudeFormatter, LatitudeFormatter


# ============================================================
# Settings
# ============================================================

input_file = Path(
    "../../../validation/ISMN/qa4sm_results/0-CCI_MR_1km.sm_with_1-SMAP_1km_ssm_d.sm.nc"
)

output_file = Path(
    "../../../plots/qa4sm/pearson_r_CCI_MR_1km_SMAP_1km.png"
)

var_name = "R_between_0-CCI_MR_1km_and_1-SMAP_1km_ssm_d"


# ============================================================
# Read dataset and convert 1D point data to DataFrame
# ============================================================

with xr.open_dataset(input_file) as ds:
    df = pd.DataFrame({
        "lat": np.asarray(ds["lat"]).ravel(),
        "lon": np.asarray(ds["lon"]).ravel(),
        "r": np.asarray(ds[var_name]).ravel(),
    })

# Clean data
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["lat", "lon", "r"])

# Keep only valid Pearson correlation values
df = df[df["r"].between(-1, 1)]

# If duplicate lat/lon pairs exist, average them
r_grid = (
    df.groupby(["lat", "lon"])["r"]
    .mean()
    .to_xarray()
    .sortby("lat")
    .sortby("lon")
)


# ============================================================
# Plot style
# ============================================================

sns.set_theme()


# ============================================================
# Create figure
# ============================================================

fig = plt.figure(figsize=(8.2, 5.2))
ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())

ax.coastlines(linewidth=0.8)

# Plot data
mesh = ax.pcolormesh(
    r_grid["lon"],
    r_grid["lat"],
    r_grid,
    transform=ccrs.PlateCarree(),
    cmap="RdYlBu",          # red = negative, blue = positive
    vmin=-1, vmax=1,
    shading="auto",
    zorder=1,
    rasterized=True
)

gl1 = ax.gridlines(
            crs=ccrs.PlateCarree(),
            draw_labels=True,
            color="0.7",
            linewidth=0.5,
            linestyle="--",
            alpha=0.5,
            x_inline=False,
            y_inline=False
        )

gl1.top_labels = False
gl1.right_labels = False
gl1.left_labels = True
gl1.bottom_labels = True
gl1.xlabel_style = {"size": 9}
gl1.ylabel_style = {"size": 9}

# Title
ax.set_title("Pearson R between CCI SM 1km and SMAP 1km", pad=12)

cbar1 = plt.colorbar(
            mesh,
            ax=ax,
            orientation="horizontal",
            extend="both",
            fraction=0.1,
            pad=0.1,
            shrink=0.8,
            aspect=25
        )

cbar1.set_label(
    r"Pearson R [-]"
)

# Save
fig.savefig(output_file, dpi=600, bbox_inches="tight")

plt.show()

print(f"Saved figure to: {output_file.resolve()}")