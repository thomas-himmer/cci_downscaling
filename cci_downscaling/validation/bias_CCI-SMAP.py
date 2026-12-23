import glob
import os
import xarray as xr

from cci_downscaling.preprocess import preprocess


bbox = {
    'region': 'Iberia',
    'min_lon': -10,
    'max_lon': 4,
    'min_lat': 36,
    'max_lat': 44
}

# ------------------------------------------------------------------
# Load data
# ------------------------------------------------------------------

datapath = os.path.join("../../..", "datasets")
file_pattern = "*"

version_dir = '../../../results/Iberia_v9-2_MR_1km'
spatial_res = 'high_res_no_rescaling'
var_name = 'sm_high_res'

# SMAP 1 km
data_dir = f'{datapath}/HR_ref_SM/SMAP_1km_ssm_d'
filenames = glob.glob(data_dir + f"/{file_pattern}.nc")

smap_1km = xr.open_mfdataset(
    filenames,
    concat_dim="time",
    combine="nested"
).sortby('time')

smap_1km = preprocess.spatial_masking_to_bbox(smap_1km, bbox)
smap_1km['time'] = smap_1km['time'].astype('datetime64[D]')


# CCI 1 km
data_dir = f'{version_dir}/datasets/{spatial_res}'
filenames = glob.glob(data_dir + f"/{file_pattern}.nc")

cci_1km = xr.open_mfdataset(
    filenames,
    concat_dim="time",
    combine="nested"
).sortby('time')

cci_1km = preprocess.spatial_masking_to_bbox(cci_1km, bbox)


# ------------------------------------------------------------------
# Select variables
# ------------------------------------------------------------------

cci = cci_1km[var_name]

# Change this if the SMAP variable has a different name
smap = smap_1km["sm"]


# ------------------------------------------------------------------
# Align spatially and temporally
# ------------------------------------------------------------------

# Interpolate SMAP to the CCI grid if coordinates are not exactly identical
smap = smap.interp(
    lat=cci.lat,
    lon=cci.lon,
    method="nearest"
)

cci, smap = xr.align(
    cci,
    smap,
    join="inner"
)


# ------------------------------------------------------------------
# Calculate bias: CCI - SMAP
# ------------------------------------------------------------------

bias = cci - smap


# ------------------------------------------------------------------
# Mean bias for each calendar month
# ------------------------------------------------------------------

monthly_bias = bias.groupby("time.month").mean(
    dim=("time", "lat", "lon"),
    skipna=True
)


# ------------------------------------------------------------------
# Print results
# ------------------------------------------------------------------

month_names = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

print("Monthly mean bias (CCI 1 km - SMAP 1 km):")

for month, value in zip(month_names, monthly_bias.values):
    print(f"{month:9s}: {value:.4f} m³/m³")


print("\nMinimum monthly bias:")
min_month_idx = int(monthly_bias.argmin().values)
print(
    f"{month_names[min_month_idx]}: "
    f"{monthly_bias.values[min_month_idx]:.4f} m³/m³"
)

print("\nMaximum monthly bias:")
max_month_idx = int(monthly_bias.argmax().values)
print(
    f"{month_names[max_month_idx]}: "
    f"{monthly_bias.values[max_month_idx]:.4f} m³/m³"
)