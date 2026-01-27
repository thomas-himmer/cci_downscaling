import glob
from pathlib import Path

import xarray as xr
import matplotlib.pyplot as plt

from cci_downscaling.plotting import plot
from cci_downscaling.preprocess import preprocess

import seaborn as sns


# ----------------------------------------------------------------------------------------------------------------------
# extracts timeseries for a 0.25° CCI pixel and all corresponding downscaled 0.01° pixels
# plots the surrounding area and the extracted pixels and the two timeseries
# ----------------------------------------------------------------------------------------------------------------------


# bbox for coarse 0.25° pixel where timeseries are extracted
bbox = {
    'min_lon': -4,
    'max_lon': -3.75,
    'min_lat': 37.75,
    'max_lat': 38
}

results_path = '../../../results'
version = 'Spain_south_irr_v1'
spatial_res = 'high_res_no_rescaling'
var_name = 'sm_high_res'

data_dir = f'{results_path}/{version}/datasets/{spatial_res}'
filenames = glob.glob(data_dir + f"/*.nc")
ds_all = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby('time')
ds = preprocess.spatial_masking_to_bbox(ds_all, bbox)

cci_sm = xr.open_dataset('../../../datasets/ESA_CCI_SM_GAPFILLED/esa_cci_sm_v9-1_gapfilled_combined.nc')
cci_sm_masked = preprocess.spatial_masking_to_bbox(cci_sm, bbox)['sm']
cci_lat, cci_lon = cci_sm_masked.lat.values[0], cci_sm_masked.lon.values[0]

out_dir = Path(f'{results_path}/{version}/plots/Timeseries/per_pixel/{cci_lat}_{cci_lon}')
out_dir.mkdir(parents=True, exist_ok=True)

# plot extracted hr pixels
da = ds[var_name].mean(dim='time')
plot(da, out_dir, f'bbox_{spatial_res}', None, 'extracted pixels')

bbox_area = {
    'min_lon': bbox['min_lon'] - 1,
    'max_lon': bbox['max_lon'] + 1,
    'min_lat': bbox['min_lat'] - 1,
    'max_lat': bbox['max_lat'] + 1,
}

# plot surrounding area to see where the pixel(s) have been extracted:
cci_sm_area = preprocess.spatial_masking_to_bbox(cci_sm, bbox_area)['sm']
plot(cci_sm_area.mean(dim='time'), out_dir, f'area_cci', None, 'extracted pixel cci',
     plot_lat_lon_location={'lat': cci_lat, 'lon': cci_lon})

hr_sm_area = preprocess.spatial_masking_to_bbox(ds_all[var_name], bbox_area)
plot(hr_sm_area.mean(dim='time'), out_dir, f'area_{spatial_res}', None, f'extracted pixels {spatial_res}',
     plot_lat_lon_location={'lat': cci_lat, 'lon': cci_lon})

# extract ts
cci_sm_ts = cci_sm_masked.mean(dim=['lat', 'lon'])
hr_ts = ds[var_name].mean(dim=['lat', 'lon'])

# align time series to overlapping data
cci_sm_ts, hr_ts = xr.align(cci_sm_ts, hr_ts, join="inner")

fig, ax = plt.subplots(figsize=(9, 3))
sns.set_theme()

# plot downscaled SM
plt.plot(hr_ts.time, hr_ts, label='Downscaled', color='cornflowerblue', linewidth=0.7)

# plot original SM
plt.plot(cci_sm_ts.time, cci_sm_ts, label='CCI', color='mediumseagreen', linewidth=0.7)

# Adding labels and title
plt.ylabel('SM [m³/m³]')
plt.title(f'Timeseries for bbox', fontweight='bold')
plt.legend()
plt.grid(True)

fig.savefig(out_dir / f"ts_bbox.png", bbox_inches='tight', dpi=750)