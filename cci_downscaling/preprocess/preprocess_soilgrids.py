import os
from pathlib import Path
import xarray as xr
from cci_downscaling.preprocess import preprocess
import rioxarray

data_path = os.path.join("../..", "datasets")


def fill_missing_values(spatial_res):
    soilgrids_path = os.path.join(data_path, "SOIL")
    dem = xr.open_dataset(Path(f'{data_path}/CopDEM/dem_{spatial_res}.nc'))['Band1']

    for name in ['clay', 'sand', 'soc']:
        sg = xr.open_dataset(Path(f'{soilgrids_path}/{name}/{name}_{spatial_res}.nc'))
        sg_interp = sg.interpolate_na(dim='lon', max_gap=1, method='linear')
        sg_interp.to_netcdf(Path(f'{soilgrids_path}/{name}/{name}_{spatial_res}_interp.nc'))


def preprocess_soil_properties_1():
    dem = xr.open_dataset(Path(f'{data_path}/CopDEM/dem_medium_res.nc'))

    soilgrids_path = Path(f'{data_path}/SOIL/NEW')
    clay_xr = rioxarray.open_rasterio(soilgrids_path / "CLYPPT_M_sl1_250m_ll.tif")
    sand_xr = rioxarray.open_rasterio(soilgrids_path / "SNDPPT_M_sl1_250m_ll.tif")
    oc_xr = rioxarray.open_rasterio(soilgrids_path / "ORCDRC_M_sl1_250m_ll.tif")

    clay_xr = clay_xr.rename({'x': 'lon', 'y': 'lat'})
    sand_xr = sand_xr.rename({'x': 'lon', 'y': 'lat'})
    oc_xr = oc_xr.rename({'x': 'lon', 'y': 'lat'})

    clay_xr_cropped = preprocess.spatial_masking(clay_xr, dem)
    sand_xr_cropped = preprocess.spatial_masking(sand_xr, dem)
    oc_xr_cropped = preprocess.spatial_masking(oc_xr, dem)

    clay_xr_cropped.to_netcdf(soilgrids_path / 'clay_cropped.nc')
    sand_xr_cropped.to_netcdf(soilgrids_path / 'sand_cropped.nc')
    oc_xr_cropped.to_netcdf(soilgrids_path / 'oc_cropped.nc')


def rename_vars():
    soilgrids_path = Path(f'{data_path}/SOIL/NEW')

    clay_xr_cropped = xr.open_dataset(soilgrids_path / 'clay_cropped.nc')
    sand_xr_cropped = xr.open_dataset(soilgrids_path / 'sand_cropped.nc')
    oc_xr_cropped = xr.open_dataset(soilgrids_path / 'oc_cropped.nc')


def main():
    spatial_res = 'medium_res'
    rename_vars()


if __name__ == '__main__':
    main()
