import xarray as xr
from pathlib import Path
from cci_downscaling.preprocess import preprocess

datapath = Path("../../../datasets/ESA_CCI_SM_GAPFILLED")


def coarsen_sm():
    # coarsen CCI SM to 1.25 degree resolution for C2M training
    cci025_xr = xr.open_dataset(datapath / "esa_cci_sm_gapfilled.nc")
    cci125_xr = preprocess.coarsen_by_factor_5(cci025_xr)
    cci125_xr.to_netcdf(datapath / "esa_cci_sm_gapfilled_coarse.nc")


def preprocess_sm_original_images():
    # Define base directory and target years
    base_dir = Path(r"M:\Datapool\ESA_CCI_SM\01_raw\ESA_CCI_SM_v09.2\combined_0.1deg")
    years = range(2014, 2021)

    # Build a list of all NetCDF file paths
    nc_files = []
    for year in years:
        year_dir = base_dir / str(year)
        pattern = "ESACCI-SOILMOISTURE-L3S-MR-COMBINED-*-fv9.2.nc"
        nc_files.extend(sorted(year_dir.glob(pattern)))

    # Open all NetCDF files as a single xarray dataset
    ds = xr.open_mfdataset(nc_files, combine='by_coords')

    # Extract variable, e.g. 'sm' or 'sm_anomaly'
    sm_var = ds['sm']

    bbox = {
        'region': 'Mediterranean',
        'min_lon': -10,
        'max_lon': 20,
        'min_lat': 36,
        'max_lat': 46
    }
    sm_var_cropped = preprocess.spatial_masking_to_bbox(sm_var, bbox)

    # Save to NetCDF
    sm_var_cropped.to_netcdf(datapath / "esa_cci_sm_v9-2_MR_combined.nc")


def main():
    preprocess_sm_original_images()


if __name__ == '__main__':
    main()
