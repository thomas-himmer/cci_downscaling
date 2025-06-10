import xarray as xr
from pathlib import Path
from cci_downscaling.preprocess import preprocess

datapath = Path("../../../datasets/ESA_CCI_SM_GAPFILLED")


def coarsen_sm():
    # coarsen CCI SM to 1.25 degree resolution for C2M training
    cci025_xr = xr.open_dataset(datapath / "esa_cci_sm_gapfilled.nc")
    cci125_xr = preprocess.coarsen_by_factor_5(cci025_xr)
    cci125_xr.to_netcdf(datapath / "esa_cci_sm_gapfilled_coarse.nc")


def preprocess_sm_anomalies():
    # Define base directory and target years
    base_dir = Path(r"M:\Projects\CCIplus_Soil_Moisture\07_data\ESA_CCI_SM_v09.1_GAPFILLED\COMBINED\gapfill_abs\07_ts2img")
    years = range(2014, 2021)

    # Build a list of all NetCDF file paths
    nc_files = []
    for year in years:
        year_dir = base_dir / str(year)
        pattern = "ESACCI-SOILMOISTURE-L3S-SSMV-COMBINED_GAPFILLED-*-fv09.1r1.nc"
        nc_files.extend(sorted(year_dir.glob(pattern)))

    # Open all NetCDF files as a single xarray dataset
    ds = xr.open_mfdataset(nc_files, combine='by_coords')

    # Extract 'sm_anomaly' variable
    sm_anomaly = ds['sm_anomaly']

    bbox = {
        'region': 'Europe',
        'min_lon': -11,
        'max_lon': 40,
        'min_lat': 35,
        'max_lat': 72
    }
    sm_anomaly_cropped = preprocess.spatial_masking_to_bbox(sm_anomaly, bbox)

    # Save to NetCDF
    sm_anomaly_cropped.to_netcdf(datapath / "esa_cci_sm_gapfilled_anomalies_2014-2020.nc")


def main():
    preprocess_sm_anomalies()


if __name__ == '__main__':
    main()
