import xarray as xr
import os

from cci_downscaling.preprocess import preprocess

# datapath
datapath = os.path.join("..", "datasets")

cci025_xr = xr.open_dataset(os.path.join(datapath, "ESA_CCI_SM_GAPFILLED", "esa_cci_sm_gapfilled.nc"))
cci125_xr = preprocess.coarsen_cci(cci025_xr)
cci125_xr.to_netcdf(os.path.join(datapath, "ESA_CCI_SM_GAPFILLED", "esa_cci_sm_gapfilled_coarse.nc"))
