import xarray as xr
import os
from cci_downscaling.preprocess import preprocess

datapath = os.path.join("../../..", "datasets")


def coarsen_sm():
    # coarsen CCI SM to 1.25 degree resolution for C2M training
    cci025_xr = xr.open_dataset(os.path.join(datapath, "ESA_CCI_SM_GAPFILLED", "esa_cci_sm_gapfilled.nc"))
    cci125_xr = preprocess.coarsen_by_factor_5(cci025_xr)
    cci125_xr.to_netcdf(os.path.join(datapath, "ESA_CCI_SM_GAPFILLED", "esa_cci_sm_gapfilled_coarse.nc"))


def main():
    coarsen_sm()


if __name__ == '__main__':
    main()
