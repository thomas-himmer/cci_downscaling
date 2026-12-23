from pathlib import Path

import numpy as np
import xarray as xr


# ============================================================
# Settings
# ============================================================

# Folder containing daily CLMS SSM files
INPUT_DIR = Path(
    "../../../datasets/HR_ref_SM/CGLS_SSM1km"
)

# Porosity map on the exact CLMS grid
POROSITY_FILE = Path(
    "../../../datasets/HR_ref_SM/soilgrids_porosity_CLMS_grid.nc"
)

# Output folder
OUTPUT_DIR = Path(
    "../../../datasets/HR_ref_SM/CLMS_SSM_1km_volumetric"
)

# Input/output variable names
SSM_VAR = "sm"
OUTPUT_VAR = "sm"

FILE_PATTERN = "*.nc"


# ============================================================
# Helpers
# ============================================================

def standardize_coords(ds):
    """
    Rename latitude/longitude coordinates to lat/lon if needed.
    """
    rename = {}

    if "latitude" in ds.coords:
        rename["latitude"] = "lat"

    if "longitude" in ds.coords:
        rename["longitude"] = "lon"

    if rename:
        ds = ds.rename(rename)

    return ds


def check_grid_match(ssm, porosity):
    """
    Check that CLMS and porosity use the same spatial grid.
    """

    if ssm.sizes["lat"] != porosity.sizes["lat"]:
        raise ValueError(
            "Latitude dimensions of CLMS and porosity do not match."
        )

    if ssm.sizes["lon"] != porosity.sizes["lon"]:
        raise ValueError(
            "Longitude dimensions of CLMS and porosity do not match."
        )

    if not np.allclose(
        ssm["lat"].values,
        porosity["lat"].values,
    ):
        raise ValueError(
            "Latitude coordinates of CLMS and porosity do not match."
        )

    if not np.allclose(
        ssm["lon"].values,
        porosity["lon"].values,
    ):
        raise ValueError(
            "Longitude coordinates of CLMS and porosity do not match."
        )


# ============================================================
# Convert one file
# ============================================================

def convert_file(filename, porosity, output_dir):
    """
    Convert CLMS SSM from percent saturation to volumetric
    soil moisture:

        theta_v = (SSM / 100) * porosity
    """

    print(f"Processing: {filename.name}")

    with xr.open_dataset(
        filename,
        decode_cf=True,
        mask_and_scale=True,
    ) as ds:

        ds = standardize_coords(ds)

        if SSM_VAR not in ds:
            raise KeyError(
                f"Variable '{SSM_VAR}' not found in {filename}"
            )

        ssm = ds[SSM_VAR].astype("float32")

        # Retain/add the time dimension from the source dataset
        ssm = ssm.expand_dims(time=ds["time"])

        # ------------------------------------------------------
        # Verify grid
        # ------------------------------------------------------

        check_grid_match(
            ssm,
            porosity,
        )

        # ------------------------------------------------------
        # Mask invalid CLMS values
        # ------------------------------------------------------
        #
        # After CF decoding, valid SSM values are expected
        # between 0 and 100 % saturation.
        #

        ssm = ssm.where(
            (ssm >= 0.0) & (ssm <= 100.0)
        )

        # ------------------------------------------------------
        # Convert to volumetric soil moisture
        # ------------------------------------------------------

        sm_vol = (
            (ssm / 100.0) * porosity
        ).astype("float32")

        sm_vol.name = OUTPUT_VAR

        sm_vol.attrs = {
            "long_name": (
                "CLMS Sentinel-1 surface soil moisture "
                "converted to volumetric soil moisture"
            ),
            "units": "m3 m-3",
            "conversion": (
                "theta_v = (SSM_percent / 100) * porosity"
            ),
            "porosity_source": (
                "SoilGrids 1000 m bdod, "
                "0-5 cm mean prediction"
            ),
            "particle_density_assumption": "2.65 g cm-3",
        }

        # Preserve grid mapping reference if present
        if "grid_mapping" in ds[SSM_VAR].attrs:
            sm_vol.attrs["grid_mapping"] = (
                ds[SSM_VAR].attrs["grid_mapping"]
            )

        # ------------------------------------------------------
        # Create output dataset
        # ------------------------------------------------------

        out_ds = sm_vol.to_dataset(
            name=OUTPUT_VAR
        )

        # Copy CRS/grid-mapping variables if present
        for var in ("crs", "spatial_ref"):
            if var in ds:
                out_ds[var] = ds[var]

        # Preserve useful global attributes from input
        out_ds.attrs = ds.attrs.copy()

        out_ds.attrs.update({
            "title": (
                "CLMS Sentinel-1 surface soil moisture "
                "converted to volumetric units"
            ),
            "conversion": (
                "theta_v = (SSM_percent / 100) * porosity"
            ),
            "porosity_source": (
                "SoilGrids aggregated 1000 m bulk density, "
                "0-5 cm mean prediction"
            ),
        })

        # ------------------------------------------------------
        # Save using exactly the same filename
        # ------------------------------------------------------

        output_file = output_dir / filename.name

        encoding = {
            OUTPUT_VAR: {
                "dtype": "float32",
                "zlib": True,
                "complevel": 4,
                "_FillValue": np.float32(-9999.0),
            }
        }

        out_ds.to_netcdf(
            output_file,
            engine="netcdf4",
            encoding=encoding,
        )

    print(f"  Saved: {output_file}")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ----------------------------------------------------------
    # Find daily CLMS files
    # ----------------------------------------------------------

    files = sorted(
        INPUT_DIR.glob(FILE_PATTERN)
    )

    if not files:
        raise FileNotFoundError(
            f"No '{FILE_PATTERN}' files found in {INPUT_DIR}"
        )

    print(f"Found {len(files)} CLMS files.")

    # ----------------------------------------------------------
    # Load static porosity map once
    # ----------------------------------------------------------

    with xr.open_dataset(POROSITY_FILE) as ds_por:

        ds_por = standardize_coords(ds_por)

        if "porosity" not in ds_por:
            raise KeyError(
                f"'porosity' not found in {POROSITY_FILE}"
            )

        porosity = (
            ds_por["porosity"]
            .astype("float32")
            .load()
        )

    print(
        "Porosity range:",
        float(porosity.min()),
        "-",
        float(porosity.max()),
    )

    # ----------------------------------------------------------
    # Convert all daily files
    # ----------------------------------------------------------

    for filename in files:
        convert_file(
            filename,
            porosity,
            OUTPUT_DIR,
        )

    print("\nFinished.")