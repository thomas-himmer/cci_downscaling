import glob
import matplotlib.pyplot as plt
import seaborn as sns
import cartopy.crs as ccrs
import xarray as xr
from pathlib import Path


def plot_xr(data_dir, output_dir, col_name, file_name=None):
    if file_name:
        data = xr.open_dataset(data_dir / file_name)
    else:
        filenames = glob.glob(data_dir + "/*.nc")
        data = xr.open_mfdataset(filenames, concat_dim="time", combine="nested")

    fig, ax = plt.subplots(1, 1, subplot_kw=dict(projection=ccrs.PlateCarree()))

    data[col_name].isel(time=-1).plot(ax=ax, transform=ccrs.PlateCarree())

    ax.coastlines()
    # ax.gridlines(draw_labels=True)    // lat/lon labels
    fig.tight_layout()
    fig.savefig(output_dir / f"{ax.get_title()}.png", dpi=750)


def plot_sm_results():
    spatial_res = 'medium_res'
    version_dir = '../results/v0_test'
    data_dir = f'{version_dir}/datasets/{spatial_res}'
    output_dir = Path(f'{version_dir}/plots/sm/{spatial_res}')
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_xr(data_dir, output_dir, f'sm_{spatial_res}')


def plot_nc():
    data_dir = Path('../datasets/ESA_CCI_SM_GAPFILLED')
    output_dir = data_dir

    plot_xr(data_dir, output_dir, 'sm', 'esa_cci_sm_gapfilled.nc')


def main():
    sns.set_theme()
    plot_nc()


if __name__ == '__main__':
    main()
