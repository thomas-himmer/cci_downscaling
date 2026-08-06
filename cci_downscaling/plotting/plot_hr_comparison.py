import glob
import os

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import seaborn as sns
import cartopy.crs as ccrs
import geopandas as gpd
import xarray as xr
from pathlib import Path

from cci_downscaling.preprocess import preprocess

datapath = os.path.join("../../..", "datasets")


def plot_HR_comparison_CCI_CGLS_SMAP(
    version_dir,
    spatial_res,
    var_name,
    subregion1_bbox,
    subregion2_bbox,
):
    bbox = {
        'region': 'Iberia',
        'min_lon': -10,
        'max_lon': 4,
        'min_lat': 36,
        'max_lat': 44
    }

    file_pattern = "*-08-*"

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    data_dir = f'{datapath}/HR_ref_SM/SMAP_1km_ssm_d'
    filenames = glob.glob(data_dir + f"/{file_pattern}.nc")
    smap_1km = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby('time')
    smap_1km = preprocess.spatial_masking_to_bbox(smap_1km, bbox)
    smap_1km['time'] = smap_1km['time'].astype('datetime64[D]')

    data_dir = f'{datapath}/HR_ref_SM/CGLS_SSM1km'
    filenames = glob.glob(data_dir + f"/{file_pattern}.nc")
    cgls_1km = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby('time')
    cgls_1km = preprocess.spatial_masking_to_bbox(cgls_1km, bbox)

    data_dir = f'{version_dir}/datasets/{spatial_res}'
    filenames = glob.glob(data_dir + f"/{file_pattern}.nc")
    cci_sm_high = xr.open_mfdataset(filenames, concat_dim="time", combine="nested").sortby('time')
    cci_sm_high = preprocess.spatial_masking_to_bbox(cci_sm_high, bbox)

    smap_1km, cgls_1km, cci_sm_high = xr.align(
        smap_1km,
        cgls_1km,
        cci_sm_high,
        join='inner',
        exclude=["lat", "lon"]
    )

    smap_1km_mean = smap_1km['sm'].mean(dim='time').compute()
    cgls_1km_mean = cgls_1km['sm'].mean(dim='time').compute()
    cci_sm_high_mean = cci_sm_high[var_name].mean(dim='time').compute()

    # ------------------------------------------------------------------
    # Helper functions
    # ------------------------------------------------------------------
    def subset_to_bbox(data, bbox_):
        return data.where(
            (data.lon >= bbox_['min_lon']) &
            (data.lon <= bbox_['max_lon']) &
            (data.lat >= bbox_['min_lat']) &
            (data.lat <= bbox_['max_lat']),
            drop=True
        )

    def add_subplot_annotation(ax, annotation_str, color="coral"):
        ax.text(
            0.01,
            1.02,
            annotation_str,
            transform=ax.transAxes,
            fontsize=14,
            fontweight='bold',
            color=color,
            va='bottom',
            ha='left',
            clip_on=False
        )

    def set_colored_border(ax, color, linewidth=2.0):
        ax.spines["geo"].set_edgecolor(color)
        ax.spines["geo"].set_linewidth(linewidth)

    def add_bbox_rectangle(ax, bbox_, label, edgecolor):
        rect = Rectangle(
            (bbox_['min_lon'], bbox_['min_lat']),
            bbox_['max_lon'] - bbox_['min_lon'],
            bbox_['max_lat'] - bbox_['min_lat'],
            linewidth=1.5,
            edgecolor=edgecolor,
            facecolor='none',
            transform=ccrs.PlateCarree(),
            zorder=5
        )
        ax.add_patch(rect)

        ax.text(
            bbox_['min_lon'],
            bbox_['max_lat'],
            label,
            transform=ccrs.PlateCarree(),
            fontsize=12,
            fontweight='bold',
            color=edgecolor,
            ha='left',
            va='bottom',
            zorder=6
        )

    def add_shape_boundary(ax):
        gdf.boundary.plot(
            ax=ax,
            edgecolor='red',
            linewidth=0.8,
            alpha=0.8,
            transform=ccrs.PlateCarree(),
            zorder=4
        )

    def plot_data(
        ax,
        data,
        title,
        annotation_str,
        plot_bbox,
        vmin,
        vmax,
        cmap="GnBu",
        left_labels=False,
        bottom_labels=False,
        annotation_color="coral"
    ):
        im = ax.pcolormesh(
            data.lon,
            data.lat,
            data,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            transform=ccrs.PlateCarree()
        )

        ax.set_extent(
            [
                plot_bbox['min_lon'],
                plot_bbox['max_lon'],
                plot_bbox['min_lat'],
                plot_bbox['max_lat']
            ],
            crs=ccrs.PlateCarree()
        )

        ax.coastlines()
        ax.set_title(title)

        gls = ax.gridlines(
            draw_labels=True,
            xlocs=list(range(int(plot_bbox['min_lon']) + 1, int(plot_bbox['max_lon']))),
            ylocs=list(range(int(plot_bbox['min_lat']) + 1, int(plot_bbox['max_lat']))),
            color="grey",
            linewidth=0.5,
            alpha=0.5,
            linestyle='--'
        )

        gls.top_labels = False
        gls.right_labels = False
        gls.left_labels = left_labels
        gls.bottom_labels = bottom_labels
        gls.xlabel_style = {'size': 10}
        gls.ylabel_style = {'size': 10}

        add_subplot_annotation(ax, annotation_str, color=annotation_color)

        return im

    # ------------------------------------------------------------------
    # Prepare subsets
    # ------------------------------------------------------------------
    datasets_full = [
        cci_sm_high_mean,
        smap_1km_mean,
        cgls_1km_mean
    ]

    datasets_sub1 = [subset_to_bbox(ds, subregion1_bbox) for ds in datasets_full]
    datasets_sub2 = [subset_to_bbox(ds, subregion2_bbox) for ds in datasets_full]

    titles = [
        "CCI SM 1km",
        "SMAP 1km",
        "CGLS 1km"
    ]

    row1_annotations = ["a)", "b)", "c)"]
    row2_annotations = ["d)", "e)", "f)"]
    row3_annotations = ["g)", "h)", "i)"]

    # For the rectangle labels in the first row
    subregion1_rect_labels = ["d)", "e)", "f)"]
    subregion2_rect_labels = ["g)", "h)", "i)"]

    # ------------------------------------------------------------------
    # Load shapefile
    # ------------------------------------------------------------------
    shp_path = '../../../validation/irrigation_ebro/shapefiles/ir_area_EBRO.shp'
    gdf = gpd.read_file(shp_path)

    if gdf.crs is not None:
        gdf = gdf.to_crs("EPSG:4326")

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------
    sns.set_theme(font_scale=1.1)

    fig, axes = plt.subplots(
        nrows=3,
        ncols=3,
        figsize=(15, 11),
        subplot_kw={"projection": ccrs.PlateCarree()},
        constrained_layout=True
    )
    fig.tight_layout(h_pad=7, w_pad=1)

    # Colormap limits
    vmin_sm, vmax_sm = 0.1, 0.3
    ticks_sm = [0.1, 0.2, 0.3]

    vmin_cgls, vmax_cgls = 20, 80
    ticks_cgls = [20, 40, 60, 80]

    ims = []

    # ------------------------------------------------------------------
    # Row 1: full Iberia bbox + rectangles
    # ------------------------------------------------------------------
    for col in range(3):
        if col < 2:
            vmin, vmax = vmin_sm, vmax_sm
        else:
            vmin, vmax = vmin_cgls, vmax_cgls

        im = plot_data(
            axes[0, col],
            datasets_full[col],
            titles[col],
            row1_annotations[col],
            bbox,
            vmin,
            vmax,
            left_labels=(col==0),
            bottom_labels=True,
            annotation_color="black"
        )

        add_bbox_rectangle(
            axes[0, col],
            subregion1_bbox,
            subregion1_rect_labels[col],
            edgecolor="coral"
        )

        add_bbox_rectangle(
            axes[0, col],
            subregion2_bbox,
            subregion2_rect_labels[col],
            edgecolor="gold"
        )

        ims.append(im)

    # ------------------------------------------------------------------
    # Row 2: zoom into subregion 1
    # ------------------------------------------------------------------
    for col in range(3):
        if col < 2:
            vmin, vmax = vmin_sm, vmax_sm
        else:
            vmin, vmax = vmin_cgls, vmax_cgls

        im = plot_data(
            axes[1, col],
            datasets_sub1[col],
            titles[col],
            row2_annotations[col],
            subregion1_bbox,
            vmin,
            vmax,
            left_labels=False,
            bottom_labels=False,
            annotation_color="coral"
        )

        add_shape_boundary(axes[1, col])

        set_colored_border(axes[1, col], color="coral", linewidth=2.0)

    # ------------------------------------------------------------------
    # Row 3: zoom into subregion 2
    # ------------------------------------------------------------------
    for col in range(3):
        if col < 2:
            vmin, vmax = vmin_sm, vmax_sm
        else:
            vmin, vmax = vmin_cgls, vmax_cgls

        im = plot_data(
            axes[2, col],
            datasets_sub2[col],
            titles[col],
            row3_annotations[col],
            subregion2_bbox,
            vmin,
            vmax,
            left_labels=False,
            bottom_labels=False,
            annotation_color="gold"
        )

        set_colored_border(axes[2, col], color="gold", linewidth=2.0)

    # ------------------------------------------------------------------
    # Colorbars: one per column
    # ------------------------------------------------------------------
    fig.colorbar(
        ims[0],
        ax=axes[:, 0],
        orientation="horizontal",
        fraction=0.05,
        pad=0.04,
        shrink=0.8,
        label="SM [m³/m³]",
        ticks=ticks_sm
    )

    fig.colorbar(
        ims[1],
        ax=axes[:, 1],
        orientation="horizontal",
        fraction=0.05,
        pad=0.04,
        shrink=0.8,
        label="SM [m³/m³]",
        ticks=ticks_sm
    )

    fig.colorbar(
        ims[2],
        ax=axes[:, 2],
        orientation="horizontal",
        fraction=0.05,
        pad=0.04,
        shrink=0.8,
        label="SM [% saturation]",
        ticks=ticks_cgls
    )

    output_dir = Path(f"{version_dir}/plots/HR_comparison/composite")
    output_dir.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output_dir / f"mean_sm_{bbox['region']}_subregions_{file_pattern.replace('*', '')}+shape.png",
        bbox_inches="tight",
        dpi=750
    )

    plt.show()


def main():
    version_dir = '../../../results/Iberia_v9-2_MR_1km'
    spatial_res = 'high_res_no_rescaling'
    var_name = 'sm_high_res'

    subregion1_bbox = {
        "region": "subregion_1",
        'min_lon': -3,
        'max_lon': 2,
        'min_lat': 40,
        'max_lat': 43
    }

    subregion2_bbox = {
        "region": "subregion_2",
        'min_lon': -7,
        'max_lon': -2,
        'min_lat': 36,
        'max_lat': 39.5
    }

    plot_HR_comparison_CCI_CGLS_SMAP(
        version_dir=version_dir,
        spatial_res=spatial_res,
        var_name=var_name,
        subregion1_bbox=subregion1_bbox,
        subregion2_bbox=subregion2_bbox
    )


if __name__ == '__main__':
    main()