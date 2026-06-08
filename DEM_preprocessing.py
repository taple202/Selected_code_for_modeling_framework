from pathlib import Path

import numpy as np
import openpyxl
import rasterio
from rasterio.warp import Resampling, reproject
from scipy.ndimage import gaussian_filter


def reproject_dem_to_mask(dem_path, mask_path):
    """
    将 DEM 重投影到道路mask
    """
    with rasterio.open(mask_path) as mask_src:
        mask = mask_src.read(1)
        profile = mask_src.profile.copy()

        with rasterio.open(dem_path) as dem_src:
            dem_reprojected = np.full(mask_src.shape, np.nan, dtype=np.float32)

            reproject(
                source=dem_src.read(1).astype(np.float32),
                destination=dem_reprojected,
                src_transform=dem_src.transform,
                src_crs=dem_src.crs,
                src_nodata=dem_src.nodata,
                dst_transform=mask_src.transform,
                dst_crs=mask_src.crs,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )

    return dem_reprojected, mask, profile


def nan_gaussian_filter(arr, sigma):
    """
    NaN-aware Gaussian filter.
    """
    valid = ~np.isnan(arr)

    arr_fill = np.where(valid, arr, 0)
    weight = valid.astype(np.float32)

    smooth_arr = gaussian_filter(arr_fill, sigma=sigma)
    smooth_weight = gaussian_filter(weight, sigma=sigma)

    result = np.divide(
        smooth_arr,
        smooth_weight,
        out=np.full_like(smooth_arr, np.nan),
        where=smooth_weight > 0,
    )

    return result


def find_column_indexes(header_row):
    header_map = {
        str(value).strip().lower(): index
        for index, value in enumerate(header_row)
        if value is not None
    }

    if X_COLUMN_NAME not in header_map or Y_COLUMN_NAME not in header_map:
        raise ValueError("Excel must contain 'x' and 'y' columns in the first row.")

    return header_map[X_COLUMN_NAME], header_map[Y_COLUMN_NAME]


def sample_value(src, x, y):
    sample = next(src.sample([(float(x), float(y))]))[0]
    nodata = src.nodata
    if nodata is not None and sample == nodata:
        return None
    return float(sample)


def sample_gaussian_elevations(input_xlsx, gaussian_tif, output_xlsx):
    workbook = openpyxl.load_workbook(input_xlsx)
    worksheet = workbook[workbook.sheetnames[0]]

    header = [cell.value for cell in worksheet[1]]
    x_col_idx, y_col_idx = find_column_indexes(header)

    gaussian_col_idx = len(header) + 1
    worksheet.cell(row=1, column=gaussian_col_idx, value=GAUSSIAN_ELEVATION_COLUMN_NAME)

    with rasterio.open(gaussian_tif) as gaussian_src:
        for row_index in range(2, worksheet.max_row + 1):
            x = worksheet.cell(row=row_index, column=x_col_idx + 1).value
            y = worksheet.cell(row=row_index, column=y_col_idx + 1).value

            if x is None or y is None:
                worksheet.cell(row=row_index, column=gaussian_col_idx, value=None)
                continue

            gaussian_elevation = sample_value(gaussian_src, x, y)
            worksheet.cell(row=row_index, column=gaussian_col_idx, value=gaussian_elevation)

    workbook.save(output_xlsx)


# ======================
# 输入数据
# ======================

dem_path = r"D:\zeyu\dem.tif"
mask_path = r"D:\zeyu\mask.tif"

out_smooth_path = r"D:\zeyu\jiujiangsite\newroad_dem_gaussian_best.tif"
out_residual_path = r"D:\zeyu\jiujiangsite\newroad_dem_gaussian_residual_best.tif"

input_xlsx = Path(r"D:\zeyu\junction.xlsx")
output_xlsx = Path(r"D:\zeyu\jiujiangsite\newjunction_with_gaussian_elevation.xlsx")

sigma = 3


use_mask_greater_than_zero = True
mask_value = 1

X_COLUMN_NAME = "x"
Y_COLUMN_NAME = "y"
GAUSSIAN_ELEVATION_COLUMN_NAME = "gaussian_elevation"


def main():
    # ======================
    # 1. DEM 重投影重采样到 mask
    # ======================
    dem, mask, profile = reproject_dem_to_mask(dem_path, mask_path)
    print(profile)
    print("DEM shape:", dem.shape)
    print("Mask shape:", mask.shape)
    print("Mask unique values:", np.unique(mask))

    if use_mask_greater_than_zero:
        road_area = mask > 0
    else:
        road_area = mask == mask_value

    print("Road pixel count:", np.sum(road_area))

    if np.sum(road_area) == 0:
        raise ValueError("道路 mask 没有有效像元，请检查 mask_value 或 mask 值。")

    # ======================
    # 2. 提取道路 DEM
    # ======================
    road_dem = dem.copy()
    road_dem[~road_area] = np.nan

    if np.sum(~np.isnan(road_dem)) == 0:
        raise ValueError("道路区域内没有有效 DEM 高程，请检查 DEM 和 mask 是否重叠。")

    # ======================
    # 3.  sigma=3 统计 residual
    # ======================
    smooth = nan_gaussian_filter(road_dem, sigma=sigma)
    smooth[~road_area] = np.nan

    residual = np.abs(road_dem - smooth)
    valid_residual = residual[road_area & ~np.isnan(residual)]

    mean_res = np.mean(valid_residual)
    median_res = np.median(valid_residual)
    p95_res = np.percentile(valid_residual, 95)
    max_res = np.max(valid_residual)

    print(
        f"sigma={sigma}: "
        f"mean={mean_res:.3f} m, "
        f"median={median_res:.3f} m, "
        f"p95={p95_res:.3f} m, "
        f"max={max_res:.3f} m"
    )

    # ======================
    # 4. 输出高斯滤波dem
    # ======================
    profile.update(
        dtype=rasterio.float32,
        nodata=-9999,
        compress="lzw",
    )

    smooth_out = smooth.copy()
    residual_out = residual.copy()

    smooth_out[np.isnan(smooth_out)] = -9999
    residual_out[np.isnan(residual_out)] = -9999

    with rasterio.open(out_smooth_path, "w", **profile) as dst:
        dst.write(smooth_out.astype(np.float32), 1)

    with rasterio.open(out_residual_path, "w", **profile) as dst:
        dst.write(residual_out.astype(np.float32), 1)

    print("Saved:")
    print(out_smooth_path)
    print(out_residual_path)

    # ======================
    # 5. 从 dem 提取 junction 高程
    # ======================
    sample_gaussian_elevations(input_xlsx, out_smooth_path, output_xlsx)
    print(output_xlsx)


if __name__ == "__main__":
    main()
