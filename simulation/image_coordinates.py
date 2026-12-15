"""Image-pixel and angular-coordinate transformations for lensing simulations."""

from typing import Tuple

import numpy as np

from simulation.sources import ImageSource


def image_plane_grid(
    resolution: int,
    field_of_view_rad: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return image-plane angular grids (theta_x, theta_y) and angular pixel scale.

    Pixel columns increase toward +x; image rows increase downward while theta_y
    increases upward. The grid is centered on the optical axis.
    """
    if isinstance(resolution, bool) or not isinstance(resolution, (int, np.integer)):
        raise TypeError("resolution must be an integer.")
    if resolution < 1:
        raise ValueError("resolution must be >= 1.")
    fov = float(field_of_view_rad)
    if not np.isfinite(fov) or fov <= 0.0:
        raise ValueError("field_of_view_rad must be finite and > 0.")

    pixel_scale = fov / resolution
    center = (resolution - 1.0) / 2.0
    columns = (np.arange(resolution, dtype=np.float64) - center) * pixel_scale
    rows = -(np.arange(resolution, dtype=np.float64) - center) * pixel_scale
    theta_x, theta_y = np.meshgrid(columns, rows)
    return theta_x, theta_y, pixel_scale


def angular_to_source_pixels(
    beta_x_rad: np.ndarray,
    beta_y_rad: np.ndarray,
    source: ImageSource,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert source-plane angular coordinates to (column, row) image coordinates."""
    if not isinstance(source, ImageSource):
        raise TypeError("source must be an ImageSource.")
    beta_x, beta_y = np.broadcast_arrays(
        np.asarray(beta_x_rad, dtype=np.float64),
        np.asarray(beta_y_rad, dtype=np.float64),
    )
    center_x, center_y = source.angular_center()
    col_center = (source.width - 1.0) / 2.0
    row_center = (source.height - 1.0) / 2.0
    columns = col_center + (beta_x - center_x) / source.pixel_scale_x_rad
    rows = row_center - (beta_y - center_y) / source.pixel_scale_y_rad
    return columns, rows


def bilinear_sample(
    image: np.ndarray,
    columns: np.ndarray,
    rows: np.ndarray,
    *,
    outside_value: float = 0.0,
) -> np.ndarray:
    """Sample a 2D image with bilinear interpolation; out-of-bounds samples are zero."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError("image must be a non-empty 2D array.")
    col, row = np.broadcast_arrays(
        np.asarray(columns, dtype=np.float64),
        np.asarray(rows, dtype=np.float64),
    )
    outside = float(outside_value)
    if not np.isfinite(outside):
        raise ValueError("outside_value must be finite.")

    h, w = arr.shape
    valid = (
        np.isfinite(col) & np.isfinite(row)
        & (col >= 0.0) & (col <= w - 1.0)
        & (row >= 0.0) & (row <= h - 1.0)
    )
    result = np.full(col.shape, outside, dtype=np.float64)
    if not np.any(valid):
        return result

    c = col[valid]
    r = row[valid]
    c0 = np.floor(c).astype(np.intp)
    r0 = np.floor(r).astype(np.intp)
    c1 = np.minimum(c0 + 1, w - 1)
    r1 = np.minimum(r0 + 1, h - 1)
    dc = c - c0
    dr = r - r0

    sampled = (
        arr[r0, c0] * (1.0 - dc) * (1.0 - dr)
        + arr[r0, c1] * dc * (1.0 - dr)
        + arr[r1, c0] * (1.0 - dc) * dr
        + arr[r1, c1] * dc * dr
    )
    result[valid] = sampled
    return result
