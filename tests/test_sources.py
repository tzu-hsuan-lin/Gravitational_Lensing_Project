"""Tests for background source handling (built-in, synthetic, uploaded, and multi-point sources)."""

import io
import math
import numpy as np
from PIL import Image
import pytest

from physics.constants import ARCSEC_TO_RAD, LIGHT_YEAR
from simulation.sources import (
    ImageSource,
    PointSource,
    PointSourceCollection,
    SyntheticSourceType,
    create_builtin_point_source,
    create_builtin_synthetic_source,
    generate_synthetic_source_array,
    load_uploaded_source_image,
)


def _encode_image_bytes(pil_img: Image.Image, fmt: str) -> io.BytesIO:
    buf = io.BytesIO()
    pil_img.save(buf, format=fmt)
    buf.seek(0)
    return buf


def test_point_source_unit_conversion_angular_position_and_validation():
    """Verify PointSource converts ly to m, computes beta_{s,j} and D_{ls,j}, and validates bounds."""
    d_l_m = 1.0e9 * LIGHT_YEAR
    src = PointSource.from_user_units(
        x_ly=1.5e4,
        y_ly=-2.0e4,
        distance_ly=2.5e9,
        relative_brightness=0.75,
        label="Quasar A",
    )

    np.testing.assert_allclose(src.x_m, 1.5e4 * LIGHT_YEAR, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(src.y_m, -2.0e4 * LIGHT_YEAR, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(src.distance_m, 2.5e9 * LIGHT_YEAR, rtol=1e-15, atol=0.0)
    assert src.relative_brightness == 0.75

    bx, by = src.angular_position()
    np.testing.assert_allclose(bx, 1.5e4 / 2.5e9, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(by, -2.0e4 / 2.5e9, rtol=1e-15, atol=0.0)

    d_ls = src.lens_to_source_distance(d_l_m)
    np.testing.assert_allclose(d_ls, 1.5e9 * LIGHT_YEAR, rtol=1e-15, atol=0.0)

    # Boundary brightness values 0.0 and 1.0 are valid
    PointSource.from_user_units(0.0, 0.0, 2.0e9, relative_brightness=0.0).validate(d_l_m)
    PointSource.from_user_units(0.0, 0.0, 2.0e9, relative_brightness=1.0).validate(d_l_m)

    # Invalid brightness, distance <= D_l, and non-finite inputs
    for bad_b in (-0.01, 1.01, np.nan, np.inf):
        with pytest.raises(ValueError):
            PointSource.from_user_units(0.0, 0.0, 2.0e9, relative_brightness=bad_b)

    with pytest.raises(ValueError):
        PointSource.from_user_units(0.0, 0.0, 1.0e9).validate(d_l_m)  # D_s == D_l
    with pytest.raises(ValueError):
        PointSource.from_user_units(0.0, 0.0, 0.5e9).validate(d_l_m)  # D_s < D_l
    with pytest.raises(ValueError):
        PointSource.from_user_units(np.nan, 0.0, 2.0e9)


def test_builtin_point_source_uses_point_source_collection():
    """Verify built-in single point source returns a 1-element PointSourceCollection."""
    collection = create_builtin_point_source(x_ly=100.0, y_ly=-50.0, distance_ly=3.0e9)
    assert isinstance(collection, PointSourceCollection)
    assert collection.num_sources == 1
    assert len(collection) == 1
    src = collection.sources[0]
    np.testing.assert_allclose(src.x_m, 100.0 * LIGHT_YEAR, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(src.y_m, -50.0 * LIGHT_YEAR, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(src.distance_m, 3.0e9 * LIGHT_YEAR, rtol=1e-15, atol=0.0)
    assert src.relative_brightness == 1.0


def test_point_source_collection_dynamic_add_remove_update_and_independent_metadata():
    """Verify dynamic management and independent positions, distances, and brightnesses."""
    d_l_m = 1.0e9 * LIGHT_YEAR
    collection = PointSourceCollection.from_user_units(
        [
            {"x_ly": 0.0, "y_ly": 0.0, "distance_ly": 2.0e9, "relative_brightness": 1.0, "label": "S1"},
            {"x_ly": 500.0, "y_ly": -300.0, "distance_ly": 4.0e9, "relative_brightness": 0.4, "label": "S2"},
        ]
    )
    assert collection.num_sources == 2

    collection.add_source_user_units(
        x_ly=-200.0, y_ly=400.0, distance_ly=6.0e9, relative_brightness=0.0, label="S3"
    )
    assert collection.num_sources == 3

    # Updating S1 distance does not change S2 or S3
    new_s1_d_m = 2.5e9 * LIGHT_YEAR
    collection.update_source(0, distance_m=new_s1_d_m, relative_brightness=0.8)
    meta = collection.to_metadata(lens_distance_m=d_l_m)
    assert meta["num_sources"] == 3
    np.testing.assert_allclose(meta["sources"][0]["distance_ly"], 2.5e9, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(meta["sources"][0]["lens_to_source_distance_ly"], 1.5e9, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(meta["sources"][1]["distance_ly"], 4.0e9, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(meta["sources"][1]["lens_to_source_distance_ly"], 3.0e9, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(meta["sources"][2]["distance_ly"], 6.0e9, rtol=1e-15, atol=0.0)
    assert meta["sources"][0]["relative_brightness"] == 0.8
    assert meta["sources"][1]["relative_brightness"] == 0.4
    assert meta["sources"][2]["relative_brightness"] == 0.0

    # Removing down to 1 source works; removing the last remaining source is rejected
    collection.remove_source(1)
    collection.remove_source(1)
    assert collection.num_sources == 1
    with pytest.raises(ValueError):
        collection.remove_source(0)
    with pytest.raises(IndexError):
        collection.remove_source(3)
    with pytest.raises(ValueError):
        PointSourceCollection([])

    # Validation fails if any source in the collection is at or in front of D_l
    collection.add_source_user_units(0.0, 0.0, distance_ly=0.8e9)
    with pytest.raises(ValueError):
        collection.validate(lens_distance_m=d_l_m)


@pytest.mark.parametrize(
    "source_type",
    [
        SyntheticSourceType.CIRCULAR,
        SyntheticSourceType.ELLIPTICAL,
        SyntheticSourceType.MULTIPLE_SPOTS,
        SyntheticSourceType.GALAXY,
    ],
)
def test_builtin_synthetic_sources_properties_and_image_source_wrapping(source_type):
    """Verify all built-in synthetic sources produce normalized 2D arrays and valid ImageSource objects."""
    arr = generate_synthetic_source_array(source_type, resolution=65)
    assert arr.shape == (65, 65)
    assert arr.dtype == np.float64
    assert np.all(np.isfinite(arr))
    assert float(np.min(arr)) >= 0.0
    np.testing.assert_allclose(float(np.max(arr)), 1.0, rtol=1e-15, atol=0.0)

    if source_type is SyntheticSourceType.CIRCULAR:
        np.testing.assert_allclose(arr, arr[::-1, :], rtol=1e-14, atol=0.0)
        np.testing.assert_allclose(arr, arr[:, ::-1], rtol=1e-14, atol=0.0)
        np.testing.assert_allclose(arr, arr.T, rtol=1e-14, atol=0.0)

    img_src = create_builtin_synthetic_source(
        source_type,
        resolution=64,
        center_x_ly=100.0,
        center_y_ly=-200.0,
        distance_ly=2.0e9,
        angular_size_arcsec=4.0,
    )
    assert isinstance(img_src, ImageSource)
    assert img_src.shape == (64, 64)
    fov_x, fov_y = img_src.angular_fov()
    np.testing.assert_allclose(fov_x, 4.0 * ARCSEC_TO_RAD, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(fov_y, 4.0 * ARCSEC_TO_RAD, rtol=1e-14, atol=0.0)
    bx, by = img_src.angular_center()
    np.testing.assert_allclose(bx, 100.0 / 2.0e9, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(by, -200.0 / 2.0e9, rtol=1e-15, atol=0.0)


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "TIFF"])
def test_load_uploaded_source_image_formats_and_normalization(fmt, tmp_path):
    """Verify PNG, JPEG, and TIFF uploads load as normalized 2D [0, 1] grayscale arrays."""
    rgb = np.zeros((30, 40, 3), dtype=np.uint8)
    rgb[10:20, 15:25, :] = 255  # Pure white rectangle
    pil_img = Image.fromarray(rgb, mode="RGB")

    ext = fmt.lower()
    file_path = tmp_path / f"source.{ext}"
    pil_img.save(file_path, format=fmt)

    loaded = load_uploaded_source_image(
        file_path,
        center_x_ly=-50.0,
        center_y_ly=25.0,
        distance_ly=3.0e9,
        angular_size_arcsec=8.0,
    )
    assert loaded.shape == (30, 40)
    assert loaded.image.dtype == np.float64
    assert float(np.min(loaded.image)) >= 0.0
    assert float(np.max(loaded.image)) <= 1.0
    # Center of white block should be ~1.0 (allowing slight JPEG compression tolerance)
    tol = 0.03 if fmt == "JPEG" else 1e-12
    np.testing.assert_allclose(loaded.image[15, 20], 1.0, rtol=0.0, atol=tol)
    np.testing.assert_allclose(loaded.image[0, 0], 0.0, rtol=0.0, atol=tol)
    assert loaded.metadata["original_format"] == fmt


def test_load_uploaded_rgba_image_handles_alpha_transparency():
    """Verify transparent RGBA pixels yield zero brightness and opaque white yields 1.0."""
    rgba = np.zeros((20, 20, 4), dtype=np.uint8)
    # Left half: white RGB with alpha=0 (fully transparent -> must become 0.0 brightness)
    rgba[:, :10, :3] = 255
    rgba[:, :10, 3] = 0
    # Right half: white RGB with alpha=255 (fully opaque -> 1.0 brightness)
    rgba[:, 10:15, :3] = 255
    rgba[:, 10:15, 3] = 255
    # Far right: pure red with ~50% alpha (128/255)
    rgba[:, 15:, 0] = 255
    rgba[:, 15:, 3] = 128

    buf = _encode_image_bytes(Image.fromarray(rgba, mode="RGBA"), "PNG")
    loaded = load_uploaded_source_image(
        buf,
        distance_ly=2.0e9,
        pixel_scale_arcsec=0.05,
        filename="alpha_test.png",
    )

    np.testing.assert_allclose(loaded.image[:, :10], 0.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(loaded.image[:, 10:15], 1.0, rtol=1e-12, atol=0.0)
    expected_semi = 0.299 * (128.0 / 255.0)
    np.testing.assert_allclose(loaded.image[:, 15:], expected_semi, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("width,height,angular_size", [(200, 100, 10.0), (80, 160, 8.0)])
def test_non_square_image_angular_size_uses_longer_dimension_and_preserves_aspect_ratio(
    width, height, angular_size
):
    """Verify scalar angular_size_arcsec spans the longer dimension and keeps square pixels."""
    arr = np.full((height, width), 128, dtype=np.uint8)
    buf = _encode_image_bytes(Image.fromarray(arr, mode="L"), "PNG")
    src = load_uploaded_source_image(
        buf,
        distance_ly=2.0e9,
        angular_size_arcsec=angular_size,
    )

    expected_scale_rad = (angular_size * ARCSEC_TO_RAD) / max(width, height)
    np.testing.assert_allclose(src.pixel_scale_x_rad, expected_scale_rad, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(src.pixel_scale_y_rad, expected_scale_rad, rtol=1e-15, atol=0.0)

    fov_x, fov_y = src.angular_fov()
    np.testing.assert_allclose(max(fov_x, fov_y), angular_size * ARCSEC_TO_RAD, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(fov_x / fov_y, width / height, rtol=1e-14, atol=0.0)


def test_uploaded_image_and_image_source_validation_errors(tmp_path):
    """Verify invalid formats, corrupt files, missing/ambiguous scales, and D_s <= D_l fail cleanly."""
    # Unsupported format (GIF)
    gif_buf = _encode_image_bytes(Image.new("L", (16, 16), color=100), "GIF")
    with pytest.raises(ValueError):
        load_uploaded_source_image(gif_buf, distance_ly=2.0e9, angular_size_arcsec=2.0)

    # Corrupt file bytes
    with pytest.raises(ValueError):
        load_uploaded_source_image(
            io.BytesIO(b"not a real image"),
            distance_ly=2.0e9,
            angular_size_arcsec=2.0,
        )

    # Missing file path
    with pytest.raises(FileNotFoundError):
        load_uploaded_source_image(
            tmp_path / "does_not_exist.png",
            distance_ly=2.0e9,
            angular_size_arcsec=2.0,
        )

    # Neither or both pixel_scale_arcsec and angular_size_arcsec provided
    png_buf = _encode_image_bytes(Image.new("L", (16, 16), color=100), "PNG")
    with pytest.raises(ValueError):
        load_uploaded_source_image(png_buf, distance_ly=2.0e9)
    with pytest.raises(ValueError):
        load_uploaded_source_image(
            png_buf,
            distance_ly=2.0e9,
            pixel_scale_arcsec=0.1,
            angular_size_arcsec=2.0,
        )

    # D_s <= D_l rejected by validate
    img_src = load_uploaded_source_image(png_buf, distance_ly=1.0e9, angular_size_arcsec=2.0)
    with pytest.raises(ValueError):
        img_src.validate(lens_distance_m=1.5e9 * LIGHT_YEAR)
    with pytest.raises(ValueError):
        img_src.validate(lens_distance_m=1.0e9 * LIGHT_YEAR)

    # 1D or negative-brightness ImageSource rejected
    with pytest.raises(ValueError):
        ImageSource(
            image=np.ones(10),
            center_x_m=0.0,
            center_y_m=0.0,
            distance_m=2.0e9 * LIGHT_YEAR,
            pixel_scale_x_rad=1e-6,
            pixel_scale_y_rad=1e-6,
        )
    with pytest.raises(ValueError):
        ImageSource(
            image=np.array([[-0.1, 0.5], [0.2, 0.3]]),
            center_x_m=0.0,
            center_y_m=0.0,
            distance_m=2.0e9 * LIGHT_YEAR,
            pixel_scale_x_rad=1e-6,
            pixel_scale_y_rad=1e-6,
        )
