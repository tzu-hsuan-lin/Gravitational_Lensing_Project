"""Tests for image-coordinate transformations and forward lensing."""

import numpy as np
import pytest

from physics.constants import ARCSEC_TO_RAD
from physics.mass_models.point_mass import PointMassModel
from physics.mass_models.sis import SISModel
from simulation.forward import simulate_forward
from simulation.image_coordinates import (
    angular_to_source_pixels,
    bilinear_sample,
    image_plane_grid,
)
from simulation.sources import ImageSource, PointSource, PointSourceCollection


def test_image_plane_grid_center_and_orientation():
    tx, ty, scale = image_plane_grid(3, 3.0)
    assert scale == pytest.approx(1.0)
    np.testing.assert_allclose(tx[1], [-1.0, 0.0, 1.0])
    np.testing.assert_allclose(ty[:, 1], [1.0, 0.0, -1.0])


def test_image_plane_grid_validation():
    with pytest.raises(ValueError):
        image_plane_grid(0, 1.0)
    with pytest.raises(ValueError):
        image_plane_grid(4, 0.0)


def test_angular_to_source_pixel_orientation_and_center():
    image = np.zeros((3, 5))
    src = ImageSource(
        image=image, center_x_m=0.0, center_y_m=0.0, distance_m=10.0,
        pixel_scale_x_rad=2.0, pixel_scale_y_rad=3.0,
    )
    col, row = angular_to_source_pixels(
        np.array([0.0, 2.0, -2.0]), np.array([0.0, 3.0, -3.0]), src
    )
    np.testing.assert_allclose(col, [2.0, 3.0, 1.0])
    np.testing.assert_allclose(row, [1.0, 0.0, 2.0])


def test_bilinear_sample_exact_pixels_and_midpoint():
    image = np.array([[0.0, 2.0], [4.0, 6.0]])
    values = bilinear_sample(
        image, np.array([0.0, 0.5, 1.0, -1.0]), np.array([0.0, 0.5, 1.0, 0.0])
    )
    np.testing.assert_allclose(values, [0.0, 3.0, 6.0, 0.0])


def test_bilinear_sample_outside_and_nonfinite_are_zero():
    image = np.ones((2, 2))
    values = bilinear_sample(
        image, np.array([-0.01, 1.01, np.nan]), np.array([0.0, 0.0, 0.0])
    )
    np.testing.assert_array_equal(values, [0.0, 0.0, 0.0])


@pytest.mark.parametrize("model", [
    PointMassModel([0.0], [(0.0, 0.0)], 10.0),
    SISModel(0.0, (0.0, 0.0), 10.0),
])
def test_forward_image_source_without_deflection_preserves_image(model):
    image = np.arange(25, dtype=float).reshape(5, 5)
    src = ImageSource(
        image=image, center_x_m=0.0, center_y_m=0.0, distance_m=20.0,
        pixel_scale_x_rad=1.0, pixel_scale_y_rad=1.0,
    )
    result = simulate_forward(src, model, resolution=5, field_of_view_rad=5.0)
    np.testing.assert_allclose(result["lensed_image"], image)
    assert result["lensed_image"].shape == (5, 5)
    assert result["source_mode"] == "image"


def test_forward_image_source_uses_source_distance_validation():
    src = ImageSource(
        image=np.ones((3, 3)), center_x_m=0.0, center_y_m=0.0,
        distance_m=10.0, pixel_scale_x_rad=1.0, pixel_scale_y_rad=1.0,
    )
    model = PointMassModel([0.0], [(0.0, 0.0)], 10.0)
    with pytest.raises(ValueError):
        simulate_forward(src, model, resolution=3, field_of_view_rad=3.0)


def test_forward_point_source_zero_brightness_contributes_nothing():
    src = PointSourceCollection([
        PointSource(x_m=0.0, y_m=0.0, distance_m=20.0, relative_brightness=0.0)
    ])
    model = PointMassModel([0.0], [(0.0, 0.0)], 10.0)
    result = simulate_forward(src, model, resolution=11, field_of_view_rad=1e-5)
    assert np.count_nonzero(result["lensed_image"]) == 0


def test_forward_point_sources_combine_independent_brightnesses():
    sources = PointSourceCollection([
        PointSource(x_m=0.0, y_m=0.0, distance_m=20.0, relative_brightness=1.0),
        PointSource(x_m=0.0, y_m=0.0, distance_m=30.0, relative_brightness=0.5),
    ])
    model = PointMassModel([0.0], [(0.0, 0.0)], 10.0)
    result = simulate_forward(sources, model, resolution=9, field_of_view_rad=1e-5)
    assert result["source_mode"] == "point_sources"
    assert len(result["mapping"]["point_source_contributions"]) == 2
    assert np.max(result["lensed_image"]) > 0.0
    assert result["source_metadata"]["sources"][0]["distance_m"] != result["source_metadata"]["sources"][1]["distance_m"]


@pytest.mark.parametrize("model", [
    PointMassModel([1e20], [(0.0, 0.0)], 1e12),
    PointMassModel([1e20, 2e20], [(0.0, 0.0), (1e5, -1e5)], 1e12),
    SISModel(1e3, (0.0, 0.0), 1e12),
])
def test_forward_image_source_runs_with_all_mass_model_configurations(model):
    src = ImageSource(
        image=np.ones((9, 9)), center_x_m=0.0, center_y_m=0.0,
        distance_m=2e12, pixel_scale_x_rad=1e-6, pixel_scale_y_rad=1e-6,
    )
    result = simulate_forward(src, model, resolution=17, field_of_view_rad=1e-5)
    assert result["lensed_image"].shape == (17, 17)
    assert np.all(np.isfinite(result["lensed_image"]))
    assert np.all(result["lensed_image"] >= 0.0)


def test_point_source_rendering_is_visible_and_brightness_changes_with_lens_mass():
    from physics.mass_models import PointMassModel
    from physics.units import arcsec_to_rad
    from simulation.sources import PointSource, PointSourceCollection

    source = PointSourceCollection([
        PointSource.from_user_units(2500.0, 0.0, 2.0e9, relative_brightness=1.0)
    ])
    outputs = []
    for mass in (1.0e10, 1.0e11):
        model = PointMassModel.from_user_units([mass], [(0.0, 0.0)], 1.0e9)
        result = simulate_forward(
            source, model, resolution=256,
            field_of_view_rad=float(arcsec_to_rad(8.0)),
        )
        outputs.append(result["lensed_image"])
        assert np.max(result["lensed_image"]) > 0.1
        assert np.count_nonzero(result["lensed_image"]) > 0
    assert not np.allclose(outputs[0], outputs[1])
