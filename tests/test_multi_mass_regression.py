"""Regression tests for the interactive N-point-mass lens workflow."""

import numpy as np

from physics.mass_models import PointMassModel
from physics.units import arcsec_to_rad
from simulation.forward import simulate_forward
from simulation.sources import PointSource, PointSourceCollection
from visualization.potential_plot import (
    calculate_potential_grid,
    plot_potential_contour,
    recommended_potential_half_width_ly,
)


def _default_source():
    return PointSourceCollection([
        PointSource.from_user_units(
            2500.0, 0.0, 2.0e9, relative_brightness=1.0
        )
    ])


def test_adding_second_lens_changes_potential_and_keeps_lensed_image_visible():
    single = PointMassModel.from_user_units(
        [1.0e11], [(0.0, 0.0)], 1.0e9
    )
    multiple = PointMassModel.from_user_units(
        [1.0e11, 1.0e10], [(0.0, 0.0), (5000.0, 0.0)], 1.0e9
    )

    _, _, single_phi = calculate_potential_grid(
        single, 77500.0, resolution=101
    )
    _, _, multiple_phi = calculate_potential_grid(
        multiple, 77500.0, resolution=101
    )
    assert not np.allclose(single_phi, multiple_phi, equal_nan=True)

    fig = plot_potential_contour(multiple, 77500.0, resolution=101, levels=10)
    # Two explicit lens-position markers are present in addition to contours.
    assert len(fig.axes[0].collections) >= 2

    result = simulate_forward(
        _default_source(), multiple, resolution=512,
        field_of_view_rad=float(arcsec_to_rad(8.0)),
    )
    lensed = result["lensed_image"]
    assert np.all(np.isfinite(lensed))
    assert np.max(lensed) > 0.0
    assert np.count_nonzero(lensed) > 0


def test_two_lens_masses_are_both_used_for_uploaded_image_source():
    """The uploaded-image forward path must preserve every foreground mass."""
    from simulation.sources import ImageSource

    image = np.zeros((64, 64), dtype=float)
    image[24:40, 24:40] = 1.0
    uploaded_like_source = ImageSource.from_user_units(
        image,
        center_x_ly=0.0,
        center_y_ly=0.0,
        distance_ly=2.0e9,
        angular_size_arcsec=4.0,
        source_kind="uploaded",
    )

    single = PointMassModel.from_user_units(
        [1.0e11], [(0.0, 0.0)], 1.0e9
    )
    multiple = PointMassModel.from_user_units(
        [1.0e11, 1.0e10], [(0.0, 0.0), (5000.0, 0.0)], 1.0e9
    )

    assert multiple.num_masses == 2
    assert multiple.get_parameters()["positions_m"].shape == (2, 2)

    single_result = simulate_forward(
        uploaded_like_source, single, resolution=256,
        field_of_view_rad=float(arcsec_to_rad(8.0)),
    )
    multiple_result = simulate_forward(
        uploaded_like_source, multiple, resolution=256,
        field_of_view_rad=float(arcsec_to_rad(8.0)),
    )

    single_image = single_result["lensed_image"]
    multiple_image = multiple_result["lensed_image"]
    assert np.all(np.isfinite(multiple_image))
    assert np.max(multiple_image) > 0.0
    assert np.count_nonzero(multiple_image) > 0
    assert not np.allclose(single_image, multiple_image)
    assert multiple_result["mass_model_parameters"]["num_masses"] == 2


def test_3d_scene_contains_both_point_mass_positions():
    from visualization.scene_3d import create_spatial_scene

    multiple = PointMassModel.from_user_units(
        [1.0e11, 1.0e10], [(0.0, 0.0), (5000.0, -2500.0)], 1.0e9
    )
    figure = create_spatial_scene(multiple)
    point_mass_trace = next(
        trace for trace in figure.data if trace.name == "Point masses"
    )
    assert len(point_mass_trace.x) == 2
    assert len(point_mass_trace.y) == 2
    assert len(point_mass_trace.z) == 2
    # The lens-plane frame must resolve transverse separation instead of
    # scaling it against the full observer-to-lens distance.
    assert figure.layout.scene.xaxis.range[1] - figure.layout.scene.xaxis.range[0] < 1.0e6
    lens_plane = next(trace for trace in figure.data if trace.name == "Lens plane")
    assert max(lens_plane.x) - min(lens_plane.x) < 1.0e6
    # The lens-plane frame must resolve the transverse separation instead of
    # scaling it against the full observer-to-lens distance.
    assert figure.layout.scene.xaxis.range[1] - figure.layout.scene.xaxis.range[0] < 1.0e6
    lens_plane = next(trace for trace in figure.data if trace.name == "Lens plane")
    assert max(lens_plane.x) - min(lens_plane.x) < 1.0e6


def test_multiple_mass_potential_plot_zooms_to_show_all_components():
    multiple = PointMassModel.from_user_units(
        [1.0e11, 1.0e10], [(0.0, 0.0), (5000.0, -2500.0)], 1.0e9
    )
    half_width = recommended_potential_half_width_ly(
        multiple, fallback_half_width_ly=155000.0
    )
    assert half_width == 10000.0
