"""Smoke tests for visualization helpers; physical calculations remain in physics/."""
import matplotlib
matplotlib.use("Agg")

import numpy as np

from physics.mass_models import PointMassModel, SISModel
from simulation.sources import create_builtin_point_source
from visualization.potential_plot import calculate_potential_profile, plot_potential_profile
from visualization.scene_3d import create_spatial_scene


def _point_lens():
    return PointMassModel.from_user_units([1.0e10, 2.0e10], [(0.0, 0.0), (100.0, -50.0)], 1.0e6)


def test_potential_profile_has_expected_shape_and_varies_with_x():
    model = _point_lens()
    x, phi = calculate_potential_profile(model, 1.0e4, resolution=101)
    assert x.shape == phi.shape == (101,)
    assert np.isfinite(phi).any()
    assert np.nanmax(phi) > np.nanmin(phi)


def test_potential_profile_plot_returns_one_line_figure():
    model = _point_lens()
    fig = plot_potential_profile(model, 1.0e4, resolution=101)
    assert fig is not None
    assert len(fig.axes[0].lines) >= 1


def test_scene_places_individual_point_sources_at_individual_distances():
    model = _point_lens()
    sources = create_builtin_point_source(x_ly=10, y_ly=20, distance_ly=2.0e6)
    sources.add_source_user_units(x_ly=-20, y_ly=5, distance_ly=3.0e6, relative_brightness=0.4)
    fig = create_spatial_scene(model, sources)
    source_traces = [t for t in fig.data if t.text and len(t.text) == 1 and
                     (str(t.text[0]).startswith("Built-in Point Source") or str(t.text[0]) == "Source 2")]
    assert len(source_traces) == 2
    assert float(source_traces[0].z[0]) != float(source_traces[1].z[0])


def test_sis_scene_and_potential_grid():
    model = SISModel.from_user_units(200.0, (0.0, 0.0), 1.0e6)
    fig = create_spatial_scene(model)
    assert len(fig.data) > 5
    _, phi = calculate_potential_profile(model, 1.0e4, resolution=101)
    assert np.isfinite(phi).any()


def test_potential_profile_changes_when_lens_mass_changes():
    light = PointMassModel.from_user_units([1.0e10], [(0.0, 0.0)], 1.0e6)
    heavy = PointMassModel.from_user_units([2.0e10], [(0.0, 0.0)], 1.0e6)
    _, phi_light = calculate_potential_profile(light, 1.0e4, resolution=101)
    _, phi_heavy = calculate_potential_profile(heavy, 1.0e4, resolution=101)
    assert not np.allclose(phi_light, phi_heavy, equal_nan=True)
