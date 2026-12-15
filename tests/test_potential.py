"""Tests for gravitational potential calculations (SPEC Section 11.1 and singularity rules)."""

import math
import numpy as np
import pytest


def _import_potential():
    from physics.mass_models.point_mass import PointMassModel
    from physics.mass_models.sis import SISModel
    from physics.potential import calculate_lens_plane_potential, calculate_potential

    return PointMassModel, SISModel, calculate_potential, calculate_lens_plane_potential


# Independent CODATA physical constant
G_SI = 6.67430e-11


def test_single_point_mass_potential_3d_and_lens_plane():
    """Verify single point-mass potential matches Phi = -GM / |r - r_l| in 3D and on lens plane."""
    PointMassModel, _, calculate_potential, calculate_lens_plane_potential = _import_potential()

    mass = 2.0e30
    x_l, y_l, d_l = 1.5e15, -2.0e15, 1.0e22
    pm = PointMassModel(masses_kg=[mass], positions_m=[(x_l, y_l)], lens_distance_m=d_l)

    # 3D evaluation off the lens plane
    x = np.array([2.5e15, 1.5e15, -0.5e15])
    y = np.array([-1.0e15, 1.0e15, -2.0e15])
    z = np.array([1.0e22 + 3.0e15, 1.0e22 - 4.0e15, 1.0e22])

    expected = np.empty_like(x, dtype=float)
    for idx in range(len(x)):
        r = math.sqrt((x[idx] - x_l) ** 2 + (y[idx] - y_l) ** 2 + (z[idx] - d_l) ** 2)
        expected[idx] = -G_SI * mass / r

    actual = calculate_potential(pm, x, y, z=z)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)

    # Lens-plane evaluation (z omitted defaults to D_l)
    actual_lp = calculate_lens_plane_potential(pm, x, y)
    actual_default_z = calculate_potential(pm, x, y)
    expected_lp = np.array(
        [-G_SI * mass / math.hypot(x[i] - x_l, y[i] - y_l) for i in range(len(x))]
    )
    np.testing.assert_allclose(actual_lp, expected_lp, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(actual_default_z, expected_lp, rtol=1e-15, atol=0.0)


def test_point_mass_potential_inverse_distance_scaling():
    """Verify Phi ~ 1/r scaling: doubling r halves |Phi|, halving r doubles |Phi|."""
    PointMassModel, _, calculate_potential, _ = _import_potential()

    d_l = 1.0e22
    pm = PointMassModel(masses_kg=[4.0e30], positions_m=[(0.0, 0.0)], lens_distance_m=d_l)

    r0 = 1.0e16
    phi_r0 = calculate_potential(pm, r0, 0.0)
    phi_2r0 = calculate_potential(pm, 2.0 * r0, 0.0)
    phi_half_r0 = calculate_potential(pm, 0.5 * r0, 0.0)

    assert phi_r0 < 0.0
    np.testing.assert_allclose(phi_2r0 / phi_r0, 0.5, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(phi_half_r0 / phi_r0, 2.0, rtol=1e-14, atol=0.0)


def test_multiple_point_masses_potential_superposition():
    """Verify multi-point-mass potential equals the sum of individual contributions."""
    PointMassModel, _, calculate_potential, _ = _import_potential()

    masses = [1.5e30, 3.0e30, 0.5e30]
    positions = [(-2.0e15, 1.0e15), (3.0e15, -1.5e15), (0.0, 4.0e15)]
    d_l = 5.0e21
    pm_multi = PointMassModel(masses_kg=masses, positions_m=positions, lens_distance_m=d_l)

    gx, gy = np.meshgrid(
        np.linspace(-5.0e15, 5.0e15, 5),
        np.linspace(-5.0e15, 5.0e15, 4),
    )
    z_grid = np.full_like(gx, d_l + 1.0e15)

    # Independent analytical superposition
    expected = np.zeros_like(gx, dtype=float)
    for m_i, (x_i, y_i) in zip(masses, positions):
        r_i = np.sqrt((gx - x_i) ** 2 + (gy - y_i) ** 2 + (z_grid - d_l) ** 2)
        expected += -G_SI * m_i / r_i

    actual = calculate_potential(pm_multi, gx, gy, z=z_grid)
    assert actual.shape == gx.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


def test_sis_logarithmic_potential():
    """Verify SIS potential matches Phi(r) = 2 * sigma_v^2 * ln(|r - r_l| / r_0) + C."""
    _, SISModel, calculate_potential, calculate_lens_plane_potential = _import_potential()

    sigma_v = 250_000.0  # 250 km/s in m/s
    x_l, y_l, d_l = -1.0e19, 2.0e19, 1.0e24
    r0 = 1.0e18
    c_offset = -5.0e10
    sis = SISModel(
        sigma_v_m_s=sigma_v,
        lens_center_m=(x_l, y_l),
        lens_distance_m=d_l,
        r0_m=r0,
        potential_offset=c_offset,
    )

    x = np.array([x_l + 1.0e18, x_l + 3.0e19, x_l])
    y = np.array([y_l, y_l - 4.0e19, y_l + 2.0e18])
    z = np.array([d_l, d_l, d_l + 1.5e18])

    expected = np.empty_like(x, dtype=float)
    for idx in range(len(x)):
        r = math.sqrt((x[idx] - x_l) ** 2 + (y[idx] - y_l) ** 2 + (z[idx] - d_l) ** 2)
        expected[idx] = 2.0 * (sigma_v ** 2) * math.log(r / r0) + c_offset

    actual = calculate_potential(sis, x, y, z=z)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0.0)

    # Verify difference between two radii on lens plane is independent of r_0 and C
    phi_1 = calculate_lens_plane_potential(sis, x_l + 1.0e19, y_l)
    phi_2 = calculate_lens_plane_potential(sis, x_l + 1.0e20, y_l)
    expected_diff = 2.0 * (sigma_v ** 2) * math.log(10.0)
    np.testing.assert_allclose(phi_2 - phi_1, expected_diff, rtol=1e-13, atol=0.0)


def test_potential_exact_singularity_returns_negative_infinity():
    """Verify exact singularity r == 0 returns -inf while non-singular points remain finite."""
    PointMassModel, SISModel, calculate_potential, _ = _import_potential()

    d_l = 1.0e22
    pm_single = PointMassModel(masses_kg=[1.0e30], positions_m=[(1.0e15, -1.0e15)], lens_distance_m=d_l)
    phi_sing = calculate_potential(pm_single, 1.0e15, -1.0e15, z=d_l)
    assert np.isneginf(phi_sing)

    # Multi-point-mass array mixing singular and non-singular points
    pm_multi = PointMassModel(
        masses_kg=[1.0e30, 2.0e30],
        positions_m=[(0.0, 0.0), (1.0e15, 0.0)],
        lens_distance_m=d_l,
    )
    x = np.array([0.0, 1.0e15, 2.0e15])
    y = np.array([0.0, 0.0, 0.0])
    phi_arr = calculate_potential(pm_multi, x, y)
    assert np.isneginf(phi_arr[0])
    assert np.isneginf(phi_arr[1])
    expected_2 = -G_SI * 1.0e30 / 2.0e15 - G_SI * 2.0e30 / 1.0e15
    np.testing.assert_allclose(phi_arr[2], expected_2, rtol=1e-12, atol=0.0)

    # SIS exact singularity
    sis = SISModel(sigma_v_m_s=2.0e5, lens_center_m=(-5.0e18, 3.0e18), lens_distance_m=d_l)
    phi_sis_sing = calculate_potential(sis, -5.0e18, 3.0e18, z=d_l)
    assert np.isneginf(phi_sis_sing)


def test_potential_very_small_nonzero_distance_is_not_singular():
    """Verify a small nonzero distance (1e-12 m) uses exact formulas and is not singular."""
    PointMassModel, SISModel, calculate_potential, _ = _import_potential()

    d_l = 1.0e22
    mass = 1.0e30
    offset = 1.0e-12
    pm = PointMassModel(masses_kg=[mass], positions_m=[(0.0, 0.0)], lens_distance_m=d_l)

    r_expected = math.sqrt(2.0) * offset
    expected_pm = -G_SI * mass / r_expected
    actual_pm = calculate_potential(pm, offset, offset, z=d_l)
    assert np.isfinite(actual_pm)
    np.testing.assert_allclose(actual_pm, expected_pm, rtol=1e-12, atol=0.0)

    # SIS at same small nonzero offset
    sigma_v = 2.0e5
    sis = SISModel(sigma_v_m_s=sigma_v, lens_center_m=(0.0, 0.0), lens_distance_m=d_l, r0_m=1.0)
    expected_sis = 2.0 * (sigma_v ** 2) * math.log(r_expected / 1.0)
    actual_sis = calculate_potential(sis, offset, offset, z=d_l)
    assert np.isfinite(actual_sis)
    np.testing.assert_allclose(actual_sis, expected_sis, rtol=1e-12, atol=0.0)


def test_potential_zero_mass_and_zero_velocity_dispersion():
    """Verify zero mass / zero sigma_v produces zero gravitational field everywhere."""
    PointMassModel, SISModel, calculate_potential, _ = _import_potential()

    d_l = 1.0e22
    pm_zero = PointMassModel(masses_kg=[0.0], positions_m=[(0.0, 0.0)], lens_distance_m=d_l)
    x = np.array([0.0, 1.0e15, -2.0e15])
    y = np.array([0.0, 0.0, 3.0e15])
    np.testing.assert_allclose(calculate_potential(pm_zero, x, y), 0.0, rtol=0.0, atol=0.0)

    c_offset = 12.5
    sis_zero = SISModel(
        sigma_v_m_s=0.0,
        lens_center_m=(0.0, 0.0),
        lens_distance_m=d_l,
        potential_offset=c_offset,
    )
    np.testing.assert_allclose(calculate_potential(sis_zero, x, y), c_offset, rtol=0.0, atol=0.0)


def test_potential_rejects_non_finite_coordinates():
    """Verify non-finite coordinates raise ValueError rather than propagating silently."""
    PointMassModel, SISModel, calculate_potential, _ = _import_potential()

    d_l = 1.0e22
    pm = PointMassModel(masses_kg=[1.0e30], positions_m=[(0.0, 0.0)], lens_distance_m=d_l)
    sis = SISModel(sigma_v_m_s=2.0e5, lens_center_m=(0.0, 0.0), lens_distance_m=d_l)

    with pytest.raises(ValueError):
        calculate_potential(pm, np.nan, 1.0)
    with pytest.raises(ValueError):
        calculate_potential(pm, 1.0, np.inf)
    with pytest.raises(ValueError):
        calculate_potential(sis, 1.0, 1.0, z=np.nan)
    with pytest.raises(ValueError):
        calculate_potential(pm, np.array([1.0, np.nan]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        calculate_potential(pm, 1.0, 2.0, z=-np.inf)
