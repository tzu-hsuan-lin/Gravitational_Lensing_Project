"""Tests for deflection angle calculations (SPEC Section 11.2 and singularity rules)."""

import math
import numpy as np
import pytest


def _import_deflection():
    from physics.deflection import calculate_deflection_angle, calculate_reduced_deflection_angle
    from physics.mass_models.point_mass import PointMassModel
    from physics.mass_models.sis import SISModel

    return PointMassModel, SISModel, calculate_deflection_angle, calculate_reduced_deflection_angle


# Independent CODATA / exact SI constants
G_SI = 6.67430e-11
C_SI = 299_792_458.0


def test_single_point_mass_deflection_magnitude_and_outward_direction():
    """Verify |alpha_hat| = 4GM/(bc^2) and outward radial direction (SPEC Section 3.4)."""
    PointMassModel, _, calculate_deflection_angle, _ = _import_deflection()

    mass = 1.98841e30  # ~ 1 solar mass
    x_l, y_l, d_l = 1.0e12, -2.0e12, 1.0e20
    pm = PointMassModel(masses_kg=[mass], positions_m=[(x_l, y_l)], lens_distance_m=d_l)

    # Test along +x, -y, and diagonal (3-4-5 triangle)
    xi_x = np.array([x_l + 5.0e11, x_l, x_l - 3.0e11])
    xi_y = np.array([y_l, y_l - 5.0e11, y_l + 4.0e11])

    ax, ay = calculate_deflection_angle(pm, xi_x, xi_y)

    for idx in range(len(xi_x)):
        dx = xi_x[idx] - x_l
        dy = xi_y[idx] - y_l
        b = math.hypot(dx, dy)
        expected_mag = (4.0 * G_SI * mass) / (b * (C_SI ** 2))
        expected_ax = expected_mag * (dx / b)
        expected_ay = expected_mag * (dy / b)

        np.testing.assert_allclose(ax[idx], expected_ax, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(ay[idx], expected_ay, rtol=1e-12, atol=0.0)

        # Outward radial direction: dot product > 0 and cross product == 0
        dot = ax[idx] * dx + ay[idx] * dy
        cross = ax[idx] * dy - ay[idx] * dx
        assert dot > 0.0
        np.testing.assert_allclose(cross, 0.0, rtol=0.0, atol=1e-15 * expected_mag * b)


def test_point_mass_deflection_mass_and_impact_parameter_scaling():
    """Verify doubling mass doubles |alpha_hat| and doubling impact parameter halves |alpha_hat|."""
    PointMassModel, _, calculate_deflection_angle, _ = _import_deflection()

    d_l = 1.0e20
    m1 = 1.0e35
    pm_1 = PointMassModel(masses_kg=[m1], positions_m=[(0.0, 0.0)], lens_distance_m=d_l)
    pm_2 = PointMassModel(masses_kg=[2.0 * m1], positions_m=[(0.0, 0.0)], lens_distance_m=d_l)

    b0 = 1.0e15
    ax1, ay1 = calculate_deflection_angle(pm_1, b0, 0.0)
    ax2, ay2 = calculate_deflection_angle(pm_2, b0, 0.0)
    mag1 = math.hypot(ax1, ay1)
    mag2 = math.hypot(ax2, ay2)
    np.testing.assert_allclose(mag2 / mag1, 2.0, rtol=1e-14, atol=0.0)

    ax_2b, ay_2b = calculate_deflection_angle(pm_1, 2.0 * b0, 0.0)
    mag_2b = math.hypot(ax_2b, ay_2b)
    np.testing.assert_allclose(mag_2b / mag1, 0.5, rtol=1e-14, atol=0.0)


def test_multiple_point_masses_deflection_vector_sum():
    """Verify total deflection equals the vector sum of individual point-mass contributions."""
    PointMassModel, _, calculate_deflection_angle, _ = _import_deflection()

    masses = [2.0e35, 2.0e35, 1.0e35]
    positions = [(-1.0e15, 0.0), (1.0e15, 0.0), (0.0, 2.0e15)]
    d_l = 1.0e21
    pm_multi = PointMassModel(masses_kg=masses, positions_m=positions, lens_distance_m=d_l)

    gx, gy = np.meshgrid(
        np.linspace(-2.0e15, 2.0e15, 5),
        np.linspace(-1.0e15, 3.0e15, 4),
    )
    # Note: (0, 2e15) is a grid point; test an off-singularity meshgrid
    gx = gx + 0.3e15

    expected_ax = np.zeros_like(gx, dtype=float)
    expected_ay = np.zeros_like(gy, dtype=float)
    for m_i, (x_i, y_i) in zip(masses, positions):
        dx = gx - x_i
        dy = gy - y_i
        b = np.hypot(dx, dy)
        pref = (4.0 * G_SI * m_i) / (C_SI ** 2)
        expected_ax += (pref / b) * (dx / b)
        expected_ay += (pref / b) * (dy / b)

    ax, ay = calculate_deflection_angle(pm_multi, gx, gy)
    assert ax.shape == gx.shape
    assert ay.shape == gy.shape
    np.testing.assert_allclose(ax, expected_ax, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(ay, expected_ay, rtol=1e-12, atol=0.0)

    # Check exact cancellation along x at midpoint between two equal masses without the 3rd mass
    pm_pair = PointMassModel(
        masses_kg=[2.0e35, 2.0e35],
        positions_m=[(-1.0e15, 0.0), (1.0e15, 0.0)],
        lens_distance_m=d_l,
    )
    ax_mid, ay_mid = calculate_deflection_angle(pm_pair, 0.0, 0.0)
    np.testing.assert_allclose(ax_mid, 0.0, rtol=0.0, atol=1e-20)
    np.testing.assert_allclose(ay_mid, 0.0, rtol=0.0, atol=1e-20)


def test_sis_deflection_magnitude_and_radial_direction():
    """Verify SIS deflection has constant magnitude 4*pi*(sigma_v/c)^2 and points radially outward."""
    _, SISModel, calculate_deflection_angle, _ = _import_deflection()

    sigma_v = 220_000.0  # 220 km/s
    x_l, y_l, d_l = 5.0e18, -3.0e18, 1.0e24
    sis = SISModel(sigma_v_m_s=sigma_v, lens_center_m=(x_l, y_l), lens_distance_m=d_l)

    expected_mag = 4.0 * math.pi * (sigma_v / C_SI) ** 2

    # Different radii must yield the exact same deflection magnitude
    xi_x = np.array([x_l + 1.0e16, x_l + 3.0e19, x_l - 6.0e18])
    xi_y = np.array([y_l, y_l + 4.0e19, y_l - 8.0e18])
    ax, ay = calculate_deflection_angle(sis, xi_x, xi_y)

    for idx in range(len(xi_x)):
        dx = xi_x[idx] - x_l
        dy = xi_y[idx] - y_l
        b = math.hypot(dx, dy)
        np.testing.assert_allclose(math.hypot(ax[idx], ay[idx]), expected_mag, rtol=1e-13, atol=0.0)
        np.testing.assert_allclose(ax[idx], expected_mag * (dx / b), rtol=1e-13, atol=0.0)
        np.testing.assert_allclose(ay[idx], expected_mag * (dy / b), rtol=1e-13, atol=0.0)


def test_deflection_exact_singularity_returns_nan_vector():
    """Verify exact singularity b == 0 returns (NaN, NaN) while non-singular points stay finite."""
    PointMassModel, SISModel, calculate_deflection_angle, _ = _import_deflection()

    d_l = 1.0e22
    pm_single = PointMassModel(masses_kg=[1.0e35], positions_m=[(2.0e15, -1.0e15)], lens_distance_m=d_l)
    ax_s, ay_s = calculate_deflection_angle(pm_single, 2.0e15, -1.0e15)
    assert np.isnan(ax_s) and np.isnan(ay_s)

    # Multi-point-mass array mixing singular and non-singular positions
    pm_multi = PointMassModel(
        masses_kg=[1.0e35, 2.0e35],
        positions_m=[(0.0, 0.0), (1.0e15, 0.0)],
        lens_distance_m=d_l,
    )
    xi_x = np.array([0.0, 1.0e15, -1.0e15])
    xi_y = np.array([0.0, 0.0, 0.0])
    ax_m, ay_m = calculate_deflection_angle(pm_multi, xi_x, xi_y)
    assert np.isnan(ax_m[0]) and np.isnan(ay_m[0])
    assert np.isnan(ax_m[1]) and np.isnan(ay_m[1])
    expected_2 = -(4.0 * G_SI * 1.0e35 / (1.0e15 * C_SI ** 2)) - (
        4.0 * G_SI * 2.0e35 / (2.0e15 * C_SI ** 2)
    )
    np.testing.assert_allclose(ax_m[2], expected_2, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(ay_m[2], 0.0, rtol=0.0, atol=1e-30)

    # SIS singularity
    sis = SISModel(sigma_v_m_s=2.0e5, lens_center_m=(-1.0e18, 4.0e18), lens_distance_m=d_l)
    ax_sis, ay_sis = calculate_deflection_angle(sis, -1.0e18, 4.0e18)
    assert np.isnan(ax_sis) and np.isnan(ay_sis)


def test_deflection_very_small_nonzero_distance_is_not_singular():
    """Verify a small nonzero impact parameter (1e-12 m) uses exact equations and is not singular."""
    PointMassModel, SISModel, calculate_deflection_angle, _ = _import_deflection()

    d_l = 1.0e22
    mass = 1.0e30
    offset = 1.0e-12
    pm = PointMassModel(masses_kg=[mass], positions_m=[(0.0, 0.0)], lens_distance_m=d_l)

    b_expected = math.sqrt(2.0) * offset
    mag_pm = (4.0 * G_SI * mass) / (b_expected * (C_SI ** 2))
    expected_comp_pm = mag_pm / math.sqrt(2.0)  # dx / b = 1 / sqrt(2)

    ax_pm, ay_pm = calculate_deflection_angle(pm, offset, offset)
    assert np.isfinite(ax_pm) and np.isfinite(ay_pm)
    np.testing.assert_allclose(ax_pm, expected_comp_pm, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(ay_pm, expected_comp_pm, rtol=1e-12, atol=0.0)

    sigma_v = 220_000.0
    sis = SISModel(sigma_v_m_s=sigma_v, lens_center_m=(0.0, 0.0), lens_distance_m=d_l)
    mag_sis = 4.0 * math.pi * (sigma_v / C_SI) ** 2
    expected_comp_sis = mag_sis / math.sqrt(2.0)

    ax_sis, ay_sis = calculate_deflection_angle(sis, offset, offset)
    assert np.isfinite(ax_sis) and np.isfinite(ay_sis)
    np.testing.assert_allclose(ax_sis, expected_comp_sis, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(ay_sis, expected_comp_sis, rtol=1e-12, atol=0.0)


def test_deflection_zero_mass_and_zero_velocity_dispersion():
    """Verify zero lens mass and zero velocity dispersion produce zero deflection everywhere."""
    PointMassModel, SISModel, calculate_deflection_angle, _ = _import_deflection()

    d_l = 1.0e22
    pm_zero = PointMassModel(masses_kg=[0.0], positions_m=[(0.0, 0.0)], lens_distance_m=d_l)
    xi_x = np.array([0.0, 1.0e15, -3.0e15])
    xi_y = np.array([0.0, 2.0e15, 0.0])
    ax_pm, ay_pm = calculate_deflection_angle(pm_zero, xi_x, xi_y)
    np.testing.assert_allclose(ax_pm, 0.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(ay_pm, 0.0, rtol=0.0, atol=0.0)

    sis_zero = SISModel(sigma_v_m_s=0.0, lens_center_m=(0.0, 0.0), lens_distance_m=d_l)
    ax_sis, ay_sis = calculate_deflection_angle(sis_zero, xi_x, xi_y)
    np.testing.assert_allclose(ax_sis, 0.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(ay_sis, 0.0, rtol=0.0, atol=0.0)


def test_deflection_reduced_angle_and_rejects_non_finite():
    """Verify reduced deflection angle scaling (D_ls/D_s) and non-finite input rejection."""
    PointMassModel, SISModel, _, calculate_reduced_deflection_angle = _import_deflection()

    d_l = 1.0e24
    d_s = 2.5e24
    d_ls = d_s - d_l
    mass = 1.0e41
    pm = PointMassModel(masses_kg=[mass], positions_m=[(0.0, 0.0)], lens_distance_m=d_l)

    theta_x = 1.0e-5
    theta_y = 0.0
    xi_x = d_l * theta_x
    expected_alpha_hat = (4.0 * G_SI * mass) / (xi_x * (C_SI ** 2))
    expected_reduced = (d_ls / d_s) * expected_alpha_hat

    alpha_x, alpha_y = calculate_reduced_deflection_angle(pm, theta_x, theta_y, d_s_m=d_s)
    np.testing.assert_allclose(alpha_x, expected_reduced, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(alpha_y, 0.0, rtol=0.0, atol=1e-30)

    # Non-finite coordinates must raise ValueError
    sis = SISModel(sigma_v_m_s=2.0e5, lens_center_m=(0.0, 0.0), lens_distance_m=d_l)
    with pytest.raises(ValueError):
        calculate_reduced_deflection_angle(sis, np.nan, 0.0, d_s_m=d_s)
