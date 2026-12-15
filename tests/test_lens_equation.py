"""Tests for the gravitational lens equation, Einstein radius, and analytical solutions (SPEC Sections 11.3-11.4)."""

import math
import numpy as np
import pytest


def _import_lens_equation():
    from physics.lens_equation import (
        analytical_point_mass_image_positions,
        angular_to_lens_plane,
        compute_lens_to_source_distance,
        einstein_radius_point_mass,
        solve_lens_equation,
        source_position_to_angular,
    )
    from physics.mass_models.point_mass import PointMassModel
    from physics.mass_models.sis import SISModel

    return (
        PointMassModel,
        SISModel,
        compute_lens_to_source_distance,
        angular_to_lens_plane,
        source_position_to_angular,
        solve_lens_equation,
        einstein_radius_point_mass,
        analytical_point_mass_image_positions,
    )


# Independent CODATA / exact SI constants
G_SI = 6.67430e-11
C_SI = 299_792_458.0


def test_distance_calculation_and_validation():
    """Verify D_ls = D_s - D_l and rejection of invalid 0 < D_l < D_s configurations."""
    (_, _, compute_lens_to_source_distance, _, _, _, _, _) = _import_lens_equation()

    d_l = 1.2e25
    d_s = 3.0e25
    np.testing.assert_allclose(
        compute_lens_to_source_distance(d_l, d_s),
        1.8e25,
        rtol=1e-15,
        atol=0.0,
    )

    for bad_dl, bad_ds in [
        (0.0, 1.0e25),
        (-1.0e24, 1.0e25),
        (1.0e25, 1.0e25),
        (2.0e25, 1.0e25),
        (1.0e25, -1.0e25),
        (np.nan, 1.0e25),
        (1.0e25, np.inf),
    ]:
        with pytest.raises(ValueError):
            compute_lens_to_source_distance(bad_dl, bad_ds)


def test_coordinate_transformations_angular_and_physical():
    """Verify xi = D_l * theta and beta_s = (x_s / D_s, y_s / D_s)."""
    (_, _, _, angular_to_lens_plane, source_position_to_angular, _, _, _) = (
        _import_lens_equation()
    )

    d_l = 1.0e25
    theta_x = np.array([-2.0e-6, 0.0, 3.5e-6])
    theta_y = np.array([1.0e-6, -4.0e-6, 2.0e-6])
    xi_x, xi_y = angular_to_lens_plane(theta_x, theta_y, d_l)
    np.testing.assert_allclose(xi_x, d_l * theta_x, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(xi_y, d_l * theta_y, rtol=1e-15, atol=0.0)

    d_s = 2.5e25
    x_s, y_s = 5.0e19, -2.5e19
    beta_x, beta_y = source_position_to_angular(x_s, y_s, d_s)
    np.testing.assert_allclose(beta_x, x_s / d_s, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(beta_y, y_s / d_s, rtol=1e-15, atol=0.0)


def test_point_mass_einstein_radius_and_perfect_alignment():
    """Verify theta_E formula and that |theta - theta_l| = theta_E maps back to source alignment."""
    (
        PointMassModel,
        _,
        _,
        _,
        _,
        solve_lens_equation,
        einstein_radius_point_mass,
        _,
    ) = _import_lens_equation()

    mass = 2.0e41  # ~ 1e11 M_sun
    d_l = 1.0e25
    d_s = 2.5e25
    d_ls = d_s - d_l

    expected_theta_e = math.sqrt((4.0 * G_SI * mass / (C_SI ** 2)) * (d_ls / (d_l * d_s)))
    actual_theta_e = einstein_radius_point_mass(mass, d_l, d_s)
    np.testing.assert_allclose(actual_theta_e, expected_theta_e, rtol=1e-12, atol=0.0)

    # Zero mass gives zero Einstein radius
    assert einstein_radius_point_mass(0.0, d_l, d_s) == 0.0

    # Invalid inputs raise ValueError
    with pytest.raises(ValueError):
        einstein_radius_point_mass(-1.0, d_l, d_s)
    with pytest.raises(ValueError):
        einstein_radius_point_mass(mass, d_s, d_s)

    # Perfect alignment (centered lens): Einstein ring maps to beta = (0, 0)
    pm_centered = PointMassModel(masses_kg=[mass], positions_m=[(0.0, 0.0)], lens_distance_m=d_l)
    phis = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    theta_ring_x = expected_theta_e * np.cos(phis)
    theta_ring_y = expected_theta_e * np.sin(phis)
    beta_x, beta_y = solve_lens_equation(theta_ring_x, theta_ring_y, pm_centered, d_s)

    # Numerical floor ~ 1e-15 * theta_E due to float64 subtraction theta - alpha(theta)
    np.testing.assert_allclose(beta_x, 0.0, rtol=0.0, atol=1e-12 * expected_theta_e)
    np.testing.assert_allclose(beta_y, 0.0, rtol=0.0, atol=1e-12 * expected_theta_e)

    # Perfect alignment with an off-axis lens center: ring around theta_l maps to beta = theta_l
    x_l, y_l = 3.0e19, -4.0e19
    theta_lx, theta_ly = x_l / d_l, y_l / d_l
    pm_offaxis = PointMassModel(masses_kg=[mass], positions_m=[(x_l, y_l)], lens_distance_m=d_l)
    beta_ox, beta_oy = solve_lens_equation(
        theta_lx + theta_ring_x,
        theta_ly + theta_ring_y,
        pm_offaxis,
        d_s,
    )
    np.testing.assert_allclose(beta_ox, theta_lx, rtol=1e-12, atol=1e-12 * expected_theta_e)
    np.testing.assert_allclose(beta_oy, theta_ly, rtol=1e-12, atol=1e-12 * expected_theta_e)


def test_analytical_point_mass_multiple_image_solutions_centered_and_offaxis():
    """Verify theta_+- = 0.5 * [beta +- sqrt(beta^2 + 4*theta_E^2)] and round-trip via lens equation."""
    (
        PointMassModel,
        _,
        _,
        _,
        _,
        solve_lens_equation,
        _,
        analytical_point_mass_image_positions,
    ) = _import_lens_equation()

    mass = 2.0e41
    d_l = 1.0e25
    d_s = 2.5e25
    d_ls = d_s - d_l
    theta_e = math.sqrt((4.0 * G_SI * mass / (C_SI ** 2)) * (d_ls / (d_l * d_s)))

    beta_rel = 0.6 * theta_e
    expected_plus = 0.5 * (beta_rel + math.sqrt(beta_rel ** 2 + 4.0 * theta_e ** 2))
    expected_minus = 0.5 * (beta_rel - math.sqrt(beta_rel ** 2 + 4.0 * theta_e ** 2))

    theta_plus, theta_minus = analytical_point_mass_image_positions(beta_rel, theta_e)
    np.testing.assert_allclose(theta_plus, expected_plus, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(theta_minus, expected_minus, rtol=1e-14, atol=0.0)
    assert theta_plus > 0.0 and theta_minus < 0.0
    np.testing.assert_allclose(theta_plus * theta_minus, -(theta_e ** 2), rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(theta_plus + theta_minus, beta_rel, rtol=1e-13, atol=0.0)

    # Centered point mass: verify both analytical images map back to beta_rel along arbitrary direction
    pm_centered = PointMassModel(masses_kg=[mass], positions_m=[(0.0, 0.0)], lens_distance_m=d_l)
    angle = math.radians(37.0)
    ux, uy = math.cos(angle), math.sin(angle)
    bx, by = solve_lens_equation(
        np.array([theta_plus * ux, theta_minus * ux]),
        np.array([theta_plus * uy, theta_minus * uy]),
        pm_centered,
        d_s,
    )
    np.testing.assert_allclose(bx, beta_rel * ux, rtol=1e-12, atol=1e-12 * theta_e)
    np.testing.assert_allclose(by, beta_rel * uy, rtol=1e-12, atol=1e-12 * theta_e)

    # Off-axis point mass: verify lens-centered solutions map back to global source beta
    x_l, y_l = -2.5e19, 1.5e19
    theta_lx, theta_ly = x_l / d_l, y_l / d_l
    pm_offaxis = PointMassModel(masses_kg=[mass], positions_m=[(x_l, y_l)], lens_distance_m=d_l)

    theta_imgs_x = theta_lx + np.array([theta_plus * ux, theta_minus * ux])
    theta_imgs_y = theta_ly + np.array([theta_plus * uy, theta_minus * uy])
    bx_off, by_off = solve_lens_equation(theta_imgs_x, theta_imgs_y, pm_offaxis, d_s)

    expected_beta_x = theta_lx + beta_rel * ux
    expected_beta_y = theta_ly + beta_rel * uy
    np.testing.assert_allclose(bx_off, expected_beta_x, rtol=1e-11, atol=1e-12 * theta_e)
    np.testing.assert_allclose(by_off, expected_beta_y, rtol=1e-11, atol=1e-12 * theta_e)


def test_lens_equation_with_multiple_point_masses_sis_zero_mass_and_singularity():
    """Verify solve_lens_equation works for multi-point-mass, SIS, zero mass, and singularities."""
    (
        PointMassModel,
        SISModel,
        _,
        _,
        _,
        solve_lens_equation,
        _,
        _,
    ) = _import_lens_equation()

    d_l = 1.0e25
    d_s = 2.0e25
    d_ls = d_s - d_l

    # Multi-point-mass analytical check
    masses = [1.0e41, 2.0e41]
    positions = [(-1.0e19, 0.0), (1.0e19, 0.0)]
    pm_multi = PointMassModel(masses_kg=masses, positions_m=positions, lens_distance_m=d_l)

    theta_x, theta_y = 2.0e-6, 1.0e-6
    xi_x, xi_y = d_l * theta_x, d_l * theta_y
    exp_ax, exp_ay = 0.0, 0.0
    for m_i, (x_i, y_i) in zip(masses, positions):
        dx = xi_x - x_i
        dy = xi_y - y_i
        b = math.hypot(dx, dy)
        mag = (4.0 * G_SI * m_i) / (b * (C_SI ** 2))
        exp_ax += mag * (dx / b)
        exp_ay += mag * (dy / b)

    exp_bx = theta_x - (d_ls / d_s) * exp_ax
    exp_by = theta_y - (d_ls / d_s) * exp_ay
    bx, by = solve_lens_equation(theta_x, theta_y, pm_multi, d_s)
    np.testing.assert_allclose(bx, exp_bx, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(by, exp_by, rtol=1e-12, atol=0.0)

    # SIS analytical check
    sigma_v = 250_000.0
    sis = SISModel(sigma_v_m_s=sigma_v, lens_center_m=(0.0, 0.0), lens_distance_m=d_l)
    sis_alpha_hat = 4.0 * math.pi * (sigma_v / C_SI) ** 2
    theta_sis_x, theta_sis_y = 3.0e-6, 4.0e-6
    r_theta = math.hypot(theta_sis_x, theta_sis_y)
    exp_sis_bx = theta_sis_x - (d_ls / d_s) * sis_alpha_hat * (theta_sis_x / r_theta)
    exp_sis_by = theta_sis_y - (d_ls / d_s) * sis_alpha_hat * (theta_sis_y / r_theta)
    sis_bx, sis_by = solve_lens_equation(theta_sis_x, theta_sis_y, sis, d_s)
    np.testing.assert_allclose(sis_bx, exp_sis_bx, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(sis_by, exp_sis_by, rtol=1e-12, atol=0.0)

    # Zero mass -> zero deflection -> beta == theta
    pm_zero = PointMassModel(masses_kg=[0.0], positions_m=[(0.0, 0.0)], lens_distance_m=d_l)
    z_bx, z_by = solve_lens_equation(theta_x, theta_y, pm_zero, d_s)
    np.testing.assert_allclose(z_bx, theta_x, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(z_by, theta_y, rtol=1e-15, atol=0.0)

    # Exact singularity at lens center propagates NaN cleanly
    s_bx, s_by = solve_lens_equation(0.0, 0.0, sis, d_s)
    assert np.isnan(s_bx) and np.isnan(s_by)
    # Exact singularity at point-mass lens center propagates NaN cleanly
    pm_singular = PointMassModel(
    masses_kg=[1.0e41],
    positions_m=[(0.0, 0.0)],
    lens_distance_m=d_l,
    )
    p_bx, p_by = solve_lens_equation(0.0, 0.0, pm_singular, d_s)
    assert np.isnan(p_bx) and np.isnan(p_by)
