"""Gravitational lens equation, distance/coordinate relations, and analytical solutions."""

import math
from typing import Tuple

import numpy as np

from physics.constants import C, G
from physics.deflection import calculate_reduced_deflection_angle
from physics.mass_models.base import MassModel, ScalarOrArray, prepare_2d_coordinates
from physics.units import (
    validate_lens_source_distances,
    validate_non_negative_scalar,
    validate_positive_scalar,
)


def compute_lens_to_source_distance(d_l_m: float, d_s_m: float) -> float:
    """Validate 0 < D_l < D_s and compute D_ls = D_s - D_l in meters."""
    return validate_lens_source_distances(d_l_m, d_s_m)


def angular_to_lens_plane(
    theta_x: ScalarOrArray,
    theta_y: ScalarOrArray,
    d_l_m: float,
) -> Tuple[ScalarOrArray, ScalarOrArray]:
    """Convert image-plane angular coordinates theta [rad] to lens-plane physical coordinates xi = D_l * theta [m]."""
    d_l = validate_positive_scalar(d_l_m, "d_l_m")
    theta_x_arr, theta_y_arr, is_scalar = prepare_2d_coordinates(
        theta_x, theta_y, names=("theta_x", "theta_y")
    )
    with np.errstate(divide="raise", over="raise", invalid="raise"):
        xi_x = d_l * theta_x_arr
        xi_y = d_l * theta_y_arr
    if is_scalar:
        return float(xi_x), float(xi_y)
    return xi_x, xi_y


def source_position_to_angular(
    x_s_m: ScalarOrArray,
    y_s_m: ScalarOrArray,
    d_s_m: float,
) -> Tuple[ScalarOrArray, ScalarOrArray]:
    """Convert source-plane physical position (x_s, y_s) [m] to angular coordinate beta_s = (x_s/D_s, y_s/D_s) [rad]."""
    d_s = validate_positive_scalar(d_s_m, "d_s_m")
    x_arr, y_arr, is_scalar = prepare_2d_coordinates(x_s_m, y_s_m, names=("x_s_m", "y_s_m"))
    with np.errstate(divide="raise", over="raise", invalid="raise"):
        beta_x = x_arr / d_s
        beta_y = y_arr / d_s
    if is_scalar:
        return float(beta_x), float(beta_y)
    return beta_x, beta_y


def solve_lens_equation(
    theta_x: ScalarOrArray,
    theta_y: ScalarOrArray,
    mass_model: MassModel,
    d_s_m: float,
) -> Tuple[ScalarOrArray, ScalarOrArray]:
    """Apply the lens equation beta = theta - (D_ls / D_s) * alpha_hat(D_l * theta)."""
    theta_x_arr, theta_y_arr, is_scalar = prepare_2d_coordinates(
        theta_x, theta_y, names=("theta_x", "theta_y")
    )
    alpha_x, alpha_y = calculate_reduced_deflection_angle(
        mass_model, theta_x_arr, theta_y_arr, d_s_m=d_s_m
    )
    alpha_x_arr = np.asarray(alpha_x, dtype=float)
    alpha_y_arr = np.asarray(alpha_y, dtype=float)

    beta_x = np.empty_like(theta_x_arr, dtype=float)
    beta_y = np.empty_like(theta_y_arr, dtype=float)
    valid = ~(np.isnan(alpha_x_arr) | np.isnan(alpha_y_arr))
    if np.any(valid):
        with np.errstate(divide="raise", over="raise", invalid="raise"):
            beta_x[valid] = theta_x_arr[valid] - alpha_x_arr[valid]
            beta_y[valid] = theta_y_arr[valid] - alpha_y_arr[valid]
    if np.any(~valid):
        beta_x[~valid] = np.nan
        beta_y[~valid] = np.nan

    if is_scalar:
        return float(beta_x.item()), float(beta_y.item())
    return beta_x, beta_y


def einstein_radius_point_mass(mass_kg: float, d_l_m: float, d_s_m: float) -> float:
    """Calculate the point-mass Einstein radius theta_E = sqrt[(4GM/c^2) * D_ls / (D_l * D_s)] in radians."""
    mass = validate_non_negative_scalar(mass_kg, "mass_kg")
    d_ls = compute_lens_to_source_distance(d_l_m, d_s_m)
    if mass == 0.0:
        return 0.0
    return math.sqrt((4.0 * G * mass / (C * C)) * (d_ls / (float(d_l_m) * float(d_s_m))))


def analytical_point_mass_image_positions(
    beta_rad: ScalarOrArray,
    theta_e_rad: float,
) -> Tuple[ScalarOrArray, ScalarOrArray]:
    """Compute analytical 1D lens-centered point-mass image positions theta_+- = 0.5 * [beta +- sqrt(beta^2 + 4*theta_E^2)]."""
    theta_e = validate_non_negative_scalar(theta_e_rad, "theta_e_rad")
    is_scalar = np.isscalar(beta_rad)
    beta_arr = np.asarray(beta_rad, dtype=float)
    if not np.all(np.isfinite(beta_arr)):
        raise ValueError("beta_rad must contain only finite values.")

    with np.errstate(divide="raise", over="raise", invalid="raise"):
        discriminant_sqrt = np.hypot(beta_arr, 2.0 * theta_e)
        theta_plus = 0.5 * (beta_arr + discriminant_sqrt)
        theta_minus = 0.5 * (beta_arr - discriminant_sqrt)

    if is_scalar:
        return float(theta_plus), float(theta_minus)
    return theta_plus, theta_minus
