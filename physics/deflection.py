"""High-level gravitational deflection angle calculations delegating to MassModel."""

from typing import Tuple

import numpy as np

from physics.mass_models.base import MassModel, ScalarOrArray, prepare_2d_coordinates
from physics.units import validate_lens_source_distances


def _require_mass_model(mass_model: MassModel) -> None:
    if not isinstance(mass_model, MassModel):
        raise TypeError("mass_model must be an instance of MassModel.")


def calculate_deflection_angle(
    mass_model: MassModel,
    xi_x: ScalarOrArray,
    xi_y: ScalarOrArray,
) -> Tuple[ScalarOrArray, ScalarOrArray]:
    """Calculate 2D physical deflection vector alpha_hat(xi) in radians."""
    _require_mass_model(mass_model)
    return mass_model.deflection_angle(xi_x, xi_y)


def calculate_reduced_deflection_angle(
    mass_model: MassModel,
    theta_x: ScalarOrArray,
    theta_y: ScalarOrArray,
    d_s_m: float,
) -> Tuple[ScalarOrArray, ScalarOrArray]:
    """Calculate reduced deflection angle alpha(theta) = (D_ls / D_s) * alpha_hat(D_l * theta)."""
    _require_mass_model(mass_model)
    d_l_m = mass_model.lens_distance
    d_ls_m = validate_lens_source_distances(d_l_m, d_s_m)

    theta_x_arr, theta_y_arr, is_scalar = prepare_2d_coordinates(
        theta_x, theta_y, names=("theta_x", "theta_y")
    )
    with np.errstate(divide="raise", over="raise", invalid="raise"):
        xi_x = d_l_m * theta_x_arr
        xi_y = d_l_m * theta_y_arr

    alpha_hat_x, alpha_hat_y = calculate_deflection_angle(mass_model, xi_x, xi_y)
    alpha_hat_x_arr = np.asarray(alpha_hat_x, dtype=float)
    alpha_hat_y_arr = np.asarray(alpha_hat_y, dtype=float)
    scale = d_ls_m / float(d_s_m)

    alpha_x = np.empty_like(alpha_hat_x_arr, dtype=float)
    alpha_y = np.empty_like(alpha_hat_y_arr, dtype=float)
    valid = ~(np.isnan(alpha_hat_x_arr) | np.isnan(alpha_hat_y_arr))
    if np.any(valid):
        with np.errstate(divide="raise", over="raise", invalid="raise"):
            alpha_x[valid] = scale * alpha_hat_x_arr[valid]
            alpha_y[valid] = scale * alpha_hat_y_arr[valid]
    if np.any(~valid):
        alpha_x[~valid] = np.nan
        alpha_y[~valid] = np.nan

    if is_scalar:
        return float(alpha_x.item()), float(alpha_y.item())
    return alpha_x, alpha_y
