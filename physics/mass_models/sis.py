"""Singular Isothermal Sphere (SIS) gravitational lens mass model."""

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

from physics.constants import C
from physics.mass_models.base import (
    MassModel,
    ScalarOrArray,
    prepare_2d_coordinates,
    prepare_3d_coordinates,
    safe_norm_2d,
    safe_norm_3d,
)
from physics.units import (
    km_s_to_m_s,
    ly_to_meters,
    validate_finite_scalar,
    validate_non_negative_scalar,
    validate_positive_scalar,
)


class SISModel(MassModel):
    """Singular Isothermal Sphere (SIS) continuous foreground mass model."""

    def __init__(
        self,
        sigma_v_m_s: float,
        lens_center_m: Tuple[float, float],
        lens_distance_m: float,
        r0_m: float = 1.0,
        potential_offset: float = 0.0,
    ) -> None:
        super().__init__(lens_distance_m=lens_distance_m)
        self._sigma_v_m_s: float = float(sigma_v_m_s)
        self._lens_center_m = np.asarray(lens_center_m, dtype=float)
        self._r0_m: float = float(r0_m)
        self._potential_offset: float = float(potential_offset)
        self.validate_parameters()

    @classmethod
    def from_user_units(
        cls,
        sigma_v_km_s: float,
        lens_center_ly: Tuple[float, float],
        lens_distance_ly: float,
        r0_ly: Optional[float] = None,
        potential_offset: float = 0.0,
    ) -> "SISModel":
        """Construct an SISModel from km/s and light-years."""
        sigma_v_m_s = float(km_s_to_m_s(float(sigma_v_km_s)))
        lens_center_m = ly_to_meters(np.asarray(lens_center_ly, dtype=float))
        lens_distance_m = float(ly_to_meters(float(lens_distance_ly)))
        r0_m = 1.0 if r0_ly is None else float(ly_to_meters(float(r0_ly)))
        return cls(
            sigma_v_m_s=sigma_v_m_s,
            lens_center_m=(float(lens_center_m[0]), float(lens_center_m[1])),
            lens_distance_m=lens_distance_m,
            r0_m=r0_m,
            potential_offset=potential_offset,
        )

    def validate_parameters(self) -> None:
        """Validate all SIS parameters in SI units."""
        self._lens_distance_m = validate_positive_scalar(self._lens_distance_m, "lens_distance_m")
        self._sigma_v_m_s = validate_non_negative_scalar(self._sigma_v_m_s, "sigma_v_m_s")
        if self._lens_center_m.shape != (2,) or not np.all(np.isfinite(self._lens_center_m)):
            raise ValueError("lens_center_m must be a finite 2-element (x_l, y_l) coordinate.")
        self._r0_m = validate_positive_scalar(self._r0_m, "r0_m")
        self._potential_offset = validate_finite_scalar(self._potential_offset, "potential_offset")

    def get_parameters(self) -> Dict[str, Any]:
        """Return a copy of the SIS model parameters in SI units."""
        return {
            "model_type": "sis",
            "sigma_v_m_s": self._sigma_v_m_s,
            "lens_center_m": self._lens_center_m.copy(),
            "lens_distance_m": self._lens_distance_m,
            "r0_m": self._r0_m,
            "potential_offset": self._potential_offset,
        }

    def potential(
        self,
        x: ScalarOrArray,
        y: ScalarOrArray,
        z: Optional[ScalarOrArray] = None,
    ) -> ScalarOrArray:
        """Evaluate SIS gravitational potential Phi(r) = 2 * sigma_v^2 * ln(r / r_0) + C."""
        x_arr, y_arr, z_arr, is_scalar = prepare_3d_coordinates(x, y, z, self._lens_distance_m)
        if self._sigma_v_m_s == 0.0:
            if is_scalar:
                return float(self._potential_offset)
            return np.full_like(x_arr, self._potential_offset, dtype=float)

        dx = x_arr - self._lens_center_m[0]
        dy = y_arr - self._lens_center_m[1]
        dz = z_arr - self._lens_distance_m
        singular = (dx == 0.0) & (dy == 0.0) & (dz == 0.0)
        r = safe_norm_3d(dx, dy, dz)

        out = np.empty_like(x_arr, dtype=float)
        nonzero = ~singular
        if np.any(nonzero):
            with np.errstate(divide="raise", over="raise", invalid="raise"):
                out[nonzero] = (
                    2.0 * (self._sigma_v_m_s * self._sigma_v_m_s) * np.log(r[nonzero] / self._r0_m)
                    + self._potential_offset
                )
        if np.any(singular):
            out[singular] = -np.inf

        if is_scalar:
            return float(out)
        return out

    def deflection_angle(
        self,
        xi_x: ScalarOrArray,
        xi_y: ScalarOrArray,
    ) -> Tuple[ScalarOrArray, ScalarOrArray]:
        """Evaluate SIS physical deflection vector alpha_hat(xi) in radians."""
        xi_x_arr, xi_y_arr, is_scalar = prepare_2d_coordinates(xi_x, xi_y, names=("xi_x", "xi_y"))
        if self._sigma_v_m_s == 0.0:
            if is_scalar:
                return 0.0, 0.0
            return np.zeros_like(xi_x_arr, dtype=float), np.zeros_like(xi_y_arr, dtype=float)

        dx = xi_x_arr - self._lens_center_m[0]
        dy = xi_y_arr - self._lens_center_m[1]
        singular = (dx == 0.0) & (dy == 0.0)
        b = safe_norm_2d(dx, dy)

        ax = np.empty_like(xi_x_arr, dtype=float)
        ay = np.empty_like(xi_y_arr, dtype=float)
        nonzero = ~singular
        if np.any(nonzero):
            with np.errstate(divide="raise", over="raise", invalid="raise"):
                alpha_mag = 4.0 * math.pi * ((self._sigma_v_m_s / C) ** 2)
                b_nz = b[nonzero]
                ax[nonzero] = alpha_mag * (dx[nonzero] / b_nz)
                ay[nonzero] = alpha_mag * (dy[nonzero] / b_nz)
        if np.any(singular):
            ax[singular] = np.nan
            ay[singular] = np.nan

        if is_scalar:
            return float(ax), float(ay)
        return ax, ay
