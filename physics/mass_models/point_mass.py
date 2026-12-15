"""Point-mass gravitational lens model supporting N = 1 and N > 1 in one framework."""

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from physics.constants import C, G
from physics.mass_models.base import (
    MassModel,
    ScalarOrArray,
    prepare_2d_coordinates,
    prepare_3d_coordinates,
    safe_norm_2d,
    safe_norm_3d,
)
from physics.units import (
    ly_to_meters,
    solar_masses_to_kg,
    validate_finite_scalar,
    validate_non_negative_scalar,
    validate_positive_scalar,
)


class PointMassModel(MassModel):
    """Single-plane gravitational lens model of N point masses (N >= 1).

    A single point mass is the special case N = 1; multiple point masses (N > 1)
    share the exact same calculation framework via superposition.
    """

    def __init__(
        self,
        masses_kg: Sequence[float],
        positions_m: Sequence[Tuple[float, float]],
        lens_distance_m: float,
    ) -> None:
        super().__init__(lens_distance_m=lens_distance_m)
        self._masses_kg = np.asarray(masses_kg, dtype=float)
        self._positions_m = np.asarray(positions_m, dtype=float)
        self.validate_parameters()

    @classmethod
    def from_user_units(
        cls,
        masses_msun: Sequence[float],
        positions_ly: Sequence[Tuple[float, float]],
        lens_distance_ly: float,
    ) -> "PointMassModel":
        """Construct a PointMassModel from solar masses and light-years."""
        masses_kg = solar_masses_to_kg(np.asarray(masses_msun, dtype=float))
        positions_m = ly_to_meters(np.asarray(positions_ly, dtype=float))
        lens_distance_m = float(ly_to_meters(float(lens_distance_ly)))
        return cls(
            masses_kg=masses_kg,
            positions_m=positions_m,
            lens_distance_m=lens_distance_m,
        )

    @property
    def num_masses(self) -> int:
        """Return the number of point-mass components N."""
        return int(self._masses_kg.shape[0])

    def add_mass(self, mass_kg: float, position_m: Tuple[float, float]) -> None:
        """Append a new point-mass component on the lens plane."""
        valid_mass = validate_non_negative_scalar(mass_kg, "mass_kg")
        pos_arr = np.asarray(position_m, dtype=float)
        if pos_arr.shape != (2,) or not np.all(np.isfinite(pos_arr)):
            raise ValueError("position_m must be a finite 2-element (x, y) coordinate.")
        self._masses_kg = np.append(self._masses_kg, valid_mass)
        self._positions_m = np.vstack([self._positions_m, pos_arr.reshape(1, 2)])
        self.validate_parameters()

    def remove_mass(self, index: int) -> None:
        """Remove a point-mass component by index while keeping at least one mass."""
        if not isinstance(index, (int, np.integer)):
            raise IndexError("index must be an integer.")
        n = self.num_masses
        if index < -n or index >= n:
            raise IndexError(f"Point mass index {index} out of range for {n} masses.")
        if n <= 1:
            raise ValueError("Cannot remove the last remaining point mass.")
        norm_idx = index if index >= 0 else n + index
        self._masses_kg = np.delete(self._masses_kg, norm_idx)
        self._positions_m = np.delete(self._positions_m, norm_idx, axis=0)

    def validate_parameters(self) -> None:
        """Validate all point-mass parameters in SI units."""
        self._lens_distance_m = validate_positive_scalar(self._lens_distance_m, "lens_distance_m")
        if self._masses_kg.ndim != 1 or self._masses_kg.shape[0] < 1:
            raise ValueError("masses_kg must be a non-empty 1D sequence.")
        if not np.all(np.isfinite(self._masses_kg)):
            raise ValueError("masses_kg must contain only finite values.")
        if np.any(self._masses_kg < 0.0):
            raise ValueError("masses_kg must be non-negative (>= 0).")

        n = self._masses_kg.shape[0]
        if self._positions_m.ndim != 2 or self._positions_m.shape != (n, 2):
            raise ValueError(f"positions_m must have shape ({n}, 2) matching masses_kg.")
        if not np.all(np.isfinite(self._positions_m)):
            raise ValueError("positions_m must contain only finite values.")
        for idx, val in enumerate(self._positions_m.ravel()):
            validate_finite_scalar(float(val), f"positions_m[{idx}]")

    def get_parameters(self) -> Dict[str, Any]:
        """Return a copy of the model parameters in SI units."""
        return {
            "model_type": "point_mass",
            "num_masses": self.num_masses,
            "masses_kg": self._masses_kg.copy(),
            "positions_m": self._positions_m.copy(),
            "lens_distance_m": self._lens_distance_m,
        }

    def potential(
        self,
        x: ScalarOrArray,
        y: ScalarOrArray,
        z: Optional[ScalarOrArray] = None,
    ) -> ScalarOrArray:
        """Evaluate total Newtonian gravitational potential Phi_total(r) = -sum G M_i / |r - r_i|."""
        x_arr, y_arr, z_arr, is_scalar = prepare_3d_coordinates(x, y, z, self._lens_distance_m)
        total = np.zeros_like(x_arr, dtype=float)
        dz = z_arr - self._lens_distance_m

        for mass_kg, (x_i, y_i) in zip(self._masses_kg, self._positions_m):
            if mass_kg == 0.0:
                continue
            dx = x_arr - x_i
            dy = y_arr - y_i
            singular = (dx == 0.0) & (dy == 0.0) & (dz == 0.0)
            r = safe_norm_3d(dx, dy, dz)

            nonzero = ~singular
            if np.any(nonzero):
                with np.errstate(divide="raise", over="raise", invalid="raise"):
                    total[nonzero] += (-G * mass_kg) / r[nonzero]
            if np.any(singular):
                total[singular] = -np.inf

        if is_scalar:
            return float(total)
        return total

    def deflection_angle(
        self,
        xi_x: ScalarOrArray,
        xi_y: ScalarOrArray,
    ) -> Tuple[ScalarOrArray, ScalarOrArray]:
        """Evaluate total physical deflection alpha_hat_total(xi) in radians."""
        xi_x_arr, xi_y_arr, is_scalar = prepare_2d_coordinates(xi_x, xi_y, names=("xi_x", "xi_y"))
        ax = np.zeros_like(xi_x_arr, dtype=float)
        ay = np.zeros_like(xi_y_arr, dtype=float)
        c_sq = C * C

        for mass_kg, (x_i, y_i) in zip(self._masses_kg, self._positions_m):
            if mass_kg == 0.0:
                continue
            dx = xi_x_arr - x_i
            dy = xi_y_arr - y_i
            singular = (dx == 0.0) & (dy == 0.0)
            b = safe_norm_2d(dx, dy)

            nonzero = ~singular
            if np.any(nonzero):
                with np.errstate(divide="raise", over="raise", invalid="raise"):
                    prefactor = (4.0 * G * mass_kg) / c_sq
                    b_nz = b[nonzero]
                    # Divide sequentially by b_nz so small nonzero distances never underflow b^2
                    scale = prefactor / b_nz
                    ax[nonzero] += scale * (dx[nonzero] / b_nz)
                    ay[nonzero] += scale * (dy[nonzero] / b_nz)
            if np.any(singular):
                ax[singular] = np.nan
                ay[singular] = np.nan

        if is_scalar:
            return float(ax), float(ay)
        return ax, ay
