"""Abstract base class and shared numerical helpers for foreground mass models."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from physics.units import validate_positive_scalar

ScalarOrArray = Union[float, np.ndarray]


def prepare_2d_coordinates(
    x: ScalarOrArray,
    y: ScalarOrArray,
    names: Tuple[str, str] = ("x", "y"),
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Validate finiteness and broadcast 2D coordinate inputs to float64 arrays."""
    is_scalar = np.isscalar(x) and np.isscalar(y)
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if not np.all(np.isfinite(x_arr)):
        raise ValueError(f"{names[0]} must contain only finite values.")
    if not np.all(np.isfinite(y_arr)):
        raise ValueError(f"{names[1]} must contain only finite values.")
    x_b, y_b = np.broadcast_arrays(x_arr, y_arr)
    return np.array(x_b, dtype=float), np.array(y_b, dtype=float), is_scalar


def prepare_3d_coordinates(
    x: ScalarOrArray,
    y: ScalarOrArray,
    z: Optional[ScalarOrArray],
    default_z: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Validate finiteness and broadcast 3D coordinate inputs to float64 arrays."""
    z_eff = default_z if z is None else z
    is_scalar = np.isscalar(x) and np.isscalar(y) and (z is None or np.isscalar(z))
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    z_arr = np.asarray(z_eff, dtype=float)
    if not np.all(np.isfinite(x_arr)):
        raise ValueError("x must contain only finite values.")
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("y must contain only finite values.")
    if not np.all(np.isfinite(z_arr)):
        raise ValueError("z must contain only finite values.")
    x_b, y_b, z_b = np.broadcast_arrays(x_arr, y_arr, z_arr)
    return (
        np.array(x_b, dtype=float),
        np.array(y_b, dtype=float),
        np.array(z_b, dtype=float),
        is_scalar,
    )


def safe_norm_2d(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Compute 2D Euclidean distance without intermediate squaring overflow or underflow."""
    with np.errstate(divide="raise", over="raise", invalid="raise"):
        return np.hypot(dx, dy)


def safe_norm_3d(dx: np.ndarray, dy: np.ndarray, dz: np.ndarray) -> np.ndarray:
    """Compute 3D Euclidean distance via max-component scaling to prevent overflow/underflow."""
    abs_x = np.abs(dx)
    abs_y = np.abs(dy)
    abs_z = np.abs(dz)
    m = np.maximum(np.maximum(abs_x, abs_y), abs_z)
    out = np.zeros_like(m, dtype=float)
    nz = m > 0.0
    if np.any(nz):
        with np.errstate(divide="raise", over="raise", invalid="raise"):
            m_nz = m[nz]
            sx = dx[nz] / m_nz
            sy = dy[nz] / m_nz
            sz = dz[nz] / m_nz
            out[nz] = m_nz * np.sqrt(sx * sx + sy * sy + sz * sz)
    return out


class MassModel(ABC):
    """Common interface for single-plane foreground gravitational lens mass models."""

    def __init__(self, lens_distance_m: float) -> None:
        self._lens_distance_m: float = validate_positive_scalar(lens_distance_m, "lens_distance_m")

    @property
    def lens_distance(self) -> float:
        """Return the observer-to-lens distance D_l in meters."""
        return self._lens_distance_m

    @abstractmethod
    def potential(
        self,
        x: ScalarOrArray,
        y: ScalarOrArray,
        z: Optional[ScalarOrArray] = None,
    ) -> ScalarOrArray:
        """Evaluate gravitational potential Phi(x, y, z) in J/kg (m^2/s^2).

        When z is None, evaluates on the lens plane z = D_l.
        At exact lens singularities (r == 0 for massive components), returns -inf.
        """

    @abstractmethod
    def deflection_angle(
        self,
        xi_x: ScalarOrArray,
        xi_y: ScalarOrArray,
    ) -> Tuple[ScalarOrArray, ScalarOrArray]:
        """Evaluate 2D physical deflection angle vector alpha_hat(xi) in radians.

        Follows the outward radial convention (pointing from lens center toward ray).
        At exact lens singularities (b == 0 for massive components), returns (NaN, NaN).
        """

    @abstractmethod
    def get_parameters(self) -> Dict[str, Any]:
        """Return a dictionary describing the mass model and its SI parameters."""

    @abstractmethod
    def validate_parameters(self) -> None:
        """Validate all internal model parameters, raising ValueError if invalid."""
