"""Centralized unit conversion and physical-domain validation utilities.

All user-facing inputs (solar masses, light-years, km/s, arcseconds) are
converted to consistent SI units (kg, m, m/s, rad) through this module.
"""

from typing import Union

import numpy as np

from physics.constants import ARCSEC_TO_RAD, KM, LIGHT_YEAR, M_SUN

ArrayLike = Union[float, int, np.floating, np.integer, np.ndarray, list, tuple]


def validate_finite_scalar(value: float, name: str) -> float:
    """Validate that a value is a finite real scalar and return it as float."""
    if not np.isscalar(value) or isinstance(value, (bool, np.bool_, complex, str, bytes)):
        raise ValueError(f"{name} must be a finite real scalar.")
    scalar = float(value)
    if not np.isfinite(scalar):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return scalar


def validate_positive_scalar(value: float, name: str) -> float:
    """Validate that a scalar value is finite and strictly positive (> 0)."""
    scalar = validate_finite_scalar(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be strictly positive (> 0), got {scalar}.")
    return scalar


def validate_non_negative_scalar(value: float, name: str) -> float:
    """Validate that a scalar value is finite and non-negative (>= 0)."""
    scalar = validate_finite_scalar(value, name)
    if scalar < 0.0:
        raise ValueError(f"{name} must be non-negative (>= 0), got {scalar}.")
    return scalar


def validate_lens_source_distances(d_l_m: float, d_s_m: float) -> float:
    """Validate 0 < D_l < D_s and return the lens-to-source distance D_ls = D_s - D_l."""
    d_l = validate_positive_scalar(d_l_m, "d_l_m")
    d_s = validate_positive_scalar(d_s_m, "d_s_m")
    if d_l >= d_s:
        raise ValueError(
            f"Lens distance D_l ({d_l}) must be strictly less than source distance D_s ({d_s})."
        )
    return float(d_s - d_l)


def _scale_with_validation(value: ArrayLike, factor: float, name: str) -> Union[float, np.ndarray]:
    """Validate finiteness and multiply a scalar or array-like by a conversion factor."""
    is_scalar = np.isscalar(value)
    if is_scalar and isinstance(value, (bool, np.bool_, complex, str, bytes)):
        raise ValueError(f"{name} must be numeric.")
    arr = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    converted = arr * factor
    if is_scalar:
        return float(converted)
    return converted


def solar_masses_to_kg(mass_msun: ArrayLike) -> Union[float, np.ndarray]:
    """Convert mass from solar masses (M_sun) to kilograms (kg)."""
    return _scale_with_validation(mass_msun, M_SUN, "mass_msun")


def kg_to_solar_masses(mass_kg: ArrayLike) -> Union[float, np.ndarray]:
    """Convert mass from kilograms (kg) to solar masses (M_sun)."""
    return _scale_with_validation(mass_kg, 1.0 / M_SUN, "mass_kg")


def ly_to_meters(distance_ly: ArrayLike) -> Union[float, np.ndarray]:
    """Convert distance or position from light-years (ly) to meters (m)."""
    return _scale_with_validation(distance_ly, LIGHT_YEAR, "distance_ly")


def meters_to_ly(distance_m: ArrayLike) -> Union[float, np.ndarray]:
    """Convert distance or position from meters (m) to light-years (ly)."""
    return _scale_with_validation(distance_m, 1.0 / LIGHT_YEAR, "distance_m")


def km_to_meters(distance_km: ArrayLike) -> Union[float, np.ndarray]:
    """Convert distance from kilometers (km) to meters (m)."""
    return _scale_with_validation(distance_km, KM, "distance_km")


def meters_to_km(distance_m: ArrayLike) -> Union[float, np.ndarray]:
    """Convert distance from meters (m) to kilometers (km)."""
    return _scale_with_validation(distance_m, 1.0 / KM, "distance_m")


def km_s_to_m_s(velocity_km_s: ArrayLike) -> Union[float, np.ndarray]:
    """Convert velocity from kilometers per second (km/s) to meters per second (m/s)."""
    return _scale_with_validation(velocity_km_s, KM, "velocity_km_s")


def m_s_to_km_s(velocity_m_s: ArrayLike) -> Union[float, np.ndarray]:
    """Convert velocity from meters per second (m/s) to kilometers per second (km/s)."""
    return _scale_with_validation(velocity_m_s, 1.0 / KM, "velocity_m_s")


def arcsec_to_rad(angle_arcsec: ArrayLike) -> Union[float, np.ndarray]:
    """Convert angle from arcseconds (arcsec) to radians (rad)."""
    return _scale_with_validation(angle_arcsec, ARCSEC_TO_RAD, "angle_arcsec")


def rad_to_arcsec(angle_rad: ArrayLike) -> Union[float, np.ndarray]:
    """Convert angle from radians (rad) to arcseconds (arcsec)."""
    return _scale_with_validation(angle_rad, 1.0 / ARCSEC_TO_RAD, "angle_rad")
