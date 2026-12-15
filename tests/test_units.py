"""Tests for physical constants and centralized SI unit conversions."""

import math
import numpy as np
import pytest


def _import_units_and_constants():
    from physics import constants, units

    return constants, units


# Independent reference values from CODATA 2018/2022 & IAU definitions
C_EXACT_M_S = 299_792_458.0
G_CODATA_SI = 6.67430e-11
JULIAN_YEAR_SECONDS = 365.25 * 86_400.0
LIGHT_YEAR_EXACT_M = C_EXACT_M_S * JULIAN_YEAR_SECONDS  # 9.4607304725808e15 m
M_SUN_IAU_KG = 1.98841e30  # Approximate conversion from IAU nominal solar GM using adopted G
KM_EXACT_M = 1_000.0
ARCSEC_EXACT_RAD = math.pi / (180.0 * 3600.0)


def test_physical_constants_match_standard_si_values():
    """Verify physical constants match exact/standard SI reference values."""
    constants, _ = _import_units_and_constants()

    np.testing.assert_allclose(constants.C, C_EXACT_M_S, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(constants.G, G_CODATA_SI, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(constants.LIGHT_YEAR, LIGHT_YEAR_EXACT_M, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(constants.M_SUN, M_SUN_IAU_KG, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(constants.KM, KM_EXACT_M, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(constants.ARCSEC_TO_RAD, ARCSEC_EXACT_RAD, rtol=1e-15, atol=0.0)


def test_solar_mass_conversions_scalar_and_array():
    """Verify M_sun <-> kg conversions and round-trip consistency."""
    constants, units = _import_units_and_constants()

    mass_msun = 2.5
    expected_kg = mass_msun * constants.M_SUN
    actual_kg = units.solar_masses_to_kg(mass_msun)
    np.testing.assert_allclose(actual_kg, expected_kg, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(units.kg_to_solar_masses(actual_kg), mass_msun, rtol=1e-15, atol=0.0)

    arr_msun = np.array([0.0, 1.0, 1.5e11])
    arr_kg = units.solar_masses_to_kg(arr_msun)
    assert isinstance(arr_kg, np.ndarray)
    np.testing.assert_allclose(arr_kg, arr_msun * constants.M_SUN, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(units.kg_to_solar_masses(arr_kg), arr_msun, rtol=1e-15, atol=0.0)


def test_light_year_conversions_scalar_and_array():
    """Verify ly <-> m conversions match exact Julian light-year definition."""
    _, units = _import_units_and_constants()

    dist_ly = 1.0e8
    expected_m = dist_ly * LIGHT_YEAR_EXACT_M
    actual_m = units.ly_to_meters(dist_ly)
    np.testing.assert_allclose(actual_m, expected_m, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(units.meters_to_ly(actual_m), dist_ly, rtol=1e-15, atol=0.0)

    arr_ly = np.array([-2.5e3, 0.0, 4.2e9])
    arr_m = units.ly_to_meters(arr_ly)
    assert isinstance(arr_m, np.ndarray)
    np.testing.assert_allclose(arr_m, arr_ly * LIGHT_YEAR_EXACT_M, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(units.meters_to_ly(arr_m), arr_ly, rtol=1e-15, atol=0.0)


def test_velocity_and_kilometer_conversions():
    """Verify km/s <-> m/s and km <-> m conversions."""
    _, units = _import_units_and_constants()

    v_km_s = np.array([0.0, 220.0, 350.5])
    v_m_s = units.km_s_to_m_s(v_km_s)
    np.testing.assert_allclose(v_m_s, v_km_s * 1_000.0, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(units.m_s_to_km_s(v_m_s), v_km_s, rtol=1e-15, atol=0.0)

    d_km = 150.0
    d_m = units.km_to_meters(d_km)
    np.testing.assert_allclose(d_m, 150_000.0, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(units.meters_to_km(d_m), d_km, rtol=1e-15, atol=0.0)


def test_angle_conversions():
    """Verify arcsec <-> rad conversions."""
    _, units = _import_units_and_constants()

    angles_arcsec = np.array([-1.5, 0.0, 2.0, 3600.0])
    angles_rad = units.arcsec_to_rad(angles_arcsec)
    np.testing.assert_allclose(angles_rad, angles_arcsec * ARCSEC_EXACT_RAD, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(units.rad_to_arcsec(angles_rad), angles_arcsec, rtol=1e-15, atol=0.0)


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_unit_conversions_reject_non_finite_values(bad_val):
    """Ensure non-finite inputs raise ValueError rather than propagating silently."""
    _, units = _import_units_and_constants()

    with pytest.raises(ValueError):
        units.solar_masses_to_kg(bad_val)
    with pytest.raises(ValueError):
        units.ly_to_meters(bad_val)
    with pytest.raises(ValueError):
        units.km_s_to_m_s(bad_val)
    with pytest.raises(ValueError):
        units.arcsec_to_rad(bad_val)
