"""Physical and astronomical constants in SI units for the gravitational lensing engine."""

import math

# Speed of light in vacuum [m/s] (exact SI definition)
C: float = 299_792_458.0

# Newtonian gravitational constant [m^3 kg^-1 s^-2] (CODATA 2018/2022)
G: float = 6.67430e-11

# Nominal solar mass [kg] (consistent with IAU 2015 (GM)_sun / G)
M_SUN: float = 1.98841e30

# Length conversions to meters [m]
KM: float = 1_000.0
JULIAN_YEAR_SECONDS: float = 365.25 * 86_400.0
LIGHT_YEAR: float = C * JULIAN_YEAR_SECONDS  # 9.4607304725808e15 m

# Angular conversions to radians [rad]
DEG_TO_RAD: float = math.pi / 180.0
ARCSEC_TO_RAD: float = math.pi / (180.0 * 3600.0)
