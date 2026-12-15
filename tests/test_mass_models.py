"""Tests for the common MassModel interface, PointMassModel, and SISModel."""

import numpy as np
import pytest


def _import_mass_models():
    from physics import constants, units
    from physics.mass_models.base import MassModel
    from physics.mass_models.point_mass import PointMassModel
    from physics.mass_models.sis import SISModel

    return constants, units, MassModel, PointMassModel, SISModel


def test_mass_model_is_abstract_and_models_inherit_from_it():
    """Verify MassModel defines a common abstract interface implemented by both models."""
    _, _, MassModel, PointMassModel, SISModel = _import_mass_models()

    with pytest.raises(TypeError):
        MassModel()

    assert issubclass(PointMassModel, MassModel)
    assert issubclass(SISModel, MassModel)


def test_point_mass_model_single_and_multiple_share_same_class():
    """Verify N=1 and N>1 use the same PointMassModel class and support add/remove."""
    constants, _, _, PointMassModel, _ = _import_mass_models()

    d_l = 1.0e24
    pm = PointMassModel(
        masses_kg=[2.0e30],
        positions_m=[(1.0e15, -2.0e15)],
        lens_distance_m=d_l,
    )
    assert pm.num_masses == 1
    assert pm.lens_distance == pytest.approx(d_l, rel=0.0, abs=0.0)

    pm.add_mass(mass_kg=3.0e30, position_m=(-5.0e14, 4.0e14))
    assert pm.num_masses == 2

    params = pm.get_parameters()
    assert params["model_type"] == "point_mass"
    assert params["num_masses"] == 2
    np.testing.assert_allclose(params["masses_kg"], [2.0e30, 3.0e30], rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(
        params["positions_m"],
        [[1.0e15, -2.0e15], [-5.0e14, 4.0e14]],
        rtol=1e-15,
        atol=0.0,
    )
    np.testing.assert_allclose(params["lens_distance_m"], d_l, rtol=1e-15, atol=0.0)

    pm.remove_mass(0)
    assert pm.num_masses == 1
    params_after = pm.get_parameters()
    np.testing.assert_allclose(params_after["masses_kg"], [3.0e30], rtol=1e-15, atol=0.0)

    # Also check user-unit construction matches SI conversion
    pm_user = PointMassModel.from_user_units(
        masses_msun=[10.0],
        positions_ly=[(1.5, -0.5)],
        lens_distance_ly=1.0e8,
    )
    params_user = pm_user.get_parameters()
    np.testing.assert_allclose(
        params_user["masses_kg"], [10.0 * constants.M_SUN], rtol=1e-15, atol=0.0
    )
    np.testing.assert_allclose(
        params_user["positions_m"],
        [[1.5 * constants.LIGHT_YEAR, -0.5 * constants.LIGHT_YEAR]],
        rtol=1e-15,
        atol=0.0,
    )
    np.testing.assert_allclose(
        params_user["lens_distance_m"], 1.0e8 * constants.LIGHT_YEAR, rtol=1e-15, atol=0.0
    )


def test_point_mass_model_validation_errors():
    """Verify invalid PointMassModel parameters raise appropriate errors."""
    _, _, _, PointMassModel, _ = _import_mass_models()

    # Empty mass list
    with pytest.raises(ValueError):
        PointMassModel(masses_kg=[], positions_m=[], lens_distance_m=1.0e20)

    # Length mismatch
    with pytest.raises(ValueError):
        PointMassModel(masses_kg=[1.0e30, 2.0e30], positions_m=[(0.0, 0.0)], lens_distance_m=1.0e20)

    # Negative mass
    with pytest.raises(ValueError):
        PointMassModel(masses_kg=[-1.0e30], positions_m=[(0.0, 0.0)], lens_distance_m=1.0e20)

    # Non-positive lens distance
    with pytest.raises(ValueError):
        PointMassModel(masses_kg=[1.0e30], positions_m=[(0.0, 0.0)], lens_distance_m=0.0)
    with pytest.raises(ValueError):
        PointMassModel(masses_kg=[1.0e30], positions_m=[(0.0, 0.0)], lens_distance_m=-1.0e20)

    # Non-finite mass or position
    with pytest.raises(ValueError):
        PointMassModel(masses_kg=[np.nan], positions_m=[(0.0, 0.0)], lens_distance_m=1.0e20)
    with pytest.raises(ValueError):
        PointMassModel(masses_kg=[1.0e30], positions_m=[(np.inf, 0.0)], lens_distance_m=1.0e20)

    # Cannot remove the last remaining mass or invalid index
    pm = PointMassModel(masses_kg=[1.0e30], positions_m=[(0.0, 0.0)], lens_distance_m=1.0e20)
    with pytest.raises((ValueError, IndexError)):
        pm.remove_mass(0)
    with pytest.raises(IndexError):
        pm.remove_mass(5)


def test_sis_model_construction_and_validation():
    """Verify SISModel construction (SI and user units) and parameter validation."""
    constants, _, _, _, SISModel = _import_mass_models()

    sis = SISModel.from_user_units(
        sigma_v_km_s=220.0,
        lens_center_ly=(2.0, -3.0),
        lens_distance_ly=1.0e9,
    )
    params = sis.get_parameters()
    assert params["model_type"] == "sis"
    np.testing.assert_allclose(params["sigma_v_m_s"], 220_000.0, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(
        params["lens_center_m"],
        [2.0 * constants.LIGHT_YEAR, -3.0 * constants.LIGHT_YEAR],
        rtol=1e-15,
        atol=0.0,
    )
    np.testing.assert_allclose(
        params["lens_distance_m"], 1.0e9 * constants.LIGHT_YEAR, rtol=1e-15, atol=0.0
    )

    # Zero velocity dispersion should be allowed
    sis_zero = SISModel(sigma_v_m_s=0.0, lens_center_m=(0.0, 0.0), lens_distance_m=1.0e24)
    sis_zero.validate_parameters()

    # Invalid parameters
    with pytest.raises(ValueError):
        SISModel(sigma_v_m_s=-100.0, lens_center_m=(0.0, 0.0), lens_distance_m=1.0e24)
    with pytest.raises(ValueError):
        SISModel(sigma_v_m_s=2.0e5, lens_center_m=(0.0, 0.0), lens_distance_m=0.0)
    with pytest.raises(ValueError):
        SISModel(sigma_v_m_s=2.0e5, lens_center_m=(0.0, 0.0), lens_distance_m=1.0e24, r0_m=0.0)
    with pytest.raises(ValueError):
        SISModel(sigma_v_m_s=np.nan, lens_center_m=(0.0, 0.0), lens_distance_m=1.0e24)
