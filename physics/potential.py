"""High-level gravitational potential interface delegating to MassModel instances."""

from typing import Optional

from physics.mass_models.base import MassModel, ScalarOrArray


def _require_mass_model(mass_model: MassModel) -> None:
    if not isinstance(mass_model, MassModel):
        raise TypeError("mass_model must be an instance of MassModel.")


def calculate_potential(
    mass_model: MassModel,
    x: ScalarOrArray,
    y: ScalarOrArray,
    z: Optional[ScalarOrArray] = None,
) -> ScalarOrArray:
    """Calculate gravitational potential Phi(x, y, z) using the provided mass model."""
    _require_mass_model(mass_model)
    return mass_model.potential(x, y, z=z)


def calculate_lens_plane_potential(
    mass_model: MassModel,
    x: ScalarOrArray,
    y: ScalarOrArray,
) -> ScalarOrArray:
    """Calculate gravitational potential Phi(x, y, D_l) on the lens plane."""
    _require_mass_model(mass_model)
    return mass_model.potential(x, y, z=mass_model.lens_distance)
