"""Backward-mapped forward gravitational lensing simulations."""

from typing import Any, Dict, Union

import numpy as np

from physics.lens_equation import solve_lens_equation
from physics.mass_models.base import MassModel
from simulation.image_coordinates import (
    angular_to_source_pixels,
    bilinear_sample,
    image_plane_grid,
)
from simulation.sources import ImageSource, PointSourceCollection

SourceInput = Union[ImageSource, PointSourceCollection]


def simulate_forward(
    source: SourceInput,
    mass_model: MassModel,
    *,
    resolution: int = 1024,
    field_of_view_rad: float,
) -> Dict[str, Any]:
    """Generate a lensed image by backward ray mapping.

    ImageSource inputs are sampled by bilinear interpolation. Point sources are
    represented numerically by a Gaussian deposition kernel whose angular sigma
    in source-plane beta coordinates is half the output angular pixel scale.
    This is a numerical sampling convention, not a physical source radius or
    luminosity.
    """
    if not isinstance(mass_model, MassModel):
        raise TypeError("mass_model must be an instance of MassModel.")
    if not isinstance(source, (ImageSource, PointSourceCollection)):
        raise TypeError("source must be an ImageSource or PointSourceCollection.")

    theta_x, theta_y, pixel_scale = image_plane_grid(resolution, field_of_view_rad)
    lensed = np.zeros((resolution, resolution), dtype=np.float64)
    mapping: Dict[str, Any] = {
        "theta_x_rad": theta_x,
        "theta_y_rad": theta_y,
        "pixel_scale_rad": pixel_scale,
    }

    if isinstance(source, ImageSource):
        source.validate(lens_distance_m=mass_model.lens_distance)
        beta_x, beta_y = solve_lens_equation(
            theta_x, theta_y, mass_model, d_s_m=source.distance_m
        )
        columns, rows = angular_to_source_pixels(beta_x, beta_y, source)
        lensed = bilinear_sample(source.image, columns, rows, outside_value=0.0)
        metadata = source.to_metadata(lens_distance_m=mass_model.lens_distance)
        mapping.update({"beta_x_rad": beta_x, "beta_y_rad": beta_y,
                        "source_columns": columns, "source_rows": rows})
        mode = "image"

    else:
        source.validate(lens_distance_m=mass_model.lens_distance)
        contributions = []
        for point_source in source:
            point_source.lens_to_source_distance(mass_model.lens_distance)  # validate D_s > D_l
            beta_x, beta_y = solve_lens_equation(
                theta_x, theta_y, mass_model, d_s_m=point_source.distance_m
            )
            source_beta_x, source_beta_y = point_source.angular_position()

            # beta_x/beta_y are source-plane angular coordinates (radians).
            # Their unlensed sampling interval is the output angular pixel scale.
            # Do not multiply by D_ls/D_s here: that distance ratio is already
            # included in the lens equation used to calculate beta. A Gaussian
            # with half-pixel sigma provides a finite, consistently sampled
            # numerical representation of an ideal point emitter.
            sigma = 0.5 * pixel_scale
            if sigma <= 0.0 or not np.isfinite(sigma):
                raise ValueError("The numerical point-source sampling scale is invalid.")
            dx = (beta_x - source_beta_x) / sigma
            dy = (beta_y - source_beta_y) / sigma
            exponent = -0.5 * (dx * dx + dy * dy)
            contribution = np.zeros_like(lensed)
            valid = np.isfinite(exponent) & (exponent >= -745.0)
            contribution[valid] = (
                point_source.relative_brightness * np.exp(exponent[valid])
            )
            lensed += contribution
            contributions.append({
                "source": point_source.to_metadata(lens_distance_m=mass_model.lens_distance),
                "numerical_profile": "Gaussian; sigma = 0.5 * output angular pixel scale in beta coordinates",
            })
        metadata = source.to_metadata(lens_distance_m=mass_model.lens_distance)
        mapping["point_source_contributions"] = contributions
        mode = "point_sources"

    return {
        "lensed_image": lensed,
        "source_mode": mode,
        "source_metadata": metadata,
        "mass_model_parameters": mass_model.get_parameters(),
        "lens_distance_m": mass_model.lens_distance,
        "resolution": resolution,
        "field_of_view_rad": float(field_of_view_rad),
        "pixel_scale_rad": pixel_scale,
        "mapping": mapping,
    }
