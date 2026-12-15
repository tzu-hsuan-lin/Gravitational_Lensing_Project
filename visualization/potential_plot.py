"""Two-dimensional equipotential contour plot on the foreground lens plane."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from physics.mass_models.base import MassModel
from physics.mass_models.point_mass import PointMassModel
from physics.potential import calculate_lens_plane_potential
from physics.units import ly_to_meters, meters_to_ly



def recommended_potential_half_width_ly(
    mass_model: MassModel,
    fallback_half_width_ly: float,
) -> float:
    """Choose a lens-focused field of view when multiple point masses are used."""
    if not np.isfinite(fallback_half_width_ly) or fallback_half_width_ly <= 0:
        raise ValueError("fallback_half_width_ly must be finite and positive.")

    if isinstance(mass_model, PointMassModel) and mass_model.num_masses > 1:
        positions_ly = np.asarray(
            meters_to_ly(mass_model.get_parameters()["positions_m"]),
            dtype=float,
        )
        transverse_extent = float(np.max(np.abs(positions_ly)))
        # Keep all components comfortably inside the plot while making their
        # separation occupy enough pixels to distinguish individual lenses.
        return max(1.0e3, 2.0 * transverse_extent)

    return float(fallback_half_width_ly)

def calculate_potential_grid(
    mass_model: MassModel,
    half_width_ly: float,
    *,
    resolution: int = 301,
):
    """Return x/y coordinates (ly) and Phi(x, y, D_l) on a square lens-plane grid."""
    if not np.isfinite(half_width_ly) or half_width_ly <= 0:
        raise ValueError("half_width_ly must be finite and positive.")
    if int(resolution) < 32:
        raise ValueError("resolution must be at least 32.")

    axis_ly = np.linspace(
        -float(half_width_ly),
        float(half_width_ly),
        int(resolution),
    )
    axis_m = np.asarray(ly_to_meters(axis_ly), dtype=float)

    xx_m, yy_m = np.meshgrid(axis_m, axis_m)

    phi = np.asarray(
        calculate_lens_plane_potential(mass_model, xx_m, yy_m),
        dtype=float,
    )

    # Exact singularities are excluded from the contour calculation.
    phi[~np.isfinite(phi)] = np.nan

    return axis_ly, axis_ly.copy(), phi


def plot_potential_contour(
    mass_model: MassModel,
    half_width_ly: float,
    *,
    resolution: int = 301,
    levels: int = 10,
):
    """Plot equipotential contour lines on the lens plane."""
    x_ly, y_ly, phi = calculate_potential_grid(
        mass_model,
        half_width_ly,
        resolution=resolution,
    )

    finite = phi[np.isfinite(phi)]

    if finite.size == 0:
        raise ValueError("The potential grid contains no finite values.")

    # Percentile limits prevent point-mass singularities from compressing
    # all other contour levels into a very small range.
    lower, upper = np.nanpercentile(finite, [3.0, 97.0])

    if not np.isfinite(lower + upper) or np.isclose(lower, upper):
        lower = float(np.nanmin(finite))
        upper = float(np.nanmax(finite))

    if np.isclose(lower, upper):
        raise ValueError(
            "The potential is constant across the selected plotting region."
        )

    contour_levels = np.linspace(
        lower,
        upper,
        max(4, int(levels)),
    )

    fig, ax = plt.subplots(
        figsize=(7.2, 6.2),
        constrained_layout=True,
    )

    contours = ax.contour(
        x_ly,
        y_ly,
        phi,
        levels=contour_levels,
        colors="#f0b44d",
        linewidths=1.25,
        linestyles="solid",
        corner_mask=True,
    )

    # Mark every lens component explicitly. This makes the N-point-mass
    # configuration visible even when the equipotential shape changes subtly.
    params = mass_model.get_parameters()
    if params.get("model_type") == "point_mass":
        positions_ly = np.asarray(meters_to_ly(params["positions_m"]), dtype=float)
        ax.scatter(
            positions_ly[:, 0], positions_ly[:, 1],
            marker="x", s=52, linewidths=1.8,
            color="#f3f6fb", zorder=5, label="Point-mass lens",
        )
        for index, (x_pos, y_pos) in enumerate(positions_ly):
            ax.annotate(
                f"M{index + 1}", (x_pos, y_pos),
                xytext=(6, 6), textcoords="offset points",
                color="#f3f6fb", fontsize=8, zorder=6,
            )
        if len(positions_ly) > 1:
            ax.legend(loc="upper right", fontsize=8, framealpha=0.35)
    elif params.get("model_type") == "sis":
        center_ly = np.asarray(meters_to_ly(params["lens_center_m"]), dtype=float)
        ax.scatter(
            [center_ly[0]], [center_ly[1]], marker="x", s=52,
            linewidths=1.8, color="#f3f6fb", zorder=5,
        )

    ax.clabel(
        contours,
        inline=True,
        fontsize=7,
        fmt="%.2e",
        colors="#e8edf5",
    )

    ax.set_aspect("equal", adjustable="box")

    ax.set_title(
        r"Lens-plane equipotential contours: $\Phi(x,y,D_l)$"
    )
    ax.set_xlabel("x on lens plane (ly)")
    ax.set_ylabel("y on lens plane (ly)")

    ax.grid(
        True,
        color="#697386",
        alpha=0.18,
        linewidth=0.5,
    )

    ax.set_facecolor("#111722")
    fig.patch.set_facecolor("#111722")

    ax.tick_params(colors="#e8edf5")
    ax.xaxis.label.set_color("#e8edf5")
    ax.yaxis.label.set_color("#e8edf5")
    ax.title.set_color("#f3f6fb")

    for spine in ax.spines.values():
        spine.set_color("#687386")

    return fig


# Backwards-compatible 1D profile helpers retained for older notebooks/tests.
def calculate_potential_profile(
    mass_model: MassModel,
    half_width_ly: float,
    *,
    resolution: int = 301,
    y_cut_ly: float = 0.0,
):
    """Return Phi(x, y_cut, D_l) along a horizontal lens-plane cut."""
    if not np.isfinite(half_width_ly) or half_width_ly <= 0:
        raise ValueError("half_width_ly must be finite and positive.")
    if int(resolution) < 2:
        raise ValueError("resolution must be at least 2.")
    if not np.isfinite(y_cut_ly):
        raise ValueError("y_cut_ly must be finite.")

    x_ly = np.linspace(-float(half_width_ly), float(half_width_ly), int(resolution))
    y_ly = np.full_like(x_ly, float(y_cut_ly))
    phi = np.asarray(
        calculate_lens_plane_potential(
            mass_model,
            np.asarray(ly_to_meters(x_ly), dtype=float),
            np.asarray(ly_to_meters(y_ly), dtype=float),
        ),
        dtype=float,
    )
    phi[~np.isfinite(phi)] = np.nan
    return x_ly, phi


def plot_potential_profile(
    mass_model: MassModel,
    half_width_ly: float,
    *,
    resolution: int = 301,
    y_cut_ly: float = 0.0,
):
    """Plot a legacy 1D potential cut; the application uses 2D contours."""
    x_ly, phi = calculate_potential_profile(
        mass_model,
        half_width_ly,
        resolution=resolution,
        y_cut_ly=y_cut_ly,
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    ax.plot(x_ly, phi, color="#f0b44d", linewidth=1.4)
    ax.set_xlabel("x on lens plane (ly)")
    ax.set_ylabel("Gravitational potential (m²/s²)")
    ax.set_title("Lens-plane potential profile")
    ax.grid(True, alpha=0.2)
    return fig
