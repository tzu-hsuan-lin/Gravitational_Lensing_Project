"""Interactive 3D spatial configuration and conceptual spatial-grid deformation."""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
import plotly.graph_objects as go

from physics.mass_models.base import MassModel
from physics.mass_models.point_mass import PointMassModel
from physics.mass_models.sis import SISModel
from physics.units import ly_to_meters, meters_to_ly
from simulation.sources import ImageSource, PointSourceCollection


def _ly(value_m: Any) -> np.ndarray:
    return np.asarray(meters_to_ly(value_m), dtype=float)


def create_spatial_scene(
    mass_model: MassModel,
    source: Optional[Any] = None,
    *,
    source_distance_ly: Optional[float] = None,
    grid_resolution: int = 17,
    deformation_scale: float = 0.12,
) -> go.Figure:
    """Create an interactive 3D scene; z (line of sight) is the horizontal axis."""
    if isinstance(source, (PointSourceCollection, ImageSource)):
        source.validate(lens_distance_m=mass_model.lens_distance)
    dl = float(_ly(mass_model.lens_distance))
    params = mass_model.get_parameters()
    fig = go.Figure()

    # Choose the transverse plotting scale from the actual lens positions and
    # projected source positions. Scaling x/y by D_l made ordinary separations
    # (a few thousand ly) microscopic beside a billion-light-year line of sight,
    # so multiple lens markers visually collapsed into one marker.
    if isinstance(mass_model, PointMassModel):
        configured_lens_xy = _ly(params["positions_m"])
    elif isinstance(mass_model, SISModel):
        configured_lens_xy = np.asarray(
            _ly(params["lens_center_m"]), dtype=float
        ).reshape(1, 2)
    else:
        configured_lens_xy = np.zeros((1, 2), dtype=float)

    projected_source_xy = []
    if isinstance(source, PointSourceCollection):
        projected_source_xy = [
            (float(_ly(src.x_m)) * dl / float(_ly(src.distance_m)),
             float(_ly(src.y_m)) * dl / float(_ly(src.distance_m)))
            for src in source
        ]
    elif isinstance(source, ImageSource):
        ds_ly = float(_ly(source.distance_m))
        projected_source_xy = [
            (float(_ly(source.center_x_m)) * dl / ds_ly,
             float(_ly(source.center_y_m)) * dl / ds_ly)
        ]

    transverse_values = [
        float(np.max(np.abs(configured_lens_xy)))
        if configured_lens_xy.size else 0.0
    ]
    if projected_source_xy:
        transverse_values.append(
            float(np.max(np.abs(np.asarray(projected_source_xy, dtype=float))))
        )
    transverse_extent = max(transverse_values, default=0.0)
    # A 1,000 ly floor keeps a useful context for a lens centered at the origin;
    # otherwise frame all lens components with a modest margin.
    span = max(1.5 * transverse_extent, 1.0e3)
    plane_x = np.array([-span, span, span, -span])
    plane_y = np.array([-span, -span, span, span])
    fig.add_trace(go.Mesh3d(x=plane_x, y=plane_y, z=np.full(4, dl),
                            i=[0, 0], j=[1, 2], k=[2, 3],
                            color="#7890aa", opacity=0.13, name="Lens plane",
                            hoverinfo="skip", showscale=False))
    fig.add_trace(go.Scatter3d(x=[0], y=[0], z=[0], mode="markers+text",
                               marker=dict(size=7, color="#e8edf5", symbol="diamond"),
                               text=["Observer"], textposition="bottom center",
                               name="Observer"))

    # Foreground mass positions on the one shared lens plane.
    if isinstance(mass_model, PointMassModel):
        positions = _ly(params["positions_m"])
        masses = np.asarray(params["masses_kg"], dtype=float)
        fig.add_trace(go.Scatter3d(
            x=positions[:, 0], y=positions[:, 1], z=np.full(len(positions), dl),
            mode="markers+text", marker=dict(size=7 + 3 * np.clip(np.log10(np.maximum(masses, 1) / 1.98841e30 + 1), 0, 4),
                                              color="#ff7b54", symbol="circle"),
            text=[f"Lens {i+1}" for i in range(len(positions))],
            textposition="top center", name="Point masses"))
        lens_xy = positions
    elif isinstance(mass_model, SISModel):
        center = _ly(params["lens_center_m"])
        lens_xy = np.asarray(center).reshape(1, 2)
        fig.add_trace(go.Scatter3d(x=[center[0]], y=[center[1]], z=[dl],
                                   mode="markers+text", marker=dict(size=10, color="#ff7b54", symbol="circle"),
                                   text=["SIS center"], textposition="top center", name="SIS center"))
    else:
        lens_xy = np.zeros((1, 2))

    source_positions = []
    if isinstance(source, PointSourceCollection):
        for idx, src in enumerate(source):
            x, y, ds = float(_ly(src.x_m)), float(_ly(src.y_m)), float(_ly(src.distance_m))
            source_positions.append((x, y, ds, src.relative_brightness, src.label or f"Source {idx+1}"))
    elif isinstance(source, ImageSource):
        source_positions.append((float(_ly(source.center_x_m)), float(_ly(source.center_y_m)),
                                 float(_ly(source.distance_m)), 1.0, "Source image center"))
    elif source_distance_ly is not None:
        source_positions.append((0.0, 0.0, float(source_distance_ly), 1.0, "Source"))

    for idx, (sx, sy, ds, brightness, label) in enumerate(source_positions):
        fig.add_trace(go.Scatter3d(x=[sx], y=[sy], z=[ds], mode="markers+text",
                                   marker=dict(size=6 + 7 * brightness, color="#fff0a6", symbol="diamond"),
                                   text=[label], textposition="top center", name=label))
        # Schematic path: observer -> near lens plane -> source; bending is toward lens.
        straight_at_lens = np.array([sx * dl / ds, sy * dl / ds], dtype=float)
        if len(lens_xy):
            nearest = lens_xy[np.argmin(np.sum((lens_xy - straight_at_lens) ** 2, axis=1))]
        else:
            nearest = np.zeros(2)
        toward_lens = nearest - straight_at_lens
        norm = np.linalg.norm(toward_lens)
        if norm > 0:
            toward_lens = toward_lens / norm
        bend_offset = min(span * 0.12, max(norm * 0.08, span * 0.015))
        bx, by = straight_at_lens[0] + toward_lens[0] * bend_offset, straight_at_lens[1] + toward_lens[1] * bend_offset
        fig.add_trace(go.Scatter3d(x=[0, bx, sx], y=[0, by, sy], z=[0, dl, ds],
                                   mode="lines", line=dict(color="#f4d35e", width=4),
                                   name=f"Schematic light path {idx+1}", showlegend=(idx == 0)))

    # Conceptual grid deformation derived from weak-field spatial metric.
    # The amplitude is deliberately scaled for visualization, not a literal embedding.
    extent = max(span * 0.8, float(np.max(np.abs(lens_xy))) * 1.5 if lens_xy.size else span)
    gx = np.linspace(-extent, extent, grid_resolution)
    gy = np.linspace(-extent, extent, grid_resolution)
    gz = np.linspace(0.0, max([dl * 1.65] + [p[2] * 1.05 for p in source_positions]), grid_resolution)
    # A smooth transverse grid sag around the lens plane, based on a normalized potential proxy.
    XX, YY = np.meshgrid(gx, gy)
    phi_grid = np.asarray(mass_model.potential(
        ly_to_meters(XX), ly_to_meters(YY), z=mass_model.lens_distance
    ), dtype=float)
    finite_phi = phi_grid[np.isfinite(phi_grid)]
    if finite_phi.size:
        # Subtract a reference level because the potential zero-point is arbitrary.
        deviation = np.abs(phi_grid - float(np.median(finite_phi)))
        deviation[~np.isfinite(deviation)] = 0.0
        maximum = float(np.max(deviation))
        proxy = deviation / maximum if maximum > 0.0 else np.zeros_like(deviation)
    else:
        proxy = np.zeros_like(XX)
    sag = deformation_scale * span * proxy
    # Draw deformed transverse grid as curves in x-y at z around the lens plane.
    z_grid = dl + sag
    for i in range(grid_resolution):
        fig.add_trace(go.Scatter3d(x=XX[i, :], y=YY[i, :], z=z_grid[i, :],
                                   mode="lines", line=dict(color="#718096", width=1),
                                   opacity=0.48, showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter3d(x=XX[:, i], y=YY[:, i], z=z_grid[:, i],
                                   mode="lines", line=dict(color="#718096", width=1),
                                   opacity=0.48, showlegend=False, hoverinfo="skip"))

    fig.update_layout(
        template="plotly_dark", height=590, margin=dict(l=0, r=0, t=12, b=28),
        scene=dict(
            xaxis=dict(title="Transverse x (ly)", range=[-span, span]),
            yaxis=dict(title="Transverse y (ly)", range=[-span, span]),
            zaxis=dict(
                title="Line of sight z (ly)",
                range=[0.0, max([dl * 1.65] + [p[2] * 1.05 for p in source_positions])],
            ),
            # z-axis is intentionally displayed horizontally in the scene.
            camera=dict(eye=dict(x=1.55, y=1.35, z=0.75), up=dict(x=0, y=1, z=0)),
            aspectmode="manual", aspectratio=dict(x=1.0, y=1.0, z=1.8),
            bgcolor="#10141d",
        ), legend=dict(orientation="h", yanchor="top", y=-0.08, xanchor="left", x=0),
    )
    return fig
