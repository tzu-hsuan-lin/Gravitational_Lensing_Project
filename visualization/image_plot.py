"""Consistent image and point-source display helpers."""
from __future__ import annotations

from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np

from simulation.sources import ImageSource, PointSourceCollection


def plot_brightness_image(image: np.ndarray, title: str, *, cmap: str = "gray"):
    """Create a labeled Matplotlib view of a 2D brightness image."""
    arr = np.asarray(image, dtype=float)
    if arr.ndim != 2:
        raise ValueError("image must be a 2D array.")
    fig, ax = plt.subplots(figsize=(6.4, 5.2), constrained_layout=True)
    shown = ax.imshow(arr, origin="upper", cmap=cmap, vmin=0.0,
                      vmax=max(float(np.nanmax(arr)), 1e-12), interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("Image column (x right)")
    ax.set_ylabel("Image row (y down)")
    fig.colorbar(shown, ax=ax, label="Relative brightness")
    return fig


def plot_point_sources(source: PointSourceCollection):
    """Plot configured source positions and relative brightnesses."""
    sources = list(source)
    x = [s.x_m for s in sources]
    y = [s.y_m for s in sources]
    brightness = [s.relative_brightness for s in sources]
    from physics.units import meters_to_ly
    x_ly, y_ly = meters_to_ly(np.asarray(x)), meters_to_ly(np.asarray(y))
    fig, ax = plt.subplots(figsize=(6.4, 5.2), constrained_layout=True)
    scatter = ax.scatter(x_ly, y_ly, c=brightness, s=50 + 180 * np.asarray(brightness),
                         cmap="YlOrBr", vmin=0, vmax=1, edgecolors="white")
    for i, src in enumerate(sources):
        ax.annotate(src.label or f"Source {i + 1}", (x_ly[i], y_ly[i]), xytext=(6, 6),
                    textcoords="offset points", color="white", fontsize=8)
    ax.set_facecolor("#151923")
    fig.patch.set_facecolor("#151923")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    ax.set_title("Configured Background Point Sources")
    ax.set_xlabel("x (ly)")
    ax.set_ylabel("y (ly)")
    ax.grid(alpha=0.2)
    colorbar = fig.colorbar(scatter, ax=ax)
    colorbar.set_label("Relative brightness")
    return fig


def source_display_figure(source: Any):
    """Return a figure for an image source or a manually configured point-source set."""
    if isinstance(source, ImageSource):
        return plot_brightness_image(source.image, "Original Source Image")
    if isinstance(source, PointSourceCollection):
        return plot_point_sources(source)
    raise TypeError("Unsupported source object.")
