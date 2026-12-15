"""Background source data structures, synthetic generators, and image loaders.

All physical coordinates and distances are stored internally in SI units
(meters) and angular scales in radians. User-facing convenience constructors
and loaders accept light-years (ly) and arcseconds (arcsec) via
`physics.units`.
"""

from dataclasses import dataclass, field
from enum import Enum
import math
from pathlib import Path
from typing import Any, BinaryIO, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from physics.lens_equation import compute_lens_to_source_distance, source_position_to_angular
from physics.units import (
    arcsec_to_rad,
    ly_to_meters,
    meters_to_ly,
    rad_to_arcsec,
    validate_finite_scalar,
    validate_lens_source_distances,
    validate_positive_scalar,
)

SUPPORTED_IMAGE_FORMATS = frozenset({"PNG", "JPEG", "TIFF"})
PixelScaleInput = Union[float, Tuple[float, float]]
SourceInputPathOrBuffer = Union[str, Path, BinaryIO]


def _resolve_angular_pixel_scales(
    width: int,
    height: int,
    pixel_scale_arcsec: Optional[PixelScaleInput] = None,
    angular_size_arcsec: Optional[float] = None,
) -> Tuple[float, float]:
    """Resolve (s_x, s_y) in rad/pixel from pixel scale or longer-dimension angular size."""
    if pixel_scale_arcsec is not None and angular_size_arcsec is not None:
        raise ValueError(
            "Provide either pixel_scale_arcsec or angular_size_arcsec, not both."
        )
    if pixel_scale_arcsec is None and angular_size_arcsec is None:
        raise ValueError(
            "Either pixel_scale_arcsec or angular_size_arcsec must be provided."
        )

    if pixel_scale_arcsec is not None:
        if np.isscalar(pixel_scale_arcsec):
            scale_rad = float(arcsec_to_rad(validate_positive_scalar(pixel_scale_arcsec, "pixel_scale_arcsec")))
            return scale_rad, scale_rad
        scale_seq = tuple(pixel_scale_arcsec)
        if len(scale_seq) != 2:
            raise ValueError("pixel_scale_arcsec tuple must have length 2: (sx, sy).")
        sx_rad = float(arcsec_to_rad(validate_positive_scalar(scale_seq[0], "pixel_scale_x_arcsec")))
        sy_rad = float(arcsec_to_rad(validate_positive_scalar(scale_seq[1], "pixel_scale_y_arcsec")))
        return sx_rad, sy_rad

    size_arcsec = validate_positive_scalar(angular_size_arcsec, "angular_size_arcsec")
    longer_dim = max(width, height)
    scale_rad = float(arcsec_to_rad(size_arcsec)) / float(longer_dim)
    return scale_rad, scale_rad


def _image_to_brightness_array(img: Image.Image) -> np.ndarray:
    """Convert a PIL image to a 2D float64 brightness array normalized to [0.0, 1.0].

    Alpha channels are composited over a black background before luminance
    conversion so fully transparent pixels have zero brightness.
    """
    img = ImageOps.exif_transpose(img)
    mode = img.mode

    # Handle 16-bit or floating-point single-channel modes (common in scientific PNG/TIFF)
    if mode.startswith("I;16"):
        arr = np.asarray(img, dtype=np.float64) / 65535.0
        return np.clip(arr, 0.0, 1.0)
    if mode in ("I", "F"):
        arr = np.asarray(img, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Uploaded image contains non-finite pixel values.")
        max_val = float(np.max(arr)) if arr.size > 0 else 0.0
        if max_val > 1.0:
            scale = 65535.0 if max_val <= 65535.0 and mode == "I" else max_val
            arr = arr / scale
        return np.clip(arr, 0.0, 1.0)

    has_alpha = ("A" in mode) or (mode == "P" and "transparency" in img.info)
    if has_alpha:
        rgba = np.asarray(img.convert("RGBA"), dtype=np.float64) / 255.0
        rgb = rgba[:, :, :3]
        alpha = rgba[:, :, 3]
        # Rec. 601 luminance weights matching PIL Image.convert("L"), weighted by alpha
        luminance = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) * alpha
        return np.clip(luminance, 0.0, 1.0)

    gray = np.asarray(img.convert("L"), dtype=np.float64) / 255.0
    return np.clip(gray, 0.0, 1.0)


@dataclass
class PointSource:
    """Single background point emitter with independent position, distance, and brightness."""

    x_m: float
    y_m: float
    distance_m: float
    relative_brightness: float = 1.0
    label: Optional[str] = None

    def __post_init__(self) -> None:
        self.x_m = float(self.x_m)
        self.y_m = float(self.y_m)
        self.distance_m = float(self.distance_m)
        self.relative_brightness = float(self.relative_brightness)
        self.validate()

    @classmethod
    def from_user_units(
        cls,
        x_ly: float,
        y_ly: float,
        distance_ly: float,
        relative_brightness: float = 1.0,
        label: Optional[str] = None,
    ) -> "PointSource":
        """Construct a PointSource from transverse position and distance in light-years."""
        x_m = float(ly_to_meters(validate_finite_scalar(x_ly, "x_ly")))
        y_m = float(ly_to_meters(validate_finite_scalar(y_ly, "y_ly")))
        distance_m = float(ly_to_meters(validate_positive_scalar(distance_ly, "distance_ly")))
        return cls(
            x_m=x_m,
            y_m=y_m,
            distance_m=distance_m,
            relative_brightness=relative_brightness,
            label=label,
        )

    def validate(self, lens_distance_m: Optional[float] = None) -> None:
        """Validate physical parameters and optional D_{s,j} > D_l constraint."""
        self.x_m = validate_finite_scalar(self.x_m, "x_m")
        self.y_m = validate_finite_scalar(self.y_m, "y_m")
        self.distance_m = validate_positive_scalar(self.distance_m, "distance_m")
        brightness = validate_finite_scalar(self.relative_brightness, "relative_brightness")
        if brightness < 0.0 or brightness > 1.0:
            raise ValueError(
                f"relative_brightness must be within [0, 1], got {brightness}."
            )
        self.relative_brightness = brightness
        if lens_distance_m is not None:
            validate_lens_source_distances(lens_distance_m, self.distance_m)

    def angular_position(self) -> Tuple[float, float]:
        """Return source angular position beta_{s,j} = (x_{s,j}/D_{s,j}, y_{s,j}/D_{s,j}) in radians."""
        beta_x, beta_y = source_position_to_angular(self.x_m, self.y_m, self.distance_m)
        return float(beta_x), float(beta_y)

    def lens_to_source_distance(self, lens_distance_m: float) -> float:
        """Validate D_{s,j} > D_l and compute D_{ls,j} = D_{s,j} - D_l in meters."""
        return compute_lens_to_source_distance(lens_distance_m, self.distance_m)

    def to_metadata(self, lens_distance_m: Optional[float] = None) -> Dict[str, Any]:
        """Return a structured dictionary of SI and user-unit metadata for this source."""
        beta_x, beta_y = self.angular_position()
        meta: Dict[str, Any] = {
            "label": self.label,
            "x_m": self.x_m,
            "y_m": self.y_m,
            "x_ly": float(meters_to_ly(self.x_m)),
            "y_ly": float(meters_to_ly(self.y_m)),
            "distance_m": self.distance_m,
            "distance_ly": float(meters_to_ly(self.distance_m)),
            "relative_brightness": self.relative_brightness,
            "angular_position_rad": (beta_x, beta_y),
        }
        if lens_distance_m is not None:
            d_ls_m = self.lens_to_source_distance(lens_distance_m)
            meta["lens_to_source_distance_m"] = d_ls_m
            meta["lens_to_source_distance_ly"] = float(meters_to_ly(d_ls_m))
        return meta


class PointSourceCollection:
    """Dynamic collection of N >= 1 manually configured background point sources.

    Also represents the built-in single point source as the N = 1 case.
    """

    def __init__(self, sources: Sequence[PointSource]) -> None:
        source_list = list(sources)
        if len(source_list) < 1:
            raise ValueError("PointSourceCollection must contain at least one PointSource.")
        for idx, src in enumerate(source_list):
            if not isinstance(src, PointSource):
                raise TypeError(f"sources[{idx}] must be a PointSource instance.")
        self._sources: List[PointSource] = source_list
        self.validate()

    @classmethod
    def from_user_units(
        cls,
        sources_specs: Sequence[Mapping[str, Any]],
    ) -> "PointSourceCollection":
        """Construct a PointSourceCollection from dictionaries in user units (ly)."""
        parsed: List[PointSource] = []
        for idx, spec in enumerate(sources_specs):
            if not isinstance(spec, Mapping):
                raise TypeError(f"sources_specs[{idx}] must be a mapping.")
            parsed.append(
                PointSource.from_user_units(
                    x_ly=spec["x_ly"],
                    y_ly=spec["y_ly"],
                    distance_ly=spec["distance_ly"],
                    relative_brightness=spec.get("relative_brightness", 1.0),
                    label=spec.get("label"),
                )
            )
        return cls(parsed)

    @property
    def sources(self) -> Tuple[PointSource, ...]:
        """Return an immutable tuple of configured PointSource objects."""
        return tuple(self._sources)

    @property
    def num_sources(self) -> int:
        """Return the number of configured point sources."""
        return len(self._sources)

    def __len__(self) -> int:
        return len(self._sources)

    def __iter__(self) -> Iterator[PointSource]:
        return iter(self._sources)

    def add_source(self, source: PointSource) -> None:
        """Append a validated PointSource to the collection."""
        if not isinstance(source, PointSource):
            raise TypeError("source must be a PointSource instance.")
        source.validate()
        self._sources.append(source)

    def add_source_user_units(
        self,
        x_ly: float,
        y_ly: float,
        distance_ly: float,
        relative_brightness: float = 1.0,
        label: Optional[str] = None,
    ) -> PointSource:
        """Create a PointSource from user units (ly) and append it."""
        src = PointSource.from_user_units(
            x_ly=x_ly,
            y_ly=y_ly,
            distance_ly=distance_ly,
            relative_brightness=relative_brightness,
            label=label,
        )
        self._sources.append(src)
        return src

    def remove_source(self, index: int) -> None:
        """Remove a point source by index while retaining at least one source."""
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise IndexError("index must be an integer.")
        n = len(self._sources)
        if index < -n or index >= n:
            raise IndexError(f"Point source index {index} out of range for {n} sources.")
        if n <= 1:
            raise ValueError("Cannot remove the last remaining background point source.")
        norm_idx = int(index) if index >= 0 else n + int(index)
        del self._sources[norm_idx]

    def update_source(
        self,
        index: int,
        *,
        x_m: Optional[float] = None,
        y_m: Optional[float] = None,
        distance_m: Optional[float] = None,
        relative_brightness: Optional[float] = None,
        label: Optional[str] = None,
    ) -> None:
        """Update selected SI fields of an existing point source without altering others."""
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise IndexError("index must be an integer.")
        n = len(self._sources)
        if index < -n or index >= n:
            raise IndexError(f"Point source index {index} out of range for {n} sources.")
        current = self._sources[int(index)]
        updated = PointSource(
            x_m=current.x_m if x_m is None else x_m,
            y_m=current.y_m if y_m is None else y_m,
            distance_m=current.distance_m if distance_m is None else distance_m,
            relative_brightness=(
                current.relative_brightness
                if relative_brightness is None
                else relative_brightness
            ),
            label=current.label if label is None else label,
        )
        self._sources[int(index)] = updated

    def validate(self, lens_distance_m: Optional[float] = None) -> None:
        """Validate that the collection is non-empty and all sources are physically valid."""
        if len(self._sources) < 1:
            raise ValueError("PointSourceCollection must contain at least one PointSource.")
        for src in self._sources:
            src.validate(lens_distance_m=lens_distance_m)

    def to_metadata(self, lens_distance_m: Optional[float] = None) -> Dict[str, Any]:
        """Return structured metadata for all configured point sources."""
        self.validate(lens_distance_m=lens_distance_m)
        return {
            "source_mode": "point_sources",
            "num_sources": self.num_sources,
            "sources": [src.to_metadata(lens_distance_m=lens_distance_m) for src in self._sources],
        }


@dataclass
class ImageSource:
    """2D background brightness-array source for synthetic or uploaded images."""

    image: np.ndarray
    center_x_m: float
    center_y_m: float
    distance_m: float
    pixel_scale_x_rad: float
    pixel_scale_y_rad: float
    source_kind: str = "synthetic"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.image = np.array(self.image, dtype=np.float64, copy=True)
        self.center_x_m = float(self.center_x_m)
        self.center_y_m = float(self.center_y_m)
        self.distance_m = float(self.distance_m)
        self.pixel_scale_x_rad = float(self.pixel_scale_x_rad)
        self.pixel_scale_y_rad = float(self.pixel_scale_y_rad)
        self.metadata = dict(self.metadata)
        self.validate()

    @classmethod
    def from_user_units(
        cls,
        image: np.ndarray,
        center_x_ly: float,
        center_y_ly: float,
        distance_ly: float,
        *,
        pixel_scale_arcsec: Optional[PixelScaleInput] = None,
        angular_size_arcsec: Optional[float] = None,
        source_kind: str = "synthetic",
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> "ImageSource":
        """Construct an ImageSource from light-years and arcseconds."""
        arr = np.asarray(image, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError("image must be a non-empty 2D brightness array.")
        height, width = arr.shape
        sx_rad, sy_rad = _resolve_angular_pixel_scales(
            width=width,
            height=height,
            pixel_scale_arcsec=pixel_scale_arcsec,
            angular_size_arcsec=angular_size_arcsec,
        )
        center_x_m = float(ly_to_meters(validate_finite_scalar(center_x_ly, "center_x_ly")))
        center_y_m = float(ly_to_meters(validate_finite_scalar(center_y_ly, "center_y_ly")))
        distance_m = float(ly_to_meters(validate_positive_scalar(distance_ly, "distance_ly")))
        return cls(
            image=arr,
            center_x_m=center_x_m,
            center_y_m=center_y_m,
            distance_m=distance_m,
            pixel_scale_x_rad=sx_rad,
            pixel_scale_y_rad=sy_rad,
            source_kind=source_kind,
            metadata=dict(metadata) if metadata is not None else {},
        )

    @property
    def shape(self) -> Tuple[int, int]:
        """Return (height, width) of the 2D brightness array."""
        return (int(self.image.shape[0]), int(self.image.shape[1]))

    @property
    def height(self) -> int:
        """Return image height H in pixels."""
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        """Return image width W in pixels."""
        return int(self.image.shape[1])

    def validate(self, lens_distance_m: Optional[float] = None) -> None:
        """Validate image array, scales, center position, and optional D_s > D_l."""
        if self.image.ndim != 2 or self.image.shape[0] < 1 or self.image.shape[1] < 1:
            raise ValueError("image must be a non-empty 2D brightness array.")
        if not np.all(np.isfinite(self.image)):
            raise ValueError("image must contain only finite brightness values.")
        if np.any(self.image < 0.0):
            raise ValueError("image brightness values must be non-negative (>= 0).")

        self.center_x_m = validate_finite_scalar(self.center_x_m, "center_x_m")
        self.center_y_m = validate_finite_scalar(self.center_y_m, "center_y_m")
        self.distance_m = validate_positive_scalar(self.distance_m, "distance_m")
        self.pixel_scale_x_rad = validate_positive_scalar(
            self.pixel_scale_x_rad, "pixel_scale_x_rad"
        )
        self.pixel_scale_y_rad = validate_positive_scalar(
            self.pixel_scale_y_rad, "pixel_scale_y_rad"
        )
        if not isinstance(self.source_kind, str) or not self.source_kind:
            raise ValueError("source_kind must be a non-empty string.")
        if lens_distance_m is not None:
            validate_lens_source_distances(lens_distance_m, self.distance_m)

    def angular_center(self) -> Tuple[float, float]:
        """Return source-image center angular position beta_s = (x_s/D_s, y_s/D_s) in radians."""
        beta_x, beta_y = source_position_to_angular(
            self.center_x_m, self.center_y_m, self.distance_m
        )
        return float(beta_x), float(beta_y)

    def angular_fov(self) -> Tuple[float, float]:
        """Return (fov_x_rad, fov_y_rad) spanned by the source image."""
        return (
            float(self.width) * self.pixel_scale_x_rad,
            float(self.height) * self.pixel_scale_y_rad,
        )

    def lens_to_source_distance(self, lens_distance_m: float) -> float:
        """Validate D_s > D_l and compute D_ls = D_s - D_l in meters."""
        return compute_lens_to_source_distance(lens_distance_m, self.distance_m)

    def to_metadata(self, lens_distance_m: Optional[float] = None) -> Dict[str, Any]:
        """Return structured metadata describing the image source."""
        fov_x_rad, fov_y_rad = self.angular_fov()
        meta: Dict[str, Any] = {
            "source_mode": "image",
            "source_kind": self.source_kind,
            "shape": self.shape,
            "center_x_m": self.center_x_m,
            "center_y_m": self.center_y_m,
            "center_x_ly": float(meters_to_ly(self.center_x_m)),
            "center_y_ly": float(meters_to_ly(self.center_y_m)),
            "distance_m": self.distance_m,
            "distance_ly": float(meters_to_ly(self.distance_m)),
            "angular_center_rad": self.angular_center(),
            "pixel_scale_x_rad": self.pixel_scale_x_rad,
            "pixel_scale_y_rad": self.pixel_scale_y_rad,
            "pixel_scale_x_arcsec": float(rad_to_arcsec(self.pixel_scale_x_rad)),
            "pixel_scale_y_arcsec": float(rad_to_arcsec(self.pixel_scale_y_rad)),
            "angular_fov_rad": (fov_x_rad, fov_y_rad),
            "angular_fov_arcsec": (
                float(rad_to_arcsec(fov_x_rad)),
                float(rad_to_arcsec(fov_y_rad)),
            ),
            "details": dict(self.metadata),
        }
        if lens_distance_m is not None:
            d_ls_m = self.lens_to_source_distance(lens_distance_m)
            meta["lens_to_source_distance_m"] = d_ls_m
            meta["lens_to_source_distance_ly"] = float(meters_to_ly(d_ls_m))
        return meta


class SyntheticSourceType(str, Enum):
    """Built-in synthetic 2D extended source templates (SPEC Section 6.1)."""

    CIRCULAR = "circular"
    ELLIPTICAL = "elliptical"
    MULTIPLE_SPOTS = "multiple_spots"
    GALAXY = "galaxy"


def create_builtin_point_source(
    x_ly: float = 0.0,
    y_ly: float = 0.0,
    distance_ly: float = 2.0e9,
    relative_brightness: float = 1.0,
    label: Optional[str] = "Built-in Point Source",
) -> PointSourceCollection:
    """Create the built-in single point source as a 1-element PointSourceCollection."""
    src = PointSource.from_user_units(
        x_ly=x_ly,
        y_ly=y_ly,
        distance_ly=distance_ly,
        relative_brightness=relative_brightness,
        label=label,
    )
    return PointSourceCollection([src])


def _normalized_grid(resolution: int) -> Tuple[np.ndarray, np.ndarray]:
    """Build centered normalized coordinates in [-1, 1] following Section 6.2 orientation."""
    if isinstance(resolution, bool) or not isinstance(resolution, (int, np.integer)) or resolution < 2:
        raise ValueError("resolution must be an integer >= 2.")
    n = int(resolution)
    c0 = 0.5 * (n - 1)
    r0 = 0.5 * (n - 1)
    cols = np.arange(n, dtype=np.float64)
    rows = np.arange(n, dtype=np.float64)
    half_span = 0.5 * n
    gx = (cols[None, :] - c0) / half_span
    gy = -(rows[:, None] - r0) / half_span
    return np.broadcast_arrays(gx, gy)


def _normalize_peak(arr: np.ndarray) -> np.ndarray:
    """Normalize a non-negative 2D brightness array so its peak equals 1.0."""
    peak = float(np.max(arr))
    if peak <= 0.0:
        return np.zeros_like(arr, dtype=np.float64)
    return np.clip(arr / peak, 0.0, 1.0)


def generate_synthetic_source_array(
    source_type: Union[SyntheticSourceType, str],
    resolution: int = 256,
    **kwargs: Any,
) -> np.ndarray:
    """Generate a normalized 2D [0, 1] brightness array for a built-in synthetic source."""
    kind = SyntheticSourceType(source_type)
    x, y = _normalized_grid(resolution)

    if kind is SyntheticSourceType.CIRCULAR:
        sigma = validate_positive_scalar(kwargs.get("sigma", 0.22), "sigma")
        r_sq = x * x + y * y
        return _normalize_peak(np.exp(-0.5 * r_sq / (sigma * sigma)))

    if kind is SyntheticSourceType.ELLIPTICAL:
        sigma_a = validate_positive_scalar(kwargs.get("sigma_major", 0.30), "sigma_major")
        sigma_b = validate_positive_scalar(kwargs.get("sigma_minor", 0.13), "sigma_minor")
        angle_deg = validate_finite_scalar(kwargs.get("angle_deg", 30.0), "angle_deg")
        theta = math.radians(angle_deg)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        xr = x * cos_t + y * sin_t
        yr = -x * sin_t + y * cos_t
        profile = np.exp(-0.5 * ((xr / sigma_a) ** 2 + (yr / sigma_b) ** 2))
        return _normalize_peak(profile)

    if kind is SyntheticSourceType.MULTIPLE_SPOTS:
        spots = kwargs.get(
            "spots",
            [
                (-0.35, 0.25, 0.08, 1.0),
                (0.32, 0.18, 0.09, 0.85),
                (0.05, -0.34, 0.07, 0.7),
            ],
        )
        if not spots:
            raise ValueError("spots must contain at least one spot specification.")
        arr = np.zeros_like(x, dtype=np.float64)
        for sx, sy, s_sigma, amp in spots:
            s_sigma_v = validate_positive_scalar(s_sigma, "spot sigma")
            amp_v = validate_positive_scalar(amp, "spot amplitude")
            sx_v = validate_finite_scalar(sx, "spot x")
            sy_v = validate_finite_scalar(sy, "spot y")
            arr += amp_v * np.exp(-0.5 * (((x - sx_v) ** 2 + (y - sy_v) ** 2) / (s_sigma_v ** 2)))
        return _normalize_peak(arr)

    if kind is SyntheticSourceType.GALAXY:
        angle_deg = validate_finite_scalar(kwargs.get("angle_deg", 25.0), "angle_deg")
        inclination_ratio = validate_positive_scalar(
            kwargs.get("axis_ratio", 0.55), "axis_ratio"
        )
        if inclination_ratio > 1.0:
            raise ValueError("axis_ratio must be in (0, 1].")
        theta = math.radians(angle_deg)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        xr = x * cos_t + y * sin_t
        yr = (-x * sin_t + y * cos_t) / inclination_ratio
        r_ell = np.hypot(xr, yr)
        r_circ = np.hypot(x, y)

        bulge = 0.75 * np.exp(-r_circ / 0.08)
        disk = 0.55 * np.exp(-r_ell / 0.26)
        phi = np.arctan2(yr, xr)
        spiral_mod = 1.0 + 0.35 * np.cos(2.0 * (phi - 4.0 * r_ell)) * np.exp(-0.5 * ((r_ell - 0.22) / 0.18) ** 2)
        return _normalize_peak(bulge + disk * spiral_mod)

    raise ValueError(f"Unsupported synthetic source type: {source_type!r}")


def create_builtin_synthetic_source(
    source_type: Union[SyntheticSourceType, str],
    resolution: int = 256,
    *,
    center_x_ly: float = 0.0,
    center_y_ly: float = 0.0,
    distance_ly: float = 2.0e9,
    pixel_scale_arcsec: Optional[PixelScaleInput] = None,
    angular_size_arcsec: Optional[float] = 2.0,
    **generator_kwargs: Any,
) -> ImageSource:
    """Create a built-in synthetic ImageSource configured in light-years and arcseconds."""
    kind = SyntheticSourceType(source_type)
    effective_angular_size = None if pixel_scale_arcsec is not None else angular_size_arcsec
    arr = generate_synthetic_source_array(kind, resolution=resolution, **generator_kwargs)
    return ImageSource.from_user_units(
        image=arr,
        center_x_ly=center_x_ly,
        center_y_ly=center_y_ly,
        distance_ly=distance_ly,
        pixel_scale_arcsec=pixel_scale_arcsec,
        angular_size_arcsec=effective_angular_size,
        source_kind=f"synthetic:{kind.value}",
        metadata={
            "synthetic_type": kind.value,
            "resolution": int(resolution),
            "generator_params": dict(generator_kwargs),
        },
    )


def load_uploaded_source_image(
    file_or_path: SourceInputPathOrBuffer,
    *,
    center_x_ly: float = 0.0,
    center_y_ly: float = 0.0,
    distance_ly: float = 2.0e9,
    pixel_scale_arcsec: Optional[PixelScaleInput] = None,
    angular_size_arcsec: Optional[float] = None,
    filename: Optional[str] = None,
) -> ImageSource:
    """Load a PNG, JPEG, or TIFF source image into a normalized 2D ImageSource."""
    if isinstance(file_or_path, (str, Path)):
        path = Path(file_or_path)
        if not path.is_file():
            raise FileNotFoundError(f"Uploaded source image not found: {path}")
        resolved_name = filename or path.name
    else:
        resolved_name = filename or getattr(file_or_path, "name", None)
        if hasattr(file_or_path, "seek"):
            file_or_path.seek(0)

    try:
        with Image.open(file_or_path) as img:
            img_format = (img.format or "").upper()
            if img_format not in SUPPORTED_IMAGE_FORMATS:
                raise ValueError(
                    f"Unsupported image format {img.format!r}. "
                    f"Supported formats: {sorted(SUPPORTED_IMAGE_FORMATS)}."
                )
            original_mode = img.mode
            original_size = img.size
            brightness = _image_to_brightness_array(img)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Failed to read uploaded source image: {exc}") from exc

    return ImageSource.from_user_units(
        image=brightness,
        center_x_ly=center_x_ly,
        center_y_ly=center_y_ly,
        distance_ly=distance_ly,
        pixel_scale_arcsec=pixel_scale_arcsec,
        angular_size_arcsec=angular_size_arcsec,
        source_kind="uploaded",
        metadata={
            "filename": resolved_name,
            "original_format": img_format,
            "original_mode": original_mode,
            "original_size": original_size,
        },
    )
