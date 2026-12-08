"""Image and mask input for Quantitative Vesicle Analysis (v5).

v5 change log
-------------
* ``load_signal_plane`` never silently mean-projects a Z/T stack or an RGB
  composite. An ambiguous array raises unless the caller states which plane or
  channel to use, or asks explicitly for a projection (fixes A10).
* ``find_signal_for_mask`` requires an exact stem match. The v3 shortest-prefix
  fallback could pair ``GUV_1`` with ``GUV_10`` and quantify the wrong image
  with no warning (fixes C1).
* ``infer_saturation_level`` derives the real sensor ceiling from the data
  instead of ``np.iinfo(dtype).max``, which is 65535 for every uint16 file and
  therefore never reached by a 12- or 14-bit camera (fixes B1).
* Intensity images are never resampled to match a mask (fixes A9).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

try:
    import tifffile
except Exception:  # pragma: no cover - optional dependency
    tifffile = None
try:
    import imageio
except Exception:  # pragma: no cover - optional dependency
    imageio = None

SUPPORTED_IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".npy"}
MASK_EXTENSIONS = {".tif", ".tiff", ".npy"}
MASK_SUFFIXES = ("_cp_masks_overlay", "_cp_masks", "_cp_mask", "_masks", "_mask")

# Bit depths worth testing when guessing a sensor ceiling from observed maxima.
COMMON_BIT_DEPTHS = (8, 10, 12, 14, 16)


class SignalMatchError(RuntimeError):
    """Raised when a mask cannot be paired with exactly one signal image."""


def read_array(path: Path) -> np.ndarray:
    """Read an image file into a numpy array, preserving dtype and shape."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path, allow_pickle=False)
    if tifffile is not None and suffix in (".tif", ".tiff"):
        return tifffile.imread(str(path))
    if imageio is not None:
        return imageio.v2.imread(path)
    from PIL import Image

    return np.array(Image.open(path))


def describe_array(array: np.ndarray) -> str:
    return f"shape={tuple(np.asarray(array).shape)} dtype={np.asarray(array).dtype}"


def load_signal_plane(
    array: np.ndarray,
    plane: Optional[int] = None,
    channel: Optional[int] = None,
    projection: str = "none",
    source: str = "<array>",
) -> np.ndarray:
    """Reduce an image array to one 2-D float plane, explicitly.

    Parameters
    ----------
    plane
        Index along the leading (Z/T/page) axis. Required for a stack unless a
        projection is requested.
    channel
        Index along a trailing RGB/RGBA axis. Required for a colour image unless
        a projection is requested.
    projection
        ``"none"`` (default), ``"max"`` or ``"mean"``. A projection must be asked
        for; v3 applied a mean projection silently, which defocuses the membrane
        ring and mixes unrelated channels into the measurement.
    """
    if projection not in ("none", "max", "mean"):
        raise ValueError(f"Unknown projection {projection!r}; expected none, max or mean")

    data = np.squeeze(np.asarray(array))
    if data.ndim < 2:
        raise ValueError(f"{source}: signal image must have at least two dimensions ({describe_array(array)})")

    # Trailing RGB/RGBA axis.
    if data.ndim >= 3 and data.shape[-1] in (3, 4):
        if channel is not None:
            if not 0 <= channel < data.shape[-1]:
                raise ValueError(f"{source}: channel {channel} out of range for {describe_array(data)}")
            data = data[..., channel]
        elif projection == "max":
            data = data.max(axis=-1)
        elif projection == "mean":
            data = data.mean(axis=-1)
        else:
            raise ValueError(
                f"{source}: colour image {describe_array(data)} is ambiguous. "
                "Pass --signal-channel-index to select one channel, or --signal-projection "
                "to state the reduction explicitly. v3 averaged the channels silently."
            )

    # Leading Z/T/page axes.
    while data.ndim > 2:
        if plane is not None:
            if not 0 <= plane < data.shape[0]:
                raise ValueError(f"{source}: plane {plane} out of range for {describe_array(data)}")
            data = data[plane]
        elif projection == "max":
            data = data.max(axis=0)
        elif projection == "mean":
            data = data.mean(axis=0)
        else:
            raise ValueError(
                f"{source}: stacked image {describe_array(data)} is ambiguous. "
                "Pass --signal-plane to select the in-focus equatorial plane, or "
                "--signal-projection max. v3 mean-projected silently, which defocuses "
                "the membrane ring."
            )

    if data.ndim != 2:
        raise ValueError(f"{source}: could not reduce to a 2-D plane ({describe_array(data)})")
    return np.asarray(data, dtype=float)


def saturation_evidence(raw, plane=None, channel=None, projection="none"):
    # Maximum over contributing planes preserves clipping during mean reduction.
    return load_signal_plane(raw, plane, channel, "max" if projection == "mean" else projection)


def load_signal(
    path: Path,
    plane: Optional[int] = None,
    channel: Optional[int] = None,
    projection: str = "none",
) -> tuple:
    """Return ``(plane_2d_float, raw_array)`` for one signal image."""
    raw = read_array(path)
    return load_signal_plane(raw, plane, channel, projection, source=str(path)), raw


def load_mask(path: Path) -> np.ndarray:
    """Read a label image, refusing anything that is not an integer label plane."""
    path = Path(path)
    array = np.squeeze(np.asarray(read_array(path)))

    if array.ndim == 3 and array.shape[-1] in (3, 4):
        # A Cellpose PNG overlay is a rendered picture, not labels. Taking one
        # colour channel (as v3 did) yields meaningless object identities.
        raise ValueError(
            f"{path}: looks like an RGB overlay ({describe_array(array)}), not a label image. "
            "Point --mask-dir at the *_cp_masks.tif / .npy label files."
        )
    if array.ndim != 2:
        raise ValueError(f"{path}: mask must be a single 2-D label plane ({describe_array(array)})")
    if np.issubdtype(array.dtype, np.floating) and not np.allclose(array, np.round(array)):
        raise ValueError(f"{path}: mask contains non-integer values; expected integer object labels")
    if not np.all(np.isfinite(array)) or np.any(array < 0) or not np.all(array == np.round(array)):
        raise ValueError(f"{path}: labels must be finite nonnegative integers")
    return array.astype(np.int64)


def standardized_stem_from_mask(mask_name: str) -> str:
    """Strip Cellpose/common mask suffixes to recover the acquisition stem."""
    stem = Path(mask_name).stem
    lowered = stem.casefold()
    for suffix in MASK_SUFFIXES:
        if lowered.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def find_signal_for_mask(mask_name: str, signal_dir: Path) -> Path:
    """Return the one signal image whose stem matches this mask exactly.

    v3 fell back to a shortest-prefix match, so a mask named ``GUV_1`` would
    silently be measured against ``GUV_10.tif`` whenever ``GUV_1.tif`` was
    absent. Quantifying the wrong image is worse than failing, so v5 raises.
    """
    stem = standardized_stem_from_mask(mask_name).casefold()
    signal_dir = Path(signal_dir)
    candidates = [
        f for f in sorted(signal_dir.iterdir(), key=lambda p: p.name.casefold())
        if f.is_file() and f.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        and f.stem.casefold() == stem
    ]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise SignalMatchError(
            f"no signal image named {stem!r} in {signal_dir}. "
            "Mask and signal stems must match exactly after the mask suffix is removed."
        )
    raise SignalMatchError(
        f"{len(candidates)} signal images share the stem {stem!r} in {signal_dir}: "
        + ", ".join(c.name for c in candidates)
    )


def list_masks(mask_dir: Path) -> list:
    mask_dir = Path(mask_dir)
    if not mask_dir.is_dir():
        raise ValueError(f"Mask directory not found: {mask_dir}")
    return sorted(
        p for p in mask_dir.iterdir()
        if p.is_file() and p.suffix.lower() in MASK_EXTENSIONS
        and not p.stem.casefold().endswith("_cp_masks_overlay")
    )


def list_images(directory: Path) -> list:
    directory = Path(directory)
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )


def infer_saturation_level(paths: Sequence[Path], explicit: Optional[float] = None) -> dict:
    """Determine the sensor's real clipping level for the dataset.

    ``np.iinfo(dtype).max`` is 65535 for any uint16 file, so a 12-bit camera can
    never reach it and the v3 ``saturated_signal`` QC flag could never fire. v5
    looks at the maximum value actually attained across the dataset and snaps it
    to the nearest plausible bit depth.
    """
    if explicit is not None:
        return {"level": float(explicit), "source": "user", "observed_max": float("nan"), "dtype": ""}

    from vesicle_calibration import read_cytation_calibration
    calibrations = [read_cytation_calibration(path) for path in paths]
    ceilings = [record["saturation_level"] for record in calibrations if record and record["saturation_level"] is not None]
    if ceilings:
        if len(ceilings) != len(paths) or len(set(ceilings)) != 1:
            raise ValueError("Mixed/missing detector ceilings in Gen5 images; supply an explicit acquisition ceiling")
        return {"level": ceilings[0], "source": "Gen5 TIFF SaturationLevel", "observed_max": float("nan"), "dtype": "metadata"}
    observed_max = -np.inf
    dtypes = set()
    for path in paths:
        try:
            array = np.asarray(read_array(path))
        except Exception:
            continue
        dtypes.add(str(array.dtype))
        finite_max = np.nanmax(array) if array.size else -np.inf
        observed_max = max(observed_max, float(finite_max))

    if not np.isfinite(observed_max):
        return {"level": float("nan"), "source": "unavailable", "observed_max": float("nan"),
                "dtype": ",".join(sorted(dtypes))}

    integer_dtype = all(np.issubdtype(np.dtype(d), np.integer) for d in dtypes) and bool(dtypes)
    if integer_dtype:
        for bits in COMMON_BIT_DEPTHS:
            ceiling = float(2 ** bits - 1)
            if observed_max == ceiling:
                return {"level": ceiling, "source": f"observed {bits}-bit ceiling",
                        "observed_max": observed_max, "dtype": ",".join(sorted(dtypes))}
        # Nothing clipped: use the next plausible ceiling above the observed max
        # so that the QC flag stays inactive rather than firing spuriously.
        for bits in COMMON_BIT_DEPTHS:
            ceiling = float(2 ** bits - 1)
            if observed_max <= ceiling:
                return {"level": ceiling, "source": f"assumed {bits}-bit (no clipping observed)",
                        "observed_max": observed_max, "dtype": ",".join(sorted(dtypes))}
    # Float data carries no sensor ceiling: the observed maximum is attained by
    # definition, so using it would flag every brightest object as clipped.
    # Flat-field corrected images are float, which is exactly why
    # --saturation-reference-dir should point at the original acquisitions.
    return {"level": float("nan"),
            "source": "unavailable (float data; pass --saturation-level or --saturation-reference-dir)",
            "observed_max": observed_max, "dtype": ",".join(sorted(dtypes))}


def load_flatfield_manifest(path: Optional[Path]) -> Optional[dict]:
    """Read the sidecar written by ``preprocess_flatfield.py``.

    Its ``pedestal`` field records the exact, dataset-wide additive level left in
    the corrected images, so the measurement step can use a known offset instead
    of re-estimating one.
    """
    if path is None:
        return None
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("flatfield_version") not in (1, 2):
        raise ValueError(f"{path}: unsupported flat-field manifest version")
    return payload


def require_same_shape(mask: np.ndarray, signal: np.ndarray, mask_name: str, signal_name: str) -> None:
    """Refuse to measure a mask/signal pair whose geometry disagrees.

    v3 resampled the *intensity* image with bilinear interpolation and
    anti-aliasing so the shapes would match, which blurs the membrane and alters
    every number derived from it.
    """
    if mask.shape != signal.shape:
        raise ValueError(
            f"shape mismatch: mask {mask_name} is {mask.shape} but signal {signal_name} is {signal.shape}. "
            "v5 refuses to resample intensity data. Re-export the pair at a common size, "
            "or resample the mask with nearest-neighbour interpolation before measuring."
        )
