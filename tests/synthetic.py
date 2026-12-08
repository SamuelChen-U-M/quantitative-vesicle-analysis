"""Synthetic GUV fields with known ground truth, for regression testing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

DEFAULT_PSF_SIGMA_PX = 1.5


def guv_field(
    shape=(256, 256),
    centres=((128, 128),),
    radii=(40,),
    membrane_amplitude=1000.0,
    lumen_level=40.0,
    background=20.0,
    offset=0.0,
    psf_sigma_px=DEFAULT_PSF_SIGMA_PX,
    noise=0.0,
    seed=0,
):
    """Return ``(signal, labels)`` for one or more ideal GUVs.

    The membrane is a one-pixel ring convolved with a Gaussian point-spread
    function, so the true membrane content per unit length is known exactly and
    is independent of the vesicle radius. The lumen is a uniform disc.
    """
    height, width = shape
    yy, xx = np.mgrid[0:height, 0:width]
    ring = np.zeros(shape, dtype=float)
    interior = np.zeros(shape, dtype=float)
    labels = np.zeros(shape, dtype=np.int32)

    for index, ((cy, cx), radius) in enumerate(zip(centres, radii), start=1):
        distance = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        ring += (np.abs(distance - radius) < 0.5).astype(float) * membrane_amplitude
        disc = distance <= radius
        interior += disc.astype(float)
        labels[disc] = index

    signal = gaussian_filter(ring, psf_sigma_px) + np.clip(interior, 0, 1) * lumen_level + background + offset
    if noise > 0:
        signal = signal + np.random.default_rng(seed).normal(0.0, noise, shape)
    return signal, labels


def write_pair(directory: Path, stem: str, signal: np.ndarray, labels: np.ndarray) -> tuple:
    """Write a signal/mask pair as .npy files under ``directory``."""
    directory = Path(directory)
    (directory / "masks").mkdir(parents=True, exist_ok=True)
    (directory / "signals").mkdir(parents=True, exist_ok=True)
    mask_path = directory / "masks" / f"{stem}_cp_masks.npy"
    signal_path = directory / "signals" / f"{stem}.npy"
    np.save(mask_path, labels.astype(np.int32))
    np.save(signal_path, signal.astype(np.float32))
    return mask_path, signal_path
