"""Signed membrane/inside/outside separation for single optical sections.

The fixed, calibrated 2-D Gaussian mask model is a section approximation, not
a 3-D shell calibration. Geometry must already follow the structural membrane.
No intensity-driven peak search or nonnegative clipping is performed.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt, label
from scipy.stats import t as student_t

MODEL_VERSION = "gaussian_mask_2d_v1"
FWHM_TO_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))


def empty_fit(status="not_requested") -> dict:
    return {
        "model": MODEL_VERSION, "status": status, "psf_fwhm_um": float("nan"),
        "integral_mean": float("nan"), "integral_jackknife_se": float("nan"),
        "integral_ci_low": float("nan"), "integral_ci_high": float("nan"),
        "inside_mean_intensity": float("nan"), "outside_mean_intensity": float("nan"),
        "residual_rmse": float("nan"), "condition_number": float("nan"),
        "n_pixels": 0, "n_sectors": 0, "valid_fraction": float("nan"),
        "saturated_pixels": 0, "qc_pass": False,
    }


def validate_fit_settings(fwhm_um: float, extent_um: float, micron_per_pixel: float) -> None:
    for name, value in (("PSF FWHM", fwhm_um), ("fit extent", extent_um),
                        ("pixel calibration", micron_per_pixel)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and greater than zero")
    if fwhm_um / micron_per_pixel < 1.5:
        raise ValueError("PSF FWHM must span at least 1.5 pixels; this fit is undersampled")
    if extent_um < 3.0 * fwhm_um / FWHM_TO_SIGMA:
        raise ValueError("Fit half-extent must span at least three PSF sigmas on each side")


def membrane_basis(instance: np.ndarray, micron_per_pixel: float, fwhm_um: float):
    """Return inside occupancy and shell response in inverse microns.

    Both responses use the same PSF and native pixel grid. This accounts for
    lateral curvature of the raster geometry and avoids treating soluble
    fluorescence as an unblurred plateau while blurring the shell.
    """
    sigma_px = fwhm_um / FWHM_TO_SIGMA / micron_per_pixel
    source = np.asarray(instance, dtype=float)
    inside = gaussian_filter(source, sigma_px, mode="constant", truncate=4.0)
    dy = gaussian_filter(source, sigma_px, order=(1, 0), mode="constant", truncate=4.0)
    dx = gaussian_filter(source, sigma_px, order=(0, 1), mode="constant", truncate=4.0)
    shell = np.hypot(dy, dx) / micron_per_pixel
    return inside, shell


def _solve(design: np.ndarray, values: np.ndarray):
    # Normalize columns before diagnosing identifiability, so units do not
    # determine the condition-number gate.
    scale = np.linalg.norm(design, axis=0)
    if np.any(scale <= 0):
        return None, float("inf")
    normalized = design / scale
    condition = float(np.linalg.cond(normalized))
    if not np.isfinite(condition) or condition > 100.0:
        return None, condition
    coefficients, _, rank, _ = np.linalg.lstsq(normalized, values, rcond=None)
    return (coefficients / scale if rank == 3 else None), condition


def fit_membrane(signal, instance_mask, all_labels, geometry, fwhm_um,
                 extent_um=1.2, min_valid_fraction=0.8, saturation_plane=None,
                 saturation_level=float("nan"), sectors=24, label_id=None,
                 exclusion_mask=None) -> dict:
    """Fit I = outside*(1-u) + inside*u + signed_membrane*shell.

    The signed membrane coefficient is in intensity units times microns, per
    modeled section contour. It is not molecules/area or total 3-D signal.
    Confidence intervals are angular-block jackknife intervals conditional on
    this PSF/geometry/model; they omit calibration and contour uncertainty.
    """
    validate_fit_settings(fwhm_um, extent_um, geometry.micron_per_pixel)
    if not np.isfinite(min_valid_fraction) or not 0 < min_valid_fraction <= 1:
        raise ValueError("Minimum fit valid fraction must be in (0, 1]")
    if sectors < 8:
        raise ValueError("At least eight angular sectors are required")
    image, instance, labels = (np.asarray(signal, float), np.asarray(instance_mask, bool),
                               np.asarray(all_labels))
    if image.ndim != 2 or image.shape != instance.shape or image.shape != labels.shape:
        raise ValueError("Fit requires same-shaped 2-D signal, instance and labels")
    if saturation_plane is not None and np.shape(saturation_plane) != image.shape:
        raise ValueError("Saturation reference shape does not match fit image")
    result = empty_fit("insufficient_geometry")
    result["psf_fwhm_um"] = float(fwhm_um)
    if instance.sum() < 20:
        return result
    if instance[0].any() or instance[-1].any() or instance[:, 0].any() or instance[:, -1].any():
        result["status"] = "touches_image_edge"
        return result
    if label(instance, structure=np.ones((3, 3), int))[1] != 1:
        result["status"] = "fragmented_mask"
        return result

    # Crop with all Gaussian support, so fitting every object does not filter
    # the entire acquisition repeatedly. The object itself never hits this ROI.
    ys, xs = np.where(instance)
    padding = int(math.ceil((extent_um + 4 * fwhm_um / FWHM_TO_SIGMA)
                            / geometry.micron_per_pixel)) + 2
    y0, y1 = max(0, ys.min() - padding), min(image.shape[0], ys.max() + padding + 1)
    x0, x1 = max(0, xs.min() - padding), min(image.shape[1], xs.max() + padding + 1)
    image, instance, labels = image[y0:y1, x0:x1], instance[y0:y1, x0:x1], labels[y0:y1, x0:x1]
    inside, shell = membrane_basis(instance, geometry.micron_per_pixel, fwhm_um)
    distance = np.where(instance, distance_transform_edt(instance), distance_transform_edt(~instance))
    candidate = distance <= extent_um / geometry.micron_per_pixel
    others = (labels > 0) & (labels != label_id) if label_id is not None else (labels > 0) & ~instance
    clear = distance_transform_edt(~others) > geometry.neighbour_margin_px if others.any() else ~others
    valid = candidate & clear & np.isfinite(image)
    if exclusion_mask is not None:
        valid &= ~np.asarray(exclusion_mask,bool)[y0:y1,x0:x1]
    result["valid_fraction"] = float(valid.sum() / candidate.sum()) if candidate.any() else 0.0
    if saturation_plane is not None and np.isfinite(saturation_level):
        raw = np.asarray(saturation_plane)[y0:y1, x0:x1]
        result["saturated_pixels"] = int(np.count_nonzero(valid & (raw >= saturation_level)))
        if result["saturated_pixels"]:
            result["status"] = "saturated_support"
            return result
    result["n_pixels"] = int(valid.sum())
    if result["valid_fraction"] < min_valid_fraction:
        result["status"] = "obstructed_support"
        return result
    # Both plateaus need actual pixels; a tiny lumen/core cannot identify the
    # solution component just by adding more oversampled normal coordinates.
    if np.count_nonzero(valid & (inside > 0.95)) < 10 or np.count_nonzero(valid & (inside < 0.05)) < 10:
        result["status"] = "insufficient_plateaus"
        return result
    design = np.column_stack((1.0 - inside[valid], inside[valid], shell[valid]))
    values = image[valid]
    coefficients, condition = _solve(design, values)
    result["condition_number"] = condition
    if coefficients is None:
        result["status"] = "ill_conditioned"
        return result

    yy, xx = np.nonzero(valid)
    cy, cx = np.mean(np.where(instance), axis=1)
    bins = np.floor(((np.arctan2(yy - cy, xx - cx) + math.pi) % (2 * math.pi))
                    * sectors / (2 * math.pi)).astype(int)
    occupied = np.unique(bins)
    result["n_sectors"] = int(occupied.size)
    # Require angular support as well as a sufficient total pixel fraction.
    if occupied.size < max(8, math.ceil(sectors * min_valid_fraction)):
        result["status"] = "insufficient_angular_coverage"
        return result
    jackknife = []
    for sector in occupied:
        keep = bins != sector
        estimate, _ = _solve(design[keep], values[keep])
        if estimate is not None:
            jackknife.append(estimate[2])
    if len(jackknife) != len(occupied):
        result["status"] = "unstable_jackknife"
        return result
    jackknife = np.asarray(jackknife)
    n = len(jackknife)
    se = float(math.sqrt((n - 1.0) / n * np.sum((jackknife - jackknife.mean()) ** 2)))
    half_ci = float(student_t.ppf(0.975, n - 1)) * se
    result.update({
        "status": "ok", "qc_pass": True,
        "outside_mean_intensity": float(coefficients[0]),
        "inside_mean_intensity": float(coefficients[1]),
        "integral_mean": float(coefficients[2]), "integral_jackknife_se": se,
        "integral_ci_low": float(coefficients[2] - half_ci),
        "integral_ci_high": float(coefficients[2] + half_ci),
        "residual_rmse": float(np.sqrt(np.mean((values - design @ coefficients) ** 2))),
    })
    return result
