"""Robust statistical primitives for Quantitative Vesicle Analysis (v5).

Every estimator here is chosen to be insensitive to the two failure modes that
dominate fluorescence microscopy summaries: heavy-tailed contamination of a
"background" sample by real signal, and extreme-value statistics (image minima,
single hot pixels) standing in for a distribution parameter.

v5 change log
-------------
* ``half_sample_mode`` replaces ``np.min`` as the estimator of the additive
  detector pedestal (fixes A2).
* ``mad_sigma`` replaces ``np.std`` wherever a background spread is used as a
  detection threshold or an SNR denominator (fixes B10).
* ``wilson_interval`` supplies the confidence interval that the v3 bar charts
  never had (fixes A7).
"""

from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence

import numpy as np

# Consistency constant relating the median absolute deviation to the standard
# deviation of a normal distribution.
MAD_TO_SIGMA = 1.4826

# Above this many samples the mode estimator works on a random subsample; the
# half-sample mode converges long before this and the full sort is wasteful.
_MODE_SUBSAMPLE = 200_000


def finite(values) -> np.ndarray:
    """Return a 1-D float array containing only the finite entries of ``values``."""
    array = np.asarray(values, dtype=float).ravel()
    return array[np.isfinite(array)]


def mad_sigma(values, scale: bool = True) -> float:
    """Median absolute deviation, optionally scaled to a normal-equivalent sigma.

    Preferred over ``np.std`` for background noise because a handful of bright
    contaminating pixels inflate the standard deviation without limit but move
    the MAD by at most a few percent.
    """
    sample = finite(values)
    if sample.size == 0:
        return float("nan")
    deviation = float(np.median(np.abs(sample - np.median(sample))))
    return deviation * MAD_TO_SIGMA if scale else deviation


def _half_sample_mode(sorted_values: np.ndarray) -> float:
    """Bickel-Fruehwirth half-sample mode on an already sorted array."""
    n = sorted_values.size
    while n > 3:
        half = (n + 1) // 2
        widths = sorted_values[half - 1:] - sorted_values[:n - half + 1]
        start = int(np.argmin(widths))
        sorted_values = sorted_values[start:start + half]
        n = sorted_values.size
    if n == 1:
        return float(sorted_values[0])
    if n == 2:
        return float(0.5 * (sorted_values[0] + sorted_values[1]))
    lower_gap = sorted_values[1] - sorted_values[0]
    upper_gap = sorted_values[2] - sorted_values[1]
    if lower_gap < upper_gap:
        return float(0.5 * (sorted_values[0] + sorted_values[1]))
    if upper_gap < lower_gap:
        return float(0.5 * (sorted_values[1] + sorted_values[2]))
    return float(sorted_values[1])


def half_sample_mode(values, random_state: int = 0) -> float:
    """Robust mode of a sample.

    For a background region this estimates the additive pedestal (camera offset
    plus uniform stray light) far more stably than either the minimum, which is
    an extreme-value statistic, or the mean, which is pulled upward by every
    out-of-focus object in the field.
    """
    sample = finite(values)
    if sample.size == 0:
        return float("nan")
    if sample.size > _MODE_SUBSAMPLE:
        rng = np.random.default_rng(random_state)
        sample = rng.choice(sample, size=_MODE_SUBSAMPLE, replace=False)
    return _half_sample_mode(np.sort(sample))


def safe_ratio(
    numerator: float,
    denominator: float,
    require_positive_denominator: bool = True,
    min_denominator: float = 1e-12,
) -> float:
    """Return a finite ratio, or NaN when the denominator is not interpretable."""
    if not np.isfinite(numerator) or not np.isfinite(denominator):
        return float("nan")
    if require_positive_denominator:
        if denominator <= min_denominator:
            return float("nan")
    elif abs(denominator) <= min_denominator:
        return float("nan")
    return float(numerator / denominator)


def safe_log2(value: float) -> float:
    """log2 of a strictly positive value, else NaN.

    Ratios are multiplicative quantities with asymmetric distributions; every
    downstream average, confidence interval or test should be computed on the
    log scale rather than on the raw ratio.
    """
    if not np.isfinite(value) or value <= 0:
        return float("nan")
    return float(math.log2(value))


def region_statistics(image: np.ndarray, region_mask: np.ndarray) -> dict:
    """Summarise the intensities of one boolean sampling region.

    Non-finite pixels are dropped rather than propagated, which is what makes
    NaN-masked flat-field output safe to measure: an excluded region shrinks the
    sample instead of poisoning the whole statistic.
    """
    values = np.asarray(image, dtype=float)[np.asarray(region_mask, dtype=bool)]
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {
            "n_px": 0, "mean": float("nan"), "median": float("nan"),
            "std": float("nan"), "mad": float("nan"), "integrated": float("nan"),
            "p5": float("nan"), "p10": float("nan"), "p90": float("nan"),
            "p95": float("nan"), "min": float("nan"), "max": float("nan"),
        }
    p5, p10, p90, p95 = np.percentile(values, (5, 10, 90, 95))
    return {
        "n_px": int(values.size),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
        "mad": mad_sigma(values),
        "integrated": float(np.sum(values)),
        "p5": float(p5), "p10": float(p10), "p90": float(p90), "p95": float(p95),
        "min": float(np.min(values)), "max": float(np.max(values)),
    }


def normalised_dispersion(stats: dict, background: float) -> dict:
    """Exposure-independent dispersion metrics for one compartment.

    v3 reported ``cv``/``p90_p10``/``p95_p5`` as raw intensity quantities, so
    they scaled with laser power, gain and exposure and could not be compared
    between imaging sessions. Every value here is divided by the compartment's
    own background-corrected level, which cancels those factors (fixes B9).
    """
    level = stats["mean"] - background
    out = {"cv": float("nan"), "p90_p10_norm": float("nan"), "p95_p5_norm": float("nan")}
    if not np.isfinite(level) or level <= 0:
        return out
    out["cv"] = safe_ratio(stats["std"], level)
    out["p90_p10_norm"] = safe_ratio(stats["p90"] - stats["p10"], level)
    out["p95_p5_norm"] = safe_ratio(stats["p95"] - stats["p5"], level)
    return out


def wilson_interval(successes: int, total: int, z: float = 1.959963985) -> tuple:
    """Wilson score interval for a binomial proportion, as a percentage.

    The normal approximation fails exactly where these assays live (proportions
    near 0 or 1, modest n); Wilson stays inside [0, 100] and does not collapse
    to a zero-width interval when no vesicle passes the threshold.
    """
    if total <= 0:
        return (float("nan"), float("nan"))
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = (z / denominator) * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return (100.0 * max(0.0, centre - margin), 100.0 * min(1.0, centre + margin))


def summarise_replicates(values: Sequence[float]) -> dict:
    """Mean, SD, SEM and n over independent experimental units.

    The experimental unit for a GUV assay is the preparation, not the vesicle.
    Pooling vesicles inflates n by orders of magnitude and produces confidence
    intervals that describe how precisely one preparation was measured rather
    than how reproducible the biology is (fixes A7).
    """
    sample = finite(values)
    n = sample.size
    if n == 0:
        return {"mean": float("nan"), "sd": float("nan"), "sem": float("nan"), "n": 0}
    mean = float(np.mean(sample))
    if n == 1:
        return {"mean": mean, "sd": float("nan"), "sem": float("nan"), "n": 1}
    sd = float(np.std(sample, ddof=1))
    return {"mean": mean, "sd": sd, "sem": sd / math.sqrt(n), "n": int(n)}
