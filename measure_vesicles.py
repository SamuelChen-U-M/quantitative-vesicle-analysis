#!/usr/bin/env python3
"""Per-vesicle GUV measurements (v5).

Usage
-----
    python measure_vesicles.py --mask-dir Masks --signal-dir Signal \\
        --out-dir Results --micron-per-pixel 0.233 \\
        --metadata-manifest experiment_manifest.json \\
        --analysis-plan Results/analysis_plan.json

For every segmented object this writes one row containing background-corrected
compartment intensities, two independent membrane estimates, morphology,
and explicit quality-control flags.

Measurement model
-----------------
Two reference levels are used, deliberately, for different purposes:

``camera_offset``
    The additive detector pedestal. Subtracted whenever two *compartments* are
    compared as concentrations - lumen versus the external solution, for
    instance - because a ratio of offset-inclusive intensities is not a ratio of
    concentrations and is compressed toward 1 by whatever pedestal the camera
    has. It cannot be estimated from a specimen image whose medium carries
    fluorophore, so it comes from ``--camera-offset``, from dark frames via the
    flat-field manifest, or from ``--estimate-camera-offset`` when the medium is
    known to be dye-free. With none of those it is taken as zero and every
    affected column is marked by ``camera_offset_known = False``.

``local_background`` (median of the object's own annulus)
    The out-of-focus and stray-light level immediately around this vesicle.
    Subtracted when measuring how much material sits *on* or *in* one vesicle
    above its own surroundings.

v5 change log (see MIGRATION.md for the full column mapping)
-----------------------------------------------------------
A1  Outside-referenced ratios are offset-corrected, and offset-free companions
    (``*_excess_over_outside``, ``*_contrast_snr``) are always written.
A2  No metric depends on the single darkest pixel in the image. Background
    levels are robust medians and modes of an object-excluded region.
A3  Field background excludes a margin around every object.
A4  Compartment widths are in microns, the lumen has a guard band, and the
    membrane is measured from radial profiles by default.
A5  Enrichment is censored on a stated lumen signal-to-noise criterion and the
    censoring is reported rather than silently producing NaN.
A9  A mask/signal shape mismatch is an error, not a resampling opportunity.
A10 Stacks and colour images require an explicit plane or channel.
B1  The saturation level comes from the data, not from the dtype ceiling.
B6  Integrated intensities are also reported background-corrected.
B9  Dispersion metrics are measured on the lumen and normalised.
B11 A partly obstructed membrane band raises a QC flag.
B12 Compartment percentiles are written out instead of being computed and
    discarded.
C1  A mask must match exactly one signal image.
C2  Keyword fallbacks match whole words.
"""

from __future__ import annotations

from vesicle_artifacts import is_system_metadata

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from experiment_metadata import load_manifest, record_lookup
from vesicle_io import (
    SignalMatchError, find_signal_for_mask, infer_saturation_level, list_images,
    list_masks, load_flatfield_manifest, load_mask, load_signal, read_array,
    require_same_shape, standardized_stem_from_mask,
)
from vesicle_regions import (
    CompartmentGeometry, compute_morphology, derive_regions, image_background,
    membrane_radial_profile,
)
from vesicle_stats import (
    half_sample_mode, normalised_dispersion, region_statistics, safe_log2, safe_ratio,
)
from vesicle_membrane_fit import empty_fit, fit_membrane, validate_fit_settings
from vesicle_version import __version__, SCHEMA_VERSION
from vesicle_reference_io import resolve_reference_options, prepare_reference
from vesicle_reference import LUMEN_REFERENCE_WARNING, REFERENCE_QC_FLAGS


def psf_for_channel(options, channel):
    """Resolve an explicit calibration, allowing separate cargo channel PSFs."""
    overrides = {}
    for entry in getattr(options, "membrane_psf_channel", None) or []:
        try:
            name, text = entry.split("=", 1)
            key = name.strip().casefold().removesuffix("nm").strip()
            width = float(text)
        except (ValueError, TypeError):
            raise ValueError("PSF channel entries must be CHANNEL=FWHM_UM") from None
        if not key or key in overrides or not np.isfinite(width) or width <= 0:
            raise ValueError(f"Invalid or duplicate PSF calibration: {entry!r}")
        overrides[key] = width
    key = str(channel).strip().casefold().removesuffix("nm").strip()
    width = overrides.get(key, getattr(options, "membrane_psf_fwhm_um", None))
    if getattr(options, "membrane_method", "profile") == "fit":
        if width is None:
            raise ValueError(f"Joint fit requires a measured PSF FWHM for channel {channel or '(single)'}. "
                             "Use --membrane-psf-fwhm-um or --membrane-psf-channel.")
        validate_fit_settings(width, options.profile_extent_um, options.micron_per_pixel)
    return width


# --------------------------------------------------------------------------
# Filename and grouping helpers
# --------------------------------------------------------------------------

def safe_filename_component(value: str) -> str:
    """Return a filesystem-safe group label while preserving readable text."""
    cleaned = re.sub(r"[^\w .-]+", "_", str(value), flags=re.UNICODE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .") or "Unknown"
    reserved = {"CON", "PRN", "AUX", "NUL", "CLOCK$"}
    reserved.update(f"COM{n}" for n in range(1, 10))
    reserved.update(f"LPT{n}" for n in range(1, 10))
    return f"_{cleaned}" if cleaned.upper() in reserved else cleaned


def _contains_word(haystack: str, needle: str) -> bool:
    """Whole-token containment test.

    v3 used plain substring tests, so the ``'pp'`` branch of the condition
    guesser matched every filename containing ``cpp`` and mislabelled it
    (fixes C2).
    """
    return re.search(rf"(?<![a-z0-9]){re.escape(needle.lower())}(?![a-z0-9])", haystack.lower()) is not None


def _match_custom_map(name: str, custom_map: Optional[dict]) -> Optional[str]:
    if not custom_map:
        return None
    lowered = name.lower()
    for keyword, label in custom_map.items():
        tokens = keyword.lower().split()
        required = [t for t in tokens if not t.startswith("!")]
        excluded = [t[1:] for t in tokens if t.startswith("!")]
        if all(_contains_word(lowered, t) for t in required) and not any(_contains_word(lowered, t) for t in excluded):
            return label
    return None


def guess_datapoint(fname: str, custom_map=None) -> str:
    """Fallback timepoint guess for datasets with no Step 1 manifest."""
    matched = _match_custom_map(fname, custom_map)
    if matched:
        return matched
    s = fname.lower()
    if _contains_word(s, "overnight") and _contains_word(s, "high"):
        return "Overnight_High_shock"
    if _contains_word(s, "overnight") and _contains_word(s, "low"):
        return "Overnight_Low_shock"
    if "45min" in s or "45minute" in s:
        return "45min"
    if _contains_word(s, "overnight"):
        return "Overnight"
    if _contains_word(s, "initial"):
        return "Initial"
    if _contains_word(s, "high") and _contains_word(s, "shock"):
        return "High_shock"
    if _contains_word(s, "low") and _contains_word(s, "shock"):
        return "Low_shock"
    return "Unknown"


def guess_condition(fname: str, custom_map=None) -> str:
    """Fallback condition guess for datasets with no Step 1 manifest."""
    matched = _match_custom_map(fname, custom_map)
    if matched:
        return matched
    s = fname.lower()
    if _contains_word(s, "mscl") and not _contains_word(s, "blank"):
        return "MscL"
    if _contains_word(s, "blank"):
        if _contains_word(s, "overnight") and _contains_word(s, "high"):
            return "Blank_Overnight_High"
        if _contains_word(s, "overnight") and _contains_word(s, "low"):
            return "Blank_Overnight_Low"
        if _contains_word(s, "high"):
            return "Blank_High"
        if _contains_word(s, "low"):
            return "Blank_Low"
        return "Blank"
    if _contains_word(s, "cfe") and _contains_word(s, "mcherry"):
        return "CFE CAPS-mCherry"
    if _contains_word(s, "trap") and (_contains_word(s, "nocpp") or _contains_word(s, "dcpp")
                                      or ("no" in s and _contains_word(s, "cpp"))):
        return "TRAP-no CPP"
    if _contains_word(s, "trap") and _contains_word(s, "cpp"):
        return "TRAP"
    if _contains_word(s, "pp") and _contains_word(s, "mcherry"):
        return "CAPS-mCherry"
    return "Unknown"


PLAN_VERSION = 4

#: The Step 4 hierarchy key, in order.  Kept as a module constant so the GUI, the
#: plan writer, and the mask-to-rule lookup can never drift apart.
PLAN_KEY_FIELDS = (
    "condition", "condition_2", "timepoint", "subcondition", "subsubcondition",
    "subsubsubcondition", "replicate",
)

#: Case-folded placeholder meaning "this branch has no second condition layer".
ABSENT_CONDITION_2 = "no condition 2"

#: Output columns joined, in order, to form the datapoint label.
PLAN_OUTPUT_FIELDS = (
    "output_condition_2", "output_timepoint", "output_subcondition",
    "output_subsubcondition", "output_subsubsubcondition",
)


def _plan_key_value(source: dict, field: str):
    """Normalise one hierarchy key component for comparison."""
    if field == "replicate":
        try:
            return int(source.get("replicate", 1) or 1)
        except (TypeError, ValueError):
            return 1
    value = source.get(field)
    if value is None:
        return None
    text = str(value).strip()
    if field == "condition_2" and text.casefold() == ABSENT_CONDITION_2:
        # A plan written before the second condition layer existed carries no
        # condition_2 at all, while its manifest upgrades to the placeholder.
        # Collapsing both to None keeps old plans matching their own manifests.
        return None
    return text or None


def plan_key(source: dict) -> tuple:
    """Return the hierarchy key for a manifest record or a plan rule."""
    return tuple(_plan_key_value(source, field) for field in PLAN_KEY_FIELDS)


def load_analysis_plan(path: Path) -> dict:
    """Load a Step 4 analysis plan, upgrading v1 and v2 plans in memory."""
    with Path(path).open("r", encoding="utf-8") as handle:
        plan = json.load(handle)
    if plan.get("plan_version") not in {1, 2, 3, 4} or not isinstance(plan.get("rules"), list):
        raise ValueError("unsupported or invalid analysis plan")
    for rule in plan["rules"]:
        rule.setdefault("condition_2", None)
        rule.setdefault("output_condition_2", "")
        rule.setdefault("timepoint", "")
        rule.setdefault("subsubsubcondition", None)
        rule.setdefault("output_timepoint", "")
        rule.setdefault("output_subsubsubcondition", "")
    return plan


def analysis_rule_lookup(plan: dict) -> dict:
    return {plan_key(rule): rule for rule in plan["rules"]}


def metadata_grouping(record: dict, rule: dict, pool_replicates: bool) -> tuple:
    """Return the analysis (condition, datapoint) for one image.

    The original hierarchy values stay on the record; only the output labels
    defined in Step 4 are joined here.
    """
    condition = str(rule.get("output_condition", "") or "").strip()
    if not condition:
        raise ValueError("included hierarchy rule has an empty output condition")
    parts = []
    for key in PLAN_OUTPUT_FIELDS:
        value = str(rule.get(key, "") or "").strip()
        if value:
            parts.append(value)
    if not pool_replicates:
        try:
            replicate = int(record.get("replicate", 1) or 1)
        except (TypeError, ValueError):
            replicate = 1
        parts.append(f"rep{replicate}")
    return condition, "_".join(parts) or "All"


# --------------------------------------------------------------------------
# Dataset-level calibration
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Row construction
# --------------------------------------------------------------------------

def measure_one_object(
    label_id: int,
    labels: np.ndarray,
    signal: np.ndarray,
    saturation_plane: Optional[np.ndarray],
    geometry: CompartmentGeometry,
    field_background: dict,
    camera_offset: float,
    camera_offset_source: str,
    saturation_level: float,
    options: argparse.Namespace,
    _reserved=None,  # positional compatibility for callers from versions 5 and 6
    reference_placement: Optional[dict] = None,
    measurement_labels: Optional[np.ndarray] = None,
    correction=None,
) -> Optional[dict]:
    instance = labels == int(label_id)
    area_px = int(instance.sum())
    if area_px == 0:
        return None

    finite_mask = np.isfinite(signal) if correction is None else correction.valid & np.isfinite(signal)
    method = options.membrane_method or ("band" if getattr(options, "reference_kind", "mask") in ("membrane", "lumen") else "profile")
    contour = reference_placement.get("contour") if reference_placement else None
    measured_instance = measurement_labels == label_id if measurement_labels is not None else instance
    safety_labels = np.where(labels > 0, labels, measurement_labels) if measurement_labels is not None else labels
    regions = (correction.regions(label_id) if correction is not None else
               derive_regions(measured_instance, safety_labels, geometry, finite_mask,
                              contour_points=contour, label_id=label_id))
    lumen_stats = region_statistics(signal, regions["lumen"])
    membrane_stats = region_statistics(signal, regions["membrane"])
    outside_stats = region_statistics(signal, regions["outside"])
    if correction is not None and not correction.scene.records[label_id]['adequate']:
        # Keep the count/mask, but do not publish a poorly supported baseline.
        outside_stats = {k: v if k == 'n_px' else float('nan') for k,v in outside_stats.items()}
    mask_stats = region_statistics(signal, instance & finite_mask)
    morphology = compute_morphology(instance if correction is None else correction.morphology_instance(label_id), geometry.micron_per_pixel)

    local_background = outside_stats["median"]
    local_noise = outside_stats["mad"]
    if not np.isfinite(local_background) and correction is not None:
        local_background_source = "unavailable (insufficient clean local support)"
    elif not np.isfinite(local_background):
        # Fall back to the field background so the row is still interpretable,
        # and flag it rather than silently substituting.
        local_background = field_background["median"]
        local_noise = field_background["mad"]
        local_background_source = "field (annulus unusable)"
    else:
        local_background_source = "annulus median"

    profile = membrane_radial_profile(
        signal, measured_instance, safety_labels, geometry, local_background,
        extent_um=options.profile_extent_um, step_um=options.profile_step_um,
        contour_points=contour, label_id=label_id,
        saturation_plane=saturation_plane, saturation_level=saturation_level,
        exclusion_mask=correction.scene.profile_exclusion(label_id) if correction is not None else None,
    ) if method in ("profile", "both", "fit") else {
        "n_points": 0, "valid_fraction": float("nan"), "peak_mean": float("nan"),
        "peak_median": float("nan"), "peak_std": float("nan"),
        "peak_corrected_mean": float("nan"), "integral_mean": float("nan"),
        "integral_median": float("nan"), "fwhm_mean": float("nan"),
        "contour_length_um": float("nan"),
    }

    joint_fit = empty_fit()
    if method == "fit" and (reference_placement is None or reference_placement["status"] == "ok"):
        joint_fit = fit_membrane(
            signal, measured_instance, safety_labels, geometry, options.membrane_psf_fwhm_um,
            extent_um=options.profile_extent_um,
            min_valid_fraction=options.min_profile_valid_fraction,
            saturation_plane=saturation_plane, saturation_level=saturation_level,
            label_id=label_id,
            exclusion_mask=correction.scene.profile_exclusion(label_id) if correction is not None else None,
        )
    elif method == "fit":
        joint_fit = empty_fit("reference_unavailable")
    # Keep the legacy columns' units and meaning when the additional fit is
    # selected. The new signed integral has separately named outputs.
    use_profile = method in ("profile", "fit")
    is_super = getattr(options, "object_type", "guv") in ("super", "bead")
    lumen_corrected = lumen_stats["mean"] - local_background
    membrane_band_corrected = membrane_stats["mean"] - local_background
    mask_corrected = mask_stats["mean"] - local_background
    profile_corrected = profile["peak_corrected_mean"]

    # Signal-to-noise of the lumen against its own local background noise. When
    # the background is perfectly flat (synthetic data, or a heavily smoothed
    # image) the MAD is zero and any positive signal is significant; fall back to
    # the field noise before treating that as a missing measurement.
    noise_for_snr = local_noise
    if not np.isfinite(noise_for_snr) or noise_for_snr <= 0:
        noise_for_snr = field_background["mad"]
    if np.isfinite(noise_for_snr) and noise_for_snr > 0:
        lumen_snr = safe_ratio(lumen_corrected, noise_for_snr, require_positive_denominator=True)
    elif np.isfinite(lumen_corrected):
        lumen_snr = float("inf") if lumen_corrected > 0 else 0.0
    else:
        lumen_snr = float("nan")
    enrichment_censored = not (lumen_snr >= options.min_lumen_snr) or not np.isfinite(lumen_corrected)

    def _enrichment(numerator: float) -> float:
        if enrichment_censored:
            return float("nan")
        return safe_ratio(numerator, lumen_corrected)

    enrichment_band = _enrichment(membrane_band_corrected)
    enrichment_profile = _enrichment(profile_corrected)
    enrichment_primary = enrichment_profile if use_profile else enrichment_band

    # Offset-free contrast measures. These stay valid even when the detector
    # pedestal is unknown, because the offset cancels in every difference.
    lumen_excess = lumen_stats["mean"] - outside_stats["median"]
    membrane_reference_mean = (
        profile["peak_mean"] if use_profile else membrane_stats["mean"]
    )
    membrane_excess = membrane_reference_mean - outside_stats["median"]
    lumen_contrast_snr = safe_ratio(lumen_excess, local_noise, require_positive_denominator=True)
    membrane_contrast_snr = safe_ratio(membrane_excess, local_noise, require_positive_denominator=True)

    # Concentration ratios against the external solution. These require the
    # additive detector pedestal; see camera_offset_known.
    outside_reference = outside_stats["median"] - camera_offset
    lumen_to_outside = safe_ratio(lumen_stats["mean"] - camera_offset, outside_reference)
    membrane_band_to_outside = safe_ratio(membrane_stats["mean"] - camera_offset, outside_reference)
    membrane_profile_to_outside = safe_ratio(profile["peak_mean"] - camera_offset, outside_reference)
    membrane_to_outside = (
        membrane_profile_to_outside if use_profile else membrane_band_to_outside
    )
    lumen_to_membrane = safe_ratio(lumen_stats["mean"] - camera_offset,
                                   membrane_reference_mean - camera_offset)

    dispersion = normalised_dispersion(lumen_stats, local_background)

    # Saturation is evaluated on the reference plane, which is the raw acquisition
    # when one is supplied: flat-field division and any projection destroy the
    # evidence that a pixel was clipped.
    saturation_fraction = float("nan")
    membrane_saturated_px = 0
    if saturation_plane is not None and np.isfinite(saturation_level):
        clipped = saturation_plane >= saturation_level
        saturation_fraction = float(clipped[instance].mean()) if area_px else float("nan")
        membrane_saturated_px = int(clipped[regions["membrane"] | regions["lumen"]].sum())

    qc_flags: List[str] = []
    if reference_placement is not None and reference_placement["status"] != "ok":
        qc_flags.append(REFERENCE_QC_FLAGS[reference_placement["status"]])
    if morphology["touches_image_edge"]:
        qc_flags.append("touches_image_edge")
    if morphology["component_count"] > 1:
        qc_flags.append("fragmented_mask")
    if not is_super and lumen_stats["n_px"] < options.min_region_pixels:
        qc_flags.append("insufficient_lumen")
    if membrane_stats["n_px"] < options.min_region_pixels:
        qc_flags.append("insufficient_membrane")
    if outside_stats["n_px"] < options.min_region_pixels:
        qc_flags.append("insufficient_outside")
    if np.isfinite(regions["outside_valid_fraction"]) and regions["outside_valid_fraction"] < options.min_outside_valid_fraction:
        qc_flags.append("outside_obstructed")
    if np.isfinite(regions["membrane_valid_fraction"]) and regions["membrane_valid_fraction"] < options.min_membrane_valid_fraction:
        qc_flags.append("membrane_obstructed")
    if method in ("profile", "both", "fit") and np.isfinite(profile["valid_fraction"]) and profile["valid_fraction"] < options.min_profile_valid_fraction:
        qc_flags.append("profile_unreliable")
    if not np.isfinite(morphology["circularity"]):
        qc_flags.append("morphology_unavailable")
    elif morphology["circularity"] < options.min_circularity:
        qc_flags.append("low_circularity")
    if np.isfinite(morphology["aspect_ratio"]) and morphology["aspect_ratio"] > options.max_aspect_ratio:
        qc_flags.append("high_aspect_ratio")
    if saturation_plane is None or not np.isfinite(saturation_level):
        qc_flags.append("saturation_unavailable")
    elif np.any((saturation_plane >= saturation_level) & regions["outside"]):
        qc_flags.append("saturated_outside")
    if profile.get("saturated_profiles", 0):
        qc_flags.append("saturated_profile")
    if membrane_saturated_px > options.max_saturated_pixels:
        qc_flags.append("saturated_signal")
    if enrichment_censored and not is_super:
        qc_flags.append("low_lumen_snr")
    if local_background_source != "annulus median":
        qc_flags.append("local_background_unavailable")

    row = {
        "vesicle_id": int(label_id),
        "object_type": getattr(options, "object_type", "guv"),
        "reference_kind": getattr(options, "reference_kind", None) or "mask",
        "reference_validation": "synthetic_only" if getattr(options, "reference_kind", None) == "lumen" else "review_reference_overlay",
        "reference_status": reference_placement["status"] if reference_placement else "mask_perimeter",
        "reference_valid_fraction": reference_placement["valid_fraction"] if reference_placement else float("nan"),
        "reference_n_points": reference_placement["n_points"] if reference_placement else 0,
        "reference_shift_median_um": reference_placement["shift_median_um"] if reference_placement else 0.0,
        "reference_shift_min_um": reference_placement["shift_min_um"] if reference_placement else 0.0,
        "reference_shift_max_um": reference_placement["shift_max_um"] if reference_placement else 0.0,
        "measurement_enclosed_area_px": int(measured_instance.sum()),
        # ---- detector and background references ----
        "camera_offset": camera_offset,
        "camera_offset_source": camera_offset_source,
        "camera_offset_known": not camera_offset_source.startswith("assumed"),
        "camera_offset_validation": "assumed" if "assumed" in camera_offset_source else "supplied",
        "saturation_level": saturation_level,
        "saturation_assessed": saturation_plane is not None and np.isfinite(saturation_level),
        "field_background_median": field_background["median"],
        "field_background_mode": field_background["mode"],
        "field_background_mad": field_background["mad"],
        "field_background_n_px": field_background["n_px"],
        "local_background_intensity": local_background,
        "local_background_mad": local_noise,
        "local_background_source": local_background_source,
        # ---- morphology ----
        "area_px": morphology["area_px"],
        "area_um2": morphology["area_um2"],
        "centroid_x_px": morphology["centroid_x_px"],
        "centroid_y_px": morphology["centroid_y_px"],
        "equivalent_diameter_px": morphology["equivalent_diameter_px"],
        "equivalent_diameter_um": morphology["equivalent_diameter_um"],
        "perimeter_px": morphology["perimeter_px"],
        "perimeter_um": morphology["perimeter_um"],
        "circularity": morphology["circularity"],
        "major_axis_length_px": morphology["major_axis_length_px"],
        "minor_axis_length_px": morphology["minor_axis_length_px"],
        "major_axis_length_um": morphology["major_axis_length_um"],
        "minor_axis_length_um": morphology["minor_axis_length_um"],
        "aspect_ratio": morphology["aspect_ratio"],
        "eccentricity": morphology["eccentricity"],
        "solidity": morphology["solidity"],
        "extent": morphology["extent"],
        "feret_diameter_max_px": morphology["feret_diameter_max_px"],
        "feret_diameter_max_um": morphology["feret_diameter_max_um"],
        "component_count": morphology["component_count"],
        "largest_component_fraction": morphology["largest_component_fraction"],
        "touches_image_edge": morphology["touches_image_edge"],
        "morphology_backend": morphology["morphology_backend"],
        # ---- lumen ----
        "lumen_area_px": lumen_stats["n_px"],
        "lumen_area_um2": lumen_stats["n_px"] * geometry.micron_per_pixel ** 2,
        "lumen_mean_intensity": lumen_stats["mean"],
        "lumen_median_intensity": lumen_stats["median"],
        "lumen_std_intensity": lumen_stats["std"],
        "lumen_mad_intensity": lumen_stats["mad"],
        "lumen_p10_intensity": lumen_stats["p10"],
        "lumen_p90_intensity": lumen_stats["p90"],
        "lumen_integrated_intensity": lumen_stats["integrated"],
        "lumen_integrated_corrected": lumen_stats["integrated"] - lumen_stats["n_px"] * local_background,
        "lumen_background_corrected_mean": lumen_corrected,
        "lumen_snr": lumen_snr,
        "lumen_valid_fraction": regions["lumen_valid_fraction"],
        # ---- membrane band ----
        "membrane_area_px": membrane_stats["n_px"],
        "membrane_area_um2": membrane_stats["n_px"] * geometry.micron_per_pixel ** 2,
        "membrane_mean_intensity": membrane_stats["mean"],
        "membrane_median_intensity": membrane_stats["median"],
        "membrane_std_intensity": membrane_stats["std"],
        "membrane_mad_intensity": membrane_stats["mad"],
        "membrane_p10_intensity": membrane_stats["p10"],
        "membrane_p90_intensity": membrane_stats["p90"],
        "membrane_integrated_intensity": membrane_stats["integrated"],
        "membrane_integrated_corrected": membrane_stats["integrated"] - membrane_stats["n_px"] * local_background,
        "membrane_background_corrected_mean": membrane_band_corrected,
        "membrane_valid_fraction": regions["membrane_valid_fraction"],
        # ---- membrane radial profile ----
        "membrane_profile_n_points": profile["n_points"],
        "membrane_profile_valid_fraction": profile["valid_fraction"],
        "membrane_profile_peak_mean": profile["peak_mean"],
        "membrane_profile_peak_median": profile["peak_median"],
        "membrane_profile_peak_std": profile["peak_std"],
        "membrane_profile_peak_corrected_mean": profile_corrected,
        "membrane_profile_integral_mean": profile["integral_mean"],
        "membrane_profile_integral_median": profile["integral_median"],
        "membrane_profile_integral_total": (
            profile["integral_mean"] * profile["contour_length_um"]
            if np.isfinite(profile["integral_mean"]) and np.isfinite(profile["contour_length_um"])
            else float("nan")
        ),
        "membrane_profile_fwhm_um": profile["fwhm_mean"],
        "membrane_contour_length_um": profile["contour_length_um"],
        # ---- outside annulus ----
        "outside_area_px": outside_stats["n_px"],
        "outside_mean_intensity": outside_stats["mean"],
        "outside_median_intensity": outside_stats["median"],
        "outside_std_intensity": outside_stats["std"],
        "outside_mad_intensity": outside_stats["mad"],
        "outside_valid_fraction": regions["outside_valid_fraction"],
        # ---- whole mask ----
        "mask_mean_intensity": mask_stats["mean"],
        "mask_median_intensity": mask_stats["median"],
        "mask_std_intensity": mask_stats["std"],
        "mask_background_corrected_mean": mask_corrected,
        "mask_integrated_corrected": mask_stats["integrated"] - mask_stats["n_px"] * local_background,
        # ---- ratios ----
        "membrane_enrichment_ratio": enrichment_primary,
        "membrane_enrichment_ratio_profile": enrichment_profile,
        "membrane_enrichment_ratio_band": enrichment_band,
        "lumen_to_outside_ratio": lumen_to_outside,
        "membrane_to_outside_ratio": membrane_to_outside,
        "membrane_to_outside_ratio_profile": membrane_profile_to_outside,
        "membrane_to_outside_ratio_band": membrane_band_to_outside,
        "lumen_to_membrane_ratio": lumen_to_membrane,
        "lumen_excess_over_outside": lumen_excess,
        "membrane_excess_over_outside": membrane_excess,
        "lumen_contrast_snr": lumen_contrast_snr,
        "membrane_contrast_snr": membrane_contrast_snr,
        "log2_membrane_enrichment_ratio": safe_log2(enrichment_primary),
        "log2_lumen_to_outside_ratio": safe_log2(lumen_to_outside),
        "log2_membrane_to_outside_ratio": safe_log2(membrane_to_outside),
        "enrichment_censored": enrichment_censored,
        # ---- dispersion (lumen, normalised) ----
        "lumen_cv": dispersion["cv"],
        "lumen_p90_p10_norm": dispersion["p90_p10_norm"],
        "lumen_p95_p5_norm": dispersion["p95_p5_norm"],
        # ---- saturation ----
        "saturation_fraction": saturation_fraction,
        "saturated_pixels_in_compartments": membrane_saturated_px,
        # ---- QC ----
        "qc_pass": not qc_flags,
        "qc_flags": ";".join(qc_flags),
    }

    row.update({f"membrane_fit_{key}": value for key, value in joint_fit.items()})
    row["membrane_fit_qc_flags"] = ("" if joint_fit["qc_pass"]
                                    else "membrane_fit_" + joint_fit["status"])
    row["membrane_fit_uncertainty_method"] = "angular_block_jackknife_conditional"
    row["core_mean_intensity"] = lumen_stats["mean"] if is_super else float("nan")
    row["core_median_intensity"] = lumen_stats["median"] if is_super else float("nan")
    if is_super:
        # Silica is not a lumen. Preserve column layout for old readers but
        # explicitly make encapsulation and lumen-normalized ratios unavailable.
        for key in row:
            if key.startswith(("lumen_", "log2_lumen_", "membrane_enrichment_ratio", "log2_membrane_enrichment_ratio")):
                row[key] = float("nan")
        row["enrichment_censored"] = True

    if correction is not None:
        correction.finish_row(row,label_id,camera_offset)
    if getattr(options, 'object_type', 'guv') == 'bead':
        from vesicle_beads import add_surface_metrics
        if correction is None:
            raise ValueError('Bead measurements require saved correction geometry')
        add_surface_metrics(row, correction, label_id, options)
    from vesicle_metrics import metric_qc_flags
    for metric in ("membrane_background_corrected_mean", "lumen_to_outside_ratio", "membrane_fit_integral_mean"):
        reasons = metric_qc_flags({**row, "membrane_method": method}, metric)
        row[metric + "_qc_flags"] = ";".join(reasons)
        row[metric + "_qc_eligible"] = not reasons and np.isfinite(row[metric])
    return row


# --------------------------------------------------------------------------
# Per-channel processing
# --------------------------------------------------------------------------

def process_channel(
    mask_dir: Path,
    signal_dir: Path,
    out_dir: Path,
    options: argparse.Namespace,
    signal_channel: str = "",
    output_suffix: str = "",
    reference_cache: Optional[dict] = None,
    review_mask=None, channel_calibration=None,
) -> dict:
    resolve_reference_options(options)
    reference_cache = {} if reference_cache is None else reference_cache
    mask_dir, signal_dir, out_dir = Path(mask_dir), Path(signal_dir), Path(out_dir)
    if not signal_dir.is_dir():
        raise ValueError(f"Signal directory not found: {signal_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    geometry = CompartmentGeometry(
        membrane_half_width_um=options.membrane_half_width_um,
        lumen_gap_um=options.lumen_gap_um,
        outside_gap_um=options.outside_gap_um,
        outside_width_um=options.outside_width_um,
        micron_per_pixel=options.micron_per_pixel,
        neighbour_margin_um=options.neighbour_margin_um,
    )
    geometry.validate()

    masks = [Path(review_mask)] if review_mask is not None else list_masks(mask_dir)
    if not masks:
        raise ValueError(f"No mask files found in: {mask_dir}")
    by_stem = defaultdict(list)
    for path in masks:
        by_stem[standardized_stem_from_mask(path.name).casefold()].append(path.name)
    duplicates = [names for names in by_stem.values() if len(names) > 1]
    if duplicates:
        raise ValueError("Multiple masks identify the same acquisition; choose one authoritative mask: "
                         + "; ".join(", ".join(names) for names in duplicates))

    # --- pair every mask with exactly one signal image (fixes C1) ---
    pairs, unmatched = [], []
    for mask_path in masks:
        try:
            pairs.append((mask_path, find_signal_for_mask(mask_path.name, signal_dir)))
        except SignalMatchError as error:
            unmatched.append((mask_path.name, str(error)))
    if unmatched:
        for name, message in unmatched:
            print(f"ERROR: {name}: {message}")
        if not options.allow_unmatched_masks:
            raise ValueError(
                f"{len(unmatched)} of {len(masks)} masks could not be paired with a signal image. "
                "Fix the filenames, or pass --allow-unmatched-masks to skip them deliberately."
            )
    if not pairs:
        raise ValueError("No mask/signal pairs available")
    if options.reference_kind != "mask":
        # Reference pairing is mandatory, even when cargo pairing may be skipped.
        for mask_path, _ in pairs:
            find_signal_for_mask(mask_path.name, Path(options.reference_dir))

    # --- dataset-level calibration ---
    # The saturation reference mirrors the signal layout, so a channel root needs
    # the matching channel subfolder rather than the root itself.
    saturation_reference_dir = None
    if options.saturation_reference_dir:
        candidate = Path(options.saturation_reference_dir)
        if signal_channel and (candidate / signal_channel).is_dir():
            candidate = candidate / signal_channel
        if candidate.is_dir() and list_images(candidate):
            saturation_reference_dir = candidate
        else:
            raise ValueError(f"No images in requested saturation reference: {candidate}")

    saturation = channel_calibration['saturation'] if channel_calibration else infer_saturation_level(
        [p for _, p in pairs] if saturation_reference_dir is None
        else list_images(saturation_reference_dir),
        options.saturation_level,
    )
    if np.isfinite(saturation["level"]):
        print(f"Saturation level: {saturation['level']:.0f} ({saturation['source']}; "
              f"observed max {saturation['observed_max']:.0f}, dtype {saturation['dtype'] or 'n/a'})")
    else:
        print(f"Saturation check disabled: {saturation['source']} "
              f"(observed max {saturation['observed_max']:.1f}, dtype {saturation['dtype'] or 'n/a'})")

    flatfield = load_flatfield_manifest(Path(options.flatfield_manifest)) if options.flatfield_manifest else None
    if flatfield is not None and flatfield.get('flatfield_version') == 2 and str(signal_channel).casefold() == 'dic':
        # These files were copied byte for byte. A zero pedestal from dark-subtracted
        # fluorescence is not a calibration for the untouched DIC data.
        if str(flatfield.get('pedestal_source', '')).startswith('measured'):
            options.camera_offset = None
        flatfield = None
    offset_known = (
        options.camera_offset is not None
        or options.estimate_camera_offset
        or (flatfield is not None
            and str(flatfield.get("pedestal_source", "")).startswith(("measured", "user")))
    )
    if not offset_known:
        print(
            "NOTE: no detector pedestal supplied, so it is taken as zero. The offset cancels in\n"
            "      membrane_enrichment_ratio and in every *_excess_* and *_contrast_snr column, which\n"
            "      stay valid. The *_to_outside_ratio columns are offset-inclusive until you pass\n"
            "      --camera-offset, --flatfield-manifest from dark frames, or --estimate-camera-offset."
        )

    metadata_by_stem = rules_by_hierarchy = None
    pool_replicates = True
    if options.metadata_manifest:
        metadata_by_stem = record_lookup(load_manifest(Path(options.metadata_manifest)))
        if not options.analysis_plan:
            raise ValueError("An analysis plan is required with an experiment manifest")
        plan = load_analysis_plan(Path(options.analysis_plan))
        rules_by_hierarchy = analysis_rule_lookup(plan)
        pool_replicates = bool(plan.get("pool_replicates", True))

    min_area_px = None
    if options.min_diameter_um:
        min_area_px = math.pi * (options.min_diameter_um / 2.0 / options.micron_per_pixel) ** 2
        print(f"Size filter: min diameter {options.min_diameter_um} um = {min_area_px:.1f} px area")

    groups: Dict[tuple, list] = defaultdict(list)
    counters = {"images": 0, "objects": 0, "size_filtered": 0, "skipped_images": 0,
                "excluded_by_plan": 0, "qc_failed": 0, "censored": 0, "unmatched_masks": len(unmatched),
                "alignment_clipped_objects": 0}

    for mask_path, signal_path in pairs:
        try:
            labels = load_mask(mask_path)
            signal, raw_signal = load_signal(
                signal_path, options.signal_plane, options.signal_channel_index, options.signal_projection
            )
            require_same_shape(labels, signal, mask_path.name, signal_path.name)
        except Exception as error:
            raise ValueError(f"Invalid input {mask_path.name}: {error}") from error

        object_labels = np.unique(labels)
        object_labels = object_labels[object_labels > 0]
        if object_labels.size == 0:
            print(f"Empty segmentation: {mask_path.name} (zero objects)")
            counters["images"] += 1
            continue

        reference_entry, measurement_labels = None, None
        if options.reference_kind in ("membrane", "lumen"):
            reference_entry, measurement_labels = prepare_reference(
                mask_path, labels, options, geometry, out_dir, reference_cache)

        # --- grouping ---
        metadata = rule = None
        if metadata_by_stem is not None:
            stem = standardized_stem_from_mask(mask_path.name).casefold()
            metadata = metadata_by_stem.get(stem)
            if metadata is None:
                raise ValueError(f"No Step 1 metadata for {mask_path.name}")
            rule = rules_by_hierarchy.get(plan_key(metadata))
            if rule is None:
                raise ValueError(f"No Step 4 hierarchy rule for {mask_path.name}")
            if not rule.get("include", True):
                counters["excluded_by_plan"] += 1
                continue
            condition, datapoint = metadata_grouping(metadata, rule, pool_replicates)
        else:
            condition = guess_condition(mask_path.name, options.condition_map)
            datapoint = guess_datapoint(mask_path.name, options.timepoint_map)

        # --- per-image references ---
        correction = None
        from vesicle_corrections import enabled as corrections_enabled, CorrectionRun
        if corrections_enabled(options):
            correction = CorrectionRun(mask_path,signal_path,labels,signal,measurement_labels,
                                       reference_entry,geometry,options,signal_channel)
            labels,measurement_labels = correction.labels,correction.measured
            if reference_entry is not None:
                reference_entry = {**reference_entry,'objects':correction.placements}
            print(f"Alignment {signal_path.name}: {correction.alignment['status']}; "
                  f"{correction.alignment.get('inliers',0)} landmarks; "
                  f"{len(correction.lost_ids)} objects outside aligned frame",flush=True)
        background_labels = np.where(labels > 0, labels, measurement_labels) if measurement_labels is not None else labels
        field_background = image_background(signal, background_labels, geometry.outside_stop_px + 3.0,
                exclusion_mask=(correction.scene.exclusion | ~correction.valid) if correction is not None else None)
        if options.camera_offset is not None:
            camera_offset, offset_source = float(options.camera_offset), getattr(options, "detector_offset_source", "user --camera-offset")
        elif flatfield is not None and flatfield.get("pedestal_source", "").startswith(("measured", "user")):
            camera_offset = float(flatfield.get("pedestal", 0.0))
            offset_source = f"flat-field manifest ({flatfield['pedestal_source']})"
        elif options.estimate_camera_offset:
            camera_offset = field_background["mode"]
            offset_source = "estimated: robust mode of field background"
        else:
            # A background region contains buffer fluorescence as well as the
            # detector pedestal, so it cannot be used as an offset unless the
            # user states that the surrounding medium is dye-free.
            camera_offset, offset_source = 0.0, "assumed zero (no dark reference supplied)"
        if not np.isfinite(camera_offset):
            camera_offset, offset_source = 0.0, "assumed zero (estimate unavailable)"

        from vesicle_io import saturation_evidence
        raw_reference = raw_signal
        if saturation_reference_dir is not None:
            reference = find_signal_for_mask(mask_path.name, saturation_reference_dir)
            _, raw_reference = load_signal(reference, options.signal_plane,
                                           options.signal_channel_index, options.signal_projection)
        saturation_plane = saturation_evidence(raw_reference, options.signal_plane,
                               options.signal_channel_index, options.signal_projection)
        require_same_shape(labels, saturation_plane, mask_path.name, "raw saturation reference")

        counters["images"] += 1
        rows = groups[(condition, datapoint)]

        for label_id in object_labels:
            instance = labels == int(label_id)
            if correction is not None and int(label_id) not in correction.scene.records:
                counters['alignment_clipped_objects'] += 1
                continue
            filter_instance = instance if correction is None else correction.morphology_instance(label_id)
            if min_area_px is not None and int(filter_instance.sum()) < min_area_px:
                counters["size_filtered"] += 1
                continue
            row = measure_one_object(
                int(label_id), labels, signal, saturation_plane, geometry, field_background,
                camera_offset, offset_source, saturation["level"], options, None,
                reference_entry["objects"][int(label_id)] if reference_entry else None,
                measurement_labels,
                correction,
            )
            if row is None:
                continue

            identity = {
                "image_file": signal_path.name,
                "mask_file": mask_path.name,
                "signal_channel": signal_channel,
                "signal_source": signal_dir.name,
                "condition": condition,
                "datapoint": datapoint,
                "original_condition": metadata.get("condition", "") if metadata else condition,
                "condition_2": metadata.get("condition_2", "") if metadata else "",
                "timepoint": metadata.get("timepoint", "") if metadata else "",
                "subcondition": metadata.get("subcondition", "") if metadata else datapoint,
                "subsubcondition": metadata.get("subsubcondition", "") or "" if metadata else "",
                "subsubsubcondition": metadata.get("subsubsubcondition", "") or "" if metadata else "",
                "replicate": metadata.get("replicate", "") if metadata else "",
                "image_number": metadata.get("image_number", "") if metadata else "",
                "wavelength": signal_channel or (metadata.get("wavelength", "") if metadata else ""),
                "analysis_condition": condition,
                "analysis_condition_2": rule.get("output_condition_2", "") if rule else "",
                "analysis_timepoint": rule.get("output_timepoint", "") if rule else "",
                "analysis_subcondition": rule.get("output_subcondition", "") if rule else datapoint,
                "analysis_subsubcondition": rule.get("output_subsubcondition", "") if rule else "",
                "analysis_subsubsubcondition": rule.get("output_subsubsubcondition", "") if rule else "",
                "schema_version": SCHEMA_VERSION,
                "software_version": __version__,
                "membrane_method": options.membrane_method,
                "membrane_half_width_um": options.membrane_half_width_um,
                "lumen_gap_um": options.lumen_gap_um,
                "outside_gap_um": options.outside_gap_um,
                "outside_width_um": options.outside_width_um,
                "neighbour_margin_um": options.neighbour_margin_um,
                "micron_per_pixel": options.micron_per_pixel,
                "reference_file": reference_entry["reference_file"] if reference_entry else "",
                "reference_sha256": reference_entry["reference_sha256"] if reference_entry else "",
                "geometry_mask_file": reference_entry["geometry_mask_file"] if reference_entry else "",
                "geometry_metadata_file": reference_entry["geometry_metadata_file"] if reference_entry else "",
                "geometry_overlay_file": reference_entry["geometry_overlay_file"] if reference_entry else "",
                "flatfield_applied": bool(flatfield is not None),
            }
            rows.append({**identity, **row})
            counters["objects"] += 1
            if not row["qc_pass"]:
                counters["qc_failed"] += 1
            if row["enrichment_censored"]:
                counters["censored"] += 1
        if correction is not None:
            correction.save(out_dir)

    filenames = [f"{safe_filename_component(c)}_{safe_filename_component(d)}{output_suffix}.csv"
                 for (c, d), rows in groups.items() if rows]
    if len({name.casefold() for name in filenames}) != len(filenames):
        raise ValueError("Output group filenames collide after sanitization; change grouping labels.")
    written = []
    for (condition, datapoint), rows in groups.items():
        if not rows:
            continue
        filename = f"{safe_filename_component(condition)}_{safe_filename_component(datapoint)}{output_suffix}.csv"
        path = out_dir / ('field.csv' if review_mask is not None else filename)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {path} ({len(rows)} vesicles)")
        written.append(str(path))

    print(
        f"Channel {signal_channel or '(single)'}: {counters['images']} images, "
        f"{counters['objects']} vesicles measured, {counters['size_filtered']} below size filter, "
        f"{counters['qc_failed']} failed QC, {counters['censored']} enrichment-censored, "
        f"{counters['skipped_images']} images skipped, {counters['excluded_by_plan']} excluded by plan."
    )
    return {
        "signal_channel": signal_channel, "signal_dir": str(signal_dir),
        "counters": counters, "files": written,
        "saturation": saturation,
        "inputs": [{"mask": str(m.resolve()), "mask_sha256": hashlib.sha256(m.read_bytes()).hexdigest(),
                    "signal": str(s.resolve()), "signal_sha256": hashlib.sha256(s.read_bytes()).hexdigest()}
                   for m, s in pairs],
    }


def discover_signal_channels(signal_dir: Path) -> list:
    """Return ``[(channel_name, directory)]`` for legacy or channel-root layouts."""
    signal_dir = Path(signal_dir)
    if not signal_dir.is_dir():
        raise ValueError(f"Signal directory not found: {signal_dir}")
    supported = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".npy"}
    direct = any(p.is_file() and p.suffix.lower() in supported for p in signal_dir.iterdir())
    channels = [
        (p.name, p) for p in sorted(signal_dir.iterdir(), key=lambda i: i.name.casefold())
        if p.is_dir() and not p.name.startswith("_")
        and any(c.is_file() and c.suffix.lower() in supported for c in p.iterdir())
    ]
    if direct and channels:
        raise ValueError(
            f"Signal root mixes image files and channel subfolders: {signal_dir}. "
            "Move every signal channel into its own subfolder."
        )
    if channels:
        return channels
    if direct:
        return [("", signal_dir)]
    raise ValueError(f"No signal images or channel subfolders found in: {signal_dir}")


def _process_full(mask_dir: Path, signal_dir: Path, out_dir: Path, options: argparse.Namespace) -> dict:
    resolve_reference_options(options)
    if options.reference_kind == "lumen":
        print("WARNING: " + LUMEN_REFERENCE_WARNING)
    reference_cache = {}
    channels = discover_signal_channels(Path(signal_dir))
    if options.metadata_manifest and any(name for name, _ in channels):
        selected = {
            str(v).casefold()
            for v in load_manifest(Path(options.metadata_manifest)).get("signal_wavelengths", [])
        }
        if selected:
            channels = [c for c in channels if c[0].casefold() in selected]
            missing = selected - {name.casefold() for name, _ in channels}
            if missing:
                raise ValueError("Selected signal channel folders are missing: " + ", ".join(sorted(missing)))

    # Validate every selected channel before writing the first channel's data.
    widths = {channel: psf_for_channel(options, channel) for channel, _ in channels}
    channel_names = [safe_filename_component(channel).casefold() for channel, _ in channels]
    if len(set(channel_names)) != len(channel_names):
        raise ValueError("Channel output names collide after sanitization")
    results = []
    for channel, directory in channels:
        suffix = f"__{safe_filename_component(channel)}" if channel else ""
        if channel:
            print(f"\n=== Measuring signal channel {channel}: {directory} ===")
        channel_options = argparse.Namespace(**vars(options))
        channel_options.membrane_psf_fwhm_um = widths[channel]
        results.append(process_channel(Path(mask_dir), directory, Path(out_dir), channel_options, channel, suffix, reference_cache))

    provenance = {
        "schema_version": SCHEMA_VERSION,
        "software_version": __version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mask_dir": str(Path(mask_dir).resolve()),
        "signal_dir": str(Path(signal_dir).resolve()),
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(options).items()},
        "channels": results,
        "run_status": "incomplete" if any(r["counters"]["unmatched_masks"] for r in results) else "complete",
        "reference_geometry": [{k: v for k, v in entry.items() if k != "objects"}
                               for entry in reference_cache.values()],
        "reference_alignment_assumption": ("recorded_per_image_in_Corrections" if
             getattr(options,'alignment_mode','off') != 'off' else "user_assumed_aligned"),
    }
    path = Path(out_dir) / "measurement_provenance.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(provenance, handle, indent=2, default=str)
    print(f"\nWrote {path}")
    current_files = [Path(filename) for result in results for filename in result["files"]]
    if not current_files:
        raise ValueError("No usable objects were measured; no current-run manifest was published")
    # Old CSVs can remain for recovery, but v5.9 readers verify this current list.
    manifest = {
        "manifest_version": 1, "software_version": __version__,
        "run_status": provenance["run_status"],
        "created_utc": provenance["created_utc"],
        "files": [{"name": file.name, "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
                  for file in current_files],
        "geometry_files": [{"name": Path(entry[key]).relative_to(Path(out_dir).resolve()).as_posix(),
                            "sha256": hashlib.sha256(Path(entry[key]).read_bytes()).hexdigest()}
                           for entry in reference_cache.values()
                           for key in ("geometry_mask_file", "geometry_metadata_file", "geometry_overlay_file")],
    }
    manifest_path = Path(out_dir) / "current_measurements.json"
    manifest['geometry_files'].extend({'name':file.relative_to(out_dir).as_posix(),
                    'sha256':hashlib.sha256(file.read_bytes()).hexdigest()}
                    for file in sorted((Path(out_dir)/'Corrections').glob('*'))
                    if file.is_file() and not is_system_metadata(file))
    pending_path = manifest_path.with_suffix(".json.tmp")
    pending_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    pending_path.replace(manifest_path)
    return provenance


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def process(mask_dir: Path, signal_dir: Path, out_dir: Path, options: argparse.Namespace) -> dict:
    from vesicle_run import publish_run
    from vesicle_fast import measure_fast
    manifest = load_manifest(Path(options.metadata_manifest)) if options.metadata_manifest else {}
    # Bind a relative structural folder before copying the manifest into the
    # new Results snapshot. Its paths are relative to the source dataset.
    if not getattr(options, 'reference_dir', None) and manifest.get('segmentation_reference_dir'):
        directory = Path(manifest['segmentation_reference_dir'])
        if not directory.is_absolute():
            directory = Path(options.metadata_manifest).resolve().parent / directory
        options.reference_dir = str(directory.resolve())
    mode = getattr(options, "measurement_mode", "auto")
    if mode == "auto":
        mode = "segmentation" if manifest.get("naming_system") == "cytation5" else "fluorescence"
    options.measurement_mode = mode
    if (options.camera_offset is None and not options.estimate_camera_offset
            and not options.flatfield_manifest and manifest.get("detector_offset") is not None):
        options.camera_offset = float(manifest["detector_offset"])
        options.detector_offset_source = manifest.get("detector_offset_source", "Step 1 user setting")
    elif (options.camera_offset is not None and manifest.get("detector_offset") == options.camera_offset
          and manifest.get("detector_offset_source")):
        options.detector_offset_source = manifest["detector_offset_source"]
    if not np.isfinite(options.micron_per_pixel) or options.micron_per_pixel <= 0:
        raise ValueError("Pixel calibration must be finite and positive")
    def operation(stage):
        import shutil
        run_options = argparse.Namespace(**vars(options))
        if options.metadata_manifest:
            target=stage/'experiment_manifest.json'
            shutil.copy2(options.metadata_manifest,target)
            run_options.metadata_manifest=str(target)
        if getattr(options,'alignment_calibration',None):
            target=stage/'channel_calibration.json'
            shutil.copy2(options.alignment_calibration,target)
            run_options.alignment_calibration=str(target)
        if getattr(options,'correction_overrides',None):
            target=stage/'Review_overrides'
            shutil.copytree(options.correction_overrides,target)
            run_options.correction_overrides=str(target)
        if options.analysis_plan:
            plan_path = stage / "analysis_plan.json"
            shutil.copy2(options.analysis_plan, plan_path)
            run_options.analysis_plan = str(plan_path)
        if mode == "segmentation":
            return measure_fast(mask_dir, stage, run_options)
        return _process_full(mask_dir, signal_dir, stage, run_options)
    return publish_run(out_dir, operation)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Measure vesicle fluorescence or segmentation counts and morphology (v6)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--pixel-units-only", action="store_true", help="Fast mode: sizes in pixels; physical sizes unavailable without plate calibration")
    p.add_argument("--measurement-mode", choices=["auto", "fluorescence", "segmentation"], default="auto", help="Auto uses segmentation-only counts for plate-reader manifests")
    p.add_argument("--mask-dir", required=True)
    p.add_argument("--signal-dir", required=True,
                   help="Original OR flat-field corrected images; both are valid inputs")
    p.add_argument("--out-dir", default="Vesicle_CSVs")
    p.add_argument("--object-type", choices=["guv", "super", "bead"], default="guv",
                   help="SUPER and bead interiors are cores; lumen outputs are unavailable")
    p.add_argument("--micron-per-pixel", type=float, required=True,
                   help="Pixel calibration; required because every compartment width is physical")

    geom = p.add_argument_group("compartment geometry (microns)")
    geom.add_argument("--reference-kind", choices=["mask", "membrane", "lumen", "dic"],
                      help="Step 1 reference type; membrane peak or lumen edge centers the band. "
                           "If omitted, use manifest selection or legacy mask perimeter")
    geom.add_argument("--reference-dir", help="Structural segmentation images, exactly matched to masks")
    geom.add_argument("--reference-search-um", type=float, default=1.2,
                      help="Search half-width around the segmentation contour")
    geom.add_argument("--reference-min-valid-fraction", type=float, default=.6)
    geom.add_argument("--reference-plane", type=int)
    geom.add_argument("--reference-channel-index", type=int)
    geom.add_argument("--reference-projection", choices=["none", "max", "mean"], default="none")
    geom.add_argument("--membrane-half-width-um", type=float, default=0.47,
                      help="Half-width of the membrane band on each side of the contour")
    geom.add_argument("--lumen-gap-um", type=float, default=0.47,
                      help="Guard band between the membrane band and the lumen; protects the lumen from PSF bleed")
    geom.add_argument("--outside-gap-um", type=float, default=0.47,
                      help="Gap between the membrane band and the local-background annulus")
    geom.add_argument("--outside-width-um", type=float, default=1.17,
                      help="Width of the local-background annulus")
    geom.add_argument("--neighbour-margin-um", type=float, default=0.70,
                      help="Clearance kept from every other object, so a neighbour's point-spread "
                           "skirt is not sampled as local background")
    geom.add_argument("--membrane-method", choices=["fit", "profile", "band", "both"], default=None,
                      help="fit adds signed membrane/inside/outside separation and retains legacy profile ratios; "
                           "default is band for membrane/lumen references, profile for legacy masks")
    geom.add_argument("--membrane-psf-fwhm-um", type=float,
                      help="Measured effective lateral Gaussian PSF FWHM for the joint fit; no assumed default")
    geom.add_argument("--membrane-psf-channel", action="append", metavar="CHANNEL=UM",
                      help="Per-channel PSF override, e.g. a measured calibration for 561; repeat per channel")
    geom.add_argument("--profile-extent-um", type=float, default=1.2,
                      help="Half-length of each radial intensity profile")
    geom.add_argument("--profile-step-um", type=float, default=0.05,
                      help="Sampling step along each radial profile")

    det = p.add_argument_group("detector calibration")
    det.add_argument("--camera-offset", type=float,
                     help="Detector pedestal in counts; inherits Step 1 if available, otherwise unknown (assumed zero)")
    det.add_argument("--estimate-camera-offset", action="store_true",
                     help="Estimate the pedestal as the robust mode of the object-excluded background. "
                          "Only valid when the surrounding medium carries no fluorophore")
    det.add_argument("--saturation-level", type=float,
                     help="Sensor clipping level. Default: inferred from the maximum value in the dataset")
    det.add_argument("--saturation-reference-dir",
                     help="Folder of the ORIGINAL images, used only to detect clipping when measuring corrected data")
    det.add_argument("--flatfield-manifest",
                     help="flatfield_manifest.json; supplies the exact pedestal left in corrected images")

    sig = p.add_argument_group("signal plane selection")
    sig.add_argument("--signal-plane", type=int, help="Z/T index for stacked images")
    sig.add_argument("--signal-channel-index", type=int, help="Channel index for colour images")
    sig.add_argument("--signal-projection", choices=["none", "max", "mean"], default="none",
                     help="Explicit projection for stacks; v3 mean-projected silently")

    qc = p.add_argument_group("quality control")
    qc.add_argument("--min-region-pixels", type=int, default=20)
    qc.add_argument("--min-circularity", type=float, default=0.70)
    qc.add_argument("--max-aspect-ratio", type=float, default=2.0)
    qc.add_argument("--min-outside-valid-fraction", type=float, default=0.70)
    qc.add_argument("--min-membrane-valid-fraction", type=float, default=0.80)
    qc.add_argument("--min-profile-valid-fraction", type=float, default=0.80)
    qc.add_argument("--min-lumen-snr", type=float, default=3.0,
                    help="Enrichment is censored below this lumen signal-to-noise ratio")
    qc.add_argument("--max-saturated-pixels", type=int, default=0)
    qc.add_argument("--min-diameter-um", type=float, help="Exclude objects smaller than this equivalent diameter")
    qc.add_argument("--allow-unmatched-masks", action="store_true",
                    help="Skip masks with no exact signal match instead of failing")

    grp = p.add_argument_group("grouping")
    grp.add_argument("--metadata-manifest", help="Step 1 experiment_manifest.json")
    grp.add_argument("--analysis-plan", help="Step 4 hierarchy inclusion/combination plan")
    grp.add_argument("--condition-map", action="append", help="Fallback keyword mapping: keyword=Label")
    grp.add_argument("--timepoint-map", action="append", help="Fallback keyword mapping: keyword=Label")

    from vesicle_beads import add_arguments as add_bead_arguments
    add_bead_arguments(p)
    from vesicle_corrections import add_arguments
    add_arguments(p)
    return p


def parse_mapping(entries, parser, flag) -> Optional[dict]:
    if not entries:
        return None
    mapping = {}
    for entry in entries:
        if "=" not in entry:
            parser.error(f"Invalid {flag} {entry!r}; expected keyword=Label")
        keyword, label = (part.strip() for part in entry.split("=", 1))
        if not keyword or not label:
            parser.error(f"Invalid {flag} {entry!r}; keyword and label are required")
        mapping[keyword.lower()] = label
    return mapping


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.micron_per_pixel <= 0:
        parser.error("--micron-per-pixel must be greater than zero")
    args.condition_map = parse_mapping(args.condition_map, parser, "--condition-map")
    args.timepoint_map = parse_mapping(args.timepoint_map, parser, "--timepoint-map")
    process(Path(args.mask_dir), Path(args.signal_dir), Path(args.out_dir), args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
