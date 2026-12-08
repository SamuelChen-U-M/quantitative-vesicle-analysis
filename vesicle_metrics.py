"""Shared metric-specific acceptance policy for all analysis paths."""

def as_bool(value):
    return str(value).strip().casefold() in {"true", "1", "yes"}

def metric_qc_flags(row: dict, metric: str = "") -> list:
    """Shared legacy and metric-specific QC policy for v6."""
    requested_metric = metric
    if metric.startswith("log2_"):
        metric = metric[len("log2_"):]
    if metric.startswith('surface_'):
        from vesicle_beads import SURFACE_METRICS
        metric = SURFACE_METRICS.get(metric, metric)
    raw = str(row.get("qc_flags", "") or "").strip()
    flags = [f.strip() for f in raw.replace(",", ";").split(";") if f.strip()]
    if not flags and str(row.get("qc_pass", "")).strip().casefold() in {"false", "0", "no"}:
        flags = ["qc_pass=False"]
    if metric in {'membrane_mean_intensity','membrane_median_intensity','membrane_integrated_intensity',
                  'lumen_mean_intensity','lumen_median_intensity','lumen_integrated_intensity',
                  'core_mean_intensity','core_median_intensity','mask_mean_intensity','lumen_to_membrane_ratio'} and row.get('correction_artifact'):
        flags=[f for f in flags if f not in {'background_insufficient','halo_incomplete',
                   'outside_obstructed','insufficient_outside','local_background_unavailable','saturated_outside'}]
    if metric in {"membrane_to_outside_ratio", "membrane_excess_over_outside", "membrane_contrast_snr", "log2_membrane_to_outside_ratio"} and row.get("membrane_method") in ("band", "both"):
        metric = "membrane_background_corrected_mean"
    if not (metric.startswith("membrane_profile_") or metric.endswith("_profile")) and not (metric in {"membrane_to_outside_ratio", "lumen_to_membrane_ratio", "membrane_enrichment_ratio", "membrane_excess_over_outside", "membrane_contrast_snr"} and row.get("membrane_method") in ("profile", "fit")):
        flags = [f for f in flags if f != "saturated_profile"]
    if metric in {"membrane_mean_intensity", "membrane_median_intensity", "membrane_integrated_intensity", "lumen_mean_intensity", "lumen_median_intensity", "lumen_integrated_intensity"}:
        flags = [f for f in flags if f != "saturated_outside"]
    if metric in {"membrane_mean_intensity", "membrane_median_intensity",
                  "membrane_background_corrected_mean", "membrane_integrated_intensity", "membrane_integrated",
                  "membrane_integrated_corrected", "membrane_to_outside_ratio_band"}:
        # These band statistics do not divide by lumen fluorescence.
        flags = [flag for flag in flags if flag not in {"low_lumen_snr", "insufficient_lumen"}]
    if metric.startswith("membrane_fit_"):
        # The fit has its own pixel/plateau/coverage/saturation checks. It does
        # not divide by lumen intensity or use the legacy annulus/peak.
        independent = {"low_lumen_snr", "insufficient_lumen", "insufficient_membrane",
                       "insufficient_outside", "outside_obstructed", "membrane_obstructed",
                       "profile_unreliable", "local_background_unavailable", "saturated_signal", "saturated_outside", "saturated_profile"}
        flags = [f for f in flags if f not in independent]
        fit_flags = str(row.get("membrane_fit_qc_flags", "") or "")
        flags.extend(f.strip() for f in fit_flags.split(";") if f.strip())
        if not as_bool(row.get("membrane_fit_qc_pass", False)) and not fit_flags:
            flags.append("membrane_fit_unavailable")
    from vesicle_review_session import apply_policy
    return apply_policy(row, requested_metric, flags)

