#!/usr/bin/env python3
"""Headless driver for the v5 analysis pipeline.

Runs preprocessing, measurement and summary from one JSON config so a whole
analysis is reproducible from a single file that can live next to the data.

    python run_pipeline.py --config my_experiment.json
    python run_pipeline.py --write-example-config my_experiment.json

Segmentation (Cellpose) and mask correction are not driven from here: they need
the GUI, or ``python -m cellpose`` directly.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Sequence

EXAMPLE_CONFIG = {
    "_comment": "Paths may be absolute or relative to this file.",
    "micron_per_pixel": 0.233,
    "mask_dir": "Masks",
    "signal_dir": "Signal",
    "results_dir": "Results",
    "metadata_manifest": "experiment_manifest.json",
    "analysis_plan": "Results/analysis_plan.json",
    "flatfield": {
        "enabled": False,
        "output_dir": "Signal_flatfield",
        "smoothing_um": 18.0,
        "reference_dir": "",
        "min_field": 0.30,
        "dark_frame_dir": "",
        "camera_offset": None,
    },
    "measure": {
        "measurement_mode": "auto",
        "use_flatfield_corrected": False,
        "alignment_mode": "off",
        "alignment_calibration": None,
        "background_correction": False,
        "halo_mode": "auto",
        "membrane_method": None,
        "reference_kind": "mask",
        "reference_dir": None,
        "reference_search_um": 1.2,
        "object_type": "guv",
        "membrane_psf_fwhm_um": None,
        "membrane_psf_channel": [],
        "membrane_half_width_um": 0.47,
        "lumen_gap_um": 0.47,
        "outside_gap_um": 0.47,
        "outside_width_um": 1.17,
        "neighbour_margin_um": 0.70,
        "profile_extent_um": 1.2,
        "min_lumen_snr": 3.0,
        "min_diameter_um": None,
        "camera_offset": None,
        "estimate_camera_offset": False,
        "signal_plane": None,
        "signal_projection": "none",
    },
    "summary": {
        "metric": "membrane_enrichment_ratio",
        "thresholds": [1.4],
        "metric_type": "above",
        "signal_channel": "",
        "require_qc_pass": True,
        "allow_qc_flags": [],
        "exclude_images": [],
        "control_condition": "",
        "control_percentile": 95.0,
        "plot_distribution": True,
    },
}


def resolve(base: Path, value) -> Optional[str]:
    if not value:
        return None
    path = Path(value)
    return str(path if path.is_absolute() else (base / path))


def run(cmd: List[str], label: str) -> None:
    print(f"\n=== {label} ===\n$ " + " ".join(cmd))
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise SystemExit(f"{label} failed with exit code {result.returncode}")


def flag(cmd: List[str], name: str, value) -> None:
    """Append ``--name value`` when the value is set."""
    if value is None or value == "" or value is False:
        return
    if isinstance(value, (list, tuple)) and not value:
        return
    if value is True:
        cmd.append(name)
        return
    if isinstance(value, (list, tuple)):
        cmd.append(name)
        cmd.extend(str(v) for v in value)
        return
    cmd.extend([name, str(value)])


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="JSON configuration file")
    parser.add_argument("--write-example-config", metavar="PATH",
                        help="Write a commented example config and exit")
    parser.add_argument("--skip-flatfield", action="store_true")
    parser.add_argument("--skip-measure", action="store_true")
    parser.add_argument("--skip-summary", action="store_true")
    args = parser.parse_args(argv)

    if args.write_example_config:
        path = Path(args.write_example_config)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(EXAMPLE_CONFIG, handle, indent=2)
        print(f"Wrote {path}")
        return 0
    if not args.config:
        parser.error("--config is required (or use --write-example-config)")

    config_path = Path(args.config).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    base = config_path.parent
    here = Path(__file__).parent

    mpp = float(config["micron_per_pixel"])
    mask_dir = resolve(base, config["mask_dir"])
    signal_dir = resolve(base, config["signal_dir"])
    results_dir = resolve(base, config.get("results_dir", "Results"))
    Path(results_dir).mkdir(parents=True, exist_ok=True)

    flatfield = config.get("flatfield", {})
    corrected_dir = resolve(base, flatfield.get("output_dir", "Signal_flatfield"))
    manifest = str(Path(corrected_dir) / "flatfield_manifest.json") if corrected_dir else None

    if flatfield.get("enabled") and not args.skip_flatfield:
        cmd = [sys.executable, str(here / "preprocess_flatfield.py"),
               "--input-dir", signal_dir, "--output-dir", corrected_dir,
               "--micron-per-pixel", str(mpp)]
        if not flatfield.get("reference_dir"): parser.error("flatfield.reference_dir is required for shared fluorescein correction")
        flag(cmd,"--reference-dir",resolve(base,flatfield["reference_dir"]))
        flag(cmd, "--smoothing-um", flatfield.get("smoothing_um"))
        flag(cmd, "--min-field", flatfield.get("min_field"))
        flag(cmd, "--dark-frame-dir", resolve(base, flatfield.get("dark_frame_dir")))
        flag(cmd, "--camera-offset", flatfield.get("camera_offset"))
        run(cmd, "Flat-field correction")

    measure = config.get("measure", {})
    if not args.skip_measure:
        use_corrected = bool(measure.get("use_flatfield_corrected")) and flatfield.get("enabled")
        cmd = [sys.executable, str(here / "measure_vesicles.py"),
               "--mask-dir", mask_dir,
               "--signal-dir", corrected_dir if use_corrected else signal_dir,
               "--out-dir", results_dir, "--micron-per-pixel", str(mpp)]
        flag(cmd, "--metadata-manifest", resolve(base, config.get("metadata_manifest")))
        flag(cmd, "--analysis-plan", resolve(base, config.get("analysis_plan")))
        flag(cmd, "--reference-dir", resolve(base, measure.get("reference_dir")))
        flag(cmd, '--alignment-calibration', resolve(base,measure.get('alignment_calibration')))
        flag(cmd, '--correction-overrides', resolve(base,measure.get('correction_overrides')))
        for key in ('alignment_mode','alignment_max_shift_um','background_correction','aggregate_threshold_sigma',
                    'aggregate_min_area_um2','aggregate_margin_um','background_scale_um',
                    'background_min_coverage','halo_mode','halo_max_extent_um',
                    'bead_surface_inner_um','bead_surface_outer_um','bead_background_gap_um',
                    'bead_background_width_um','bead_ring_search_um'):
            flag(cmd,'--'+key.replace('_','-'),measure.get(key))
        for name, key in (
            ("--measurement-mode", "measurement_mode"),
            ("--pixel-units-only", "pixel_units_only"),
            ("--membrane-method", "membrane_method"),
            ("--reference-kind", "reference_kind"),
            ("--reference-search-um", "reference_search_um"),
            ("--reference-min-valid-fraction", "reference_min_valid_fraction"),
            ("--reference-plane", "reference_plane"),
            ("--reference-channel-index", "reference_channel_index"),
            ("--reference-projection", "reference_projection"),
            ("--object-type", "object_type"),
            ("--membrane-psf-fwhm-um", "membrane_psf_fwhm_um"),
            ("--membrane-half-width-um", "membrane_half_width_um"),
            ("--lumen-gap-um", "lumen_gap_um"),
            ("--outside-gap-um", "outside_gap_um"),
            ("--outside-width-um", "outside_width_um"),
            ("--neighbour-margin-um", "neighbour_margin_um"),
            ("--profile-extent-um", "profile_extent_um"),
            ("--profile-step-um", "profile_step_um"),
            ("--min-lumen-snr", "min_lumen_snr"),
            ("--min-diameter-um", "min_diameter_um"),
            ("--camera-offset", "camera_offset"),
            ("--saturation-level", "saturation_level"),
            ("--signal-plane", "signal_plane"),
            ("--signal-channel-index", "signal_channel_index"),
            ("--estimate-camera-offset", "estimate_camera_offset"),
        ):
            flag(cmd, name, measure.get(key))
        for calibration in measure.get("membrane_psf_channel", []):
            flag(cmd, "--membrane-psf-channel", calibration)
        if measure.get("signal_projection", "none") != "none":
            flag(cmd, "--signal-projection", measure["signal_projection"])
        if use_corrected:
            # Clipping must be judged on the originals: division by the field and
            # the float conversion both destroy the evidence.
            flag(cmd, "--saturation-reference-dir", signal_dir)
            if Path(manifest).is_file():
                flag(cmd, "--flatfield-manifest", manifest)
        run(cmd, "Measurement")

    summary = config.get("summary", {})
    current = Path(results_dir) / "current_measurements.json"
    fast = current.is_file() and json.loads(current.read_text()).get("measurement_mode") == "segmentation"
    if not args.skip_summary and not fast:
        for threshold in summary.get("thresholds", [1.4]):
            cmd = [sys.executable, str(here / "compute_ratio_summary.py"),
                   "--dir", results_dir,
                   "--metric", summary.get("metric", "membrane_enrichment_ratio"),
                   "--threshold", str(threshold)]
            flag(cmd, "--metric-type", summary.get("metric_type"))
            flag(cmd, "--signal-channel", summary.get("signal_channel"))
            flag(cmd, "--exclude-images", summary.get("exclude_images"))
            flag(cmd, "--allow-qc-flags", summary.get("allow_qc_flags"))
            flag(cmd, "--plot-distribution", summary.get("plot_distribution"))
            if summary.get("control_condition"):
                flag(cmd, "--control-condition", summary["control_condition"])
                flag(cmd, "--control-percentile", summary.get("control_percentile"))
            cmd.append("--require-qc-pass" if summary.get("require_qc_pass", True)
                       else "--no-require-qc-pass")
            run(cmd, f"Summary at threshold {threshold}")

    record = Path(results_dir) / "pipeline_run.json"
    with record.open("w", encoding="utf-8") as handle:
        json.dump({"created_utc": datetime.now(timezone.utc).isoformat(),
                   "config_path": str(config_path), "config": config}, handle, indent=2)
    print(f"\nWrote {record}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
