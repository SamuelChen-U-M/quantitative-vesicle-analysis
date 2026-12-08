#!/usr/bin/env python3
"""Timelapse mode: each tracked vesicle's measurements over time.

Joins the tracks from the tracking step to the per-vesicle rows Step 4 wrote
(matched on image and mask label, so nothing is re-measured), then writes

* a **long table** - one row per tracked vesicle per time point, with every
  Step 4 column;
* a **wide table** for one metric - one row per vesicle, one column per time
  point;
* a **summary table** - n, mean, SD, SEM, median and quartiles per group and
  time point;
* a **trace plot** - one thin line per vesicle with the group mean +/- SEM; and
* a **heatmap** - rows are vesicles, columns are time points.

The population figures (every vesicle at every time point, tracked or not)
remain Step 6's job; this module never changes the Step 4 tables.
"""

from __future__ import annotations

import argparse
import math
import warnings
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import matplotlib
from matplotlib.figure import Figure

import compute_ratio_summary as crs
from experiment_metadata import NO_CONDITION_2, NO_SUBCONDITION, natural_key
from vesicle_io import standardized_stem_from_mask
from vesicle_tracking import (
    STATUS_ACCEPTED,
    STATUS_EXCLUDED,
    TrackSet,
    load_tracks,
    time_axis,
    write_csv,
)

INCLUDE_ACCEPTED = "accepted"
INCLUDE_ALL = "all"
INCLUDE_CHOICES = (
    (INCLUDE_ACCEPTED, "Accepted tracks only"),
    (INCLUDE_ALL, "All tracks except excluded"),
)
GROUP_LEVELS = (
    ("subcondition", "Sub-condition"),
    ("condition_2", "Condition 2"),
    ("sub_2", "sub_2"),
    ("sub_3", "sub_3"),
    ("replicate", "Replicate"),
    ("field", "Field of view"),
    ("none", "All vesicles together"),
)
_GROUP_COLUMNS = {
    "subcondition": ("analysis_subcondition", "subcondition"),
    "condition_2": ("analysis_condition_2", "condition_2"),
    "sub_2": ("analysis_subsubcondition", "sub_2", "subsubcondition"),
    "sub_3": ("analysis_subsubsubcondition", "sub_3", "subsubsubcondition"),
}
PREFERRED_METRICS = ("lumen_to_membrane_ratio", "lumen_to_outside_ratio",
                     "membrane_enrichment_ratio", "lumen_background_corrected_mean")
#: Track columns written first in the long table; Step 4 columns follow.
TRACK_COLUMNS = ("track_id", "track_status", "track_flags", "track_length", "field_id", "field",
                 "condition", "condition_2", "subcondition", "sub_2", "sub_3", "replicate",
                 "image_number", "t_index", "timepoint", "time_value", "vesicle_id",
                 "mask_file", "signal_channel", "measured", "qc_excluded")
_NON_METRIC = set(TRACK_COLUMNS) | {
    "image_file", "signal_source", "datapoint", "original_condition", "wavelength",
    "schema_version", "membrane_method", "camera_offset_source", "local_background_source",
    "morphology_backend", "qc_flags", "qc_pass", "flatfield_applied", "camera_offset_known",
    "touches_image_edge", "enrichment_censored", "_source_csv",
    "software_version", "object_type", "membrane_fit_model", "membrane_fit_status",
    "reference_kind", "reference_status", "reference_valid_fraction", "reference_n_points",
    "reference_validation",
    "reference_shift_median_um", "reference_shift_min_um", "reference_shift_max_um",
    "reference_file", "reference_sha256", "geometry_mask_file", "geometry_metadata_file",
    "geometry_overlay_file", "measurement_enclosed_area_px",
    "membrane_fit_qc_flags", "membrane_fit_qc_pass", "membrane_fit_uncertainty_method",
    "qc_require", "qc_allowed_flags", "saturation_assessed", "camera_offset_validation", "measurement_mode",
}


# --------------------------------------------------------------------------
# Joining tracks to Step 4 measurements
# --------------------------------------------------------------------------

def measurement_index(rows: Sequence[Mapping]) -> Dict[Tuple[str, int, str], Mapping]:
    """Step 4 rows keyed by (image stem, mask label, signal channel)."""
    index = {}
    for row in rows:
        try:
            label = int(float(row.get("vesicle_id", "")))
        except (TypeError, ValueError):
            continue
        stem = standardized_stem_from_mask(str(row.get("mask_file", ""))).casefold()
        channel = str(row.get("signal_channel", "") or "").casefold()
        index.setdefault((stem, label, channel), row)
    return index


def signal_channels(rows: Sequence[Mapping]) -> List[str]:
    return sorted({str(row.get("signal_channel", "") or "") for row in rows}, key=natural_key)


def metric_columns(rows: Sequence[Mapping], fieldnames: Optional[Sequence[str]] = None) -> List[str]:
    """Numeric Step 4 columns that can be followed over time, preferred ones first."""
    names = list(fieldnames or (rows[0].keys() if rows else []))
    numeric = []
    for name in names:
        if name in _NON_METRIC or name.startswith("_") or name.endswith(("_qc_flags", "_qc_eligible")):
            continue
        for row in rows[:200]:
            value = crs.as_float(row.get(name))
            if math.isfinite(value):
                numeric.append(name)
                break
    preferred = [name for name in PREFERRED_METRICS if name in numeric]
    return preferred + [name for name in numeric if name not in preferred]


def build_long_table(trackset: TrackSet, rows: Sequence[Mapping], channel: str = "",
                     include: str = INCLUDE_ACCEPTED, min_timepoints: int = 1,
                     require_qc: bool = True, allowed_flags: Sequence[str] = ()) -> List[dict]:
    """One row per detection of every selected track, joined to its Step 4 row."""
    index = measurement_index(rows)
    channel_key = str(channel or "").casefold()
    x_values, _label, _actual = time_axis(trackset.timepoints)
    out = []
    for track_id, keys in trackset.tracks().items():
        status = trackset.status.get(track_id)
        if status == STATUS_EXCLUDED:
            continue
        if include == INCLUDE_ACCEPTED and status != STATUS_ACCEPTED:
            continue
        if len(keys) < max(1, int(min_timepoints)):
            continue
        info = trackset.fields[keys[0][0]]
        flags = ";".join(trackset.track_flags(track_id))
        for key in keys:
            frame = info.frames[key[1]]
            measurement = index.get((frame.stem.casefold(), key[2], channel_key))
            row = {
                "track_id": track_id, "track_status": status, "track_flags": flags,
                "track_length": len(keys), "field_id": info.field_id, "field": info.label,
                **{name: ("" if value is None else value)
                   for name, value in info.level_values().items()},
                "t_index": key[1], "timepoint": frame.timepoint, "time_value": x_values[key[1]],
                "vesicle_id": key[2], "mask_file": frame.mask_file, "signal_channel": channel,
                "measured": measurement is not None,
                "qc_require": bool(require_qc), "qc_allowed_flags": ";".join(allowed_flags),
                "qc_excluded": bool(measurement is not None and require_qc
                                    and crs.qc_excluded(measurement, list(allowed_flags))),
            }
            if measurement is not None:
                for name, value in measurement.items():
                    if name not in row and not name.startswith("_"):
                        row[name] = value
            out.append(row)
    return out


def usable_value(row: Mapping, metric: str) -> float:
    """The metric for one long-table row, or NaN when missing or QC-excluded."""
    from vesicle_review_session import excluded
    if excluded(row):
        return float("nan")
    if not row.get("measured"):
        return float("nan")
    if "qc_require" in row:
        if crs.as_bool(row["qc_require"]) and crs.qc_excluded(
                row, str(row.get("qc_allowed_flags", "")).split(";"), metric):
            return float("nan")
    elif row.get("qc_excluded"):
        return float("nan")
    return crs.as_float(row.get(metric))


def group_label(row: Mapping, level: str) -> str:
    if level == "none":
        return "All vesicles"
    if level == "field":
        return str(row.get("field", ""))
    if level == "replicate":
        value = str(row.get("replicate", "")).strip()
        return f"rep{value}" if value else "(no replicate)"
    for column in _GROUP_COLUMNS.get(level, (level,)):
        value = str(row.get(column, "") or "").strip()
        if value and value not in (NO_SUBCONDITION, NO_CONDITION_2, "None"):
            return value
    return "All vesicles"


def _tracks_by_group(long_rows: Sequence[Mapping], level: str) -> Dict[str, Dict[int, List[Mapping]]]:
    grouped: Dict[str, Dict[int, List[Mapping]]] = {}
    first_group: Dict[int, str] = {}
    for row in long_rows:
        track_id = int(row["track_id"])
        # A track belongs to the group of its first time point, so a Step 4
        # relabel at a later time point cannot split one vesicle in two.
        group = first_group.setdefault(track_id, group_label(row, level))
        grouped.setdefault(group, {}).setdefault(track_id, []).append(row)
    return {name: grouped[name] for name in sorted(grouped, key=natural_key)}


def track_matrix(tracks: Mapping[int, Sequence[Mapping]], metric: str,
                 n_timepoints: int) -> Tuple[List[int], np.ndarray]:
    ids = sorted(tracks)
    matrix = np.full((len(ids), n_timepoints), np.nan)
    for i, track_id in enumerate(ids):
        for row in tracks[track_id]:
            matrix[i, int(row["t_index"])] = usable_value(row, metric)
    return ids, matrix


def wide_table(long_rows: Sequence[Mapping], metric: str, timepoints: Sequence[str],
               level: str = "subcondition") -> List[dict]:
    rows = []
    for group, tracks in _tracks_by_group(long_rows, level).items():
        ids, matrix = track_matrix(tracks, metric, len(timepoints))
        for track_id, values in zip(ids, matrix):
            first = tracks[track_id][0]
            row = {"group": group, "track_id": track_id, "field": first.get("field", ""),
                   "track_status": first.get("track_status", ""),
                   "track_flags": first.get("track_flags", ""),
                   "n_values": int(np.isfinite(values).sum())}
            for timepoint, value in zip(timepoints, values):
                row[timepoint] = "" if not np.isfinite(value) else float(value)
            rows.append(row)
    return rows


def summary_table(long_rows: Sequence[Mapping], metric: str, timepoints: Sequence[str],
                  level: str = "subcondition", even_spacing: bool = False) -> List[dict]:
    x_values, _label, _actual = time_axis(timepoints)
    if even_spacing:
        x_values = list(range(len(timepoints)))
    rows = []
    for group, tracks in _tracks_by_group(long_rows, level).items():
        _ids, matrix = track_matrix(tracks, metric, len(timepoints))
        for t, timepoint in enumerate(timepoints):
            values = matrix[:, t][np.isfinite(matrix[:, t])]
            n = int(values.size)
            rows.append({
                "group": group, "metric": metric, "timepoint": timepoint, "time_value": x_values[t],
                "n_vesicles": n,
                "mean": float(np.mean(values)) if n else "",
                "sd": float(np.std(values, ddof=1)) if n > 1 else "",
                "sem": float(np.std(values, ddof=1) / math.sqrt(n)) if n > 1 else "",
                "median": float(np.median(values)) if n else "",
                "q1": float(np.percentile(values, 25)) if n else "",
                "q3": float(np.percentile(values, 75)) if n else "",
                "min": float(np.min(values)) if n else "",
                "max": float(np.max(values)) if n else "",
            })
    return rows


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

FIGURE_RC = {
    "font.family": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
}


def _x_positions(timepoints: Sequence[str], even_spacing: bool) -> Tuple[List[float], str, bool]:
    values, label, actual = time_axis(timepoints)
    if even_spacing or not actual:
        return [float(i) for i in range(len(timepoints))], "Time point", False
    return values, label, True


def _finish_x(ax, x, timepoints, actual):
    if actual:
        ax.set_xticks(x)
        ax.set_xticklabels([f"{value:g}" for value in x])
    else:
        ax.set_xticks(x)
        ax.set_xticklabels(list(timepoints), rotation=45 if len(timepoints) > 5 else 0,
                           ha="right" if len(timepoints) > 5 else "center")


def draw_traces(fig: Figure, long_rows: Sequence[Mapping], metric: str,
                timepoints: Sequence[str], level: str = "subcondition",
                even_spacing: bool = False, y_min: Optional[float] = None,
                y_max: Optional[float] = None, log_scale: bool = False,
                show_tracks: bool = True, show_mean: bool = True,
                metric_label: str = "") -> None:
    """One panel per group: thin line per vesicle, bold mean +/- SEM."""
    groups = _tracks_by_group(long_rows, level)
    fig.clear()
    if not groups:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "No tracked vesicles match the current selection.",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return
    x, x_label, actual = _x_positions(timepoints, even_spacing)
    columns = min(len(groups), 3)
    rows = math.ceil(len(groups) / columns)
    axes = fig.subplots(rows, columns, sharey=True, squeeze=False)
    for index, (group, tracks) in enumerate(groups.items()):
        ax = axes[index // columns][index % columns]
        colour = crs.series_colour(index, group)
        ids, matrix = track_matrix(tracks, metric, len(timepoints))
        if show_tracks:
            for values in matrix:
                keep = np.isfinite(values)
                if keep.any():
                    ax.plot(np.asarray(x)[keep], values[keep], color=colour, linewidth=0.7,
                            alpha=0.35, marker="o", markersize=2)
        if show_mean and matrix.size:
            counts = np.isfinite(matrix).sum(axis=0)
            with warnings.catch_warnings():
                # A time point where no vesicle has a value is simply left blank.
                warnings.simplefilter("ignore", RuntimeWarning)
                mean = np.nanmean(matrix, axis=0)
                sd = np.nanstd(matrix, axis=0, ddof=1)
            sem = np.where(counts > 1, sd / np.sqrt(np.maximum(counts, 1)), np.nan)
            ax.fill_between(x, mean - sem, mean + sem, color=colour, alpha=0.22, linewidth=0)
            ax.plot(x, mean, color=colour, linewidth=2.2, marker="o", markersize=4,
                    label="mean ± SEM")
        ax.set_title(f"{group}  (n = {len(ids)})", fontsize=9)
        _finish_x(ax, x, timepoints, actual)
        if log_scale:
            ax.set_yscale("log")
    for index in range(len(groups), rows * columns):
        axes[index // columns][index % columns].set_axis_off()
    first = axes[0][0]
    if y_min is not None or y_max is not None:
        first.set_ylim(bottom=y_min, top=y_max)
    fig.supxlabel(x_label, fontsize=9)
    fig.supylabel(metric_label or metric, fontsize=9)


def draw_heatmap(fig: Figure, long_rows: Sequence[Mapping], metric: str,
                 timepoints: Sequence[str], level: str = "subcondition",
                 v_min: Optional[float] = None, v_max: Optional[float] = None,
                 sort_by: str = "first", colormap: str = "viridis",
                 metric_label: str = "") -> None:
    """Rows are vesicles, columns are time points; one block per group."""
    groups = _tracks_by_group(long_rows, level)
    fig.clear()
    if not groups:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "No tracked vesicles match the current selection.",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return
    blocks = []
    for group, tracks in groups.items():
        ids, matrix = track_matrix(tracks, metric, len(timepoints))
        if sort_by in ("first", "mean") and len(ids):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                if sort_by == "mean":
                    score = np.nanmean(matrix, axis=1)
                else:
                    score = np.array([row[np.isfinite(row)][0] if np.isfinite(row).any() else np.nan
                                      for row in matrix])
            order = np.argsort(np.where(np.isfinite(score), score, np.inf), kind="stable")
            ids, matrix = [ids[i] for i in order], matrix[order]
        blocks.append((group, ids, matrix))
    finite = np.concatenate([m[np.isfinite(m)] for _, _, m in blocks]) if blocks else np.array([])
    low = v_min if v_min is not None else (float(np.percentile(finite, 2)) if finite.size else 0.0)
    high = v_max if v_max is not None else (float(np.percentile(finite, 98)) if finite.size else 1.0)
    if high <= low:
        high = low + 1.0
    cmap = matplotlib.colormaps[colormap].with_extremes(bad="#d9d9d9")
    heights = [max(len(ids), 1) for _, ids, _ in blocks]
    grid = fig.add_gridspec(len(blocks), 2, width_ratios=[30, 1], height_ratios=heights,
                            hspace=0.12, wspace=0.04)
    image = None
    for index, (group, ids, matrix) in enumerate(blocks):
        ax = fig.add_subplot(grid[index, 0])
        image = ax.imshow(np.ma.masked_invalid(matrix) if matrix.size else np.full((1, len(timepoints)), np.nan),
                          aspect="auto", cmap=cmap, vmin=low, vmax=high, interpolation="nearest")
        ax.set_ylabel(f"{group}\n(n = {len(ids)})", rotation=0, ha="right", va="center", fontsize=8,
                      labelpad=14)
        if len(ids) <= 30:
            ax.set_yticks(range(len(ids)))
            ax.set_yticklabels([f"#{i}" for i in ids], fontsize=6)
        else:
            ax.set_yticks([])
        ax.set_xticks(range(len(timepoints)))
        if index == len(blocks) - 1:
            ax.set_xticklabels(list(timepoints), rotation=45 if len(timepoints) > 5 else 0,
                               ha="right" if len(timepoints) > 5 else "center")
            ax.set_xlabel("Time point")
        else:
            ax.set_xticklabels([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    colour_axis = fig.add_subplot(grid[:, 1])
    if image is not None:
        bar = fig.colorbar(image, cax=colour_axis)
        bar.set_label(metric_label or metric, fontsize=8)


def traces_figure_size(n_groups: int) -> Tuple[float, float]:
    columns = min(max(n_groups, 1), 3)
    rows = math.ceil(max(n_groups, 1) / columns)
    return 1.0 + 2.8 * columns, 0.8 + 2.4 * rows


def heatmap_figure_size(n_tracks: int, n_groups: int) -> Tuple[float, float]:
    return 7.0, float(min(max(1.4 + 0.12 * n_tracks + 0.35 * n_groups, 3.0), 16.0))


def new_figure(size: Tuple[float, float]) -> Figure:
    with matplotlib.rc_context(FIGURE_RC):
        return Figure(figsize=size, layout="constrained")


def save_figure(fig: Figure, base: Path, formats: Sequence[str] = ("png", "svg", "pdf")) -> List[Path]:
    """Write one figure in several formats; SVG/PDF text stays editable."""
    paths = []
    with matplotlib.rc_context(FIGURE_RC):
        for fmt in formats:
            path = Path(f"{base}.{fmt}")
            fig.savefig(path, dpi=300 if fmt == "png" else None)
            paths.append(path)
    return paths


# --------------------------------------------------------------------------
# One call that writes everything
# --------------------------------------------------------------------------

def output_stem(kind: str, channel: str, metric: str = "") -> str:
    parts = ["time_course", kind]
    if channel:
        parts.append(_safe(channel))
    if metric:
        parts.append(_safe(metric))
    return "__".join(parts)


def _safe(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(text)) or "x"


def export_time_course(trackset: TrackSet, rows: Sequence[Mapping], out_dir: Path, metric: str,
                       channel: str = "", include: str = INCLUDE_ACCEPTED, min_timepoints: int = 1,
                       require_qc: bool = True, allowed_flags: Sequence[str] = (),
                       level: str = "subcondition", even_spacing: bool = False,
                       y_min: Optional[float] = None, y_max: Optional[float] = None,
                       log_scale: bool = False, v_min: Optional[float] = None,
                       v_max: Optional[float] = None, sort_by: str = "first",
                       formats: Sequence[str] = ("png", "svg", "pdf"), show_tracks: bool = True,
                       show_mean: bool = True, colormap: str = "viridis") -> Dict[str, object]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    long_rows = build_long_table(trackset, rows, channel, include, min_timepoints,
                                 require_qc, allowed_flags)
    timepoints = trackset.timepoints
    written: Dict[str, object] = {"n_tracks": len({r["track_id"] for r in long_rows})}
    ordered = list(TRACK_COLUMNS) + [k for r in long_rows[:1] for k in r if k not in TRACK_COLUMNS]
    long_path = out_dir / f"{output_stem('long', channel)}.csv"
    write_csv(long_path, [{k: r.get(k, "") for k in ordered + [k for k in r if k not in ordered]}
                           for r in long_rows])
    wide_path = out_dir / f"{output_stem('wide', channel, metric)}.csv"
    write_csv(wide_path, wide_table(long_rows, metric, timepoints, level))
    summary_path = out_dir / f"{output_stem('summary', channel, metric)}.csv"
    write_csv(summary_path, summary_table(long_rows, metric, timepoints, level, even_spacing))
    groups = _tracks_by_group(long_rows, level)
    traces = new_figure(traces_figure_size(len(groups)))
    draw_traces(traces, long_rows, metric, timepoints, level, even_spacing, y_min, y_max, log_scale,
                show_tracks, show_mean)
    trace_paths = save_figure(traces, out_dir / output_stem("traces", channel, metric), formats)
    heat = new_figure(heatmap_figure_size(written["n_tracks"], len(groups)))
    draw_heatmap(heat, long_rows, metric, timepoints, level, v_min, v_max, sort_by, colormap)
    heat_paths = save_figure(heat, out_dir / output_stem("heatmap", channel, metric), formats)
    written.update(long=long_path, wide=wide_path, summary=summary_path,
                   traces=trace_paths, heatmap=heat_paths)
    return written


def _optional_float(text: Optional[str]) -> Optional[float]:
    if text in (None, ""):
        return None
    return float(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tracking-dir", required=True, help="folder holding tracking_review.json")
    parser.add_argument("--results-dir", required=True, help="Step 4 results folder")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--metric", default="lumen_to_membrane_ratio")
    parser.add_argument("--channel", default="", help="signal channel (blank: the only one)")
    parser.add_argument("--include", choices=[c for c, _ in INCLUDE_CHOICES], default=INCLUDE_ACCEPTED)
    parser.add_argument("--min-timepoints", type=int, default=1)
    parser.add_argument("--group-by", choices=[c for c, _ in GROUP_LEVELS], default="subcondition")
    parser.add_argument("--keep-qc-failed", action="store_true")
    parser.add_argument("--allow-qc-flags", default="", help="comma-separated QC flags to tolerate")
    parser.add_argument("--even-spacing", action="store_true")
    parser.add_argument("--y-min"), parser.add_argument("--y-max")
    parser.add_argument("--log-scale", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    trackset = load_tracks(Path(args.tracking_dir))
    rows, _fields = crs.read_measurement_rows(Path(args.results_dir))
    channel = args.channel
    if not channel:
        channels = signal_channels(rows)
        channel = channels[0] if channels else ""
    written = export_time_course(
        trackset, rows, Path(args.out_dir), args.metric, channel, args.include,
        args.min_timepoints, not args.keep_qc_failed,
        [f.strip() for f in args.allow_qc_flags.split(",") if f.strip()],
        args.group_by, args.even_spacing, _optional_float(args.y_min), _optional_float(args.y_max),
        args.log_scale,
    )
    print(f"{written['n_tracks']} tracks exported.")
    for key in ("long", "wide", "summary"):
        print(f"Wrote {written[key]}")
    for key in ("traces", "heatmap"):
        for path in written[key]:
            print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
