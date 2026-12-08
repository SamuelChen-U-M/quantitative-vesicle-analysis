#!/usr/bin/env python3
"""Threshold summary and replicate-aware statistics (v5).

Usage
-----
    python compute_ratio_summary.py --dir Results --signal-channel 640 \\
        --metric membrane_enrichment_ratio --threshold 1.4

v5 change log
-------------
A6  Rows failing quality control are excluded by default. v3 computed every
    flag and then never read them, so edge-truncated, fragmented, obstructed and
    saturated vesicles were all counted.
A7  The experimental unit is the replicate, not the vesicle. The summary
    reports a per-replicate mean with SEM alongside the pooled proportion, every
    proportion carries a Wilson confidence interval, and the figure shows the
    individual replicate values rather than a bare bar.
A7  ``--control-condition`` derives the threshold from the negative control
    distribution, so the cut is not chosen by eye on the same data it scores.
A5  Censored and QC-excluded rows are counted explicitly, so the denominator of
    every percentage is auditable instead of silently shrinking.
C3  Image exclusions match whole stems, not prefixes: excluding ``GUV_1`` no
    longer removes ``GUV_10``.
C4  A signal channel must be named whenever the folder holds more than one, so
    the same vesicle is never counted once per channel.
C5  A missing metric column is an error, not a warning that silently drops a
    condition from the figure.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import textwrap
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import matplotlib

# Only claim the headless backend when no interactive one is already running.
# The GUI imports this module for its live preview and must keep its Qt canvas.
_ACTIVE_BACKEND = matplotlib.get_backend().lower()
if not _ACTIVE_BACKEND.startswith(("qt", "tk", "macosx", "wx", "gtk", "nbagg", "webagg")):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiment_metadata import natural_key
from vesicle_artifacts import geometry_entries, is_system_metadata, relative_artifact_path
from vesicle_stats import summarise_replicates, wilson_interval
from vesicle_comparisons import (experiment_id, normalise_experiment_id, experiment_summaries, compare_experiments,
                                 statistics_options)
import vesicle_superplot as superplot_backend
import vesicle_experiment_bars as experiment_bars_backend

SUMMARY_PREFIXES = ("ratio_summary_", "analysis_summary_", "measurement_provenance")

# Categorical palette, fixed order, validated for colour-vision deficiency on a
# light surface (worst adjacent pair dE 9.1, normal-vision floor 19.6). Hues are
# assigned in this order and never cycled: a 9th series folds into "Other"
# rather than reusing a hue that is indistinguishable under CVD.
SERIES_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                  "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
# Overlapping scatter needs every pair separable, not just neighbours, which
# caps the safe set at four. Marker shape carries identity alongside colour so
# the points never depend on hue alone.
POINT_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]
POINT_MARKERS = ["o", "s", "^", "D"]
OTHER_COLOUR = "#8a8a86"

# Populated once from --plot-config so an explicit colour chosen in Step 6 wins
# over the positional palette. Keyed by series label.
SERIES_COLOUR_OVERRIDES: dict = {}

PLOT_CONFIG_VERSION = 2

# Middle dot. Written as an escape so this backend script stays pure ASCII and
# cannot raise UnicodeEncodeError on a legacy Windows console code page.
SERIES_SEPARATOR = " \u00b7 "

# Legend heading, held in a one-element list so --plot-config can replace it
# with the names of the hierarchy levels that actually form the series: the
# legend then reads "Shock duration" rather than the generic default below.
SERIES_TITLE = ["Datapoint"]

#: Grouping levels available to the figure hierarchy, in order. Mirrors
#: experiment_metadata.GROUPING_LEVEL_KEYS; the contract test asserts they match.
PLOT_LEVELS = ("condition", "condition_2", "timepoint", "subcondition", "sub_2",
               "sub_3", "replicate")

#: The level set that existed when plot config v1/v2 was written. Legend keys in
#: those files have no replicate component, so the legacy path must not add one
#: or every saved label and colour would stop matching.
LEGACY_PLOT_LEVELS = ("condition", "timepoint", "subcondition", "sub_2", "sub_3")

#: The ORIGINAL hierarchy value for each level. Colour and label choices are keyed
#: on these, never on the Step 4 output labels, so relabelling a group upstream
#: does not silently reset its styling.
ORIGINAL_COLUMNS = {
    "condition": ("original_condition", "condition"),
    "condition_2": ("condition_2",),
    "timepoint": ("timepoint",),
    "subcondition": ("subcondition", "datapoint"),
    "sub_2": ("subsubcondition",),
    "sub_3": ("subsubsubcondition",),
    "replicate": ("replicate",),
}

#: The Step 4 output value for each level, used only to seed default labels.
DISPLAY_COLUMNS = {
    "condition": ("analysis_condition", "original_condition", "condition"),
    "condition_2": ("analysis_condition_2", "condition_2"),
    "timepoint": ("analysis_timepoint", "timepoint"),
    "subcondition": ("analysis_subcondition", "subcondition", "datapoint"),
    "sub_2": ("analysis_subsubcondition", "subsubcondition"),
    "sub_3": ("analysis_subsubsubcondition", "subsubsubcondition"),
    "replicate": ("replicate",),
}


def series_colour(index: int, label: str = "") -> str:
    """Return the colour for one series, honouring an explicit Step 6 choice."""
    override = SERIES_COLOUR_OVERRIDES.get(str(label))
    if override:
        return str(override)
    return SERIES_COLOURS[index] if index < len(SERIES_COLOURS) else OTHER_COLOUR


def first_column_value(row: dict, columns: Sequence[str]) -> str:
    """Return the first non-empty value among a fallback chain of column names."""
    for column in columns:
        raw = row.get(column)
        value = "" if raw is None else str(raw).strip()
        if value:
            return value
    return ""


def row_hierarchy(row: dict, columns=ORIGINAL_COLUMNS, levels=PLOT_LEVELS) -> tuple:
    """Return this row's hierarchy tuple across ``levels``."""
    return tuple(first_column_value(row, columns[level]) for level in levels)


def load_plot_config(path: Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict) or config.get("plot_config_version") not in (1, 2, 3, 4, 5, 6, 7, 8):
        raise ValueError("unsupported or invalid plot configuration")
    config.setdefault("x_axis_level", "condition")
    config.setdefault("levels", {})
    config.setdefault("legend_entries", [])
    config.setdefault("tiers", [])
    if not isinstance(config["tiers"], list) or not all(isinstance(t,dict) for t in config["tiers"]):
        raise ValueError("Invalid hierarchy rows in the saved plot configuration.")
    for key in ("levels","figure","analysis","distribution","statistics","experiment_bars","export"):
        if config.get(key) is not None and not isinstance(config[key],dict):
            raise ValueError(f"Invalid {key} settings in the saved plot configuration.")
    if config["x_axis_level"] not in PLOT_LEVELS:
        raise ValueError(f"unknown x-axis level: {config['x_axis_level']!r}")
    for tier in config["tiers"]:
        level = str(tier.get("level", "") or "")
        if level not in PLOT_LEVELS:
            raise ValueError(f"unknown x-axis label row level: {level!r}")
    from vesicle_data_selection import selection_from_analysis
    selection_from_analysis(config.get("analysis") or {})
    return config


def apply_plot_config(rows: Sequence[dict], config: dict) -> tuple:
    """Rewrite each row's condition/datapoint to the Step 6 figure hierarchy.

    Returns ``(x_order, series_order, colours)``.  Rewriting the two grouping
    columns in place means every downstream summary, plot, and CSV keeps working
    unchanged while honouring the chosen x-axis level, labels, and order.
    """
    x_level = config["x_axis_level"]
    levels = config.get("levels", {})
    legend_levels = [level for level in LEGACY_PLOT_LEVELS if level != x_level]
    level_index = {level: index for index, level in enumerate(LEGACY_PLOT_LEVELS)}

    def alias(level: str, value: str) -> str:
        return str(levels.get(level, {}).get("aliases", {}).get(value, value))

    entries = {}
    for entry in config.get("legend_entries", []):
        key = tuple(
            str(entry.get("values", {}).get(level, "") or "") for level in legend_levels
        )
        entries[key] = entry

    colours = {}
    x_seen, series_seen = [], []
    for row in rows:
        hierarchy = row_hierarchy(row, levels=LEGACY_PLOT_LEVELS)
        x_value = hierarchy[level_index[x_level]]
        x_label = alias(x_level, x_value) or x_value or "All"

        legend_key = tuple(hierarchy[level_index[level]] for level in legend_levels)
        entry = entries.get(legend_key)
        if entry is not None:
            series_label = str(entry.get("label") or "").strip()
            colour = str(entry.get("color") or "").strip()
        else:
            series_label, colour = "", ""
        if not series_label:
            parts = [
                alias(level, hierarchy[level_index[level]])
                for level in legend_levels
                if hierarchy[level_index[level]]
            ]
            series_label = SERIES_SEPARATOR.join(parts) or "All vesicles"
        if colour:
            colours[series_label] = colour

        row["condition"] = x_label
        row["datapoint"] = series_label
        if x_label not in x_seen:
            x_seen.append(x_label)
        if series_label not in series_seen:
            series_seen.append(series_label)

    configured_x = [
        alias(x_level, value) for value in levels.get(x_level, {}).get("order", [])
    ]
    x_order = [label for label in configured_x if label in x_seen]
    x_order += [label for label in x_seen if label not in x_order]

    configured_series = []
    for entry in config.get("legend_entries", []):
        label = str(entry.get("label") or "").strip()
        if label and label not in configured_series:
            configured_series.append(label)
    series_order = [label for label in configured_series if label in series_seen]
    series_order += [label for label in series_seen if label not in series_order]

    return x_order, series_order, colours

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e2e1dd"
VIOLIN_FILL = "#c9c8c2"

# A bar never fills its slot: 0.28 in is the print equivalent of the 24 px
# web cap, and the leftover width reads as deliberate air rather than crowding.
MAX_BAR_INCHES = 0.28


# Layout is computed in inches so the plotting area keeps a guaranteed size no
# matter how long the category names are. Sizing the axes as a *fraction* of the
# figure, then letting a legend claim the rest, is what collapses a chart into a
# sliver when labels are long.
LEGEND_CHAR_IN = 0.062      # width of one character at 9 pt
LEGEND_PAD_IN = 0.60        # swatch, gaps and frame
TICK_CHAR_IN = 0.070        # width of one character at 10 pt
LINE_HEIGHT_IN = 0.26


def condition_prefixed_labels(pairs: Sequence[tuple]) -> tuple:
    """Label each slot by its datapoint, naming the condition only when it changes.

    Repeating "No condition / " on every tick spends most of the label width on
    a word that never varies. Showing the condition only where it actually
    changes keeps every bar identifiable while leaving room for the part that
    differs.
    """
    conditions = {condition for condition, _ in pairs}
    if len(conditions) <= 1:
        return [datapoint for _, datapoint in pairs], False
    labels, previous = [], None
    for condition, datapoint in pairs:
        if condition != previous:
            labels.append(f"{condition}:\n{datapoint}")
            previous = condition
        else:
            labels.append(datapoint)
    return labels, True


def wrap_to_width(text: str, chars: int) -> str:
    chars = max(6, int(chars))
    return "\n".join(textwrap.wrap(str(text), width=chars,
                                   break_long_words=True, break_on_hyphens=False)) or str(text)


def wrap_cell_text(text: str, chars: int) -> str:
    """Wrap a table label, breaking at hyphens rather than mid-word.

    "Unbound CAPS-deltaCPP" reads as "Unbound CAPS-" / "deltaCPP" instead of
    "Unbound CAP" / "S-deltaCPP". Anything still too wide is handled by
    :func:`shrink_text_to_fit`, so nothing has to be chopped through a word.
    """
    chars = max(4, int(chars))
    wrapped = textwrap.wrap(str(text), width=chars,
                            break_long_words=False, break_on_hyphens=True)
    return "\n".join(wrapped) or str(text)


def legend_size_inches(labels: Sequence[str], title: str = "", fontsize: float = 9.0) -> tuple:
    """Estimate the space a legend needs, in inches."""
    lines = []
    for label in labels:
        lines.extend(str(label).split("\n"))
    if title:
        lines.extend(str(title).split("\n"))
    longest = max((len(line) for line in lines), default=0)
    scale = fontsize / 9.0
    width = LEGEND_PAD_IN + longest * LEGEND_CHAR_IN * scale
    height = LINE_HEIGHT_IN * scale * len(lines) + 0.35
    return width, height


def place_axes(fig, ax, axes_w: float, axes_h: float, legend_w: float = 0.0,
               left: float = 1.05, bottom: float = 1.25, top: float = 0.85,
               right_pad: float = 0.20) -> None:
    """Resize the figure around a fixed-size axes, reserving room for a legend.

    The axes keeps ``axes_w`` x ``axes_h`` inches whatever the legend needs, so
    a long category name widens the figure instead of crushing the plot.
    """
    fig_w = left + axes_w + (legend_w + 0.25 if legend_w else 0.0) + right_pad
    fig_h = bottom + axes_h + top
    fig.set_size_inches(fig_w, fig_h)
    ax.set_position([left / fig_w, bottom / fig_h, axes_w / fig_w, axes_h / fig_h])


def tick_labels_for(labels: Sequence[str], slot_inches: float) -> tuple:
    """Wrap category labels to their slot; rotate when they still will not fit.

    Returns ``(labels, rotation, horizontal alignment)``.
    """
    chars = max(6, int(slot_inches / TICK_CHAR_IN))
    wrapped = [wrap_to_width(label, chars) for label in labels]
    deepest = max((text.count("\n") + 1 for text in wrapped), default=1)
    if deepest <= 3:
        return wrapped, 0, "center"
    # Too tall stacked: rotate and let each label run diagonally instead.
    rotated = [wrap_to_width(label, max(18, chars * 2)) for label in labels]
    return rotated, 30, "right"


def apply_chart_style():
    """Recessive chrome: hairline solid grid, no top/right spines, text in ink."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.linewidth": 0.8,
        "axes.labelcolor": INK, "axes.titlecolor": INK,
        "text.color": INK, "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY,
        "xtick.labelcolor": INK, "ytick.labelcolor": INK_SECONDARY,
        "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "font.size": 10, "legend.frameon": False,
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
        "xtick.direction": "out", "ytick.direction": "out",
    })


def ordered_categories(present, explicit) -> list:
    """Order categories by an explicit list, then alphabetically.

    Matching is case-insensitive and tolerant of surrounding whitespace, so the
    order can be typed or dragged without having to reproduce the labels exactly.
    Anything named but absent from the data is skipped silently; anything present
    but unnamed follows in alphabetical order, so a new condition never vanishes
    from a figure just because the saved order predates it.
    """
    remaining = list(dict.fromkeys(present))
    ordered = []
    for wanted in (explicit or []):
        key = str(wanted).strip().casefold()
        for candidate in list(remaining):
            if str(candidate).strip().casefold() == key:
                ordered.append(candidate)
                remaining.remove(candidate)
                break
    return ordered + sorted(remaining, key=lambda v: str(v).casefold())


def read_measurement_rows(directory: Path) -> tuple:
    """Load every measurement CSV in a folder, returning rows and the field list."""
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"CSV directory not found: {directory}")
    from vesicle_combine import PROJECT, SNAPSHOT, read_snapshot
    if (directory / PROJECT).exists() or (directory / SNAPSHOT).exists():
        return read_snapshot(directory)
    files = sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() == ".csv" and not is_system_metadata(p)
        and not p.name.casefold().startswith(SUMMARY_PREFIXES)
        and not p.name.casefold().endswith("_per_image.csv")
    )
    if not files:
        raise ValueError(f"No measurement CSV files found in: {directory}")

    manifest_path = directory / "current_measurements.json"
    if manifest_path.is_file():
        with manifest_path.open(encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("publication_status", "published") != "published":
            raise ValueError("These staged measurements were not published successfully. "
                             "Use a completed Results folder or rerun Step 4 into a new output folder.")
        files, names = [], set()
        if manifest.get("manifest_version") != 1 or not isinstance(manifest.get("files"), list):
            raise ValueError("Invalid current measurement manifest")
        for entry in manifest["files"]:
            name = entry.get("name", "")
            if not name or Path(name).name != name or name.casefold() in names or not name.lower().endswith(".csv"):
                raise ValueError("Invalid or duplicate file in current measurement manifest")
            names.add(name.casefold())
            path = directory / name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != entry.get("sha256"):
                raise ValueError(f"Current measurement file is missing or changed: {name}. "
                                 "Re-measure into a fresh Results folder; partial reruns must not be combined.")
            files.append(path)

    if manifest_path.is_file():
        for entry in geometry_entries(manifest):
            name = entry["name"]
            artifact = directory / relative_artifact_path(name)
            if not artifact.is_file() or hashlib.sha256(artifact.read_bytes()).hexdigest() != entry.get("sha256"):
                raise ValueError(f"Geometry artifact is missing or changed: {name}")
    rows, fieldnames = [], []
    seen = set()
    for path in files:
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                continue
            # Union rather than trusting the first file: a run that added the
            # optional texture columns partway through must not hide them.
            for name in reader.fieldnames:
                if name not in seen:
                    seen.add(name)
                    fieldnames.append(name)
            for row in reader:
                row["_source_csv"] = path.name
                rows.append(row)
    if not rows:
        raise ValueError(f"Measurement CSV files in {directory} contain no rows")
    return rows, fieldnames


def as_float(value) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return result


def as_bool(value) -> bool:
    return str(value).strip().casefold() in {"true", "1", "yes"}


def image_stem(row: dict) -> str:
    if row.get("_combined_image"):
        return row["_combined_image"]
    name = row.get("image_file") or row.get("mask_file") or ""
    return Path(name).stem


def fluorescence_channels(rows):
    from experiment_metadata import natural_key
    return sorted({str(r.get("signal_channel") or "").strip() for r in rows
                   if str(r.get("signal_channel") or "").strip().casefold() not in ("", "dic")}, key=natural_key)


def analysis_replicate_id(row):
    """Use the resolved biological unit, retaining numeric labels for selection."""
    return normalise_experiment_id(row.get("_combined_replicate_id") or row.get("replicate"))


def select_replicates(rows, selection):
    """None includes all rows, including unassigned replicates. A subset is explicit."""
    if selection is None:
        return rows
    if not isinstance(selection, (list, tuple)) or not all(isinstance(v, str) for v in selection):
        raise ValueError("Replicate selection must be a list of IDs, or null for all.")
    keys = {normalise_experiment_id(v).casefold() for v in selection}
    if not keys:
        raise ValueError("Select at least one replicate for analysis.")
    return [row for row in rows if normalise_experiment_id(row.get("replicate")).casefold() in keys]


def replicate_key(row: dict) -> str:
    """Identify the independent experimental unit for one row."""
    if row.get("_combined_replicate_id"):
        return analysis_replicate_id(row)
    replicate = str(row.get("replicate", "")).strip()
    if replicate:
        if row.get("_combined_source"):
            # The wizard resolves biological IDs across every condition in every
            # source. A plotted column pooling conditions must still count a rep once.
            return f"rep{replicate}"
        return f"{row.get('original_condition', '')}|rep{replicate}"
    return image_stem(row)


def metric_qc_flags(row: dict, metric: str = "") -> list:
    from vesicle_metrics import metric_qc_flags as policy
    return policy(row, metric)


def qc_excluded(row: dict, allowed: Sequence[str], metric: str = "") -> bool:
    flags = metric_qc_flags(row, metric)
    return 'review_excluded' in flags or 'invalid_review_decision' in flags or any(flag not in allowed for flag in flags)


def summarise(
    rows: Sequence[dict],
    metric: str,
    threshold: float,
    direction: str,
    require_qc: bool,
    allowed_flags: Sequence[str],
    exclude_stems: Sequence[str],
    channel: str,
) -> tuple:
    """Return (group summaries, per-image summaries)."""
    excluded = {s.casefold() for s in exclude_stems}
    groups: Dict[tuple, dict] = defaultdict(lambda: {
        "n_rows": 0, "n_excluded_image": 0, "n_qc_excluded": 0, "n_censored": 0,
        "n_finite": 0, "n_matching": 0, "images": defaultdict(lambda: [0, 0]),
        "replicates": defaultdict(lambda: [0, 0]), "values": [],
        # Which rule removed each vesicle, so a large exclusion count can be
        # attributed rather than guessed at. A vesicle can carry several flags;
        # each is counted, so these sum to more than n_excluded_by_qc.
        "flag_counts": defaultdict(int),
    })

    for row in rows:
        if channel and str(row.get("signal_channel", "")).casefold() != channel.casefold():
            continue
        key = (row.get("condition", ""), row.get("datapoint", ""))
        group = groups[key]
        group["n_rows"] += 1

        if image_stem(row).casefold() in excluded:
            group["n_excluded_image"] += 1
            continue
        flags = metric_qc_flags(row, metric)
        for flag in flags:
            group["flag_counts"][flag] += 1
        if 'review_excluded' in flags or 'invalid_review_decision' in flags or (require_qc and any(flag not in allowed_flags for flag in flags)):
            group["n_qc_excluded"] += 1
            continue
        if "enrichment" in metric and as_bool(row.get("enrichment_censored", "")):
            group["n_censored"] += 1
            continue

        value = as_float(row.get(metric))
        if not math.isfinite(value):
            continue

        group["n_finite"] += 1
        group["values"].append(value)
        matched = value > threshold if direction == "above" else value < threshold
        group["n_matching"] += int(matched)
        group["images"][image_stem(row)][0] += 1
        group["images"][image_stem(row)][1] += int(matched)
        group["replicates"][replicate_key(row)][0] += 1
        group["replicates"][replicate_key(row)][1] += int(matched)

    records, per_image = [], []
    for (condition, datapoint), group in sorted(groups.items()):
        if group["n_finite"] == 0:
            continue
        percentage = 100.0 * group["n_matching"] / group["n_finite"]
        low, high = wilson_interval(group["n_matching"], group["n_finite"])

        replicate_percentages = [
            100.0 * matched / total for total, matched in group["replicates"].values() if total > 0
        ]
        replicate_stats = summarise_replicates(replicate_percentages)

        for stem, (total, matched) in sorted(group["images"].items()):
            per_image.append({
                "condition": condition, "datapoint": datapoint, "image": stem,
                "replicate": "", "n_finite": total, "n_matching": matched,
                "percentage": 100.0 * matched / total if total else float("nan"),
            })

        values = np.asarray(group["values"], dtype=float)
        records.append({
            "condition": condition,
            "datapoint": datapoint,
            "metric": metric,
            "signal_channel": channel,
            "threshold": threshold,
            "threshold_direction": direction,
            "n_rows_in_group": group["n_rows"],
            "n_excluded_by_image_list": group["n_excluded_image"],
            "n_excluded_by_qc": group["n_qc_excluded"],
            "n_censored": group["n_censored"],
            "n_analysed": group["n_finite"],
            "n_matching": group["n_matching"],
            "percentage": percentage,
            "wilson_ci_low": low,
            "wilson_ci_high": high,
            "n_images": len(group["images"]),
            "n_replicates": replicate_stats["n"],
            "replicate_mean_percentage": replicate_stats["mean"],
            "replicate_sd": replicate_stats["sd"],
            "replicate_sem": replicate_stats["sem"],
            "replicate_percentages": ";".join(f"{v:.3f}" for v in sorted(replicate_percentages)),
            "qc_flag_counts": ";".join(
                f"{flag}={count}" for flag, count in
                sorted(group["flag_counts"].items(), key=lambda kv: (-kv[1], kv[0]))),
            "metric_median": float(np.median(values)),
            "metric_p25": float(np.percentile(values, 25)),
            "metric_p75": float(np.percentile(values, 75)),
        })
    return records, per_image


def selection_note(rows, metric, require_qc, allowed_flags, exclude_stems, channel):
    """Explain absent points without relaxing the plotting acceptance policy."""
    from collections import Counter
    from vesicle_review_session import excluded as review_excluded, placement_remeasurement_needed
    counts = Counter()
    ignored = {s.casefold() for s in exclude_stems}
    for row in rows:
        if channel and str(row.get('signal_channel','')).casefold() != channel.casefold():
            continue
        if image_stem(row).casefold() in ignored:
            counts['image excluded'] += 1
        elif review_excluded(row):
            counts['review excluded'] += 1
        elif not math.isfinite(as_float(row.get(metric))):
            counts['publish reviewed placement' if placement_remeasurement_needed(row) else 'missing value'] += 1
        elif require_qc and qc_excluded(row, allowed_flags, metric):
            counts['QC excluded'] += 1
        elif 'enrichment' in metric and as_bool(row.get('enrichment_censored','')):
            counts['censored'] += 1
        else:
            counts['available'] += 1
    return ', '.join(f'{n} {label}' for label, n in counts.items()) + '. Counts precede any log-axis restriction.'


def collect_values(
    rows: Sequence[dict], metric: str, require_qc: bool, allowed_flags: Sequence[str],
    exclude_stems: Sequence[str], channel: str,
) -> list:
    """Per-vesicle values that survive every filter, with their replicate.

    The distribution figure must be built from exactly the vesicles the
    percentage was computed from, or the two panels disagree.
    """
    excluded = {s.casefold() for s in exclude_stems}
    kept = []
    for row in rows:
        if channel and str(row.get("signal_channel", "")).casefold() != channel.casefold():
            continue
        if image_stem(row).casefold() in excluded:
            continue
        from vesicle_review_session import excluded as review_excluded
        if review_excluded(row):
            continue
        if require_qc and qc_excluded(row, allowed_flags, metric):
            continue
        if "enrichment" in metric and as_bool(row.get("enrichment_censored", "")):
            continue
        value = as_float(row.get(metric))
        if not math.isfinite(value):
            continue
        replicate = analysis_replicate_id(row)
        kept.append({
            "condition": row.get("condition", ""),
            "datapoint": row.get("datapoint", ""),
            "replicate": replicate,
            "replicate_assigned": bool(replicate),
            "image": image_stem(row),
            "timepoint": first_column_value(row, ORIGINAL_COLUMNS["timepoint"]),
            "track_id": str(row.get("track_id") or ""),
            "field_id": str(row.get("field_id") or ""),
            "vesicle_id": str(row.get("vesicle_id") or ""),
            "value": value,
        })
    return kept


def derive_control_threshold(
    rows: Sequence[dict], metric: str, control: str, percentile: float,
    direction: str, require_qc: bool, allowed_flags: Sequence[str], channel: str,
    exclude_stems: Sequence[str] = (),
) -> float:
    """Set the cut from the negative-control distribution rather than by eye."""
    control = control.strip()
    if not control:
        raise ValueError("Enter the original negative-control condition name.")
    if not math.isfinite(percentile) or not 0 <= percentile <= 100:
        raise ValueError("The control percentile must be between 0 and 100.")
    controls = (r for r in rows if first_column_value(r, ORIGINAL_COLUMNS["condition"]).casefold() == control.casefold())
    values = [r["value"] for r in collect_values(controls, metric, require_qc, allowed_flags, exclude_stems, channel)]
    if not values:
        raise ValueError(f"No usable rows for control condition {control!r} and metric {metric!r}")
    q = percentile if direction == "above" else 100.0 - percentile
    threshold = float(np.percentile(values, q))
    print(f"Control-derived threshold: {metric} {'>' if direction == 'above' else '<'} {threshold:.4f} "
          f"(P{q:g} of {len(values)} {control!r} vesicles)")
    return threshold


def wrap_label(label: str, width: int = 18) -> str:
    text = str(label)
    if len(text) <= width:
        return text
    return "\n".join(textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=False))


def _bar_value(record: dict) -> tuple:
    """Height and error bar for one group: replicate mean where possible."""
    use_replicates = record["n_replicates"] >= 2
    height = record["replicate_mean_percentage"] if use_replicates else record["percentage"]
    if use_replicates and math.isfinite(record["replicate_sem"]):
        error = record["replicate_sem"]
    else:
        error = max(0.0, record["percentage"] - record["wilson_ci_low"])
    points = [float(v) for v in record["replicate_percentages"].split(";") if v]
    return height, error, points


def _finish_percentage_axes(ax, metric: str, direction: str, threshold: float,
                            records: Sequence[dict], note: str = "") -> None:
    operator = ">" if direction == "above" else "<"
    ax.set_ylabel(f"Vesicles with {metric} {operator} {threshold:g} (%)", color=INK)
    ax.set_ylim(0, 118)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.yaxis.grid(True, zorder=0)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    total_n = sum(r["n_analysed"] for r in records)
    ax.set_title(
        "Bars: mean over replicates with SEM where n>=2, else pooled proportion with Wilson interval.\n"
        f"White points are individual replicates. {total_n} vesicles analysed; per-group n in the CSV."
        + (f" {note}" if note else ""),
        fontsize=8, loc="left", color=INK_SECONDARY, pad=14)


def _plot_summary_flat(records, conditions, datapoints, metric, direction, threshold,
                       out_path: Path) -> None:
    """One slot per condition/datapoint combination that actually has data."""
    ordered = []
    for condition in conditions:
        for datapoint in datapoints:
            for record in records:
                if record["condition"] == condition and record["datapoint"] == datapoint:
                    ordered.append(record)
                    break
    if not ordered:
        return

    colour_of = {d: series_colour(i, d) for i, d in enumerate(datapoints)}
    legend_labels = {d: wrap_to_width(d, 30) for d in datapoints}
    legend_w, _ = (legend_size_inches(list(legend_labels.values()), SERIES_TITLE[0])
                   if len(datapoints) >= 2 else (0.0, 0.0))
    axes_w = min(22.0, max(5.0, 0.72 * len(ordered) + 1.2))
    fig, ax = plt.subplots()
    place_axes(fig, ax, axes_w, 5.6, legend_w, bottom=2.1, top=0.95)

    slot_inches = axes_w / len(ordered)
    width = min(0.72, MAX_BAR_INCHES / max(slot_inches, 1e-6))
    x = np.arange(len(ordered), dtype=float)
    rng = np.random.default_rng(0)

    drawn = set()
    for position, record in zip(x, ordered):
        height, error, points = _bar_value(record)
        datapoint = record["datapoint"]
        label = legend_labels[datapoint] if datapoint not in drawn else None
        drawn.add(datapoint)
        ax.bar([position], [height], width, color=colour_of[datapoint], label=label,
               edgecolor=SURFACE, linewidth=1.2, zorder=2)
        ax.errorbar([position], [height], yerr=[error], fmt="none", ecolor=INK_SECONDARY,
                    elinewidth=1.0, capsize=3, capthick=1.0, zorder=3)
        if len(points) >= 2:
            jitter = (rng.random(len(points)) - 0.5) * width * 0.55
            ax.plot(position + jitter, points, linestyle="none", marker="o", markersize=5,
                    markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.0, zorder=4)
        ceiling = max([height + error] + points) if points else height + error
        if math.isfinite(ceiling):
            ax.annotate(f"{height:.0f}%", xy=(position, ceiling), xytext=(0, 7),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=9, color=INK, zorder=5)

    # The datapoint is the axis label because it is what differs between bars;
    # the condition is added only when more than one is present.
    raw_labels, condition_shown = condition_prefixed_labels(
        [(r["condition"], r["datapoint"]) for r in ordered])
    tick_text, rotation, alignment = tick_labels_for(raw_labels, slot_inches * 1.6)
    ax.set_xticks(x)
    ax.set_xticklabels(tick_text, fontsize=9, color=INK, rotation=rotation, ha=alignment,
                       rotation_mode="anchor" if rotation else None)
    ax.set_xlim(-0.7, len(ordered) - 0.3)
    _finish_percentage_axes(ax, metric, direction, threshold, records,
                            note="Condition is named where it changes." if condition_shown else "")
    if len(datapoints) >= 2:
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0,
                  title=SERIES_TITLE[0], labelcolor=INK, alignment="left",
                  fontsize=9, title_fontsize=10)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_summary(records: Sequence[dict], metric: str, direction: str, threshold: float,
                 out_path: Path, condition_order=None, datapoint_order=None,
                 layout: str = "auto") -> None:
    """Bars: replicate mean with SEM, replicate values overlaid.

    Colour identifies the datapoint series and is matched by a legend. Every bar
    is directly labelled with its value, which is also what makes the lighter
    fills legible against the surface.

    Two layouts. ``grouped`` puts conditions on the x axis with a bar per
    datapoint inside each - right when most condition/datapoint combinations
    exist. ``flat`` gives every combination that actually has data its own slot,
    which is right when the grid is sparse: a 2x8 grid holding 8 arms is
    three-quarters empty space in grouped form, and the bars end up hairlines.
    ``auto`` picks between them by how full the grid is.
    """
    apply_chart_style()
    conditions = ordered_categories({r["condition"] for r in records}, condition_order)
    datapoints = ordered_categories({r["datapoint"] for r in records}, datapoint_order)
    lookup = {(r["condition"], r["datapoint"]): r for r in records}
    n_dp = max(1, len(datapoints))

    slots = len(conditions) * n_dp
    occupancy = len(records) / slots if slots else 1.0
    if layout == "auto":
        layout = "flat" if (slots > 4 and occupancy < 0.6) else "grouped"
        if layout == "flat":
            print(f"NOTE: only {len(records)} of {slots} condition/datapoint combinations have data "
                  f"({occupancy:.0%}); using a flat bar layout so each one gets its own slot. "
                  "Force the grouped layout with --bar-layout grouped.")

    if layout == "flat":
        return _plot_summary_flat(records, conditions, datapoints, metric, direction,
                                  threshold, out_path)

    # Size the plotting area from the number of bars, then let the legend widen
    # the figure rather than eat into the axes.
    slot = 0.82 / n_dp
    total_bars = max(1, len(conditions) * n_dp)
    axes_w = min(22.0, max(5.0, 0.42 * total_bars + 1.6, 1.5 * len(conditions)))
    axes_h = 5.6
    legend_labels = [wrap_to_width(d, 30) for d in datapoints]
    legend_w, legend_h = legend_size_inches(legend_labels, SERIES_TITLE[0]) if n_dp >= 2 else (0.0, 0.0)

    fig, ax = plt.subplots()
    place_axes(fig, ax, axes_w, axes_h, legend_w, bottom=1.35, top=0.95)
    inches_per_unit = axes_w / max(len(conditions), 1)
    width = min(slot * 0.86, MAX_BAR_INCHES / max(inches_per_unit, 1e-6))
    x = np.arange(len(conditions), dtype=float)
    rng = np.random.default_rng(0)

    for j, datapoint in enumerate(datapoints):
        colour = series_colour(j, datapoint)
        label = legend_labels[j] if j < len(SERIES_COLOURS) else "Other"
        offset = slot * (j - (n_dp - 1) / 2)
        heights, errors, positions = [], [], []
        for i, condition in enumerate(conditions):
            record = lookup.get((condition, datapoint))
            positions.append(x[i] + offset)
            if record is None:
                heights.append(np.nan)
                errors.append(np.nan)
                continue
            use_replicates = record["n_replicates"] >= 2
            heights.append(record["replicate_mean_percentage"] if use_replicates else record["percentage"])
            if use_replicates and math.isfinite(record["replicate_sem"]):
                errors.append(record["replicate_sem"])
            else:
                errors.append(max(0.0, record["percentage"] - record["wilson_ci_low"]))
        # A surface-coloured edge is the 2px gap that keeps touching bars apart.
        ax.bar(positions, heights, width, label=label, color=colour,
               edgecolor=SURFACE, linewidth=1.5, zorder=2)
        ax.errorbar(positions, heights, yerr=errors, fmt="none", ecolor=INK_SECONDARY,
                    elinewidth=1.0, capsize=3, capthick=1.0, zorder=3)

        for index, (position, condition) in enumerate(zip(positions, conditions)):
            record = lookup.get((condition, datapoint))
            if record is None:
                continue
            height = heights[index]
            if not math.isfinite(height):
                continue
            points = [float(v) for v in record["replicate_percentages"].split(";") if v]
            if len(points) >= 2:
                jitter = (rng.random(len(points)) - 0.5) * width * 0.55
                ax.plot(position + jitter, points, linestyle="none", marker="o",
                        markersize=5, markerfacecolor="white",
                        markeredgecolor=INK, markeredgewidth=1.0, zorder=4)
            # Clear the error bar and every replicate point, so the value label
            # never lands on top of a marker.
            error = errors[index] if math.isfinite(errors[index]) else 0.0
            ceiling = max([height + error] + points) if points else height + error
            ax.annotate(f"{height:.0f}%", xy=(position, ceiling), xytext=(0, 7),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=9, color=INK, zorder=5)

    operator = ">" if direction == "above" else "<"
    ax.set_ylabel(f"Vesicles with {metric} {operator} {threshold:g} (%)", color=INK)
    ax.set_ylim(0, 118)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_xticks(x)
    tick_text, rotation, alignment = tick_labels_for(conditions, inches_per_unit * 0.95)
    ax.set_xticklabels(tick_text, fontsize=9.5, color=INK,
                       rotation=rotation, ha=alignment,
                       rotation_mode="anchor" if rotation else None)
    ax.set_xlim(-0.62, len(conditions) - 0.38)
    ax.yaxis.grid(True, zorder=0)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    total_n = sum(r["n_analysed"] for r in records)
    ax.set_title(
        "Bars: mean over replicates with SEM where n>=2, else pooled proportion with Wilson interval.\n"
        f"White points are individual replicates. {total_n} vesicles analysed; per-group n in the CSV.",
        fontsize=8, loc="left", color=INK_SECONDARY, pad=14)
    # A single series is identified by the title and axis; a legend box with one
    # swatch would only restate them.
    if n_dp >= 2:
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0,
                  title=SERIES_TITLE[0], labelcolor=INK, alignment="left",
                  fontsize=9, title_fontsize=10)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_metric_distribution(values: Sequence[dict], metric: str, threshold: float,
                             direction: str, out_path: Path, condition_order=None,
                             datapoint_order=None, log_scale: bool = False) -> None:
    """Violin + box + one point per vesicle, coloured by replicate.

    The bar chart answers "what fraction crossed the line"; this answers "what
    do the underlying values actually look like". It is the figure that shows
    whether a difference in percentage comes from a shifted distribution, a
    longer tail, or one replicate carrying the result on its own.
    """
    if not values:
        return
    apply_chart_style()
    conditions = ordered_categories({v["condition"] for v in values}, condition_order)
    datapoints = ordered_categories({v["datapoint"] for v in values}, datapoint_order)

    groups, pairs = [], []
    for condition in conditions:
        for datapoint in datapoints:
            subset = [v for v in values
                      if v["condition"] == condition and v["datapoint"] == datapoint]
            if subset:
                groups.append(subset)
                pairs.append((condition, datapoint))
    if not groups:
        return
    labels = ([condition for condition, _ in pairs] if len(datapoints) == 1
              else condition_prefixed_labels(pairs)[0])

    replicates = ordered_categories({v["replicate"] for v in values}, None)
    styles = {}
    for index, replicate in enumerate(replicates):
        if index < len(POINT_COLOURS):
            styles[replicate] = (POINT_COLOURS[index], POINT_MARKERS[index], replicate)
        else:
            # Past four, no additional hue stays separable from the others for a
            # colour-blind reader in an overlapping scatter, so the tail folds
            # into one neutral entry rather than inventing a colour.
            styles[replicate] = (OTHER_COLOUR, "v", "other replicates")
    if len(replicates) > len(POINT_COLOURS):
        print(f"NOTE: {len(replicates)} replicates found; the first {len(POINT_COLOURS)} are "
              "coloured individually and the rest share one neutral 'other' entry.")

    legend_labels = sorted({style[2] for style in styles.values()})
    legend_w, _ = legend_size_inches(legend_labels, "Replicate") if len(legend_labels) >= 2 else (0.0, 0.0)
    axes_w = min(22.0, max(5.5, 1.05 * len(groups) + 1.4))
    axes_h = 5.8
    fig, ax = plt.subplots()
    place_axes(fig, ax, axes_w, axes_h, legend_w, bottom=1.55, top=0.95)
    positions = np.arange(1, len(groups) + 1, dtype=float)
    rng = np.random.default_rng(1)

    parts = ax.violinplot([[v["value"] for v in g] for g in groups], positions=positions,
                          widths=0.78, showextrema=False, showmedians=False)
    for body in parts["bodies"]:
        body.set_facecolor(VIOLIN_FILL)
        body.set_edgecolor(GRID)
        body.set_alpha(0.55)
        body.set_linewidth(0.8)
        body.set_zorder(1)

    box = ax.boxplot([[v["value"] for v in g] for g in groups], positions=positions,
                     widths=0.16, showfliers=False, patch_artist=True, zorder=2)
    for patch in box["boxes"]:
        patch.set_facecolor(SURFACE)
        patch.set_edgecolor(INK_SECONDARY)
        patch.set_linewidth(1.0)
    for key in ("whiskers", "caps", "medians"):
        for artist in box[key]:
            artist.set_color(INK_SECONDARY if key != "medians" else INK)
            artist.set_linewidth(1.0 if key != "medians" else 1.6)

    seen = set()
    for position, group in zip(positions, groups):
        for replicate in ordered_categories({v["replicate"] for v in group}, None):
            subset = [v["value"] for v in group if v["replicate"] == replicate]
            colour, marker, legend_label = styles[replicate]
            jitter = (rng.random(len(subset)) - 0.5) * 0.32
            ax.plot(position + jitter, subset, linestyle="none", marker=marker,
                    markersize=4.5, markerfacecolor=colour, markeredgecolor=SURFACE,
                    markeredgewidth=0.7, alpha=0.75, zorder=3,
                    label=legend_label if legend_label not in seen else None)
            seen.add(legend_label)

    if math.isfinite(threshold):
        ax.axhline(threshold, color=INK_SECONDARY, linewidth=1.0, zorder=1.5)
        ax.annotate(f"threshold {threshold:g}", xy=(0.995, threshold),
                    xycoords=("axes fraction", "data"), xytext=(0, 4),
                    textcoords="offset points", ha="right", va="bottom",
                    fontsize=8, color=INK_SECONDARY)

    if log_scale:
        finite = [v["value"] for v in values if v["value"] > 0]
        if finite:
            ax.set_yscale("log")
        else:
            print("NOTE: log scale requested but the metric has no positive values; using a linear axis")

    ax.set_ylabel(metric, color=INK)
    ax.set_xticks(positions)
    slot_inches = axes_w / max(len(groups), 1)
    tick_text, rotation, alignment = tick_labels_for(labels, slot_inches * 0.95)
    ax.set_xticklabels(tick_text, fontsize=9, color=INK, rotation=rotation, ha=alignment,
                       rotation_mode="anchor" if rotation else None)
    ax.set_xlim(0.4, len(groups) + 0.6)
    ax.yaxis.grid(True, zorder=0)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    # n belongs beside each group, not repeated across the title.
    for position, group in zip(positions, groups):
        ax.annotate(f"n={len(group)}", xy=(position, 0.0), xycoords=("data", "axes fraction"),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                    fontsize=8, color=INK_SECONDARY)
    ax.set_title(
        "Violin: distribution shape. Box: median and quartiles. Points: individual vesicles, "
        "coloured by replicate.",
        fontsize=8, loc="left", color=INK_SECONDARY, pad=14)
    if len(seen) >= 2:
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0,
                  title="Replicate", labelcolor=INK, alignment="left", markerscale=1.4,
                  fontsize=9, title_fontsize=10)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_ecdf(values: Sequence[dict], metric: str, threshold: float, out_path: Path,
              condition_order=None, datapoint_order=None, log_scale: bool = False) -> None:
    """Cumulative distribution per group - the whole distribution, no binning."""
    if not values:
        return
    apply_chart_style()
    conditions = ordered_categories({v["condition"] for v in values}, condition_order)
    datapoints = ordered_categories({v["datapoint"] for v in values}, datapoint_order)

    series = []
    for condition in conditions:
        for datapoint in datapoints:
            subset = sorted(v["value"] for v in values
                            if v["condition"] == condition and v["datapoint"] == datapoint)
            if subset:
                name = condition if len(datapoints) == 1 else f"{condition} / {datapoint}"
                series.append((f"{name} (n={len(subset)})", subset))
    if not series:
        return

    legend_labels = [wrap_to_width(name, 34) for name, _ in series]
    legend_w, _ = legend_size_inches(legend_labels, "") if len(series) >= 2 else (0.0, 0.0)
    fig, ax = plt.subplots()
    place_axes(fig, ax, 7.0, 5.4, legend_w, bottom=1.0, top=0.6)
    index = 0
    for (name, subset), label in zip(series, legend_labels):
        colour = series_colour(index, name)
        data = np.asarray(subset, dtype=float)
        ax.step(data, np.arange(1, data.size + 1) / data.size * 100.0, where="post",
                linewidth=2.0, solid_joinstyle="round", solid_capstyle="round",
                color=colour, label=label if index < len(SERIES_COLOURS) else "Other")
        index += 1

    if log_scale:
        positive = [v["value"] for v in values if v["value"] > 0]
        if positive:
            ax.set_xscale("log")
        else:
            print("NOTE: log scale requested but the metric has no positive values; using a linear axis")
    if math.isfinite(threshold):
        ax.axvline(threshold, color=INK_SECONDARY, linewidth=1.0)
        ax.annotate(f"threshold {threshold:g}", xy=(threshold, 99), xytext=(4, 0),
                    textcoords="offset points", ha="left", va="top",
                    fontsize=8, color=INK_SECONDARY)
    ax.set_xlabel(metric, color=INK)
    ax.set_ylabel("Cumulative share of vesicles (%)", color=INK)
    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    if index >= 2:
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0,
                  labelcolor=INK, alignment="left", fontsize=9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print(f"Wrote {out_path}")



# ==========================================================================
# Tiered bar figure
#
# The x axis carries one bar per complete combination of the chosen hierarchy
# levels, and a table beneath the axis labels those combinations row by row,
# with contiguous runs merged. Row 1 of the table is the innermost level and
# also supplies the colour, exactly as in a hand-built Origin figure.
# ==========================================================================

#: Joins a column's tier values into one grouping key. A control character so it
#: cannot collide with anything a user would type into a label.
TIER_SEPARATOR = "\x1f"

TIER_ROW_IN = 0.40          # height of one table row
TIER_LABEL_GAP_IN = 0.14    # gap between the row labels and the table
GROUP_GAP_SLOTS = 0.55      # blank slot inserted where an outer tier changes
DEFAULT_BAR_WIDTH_IN = 0.42
# With automatic mean-bar sizing, the default bar fills ~55% of a column.
MEAN_BAR_COLUMN_IN = 0.76


#: Per-element font sizes, each a multiple of the base size when left on auto.
FONT_ROLES = {
    "title": 1.45,
    "x_label": 1.10,
    "y_label": 1.10,
    "tick": 1.00,
    "table": 1.00,
    "table_row": 1.00,
    "value": 0.90,
    "legend": 0.90,
}


def resolve_fonts(style: dict) -> dict:
    """Return an explicit point size for every text role.

    A role left at 0 (or absent) scales off the base size, so a single control
    still moves everything and an individual override only affects that one role.
    """
    base = float(style.get("base_font", 10.0) or 10.0)
    configured = style.get("fonts") or {}
    resolved = {}
    for role, factor in FONT_ROLES.items():
        try:
            explicit = float(configured.get(role, 0) or 0)
        except (TypeError, ValueError):
            explicit = 0.0
        resolved[role] = explicit if explicit > 0 else base * factor
    return resolved


def _measurement_renderer(fig):
    """A standalone renderer for measuring text, leaving the figure's canvas alone."""
    from matplotlib.backends.backend_agg import RendererAgg

    dpi = float(fig.get_dpi())
    # Font metrics depend on DPI, not on the pixel area of the figure. A second
    # print-sized RGBA buffer just to measure table labels can exhaust memory.
    return RendererAgg(1, 1, dpi)


def shrink_text_to_fit(text_obj, renderer, max_width_px, max_height_px,
                       min_size=4.0) -> float:
    """Shrink one text object until it fits its box, and report the size used.

    Wrapping alone cannot guarantee a fit: a single long word, or a narrow merged
    cell, will still overflow. Measuring and shrinking is what keeps a label
    inside its cell instead of spilling across the neighbouring one.
    """
    size = float(text_obj.get_fontsize())
    for _ in range(24):
        box = text_obj.get_window_extent(renderer=renderer)
        if (box.width <= max_width_px and box.height <= max_height_px) or size <= min_size:
            break
        size = max(min_size, size * 0.92)
        text_obj.set_fontsize(size)
    return size


def tier_levels(config: dict) -> List[dict]:
    """Return the configured tier rows, innermost first, as {level, name} dicts."""
    tiers = []
    seen = set()
    for tier in config.get("tiers") or []:
        level = str(tier.get("level", "") or "")
        if level not in PLOT_LEVELS or level in seen:
            continue
        seen.add(level)
        name = str(tier.get("display_name", "") or "").strip()
        tiers.append({"level": level, "name": name or level})
    return tiers


def colour_level(config: dict) -> str:
    """The level that drives colour: always the first tier row."""
    tiers = tier_levels(config)
    return tiers[0]["level"] if tiers else str(config.get("x_axis_level", "condition"))


def _alias_fn(config: dict):
    levels = config.get("levels", {})

    def alias(level: str, value: str) -> str:
        mapped = levels.get(level, {}).get("aliases", {}).get(value, value)
        return str(mapped)

    return alias


def _order_index(config: dict, level: str, value: str) -> tuple:
    order = config.get("levels", {}).get(level, {}).get("order", [])
    if value in order:
        return (0, order.index(value), ())
    return (1, 0, natural_key(value))


def apply_tier_config(rows: Sequence[dict], config: dict) -> dict:
    """Group rows into one column per tier combination.

    Each row's ``condition`` becomes the column key (original tier values joined)
    and its ``datapoint`` becomes the colour label, so the existing summary and
    statistics code groups exactly one record per bar.
    """
    tiers = tier_levels(config)
    if not tiers:
        raise ValueError("the figure needs at least one x-axis label row")
    alias = _alias_fn(config)
    level_index = {level: index for index, level in enumerate(PLOT_LEVELS)}
    colours = {}

    for row in rows:
        hierarchy = row_hierarchy(row)
        values = [hierarchy[level_index[tier["level"]]] for tier in tiers]
        row["condition"] = TIER_SEPARATOR.join(values)
        row["datapoint"] = alias(tiers[0]["level"], values[0]) or values[0] or "All"

    for row in rows:
        label = row["datapoint"]
        colours.setdefault(label, "")
    for label in list(colours):
        explicit = config.get("colours", {}).get(label)
        if explicit:
            colours[label] = str(explicit)
    return {label: value for label, value in colours.items() if value}


def resolve_tier_columns(records: Sequence[dict], config: dict) -> List[dict]:
    """Order the columns and work out where the group gaps fall.

    Returns one dict per bar: original tier values, their display text, the
    colour label, the summary record, and the x position.
    """
    tiers = tier_levels(config)
    alias = _alias_fn(config)
    depth = len(tiers)

    columns = []
    for record in records:
        values = str(record.get("condition", "")).split(TIER_SEPARATOR)
        if len(values) != depth:
            continue
        columns.append({
            "values": values,
            "display": [alias(tier["level"], value) for tier, value in zip(tiers, values)],
            "colour_label": alias(tiers[0]["level"], values[0]) or values[0] or "All",
            "record": record,
        })

    # Outermost tier varies slowest, so it leads the sort key.
    def sort_key(column):
        return tuple(
            _order_index(config, tiers[index]["level"], column["values"][index])
            for index in reversed(range(depth))
        )

    columns.sort(key=sort_key)

    position = 0.0
    previous_outer = None
    for column in columns:
        outer = tuple(column["values"][1:]) if depth > 1 else ()
        if previous_outer is not None and outer != previous_outer:
            position += GROUP_GAP_SLOTS
        column["x"] = position
        position += 1.0
        previous_outer = outer
    return columns


def _tier_cells(columns: Sequence[dict], depth: int) -> List[List[dict]]:
    """Merge each table row into spans of equal value.

    A span breaks when the value changes *or* when any outer value changes, so
    two identical inner labels under different outer groups stay separate cells.
    """
    rows = []
    for index in range(depth):
        cells, current = [], None
        for column in columns:
            key = tuple(column["values"][index:])
            if current is not None and current["key"] == key:
                current["end"] = column["x"]
                continue
            current = {"key": key, "text": column["display"][index],
                       "start": column["x"], "end": column["x"]}
            cells.append(current)
        rows.append(cells)
    return rows


def _tier_row_label_width(tiers: Sequence[dict], font: float) -> float:
    longest = max((len(f"{tier['name']}:") for tier in tiers), default=0)
    return longest * TICK_CHAR_IN * (font / 10.0) + TIER_LABEL_GAP_IN


def _nice_ceiling(value: float, as_fraction: bool) -> float:
    """Round an axis maximum up to a readable step."""
    if not math.isfinite(value) or value <= 0:
        return 1.0 if as_fraction else 100.0
    steps = (0.1, 0.2, 0.25, 0.5, 1.0) if as_fraction else (10.0, 20.0, 25.0, 50.0, 100.0)
    for step in steps:
        if value <= step * 10:
            return math.ceil(value / (step / 2.0)) * (step / 2.0)
    return value


def _tiered_frame(fig, columns: Sequence[dict], tiers: Sequence[dict], config: dict,
                  fonts: dict, dpi: float, title: str, x_label: str, y_label: str,
                  legend_title: str, show_legend: bool, style: dict, legend_items=None) -> dict:
    """Size the figure, place the plot axes, and prepare the label-table axes.

    Shared by the bar and distribution figures so both always show the same
    columns, in the same order, with the same colours and the same table.
    """
    span = columns[-1]["x"] - columns[0]["x"] + 1.0
    plt.rcParams["font.family"] = [str(style.get("font_family") or "Arial"), "DejaVu Sans"]
    axes_w = float(style.get("width_in", 0.0)) or max(4.2, min(20.0, 0.78 * span + 1.0))
    axes_h = float(style.get("height_in", 0.0)) or 4.6

    colour_labels = []
    for column in columns:
        if column["colour_label"] not in colour_labels:
            colour_labels.append(column["colour_label"])
    palette = {label: series_colour(index, label)
               for index, label in enumerate(colour_labels)}

    legend_w = 0.0
    if show_legend and len(colour_labels) >= 2:
        legend_w, _ = legend_size_inches(colour_labels, legend_title, fonts["legend"])
    if legend_items:
        legend_w, legend_h = legend_size_inches([label for _, label in legend_items], legend_title, fonts["legend"])
        axes_h = max(axes_h, legend_h + .2)

    row_height = TIER_ROW_IN * max(0.8, fonts["table"] / 10.0)
    table_h = len(tiers) * row_height
    row_label_w = _tier_row_label_width(tiers, fonts["table_row"])
    left = max(1.05, row_label_w + 0.55)
    if y_label:
        left = max(left, row_label_w + 0.62)
    bottom = table_h + (0.30 + fonts["x_label"] / 72.0 * 2.2 if x_label else 0.22)
    top = 0.35 + (fonts["title"] / 72.0 * 2.4 if title else 0.0)
    bottom += float(style.get("_footer_height_in", 0))
    top += float(style.get("_annotation_height_in", 0))

    fig_w = left + axes_w + (legend_w + 0.25 if legend_w else 0.0) + 0.22
    fig_h = bottom + axes_h + top
    fig.set_size_inches(fig_w, fig_h)
    fig.set_dpi(dpi)
    fig.patch.set_facecolor(SURFACE)

    ax = fig.add_axes([left / fig_w, bottom / fig_h, axes_w / fig_w, axes_h / fig_h])
    ax.set_facecolor(SURFACE)
    ax.set_xlim(columns[0]["x"] - 0.5 - 0.12, columns[-1]["x"] + 0.5 + 0.12)

    inches_per_slot = axes_w / max(span, 1e-6)
    bar_width_in = float(style.get("bar_width_in", DEFAULT_BAR_WIDTH_IN))
    bar_width = min(0.82, max(0.18, bar_width_in / max(inches_per_slot, 1e-6)))

    return {
        "axes": ax, "palette": palette, "colour_labels": colour_labels,
        "columns": columns, "tiers": tiers, "fonts": fonts,
        "inches_per_slot": inches_per_slot, "bar_width": bar_width,
        "row_height": row_height, "table_h": table_h,
        "left": left, "bottom": bottom, "axes_w": axes_w,
        "fig_w": fig_w, "fig_h": fig_h, "legend_w": legend_w,
        "title": title, "x_label": x_label, "y_label": y_label,
        "legend_title": legend_title, "show_legend": show_legend,
        "legend_items": legend_items, "axes_h": axes_h,
        "style": style, "size_inches": (fig_w, fig_h),
    }


def _finish_tiered_frame(fig, frame: dict, fonts: dict, *, mean_bars=False) -> None:
    """Draw the axis chrome, the label table, the row names and the legend."""
    ax = frame["axes"]
    columns = frame["columns"]
    tiers = frame["tiers"]
    style = frame["style"]
    row_height = frame["row_height"]
    table_h = frame["table_h"]
    left, bottom = frame["left"], frame["bottom"]
    axes_w, fig_w, fig_h = frame["axes_w"], frame["fig_w"], frame["fig_h"]

    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=fonts["tick"])
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.xaxis.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side, axis_name in (("left", "y"), ("bottom", "x")):
        spine = ax.spines[side]
        spine.set_edgecolor("black" if mean_bars else GRID)
        if mean_bars:
            spine.set_gid(f"mean-bars-{axis_name}-axis")
            spine.set_clip_on(False)
    if mean_bars:
        ax.tick_params(axis="y", which="both", colors="black")
        ax.yaxis.get_offset_text().set_color("black")

    if frame["y_label"]:
        ax.set_ylabel(frame["y_label"], fontsize=fonts["y_label"], color=INK)
    if frame["title"]:
        ax.set_title(frame["title"], fontsize=fonts["title"], color=INK, pad=10,
                     y=1 + float(style.get("_annotation_height_in", 0)) / frame["axes_h"],
                     fontweight="bold")

    table_ax = fig.add_axes([
        left / fig_w, (bottom - table_h) / fig_h, axes_w / fig_w, table_h / fig_h,
    ])
    table_ax.set_xlim(ax.get_xlim())
    table_ax.set_ylim(0, len(tiers))
    table_ax.set_xticks([])
    table_ax.set_yticks([])
    table_ax.set_facecolor(SURFACE)
    for side in table_ax.spines.values():
        side.set_visible(False)

    cells_by_row = _tier_cells(columns, len(tiers))
    renderer = _measurement_renderer(fig)
    auto_shrink = bool(style.get("shrink_table_text", True))
    cell_texts = []
    for index, cells in enumerate(cells_by_row):
        y_bottom = len(tiers) - index - 1
        for cell in cells:
            x0 = cell["start"] - 0.5
            x1 = cell["end"] + 0.5
            if mean_bars and index == 0:
                # The plot's x-axis already supplies the top border. Leaving
                # it off these cells gives SVG editors one baseline to select.
                table_ax.plot([x0, x0, x1, x1],
                              [y_bottom + 1, y_bottom, y_bottom, y_bottom + 1],
                              color="black", linewidth=.9, solid_capstyle="butt", zorder=2)
            else:
                table_ax.add_patch(plt.Rectangle(
                    (x0, y_bottom), x1 - x0, 1.0, facecolor="none",
                    edgecolor="black" if mean_bars else INK, linewidth=0.9, zorder=2))
            slot_in = (x1 - x0) * frame["inches_per_slot"]
            chars = max(4, int(slot_in / (TICK_CHAR_IN * fonts["table"] / 10.0)))
            label = table_ax.text(
                (x0 + x1) / 2.0, y_bottom + 0.5,
                wrap_cell_text(cell["text"], chars),
                ha="center", va="center", fontsize=fonts["table"], color=INK, zorder=3)
            # Padding keeps the text off the cell border rather than touching it.
            width_px = (x1 - x0) * frame["inches_per_slot"] * fig.get_dpi() * 0.90
            height_px = row_height * fig.get_dpi() * 0.86
            cell_texts.append((label, width_px, height_px))

    if auto_shrink and cell_texts:
        # One size for the whole table: cells shrunk individually would make the
        # row look ragged, so every cell takes the smallest size any cell needs.
        smallest = min(
            shrink_text_to_fit(label, renderer, width_px, height_px)
            for label, width_px, height_px in cell_texts
        )
        for label, _width_px, _height_px in cell_texts:
            label.set_fontsize(smallest)

    for index, tier in enumerate(tiers):
        y_centre = (bottom - table_h + (len(tiers) - index - 0.5) * row_height) / fig_h
        fig.text((left - TIER_LABEL_GAP_IN) / fig_w, y_centre, f"{tier['name']}:",
                 ha="right", va="center", fontsize=fonts["table_row"], color=INK,
                 fontweight="bold")

    if frame["x_label"]:
        fig.text((left + axes_w / 2.0) / fig_w,
                 (0.10 + float(style.get("_footer_height_in", 0))) / fig_h, frame["x_label"],
                 ha="center", va="bottom", fontsize=fonts["x_label"], color=INK)

    if frame["legend_w"]:
        items = frame.get("legend_items") or [
            (plt.Rectangle((0, 0), 1, 1, color=frame["palette"][label]), label)
            for label in frame["colour_labels"]]
        handles, labels = zip(*items)
        ax.legend(handles, labels, loc="upper left",
                  bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0,
                  title=frame["legend_title"], labelcolor=INK, alignment="left",
                  fontsize=fonts["legend"], title_fontsize=fonts["legend"] * 1.1)


def draw_tiered_bar_figure(fig, records: Sequence[dict], config: dict, metric: str,
                           direction: str, threshold: float) -> dict:
    """Draw the tiered bar chart onto ``fig``. Returns the resolved layout.

    Drawing onto a caller-supplied figure is what lets the GUI show a live
    preview on its own canvas and save an identical file from the same code.
    """
    fig.clear()
    tiers = tier_levels(config)
    if not tiers:
        raise ValueError("the figure needs at least one x-axis label row")
    columns = resolve_tier_columns(records, config)
    if not columns:
        raise ValueError("no data matches the chosen x-axis label rows")

    style = config.get("figure", {}) or {}
    fonts = resolve_fonts(style)
    dpi = float(style.get("dpi", 200))
    show_legend = bool(config.get("show_legend", False))
    show_points = bool(style.get("show_replicate_points", True))
    show_values = bool(style.get("show_value_labels", True))
    show_errors = bool(style.get("show_error_bars", True))

    # Percentages can be shown as 0-100 or as a 0-1 ratio; everything below is
    # computed in percent and scaled once, here, so only the display changes.
    as_fraction = str(style.get("y_scale", "percent")).lower() in {"fraction", "ratio"}
    scale = 0.01 if as_fraction else 1.0
    value_format = "{:.2f}" if as_fraction else "{:.0f}%"

    operator = ">" if direction == "above" else "<"
    title = str(config.get("title", "") or "")
    x_label = str(config.get("x_label", "") or "")
    default_units = "ratio" if as_fraction else "%"
    y_label = str(config.get("y_label", "") or
                  f"Vesicles with {metric} {operator} {threshold:g} ({default_units})")
    legend_title = str(config.get("legend_title", "") or tiers[0]["name"])

    frame = _tiered_frame(fig, columns, tiers, config, fonts, dpi,
                          title, x_label, y_label, legend_title,
                          show_legend, style)
    ax = frame["axes"]
    palette = frame["palette"]
    bar_width = frame["bar_width"]

    rng = np.random.default_rng(0)
    ceiling = 0.0
    for column in columns:
        height, error, points = _bar_value(column["record"])
        height *= scale
        error = error * scale if math.isfinite(error) else error
        points = [value * scale for value in points]
        ceiling = max(
            [ceiling, height]
            + ([height + error] if math.isfinite(error) else [])
            + points
        )
        colour = palette[column["colour_label"]]
        ax.bar(column["x"], height, bar_width, color=colour, zorder=2,
               edgecolor="none")
        if show_errors and math.isfinite(error) and error > 0:
            ax.errorbar(column["x"], height, yerr=error, fmt="none", ecolor=INK_SECONDARY,
                        elinewidth=1.0, capsize=3.0, capthick=1.0, zorder=3)
        if show_points and len(points) > 1:
            jitter = (rng.random(len(points)) - 0.5) * bar_width * 0.45
            ax.scatter(column["x"] + jitter, points, s=18, facecolor="white",
                       edgecolor=INK, linewidth=0.8, zorder=4)
        if show_values and math.isfinite(height):
            offset = error if (show_errors and math.isfinite(error)) else 0.0
            headroom = max(offset, max(points) - height if points else 0.0)
            ax.annotate(value_format.format(height), (column["x"], height + headroom),
                        textcoords="offset points", xytext=(0, 5),
                        ha="center", va="bottom", fontsize=fonts["value"], color=INK,
                        zorder=5)

    # Auto headroom leaves room for the value labels above the tallest bar; a
    # fixed 0-100 axis wastes most of the panel when nothing exceeds 40%.
    y_min = float(style.get("y_min", 0.0) or 0.0)
    configured_max = style.get("y_max", None)
    if configured_max in (None, "", 0, 0.0):
        full = 1.0 if as_fraction else 100.0
        y_max = min(full, _nice_ceiling(ceiling * 1.18, as_fraction)) if ceiling > 0 else full
        y_max = max(y_max, ceiling * 1.05)
    else:
        y_max = float(configured_max)
    ax.set_ylim(y_min, y_max)

    _finish_tiered_frame(fig, frame, fonts)
    return {"columns": columns, "palette": palette,
            "size_inches": frame["size_inches"], "axes": ax}


#: Defaults for the ``distribution`` block of a plot config. Everything the
#: distribution figure can be told to do lives here, so a config written by an
#: older build simply inherits the previous behaviour.
DISTRIBUTION_DEFAULTS: Dict[str, object] = {
    "log_scale": False,
    "y_min": None,
    "y_max": None,
    "show_violin": True,
    "show_box": False,
    "show_points": True,
    "show_threshold": False,
    "superplot": True,
    "show_replicate_means": True,
    "show_summary": True,
    "show_replicate_legend": True,
    "show_counts": True,
    "replicate_mean_size": 36.0,
    "mean_spread": .24,
    "line_width": .8,
    "violin_width": 1.0,
    "violin_alpha": 0.18,
    "box_width": 0.42,
    "point_size": 7.0,
    "point_alpha": 0.35,
    "point_jitter": 0.90,
    "max_points": 0,
}


def resolve_distribution_options(config: Mapping) -> Dict[str, object]:
    """Merge a config's ``distribution`` block over the defaults."""
    resolved = dict(DISTRIBUTION_DEFAULTS)
    block = config.get("distribution") if isinstance(config, Mapping) else None
    for key, value in (block or {}).items():
        if key in resolved:
            resolved[key] = value
    return resolved


def _finite_limit(value: object) -> Optional[float]:
    """Return a usable axis limit, or None for blank / non-numeric / infinite."""
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def apply_distribution_limits(ax, options: Mapping, log_scale: bool) -> None:
    """Apply an explicit y range, keeping whichever end was left on auto.

    A non-positive limit is dropped on a log axis rather than raising: matplotlib
    would otherwise fall back to a range that has nothing to do with the data,
    and the user would see an empty panel with no explanation.
    """
    low = _finite_limit(options.get("y_min"))
    high = _finite_limit(options.get("y_max"))
    if log_scale:
        if low is not None and low <= 0:
            low = None
        if high is not None and high <= 0:
            high = None
    if low is not None and high is not None and low >= high:
        # An inverted or empty range is a typo, not an instruction.
        return
    if low is not None or high is not None:
        ax.set_ylim(bottom=low, top=high)


def draw_tiered_distribution_figure(fig, values: Sequence[dict], config: dict,
                                    metric: str, direction: str, threshold: float,
                                    log_scale: bool = False) -> dict:
    """Per-vesicle distributions on exactly the columns of the bar figure.

    Shares ``resolve_tier_columns`` and the label table with
    :func:`draw_tiered_bar_figure`, so the two figures always show the same
    columns in the same order with the same colours. Grouping the distribution
    only by the first table row, as an earlier build did, silently pooled
    everything the other rows distinguished.

    ``config["distribution"]`` carries this figure's own options (y range, which
    of violin/box/points/threshold to draw, point size and opacity). The
    ``log_scale`` argument is the command-line route and is used only when the
    config does not state one.
    """
    if resolve_distribution_options(config)["superplot"]:
        return draw_superplot_figure(fig, values, config, metric, direction, threshold, log_scale)
    fig.clear()
    tiers = tier_levels(config)
    if not tiers:
        raise ValueError("the figure needs at least one x-axis label row")

    grouped: Dict[str, List[float]] = defaultdict(list)
    for entry in values:
        grouped[str(entry.get("condition", ""))].append(float(entry["value"]))
    if not grouped:
        raise ValueError("no vesicle values survived the current filters")

    columns = resolve_tier_columns(
        [{"condition": key} for key in grouped], config
    )
    if not columns:
        raise ValueError("no data matches the chosen x-axis label rows")

    style = config.get("figure", {}) or {}
    fonts = resolve_fonts(style)
    dpi = float(style.get("dpi", 200))
    show_legend = bool(config.get("show_legend", False))

    options = resolve_distribution_options(config)
    if "log_scale" not in (config.get("distribution") or {}):
        options["log_scale"] = bool(log_scale)
    log_scale = bool(options["log_scale"])
    show_points = bool(options["show_points"])

    title = str(config.get("title", "") or "")
    x_label = str(config.get("x_label", "") or "")
    y_label = str(config.get("distribution_y_label", "") or metric)
    legend_title = str(config.get("legend_title", "") or tiers[0]["name"])

    frame = _tiered_frame(fig, columns, tiers, config, fonts, dpi,
                          title, x_label, y_label, legend_title,
                          show_legend, style)
    ax = frame["axes"]
    palette = frame["palette"]

    # A fixed seed, so the jitter and any sub-sampling are identical between the
    # on-screen preview and the file that gets saved.
    rng = np.random.default_rng(0)
    base_slot = min(0.78, max(0.22, frame["bar_width"] * 1.6))
    slot = base_slot * max(0.1, min(2.0, float(options["violin_width"])))
    box_width = slot * max(0.05, min(1.0, float(options["box_width"])))
    max_points = max(0, int(options["max_points"] or 0))
    drawn = 0
    for column in columns:
        data = np.asarray(
            sorted(grouped.get(TIER_SEPARATOR.join(column["values"]), [])), dtype=float
        )
        data = data[np.isfinite(data)]
        if log_scale:
            # A log axis cannot show zero or negative values; dropping them here
            # keeps the violin and box honest about what is actually plotted.
            data = data[data > 0]
        if data.size == 0:
            continue
        drawn += 1
        colour = palette[column["colour_label"]]
        position = column["x"]

        if options["show_violin"] and data.size >= 5 and float(np.ptp(data)) > 0:
            parts = ax.violinplot([data], positions=[position], widths=slot,
                                  showextrema=False, showmedians=False)
            for body in parts["bodies"]:
                body.set_facecolor(colour)
                body.set_alpha(float(options["violin_alpha"]))
                body.set_edgecolor(colour)
                body.set_linewidth(0.8)

        if options["show_box"]:
            box = ax.boxplot([data], positions=[position], widths=box_width,
                             showfliers=False, patch_artist=True, manage_ticks=False)
            for patch in box["boxes"]:
                patch.set_facecolor(SURFACE)
                patch.set_edgecolor(INK)
                patch.set_linewidth(0.9)
            for key in ("whiskers", "caps", "medians"):
                for line in box[key]:
                    line.set_color(INK)
                    line.set_linewidth(1.1 if key == "medians" else 0.9)

        if show_points:
            # Sub-sample so a very populous column does not become a solid block.
            sample = (data if not max_points or data.size <= max_points
                      else rng.choice(data, max_points, replace=False))
            jitter = ((rng.random(sample.size) - 0.5)
                      * slot * float(options["point_jitter"]))
            ax.scatter(position + jitter, sample,
                       s=float(options["point_size"]), facecolor=colour,
                       edgecolor="none", alpha=float(options["point_alpha"]),
                       zorder=1)

    if not drawn:
        raise ValueError(
            "no vesicle values are plottable on this axis"
            + (" (a log axis cannot show zero or negative values)" if log_scale else "")
        )

    if options["show_threshold"] and math.isfinite(threshold):
        ax.axhline(threshold, color=INK_SECONDARY, linewidth=1.0, linestyle=(0, (4, 3)),
                   zorder=4)
        ax.annotate(
            f"threshold {threshold:g}",
            xy=(ax.get_xlim()[1], threshold), xytext=(-4, 3),
            textcoords="offset points", ha="right", va="bottom",
            fontsize=fonts["value"], color=INK_SECONDARY, zorder=5,
        )

    if log_scale:
        ax.set_yscale("log")
    ax.margins(y=0.06)
    # After the margins, so an explicit limit is the last word on the axis.
    apply_distribution_limits(ax, options, log_scale)
    _finish_tiered_frame(fig, frame, fonts)
    return {"columns": columns, "palette": palette,
            "size_inches": frame["size_inches"], "axes": ax,
            "options": options}


def distribution_experiment_analysis(values, config, metric, channel=""):
    """Full-data experiment summaries and tests, independent of display options."""
    columns, grouped = _distribution_groups(values, config, False)
    means, comparisons = compare_experiments(columns, grouped, config, TIER_SEPARATOR)
    for row in means + comparisons:
        row.update(metric=metric, signal_channel=channel)
    return means, comparisons


def draw_experiment_bar_figure(fig, values, config, metric, direction, threshold, *, reference_values=None):
    """Render experiment means as bars using the SuperPlot's hierarchy and tests."""
    return draw_superplot_figure(fig, values, config, metric, direction, threshold,
                                figure_kind="experiment_bars", reference_values=reference_values)


def draw_superplot_figure(fig, values, config, metric, direction, threshold, log_scale=False,
                          figure_kind="distribution", reference_values=None):
    mean_bars = figure_kind == "experiment_bars"
    fig.clear()
    tiers = tier_levels(config)
    if not tiers:
        raise ValueError("The figure needs at least one x-axis label row")
    columns, grouped = _distribution_groups(values, config, False)
    if not columns:
        raise ValueError("No values match the selected hierarchy")
    options = resolve_distribution_options(config)
    if "log_scale" not in (config.get("distribution") or {}):
        options["log_scale"] = bool(log_scale)
    bar_options = experiment_bars_backend.options(config) if mean_bars else None
    if mean_bars:
        options.update(experiment_bars_backend.display_options(config), max_points=0)
    bar_analysis = experiment_bar_analysis(values, config, reference_values) if mean_bars else None
    normalized = bool(bar_analysis and bar_analysis["normalization"]["enabled"])
    stats_options = statistics_options(bar_analysis["config"] if mean_bars else config)
    if mean_bars:
        summaries, comparisons = bar_analysis["means"], bar_analysis["comparisons"]
    else:
        summaries, comparisons = compare_experiments(columns, grouped, config, TIER_SEPARATOR)
    styles = superplot_backend.experiment_styles(values, config)
    present = ({r["replicate"] for r in summaries} if mean_bars else
               {experiment_id(e) for entries in grouped.values() for e in entries})
    legend = superplot_backend.legend_items(styles, present) if options["show_replicate_legend"] else None
    brackets, lanes = superplot_backend.plan_brackets(columns, comparisons, stats_options)
    style = dict(config.get("figure") or {})
    fonts = resolve_fonts(style)
    lane_height = max(.26, fonts["value"] / 72 * 1.65 + .11) + max(0., float(stats_options["bracket_spacing"]) - .05)
    style["_annotation_height_in"] = lanes * lane_height + (.06 if lanes else 0)
    foot = []
    norm_label = ""
    if normalized:
        norm = bar_analysis["normalization"]
        norm_label = str((config.get("levels", {}).get(norm["level"], {}).get("aliases") or {}).get(norm["reference"], norm["reference"]))
        foot.append(f"Each experiment mean divided by its own {norm_label} mean; other plotted hierarchy levels matched.")
        omitted = sum(r["status"] == "excluded" for r in bar_analysis["audit"])
        if omitted:
            foot.append(f"{omitted} experiment means omitted: missing/invalid matched references or time grouping. See normalization audit.")
    if mean_bars:
        replicate_input = config.get('observation_kind') == 'replicate_measurement'
        foot.append(("Bars: mean of independent replicate measurements." if replicate_input else
                     "Bars: equal-weight mean of experiment means.") +
                    (" Errors: " + bar_options["error"].upper() + "." if options["show_errors"] else "") +
                    ((" Symbols: individual replicate measurements." if replicate_input else
                      " Symbols: individual experiment means.") if options["show_means"] else ""))
        if options["show_errors"] and any(sum(tuple(json.loads(r["column_key"])) == tuple(c["values"]) for r in summaries) == 1 for c in columns):
            foot.append("No error interval for columns with only one experiment.")
        if options["log_scale"] or ((options["y_min"] or 0) > 0 or (options["y_max"] or 0) < 0):
            foot.append("Displayed Y range omits the zero baseline.")
    elif options["show_replicate_means"]:
        foot.append("Large symbols: experiment means" +
                    ("; black summary: equal-weight mean \u00b1 SEM." if options["show_summary"] else "."))
    elif options["show_summary"]:
        foot.append("Black summary: equal-weight mean \u00b1 SEM of experiment means.")
    if options["show_counts"]:
        ns = [len({experiment_id(e) for e in grouped[TIER_SEPARATOR.join(c["values"])]} - {""}) for c in columns]
        counts = [len(grouped[TIER_SEPARATOR.join(c["values"])]) for c in columns]
        if mean_bars:
            bar_counts = experiment_bars_backend.summarize(columns, summaries)
            ns = [r["n_experiments"] for r in bar_counts]
            counts = [r["n_objects"] for r in bar_counts]
        def extent(numbers):
            return str(min(numbers)) if min(numbers) == max(numbers) else f"{min(numbers)}\u2013{max(numbers)}"
        if config.get('observation_kind') == 'replicate_measurement':
            foot.append(f"Per column: n = {extent(ns)} independent replicate measurements. No image/object counts apply.")
        else:
            foot.append(f"Per column: n = {extent(ns)} experiments; N = {extent(counts)} objects. Counts by column are in the source tables.")
    if comparisons:
        method = "Paired t-tests" if stats_options["method"] == "paired" else "Welch t-tests"
        scale = "; log2 of experiment means" if stats_options["scale"] == "log2_means" else ""
        if normalized:
            scale = "; log2 of normalized experiment means" if stats_options["scale"] == "log2_means" else "; normalized experiment means"
        correction = "Holm-adjusted" if stats_options["correction"] == "holm" else "unadjusted"
        foot.append(f"{method}, two-sided{scale}; {correction} P; {len(comparisons)} planned comparisons.")
        if brackets and stats_options["annotation"] == "stars":
            foot.append("* P < .05; ** P < .01; *** P < .001; **** P < .0001; ns \u2265 .05.")
    if not all(experiment_id(e) for entries in grouped.values() for e in entries):
        foot.append("Unassigned objects do not contribute to bars, experiment means or tests." if mean_bars else
                    "Unassigned objects contribute to the point cloud only; no experiment mean or test contribution.")
    if options["log_scale"]:
        foot.append("Log axis hides non-positive points/intervals; experiment means and tests still use all eligible values.")
    if options["max_points"]:
        foot.append(f"Display cap: {options['max_points']} objects per column; summaries and tests use all eligible values.")
    footer_size = max(7., fonts["value"] * .85)
    compact_mean_bars = mean_bars and len(columns) > 1 and not float(style.get("width_in") or 0)
    if compact_mean_bars:
        # Use the same column span as the axis and hierarchy table, including
        # the extra space between outer groups. Keep explicit plot widths.
        span = columns[-1]["x"] - columns[0]["x"] + 1.0
        style["width_in"] = min(20.0, MEAN_BAR_COLUMN_IN * span)
    wrap_width = max(24 if compact_mean_bars else 55,
                     int((float(style.get("width_in") or 5.0) + 1) * 72 / (footer_size * .49)))
    foot = [line for paragraph in foot for line in textwrap.wrap(paragraph, wrap_width)]
    line_height = footer_size / 72 * 1.45
    style["_footer_height_in"] = len(foot) * line_height + .12 if foot else 0
    y_label = str((options["y_label"] if mean_bars else config.get("distribution_y_label")) or metric)
    if normalized:
        y_label += f" (fold of {norm_label})"
    frame = _tiered_frame(fig, columns, tiers, config, fonts, float(style.get("dpi", 200)),
                         str((mean_bars and options["title"]) or config.get("title") or ""),
                         str((mean_bars and options["x_label"]) or config.get("x_label") or ""),
                         y_label, "Experiment", False, style, legend)
    ax = frame["axes"]
    slot = .82 * max(.1, min(2., float(options["violin_width"])))
    result = (experiment_bars_backend.draw(ax, columns, summaries, styles, options, config,
                                          width=options["width"] or max(.34, frame["bar_width"])) if mean_bars else
              superplot_backend.draw_distribution(ax, columns, grouped, summaries, styles, options, TIER_SEPARATOR, slot))
    if normalized:
        ax.axhline(1., color=INK_SECONDARY, lw=.8, ls=(0, (4, 3)))
    if not normalized and options["show_threshold"] and math.isfinite(threshold):
        ax.axhline(threshold, color=INK_SECONDARY, lw=.8, ls=(0, (4, 3)))
        ax.annotate(f"threshold {threshold:g}", xy=(ax.get_xlim()[1], threshold), xytext=(-4, 3),
                    textcoords="offset points", ha="right", fontsize=fonts["value"])
    if options["log_scale"]:
        if mean_bars and not any(r["mean"] > 0 for r in summaries):
            raise ValueError("Mean bars: no positive experiment means to display. Choose a linear axis.")
        ax.set_yscale("log")
    ax.margins(y=.06)
    if mean_bars and not options["log_scale"]:
        low, high = ax.get_ylim()
        ax.set_ylim(min(0., low), max(0., high))
    if mean_bars:
        low, high = ax.get_ylim()
        low = low if options["y_min"] is None else options["y_min"]
        high = high if options["y_max"] is None else options["y_max"]
        if high <= low:
            raise ValueError("Mean bars: the manual Y limit crosses the automatic limit. Set both bounds or clear the manual limit.")
        ax.set_ylim(low, high)
        if not options["log_scale"] and low < 0 < high:
            ax.axhline(0, color="black", lw=.65, zorder=0, gid="mean-bars-zero")
        if options["tick_step"] and not options["log_scale"]:
            from matplotlib.ticker import MultipleLocator
            # Matplotlib widens nearly identical bounds. Check the effective
            # range: the locator allocates ticks from that range, not the text boxes.
            actual_low, actual_high = map(float,ax.get_ylim())
            if (actual_high - actual_low) / options["tick_step"] > 200:
                raise ValueError("Mean bars: increase the tick interval to show at most 200 intervals.")
            ax.yaxis.set_major_locator(MultipleLocator(options["tick_step"]))
    else:
        apply_distribution_limits(ax, options, bool(options["log_scale"]))
    if mean_bars and options["log_scale"]:
        experiment_bars_backend.bound_log_artists(ax, result)
    _finish_tiered_frame(fig, frame, fonts, mean_bars=mean_bars)
    ax.yaxis.grid(False)
    superplot_backend.draw_brackets(ax, brackets, stats_options, frame["axes_h"], lane_height, fonts["value"])
    for index, line in enumerate(reversed(foot)):
        fig.text(.5, (.10 + index * line_height) / frame["fig_h"], line,
                 ha="center", va="bottom", fontsize=footer_size, color=INK_SECONDARY)
    return dict(result, columns=columns, palette=frame["palette"], axes=ax,
                size_inches=frame["size_inches"], options=options, replicate_styles=styles,
                replicate_means=summaries, comparisons=comparisons, brackets=brackets,
                normalization_audit=bar_analysis["audit"] if mean_bars else [])


def _distribution_groups(values: Sequence[dict], config: dict,
                         log_scale: bool = False) -> Tuple[List[dict], Dict[str, List[dict]]]:
    """Resolve the distribution figure's columns and the entries behind each.

    Shared by the figure and by :func:`distribution_statistics`, so a number in
    the exported table is computed from exactly the vesicles the violin and box
    were drawn from. Resolving the columns twice, independently, is how a table
    quietly stops describing its own figure.

    On a log axis the figure cannot show values at or below zero, so they are
    dropped here too and counted in ``n_excluded_non_positive``.
    """
    grouped: Dict[str, List[dict]] = defaultdict(list)
    for entry in values:
        value = as_float(entry.get("value"))
        if not math.isfinite(value):
            continue
        grouped[str(entry.get("condition", ""))].append(entry)

    columns = resolve_tier_columns([{"condition": key} for key in grouped], config)
    resolved: Dict[str, List[dict]] = {}
    for column in columns:
        key = TIER_SEPARATOR.join(column["values"])
        entries = grouped.get(key, [])
        if log_scale:
            entries = [e for e in entries if as_float(e.get("value")) > 0]
        resolved[key] = entries
    return columns, resolved


def _geometric_statistics(array: np.ndarray) -> Tuple[float, float]:
    """Geometric mean and geometric standard deviation.

    Both are undefined when any value is zero or negative; the caller writes an
    empty cell rather than a silently dropped subset, because a geometric mean
    over "only the positive ones" is a different quantity with the same name.
    """
    if array.size == 0 or float(np.min(array)) <= 0:
        return float("nan"), float("nan")
    logs = np.log(array)
    geometric_mean = float(np.exp(np.mean(logs)))
    if array.size < 2:
        return geometric_mean, float("nan")
    return geometric_mean, float(np.exp(np.std(logs, ddof=1)))


def _whiskers(array: np.ndarray, whis: float = 1.5) -> Tuple[float, float, int]:
    """Box-plot whisker ends and the number of points beyond them.

    Matches matplotlib's convention exactly: the whisker reaches the most
    extreme observation still inside Q1 - 1.5*IQR .. Q3 + 1.5*IQR, rather than
    the fence itself. ``tests/test_plots.py`` asserts this against
    ``matplotlib.cbook.boxplot_stats`` so the exported numbers reconstruct the
    box that was drawn.
    """
    if array.size == 0:
        return float("nan"), float("nan"), 0
    q1, q3 = (float(v) for v in np.percentile(array, (25, 75)))
    iqr = q3 - q1
    low_fence, high_fence = q1 - whis * iqr, q3 + whis * iqr
    inside_low = array[array >= low_fence]
    inside_high = array[array <= high_fence]
    low = float(np.min(inside_low)) if inside_low.size else float(np.min(array))
    high = float(np.max(inside_high)) if inside_high.size else float(np.max(array))
    outliers = int(np.count_nonzero((array < low) | (array > high)))
    return low, high, outliers


#: Columns of the distribution statistics table, in order.
DISTRIBUTION_STAT_FIELDS = (
    "column", "metric", "signal_channel", "n_vesicles", "n_replicates",
    "n_excluded_non_positive",
    "mean", "sd", "sem_vesicles", "geometric_mean", "geometric_sd",
    "min", "p5", "p10", "q1", "median", "q3", "p90", "p95", "max",
    "iqr", "whisker_low", "whisker_high", "n_outliers", "log_scale",
)

#: Columns of the per-vesicle table, in order.
DISTRIBUTION_VALUE_FIELDS = (
    "column", "metric", "signal_channel", "replicate", "image", "value",
    "replicate_assigned", "timepoint", "field_id", "track_id", "vesicle_id",
)


def _tier_column_names(tiers: Sequence[dict], reserved: Sequence[str]) -> List[str]:
    """Unique CSV header for each label-table row.

    A level the user named "median" or "column" would otherwise overwrite a
    statistic of the same name, because a CSV row is a dict. Collisions get a
    ``_level`` suffix rather than silently losing the number.
    """
    taken = {str(name) for name in reserved}
    names: List[str] = []
    for tier in tiers:
        name = str(tier.get("name") or tier.get("level") or "level")
        candidate = name
        suffix = 0
        while candidate in taken:
            suffix += 1
            candidate = f"{name}_level" if suffix == 1 else f"{name}_level{suffix}"
        taken.add(candidate)
        names.append(candidate)
    return names


def distribution_statistics(
    values: Sequence[dict], config: dict, metric: str,
    log_scale: bool = False, channel: str = "",
) -> List[dict]:
    """Descriptive statistics for each column of the distribution figure.

    One row per plotted column, carrying the label-table values as their own
    columns so the table can be read without decoding the internal group key.

    ``sem_vesicles`` is deliberately named: it is the standard error of the
    pooled vesicles, which describes how precisely this sample was measured, not
    how reproducible the biology is. The replicate-level error that belongs on a
    figure is in the summary CSV's ``replicate_sem``.
    """
    tiers = tier_levels(config)
    tier_names = _tier_column_names(tiers, DISTRIBUTION_STAT_FIELDS)
    columns, grouped = _distribution_groups(values, config, log_scale)

    rows: List[dict] = []
    for column in columns:
        key = TIER_SEPARATOR.join(column["values"])
        entries = grouped.get(key, [])
        raw_entries = [
            e for e in values
            if str(e.get("condition", "")) == key and math.isfinite(as_float(e.get("value")))
        ]
        array = np.asarray(
            sorted(as_float(e.get("value")) for e in entries), dtype=float)
        if array.size == 0:
            continue

        p5, p10, q1, median, q3, p90, p95 = (
            float(v) for v in np.percentile(array, (5, 10, 25, 50, 75, 90, 95)))
        whisker_low, whisker_high, outliers = _whiskers(array)
        geometric_mean, geometric_sd = _geometric_statistics(array)
        replicates = {experiment_id(e) for e in entries} - {""}
        sd = float(np.std(array, ddof=1)) if array.size >= 2 else float("nan")

        row = {
            "column": " | ".join(column["display"]),
            "metric": metric,
            "signal_channel": channel,
            "n_vesicles": int(array.size),
            "n_replicates": len(replicates),
            "n_excluded_non_positive": len(raw_entries) - len(entries),
            "mean": float(np.mean(array)),
            "sd": sd,
            "sem_vesicles": sd / math.sqrt(array.size) if array.size >= 2 else float("nan"),
            "geometric_mean": geometric_mean,
            "geometric_sd": geometric_sd,
            "min": float(array[0]),
            "p5": p5, "p10": p10, "q1": q1, "median": median,
            "q3": q3, "p90": p90, "p95": p95,
            "max": float(array[-1]),
            "iqr": q3 - q1,
            "whisker_low": whisker_low,
            "whisker_high": whisker_high,
            "n_outliers": outliers,
            "log_scale": bool(log_scale),
        }
        # The label-table values as readable columns, outermost row last.
        for name, value, display in zip(tier_names, column["values"], column["display"]):
            row[name] = display or value
        rows.append(row)
    return rows


def distribution_values_long(
    values: Sequence[dict], config: dict, metric: str,
    log_scale: bool = False, channel: str = "",
) -> List[dict]:
    """One row per plotted vesicle, for re-plotting the distribution elsewhere.

    Carries the same column label and label-table values as the statistics
    table, so the two join on ``column`` without any decoding.
    """
    tiers = tier_levels(config)
    tier_names = _tier_column_names(tiers, DISTRIBUTION_VALUE_FIELDS)
    columns, grouped = _distribution_groups(values, config, log_scale)

    rows: List[dict] = []
    for column in columns:
        key = TIER_SEPARATOR.join(column["values"])
        label = " | ".join(column["display"])
        for entry in grouped.get(key, []):
            row = {
                "column": label,
                "metric": metric,
                "signal_channel": channel,
                "replicate": entry.get("replicate", ""),
                "image": entry.get("image", ""),
                "value": as_float(entry.get("value")),
                "replicate_assigned": bool(experiment_id(entry)),
                "timepoint": entry.get("timepoint", ""),
                "field_id": entry.get("field_id", ""),
                "track_id": entry.get("track_id", ""),
                "vesicle_id": entry.get("vesicle_id", ""),
            }
            for name, value, display in zip(tier_names, column["values"], column["display"]):
                row[name] = display or value
            rows.append(row)
    return rows


def write_experiment_outputs(values, config, metric, out_base, channel=""):
    """Auditable source values, experiment means, tests and the complete test family."""
    base = Path(out_base)
    base.parent.mkdir(parents=True, exist_ok=True)
    means, comparisons = distribution_experiment_analysis(values, config, metric, channel)
    written = []
    sources = distribution_values_long(values, config, metric, False, channel)
    for suffix, rows in (("source_values", sources), ("experiment_means", means), ("comparisons", comparisons)):
        path = base.with_name(base.name + f"_{suffix}.csv")
        if rows:
            write_csv(path, rows)
        else:
            # Always replace an earlier table, including when tests are disabled.
            headers = {"source_values": ["metric", "value", "replicate"],
                       "experiment_means": ["column", "replicate", "n_objects", "mean"],
                       "comparisons": ["comparison", "column_a", "column_b", "status", "p_raw", "p_adjusted"]}
            with path.open("w", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerow(headers[suffix])
        written.append(path)
    def clean(value):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        return value
    audit = dict(metric=metric, signal_channel=channel, configuration=config,
                 experiment_means=means, comparisons=comparisons,
                 independent_unit="assigned experiment/replicate ID",
                 ci95_adjustment="none; per-comparison intervals on the selected test scale",
                 display_does_not_change_tests=True,
                 unassigned_objects=sum(not experiment_id(e) for e in values),
                 eligible_object_observations=len(values))
    path = base.with_name(base.name + "_statistics.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(audit), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    written.append(path)
    return written


def _save_tiered_figure(draw, config: dict, out_base: Path,
                        formats: Sequence[str]) -> List[Path]:
    """Draw onto a fresh figure and write it in every requested format."""
    apply_chart_style()
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure()
    FigureCanvasAgg(fig)  # exporting must not create/resize a native preview window
    try:
        draw(fig)
        dpi = float((config.get("figure") or {}).get("dpi", 200))
        if any(str(fmt).lower().lstrip(".") in {"png","tif","tiff"} for fmt in formats):
            w,h = (math.ceil(n*dpi) for n in fig.get_size_inches())
            if max(w,h)>32768 or w*h>64_000_000:
                raise ValueError(f"Raster export would be {w:,} x {h:,} pixels at {dpi:g} DPI. "
                                 "Reduce Export DPI or figure size, or select only PDF/SVG.")
        written = []
        out_base = Path(out_base)
        out_base.parent.mkdir(parents=True, exist_ok=True)
        for suffix in formats:
            suffix = str(suffix).lower().lstrip(".")
            if suffix not in {"png", "pdf", "svg", "tif", "tiff", "eps"}:
                continue
            # with_suffix() would eat the "4_640" in "..._1.4_640"; the threshold
            # puts a dot in the stem, so append the extension instead.
            path = out_base.with_name(f"{out_base.name}.{suffix}")
            fig.savefig(path, dpi=dpi, facecolor=SURFACE)
            written.append(path)
        return written
    finally:
        fig.clear()


def plot_tiered_bars(records: Sequence[dict], config: dict, metric: str,
                     direction: str, threshold: float, out_base: Path,
                     formats: Sequence[str] = ("png",)) -> List[Path]:
    """Render the tiered bar figure and write it in every requested format."""
    return _save_tiered_figure(
        lambda fig: draw_tiered_bar_figure(
            fig, records, config, metric, direction, threshold),
        config, out_base, formats,
    )


def experiment_bar_analysis(values, config, reference_values=None):
    columns, grouped = _distribution_groups(values, config, False)
    kwargs = {}
    if reference_values is not None:
        ref_columns, ref_grouped = _distribution_groups(reference_values, config, False)
        kwargs = dict(reference_columns=ref_columns, reference_grouped=ref_grouped)
    return experiment_bars_backend.analyze(columns, grouped, config, TIER_SEPARATOR, **kwargs)


def plot_experiment_bars(values, config, metric, direction, threshold, out_base, formats=("png",), *, reference_values=None):
    written = _save_tiered_figure(
        lambda fig: draw_experiment_bar_figure(fig, values, config, metric, direction, threshold, reference_values=reference_values),
        config, out_base, formats)
    columns, grouped = _distribution_groups(values, config, False)
    analysis = experiment_bar_analysis(values, config, reference_values)
    summaries = analysis["means"]
    table = experiment_bars_backend.summarize(columns, summaries)
    if table:
        error = experiment_bars_backend.options(config)["error"]
        for row in table:
            row.update(metric=metric, error_type=error, error=row[error])
        path = Path(out_base).with_name(Path(out_base).name + "_summary.csv")
        write_csv(path, table)
        written.append(path)
    if analysis["normalization"]["enabled"]:
        written.extend(write_normalized_bar_outputs(analysis, config, metric, out_base))
    return written


def write_normalized_bar_outputs(analysis, config, metric, out_base):
    """Separate normalized source tables; shared SuperPlot outputs stay original."""
    base, written = Path(out_base), []
    channel = str((config.get("analysis") or {}).get("signal_channel") or "")
    datasets = (("experiment_means", analysis["means"], ["column", "replicate", "mean", "original_mean", "reference_mean"]),
                ("comparisons", analysis["comparisons"], ["comparison", "status", "p_raw", "p_adjusted"]),
                ("normalization", analysis["audit"], ["column", "replicate", "normalized_mean", "status", "reason"]))
    for suffix, records, fields in datasets:
        path = base.with_name(base.name + f"_{suffix}.csv")
        if records:
            write_csv(path, [dict(r, metric=metric, signal_channel=channel) for r in records])
        else:
            with path.open("w", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerow(fields + ["metric", "signal_channel"])
        written.append(path)
    def clean(value):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(item) for item in value]
        return value
    audit = dict(metric=metric, signal_channel=channel, configuration=config,
                 analysis_configuration=analysis["config"], normalization=analysis["normalization"],
                 independent_unit="assigned experiment/replicate ID",
                 normalization_policy=("within replicate; all other plotted hierarchy levels matched; "
                "time may differ only when Time-point is the reference level; positive finite reference required; "
                 "v8 plot selection may hide the reference; other selected hierarchy values define the reference cohort"),
                 tests_use="normalized experiment means; paired; selected test scale and correction",
                 ci95_adjustment="none; per-comparison intervals on the selected test scale",
                 experiment_means=analysis["means"], comparisons=analysis["comparisons"], normalization_audit=analysis["audit"])
    path = base.with_name(base.name + "_statistics.json")
    path.write_text(json.dumps(clean(audit), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    written.append(path)
    return written


def plot_tiered_distribution(values: Sequence[dict], config: dict, metric: str,
                             direction: str, threshold: float, out_base: Path,
                             formats: Sequence[str] = ("png",),
                             log_scale: bool = False) -> List[Path]:
    """Render the tiered distribution figure on the bar chart's own columns."""
    return _save_tiered_figure(
        lambda fig: draw_tiered_distribution_figure(
            fig, values, config, metric, direction, threshold, log_scale),
        config, out_base, formats,
    )


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default="Vesicle_CSVs")
    p.add_argument("--metric", default="membrane_enrichment_ratio")
    p.add_argument("--threshold", type=float, default=1.4)
    p.add_argument("--metric-type", choices=["above", "below"], default="above")
    p.add_argument("--signal-channel", default="")
    p.add_argument("--out-csv")
    p.add_argument("--out-plot")
    p.add_argument("--exclude-images", nargs="*", default=[],
                   help="Image stems to exclude; matched exactly, not by prefix")
    p.add_argument("--require-qc-pass", dest="require_qc", action="store_true", default=True)
    p.add_argument("--no-require-qc-pass", dest="require_qc", action="store_false",
                   help="Include vesicles that failed quality control (not recommended)")
    p.add_argument("--allow-qc-flags", nargs="*", default=[],
                   help="QC flags to tolerate, e.g. touches_image_edge")
    p.add_argument("--control-condition", help="Derive the threshold from this condition instead of using --threshold")
    p.add_argument("--control-percentile", type=float, default=95.0)
    p.add_argument("--condition-order", nargs="*", default=[],
                   help="Order of conditions along the x axis. Names not listed follow alphabetically")
    p.add_argument("--datapoint-order", nargs="*", default=[],
                   help="Order of the datapoint series, which is also the legend order")
    p.add_argument("--bar-layout", choices=["auto", "grouped", "flat"], default="auto",
                   help="'grouped' nests datapoints inside conditions; 'flat' gives every "
                        "combination with data its own slot; 'auto' picks by how full the grid is")
    p.add_argument("--plot-distribution", action="store_true", default=True,
                   help="Write the violin/box/points distribution figure (default on)")
    p.add_argument("--no-plot-distribution", dest="plot_distribution", action="store_false")
    p.add_argument("--plot-experiment-bars", action="store_true",
                   help="Write condition-coloured bars of experiment means (requires --plot-config)")
    p.add_argument("--no-plot-experiment-bars", dest="plot_experiment_bars", action="store_false")
    p.add_argument("--plot-ecdf", action="store_true",
                   help="Also write the cumulative-distribution figure")
    p.add_argument("--distribution-log-scale", action="store_true",
                   help="Log y axis on the distribution figure, for ratio metrics with a long tail")
    p.add_argument("--distribution-stats", action="store_true", default=True,
                   help="Write per-column descriptive statistics for the distribution "
                        "figure (default on; needs a v3 --plot-config)")
    p.add_argument("--no-distribution-stats", dest="distribution_stats",
                   action="store_false")
    p.add_argument("--distribution-values", action="store_true",
                   help="Also write one row per plotted vesicle, for re-plotting elsewhere")
    p.add_argument("--distribution-y-min", type=float, default=None,
                   help="Fix the bottom of the distribution y axis (blank = automatic). "
                        "Only applies to a v3 --plot-config figure")
    p.add_argument("--distribution-y-max", type=float, default=None,
                   help="Fix the top of the distribution y axis (blank = automatic). "
                        "Only applies to a v3 --plot-config figure")
    p.add_argument("--formats", default="png",
                   help="Comma-separated image formats for a v3 --plot-config figure, "
                        "e.g. png,pdf,svg")
    p.add_argument("--plot-config",
                   help="step6_plot_hierarchy.json: which hierarchy level is the x axis, "
                        "plus per-level display names, order, legend labels and colours")
    args = p.parse_args(argv)

    if not math.isfinite(args.threshold):
        p.error("--threshold must be a finite number")

    directory = Path(args.dir)
    rows, fieldnames = read_measurement_rows(directory)

    condition_order = list(args.condition_order)
    threshold_rows = rows  # original condition names, before figure tiers/aliases replace them
    datapoint_order = list(args.datapoint_order)
    tiered_config = None
    reference_rows = None
    reference_values = None
    if args.plot_config:
        try:
            config = load_plot_config(Path(args.plot_config))
        except (OSError, ValueError) as exc:
            p.error(f"could not read --plot-config: {exc}")
        supplied = {arg.split("=", 1)[0] for arg in (sys.argv[1:] if argv is None else argv)}
        analysis = config.get("analysis") or {}
        try:
            from vesicle_data_selection import split_rows
            rows, reference_rows, threshold_rows = split_rows(rows, config)
        except ValueError as exc:
            p.error(str(exc))
        for key, attr, flags in (
            ("metric", "metric", ["--metric"]), ("threshold", "threshold", ["--threshold"]),
            ("direction", "metric_type", ["--metric-type"]),
            ("signal_channel", "signal_channel", ["--signal-channel"]),
            ("require_qc", "require_qc", ["--require-qc-pass", "--no-require-qc-pass"]),
            ("allow_qc_flags", "allow_qc_flags", ["--allow-qc-flags"]),
            ("exclude_images", "exclude_images", ["--exclude-images"]),
        ):
            if key in analysis and not supplied.intersection(flags):
                setattr(args, attr, analysis[key])
        if analysis.get("use_control_threshold") and "--threshold" not in supplied:
            if "--control-condition" not in supplied:
                args.control_condition = analysis.get("control_condition") or ""
                if not args.control_condition.strip():
                    p.error("The saved negative-control condition is missing")
            if "--control-percentile" not in supplied:
                args.control_percentile = analysis.get("control_percentile", 95.0)
        if args.control_condition:
            rows = [dict(r) for r in rows]
        export = config.get("export") or {}
        if "formats" in export and "--formats" not in supplied:
            args.formats = ",".join(export["formats"])
        if "distribution" in export and not supplied.intersection({"--plot-distribution", "--no-plot-distribution"}):
            args.plot_distribution = bool(export["distribution"])
        if "experiment_bars" in export and not supplied.intersection({"--plot-experiment-bars", "--no-plot-experiment-bars"}):
            args.plot_experiment_bars = bool(export["experiment_bars"])
        if "ecdf" in export and "--plot-ecdf" not in supplied:
            args.plot_ecdf = bool(export["ecdf"])
        if not args.control_condition and (not isinstance(args.threshold,(int,float)) or not math.isfinite(args.threshold)):
            p.error("The saved threshold must be finite")
        if tier_levels(config):
            # v3 config: one bar per combination, labelled by the table beneath
            # the axis. Regroups the rows and takes over the figure entirely.
            tiered_config = config
            colours = apply_tier_config(rows, config)
            apply_tier_config(reference_rows, config)
            SERIES_COLOUR_OVERRIDES.update(colours)
            # An explicit y range on the command line overrides the saved one.
            block = dict(config.get("distribution") or {})
            if args.distribution_y_min is not None:
                block["y_min"] = args.distribution_y_min
            if args.distribution_y_max is not None:
                block["y_max"] = args.distribution_y_max
            if args.distribution_log_scale:
                block["log_scale"] = True
            if block:
                config["distribution"] = block
            print("Figure hierarchy: x-axis label rows = "
                  + " / ".join(tier["name"] for tier in tier_levels(config)))
            config_x, config_series = [], []
        else:
            config_x, config_series, colours = apply_plot_config(rows, config)
            SERIES_COLOUR_OVERRIDES.update(colours)
            # Title the legend with the levels that vary across the series.
            level_names = config.get("level_names") or {}
            varying = [
                level for level in PLOT_LEVELS
                if level != config["x_axis_level"]
                and len({str(e.get("values", {}).get(level, "") or "")
                         for e in config.get("legend_entries", [])}) > 1
            ]
            if varying:
                SERIES_TITLE[0] = " / ".join(
                    str(level_names.get(level, level)) for level in varying
                )
            print(
                f"Figure hierarchy: x axis = {config['x_axis_level']}, "
                f"{len(config_x)} categories, {len(config_series)} series"
            )
        # An order given explicitly on the command line still wins.
        condition_order = condition_order or config_x
        datapoint_order = datapoint_order or config_series

    if args.metric not in (fieldnames or []):
        p.error(
            f"metric column {args.metric!r} is not present in the measurement CSVs. "
            f"Available numeric columns include: "
            + ", ".join(sorted(f for f in (fieldnames or []) if "intensity" in f or "ratio" in f or "circular" in f)[:12])
        )

    channels = {str(r.get("signal_channel", "")).strip() for r in rows}
    channels.discard("")
    if len(channels) > 1 and not args.signal_channel:
        p.error(
            "This folder contains more than one signal channel "
            f"({', '.join(sorted(channels))}). Pass --signal-channel; pooling them would count "
            "each vesicle once per channel."
        )

    if args.plot_experiment_bars and tiered_config is None:
        p.error("--plot-experiment-bars requires a --plot-config with hierarchy tiers")
    threshold = args.threshold
    if args.control_condition:
        threshold = derive_control_threshold(
            threshold_rows, args.metric, args.control_condition, args.control_percentile,
            args.metric_type, args.require_qc, args.allow_qc_flags, args.signal_channel, args.exclude_images,
        )

    records, per_image = summarise(
        rows, args.metric, threshold, args.metric_type, args.require_qc,
        args.allow_qc_flags, args.exclude_images, args.signal_channel,
    )
    if not records:
        p.error(f"No usable measurement rows for metric {args.metric!r} after filtering")

    suffix = f"_{args.signal_channel}" if args.signal_channel else ""
    stem = f"analysis_summary_{args.metric}_{args.metric_type}_{threshold:g}{suffix}"
    out_csv = Path(args.out_csv) if args.out_csv else directory / f"{stem}.csv"
    out_plot = Path(args.out_plot) if args.out_plot else directory / f"{stem}.png"

    write_csv(out_csv, records)
    write_csv(out_csv.with_name(out_csv.stem + "_per_image.csv"), per_image)
    if tiered_config is not None:
        formats = [suffix for suffix in str(args.formats).split(",") if suffix.strip()]
        base = out_plot.with_name(out_plot.name[: -len(out_plot.suffix)]) \
            if out_plot.suffix else out_plot
        written = (plot_tiered_bars(records, tiered_config, args.metric, args.metric_type,
                                   threshold, base, formats)
                   if tiered_config.get("save_bar_figure", True) else [])
        for path in written:
            print("Wrote", path)
    else:
        plot_summary(records, args.metric, args.metric_type, threshold, out_plot,
                     condition_order, datapoint_order, args.bar_layout)

    values = collect_values(rows, args.metric, args.require_qc, args.allow_qc_flags,
                            args.exclude_images, args.signal_channel)
    if reference_rows is not None:
        reference_values = collect_values(reference_rows, args.metric, args.require_qc, args.allow_qc_flags,
                                          args.exclude_images, args.signal_channel)
    if tiered_config is not None and args.distribution_stats:
        # Only meaningful with a v3 --plot-config: without one there are no
        # label-table columns to describe.
        log_scale = bool((tiered_config.get("distribution") or {}).get(
            "log_scale", args.distribution_log_scale))
        table = distribution_statistics(
            values, tiered_config, args.metric, log_scale, args.signal_channel)
        if table:
            write_csv(out_csv.with_name(out_csv.stem + "_distribution_stats.csv"), table)
        if args.distribution_values:
            long_rows = distribution_values_long(
                values, tiered_config, args.metric, log_scale, args.signal_channel)
            if long_rows:
                write_csv(out_csv.with_name(out_csv.stem + "_distribution_values.csv"),
                          long_rows)
    if tiered_config is not None and (args.plot_distribution or args.plot_experiment_bars or args.distribution_stats
                                     or statistics_options(tiered_config)["enabled"]):
        tiered_config["analysis"] = dict(tiered_config.get("analysis") or {}, metric=args.metric, signal_channel=args.signal_channel,
                                         require_qc=args.require_qc, allow_qc_flags=args.allow_qc_flags,
                                         exclude_images=args.exclude_images, threshold=threshold, direction=args.metric_type)
        write_experiment_outputs(values, tiered_config, args.metric,
                                 out_csv.with_suffix(""), args.signal_channel)
    if args.plot_experiment_bars and tiered_config is not None:
        for path in plot_experiment_bars(values, tiered_config, args.metric, args.metric_type,
                threshold, base.with_name(base.name + "_experiment_bars"), formats, reference_values=reference_values):
            print("Wrote", path)
    if args.plot_distribution and tiered_config is not None:
        for path in plot_tiered_distribution(values, tiered_config, args.metric,
                args.metric_type, threshold, base.with_name(base.name + "_distribution"),
                formats, args.distribution_log_scale):
            print("Wrote", path)
    elif args.plot_distribution:
        plot_metric_distribution(
            values, args.metric, threshold, args.metric_type,
            out_plot.with_name(out_plot.stem + "_distribution.png"),
            condition_order, datapoint_order, args.distribution_log_scale)
    if args.plot_ecdf:
        plot_ecdf(values, args.metric, threshold,
                  out_plot.with_name(out_plot.stem + "_ecdf.png"),
                  condition_order, datapoint_order, args.distribution_log_scale)

    total_qc = sum(r["n_excluded_by_qc"] for r in records)
    total_censored = sum(r["n_censored"] for r in records)
    total_analysed = sum(r["n_analysed"] for r in records)
    print(f"\nAnalysed {total_analysed} vesicles; excluded {total_qc} on QC and "
          f"{total_censored} as censored across {len(records)} groups.")

    # Attribute the exclusions. Without this a large QC count is impossible to
    # act on: edge contact is expected and harmless to drop, while a wave of
    # low_circularity usually means the segmentation or the threshold is wrong.
    tally: Dict[str, int] = defaultdict(int)
    for record in records:
        for entry in record["qc_flag_counts"].split(";"):
            if "=" in entry:
                flag, count = entry.rsplit("=", 1)
                tally[flag] += int(count)
    if tally:
        seen_total = sum(r["n_rows_in_group"] for r in records)
        print("\nQC flags raised (a vesicle may carry more than one):")
        for flag, count in sorted(tally.items(), key=lambda kv: (-kv[1], kv[0])):
            share = 100.0 * count / seen_total if seen_total else float("nan")
            print(f"  {flag:32s} {count:6d}  ({share:5.1f}% of all vesicles)")
        print("  Tolerate a flag with --allow-qc-flags <name>, or relax its threshold in Step 4.")
    if max(r["n_replicates"] for r in records) < 2:
        print("NOTE: fewer than two independent replicates per group were identified, so error bars "
              "are Wilson intervals on pooled vesicles. Those describe measurement precision within "
              "one preparation, not biological reproducibility.")

    provenance = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "settings": vars(args), "resolved_threshold": threshold,
        "n_groups": len(records), "n_analysed": total_analysed,
    }
    with out_csv.with_suffix(".provenance.json").open("w", encoding="utf-8") as handle:
        json.dump(provenance, handle, indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
