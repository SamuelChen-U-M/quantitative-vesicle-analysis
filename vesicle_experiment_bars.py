"""Condition-coloured bars of equally weighted independent experiment means.

Colours are keyed by original hierarchy level and label, never display aliases.
Normalization operates on experiment means after observation selection.
"""
import copy
import json
import math
import re
from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgba

from experiment_metadata import GROUPING_LEVEL_KEYS, natural_key

PALETTE = ("#8C929A", "#4C9C95", "#8A83B0", "#C69960", "#698DAB", "#B77D75", "#859759", "#AD94A1")
DEFAULTS = dict(color_level="", colors={}, error="sd", fill_alpha=.28,
                normalization=dict(enabled=False, level="", reference=""))

DISPLAY_DEFAULTS = dict(title="", x_label="", y_label="", y_min=None, y_max=None,
                        log_scale=False, tick_step=None, width=0., replicate_mean_size=36.,
                        mean_spread=.24, line_width=.8, show_replicate_legend=True,
                        show_counts=True, show_threshold=False, show_errors=True,
                        show_means=True)


def display_options(config):
    """Older files shared some SuperPlot styles but never its limits or log scale."""
    display = dict(DISPLAY_DEFAULTS)
    if config.get("plot_config_version", 0) < 7:
        old = config.get("distribution") or {}
        for key in ("replicate_mean_size", "mean_spread", "line_width",
                    "show_replicate_legend", "show_counts", "show_threshold"):
            if key in old:
                display[key] = old[key]
        display["y_label"] = config.get("distribution_y_label") or ""
    block = config.get("experiment_bars") or {}
    display.update({k: block[k] for k in display if k in block})
    for key, label in (("y_min", "Y minimum"), ("y_max", "Y maximum"), ("tick_step", "tick interval")):
        value = display[key]
        if value in (None, ""):
            display[key] = None
            continue
        try:
            display[key] = float(value)
            if not math.isfinite(display[key]):
                raise ValueError
        except (ValueError, TypeError):
            raise ValueError(f"Mean bars: enter a finite {label} or leave it blank.") from None
    low, high, step = (display[k] for k in ("y_min", "y_max", "tick_step"))
    if low is not None and high is not None and low >= high:
        raise ValueError("Mean bars: Y maximum must be greater than Y minimum.")
    if display["log_scale"] and any(v is not None and v <= 0 for v in (low, high)):
        raise ValueError("Mean bars: log-axis limits must be positive.")
    if step is not None and step <= 0:
        raise ValueError("Mean bars: tick interval must be positive.")
    return display


def validate_colours(colours):
    if not isinstance(colours, dict):
        raise ValueError("Palette colours must be a mapping of hierarchy levels to labels.")
    result = {}
    for level, mapping in colours.items():
        if level not in GROUPING_LEVEL_KEYS or not isinstance(mapping, dict):
            raise ValueError(f"Invalid palette hierarchy level: {level}")
        result[level] = {}
        for label, colour in mapping.items():
            if not isinstance(label, str) or not isinstance(colour, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", colour):
                raise ValueError("Each palette label needs a six-digit hex colour, e.g. #4C9C95.")
            result[level][label] = colour.upper()
    return result


# The replicate is always the matching unit, even when it is also a plotted row.
REFERENCE_LEVELS = tuple(level for level in GROUPING_LEVEL_KEYS if level != "replicate")


def options(config):
    result = copy.deepcopy(DEFAULTS)
    block = config.get("experiment_bars") or {}
    if not isinstance(block, dict):
        raise ValueError("Invalid experiment-bar configuration.")
    result.update({k: v for k, v in block.items() if k in DEFAULTS})
    result["colors"] = validate_colours(result["colors"])
    levels = [t["level"] for t in config.get("tiers", [])]
    if not result["color_level"]:
        result["color_level"] = "condition" if "condition" in levels else (levels[0] if levels else "")
    if result["color_level"] not in levels:
        raise ValueError("The bar colour level must be an x-axis hierarchy row. Select it in 'Color bars by'.")
    if result["error"] not in ("sd", "sem"):
        raise ValueError("Experiment bar errors must be SD or SEM.")
    result["fill_alpha"] = float(result["fill_alpha"])
    if not math.isfinite(result["fill_alpha"]) or not 0 <= result["fill_alpha"] <= 1:
        raise ValueError("Bar fill opacity must be between 0 and 1.")
    norm = result["normalization"]
    if not isinstance(norm, dict):
        raise ValueError("Invalid bar normalization configuration.")
    result["normalization"] = dict(enabled=bool(norm.get("enabled", False)),
                                   level=str(norm.get("level") or ""),
                                   reference="" if norm.get("reference") is None else str(norm["reference"]))
    if result["normalization"]["enabled"]:
        level = result["normalization"]["level"]
        if level not in REFERENCE_LEVELS:
            raise ValueError("Choose a hierarchy level other than Replicate as the normalization reference.")
        if level not in levels:
            raise ValueError("Add the selected reference level to the plot hierarchy so its values are not pooled.")
        if not result["normalization"]["reference"].strip():
            raise ValueError("Choose a reference value for within-replicate normalization.")
    return result


def analyze(columns, grouped, config, separator, *, reference_columns=None, reference_grouped=None):
    """Return bars' own summaries/tests; never mutate the SuperPlot inputs.

    Replicate IDs are the matched independent units. Every other plotted level
    must match exactly. No borrowing references or substituting pseudocounts.
    """
    from vesicle_comparisons import experiment_summaries, compare_experiments
    norm = options(config)["normalization"]
    analysis_config = copy.deepcopy(config)
    if not norm["enabled"]:
        means, comparisons = compare_experiments(columns, grouped, config, separator)
        return dict(means=means, comparisons=comparisons, audit=[], config=analysis_config, normalization=norm)
    levels = [tier["level"] for tier in config["tiers"]]
    index = levels.index(norm["level"])
    if reference_columns is None:
        reference_columns, reference_grouped = columns, grouped
    if norm["reference"] not in {str(c["values"][index]) for c in reference_columns}:
        raise ValueError("Normalization reference is absent from the eligible reference data: " +
                         repr(norm["reference"]) + ". Select a reference with eligible measurements.")
    original, _ = experiment_summaries(columns, grouped, separator)
    _, indexed = experiment_summaries(reference_columns, reference_grouped, separator)
    normalized, audit = [], []
    displayed_columns = {tuple(c["values"]) for c in columns}
    for row in original:
        key = list(json.loads(row["column_key"]))
        key[index] = norm["reference"]
        reference = indexed.get(tuple(key), {}).get(row["replicate"])
        denominator = reference["mean"] if reference else float("nan")
        reason = ""
        if reference is None:
            reason = "Missing reference for this replicate and hierarchy group"
        elif row["multiple_timepoints"] or reference["multiple_timepoints"]:
            reason = "Multiple time points pooled; add time to the hierarchy"
        elif norm["level"] != "timepoint" and row["timepoints"] != reference["timepoints"]:
            reason = "Reference time point differs; add time to the hierarchy"
        elif not math.isfinite(denominator) or denominator <= 0:
            reason = "Reference mean must be finite and greater than zero"
        value = row["mean"] / denominator if not reason else float("nan")
        if not reason and not math.isfinite(value):
            reason = "Normalized mean is not finite"
        record = dict(row, original_mean=row["mean"], reference_mean=denominator,
                      reference_column_key=json.dumps(key, ensure_ascii=False),
                      normalization_level=norm["level"], normalization_reference=norm["reference"],
                      reference_n_objects=reference["n_objects"] if reference else 0,
                      reference_n_images=reference["n_images"] if reference else 0,
                      reference_hidden=tuple(key) not in displayed_columns,
                      normalized_mean=value, status="excluded" if reason else "used", reason=reason)
        audit.append(record)
        if not reason:
            # sd_objects is retained in original units and explicitly named.
            normalized.append(dict(row, mean=value, original_mean=row["mean"], reference_mean=denominator,
                                   reference_column_key=record["reference_column_key"],
                                   original_sd_objects=row["sd_objects"], sd_objects=float("nan")))
    analysis_config.setdefault("statistics", {})["method"] = "paired"
    means, comparisons = compare_experiments(columns, grouped, analysis_config, separator, summary_rows=normalized)
    return dict(means=means, comparisons=comparisons, audit=audit, config=analysis_config, normalization=norm)


def assign_colours(saved, level, labels):
    """Keep previous assignments, including labels absent from this dataset."""
    result = validate_colours(saved)
    mapping = result.setdefault(level, {})
    for label in sorted(set(map(str, labels)), key=natural_key):
        if label in mapping:
            continue
        preferred = {"control": PALETTE[0], "caps": PALETTE[1]}.get(label.casefold())
        available = [c for c in PALETTE if c not in mapping.values()]
        mapping[label] = preferred or (available[0] if available else PALETTE[len(mapping) % len(PALETTE)])
    return result


def save_palette(path, name, colours, preferred_level):
    if preferred_level not in GROUPING_LEVEL_KEYS:
        raise ValueError("Select a hierarchy level before saving a palette.")
    payload = dict(kind="vesicle-condition-palette", version=1, name=str(name).strip() or "Condition colours",
                   color_level=preferred_level, colors=validate_colours(colours))
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_palette(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if (not isinstance(payload, dict) or payload.get("kind") != "vesicle-condition-palette"
            or payload.get("version") != 1 or not isinstance(payload.get("name"), str)
            or payload.get("color_level") not in GROUPING_LEVEL_KEYS):
        raise ValueError("This file is not a supported condition-colour palette.")
    return dict(payload, colors=validate_colours(payload.get("colors")))


def summarize(columns, summaries):
    """One bar per column; different object counts never weight experiment means."""
    result = []
    for column in columns:
        rows = [r for r in summaries if tuple(json.loads(r["column_key"])) == tuple(column["values"])]
        values = np.asarray([r["mean"] for r in rows], dtype=float)
        n = len(values)
        sd = float(values.std(ddof=1)) if n > 1 else float("nan")
        result.append(dict(column=" | ".join(column["display"]), column_key=json.dumps(column["values"]),
                           n_experiments=n, n_objects=sum(r["n_objects"] for r in rows),
                           mean=float(values.mean()) if n else float("nan"), sd=sd,
                           sem=sd / math.sqrt(n) if n else float("nan")))
    return result


def draw(ax, columns, summaries, styles, shared, config, width=.64):
    resolved = options(config)
    index = [t["level"] for t in config["tiers"]].index(resolved["color_level"])
    colours = assign_colours(resolved["colors"], resolved["color_level"], [c["values"][index] for c in columns])
    palette = colours[resolved["color_level"]]
    statistics = summarize(columns, summaries)
    identities = [key for key in styles if key]
    spread = min(width * .8, max(0., float(shared["mean_spread"])))
    offsets = dict(zip(identities, np.linspace(-spread / 2, spread / 2, len(identities)) if len(identities) > 1 else [0.]))
    bars, means, notes, errors = [], [], [], []
    for number, (column, stat) in enumerate(zip(columns, statistics)):
        x = column["x"]
        if not stat["n_experiments"]:
            reason = "no usable normalized means" if resolved["normalization"]["enabled"] else "no experiment ID"
            notes.append(f"{stat['column']}: {reason}; no bar or experiment mean.")
            ax.annotate(reason, (x, 0), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=7, rotation=90, color="#666666")
            continue
        colour = palette[column["values"][index]]
        bar = ax.bar(x, stat["mean"], width=width, facecolor=to_rgba(colour, resolved["fill_alpha"]),
                     edgecolor=colour, linewidth=.85, zorder=1)[0]
        bar.set_gid(f"experiment-bar-{number}")
        bars.append(bar)
        if stat["n_experiments"] > 1 and shared["show_errors"]:
            errors.append(ax.errorbar(x, stat["mean"], yerr=stat[resolved["error"]], fmt="none", ecolor="#333333",
                        elinewidth=1., capsize=4, capthick=1., zorder=3))
        for row in summaries:
            if not shared["show_means"] or tuple(json.loads(row["column_key"])) != tuple(column["values"]):
                continue
            colour, marker = styles[row["replicate"]]
            artist = ax.scatter(x + offsets[row["replicate"]], row["mean"], marker=marker,
                                s=shared["replicate_mean_size"], facecolor=colour, edgecolor="#202020",
                                linewidths=shared["line_width"], zorder=5)
            artist.set_gid(f"experiment-bar-mean-{number}-{row['replicate']}")
            means.append(artist)
    return dict(bars=bars, means=means, errors=errors, bar_statistics=statistics, bar_palette=palette,
                bar_options=dict(resolved, colors=colours), notes=notes)


def bound_log_artists(ax, result):
    """Trim drawing geometry to the final log viewport, not merely its clip path.

    A zero-based Rectangle transforms to a huge negative log coordinate. SVG/PDF
    clipping conceals it visually but Illustrator still edits the entire path.
    Run only after autoscaling and manual limits have resolved, so measured means,
    error magnitudes, axis limits and statistical calculations remain unchanged.
    Exported bars begin at the visible lower bound, which is not a new baseline
    for the data. Error caps outside the viewport are omitted, not relocated.
    """
    low, high = ax.get_ylim()
    for bar in result['bars']:
        top = bar.get_y() + bar.get_height()
        if not math.isfinite(top) or top <= low:
            bar.set_visible(False)
            continue
        bar.set_y(low)
        bar.set_height(min(top, high) - low)
    for error in result['errors']:
        _, caps, collections = error.lines
        for cap in caps:
            values = np.asarray(cap.get_ydata(), dtype=float)
            cap.set_ydata(np.where((values >= low) & (values <= high), values, np.nan))
        for collection in collections:
            clipped = []
            for segment in collection.get_segments():
                segment = np.asarray(segment, dtype=float).copy()
                if (not len(segment) or not np.isfinite(segment).all() or
                        segment[:, 1].max() < low or segment[:, 1].min() > high):
                    continue
                segment[:, 1] = np.clip(segment[:, 1], low, high)
                clipped.append(segment)
            collection.set_segments(clipped)
    for mean in result['means']:
        offsets = mean.get_offsets()
        mean.set_offsets(np.ma.masked_where(
            np.broadcast_to(((offsets[:, 1] < low) | (offsets[:, 1] > high))[:, None], offsets.shape), offsets))
