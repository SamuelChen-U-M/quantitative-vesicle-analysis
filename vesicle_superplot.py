"""Vector SuperPlot artists: pooled density, intermingled objects, experiment means."""
import json
import math
import textwrap

import numpy as np
from scipy.stats import gaussian_kde
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.colors import to_rgba, is_color_like

from experiment_metadata import natural_key
from vesicle_comparisons import experiment_id

COLOURS = ("#0072B2", "#D99000", "#555555", "#B33A3A")
MARKERS = ("o", "^", "s", "D")


def experiment_styles(values, config):
    labels = sorted({experiment_id(e) for e in values} - {""}, key=natural_key)
    order = list(dict.fromkeys(list(config.get("experiment_order") or []) + labels))
    styles = {}
    for index, label in enumerate(order):
        saved = (config.get("experiment_styles") or {}).get(label, {})
        colour = saved.get("colour", COLOURS[index % 4])
        # Extra experiments retain individual labels and get additional shapes.
        marker = saved.get("marker", ("o", "^", "s", "D", "v", "P", "X", "<", ">")[index % 9])
        if not is_color_like(colour):
            raise ValueError(f"Invalid experiment colour for {label}")
        MarkerStyle(marker)
        styles[label] = (colour, marker)
    if any(not experiment_id(e) for e in values):
        styles[""] = ("#999999", "x")
    return styles


def legend_items(styles, present):
    return [(Line2D([], [], linestyle="none", marker=m, markerfacecolor=c,
                    markeredgecolor="#202020", markersize=6), label or "Unassigned (no mean)")
            for label, (c, m) in styles.items() if label in present]


def plan_brackets(columns, results, options):
    if not options["show_annotations"]:
        return [], 0
    positions = {tuple(c["values"]): c["x"] for c in columns}
    planned = []
    for result in results:
        a, b = tuple(json.loads(result["key_a"])), tuple(json.loads(result["key_b"]))
        if not result["show"] or a not in positions or b not in positions:
            continue
        left, right = sorted((positions[a], positions[b]))
        planned.append(dict(left=left, right=right, result=result))
    levels = []
    for bracket in sorted(planned, key=lambda b: (b["right"] - b["left"], b["left"])):
        for level, occupied in enumerate(levels):
            if all(bracket["right"] < l or bracket["left"] > r for l, r in occupied):
                break
        else:
            level = len(levels)
            levels.append([])
        levels[level].append((bracket["left"], bracket["right"]))
        bracket["level"] = level
    return planned, len(levels)


def draw_distribution(ax, columns, grouped, summaries, styles, options, separator, slot):
    """Render all numerical summaries from full data, independent of display caps."""
    means_by_column = {}
    for row in summaries:
        means_by_column.setdefault(tuple(json.loads(row["column_key"])), []).append(row)
    identities = [key for key in styles if key]
    spread = max(0., min(.8, float(options["mean_spread"])))
    offsets = dict(zip(identities, np.linspace(-spread / 2, spread / 2, len(identities))
                       if len(identities) > 1 else [0.]))
    rng = np.random.default_rng(0)
    objects, means, counts, notes = [], [], [], []
    line_width = max(.2, float(options["line_width"]))
    for index, column in enumerate(columns):
        entries = grouped.get(separator.join(column["values"]), [])
        full = sorted(entries, key=lambda e: (float(e["value"]), experiment_id(e), str(e.get("image", ""))))
        visible = [e for e in full if not options["log_scale"] or float(e["value"]) > 0]
        data = np.asarray([float(e["value"]) for e in visible])
        x = column["x"]
        if not len(data):
            counts.append((len(means_by_column.get(tuple(column["values"]), [])), len(full), 0))
            continue
        density = np.ones(len(data))
        if len(data) >= 5 and np.ptp(data) > 0:
            try:
                kde = gaussian_kde(data, bw_method=.28)
                grid = np.linspace(data.min(), data.max(), 256)
                heights = kde(grid)
                density = np.interp(data, grid, heights) / max(heights.max(), 1e-30)
                if options["show_violin"]:
                    ax.plot(x - heights / heights.max() * slot / 2, grid,
                            color="#999FA8", alpha=float(options["violin_alpha"]), lw=line_width * .5, zorder=1)
                    ax.plot(x + heights / heights.max() * slot / 2, grid,
                            color="#999FA8", alpha=float(options["violin_alpha"]), lw=line_width * .5, zorder=1)
            except np.linalg.LinAlgError:
                notes.append("A constant/numerically singular distribution has no density outline.")
        max_points = max(0, int(options["max_points"] or 0))
        sample = np.arange(len(data))
        if max_points and len(sample) > max_points:
            sample = np.sort(rng.choice(sample, max_points, replace=False))
        jitter = rng.uniform(-1, 1, len(sample)) * slot / 2 * float(options["point_jitter"]) * density[sample]
        order = rng.permutation(len(sample))
        selected = sample[order]
        if options["show_points"]:
            colors, paths = [], []
            for i in selected:
                colour, marker = styles[experiment_id(visible[i])]
                colors.append(to_rgba(colour, float(options["point_alpha"])))
                style = MarkerStyle(marker)
                paths.append(style.get_path().transformed(style.get_transform()))
            artist = ax.scatter(x + jitter[order], data[selected], s=float(options["point_size"]),
                                facecolors=colors, edgecolors=colors, linewidths=.35, zorder=2)
            artist.set_paths(paths)
            artist.set_gid(f"superplot-objects-{index}")
            objects.append(artist)
        experiment_rows = means_by_column.get(tuple(column["values"]), [])
        mean_values = np.array([r["mean"] for r in experiment_rows])
        counts.append((len(mean_values), len(full), len(sample) if options["show_points"] else 0))
        if options["show_summary"] and len(mean_values):
            mean = float(mean_values.mean())
            if not options["log_scale"] or mean > 0:
                ax.hlines(mean, x - slot * .30, x + slot * .30, color="#222222", lw=line_width * 1.8, zorder=3)
                if len(mean_values) > 1:
                    sem = float(mean_values.std(ddof=1) / math.sqrt(len(mean_values)))
                    low, high = mean - sem, mean + sem
                    if not options["log_scale"] or low > 0:
                        ax.vlines(x, low, high, color="#222222", lw=line_width, zorder=3)
                        ax.hlines([low, high], x - slot * .17, x + slot * .17,
                                  color="#222222", lw=line_width, zorder=3)
                    else:
                        notes.append("A mean ± SEM interval crosses zero and cannot be shown on the log axis.")
        if options["show_replicate_means"]:
            for row in experiment_rows:
                if options["log_scale"] and row["mean"] <= 0:
                    notes.append("A non-positive experiment mean is not visible on the log axis.")
                    continue
                colour, marker = styles[row["replicate"]]
                artist = ax.scatter([x + offsets[row["replicate"]]], [row["mean"]],
                                    marker=marker, s=float(options["replicate_mean_size"]),
                                    facecolor=colour, edgecolor="#202020", linewidths=line_width, zorder=5)
                artist.set_gid(f"superplot-mean-{index}-{row['replicate']}")
                means.append(artist)
        if options["show_box"]:
            ax.boxplot([data], positions=[x], widths=slot * float(options["box_width"]),
                       showfliers=False, manage_ticks=False, zorder=3)
    if not any(count[1] for count in counts) or (options["log_scale"] and not any(
            float(e["value"]) > 0 for entries in grouped.values() for e in entries)):
        raise ValueError("No values are plottable on this axis; a log axis needs positive values")
    if options["show_points"] and any(c[2] < c[1] for c in counts):
        notes.append("Some object points are hidden by the log axis or display cap; summaries/tests use all eligible values.")
    if any(c[0] == 0 for c in counts):
        notes.append("Unassigned objects have no experiment mean; assign replicate IDs to use them in comparisons.")
    return dict(object_artists=objects, mean_artists=means, counts=counts, notes=list(dict.fromkeys(notes)))


def draw_brackets(ax, brackets, options, axes_height, lane_inches, fontsize):
    for bracket in brackets:
        result = bracket["result"]
        p = result["p_adjusted"]
        if options["annotation"] == "stars":
            label = result["stars"]
        elif math.isfinite(p):
            label = ("P (Holm)" if options["correction"] == "holm" else "P") + (
                " < 0.0001" if p < .0001 else f" = {p:.4f}")
        else:
            label = "not tested"
        left, right = bracket["left"], bracket["right"]
        y = 1 + (.05 + bracket["level"] * lane_inches) / axes_height
        h = .06 / axes_height
        ax.plot([left, left, right, right], [y, y + h, y + h, y],
                transform=ax.get_xaxis_transform(), clip_on=False, color="#222222", lw=.8,
                gid=f"comparison-bracket-{result['comparison']}")
        ax.text((left + right) / 2, y + h + .035 / axes_height, label,
                transform=ax.get_xaxis_transform(), clip_on=False, ha="center", va="bottom",
                fontsize=fontsize * (1.2 if options["annotation"] == "stars" else 1.),
                gid=f"comparison-label-{result['comparison']}")
