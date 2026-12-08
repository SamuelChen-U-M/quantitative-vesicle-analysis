"""Experiment-level summaries and explicit, reproducible comparison families."""
from collections import defaultdict
import json
import math
import warnings

import numpy as np
from scipy import stats

from experiment_metadata import natural_key

STATISTICS_DEFAULTS = dict(enabled=False, method="paired", correction="holm",
                          scale="raw", annotation="stars", show_annotations=True,
                          bracket_spacing=.09, comparisons=[])


def normalise_experiment_id(value):
    label = "" if value is None else str(value).strip()
    if label.casefold() in ("", "unlabelled", "unassigned", "none", "nan"):
        return ""
    return label if label.casefold().startswith("rep") else f"rep{label}"


def experiment_id(entry):
    label = str(entry.get("replicate") or "").strip()
    if entry.get("replicate_assigned") is False or label.lower() in ("", "unlabelled", "unassigned"):
        return ""
    return label


def statistics_options(config):
    options = dict(STATISTICS_DEFAULTS)
    options.update({k: v for k, v in (config.get("statistics") or {}).items() if k in options})
    for key, choices in (("method", ("paired", "welch")), ("correction", ("holm", "none")),
                         ("scale", ("raw", "log2_means")), ("annotation", ("stars", "pvalue"))):
        if options[key] not in choices:
            raise ValueError(f"Unknown statistics {key}: {options[key]}")
    if not isinstance(options["comparisons"], list):
        raise ValueError("Comparisons must be an explicit list of column pairs")
    from vesicle_data_selection import comparison_selected
    options["comparisons"] = [pair for pair in options["comparisons"] if comparison_selected(pair, config)]
    return options


def experiment_summaries(columns, grouped, separator):
    """One arithmetic mean per assigned experiment and exact hierarchy column.

    Input values have already passed measurement/QC filters. Display sampling and
    axis transforms do not affect these summaries. Missing IDs are never replaced
    with image names. n_objects counts eligible observations in that column.
    """
    records, by_column = [], {}
    for column in columns:
        key = separator.join(column["values"])
        groups = defaultdict(list)
        entries = grouped.get(key, [])
        for entry in entries:
            identity = experiment_id(entry)
            if identity:
                groups[identity].append(entry)
        by_column[tuple(column["values"])] = {}
        for identity in sorted(groups, key=natural_key):
            observations = groups[identity]
            values = np.asarray([float(e["value"]) for e in observations])
            timepoints = sorted({str(e.get("timepoint") or "") for e in observations} - {""})
            row = dict(column=" | ".join(column["display"]),
                       column_key=json.dumps(column["values"], ensure_ascii=False),
                       replicate=identity, n_objects=(0 if all(e.get('observation_kind') == 'replicate_measurement'
                                                               for e in observations) else len(values)),
                       n_images=len({e.get("image", "") for e in observations} - {""}),
                       mean=float(values.mean()),
                       sd_objects=float(values.std(ddof=1)) if len(values) > 1 else float("nan"),
                       n_nonpositive_objects=int(np.count_nonzero(values <= 0)),
                       timepoints=json.dumps(timepoints), multiple_timepoints=len(timepoints) > 1)
            records.append(row)
            by_column[tuple(column["values"])][identity] = row
    return records, by_column


def holm_adjust(pvalues):
    """Holm step-down Bonferroni; non-testable planned comparisons count as p=1."""
    p = np.asarray(pvalues, dtype=float)
    if not len(p):
        return p
    usable = np.where(np.isfinite(p), p, 1.)
    order = np.argsort(usable, kind="stable")
    corrected = np.empty_like(usable)
    corrected[order] = np.minimum(1., np.maximum.accumulate(
        usable[order] * np.arange(len(p), 0, -1)))
    corrected[~np.isfinite(p)] = np.nan
    return corrected


def significance_stars(p):
    if not math.isfinite(p):
        return "not tested"
    for cutoff, label in ((.0001, "****"), (.001, "***"), (.01, "**"), (.05, "*")):
        if p < cutoff:
            return label
    return "ns"


def resolve_pair(pair, config):
    """Keep original level/value identities when hierarchy rows are reordered."""
    a, b = tuple(map(str, pair["a"])), tuple(map(str, pair["b"]))
    saved = pair.get("levels")
    current = [tier["level"] for tier in config.get("tiers", [])]
    if saved is None:  # Programmatic/early configurations used positional pairs.
        return a, b, ""
    if (len(saved) != len(a) or len(saved) != len(b) or
            len(set(saved)) != len(saved) or set(saved) != set(current)):
        return a, b, "Hierarchy levels changed; remove and reselect this comparison"
    return (tuple(dict(zip(saved, a))[level] for level in current),
            tuple(dict(zip(saved, b))[level] for level in current), "")


def compare_experiments(columns, grouped, config, separator, *, summary_rows=None):
    options = statistics_options(config)
    if summary_rows is None:
        summaries, indexed = experiment_summaries(columns, grouped, separator)
    else:
        summaries = [dict(row) for row in summary_rows]
        indexed = {tuple(c["values"]): {} for c in columns}
        for row in summaries:
            key = tuple(json.loads(row["column_key"]))
            indexed.setdefault(key, {})[row["replicate"]] = row
    if not options["enabled"]:
        return summaries, []
    labels = {tuple(c["values"]): " | ".join(c["display"]) for c in columns}
    results, seen = [], set()
    for pair in options["comparisons"]:
        if not isinstance(pair, dict) or not isinstance(pair.get("a"), list) or not isinstance(pair.get("b"), list):
            raise ValueError("Each comparison needs original hierarchy values for columns a and b")
        a, b, hierarchy_error = resolve_pair(pair, config)
        if a == b:
            raise ValueError("A condition cannot be compared with itself")
        identity = tuple(sorted((a, b)))
        if identity in seen:
            raise ValueError("The same comparison is listed more than once")
        seen.add(identity)
        left, right = indexed.get(a, {}), indexed.get(b, {})
        common = sorted(set(left) & set(right), key=natural_key)
        ids_a = common if options["method"] == "paired" else sorted(left, key=natural_key)
        ids_b = common if options["method"] == "paired" else sorted(right, key=natural_key)
        unassigned = lambda k: sum(not experiment_id(e) for e in grouped.get(separator.join(k), []))
        row = dict(comparison=len(results) + 1, column_a=labels.get(a, " | ".join(a)),
                   column_b=labels.get(b, " | ".join(b)), key_a=json.dumps(a), key_b=json.dumps(b),
                   method=options["method"], alternative="two-sided", scale=options["scale"],
                   hierarchy_levels=json.dumps(pair.get("levels", [t["level"] for t in config.get("tiers", [])])),
                   correction=options["correction"], family_size=len(options["comparisons"]),
                   show=bool(pair.get("show", True)), n_a=len(ids_a), n_b=len(ids_b),
                   n_pairs=len(common) if options["method"] == "paired" else "",
                   experiments_a=json.dumps(ids_a), experiments_b=json.dumps(ids_b),
                   unmatched_a=json.dumps(sorted(set(left) - set(right), key=natural_key)) if options["method"] == "paired" else "[]",
                   unmatched_b=json.dumps(sorted(set(right) - set(left), key=natural_key)) if options["method"] == "paired" else "[]",
                   unassigned_objects_a=unassigned(a), unassigned_objects_b=unassigned(b),
                   effect_b_minus_a=float("nan"), ci95_low=float("nan"), ci95_high=float("nan"),
                   fold_change=float("nan"), statistic=float("nan"), df=float("nan"),
                   p_raw=float("nan"), p_adjusted=float("nan"), status="ok", reason="")
        reason = hierarchy_error
        if hierarchy_error:
            # An old positional key must never attach to an unrelated new column.
            row.update(key_a="[]", key_b="[]", n_a=0, n_b=0, n_pairs=0,
                       experiments_a="[]", experiments_b="[]")
        elif a not in indexed or b not in indexed:
            reason = "A planned column is absent; comparison retained in the correction family"
        elif any(s["multiple_timepoints"] for s in list(left.values()) + list(right.values())):
            reason = "Multiple time points pooled within a column; add time to the hierarchy"
        elif len(ids_a) < 2 or len(ids_b) < 2:
            reason = "Need at least two matched experiments" if options["method"] == "paired" else "Need at least two experiments in each condition"
        x = np.asarray([left[i]["mean"] for i in ids_a])
        y = np.asarray([right[i]["mean"] for i in ids_b])
        if not reason and options["scale"] == "log2_means":
            if np.any(x <= 0) or np.any(y <= 0):
                reason = "Log2 comparison requires positive experiment means; no means were silently dropped"
            else:
                x, y = np.log2(x), np.log2(y)
        if not reason:
            if options["method"] == "paired":
                difference = y - x
                variance = float(difference.var(ddof=1))
                se, df = math.sqrt(variance / len(difference)), len(difference) - 1
            else:
                vx, vy = float(x.var(ddof=1) / len(x)), float(y.var(ddof=1) / len(y))
                se = math.sqrt(vx + vy)
                df = (vx + vy)**2 / (vx**2 / (len(x) - 1) + vy**2 / (len(y) - 1)) if se else float("nan")
            effect = float(y.mean() - x.mean())
            if not math.isfinite(se) or se <= np.finfo(float).eps * max(1., abs(effect)):
                reason = "Zero or numerically negligible variance; t-test cannot estimate uncertainty"
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    test = (stats.ttest_rel(y, x, alternative="two-sided") if options["method"] == "paired"
                            else stats.ttest_ind(y, x, equal_var=False, alternative="two-sided"))
                half_ci = float(stats.t.ppf(.975, df) * se)
                row.update(effect_b_minus_a=effect, ci95_low=effect - half_ci, ci95_high=effect + half_ci,
                           statistic=float(test.statistic), df=float(df), p_raw=float(test.pvalue))
                if options["scale"] == "log2_means":
                    row["fold_change"] = float(np.exp2(effect))
                if not math.isfinite(row["p_raw"]):
                    reason = "Test returned a nonfinite result"
        if reason:
            row.update(status="not_testable", reason=reason)
        results.append(row)
    adjusted = (holm_adjust([r["p_raw"] for r in results]) if options["correction"] == "holm"
                else [r["p_raw"] for r in results])
    for row, p in zip(results, adjusted):
        row["p_adjusted"] = float(p)
        row["stars"] = significance_stars(float(p))
    return summaries, results
