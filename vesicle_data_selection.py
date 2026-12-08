"""Step 6 plot selection, independent of measurement/review decisions."""
from experiment_metadata import natural_key

LEVEL_COLUMNS = {
    "condition": ("original_condition", "condition"),
    "condition_2": ("condition_2",),
    "timepoint": ("timepoint",),
    "subcondition": ("subcondition", "datapoint"),
    "sub_2": ("subsubcondition",),
    "sub_3": ("subsubsubcondition",),
    "replicate": ("replicate",),
}
LEVELS = tuple(LEVEL_COLUMNS)
SCOPE = "plots_and_associated_statistics_exports"


def canonical(level, value):
    text = "" if value is None else str(value).strip()
    if level == "replicate":
        from vesicle_comparisons import normalise_experiment_id
        return normalise_experiment_id(text).casefold()
    return text


def row_value(row, level):
    for key in LEVEL_COLUMNS[level]:
        value = row.get(key)
        if value is not None and str(value).strip():
            return canonical(level, value)
    return ""


def validate_selection(selection):
    """Missing levels mean all values; an explicit empty subset is invalid."""
    if selection is None:
        return {}
    if not isinstance(selection, dict) or set(selection) - set(LEVELS):
        raise ValueError("Invalid hierarchy selection in the plot configuration.")
    result = {}
    for level, values in selection.items():
        if not isinstance(values, (list, tuple)) or not values or not all(isinstance(v, str) for v in values):
            raise ValueError(f"Select at least one value for {level}; omit the level to select all.")
        result[level] = list(dict.fromkeys(canonical(level, v) for v in values))
    return result


def selection_from_analysis(analysis):
    if "hierarchy_selection" in analysis:
        return validate_selection(analysis["hierarchy_selection"])
    reps = analysis.get("selected_replicates")
    return validate_selection({"replicate": reps} if reps is not None else {})


def filter_rows(rows, selection, ignore=()):
    keys = {k: set(v) for k, v in validate_selection(selection).items() if k not in ignore}
    return [r for r in rows if all(row_value(r, k) in values for k, values in keys.items())]


def available_values(rows):
    return {level: sorted({row_value(r, level) for r in rows}, key=natural_key) for level in LEVELS}


def split_rows(rows, config):
    """Independent copies: displayed rows, normalization cohort, cutoff pool.

    A hidden baseline stays available. Other selected hierarchy values define
    the cohort even when they are not x-axis tiers. The analysis ID still has to
    match, so keeping unselected replicates cannot borrow an unrelated baseline.
    Old CLI configurations retain their original global replicate-filter scope.
    """
    selection = selection_from_analysis(config.get("analysis") or {})
    selected = filter_rows(rows, selection)
    if config.get("plot_config_version", 0) < 8:
        reference = controls = selected
    else:
        norm = (config.get("experiment_bars") or {}).get("normalization") or {}
        reference = filter_rows(rows, selection, ignore=(norm.get("level"), "replicate"))
        controls = rows
    return tuple([dict(r) for r in group] for group in (selected, reference, controls))


def comparison_selected(pair, config):
    """Dormant comparisons stay saved, but hidden groups leave the test family."""
    if config.get("plot_config_version", 0) < 8:
        return True
    if not isinstance(pair, dict) or not isinstance(pair.get("a"), list) or not isinstance(pair.get("b"), list):
        return True  # Let the existing validator report malformed comparisons.
    from vesicle_comparisons import resolve_pair
    a, b, error = resolve_pair(pair, config)
    if error:
        return True
    selection = selection_from_analysis(config.get("analysis") or {})
    levels = [t["level"] for t in config.get("tiers", [])]
    return all(level not in selection or canonical(level, value) in selection[level]
               for values in (a, b) for level, value in zip(levels, values))
