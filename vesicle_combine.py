"""Build a read-only projection of reviewed acquisitions for Step 6."""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath

from experiment_metadata import LEVEL_FIELDS, load_manifest, normalise_level_names
from vesicle_io import standardized_stem_from_mask
from vesicle_review_session import ReviewSession, excluded, records
from vesicle_version import __version__
from vesicle_combine_replicates import resolve_replicates

PROJECT = "combined_project.json"
SNAPSHOT = "combined_measurements.csv"
LEVELS = tuple(k for k in LEVEL_FIELDS if k != "image")
CODES = ("sub_2", "sub_3")
TEXT = tuple(k for k in LEVELS if k not in (*CODES, "replicate"))
NUMERIC = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)\Z")
RAW = {**LEVEL_FIELDS, "condition": "original_condition"}
DISPLAY = {k: "analysis_" + LEVEL_FIELDS[k] for k in LEVELS if k != "replicate"}


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(handle.read()).hexdigest()


def get_json(path):
    with path.open(encoding="utf-8-sig") as handle:
        obj = json.load(handle)
    if not isinstance(obj, dict):
        raise ValueError(f"Invalid JSON object in {path.name}.")
    return obj


def string(value):
    return "" if value is None else str(value).strip()


def check_value(key, value):
    if not value:
        raise ValueError(f"A {key} value cannot be erased.")
    if key in CODES and not NUMERIC.fullmatch(value):
        raise ValueError(f"{key} must be a numeric code, not {value!r}.")
    if key == "replicate" and not re.fullmatch(r"[1-9][0-9]*", value):
        raise ValueError(f"Replicate must be a positive whole number, not {value!r}.")


@dataclass
class Source:
    path: Path
    rows: list
    fields: list
    images: dict
    values: dict
    info: dict
    origins: set
    lineage: set


def inspect_source(directory, confirm_review=False):
    from compute_ratio_summary import read_measurement_rows
    path = Path(directory).resolve()
    cur = path / "current_measurements.json"
    if (path / PROJECT).exists() or not cur.is_file():
        raise ValueError("Select a published measurement Results folder, not a plot project or loose CSVs.")
    current = get_json(cur)
    if current.get("publication_status") != "published" or current.get("run_status", "complete") != "complete":
        raise ValueError(f"{path.name}: only successfully published measurements can be combined.")
    experiment = path / "experiment_manifest.json"
    if not experiment.is_file():
        raise ValueError(f"{path.name} has no experiment_manifest.json. Select the hierarchy-based Results folder.")
    fingerprints = {p.name: digest(p) for p in (cur, experiment)}
    rows, fields = read_measurement_rows(path)
    session = ReviewSession(path, rows)
    if session.dirty:
        raise ValueError(f"{path.name} has unpublished Step 5 decisions or geometry. Publish the review and select its Results folder.")
    sealed = any(e["name"] == "review_audit.json" for e in current.get("geometry_files", []))
    audit = {}
    if sealed:
        audit = get_json(path / "review_audit.json")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", str(audit.get("source_run_sha256", ""))):
            raise ValueError("Invalid Step 5 review lineage.")
        fingerprints["review_audit.json"] = digest(path / "review_audit.json")
    elif (path / "review_audit.json").exists():
        raise ValueError("The Step 5 audit is not sealed by this Results publication.")
    elif not confirm_review:
        raise UnrecordedReview(f"{path.name} has no published Step 5 decision changes. Confirm that you completed Step 5 without changes to use these measurements.")
    exp = load_manifest(experiment)
    if not exp.get("records") or not exp.get("source_root"):
        raise ValueError(f"{experiment.name} needs resolved image records and their acquisition root.")
    index = defaultdict(list)
    for item in exp["records"]:
        index[string(item.get("standardized_stem")).casefold()].append(item)
    images, origins, values = {}, set(), {k: set() for k in LEVELS}
    by_field = {}
    for row in rows:
        records(row)  # Invalid review decisions must not become measurements.
        mask = PureWindowsPath(row["mask_file"]).name
        stem = standardized_stem_from_mask(mask)
        channel = string(row.get("signal_channel"))
        token = (stem.casefold(), channel.casefold())
        if token not in images:
            matches = index.get(token[0], [])
            selected = [r for r in matches if string(r.get("wavelength")).casefold() == token[1]] or matches
            hierarchies = {tuple(string(item.get(v)) for v in LEVEL_FIELDS.values()) for item in selected}
            if len(hierarchies) != 1:
                raise ValueError(f"Missing or ambiguous manifest hierarchy for {stem} ({channel}) in {path.name}.")
            raw = dict(zip(LEVEL_FIELDS, hierarchies.pop()))
            for k in (*CODES, "replicate"):
                if raw[k] or k == "replicate":
                    check_value(k, raw[k])
            if not raw["condition"]:
                raise ValueError(f"Missing condition for {stem}.")
            relative = sorted({string(r.get("source_relative")) for r in matches})
            if not all(relative):
                raise ValueError(f"Missing acquisition path for {stem}.")
            for rel in relative:
                origins.add(str(PureWindowsPath(exp["source_root"]) / rel).casefold())
            images[token] = dict(stem=stem, channel=channel, original=raw, acquisition_files=relative)
            for key in LEVELS:
                if raw[key]:
                    values[key].add(raw[key])
        raw = images[token]["original"]
        for key, col in RAW.items():
            if col in row and string(row[col]) != raw[key]:
                raise ValueError(f"{path.name}: {stem} has conflicting {key} in the measurements and experiment manifest.")
        by_field[mask.casefold(), channel.casefold()] = token
    provenance_path = path / "measurement_provenance.json"
    provenance = get_json(provenance_path) if provenance_path.is_file() else {}
    if provenance_path.is_file():
        fingerprints[provenance_path.name] = digest(provenance_path)
    for channel_record in provenance.get("channels", []):
        ch = string(channel_record.get("signal_channel")).casefold()
        for entry in channel_record.get("inputs", []):
            key = by_field.get((PureWindowsPath(entry.get("mask","")).name.casefold(), ch))
            pair = [entry.get("mask_sha256"), entry.get("signal_sha256")]
            if key is not None and all(re.fullmatch("[0-9a-f]{64}",str(h)) for h in pair):
                origins.add(("input contents", *pair))
                images[key]["acquisition_sha256"] = dict(mask=pair[0], signal=pair[1])
    settings = provenance.get("settings", {})
    info = dict(results_folder=str(path), acquisition_root=exp["source_root"], sha256=fingerprints,
                measurement_settings={k:settings[k] for k in ("measurement_mode","object_type","micron_per_pixel","membrane_method") if k in settings},
                published_files=current["files"], identifier_roles=exp.get("identifier_roles", []),
                level_names=normalise_level_names(exp.get("level_names")), review_parent_sha256=audit.get("source_run_sha256"),
                review_status="published Step 5 decisions" if sealed else "user confirmed Step 5 completed without changes",
                measurement_rows=len(rows), explicitly_excluded_rows=sum(excluded(r) for r in rows))
    for row in rows:
        row["_mesh_key"] = by_field[PureWindowsPath(row["mask_file"]).name.casefold(), string(row.get("signal_channel")).casefold()]
    return Source(path, rows, fields, images, values, info, origins,
                  {v for v in (fingerprints[cur.name], audit.get("source_run_sha256")) if v})


class UnrecordedReview(ValueError):
    pass


def check_sources(sources, minimum=2):
    if not minimum <= len(sources) <= 5:
        raise ValueError("Choose two to five reviewed Results folders.")
    for i, src in enumerate(sources):
        for j, other in enumerate(sources[:i]):
            if src.path == other.path or src.lineage & other.lineage or src.origins & other.origins:
                raise ValueError(f"Sources {j+1} and {i+1} overlap: the same acquisition or another revision would be counted twice.")
            for k in ("measurement_mode", "object_type"):
                a, b = (s.info["measurement_settings"].get(k) for s in (other,src))
                if a and b and a != b:
                    raise ValueError(f"Sources {j+1} and {i+1} measured different {k.replace('_',' ')} values: {a} and {b}.")


def build(sources, rules):
    """Apply all maps simultaneously to original values; retain every reviewed row."""
    check_sources(sources)
    if len(rules) != len(sources):
        raise ValueError("Every source needs its own review settings.")
    # Project every source first: S1 can also need spelling/replicate corrections.
    projections = []
    for i, (src, rule) in enumerate(zip(sources, rules), 1):
        sid = f"S{i}"
        maps = rule.get("values", {})
        if set(maps) - set(LEVELS):
            raise ValueError("Only values within a fixed hierarchy level may be changed.")
        for k, mapping in maps.items():
            if set(mapping) - src.values[k]:
                raise ValueError(f"{sid}: unknown original value for {k}.")
            for old, new in mapping.items():
                check_value(k, new)
                if k in CODES and new != old and not rule.get("review_codes"):
                    raise ValueError(f"{sid}: enable numeric code review before editing {k}.")
        projections.append({key:{k:maps.get(k, {}).get(v, v) for k,v in item["original"].items()}
                            for key,item in src.images.items()})
    identities, identity_groups, matches = resolve_replicates(sources, rules, projections, LEVELS)
    rows, details = [], []
    aliases = {k: {} for k in DISPLAY}
    for i, (src, rule, projected) in enumerate(zip(sources, rules, projections), 1):
        sid = f"S{i}"
        maps = rule.get("values", {})
        def target(k, old):
            return maps.get(k, {}).get(old, old)
        row_counts, image_counts = Counter(), defaultdict(set)
        source_groups = defaultdict(Counter)
        source_labels = defaultdict(Counter)
        for source_row in src.rows:
            row = source_row.copy()
            token = row.pop("_mesh_key")
            item = src.images[token]
            orig, new = item["original"], projected[token]
            source_groups[token][(string(row.get("condition")), string(row.get("datapoint")))] += 1
            row.update(_combined_source=sid, _combined_image=sid + ":" + item["stem"],
                       _combined_replicate_id=identities[i-1, orig["replicate"]])
            for k in LEVELS:
                old, val = orig[k], new[k]
                row_counts[k, old] += 1
                image_counts[k, old].add(token[0])
                row[RAW[k]] = val
                if k in DISPLAY:
                    source_labels[k,old][string(row.get(DISPLAY[k]))] += 1
                    alias = val if k in CODES or val != old else (string(row.get(DISPLAY[k])) or val)
                    row[DISPLAY[k]] = aliases[k].setdefault(val, alias)
            row["condition"], row["datapoint"] = row["analysis_condition"], row["analysis_subcondition"]
            rows.append(row)
        mappings = {k:[dict(original=v, project=target(k,v), affected_measurement_rows=row_counts[k,v],
                            affected_images=len(image_counts[k,v]),
                            **(dict(source_display_labels_by_row=dict(source_labels[k,v]),
                                    project_display_label=aliases[k][target(k,v)]) if k in DISPLAY else {}))
                        for v in sorted(src.values[k])] for k in LEVELS}
        details.append(dict(id=sid, **src.info, code_meanings="manually reviewed" if rule.get("review_codes") else "assumed consistent",
                            confirmed_same_biological_replicates=sorted({m["project"] for m in matches if m["source"]==sid}),
                            replicate_assignments=[dict(recorded=old, project=target("replicate",old),
                                                        analysis_id=identities[i-1,old])
                                                   for old in sorted(src.values["replicate"])],
                            value_mappings=mappings,
                            images=[dict(**v, project=projected[key], project_image=sid+":"+v["stem"],
                                         step4_groups=[dict(condition=c,datapoint=d,measurement_rows=n)
                                                       for (c,d),n in source_groups[key].items()])
                                    for key,v in src.images.items()]))
    audit = dict(schema_version=2, software_version=__version__, project_type="combined reviewed runs",
                 created_utc=datetime.now(timezone.utc).isoformat(),
                 policy="Original manifests determine hierarchy roles. Each mapping applies simultaneously to every matching row in its source. All reviewed rows, measurement values, QC flags and Step 5 decisions are retained. Step 6 filters by metric and channel before calculating replicate means.",
                 reference_source="S1", level_names=sources[0].info["level_names"], project_display_labels=aliases,
                 replicate_identity_policy="Project numbers are display labels. Across sources, equal numbers in different hierarchy groups remain independent unless explicitly matched. Within-source matching is preserved. Statistics and within-replicate normalization use analysis_id; numeric replicate selection uses project_number.",
                 replicate_identities=identity_groups, biological_matches=matches,
                 sources=details)
    return rows, audit


def save_project(directory, sources, rules, preview=None):
    destination = Path(directory).resolve()
    if destination.exists() or not destination.parent.is_dir():
        raise ValueError("Choose a new project folder name in an existing directory.")
    ancestors = [destination, *destination.parents]
    if any(p == s.path for p in ancestors for s in sources) or any(
            (p / "current_measurements.json").exists() or (p / PROJECT).exists() for p in ancestors):
        raise ValueError("Save outside Results folders and existing combined projects.")
    # Recheck source seals, manifest, and draft status at commit, even after a long preview.
    fresh = [inspect_source(s.path, s.info["review_status"].startswith("user confirmed")) for s in sources]
    if any(s.info["sha256"] != f.info["sha256"] for s,f in zip(sources,fresh)):
        raise ValueError("A source changed after preview. Reopen it and review its mappings again.")
    rows, audit = build(fresh, rules)
    if preview is not None:
        audit["preview"] = preview
    destination.mkdir()  # exclusive reservation; never replace an existing project
    try:
        snapshot = destination / SNAPSHOT
        with snapshot.open("x", encoding="utf-8", newline="") as handle:
            fields = list(dict.fromkeys(k for r in rows for k in r))
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        audit["snapshot"] = dict(file=SNAPSHOT, sha256=digest(snapshot), measurement_rows=len(rows))
        (destination / PROJECT).write_text(json.dumps(audit, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    except BaseException:
        for name in (PROJECT, SNAPSHOT):
            (destination / name).unlink(missing_ok=True)
        destination.rmdir()
        raise
    return destination / PROJECT


def read_snapshot(directory):
    audit = get_json(directory / PROJECT)
    snapshot = directory / SNAPSHOT
    metadata = audit.get("snapshot", {})
    if (audit.get("schema_version") not in (1,2) or audit.get("project_type") != "combined reviewed runs"
            or metadata.get("file") != SNAPSHOT or not snapshot.is_file() or digest(snapshot) != metadata.get("sha256")):
        raise ValueError("Invalid combined project or changed measurement snapshot. Restore the saved project or rebuild from reviewed sources.")
    with snapshot.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        if not rows or len(rows) != metadata.get("measurement_rows"):
            raise ValueError("Incomplete combined measurement snapshot.")
        if audit.get("schema_version") == 2:
            expected = {(m["source"],m["project"]):g["analysis_id"]
                        for g in audit.get("replicate_identities",[]) for m in g["members"]}
            if any(not r.get("_combined_replicate_id") or
                   expected.get((r.get("_combined_source"),r.get("replicate"))) != r["_combined_replicate_id"]
                   for r in rows):
                raise ValueError("Invalid biological replicate identities in the combined project.")
        return rows, reader.fieldnames

