"""Experiment hierarchy parsing and manifest helpers for microscopy images.

The hierarchy has seven ordered levels::

    Condition -> Time-point -> Sub-condition -> sub_2 -> sub_3 -> Replicate -> Image

Levels are populated from three independent sources:

* **Folder role** -- subfolders below the input root mean either ``Condition`` or
  ``Time-point``; whichever dimension the folders do *not* supply takes a single
  shared value that applies to every image in the session.
* **Wavelength token** -- a terminal ``405``/``488``/``561``/``640``/``DIC`` token,
  optionally preceded by a ``w<digit>`` channel index.
* **Numeric identifier suffix** -- one to three integers before the wavelength
  token.  One integer is the image number; two are ``sub_2`` and the image; three
  assign two unique roles from ``{Replicate, sub_2, sub_3}`` to the first two, with
  the last always the image number.

Whatever text precedes the identifiers is the sub-condition.

Beyond the historical rules this module adds:

* user-supplied display names for each level, carried through to figures;
* string-valued ``sub_2``/``sub_3`` so ``A``/``B``/``2x`` notation is expressible;
* natural (numeric-aware) ordering, so ``5min`` sorts before ``10min``;
* per-file overrides, so a handful of odd filenames can be corrected by hand
  instead of aborting an entire import;
* an optional custom named-group regular expression for wholly different notation.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


WAVELENGTHS = ("405", "488", "561", "640", "DIC")
NO_CONDITION = "No condition"
NO_CONDITION_2 = "No condition 2"
NO_TIMEPOINT = "No time-point"
NO_SUBCONDITION = "No sub-condition"
SUPPORTED_IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}

MANIFEST_VERSION = 4

#: Ordered hierarchy level keys.
LEVEL_KEYS: Tuple[str, ...] = (
    "condition", "condition_2", "timepoint", "subcondition", "sub_2", "sub_3",
    "replicate", "image",
)

#: Levels that may be used to group, facet, or colour a figure. Replicate is
#: included so a figure can show replicates side by side; image is not, since one
#: bar per image is a scatter plot, not a summary.
GROUPING_LEVEL_KEYS: Tuple[str, ...] = (
    "condition", "condition_2", "timepoint", "subcondition", "sub_2", "sub_3",
    "replicate",
)

#: Level key -> ``ExperimentRecord`` attribute.  The ``subsubcondition`` /
#: ``subsubsubcondition`` attribute names are kept verbatim from earlier releases so
#: that manifests, analysis plans, and measurement CSVs written by v4.x still load.
LEVEL_FIELDS: Dict[str, str] = {
    "condition": "condition",
    "condition_2": "condition_2",
    "timepoint": "timepoint",
    "subcondition": "subcondition",
    "sub_2": "subsubcondition",
    "sub_3": "subsubsubcondition",
    "replicate": "replicate",
    "image": "image_number",
}

DEFAULT_LEVEL_NAMES: Dict[str, str] = {
    "condition": "Condition",
    "condition_2": "Condition 2",
    "timepoint": "Time-point",
    "subcondition": "Sub-condition",
    "sub_2": "sub_2",
    "sub_3": "sub_3",
    "replicate": "Replicate",
    "image": "Image",
}

#: Roles the first two integers of a three-number filename may take.
IDENTIFIER_ROLES: Tuple[str, ...] = ("Replicate", "sub_2", "sub_3")
DEFAULT_IDENTIFIER_ROLES: Tuple[str, str] = ("sub_2", "Replicate")

#: Roles a subfolder layer may take, outermost layer first. At most three layers,
#: and because the roles must be distinct, at most two of them are conditions.
FOLDER_ROLES: Tuple[str, str, str] = ("Condition 1", "Condition 2", "Time-point")
MAX_FOLDER_LAYERS = 3

#: Folder role -> the hierarchy level it fills, and the placeholder when absent.
FOLDER_ROLE_LEVEL: Dict[str, str] = {
    "Condition 1": "condition",
    "Condition 2": "condition_2",
    "Time-point": "timepoint",
}
LEVEL_PLACEHOLDER: Dict[str, str] = {
    "condition": NO_CONDITION,
    "condition_2": NO_CONDITION_2,
    "timepoint": NO_TIMEPOINT,
}

#: Pre-v4 single-role manifests map onto the new list form.
_LEGACY_FOLDER_ROLE = {"Condition": "Condition 1", "Time-point": "Time-point"}

_WAVELENGTH_PATTERN = re.compile(
    r"(?:[_-](?:w(?P<channel_index>\d?))?(?P<wavelength>405|488|561|640|DIC))$",
    re.IGNORECASE,
)
# Historical, strict grammar: one to three purely numeric identifiers.
_IDENTIFIER_SUFFIX = re.compile(r"(?:^|(?<=[_.-]))(\d+(?:[_.-]\d+){0,2})$")
# Opt-in grammar: leading identifiers may be alphanumeric, the image number may not.
_IDENTIFIER_SUFFIX_ALNUM = re.compile(
    r"(?:^|(?<=[_.-]))((?:[0-9A-Za-z]+[_.-]){0,2}\d+)$"
)
_NATURAL_CHUNK = re.compile(r"(\d+)")

_ROLE_ALIASES = {
    "Sub-condition": "sub_2",
    "Sub-sub-condition": "sub_2",
    "Sub-sub-sub-condition": "sub_3",
    "subsubcondition": "sub_2",
    "subsubsubcondition": "sub_3",
}


class HierarchyError(ValueError):
    """Raised when a filename cannot be interpreted under the active rules."""


def natural_key(value: object) -> Tuple[Tuple[int, int, str], ...]:
    """Return a sort key that orders embedded numbers numerically.

    ``5min`` sorts before ``10min``, and ``Rep2`` before ``Rep10``.  Purely
    alphabetic values fall back to case-insensitive alphabetical order.
    """
    text = "" if value is None else str(value)
    key: List[Tuple[int, int, str]] = []
    for index, part in enumerate(_NATURAL_CHUNK.split(text)):
        if index % 2:
            key.append((0, int(part), ""))
        elif part:
            key.append((1, 0, part.casefold()))
    return tuple(key) or ((1, 0, ""),)


def natural_sorted(values: Iterable[object]) -> List[object]:
    """Sort ``values`` with :func:`natural_key`."""
    return sorted(values, key=natural_key)


def safe_component(value: object) -> str:
    """Return a readable filename component valid on Windows, macOS, and Linux."""
    text = re.sub(r"[^\w .+-]+", "_", str(value), flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip(" .") or "Unknown"
    reserved = {"CON", "PRN", "AUX", "NUL", "CLOCK$"}
    reserved.update(f"COM{number}" for number in range(1, 10))
    reserved.update(f"LPT{number}" for number in range(1, 10))
    return f"_{text}" if text.upper() in reserved else text


def normalise_identifier_roles(roles: Sequence[str]) -> Tuple[str, str]:
    """Return two unique roles drawn from :data:`IDENTIFIER_ROLES`.

    Legacy role names (``Sub-condition``, ``Sub-sub-condition``) are accepted and
    mapped onto their modern equivalents.  Invalid input falls back to the default.
    """
    normalised = [_ROLE_ALIASES.get(str(role), str(role)) for role in roles]
    if (
        len(normalised) != 2
        or len(set(normalised)) != 2
        or any(role not in IDENTIFIER_ROLES for role in normalised)
    ):
        return DEFAULT_IDENTIFIER_ROLES
    return (normalised[0], normalised[1])


def normalise_level_names(names: Optional[Mapping[str, str]]) -> Dict[str, str]:
    """Merge user-supplied level display names over the defaults."""
    resolved = dict(DEFAULT_LEVEL_NAMES)
    for key, value in (names or {}).items():
        text = str(value).strip()
        if key in resolved and text:
            resolved[key] = text
    return resolved


@dataclass(frozen=True)
class ExperimentRecord:
    source_relative: str
    source_name: str
    condition: str
    condition_2: str
    timepoint: str
    subcondition: str
    subsubcondition: Optional[str]
    subsubsubcondition: Optional[str]
    replicate: int
    image_number: int
    wavelength: str
    channel_index: str
    standardized_stem: str
    standardized_name: str
    parse_source: str = "filename"

    def level_value(self, level: str) -> object:
        """Return this record's value for a hierarchy level key."""
        return getattr(self, LEVEL_FIELDS[level])

    def branch_key(self) -> Tuple:
        """Return the Step 4 grouping key for this record."""
        return (
            self.condition, self.condition_2, self.timepoint, self.subcondition,
            self.subsubcondition, self.subsubsubcondition, self.replicate,
        )


def normalise_folder_roles(roles: object) -> List[str]:
    """Return up to three distinct subfolder roles, outermost layer first.

    Accepts the pre-v4 scalar form (``"Condition"`` / ``"Time-point"``) as well as
    a list.  Duplicates and unknown entries are dropped, which is what caps the
    scheme at two condition layers: the roles themselves are distinct.
    """
    if roles is None:
        return ["Condition 1"]
    if isinstance(roles, str):
        roles = [roles]
    if not list(roles):
        # An explicit empty list means a flat data folder: no layer supplies a role,
        # so every role falls through to its shared value. Only ``None`` (the caller
        # said nothing at all) gets the historical one-condition-layer default.
        return []
    resolved: List[str] = []
    for role in roles:
        name = _LEGACY_FOLDER_ROLE.get(str(role), str(role))
        if name in FOLDER_ROLES and name not in resolved:
            resolved.append(name)
        if len(resolved) == MAX_FOLDER_LAYERS:
            break
    return resolved


def normalise_shared_values(values: object, legacy_roles: object = None,
                            legacy_value: str = "") -> Dict[str, str]:
    """Return the shared value for each folder role, keyed by role name.

    A role no subfolder layer supplies takes this single value for the whole
    session.  The pre-v4 manifest had one unnamed shared value belonging to
    whichever role the folders did *not* fill; that is migrated here.
    """
    resolved: Dict[str, str] = {}
    if isinstance(values, Mapping):
        for role, value in values.items():
            name = _LEGACY_FOLDER_ROLE.get(str(role), str(role))
            if name in FOLDER_ROLES and str(value).strip():
                resolved[name] = str(value).strip()
    elif str(legacy_value).strip():
        # Pre-v4 had exactly two roles and one shared value, which always belonged
        # to whichever of Condition/Time-point the folders did not supply. Picking
        # the first uncovered role from FOLDER_ROLES would wrongly hand an old
        # shared time-point to Condition 2.
        covered = normalise_folder_roles(legacy_roles)
        complement = "Time-point" if "Time-point" not in covered else "Condition 1"
        resolved[complement] = str(legacy_value).strip()
    return resolved


def folder_layer_values(
    path: Path, root: Path, folder_roles: Sequence[str],
    shared_values: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """Map this file's subfolder layers onto hierarchy levels.

    Roles are assigned from the **outermost** folder inward, so a file that sits
    one layer shallower than its neighbours simply leaves the deeper role unfilled
    rather than shifting every role along. Folders deeper than the configured
    layers are ignored.
    """
    roles = normalise_folder_roles(folder_roles)
    shared = dict(shared_values or {})
    parts = list(path.relative_to(root).parts[:-1])   # drop the filename

    resolved: Dict[str, str] = {}
    for index, role in enumerate(roles):
        level = FOLDER_ROLE_LEVEL[role]
        if index < len(parts) and str(parts[index]).strip():
            resolved[level] = str(parts[index]).strip()
        else:
            resolved[level] = str(shared.get(role, "")).strip()

    # A role no layer covers still takes its shared value, if one was given.
    for role in FOLDER_ROLES:
        level = FOLDER_ROLE_LEVEL[role]
        if level not in resolved:
            resolved[level] = str(shared.get(role, "")).strip()

    return {level: value or LEVEL_PLACEHOLDER[level] for level, value in resolved.items()}


def folder_depth(root: Path, ignore_thumbnails: bool = True) -> int:
    """Deepest subfolder nesting that actually holds images, capped at the maximum."""
    root = Path(root)
    depth = 0
    for candidate in root.rglob("*"):
        if not candidate.is_file() or candidate.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            continue
        if ignore_thumbnails and "thumb" in candidate.name.casefold():
            continue
        depth = max(depth, len(candidate.relative_to(root).parts) - 1)
    return min(depth, MAX_FOLDER_LAYERS)


def _optional_text(value: object) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _standardized_stem(
    condition: str,
    condition_2: str,
    timepoint: str,
    subcondition: str,
    subsubcondition: Optional[str],
    subsubsubcondition: Optional[str],
    replicate: int,
    image_number: int,
    shared_timepoint: str = "",
) -> str:
    """Build the standardized filename stem.

    The time-point is omitted when it is the single shared value that applies to
    every image in the session, since a constant cannot distinguish two files.
    """
    components = [safe_component(condition)]
    if condition_2 and condition_2 != NO_CONDITION_2:
        components.append(safe_component(condition_2))
    if timepoint and timepoint not in {NO_TIMEPOINT, str(shared_timepoint).strip()}:
        components.append(safe_component(timepoint))
    if subcondition and subcondition != NO_SUBCONDITION:
        components.append(safe_component(subcondition))
    if subsubcondition is not None:
        components.append(safe_component(subsubcondition))
    if subsubsubcondition is not None:
        components.append(safe_component(subsubsubcondition))
    components.extend((f"rep{int(replicate)}", str(image_number)))
    return "_".join(components)


def _apply_custom_pattern(stem: str, pattern: "re.Pattern[str]") -> Dict[str, str]:
    match = pattern.search(stem)
    if match is None:
        raise HierarchyError("custom filename pattern did not match")
    return {key: value for key, value in match.groupdict().items() if value is not None}


def _build_record(
    path: Path,
    root: Path,
    condition: str,
    condition_2: str,
    timepoint: str,
    subcondition: str,
    subsubcondition: Optional[str],
    subsubsubcondition: Optional[str],
    replicate: int,
    image_number: int,
    wavelength: str,
    channel_index: str,
    shared_timepoint: str,
    parse_source: str,
) -> ExperimentRecord:
    stem = _standardized_stem(
        condition, condition_2, timepoint, subcondition, subsubcondition,
        subsubsubcondition, replicate, image_number, shared_timepoint,
    )
    return ExperimentRecord(
        source_relative=path.relative_to(root).as_posix(),
        source_name=path.name,
        condition=condition,
        condition_2=condition_2,
        timepoint=timepoint,
        subcondition=subcondition,
        subsubcondition=subsubcondition,
        subsubsubcondition=subsubsubcondition,
        replicate=int(replicate),
        image_number=int(image_number),
        wavelength=wavelength,
        channel_index=channel_index,
        standardized_stem=stem,
        standardized_name=f"{stem}{path.suffix.lower()}",
        parse_source=parse_source,
    )


def parse_experiment_file(
    path: Path,
    root: Path,
    identifier_roles: Sequence[str] = DEFAULT_IDENTIFIER_ROLES,
    folder_roles: Optional[Sequence[str]] = None,
    shared_values: Optional[Mapping[str, str]] = None,
    overrides: Optional[Mapping[str, object]] = None,
    custom_pattern: Optional[str] = None,
    allow_alphanumeric_levels: bool = False,
) -> ExperimentRecord:
    """Parse one image using the experiment naming rules.

    ``identifier_roles`` applies only to three-identifier filenames and must be two
    unique entries drawn from :data:`IDENTIFIER_ROLES`.

    ``overrides`` may supply any of ``condition``, ``timepoint``, ``subcondition``,
    ``sub_2``, ``sub_3``, ``replicate``, ``image_number``, or ``wavelength``.  When
    the overrides alone supply a wavelength and an image number, the filename
    grammar is bypassed entirely, which is how an unparseable name is rescued.
    """
    path = Path(path)
    root = Path(root)
    overrides = dict(overrides or {})
    if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise HierarchyError(f"unsupported image extension: {path.suffix or '(none)'}")
    first_role, second_role = normalise_identifier_roles(identifier_roles)

    roles = normalise_folder_roles(folder_roles)
    shared = normalise_shared_values(shared_values)
    from_folders = folder_layer_values(path, root, roles, shared)
    folder_condition = from_folders["condition"]
    folder_condition_2 = from_folders["condition_2"]
    folder_timepoint = from_folders["timepoint"]
    # A time-point that is one shared constant cannot distinguish two files, so it
    # is kept out of the standardized name.
    shared_timepoint = "" if "Time-point" in roles else shared.get("Time-point", "")

    parsed: Dict[str, object] = {}
    parse_source = "filename"

    override_wavelength = _optional_text(overrides.get("wavelength"))
    override_image = overrides.get("image_number")
    fully_overridden = override_wavelength is not None and override_image not in (None, "")

    if fully_overridden:
        parse_source = "override"
        parsed = {
            "wavelength": override_wavelength.upper(),
            "channel_index": str(overrides.get("channel_index", "") or ""),
            "image_number": int(override_image),
            "subcondition": NO_SUBCONDITION,
            "sub_2": None,
            "sub_3": None,
            "replicate": 1,
        }
    else:
        wavelength_match = _WAVELENGTH_PATTERN.search(path.stem)
        if wavelength_match is None:
            raise HierarchyError(
                "missing terminal wavelength token (405, 488, 561, 640, or DIC)"
            )
        parsed["wavelength"] = wavelength_match.group("wavelength").upper()
        parsed["channel_index"] = wavelength_match.group("channel_index") or ""
        metadata_stem = path.stem[: wavelength_match.start()]

        if custom_pattern:
            try:
                compiled = re.compile(custom_pattern)
            except re.error as exc:
                raise HierarchyError(f"invalid custom pattern: {exc}") from exc
            groups = _apply_custom_pattern(metadata_stem, compiled)
            if "image" in groups and "image_number" not in groups:
                groups["image_number"] = groups.pop("image")
            if "image_number" not in groups:
                raise HierarchyError(
                    "custom pattern must capture an 'image_number' (or 'image') group"
                )
            parse_source = "custom-pattern"
            parsed["image_number"] = int(groups["image_number"])
            parsed["subcondition"] = _optional_text(groups.get("subcondition")) or NO_SUBCONDITION
            parsed["sub_2"] = _optional_text(groups.get("sub_2"))
            parsed["sub_3"] = _optional_text(groups.get("sub_3"))
            try:
                parsed["replicate"] = int(groups.get("replicate", 1) or 1)
            except (TypeError, ValueError):
                parsed["replicate"] = 1
            for level in ("condition", "condition_2", "timepoint"):
                value = _optional_text(groups.get(level))
                if value is not None:
                    overrides.setdefault(level, value)
        else:
            suffix_pattern = (
                _IDENTIFIER_SUFFIX_ALNUM if allow_alphanumeric_levels else _IDENTIFIER_SUFFIX
            )
            identifier_match = suffix_pattern.search(metadata_stem)
            if identifier_match is None:
                raise HierarchyError(
                    "missing 1-3 terminal identifiers ending in an image number"
                )
            identifiers = re.split(r"[_.-]", identifier_match.group(1))
            if not 1 <= len(identifiers) <= 3:
                raise HierarchyError("expected 1-3 identifiers")
            try:
                image_value = int(identifiers[-1])
            except ValueError as exc:
                raise HierarchyError("the final identifier must be a number") from exc

            prefix = metadata_stem[: identifier_match.start()].rstrip("_.-").strip()
            parsed["subcondition"] = prefix or NO_SUBCONDITION
            parsed["sub_2"] = None
            parsed["sub_3"] = None
            parsed["replicate"] = 1
            parsed["image_number"] = image_value

            if len(identifiers) == 2:
                parsed["sub_2"] = identifiers[0]
            elif len(identifiers) == 3:
                assigned = {first_role: identifiers[0], second_role: identifiers[1]}
                parsed["sub_2"] = assigned.get("sub_2")
                parsed["sub_3"] = assigned.get("sub_3")
                if "Replicate" in assigned:
                    try:
                        parsed["replicate"] = int(assigned["Replicate"])
                    except ValueError as exc:
                        raise HierarchyError(
                            "the identifier assigned to Replicate must be a number"
                        ) from exc

    condition = _optional_text(overrides.get("condition")) or folder_condition
    condition_2 = _optional_text(overrides.get("condition_2")) or folder_condition_2
    timepoint = _optional_text(overrides.get("timepoint")) or folder_timepoint
    subcondition = _optional_text(overrides.get("subcondition")) or str(parsed["subcondition"])
    sub_2 = _optional_text(overrides["sub_2"]) if "sub_2" in overrides else parsed["sub_2"]
    sub_3 = _optional_text(overrides["sub_3"]) if "sub_3" in overrides else parsed["sub_3"]
    wavelength = (override_wavelength or str(parsed["wavelength"])).upper()
    try:
        replicate = int(overrides.get("replicate", parsed["replicate"]) or 1)
    except (TypeError, ValueError) as exc:
        raise HierarchyError("replicate override must be a number") from exc
    try:
        image_number = int(overrides.get("image_number", parsed["image_number"]))
    except (TypeError, ValueError) as exc:
        raise HierarchyError("image number override must be a number") from exc
    if overrides and parse_source == "filename":
        parse_source = "filename+override"

    return _build_record(
        path, root, condition, condition_2, timepoint, subcondition,
        _optional_text(sub_2), _optional_text(sub_3), replicate, image_number,
        wavelength, str(parsed.get("channel_index", "")), shared_timepoint, parse_source,
    )


def scan_experiment(
    root: Path,
    identifier_roles: Sequence[str] = DEFAULT_IDENTIFIER_ROLES,
    ignore_thumbnails: bool = True,
    folder_roles: Optional[Sequence[str]] = None,
    shared_values: Optional[Mapping[str, str]] = None,
    overrides: Optional[Mapping[str, Mapping[str, object]]] = None,
    custom_pattern: Optional[str] = None,
    allow_alphanumeric_levels: bool = False,
) -> Tuple[List[ExperimentRecord], List[Dict[str, str]]]:
    """Parse every supported image below ``root``, returning records and errors.

    ``overrides`` maps a POSIX-style path relative to ``root`` onto a partial set of
    level values.  Files that still fail to parse are returned in the error list
    rather than raising, so the caller can present them for manual correction.
    """
    root = Path(root)
    overrides = dict(overrides or {})
    records: List[ExperimentRecord] = []
    errors: List[Dict[str, str]] = []
    for path in sorted(root.rglob("*"), key=lambda item: natural_key(item.as_posix())):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            continue
        if ignore_thumbnails and "thumb" in path.name.casefold():
            continue
        relative = path.relative_to(root).as_posix()
        try:
            records.append(
                parse_experiment_file(
                    path, root, identifier_roles,
                    folder_roles=folder_roles,
                    shared_values=shared_values,
                    overrides=overrides.get(relative),
                    custom_pattern=custom_pattern,
                    allow_alphanumeric_levels=allow_alphanumeric_levels,
                )
            )
        except ValueError as exc:
            errors.append({"source_relative": relative, "error": str(exc)})
    return records, errors


def find_output_collisions(
    records: Iterable[ExperimentRecord],
) -> Dict[Tuple[str, str], List[str]]:
    """Return duplicate standardized filenames within the same wavelength folder."""
    destinations: Dict[Tuple[str, str], List[str]] = {}
    for record in records:
        key = (record.wavelength.casefold(), record.standardized_name.casefold())
        destinations.setdefault(key, []).append(record.source_relative)
    return {key: paths for key, paths in destinations.items() if len(paths) > 1}


def describe_collisions(
    collisions: Mapping[Tuple[str, str], Sequence[str]], limit: int = 6
) -> str:
    """Render collisions as human-readable lines naming the offending source files."""
    lines = []
    for (wavelength, name), sources in list(collisions.items())[:limit]:
        joined = ", ".join(sources)
        lines.append(f"{wavelength}/{name}  <-  {joined}")
    remaining = len(collisions) - min(len(collisions), limit)
    if remaining > 0:
        lines.append(f"... and {remaining} more")
    return "\n".join(lines)


def branch_keys(records: Iterable[ExperimentRecord]) -> List[Tuple]:
    """Return every unique Step 4 grouping key, in natural order."""
    unique = {record.branch_key() for record in records}
    return sorted(unique, key=lambda key: tuple(natural_key(part) for part in key))


def write_manifest(
    path: Path,
    source_root: Path,
    identifier_roles: Sequence[str],
    records: Sequence[ExperimentRecord],
    segmentation_wavelength: str = "",
    signal_wavelength: str = "",
    signal_wavelengths: Optional[Sequence[str]] = None,
    folder_roles: Optional[Sequence[str]] = None,
    shared_values: Optional[Mapping[str, str]] = None,
    level_names: Optional[Mapping[str, str]] = None,
    custom_pattern: str = "",
    allow_alphanumeric_levels: bool = False,
    overrides: Optional[Mapping[str, Mapping[str, object]]] = None,
    naming_system: str = "confocal",
    naming_settings: Optional[Mapping[str, object]] = None,
    segmentation_reference_kind: str = "mask",
    segmentation_reference_dir: str = "",
    detector_offset: Optional[float] = None,
    detector_offset_source: str = "Step 1 user setting",
) -> None:
    """Write the Step 1 manifest.

    ``naming_system`` records which filename grammar produced the records
    ("confocal" or "cytation5") and ``naming_settings`` carries that system's
    own configuration (for Cytation 5: the plate map and channel list), so a
    manifest reopens in the mode that made it. Both are additive; readers that
    predate them see an ordinary manifest.
    """
    if segmentation_reference_kind not in ("mask", "membrane", "lumen", "dic"):
        raise ValueError("Segmentation reference kind must be mask, membrane, lumen or dic")
    signals = [str(value) for value in (signal_wavelengths or []) if str(value)]
    if not signals and signal_wavelength:
        signals = [str(signal_wavelength)]
    payload = {
        "manifest_version": MANIFEST_VERSION,
        "source_root": str(Path(source_root).resolve()),
        "identifier_roles": list(normalise_identifier_roles(identifier_roles)),
        "folder_roles": normalise_folder_roles(folder_roles),
        "shared_values": normalise_shared_values(shared_values),
        "level_names": normalise_level_names(level_names),
        "custom_pattern": str(custom_pattern or ""),
        "allow_alphanumeric_levels": bool(allow_alphanumeric_levels),
        "overrides": {str(key): dict(value) for key, value in (overrides or {}).items()},
        "naming_system": str(naming_system or "confocal"),
        "naming_settings": dict(naming_settings or {}),
        "segmentation_wavelength": segmentation_wavelength,
        # Keep the scalar field so older readers still find a sensible default.
        "signal_wavelength": signals[0] if signals else signal_wavelength,
        "signal_wavelengths": signals,
        "records": [asdict(record) for record in records],
    }
    if detector_offset is not None:
        import math
        if not math.isfinite(detector_offset) or detector_offset < 0:
            raise ValueError("Detector offset must be finite and nonnegative")
        payload["detector_offset"] = float(detector_offset)
        payload["detector_offset_source"] = detector_offset_source
    if segmentation_reference_kind != "mask" or segmentation_reference_dir:
        payload["segmentation_reference_kind"] = segmentation_reference_kind
        payload["segmentation_reference_dir"] = str(segmentation_reference_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def load_manifest(path: Path) -> Dict[str, object]:
    """Load a manifest, upgrading versions 1 and 2 to the current shape in memory."""
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("manifest_version") not in {1, 2, 3, 4} or not isinstance(
        payload.get("records"), list
    ):
        raise ValueError("unsupported or invalid experiment manifest")
    if "signal_wavelengths" not in payload:
        signal = str(payload.get("signal_wavelength", ""))
        payload["signal_wavelengths"] = [signal] if signal else []
    # v1-v3 carried one folder role and one unnamed shared value.
    payload["folder_roles"] = normalise_folder_roles(
        payload.get("folder_roles", payload.get("folder_role", "Condition"))
    )
    payload["shared_values"] = normalise_shared_values(
        payload.get("shared_values"),
        payload.get("folder_roles", payload.get("folder_role", "Condition")),
        payload.get("shared_dimension_value", ""),
    )
    payload.setdefault("custom_pattern", "")
    payload.setdefault("allow_alphanumeric_levels", False)
    payload.setdefault("overrides", {})
    # Every manifest written before the Cytation 5 system existed is confocal.
    payload.setdefault("naming_system", "confocal")
    payload.setdefault("naming_settings", {})
    payload["identifier_roles"] = list(
        normalise_identifier_roles(payload.get("identifier_roles", DEFAULT_IDENTIFIER_ROLES))
    )
    payload["level_names"] = normalise_level_names(payload.get("level_names"))
    for record in payload["records"]:
        record.setdefault("timepoint", NO_TIMEPOINT)
        record.setdefault("condition_2", NO_CONDITION_2)
        record.setdefault("subsubsubcondition", None)
        record.setdefault("parse_source", "filename")
        for field in ("subsubcondition", "subsubsubcondition"):
            record[field] = _optional_text(record.get(field))
    return payload


def record_lookup(payload: Dict[str, object]) -> Dict[str, Dict[str, object]]:
    """Index manifest records by standardized stem, case-insensitively."""
    lookup: Dict[str, Dict[str, object]] = {}
    signals = payload.get("signal_wavelengths") or [payload.get("signal_wavelength", "")]
    preferred = str(signals[0] if signals else "").casefold()
    for record in payload["records"]:
        key = str(record["standardized_stem"]).casefold()
        if key not in lookup or str(record.get("wavelength", "")).casefold() == preferred:
            lookup[key] = record
    return lookup
