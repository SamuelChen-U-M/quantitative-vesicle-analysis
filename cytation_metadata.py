#!/usr/bin/env python3
"""Step 1 hierarchy for images exported by BioTek/Agilent Gen5 (Cytation 5).

This is the second of two fully separate naming systems. The first, "confocal",
lives in ``experiment_metadata.py`` and parses names such as
``Initial_CAPS_4_2_w1488.TIF``. Nothing in this module calls that grammar and
nothing there calls this one; the two meet only in the record they produce.

The Gen5 file name
------------------
Gen5 names every exported image automatically, e.g. ``B4_01_1_12_RFP_001.tif``::

    B4     well
    01     read step          which imaging step of the protocol took it
    1      channel number     position of the channel within that read step
    12     image number       field of view (site) within the well
    RFP    channel name       the imaging channel as named in the protocol
    001    time point         kinetic read index; 001 for an end-point read

Gen5 documents this under Help -> "Image File Naming Convention", which is not
reproduced in the public instrument manuals. Every field is parsed into its own
slot, so a field whose meaning differs from the above changes a label, not the
analysis.

Where the meaning comes from
----------------------------
A well ID says where an image came from, not what it is. Condition and
replicate come from a **plate map** supplied in Step 1. The records produced
here fill the same fields the confocal system fills - ``condition``,
``condition_2``, ``replicate``, ``image_number``, ``wavelength`` - which is why
Steps 2-6 need no knowledge of which system produced them:

    condition     <- plate map
    condition_2   <- plate map (optional)
    replicate     <- plate map; so replicate wells stay independent replicates
    timepoint     <- Gen5 time point, only when it varies across the dataset
    sub_2         <- Gen5 read step, only when it varies across the dataset
    sub_3         <- the well, only when "well as a level" is switched on
    image_number  <- Gen5 image number
    wavelength    <- Gen5 channel name, matched to the Cytation channel list
    channel_index <- Gen5 channel number

The well is always part of the saved file name, so every measurement row can be
traced back to its well even when the well is not a grouping level.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from experiment_metadata import (
    ExperimentRecord,
    HierarchyError,
    NO_CONDITION_2,
    NO_SUBCONDITION,
    NO_TIMEPOINT,
    SUPPORTED_IMAGE_EXTENSIONS,
    natural_key,
    safe_component,
)

NAMING_CONFOCAL = "confocal"
NAMING_CYTATION = "cytation5"
NAMING_SYSTEMS = (
    (NAMING_CONFOCAL, "Confocal"),
    (NAMING_CYTATION, "Cytation 5 (Gen5)"),
)

#: Channel names recognised in Gen5 file names. Gen5 lets each protocol name
#: its channels, so this list is editable in Step 1; these are the defaults.
DEFAULT_CYTATION_CHANNELS: Tuple[str, ...] = ("DAPI", "GFP", "RFP", "CY5")

#: Plate formats as (rows, columns).
PLATE_FORMATS: Dict[int, Tuple[int, int]] = {384: (16, 24), 96: (8, 12)}
DEFAULT_PLATE_FORMAT = 384

#: Display names Steps 4 and 6 show for each hierarchy slot in this mode. They
#: travel in the manifest's ``level_names``, which those steps already read.
CYTATION_LEVEL_NAMES: Dict[str, str] = {
    "condition": "Condition",
    "condition_2": "Condition 2",
    "timepoint": "Time point",
    "subcondition": "Sub-condition",
    "sub_2": "Read step",
    "sub_3": "Well",
    "replicate": "Replicate",
    "image": "Image",
}

#: Plate-map layers, in the order Step 1 offers them.
PLATE_LAYERS: Tuple[Tuple[str, str], ...] = (
    ("condition", "Condition"),
    ("condition_2", "Condition 2"),
    ("replicate", "Replicate"),
)
LAYER_SHEETS = {key: title for key, title in PLATE_LAYERS}

#: ``B4_01_1_12_RFP_001``. The channel name is matched lazily so that it may
#: itself contain spaces or underscores ("Bright Field", "Texas_Red"); the
#: trailing time point is always the last all-digit field.
GEN5_NAME = re.compile(
    r"^(?P<row>[A-Za-z]{1,2})(?P<column>\d{1,2})"
    r"_(?P<read>\d+)_(?P<channel_number>\d+)_(?P<image>\d+)"
    r"_(?P<channel>.+?)_(?P<time>\d+)$"
)

_REPLICATE_TEXT = re.compile(r"^(?:rep(?:licate)?\s*)?(\d+)(?:\.0+)?$", re.IGNORECASE)


# --------------------------------------------------------------------------
# Wells and plates
# --------------------------------------------------------------------------

def row_letters(n_rows: int) -> List[str]:
    """Row labels for a plate: A..H for 96, A..P for 384."""
    return [chr(ord("A") + index) for index in range(n_rows)]


def plate_wells(plate_format: int = DEFAULT_PLATE_FORMAT) -> List[str]:
    """Every well ID on a plate, row by row: A1, A2, ... P24."""
    rows, columns = PLATE_FORMATS[int(plate_format)]
    return [f"{letter}{column}" for letter in row_letters(rows)
            for column in range(1, columns + 1)]


def normalise_well(text: str, plate_format: int = DEFAULT_PLATE_FORMAT) -> str:
    """``b04`` -> ``B4``. Raises if the well is not on this plate."""
    match = re.fullmatch(r"\s*([A-Za-z]{1,2})\s*0*(\d{1,2})\s*", str(text))
    if match is None:
        raise HierarchyError(f"{text!r} is not a well ID such as B4")
    letter, number = match.group(1).upper(), int(match.group(2))
    rows, columns = PLATE_FORMATS[int(plate_format)]
    if letter not in row_letters(rows) or not 1 <= number <= columns:
        raise HierarchyError(
            f"well {letter}{number} is not on a {plate_format}-well plate "
            f"(rows A-{row_letters(rows)[-1]}, columns 1-{columns})"
        )
    return f"{letter}{number}"


def parse_replicate(value: object) -> Optional[int]:
    """A replicate cell: ``3``, ``3.0``, ``"rep3"`` -> 3. Blank -> None."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    match = _REPLICATE_TEXT.fullmatch(text)
    if match is None:
        raise HierarchyError(f"replicate {text!r} is not a whole number")
    number = int(match.group(1))
    if number < 1:
        raise HierarchyError(f"replicate {text!r} must be 1 or more")
    return number


# --------------------------------------------------------------------------
# Channels
# --------------------------------------------------------------------------

def normalise_channels(channels: Optional[Iterable[str]]) -> List[str]:
    """Distinct, non-empty channel names, keeping the user's spelling."""
    resolved: List[str] = []
    seen = set()
    for channel in channels or DEFAULT_CYTATION_CHANNELS:
        name = str(channel).strip()
        if name and name.casefold() not in seen:
            seen.add(name.casefold())
            resolved.append(name)
    return resolved or list(DEFAULT_CYTATION_CHANNELS)


def match_channel(raw: str, channels: Sequence[str]) -> Optional[str]:
    """The canonical spelling of a channel name, or None if it is not listed.

    Matching ignores case, spaces and underscores, so ``Cy5`` in a file name is
    written to the ``CY5`` folder and ``Bright_Field`` matches ``Bright Field``.
    """
    def key(text: str) -> str:
        return re.sub(r"[\s_]+", "", str(text)).casefold()

    target = key(raw)
    for channel in channels:
        if key(channel) == target:
            return channel
    return None


# --------------------------------------------------------------------------
# File names
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Gen5Name:
    """The six fields of one Gen5 image file name."""

    well: str
    read_step: int
    channel_number: int
    image_number: int
    channel: str
    time_point: int


def parse_gen5_name(stem: str, channels: Sequence[str],
                    plate_format: int = DEFAULT_PLATE_FORMAT) -> Gen5Name:
    """Parse ``B4_01_1_12_RFP_001`` (no extension). Raises with a fixable reason."""
    match = GEN5_NAME.match(str(stem).strip())
    if match is None:
        raise HierarchyError(
            "not a Gen5 image name; expected Well_ReadStep_ChannelNo_Image_Channel_Time, "
            "e.g. B4_01_1_12_RFP_001"
        )
    well = normalise_well(f"{match.group('row')}{match.group('column')}", plate_format)
    channel = match_channel(match.group("channel"), channels)
    if channel is None:
        raise HierarchyError(
            f"channel {match.group('channel')!r} is not in the Cytation channel list "
            f"({', '.join(channels)}); add it in Step 1"
        )
    return Gen5Name(
        well=well,
        read_step=int(match.group("read")),
        channel_number=int(match.group("channel_number")),
        image_number=int(match.group("image")),
        channel=channel,
        time_point=int(match.group("time")),
    )


def cytation_stem(condition: str, condition_2: str, timepoint: str,
                  read_step: Optional[str], well: str, replicate: int,
                  image_number: int) -> str:
    """The standardized file stem for one Cytation image.

    ``Condition[_Condition2][_Time][_Read]_Well_rep<n>_<image>``. The well is
    always present: two wells can share a condition and replicate (technical
    wells of one preparation), and without it their images would collide.
    """
    parts = [safe_component(condition)]
    if condition_2 and condition_2 != NO_CONDITION_2:
        parts.append(safe_component(condition_2))
    if timepoint and timepoint != NO_TIMEPOINT:
        parts.append(safe_component(timepoint))
    if read_step:
        parts.append(safe_component(read_step))
    parts.extend((safe_component(well), f"rep{int(replicate)}", str(int(image_number))))
    return "_".join(parts)


# --------------------------------------------------------------------------
# The plate map
# --------------------------------------------------------------------------

@dataclass
class PlateMap:
    """Condition, condition 2 and replicate for each well of one plate."""

    plate_format: int = DEFAULT_PLATE_FORMAT
    condition: Dict[str, str] = field(default_factory=dict)
    condition_2: Dict[str, str] = field(default_factory=dict)
    replicate: Dict[str, int] = field(default_factory=dict)

    def layer(self, name: str) -> Dict:
        if name not in LAYER_SHEETS:
            raise KeyError(name)
        return getattr(self, name)

    def set_value(self, layer: str, well: str, value: object) -> None:
        """Set one cell; blank clears it. Replicates are validated on entry."""
        well = normalise_well(well, self.plate_format)
        store = self.layer(layer)
        if layer == "replicate":
            number = parse_replicate(value)
            if number is None:
                store.pop(well, None)
            else:
                store[well] = number
            return
        text = "" if value is None else str(value).strip()
        if text:
            store[well] = text
        else:
            store.pop(well, None)

    def clear(self, layer: Optional[str] = None) -> None:
        for name, _title in PLATE_LAYERS:
            if layer in (None, name):
                self.layer(name).clear()

    def mapped_wells(self) -> List[str]:
        """Wells with a condition, in plate order."""
        order = {well: index for index, well in enumerate(plate_wells(self.plate_format))}
        return sorted(self.condition, key=lambda well: order.get(well, 10 ** 6))

    def entry(self, well: str) -> Tuple[str, str, int]:
        """(condition, condition 2, replicate) for a well, or a fixable error."""
        condition = self.condition.get(well, "").strip()
        replicate = self.replicate.get(well)
        if not condition and replicate is None:
            raise HierarchyError(f"well {well} has images but is not in the plate map")
        if not condition:
            raise HierarchyError(f"well {well} has a replicate but no condition in the plate map")
        if replicate is None:
            raise HierarchyError(f"well {well} has a condition but no replicate in the plate map")
        return condition, self.condition_2.get(well, "").strip(), int(replicate)

    def problems(self) -> List[str]:
        """Wells filled in one layer but not another - usually a typing slip."""
        issues = []
        for well in plate_wells(self.plate_format):
            has_condition = bool(self.condition.get(well, "").strip())
            has_replicate = well in self.replicate
            if has_condition and not has_replicate:
                issues.append(f"{well}: condition but no replicate")
            elif has_replicate and not has_condition:
                issues.append(f"{well}: replicate but no condition")
            elif self.condition_2.get(well) and not has_condition:
                issues.append(f"{well}: condition 2 but no condition")
        return issues

    def summary(self) -> str:
        conditions = sorted({v for v in self.condition.values() if v}, key=natural_key)
        return (f"{len(self.mapped_wells())} wells mapped to {len(conditions)} "
                f"condition(s) on a {self.plate_format}-well plate")

    def to_dict(self) -> dict:
        return {
            "plate_format": int(self.plate_format),
            "condition": dict(self.condition),
            "condition_2": dict(self.condition_2),
            "replicate": {well: int(value) for well, value in self.replicate.items()},
        }

    @classmethod
    def from_dict(cls, payload: Optional[Mapping]) -> "PlateMap":
        payload = payload or {}
        plate = cls(plate_format=int(payload.get("plate_format", DEFAULT_PLATE_FORMAT)))
        for layer, _title in PLATE_LAYERS:
            for well, value in (payload.get(layer) or {}).items():
                plate.set_value(layer, well, value)
        return plate


def parse_grid_rows(rows: Sequence[Sequence[object]], plate_format: int,
                    anchor: Tuple[int, int] = (0, 0)) -> Dict[str, object]:
    """Well -> value from a rectangular block of cells.

    If the block carries its own plate labels (1, 2, 3 ... across the top and
    A, B, C ... down the side, as the template and most plate layouts do) they
    are found and used. Otherwise the block is placed with its top-left cell at
    ``anchor`` (row, column), which is how a paste into a selected cell behaves.
    """
    n_rows, n_columns = PLATE_FORMATS[int(plate_format)]
    letters = row_letters(n_rows)
    grid = [list(row) for row in rows]

    def cell(r: int, c: int) -> str:
        if r < len(grid) and c < len(grid[r]) and grid[r][c] is not None:
            value = grid[r][c]
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            return str(value).strip()
        return ""

    header_row = header_column = None
    for r in range(min(len(grid), 12)):
        for c in range(min(max((len(row) for row in grid), default=0), 8)):
            if (cell(r, c + 1) == "1" and cell(r, c + 2) == "2"
                    and cell(r + 1, c).upper() == "A" and cell(r + 2, c).upper() == "B"):
                header_row, header_column = r, c
                break
        if header_row is not None:
            break

    values: Dict[str, object] = {}
    if header_row is not None:
        for index, letter in enumerate(letters):
            r = header_row + 1 + index
            if cell(r, header_column).upper() != letter:
                continue
            for number in range(1, n_columns + 1):
                c = header_column + number
                if cell(header_row, c) != str(number):
                    continue
                text = cell(r, c)
                if text:
                    values[f"{letter}{number}"] = text
        return values

    top, left = anchor
    for r, row in enumerate(grid):
        for c, _ in enumerate(row):
            text = cell(r, c)
            if not text:
                continue
            plate_row, plate_column = top + r, left + c
            if plate_row < n_rows and plate_column < n_columns:
                values[f"{letters[plate_row]}{plate_column + 1}"] = text
    return values


def parse_clipboard_grid(text: str, plate_format: int,
                         anchor: Tuple[int, int] = (0, 0)) -> Dict[str, object]:
    """Well -> value from text copied out of Excel (tab-separated rows)."""
    rows = list(csv.reader(str(text).replace("\r\n", "\n").rstrip("\n").split("\n"),
                           delimiter="\t"))
    return parse_grid_rows(rows, plate_format, anchor)


def load_plate_map_xlsx(path: Path, plate_format: int = DEFAULT_PLATE_FORMAT) -> PlateMap:
    """Read the plate-map template: one grid sheet per layer.

    Sheets are found by name ("Condition", "Condition 2", "Replicate"); the
    grid is located by its own 1..N / A..P labels, so an added title row or a
    shifted block still reads correctly. The "Example" sheet is never read.
    """
    try:
        import openpyxl
    except ImportError as error:  # pragma: no cover - dependency guard
        raise HierarchyError(
            "reading .xlsx plate maps needs openpyxl (pip install openpyxl); "
            "or paste the grid into Step 1, or use a CSV"
        ) from error

    workbook = openpyxl.load_workbook(Path(path), data_only=True, read_only=True)
    try:
        sheets = {sheet.title.strip().casefold(): sheet for sheet in workbook.worksheets}
        if "condition" not in sheets:
            raise HierarchyError(
                f"{Path(path).name} has no 'Condition' sheet; use the plate-map template"
            )
        plate = PlateMap(plate_format=int(plate_format))
        # Collect every bad cell before failing, so a sheet with several slips is
        # fixed in one pass rather than one import attempt per mistake.
        problems: List[str] = []
        for layer, title in PLATE_LAYERS:
            sheet = sheets.get(title.casefold())
            if sheet is None:
                continue
            rows = [list(row) for row in sheet.iter_rows(values_only=True)]
            for well, value in parse_grid_rows(rows, plate_format).items():
                try:
                    plate.set_value(layer, well, value)
                except HierarchyError as error:
                    problems.append(f"{title} {well}: {error}")
        if problems:
            listed = "\n".join(problems[:12])
            more = f"\n... and {len(problems) - 12} more" if len(problems) > 12 else ""
            raise HierarchyError(
                f"{len(problems)} cell(s) in {Path(path).name} could not be read:\n"
                f"{listed}{more}"
            )
        return plate
    finally:
        workbook.close()


_CSV_ALIASES = {
    "well": "well", "well id": "well", "wellid": "well",
    "condition": "condition", "condition 1": "condition", "condition_1": "condition",
    "condition 2": "condition_2", "condition_2": "condition_2", "condition2": "condition_2",
    "replicate": "replicate", "rep": "replicate",
}


def load_plate_map_csv(path: Path, plate_format: int = DEFAULT_PLATE_FORMAT) -> PlateMap:
    """Read a long-format plate map: Well, Condition, Condition 2, Replicate."""
    plate = PlateMap(plate_format=int(plate_format))
    with Path(path).open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = {name: _CSV_ALIASES.get(str(name).strip().casefold())
                   for name in (reader.fieldnames or [])}
        if "well" not in columns.values() or "condition" not in columns.values():
            raise HierarchyError(
                "a plate-map CSV needs at least 'Well' and 'Condition' columns"
            )
        for line_number, row in enumerate(reader, start=2):
            mapped = {columns[k]: v for k, v in row.items() if columns.get(k)}
            well_text = str(mapped.get("well", "") or "").strip()
            if not well_text:
                continue
            try:
                for layer, _title in PLATE_LAYERS:
                    if layer in mapped:
                        plate.set_value(layer, well_text, mapped[layer])
            except HierarchyError as error:
                raise HierarchyError(f"line {line_number}: {error}") from error
    return plate


def write_plate_map_csv(path: Path, plate: PlateMap) -> None:
    """Long format, one row per mapped well, re-importable."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Well", "Condition", "Condition 2", "Replicate"])
        for well in plate_wells(plate.plate_format):
            if well in plate.condition or well in plate.replicate:
                writer.writerow([well, plate.condition.get(well, ""),
                                 plate.condition_2.get(well, ""),
                                 plate.replicate.get(well, "")])


def load_plate_map(path: Path, plate_format: int = DEFAULT_PLATE_FORMAT) -> PlateMap:
    suffix = Path(path).suffix.lower()
    if suffix in {".xlsx", ".xlsm"}:
        return load_plate_map_xlsx(path, plate_format)
    if suffix in {".csv", ".txt"}:
        return load_plate_map_csv(path, plate_format)
    raise HierarchyError(f"unsupported plate-map file {Path(path).name}; use .xlsx or .csv")


# --------------------------------------------------------------------------
# Scanning a folder
# --------------------------------------------------------------------------

def scan_cytation(
    root: Path,
    plate: PlateMap,
    channels: Optional[Sequence[str]] = None,
    ignore_thumbnails: bool = True,
    well_as_level: bool = False,
) -> Tuple[List[ExperimentRecord], List[Dict[str, str]]]:
    """Parse every Gen5 image below ``root`` into records, or a fixable error.

    Two passes. The first parses every name; the second decides which Gen5
    fields actually vary across the dataset. A read step or time point that is
    the same on every image carries no information, so it is left out of the
    hierarchy and the saved name rather than adding a constant level everywhere.
    """
    root = Path(root)
    channel_list = normalise_channels(channels)
    parsed: List[Tuple[Path, Gen5Name]] = []
    errors: List[Dict[str, str]] = []

    for path in sorted(root.rglob("*"), key=lambda item: natural_key(item.as_posix())):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            continue
        if ignore_thumbnails and "thumb" in path.name.casefold():
            continue
        relative = path.relative_to(root).as_posix()
        try:
            parsed.append((path, parse_gen5_name(path.stem, channel_list, plate.plate_format)))
        except HierarchyError as error:
            errors.append({"source_relative": relative, "error": str(error)})

    read_steps = {name.read_step for _path, name in parsed}
    time_points = {name.time_point for _path, name in parsed}
    vary_read = len(read_steps) > 1
    vary_time = len(time_points) > 1

    records: List[ExperimentRecord] = []
    for path, name in parsed:
        relative = path.relative_to(root).as_posix()
        try:
            condition, condition_2, replicate = plate.entry(name.well)
        except HierarchyError as error:
            errors.append({"source_relative": relative, "error": str(error)})
            continue

        timepoint = f"T{name.time_point:03d}" if vary_time else NO_TIMEPOINT
        read_label = f"R{name.read_step:02d}" if vary_read else None
        stem = cytation_stem(condition, condition_2, timepoint, read_label,
                             name.well, replicate, name.image_number)
        records.append(ExperimentRecord(
            source_relative=relative,
            source_name=path.name,
            condition=condition,
            condition_2=condition_2 or NO_CONDITION_2,
            timepoint=timepoint,
            subcondition=NO_SUBCONDITION,
            subsubcondition=read_label,
            subsubsubcondition=name.well if well_as_level else None,
            replicate=replicate,
            image_number=name.image_number,
            wavelength=name.channel,
            channel_index=str(name.channel_number),
            standardized_stem=stem,
            standardized_name=f"{stem}{path.suffix.lower()}",
            parse_source="gen5",
        ))
    return records, errors


def well_of(record: ExperimentRecord) -> str:
    """Recover the well from a Cytation record's saved name."""
    match = re.search(r"_([A-Z]{1,2}\d{1,2})_rep\d+_\d+$", record.standardized_stem)
    return match.group(1) if match else ""


def wells_with_images(records: Iterable[ExperimentRecord],
                      errors: Iterable[Mapping[str, str]], channels: Sequence[str],
                      plate_format: int) -> List[str]:
    """Every well that has at least one image, mapped or not."""
    found = set()
    for record in records:
        well = well_of(record)
        if well:
            found.add(well)
    for error in errors:
        stem = Path(str(error.get("source_relative", ""))).stem
        try:
            found.add(parse_gen5_name(stem, channels, plate_format).well)
        except HierarchyError:
            continue
    order = {well: index for index, well in enumerate(plate_wells(plate_format))}
    return sorted(found, key=lambda well: order.get(well, 10 ** 6))
