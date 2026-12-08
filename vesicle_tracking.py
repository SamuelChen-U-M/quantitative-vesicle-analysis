#!/usr/bin/env python3
"""Timelapse mode: follow the same vesicles from one time point to the next.

Timelapse data is laid out as one folder per time point, and the same file name
in every time-point folder is the same field of view (stage position). Step 1
turns that into ordinary records whose ``timepoint`` is the folder name; Steps 2
to 4 segment and measure every time point exactly as they would any other image.
This module only adds what those steps cannot know: which mask label at one
time point is the same vesicle as which label at the next.

How the matching works, per field of view
-----------------------------------------
1. **Whole-image drift.** Between consecutive time points the stage or the
   sample can shift as a whole. Three estimates are tried - no shift, image
   phase correlation of the segmentation images, and the median displacement of
   nearest vesicles - and the one that leaves the vesicles closest to their
   previous positions is kept. Every position is then expressed in the first
   time point's coordinates, so drift never looks like vesicle motion.
2. **Frame-to-frame linking.** Every open track is matched to at most one
   vesicle in the next time point by the Hungarian algorithm (optimal one-to-one
   assignment). The cost is the drift-corrected distance in units of the allowed
   displacement, plus a penalty for a change in area and for a skipped time
   point. Pairs further apart than the allowed displacement are never linked.
3. **Gaps.** A track that found no partner stays open for ``max_gap`` further
   time points, so a vesicle that is missing once (out of focus, mis-segmented)
   is picked up again rather than split into two tracks.
4. **Flags for review.** Each link records why it might be wrong: a skipped
   time point (``gap``), a jump larger than a fraction of the radius
   (``large_jump``), an area change (``size_change``), little overlap of the two
   masks (``low_overlap``), or a near-tie with another candidate
   (``ambiguous``). Tracks missing from some time points are ``incomplete``.

Corrections made in the review screens are applied by :class:`TrackSet` and
saved with the automatic result in ``tracking_review.json``; that file is the
source of truth, and ``vesicle_tracks.csv`` is written beside it for reading.
Nothing in Steps 1 to 6 reads either file.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from experiment_metadata import (
    NO_CONDITION,
    NO_CONDITION_2,
    NO_SUBCONDITION,
    NO_TIMEPOINT,
    load_manifest,
    natural_key,
)
from vesicle_io import (
    SUPPORTED_IMAGE_EXTENSIONS,
    list_masks,
    load_mask,
    load_signal_plane,
    read_array,
    standardized_stem_from_mask,
)

TRACKING_VERSION = 1
REVIEW_FILE = "tracking_review.json"
TRACKS_CSV = "vesicle_tracks.csv"
DRIFT_CSV = "frame_drift.csv"

STATUS_UNREVIEWED = "unreviewed"
STATUS_ACCEPTED = "accepted"
STATUS_EXCLUDED = "excluded"
STATUSES = (STATUS_UNREVIEWED, STATUS_ACCEPTED, STATUS_EXCLUDED)

#: Flags that put a track at the top of the review list.
REVIEW_FLAGS = ("ambiguous", "large_jump", "size_change", "low_overlap", "gap",
                "incomplete", "single")
FLAG_HELP = {
    "ambiguous": "Another vesicle was almost as good a match.",
    "large_jump": "Moved further than the jump limit (a fraction of its radius) "
                  "after drift correction.",
    "size_change": "Area changed by more than the size tolerance.",
    "low_overlap": "The two masks barely overlap after drift correction.",
    "gap": "Missing at one or more time points between two detections.",
    "incomplete": "Not found at every time point of its field.",
    "single": "Found at one time point only.",
    "edited": "A link was set by hand.",
}

#: Record fields that identify a field of view: everything except the time point.
FIELD_LEVELS = ("condition", "condition_2", "subcondition", "subsubcondition",
                "subsubsubcondition", "replicate", "image_number")
FIELD_LEVEL_COLUMNS = ("condition", "condition_2", "subcondition", "sub_2", "sub_3",
                       "replicate", "image_number")
_PLACEHOLDERS = {NO_CONDITION, NO_CONDITION_2, NO_SUBCONDITION, NO_TIMEPOINT, "", "None"}

DetKey = Tuple[int, int, int]  # (field_id, time index, mask label)


# --------------------------------------------------------------------------
# Time-point labels
# --------------------------------------------------------------------------

_TIME_UNITS = {
    "s": 1 / 60, "sec": 1 / 60, "secs": 1 / 60, "second": 1 / 60, "seconds": 1 / 60,
    "m": 1.0, "min": 1.0, "mins": 1.0, "minute": 1.0, "minutes": 1.0,
    "h": 60.0, "hr": 60.0, "hrs": 60.0, "hour": 60.0, "hours": 60.0,
    "d": 1440.0, "day": 1440.0, "days": 1440.0,
}
_TIME_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*(seconds|second|secs|sec|s|minutes|minute|mins|min|m|"
    r"hours|hour|hrs|hr|h|days|day|d)(?![a-z])",
    re.IGNORECASE,
)


def parse_time_value(label: object) -> Optional[float]:
    """Minutes encoded in a time-point label such as ``5min``, ``1.5 hr`` or ``30s``.

    Returns ``None`` when the label carries no number with a unit (``T1``,
    ``Initial``), in which case time points are spaced evenly instead.
    """
    match = _TIME_PATTERN.search(str(label or ""))
    if not match:
        return None
    return float(match.group(1)) * _TIME_UNITS[match.group(2).casefold()]


def time_axis(timepoints: Sequence[str]) -> Tuple[List[float], str, bool]:
    """Return ``(x values, axis label, actual_times)`` for ordered time points.

    Real times are used only when every label parses; one unreadable label would
    otherwise put that point in an arbitrary place.
    """
    minutes = [parse_time_value(label) for label in timepoints]
    if timepoints and all(value is not None for value in minutes):
        if max(minutes) >= 180:
            return [value / 60.0 for value in minutes], "Time (h)", True
        return list(minutes), "Time (min)", True
    return [float(index) for index in range(len(timepoints))], "Time point", False


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------

@dataclass
class TrackingParams:
    micron_per_pixel: float = 0.233
    #: Largest drift-corrected move allowed between consecutive time points.
    max_displacement_um: float = 5.0
    #: How many time points a vesicle may be missing and still be re-linked.
    max_gap: int = 1
    correct_drift: bool = True
    #: Flag a link when the move exceeds this fraction of the vesicle's radius.
    jump_fraction: float = 0.5
    #: Flag a link when the area changes by more than this fraction.
    size_tolerance: float = 0.25
    #: Flag a consecutive link when the masks' intersection-over-union is lower.
    min_overlap: float = 0.3
    #: Flag a link as ambiguous when an alternative costs less than this much more.
    ambiguity_margin: float = 0.15

    @property
    def max_displacement_px(self) -> float:
        return float(self.max_displacement_um) / max(float(self.micron_per_pixel), 1e-9)

    @classmethod
    def from_dict(cls, values: Optional[Mapping]) -> "TrackingParams":
        known = {name for name in cls.__dataclass_fields__}
        return cls(**{key: value for key, value in (values or {}).items() if key in known})


@dataclass
class Frame:
    t: int
    timepoint: str
    stem: str
    mask_file: str
    image_file: str = ""
    #: Content displacement from the previous frame of this field, in pixels.
    drift_dy: float = 0.0
    drift_dx: float = 0.0
    #: Cumulative displacement from the field's first frame.
    offset_dy: float = 0.0
    offset_dx: float = 0.0
    drift_method: str = "first frame"


@dataclass
class FieldInfo:
    field_id: int
    key: Tuple
    label: str
    frames: Dict[int, Frame] = field(default_factory=dict)

    def level_values(self) -> Dict[str, object]:
        return dict(zip(FIELD_LEVEL_COLUMNS, self.key))


@dataclass
class Detection:
    field_id: int
    t: int
    label: int
    y: float
    x: float
    area: float
    radius: float
    bbox: Tuple[int, int, int, int]

    @property
    def key(self) -> DetKey:
        return (self.field_id, self.t, self.label)


def _value(record: object, name: str):
    """A record field, from a manifest dict or an ``ExperimentRecord``."""
    if isinstance(record, Mapping):
        return record.get(name)
    return getattr(record, name, None)


def field_key(record: object) -> Tuple:
    return tuple(_value(record, level) for level in FIELD_LEVELS)


def field_label(key: Sequence) -> str:
    """Readable name for a field of view, leaving out unused levels."""
    condition, condition_2, sub, sub_2, sub_3, replicate, image = (list(key) + [None] * 7)[:7]
    parts = [str(value) for value in (condition, condition_2, sub, sub_2, sub_3)
             if value is not None and str(value) not in _PLACEHOLDERS]
    if replicate not in (None, ""):
        parts.append(f"rep{replicate}")
    if image not in (None, ""):
        parts.append(f"image {image}")
    return " | ".join(parts) or "field"


def timelapse_coverage(records: Iterable[object], wavelength: str = "") -> dict:
    """What Step 1 reports in timelapse mode, before anything is copied.

    Returns the ordered time points, the number of fields of view, the fields
    missing from some time point (``[(field, [missing time points])]``), and
    images that sit directly in the data folder rather than in a time-point
    folder (``loose``).
    """
    wanted = str(wavelength or "").casefold()
    chosen = [r for r in records
              if not wanted or str(_value(r, "wavelength")).casefold() == wanted]
    loose = [str(_value(r, "source_relative")) for r in chosen
             if str(_value(r, "timepoint") or NO_TIMEPOINT) == NO_TIMEPOINT]
    timed = [r for r in chosen if str(_value(r, "timepoint") or NO_TIMEPOINT) != NO_TIMEPOINT]
    timepoints = sorted({str(_value(r, "timepoint")) for r in timed}, key=natural_key)
    seen: Dict[Tuple, set] = {}
    for record in timed:
        seen.setdefault(field_key(record), set()).add(str(_value(record, "timepoint")))
    incomplete = [
        (field_label(key), [tp for tp in timepoints if tp not in present])
        for key, present in sorted(seen.items(), key=lambda item: tuple(natural_key(v) for v in item[0]))
        if len(present) < len(timepoints)
    ]
    return {"timepoints": timepoints, "n_fields": len(seen), "incomplete": incomplete,
            "loose": loose}


def detections_from_labels(labels: np.ndarray, field_id: int, t: int) -> List[Detection]:
    """One detection per mask label: centroid, area, equivalent radius, bounding box."""
    labels = np.asarray(labels)
    ids = np.unique(labels)
    ids = ids[ids > 0]
    if ids.size == 0:
        return []
    areas = ndimage.sum_labels(np.ones_like(labels, dtype=float), labels, ids)
    centres = ndimage.center_of_mass(np.ones_like(labels, dtype=float), labels, ids)
    slices = ndimage.find_objects(labels.astype(np.int64))
    detections = []
    for label, area, (cy, cx) in zip(ids, areas, centres):
        box = slices[int(label) - 1]
        bbox = (box[0].start, box[1].start, box[0].stop, box[1].stop) if box else (0, 0, 0, 0)
        detections.append(Detection(
            field_id, t, int(label), float(cy), float(cx), float(area),
            float(math.sqrt(area / math.pi)), tuple(int(v) for v in bbox),
        ))
    return detections


def display_plane(path: Path) -> np.ndarray:
    """A 2-D float plane for display and registration (max projection of stacks)."""
    return load_signal_plane(read_array(Path(path)), projection="max", source=str(path))


# --------------------------------------------------------------------------
# Drift between consecutive time points
# --------------------------------------------------------------------------

def _points(detections: Sequence[Detection]) -> np.ndarray:
    return np.array([[d.y, d.x] for d in detections], dtype=float).reshape(-1, 2)


def shift_residual(previous: np.ndarray, current: np.ndarray, shift: Sequence[float]) -> float:
    """Median distance from each current vesicle, moved back by ``shift``, to the
    nearest previous vesicle. Lower means the shift explains the motion better."""
    if len(previous) == 0 or len(current) == 0:
        return float("inf")
    distances, _ = cKDTree(previous).query(current - np.asarray(shift, dtype=float))
    return float(np.median(distances))


def shift_from_points(previous: np.ndarray, current: np.ndarray,
                      start: Sequence[float] = (0.0, 0.0), iterations: int = 6) -> Tuple[float, float]:
    """Global displacement as the median offset between nearest vesicles, refined."""
    shift = np.asarray(start, dtype=float)
    if len(previous) == 0 or len(current) == 0:
        return float(shift[0]), float(shift[1])
    tree = cKDTree(previous)
    for _ in range(iterations):
        _, index = tree.query(current - shift)
        new = np.median(current - previous[index], axis=0)
        if np.allclose(new, shift, atol=0.05):
            shift = new
            break
        shift = new
    return float(shift[0]), float(shift[1])


def shift_from_images(previous: np.ndarray, current: np.ndarray) -> Optional[Tuple[float, float]]:
    """Content displacement from ``previous`` to ``current`` by phase correlation."""
    try:
        from skimage.registration import phase_cross_correlation
    except ImportError:  # pragma: no cover - scikit-image is a hard requirement
        return None
    if previous.shape != current.shape:
        return None
    reference = np.nan_to_num(previous - np.nanmedian(previous))
    moving = np.nan_to_num(current - np.nanmedian(current))
    if not np.any(reference) or not np.any(moving):
        return None
    shift, _error, _phase = phase_cross_correlation(reference, moving, upsample_factor=10)
    # ``shift`` registers ``current`` onto ``previous``; the content moved by -shift.
    return float(-shift[0]), float(-shift[1])


def estimate_drift(previous: Sequence[Detection], current: Sequence[Detection],
                   previous_image: Optional[np.ndarray] = None,
                   current_image: Optional[np.ndarray] = None) -> Tuple[float, float, str]:
    """Pick the shift (none, image, or vesicle positions) that fits best."""
    prev_pts, cur_pts = _points(previous), _points(current)
    candidates = [("none", (0.0, 0.0))]
    if previous_image is not None and current_image is not None:
        image_shift = shift_from_images(previous_image, current_image)
        if image_shift is not None:
            candidates.append(("image", image_shift))
    for _name, start in list(candidates):
        candidates.append(("vesicles", shift_from_points(prev_pts, cur_pts, start)))
    if len(prev_pts) == 0 or len(cur_pts) == 0:
        name, shift = candidates[1] if len(candidates) > 1 and candidates[1][0] == "image" else candidates[0]
        return shift[0], shift[1], name
    best_name, best_shift = candidates[0]
    best_score = shift_residual(prev_pts, cur_pts, best_shift)
    for name, shift in candidates[1:]:
        score = shift_residual(prev_pts, cur_pts, shift)
        # A shift has to beat "no shift" by a margin to be believed, so that
        # noise in a still field is not turned into drift.
        if score < best_score - 0.25:
            best_name, best_shift, best_score = name, shift, score
    return float(best_shift[0]), float(best_shift[1]), best_name


def overlap_iou(previous_labels: np.ndarray, current_labels: np.ndarray,
                shift: Sequence[float]) -> Dict[Tuple[int, int], float]:
    """Intersection-over-union for every overlapping (previous, current) label pair,
    after moving the previous mask by the frame's drift."""
    previous_labels = np.asarray(previous_labels).astype(np.int64)
    current_labels = np.asarray(current_labels).astype(np.int64)
    if previous_labels.shape != current_labels.shape:
        return {}
    dy, dx = (int(round(value)) for value in shift)
    moved = ndimage.shift(previous_labels, (dy, dx), order=0, mode="constant", cval=0)
    both = (moved > 0) & (current_labels > 0)
    if not np.any(both):
        return {}
    width = int(current_labels.max()) + 1
    codes, counts = np.unique(moved[both] * width + current_labels[both], return_counts=True)
    previous_area = np.bincount(previous_labels.ravel())
    current_area = np.bincount(current_labels.ravel())
    result = {}
    for code, intersection in zip(codes, counts):
        a, b = int(code // width), int(code % width)
        union = previous_area[a] + current_area[b] - intersection
        result[(a, b)] = float(intersection / union) if union else 0.0
    return result


# --------------------------------------------------------------------------
# Finding the frames
# --------------------------------------------------------------------------

def discover_frames(manifest_path: Path, mask_dir: Path, image_dir: Optional[Path] = None,
                    segmentation_wavelength: str = "") -> Tuple[List[FieldInfo], List[str], List[str]]:
    """Group the masks by field of view and order each field's time points.

    Returns ``(fields, timepoints, problems)``. ``problems`` are readable
    sentences about anything skipped; they never stop the run.
    """
    payload = load_manifest(Path(manifest_path))
    wavelength = str(segmentation_wavelength or payload.get("segmentation_wavelength", "")).casefold()
    records = [r for r in payload["records"] if str(r.get("wavelength", "")).casefold() == wavelength]
    if not records:
        records = list(payload["records"])
    by_stem: Dict[str, Mapping] = {}
    for record in records:
        by_stem.setdefault(str(record["standardized_stem"]).casefold(), record)

    problems: List[str] = []
    timepoints = sorted({str(r.get("timepoint", NO_TIMEPOINT)) for r in by_stem.values()},
                        key=natural_key)
    if NO_TIMEPOINT in timepoints:
        problems.append("Some images are not inside a time-point folder; they are left out of tracking.")
        timepoints = [tp for tp in timepoints if tp != NO_TIMEPOINT]
    index_of = {tp: index for index, tp in enumerate(timepoints)}

    images: Dict[str, Path] = {}
    if image_dir and Path(image_dir).is_dir():
        for path in sorted(Path(image_dir).iterdir()):
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
                images.setdefault(path.stem.casefold(), path)

    fields: Dict[Tuple, FieldInfo] = {}
    unmatched = []
    for mask_path in list_masks(Path(mask_dir)):
        stem = standardized_stem_from_mask(mask_path.name)
        record = by_stem.get(stem.casefold())
        if record is None:
            unmatched.append(mask_path.name)
            continue
        timepoint = str(record.get("timepoint", NO_TIMEPOINT))
        if timepoint not in index_of:
            continue
        key = field_key(record)
        info = fields.setdefault(key, FieldInfo(0, key, field_label(key)))
        t = index_of[timepoint]
        if t in info.frames:
            problems.append(f"Two masks for {info.label} at {timepoint}; kept {info.frames[t].mask_file}.")
            continue
        image = images.get(stem.casefold())
        info.frames[t] = Frame(t, timepoint, stem, mask_path.name, image.name if image else "")
    if unmatched:
        problems.append(f"{len(unmatched)} mask file(s) have no Step 1 record and were ignored "
                        f"(e.g. {unmatched[0]}).")

    ordered = sorted(fields.values(), key=lambda f: tuple(natural_key(v) for v in f.key))
    for field_id, info in enumerate(ordered, start=1):
        info.field_id = field_id
        missing = [timepoints[t] for t in range(len(timepoints)) if t not in info.frames]
        if missing:
            problems.append(f"{info.label}: no mask at {', '.join(missing)}.")
    single = [f.label for f in ordered if len(f.frames) < 2]
    if single:
        problems.append(f"{len(single)} field(s) have only one time point, so nothing can be tracked "
                        f"there (e.g. {single[0]}).")
    if len(timepoints) < 2:
        problems.append("Fewer than two time points were found; check that Step 1 ran in timelapse mode.")
    return ordered, timepoints, problems


# --------------------------------------------------------------------------
# The track set: automatic result plus the user's corrections
# --------------------------------------------------------------------------

class TrackSet:
    """All tracks of one experiment, with review status and an undo history."""

    def __init__(self, fields: Sequence[FieldInfo], timepoints: Sequence[str],
                 params: TrackingParams, sources: Optional[Mapping[str, str]] = None):
        self.fields: Dict[int, FieldInfo] = {f.field_id: f for f in fields}
        self.timepoints: List[str] = list(timepoints)
        self.params = params
        self.sources: Dict[str, str] = dict(sources or {})
        self.detections: Dict[DetKey, Detection] = {}
        self.track_of: Dict[DetKey, int] = {}
        self.status: Dict[int, str] = {}
        self.manual: set = set()
        self.ambiguous: set = set()
        self.pair_iou: Dict[Tuple[DetKey, DetKey], float] = {}
        self.problems: List[str] = []
        self.edit_log: List[dict] = []
        self.next_id = 1
        self._history: List[tuple] = []
        self._tracks_cache: Optional[Dict[int, List[DetKey]]] = None
        self._frame_cache: Optional[Dict[Tuple[int, int], List[Detection]]] = None
        self.created_utc = datetime.now(timezone.utc).isoformat()

    def touch(self) -> None:
        """Forget cached groupings after ``track_of`` or ``detections`` change."""
        self._tracks_cache = None
        self._frame_cache = None

    # ---- reading ----------------------------------------------------------

    def tracks(self) -> Dict[int, List[DetKey]]:
        """Track id -> its detections in time order (cached; do not modify)."""
        if self._tracks_cache is None:
            result: Dict[int, List[DetKey]] = {}
            for key, track_id in self.track_of.items():
                result.setdefault(track_id, []).append(key)
            for keys in result.values():
                keys.sort(key=lambda k: k[1])
            self._tracks_cache = dict(sorted(result.items()))
        return self._tracks_cache

    def track_keys(self, track_id: int) -> List[DetKey]:
        return list(self.tracks().get(track_id, []))

    def track_field(self, track_id: int) -> Optional[int]:
        keys = self.track_keys(track_id)
        return keys[0][0] if keys else None

    def key_at(self, track_id: int, t: int) -> Optional[DetKey]:
        for key in self.track_keys(track_id):
            if key[1] == t:
                return key
        return None

    def field_detections(self, field_id: int, t: int) -> List[Detection]:
        if self._frame_cache is None:
            cache: Dict[Tuple[int, int], List[Detection]] = {}
            for key, det in self.detections.items():
                cache.setdefault((key[0], key[1]), []).append(det)
            self._frame_cache = cache
        return list(self._frame_cache.get((field_id, t), []))

    def field_track_ids(self, field_id: int) -> List[int]:
        return [tid for tid, keys in self.tracks().items() if keys[0][0] == field_id]

    def ref_position(self, key: DetKey) -> Tuple[float, float]:
        """Position in the field's first-frame coordinates (drift removed)."""
        det = self.detections[key]
        frame = self.fields[key[0]].frames[key[1]]
        return det.y - frame.offset_dy, det.x - frame.offset_dx

    def predicted_position(self, track_id: int, t: int) -> Optional[Tuple[float, float]]:
        """Where this track's vesicle would be at ``t`` (nearest detection, plus drift)."""
        keys = self.track_keys(track_id)
        if not keys:
            return None
        nearest = min(keys, key=lambda k: (abs(k[1] - t), k[1]))
        y, x = self.ref_position(nearest)
        frame = self.fields[keys[0][0]].frames.get(t)
        if frame is None:
            return y, x
        return y + frame.offset_dy, x + frame.offset_dx

    def skipped_frames(self, field_id: int, t_from: int, t_to: int) -> int:
        frames = self.fields[field_id].frames
        return sum(1 for t in frames if t_from < t < t_to)

    def link_metrics(self, previous: DetKey, current: DetKey) -> dict:
        a, b = self.detections[previous], self.detections[current]
        ay, ax = self.ref_position(previous)
        by, bx = self.ref_position(current)
        displacement = math.hypot(by - ay, bx - ax)
        ratio = b.area / a.area if a.area else float("nan")
        iou = self.pair_iou.get((previous, current), float("nan"))
        skipped = self.skipped_frames(previous[0], previous[1], current[1])
        flags = []
        if skipped:
            flags.append("gap")
        radius = 0.5 * (a.radius + b.radius)
        if radius and displacement > self.params.jump_fraction * radius:
            flags.append("large_jump")
        if math.isfinite(ratio) and ratio > 0 and max(ratio, 1 / ratio) - 1 > self.params.size_tolerance:
            flags.append("size_change")
        if math.isfinite(iou) and iou < self.params.min_overlap:
            flags.append("low_overlap")
        if current in self.manual:
            flags.append("edited")
        elif current in self.ambiguous:
            flags.append("ambiguous")
        return {
            "link_from_t": previous[1], "link_from_label": previous[2],
            "displacement_px": displacement,
            "displacement_um": displacement * self.params.micron_per_pixel,
            "area_ratio": ratio, "iou": iou, "skipped": skipped, "flags": flags,
        }

    def track_flags(self, track_id: int) -> List[str]:
        keys = self.track_keys(track_id)
        flags: List[str] = []
        for previous, current in zip(keys, keys[1:]):
            for flag in self.link_metrics(previous, current)["flags"]:
                if flag not in flags:
                    flags.append(flag)
        if keys:
            if len(keys) == 1:
                flags.append("single")
            elif len(keys) < len(self.fields[keys[0][0]].frames):
                flags.append("incomplete")
        return [flag for flag in REVIEW_FLAGS + ("edited",) if flag in flags]

    def needs_review(self, track_id: int) -> bool:
        return any(flag in REVIEW_FLAGS for flag in self.track_flags(track_id))

    def track_summaries(self) -> List[dict]:
        """One row per track, flagged and unreviewed tracks first."""
        rows = []
        for track_id, keys in self.tracks().items():
            info = self.fields[keys[0][0]]
            flags = self.track_flags(track_id)
            rows.append({
                "track_id": track_id, "field_id": info.field_id, "field": info.label,
                "n_present": len(keys), "n_frames": len(info.frames),
                "first_t": keys[0][1], "last_t": keys[-1][1],
                "flags": flags, "status": self.status.get(track_id, STATUS_UNREVIEWED),
            })
        status_order = {STATUS_UNREVIEWED: 0, STATUS_ACCEPTED: 1, STATUS_EXCLUDED: 2}
        rows.sort(key=lambda r: (
            status_order.get(r["status"], 0),
            -sum(1 for f in r["flags"] if f in REVIEW_FLAGS),
            r["field_id"], r["first_t"], r["track_id"],
        ))
        return rows

    def counts(self) -> dict:
        summaries = self.track_summaries()
        return {
            "tracks": len(summaries),
            "flagged": sum(1 for r in summaries if any(f in REVIEW_FLAGS for f in r["flags"])),
            "accepted": sum(1 for r in summaries if r["status"] == STATUS_ACCEPTED),
            "excluded": sum(1 for r in summaries if r["status"] == STATUS_EXCLUDED),
            "complete": sum(1 for r in summaries if r["n_present"] == r["n_frames"]),
        }

    # ---- editing ----------------------------------------------------------

    def _snapshot(self):
        self._history.append((dict(self.track_of), dict(self.status), set(self.manual),
                              self.next_id, len(self.edit_log)))
        del self._history[:-100]

    def can_undo(self) -> bool:
        return bool(self._history)

    def undo(self) -> bool:
        if not self._history:
            return False
        self.track_of, self.status, self.manual, self.next_id, log_length = self._history.pop()
        del self.edit_log[log_length:]
        self.touch()
        return True

    def _new_track(self, status: str = STATUS_UNREVIEWED) -> int:
        track_id = self.next_id
        self.next_id += 1
        self.status[track_id] = status
        return track_id

    def _tidy(self):
        self.touch()
        live = set(self.track_of.values())
        for track_id in [t for t in self.status if t not in live]:
            del self.status[track_id]

    def _log(self, action: str, **details):
        self.edit_log.append({"action": action, "utc": datetime.now(timezone.utc).isoformat(),
                              **details})

    def _require(self, key: DetKey) -> None:
        if key not in self.detections:
            raise KeyError(f"No vesicle {key[2]} at time index {key[1]} in field {key[0]}")

    def assign(self, track_id: int, t: int, label: Optional[int]) -> None:
        """Make ``label`` this track's vesicle at time ``t`` only.

        The track's previous vesicle at ``t`` (if any) becomes a track of its
        own; the chosen vesicle leaves whatever track it was in. ``label=None``
        means "no match here": the track simply has no vesicle at ``t``.
        """
        field_id = self.track_field(track_id)
        if field_id is None:
            raise KeyError(f"Track {track_id} does not exist")
        current = self.key_at(track_id, t)
        target = None if label is None else (field_id, t, int(label))
        if target is not None:
            self._require(target)
            if self.track_of.get(target) == track_id:
                return
        if target is None and current is None:
            return
        self._snapshot()
        if current is not None:
            self.track_of[current] = self._new_track()
            self.manual.discard(current)
        if target is not None:
            self.track_of[target] = track_id
            self.manual.add(target)
        self._tidy()
        self._log("assign", track=track_id, t=t, timepoint=self.timepoints[t], label=label)

    def relink(self, track_id: int, t: int, label: Optional[int]) -> None:
        """Follow ``label`` from time ``t`` onward instead of the current partner.

        The two tracks swap their futures from ``t``: this track keeps its own
        past and takes the chosen vesicle's track from ``t`` on, and that track
        takes this one's old future. This is how a swapped identity is fixed in
        one click, and also how two pieces of one vesicle's track are joined.
        ``label=None`` ends the track before ``t``; its future becomes a new track.
        """
        field_id = self.track_field(track_id)
        if field_id is None:
            raise KeyError(f"Track {track_id} does not exist")
        own_future = [k for k in self.track_keys(track_id) if k[1] >= t]
        if label is None:
            if not own_future or len(own_future) == len(self.track_keys(track_id)):
                return
            self._snapshot()
            new = self._new_track()
            for key in own_future:
                self.track_of[key] = new
            self._tidy()
            self._log("break", track=track_id, t=t, timepoint=self.timepoints[t])
            return
        target = (field_id, t, int(label))
        self._require(target)
        other = self.track_of[target]
        if other == track_id:
            return
        self._snapshot()
        other_future = [k for k in self.track_keys(other) if k[1] >= t]
        for key in other_future:
            self.track_of[key] = track_id
        for key in own_future:
            self.track_of[key] = other
        self.manual.add(target)
        self._tidy()
        self._log("relink", track=track_id, t=t, timepoint=self.timepoints[t], label=label,
                  other_track=other)

    def set_status(self, track_ids: Iterable[int], status: str) -> None:
        if status not in STATUSES:
            raise ValueError(f"Unknown status {status!r}")
        changed = [t for t in track_ids if t in self.status and self.status[t] != status]
        if not changed:
            return
        self._snapshot()
        for track_id in changed:
            self.status[track_id] = status
        self._log("status", tracks=changed, status=status)

    def accept_unflagged(self, field_id: Optional[int] = None) -> int:
        """Accept every unreviewed track that carries no review flag."""
        chosen = [r["track_id"] for r in self.track_summaries()
                  if r["status"] == STATUS_UNREVIEWED
                  and (field_id is None or r["field_id"] == field_id)
                  and not any(f in REVIEW_FLAGS for f in r["flags"])]
        self.set_status(chosen, STATUS_ACCEPTED)
        return len(chosen)

    # ---- saving -----------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "tracking_version": TRACKING_VERSION,
            "created_utc": self.created_utc,
            "saved_utc": datetime.now(timezone.utc).isoformat(),
            "sources": self.sources,
            "params": asdict(self.params),
            "timepoints": self.timepoints,
            "fields": [{
                "field_id": f.field_id, "key": list(f.key), "label": f.label,
                "frames": [asdict(frame) for _, frame in sorted(f.frames.items())],
            } for f in self.fields.values()],
            "detections": [[d.field_id, d.t, d.label, d.y, d.x, d.area, d.radius, list(d.bbox),
                            self.track_of[d.key]] for d in self.detections.values()],
            "status": {str(k): v for k, v in self.status.items()},
            "manual": [list(k) for k in sorted(self.manual)],
            "ambiguous": [list(k) for k in sorted(self.ambiguous)],
            "pair_iou": [[list(a), list(b), v] for (a, b), v in self.pair_iou.items()],
            "next_id": self.next_id,
            "problems": self.problems,
            "edit_log": self.edit_log,
        }

    @classmethod
    def from_dict(cls, payload: Mapping) -> "TrackSet":
        if payload.get("tracking_version") != TRACKING_VERSION:
            raise ValueError("Unsupported tracking file version")
        fields = []
        for entry in payload["fields"]:
            info = FieldInfo(int(entry["field_id"]), tuple(entry["key"]), str(entry["label"]))
            for frame in entry["frames"]:
                info.frames[int(frame["t"])] = Frame(**frame)
            fields.append(info)
        trackset = cls(fields, payload["timepoints"], TrackingParams.from_dict(payload.get("params")),
                       payload.get("sources"))
        trackset.created_utc = payload.get("created_utc", trackset.created_utc)
        for field_id, t, label, y, x, area, radius, bbox, track_id in payload["detections"]:
            det = Detection(int(field_id), int(t), int(label), float(y), float(x), float(area),
                            float(radius), tuple(int(v) for v in bbox))
            trackset.detections[det.key] = det
            trackset.track_of[det.key] = int(track_id)
        trackset.status = {int(k): str(v) for k, v in payload.get("status", {}).items()}
        for track_id in set(trackset.track_of.values()):
            trackset.status.setdefault(track_id, STATUS_UNREVIEWED)
        trackset.manual = {tuple(k) for k in payload.get("manual", [])}
        trackset.ambiguous = {tuple(k) for k in payload.get("ambiguous", [])}
        trackset.pair_iou = {(tuple(a), tuple(b)): float(v) for a, b, v in payload.get("pair_iou", [])}
        trackset.next_id = int(payload.get("next_id", max(trackset.status, default=0) + 1))
        trackset.problems = list(payload.get("problems", []))
        trackset.edit_log = list(payload.get("edit_log", []))
        trackset.touch()
        return trackset

    def detection_rows(self) -> List[dict]:
        """One row per detection, for ``vesicle_tracks.csv``."""
        x_values, _label, _actual = time_axis(self.timepoints)
        rows = []
        flags_cache = {tid: self.track_flags(tid) for tid in set(self.track_of.values())}
        for track_id, keys in self.tracks().items():
            info = self.fields[keys[0][0]]
            previous = None
            for key in keys:
                det = self.detections[key]
                frame = info.frames[key[1]]
                ref_y, ref_x = self.ref_position(key)
                link = self.link_metrics(previous, key) if previous else {}
                row = {
                    "track_id": track_id,
                    "track_status": self.status.get(track_id, STATUS_UNREVIEWED),
                    "track_flags": ";".join(flags_cache[track_id]),
                    "track_length": len(keys),
                    "field_timepoints": len(info.frames),
                    "field_id": info.field_id,
                    "field": info.label,
                    **{column: ("" if value is None else value)
                       for column, value in info.level_values().items()},
                    "t_index": key[1],
                    "timepoint": frame.timepoint,
                    "time_value": x_values[key[1]],
                    "vesicle_id": det.label,
                    "mask_file": frame.mask_file,
                    "image_stem": frame.stem,
                    "centroid_x_px": round(det.x, 3),
                    "centroid_y_px": round(det.y, 3),
                    "centroid_x_drift_corrected_px": round(ref_x, 3),
                    "centroid_y_drift_corrected_px": round(ref_y, 3),
                    "area_px": det.area,
                    "link_from_timepoint": self.timepoints[link["link_from_t"]] if link else "",
                    "link_displacement_um": round(link["displacement_um"], 4) if link else "",
                    "link_area_ratio": round(link["area_ratio"], 4) if link else "",
                    "link_iou": (round(link["iou"], 4)
                                 if link and math.isfinite(link["iou"]) else ""),
                    "link_flags": ";".join(link["flags"]) if link else "",
                }
                rows.append(row)
                previous = key
        return rows

    def save(self, out_dir: Path, tables: bool = True) -> Path:
        """Write ``tracking_review.json``; with ``tables`` also the two CSVs.

        The JSON is the source of truth and is cheap to write, so the review
        screens save it after every click. The CSVs are for reading and are
        rewritten when the review is completed (``tables=True``).
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / REVIEW_FILE
        temporary = path.with_suffix(".json.tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=1, ensure_ascii=False)
        temporary.replace(path)
        if not tables:
            return path
        write_csv(out_dir / TRACKS_CSV, self.detection_rows())
        drift_rows = []
        for info in self.fields.values():
            for t, frame in sorted(info.frames.items()):
                drift_rows.append({
                    "field_id": info.field_id, "field": info.label, "timepoint": frame.timepoint,
                    "mask_file": frame.mask_file, "method": frame.drift_method,
                    "drift_dy_px": round(frame.drift_dy, 3), "drift_dx_px": round(frame.drift_dx, 3),
                    "offset_dy_px": round(frame.offset_dy, 3), "offset_dx_px": round(frame.offset_dx, 3),
                })
        write_csv(out_dir / DRIFT_CSV, drift_rows)
        return path


def load_tracks(out_dir: Path) -> TrackSet:
    path = Path(out_dir)
    if path.is_dir():
        path = path / REVIEW_FILE
    with path.open("r", encoding="utf-8") as handle:
        return TrackSet.from_dict(json.load(handle))


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    names: List[str] = []
    for row in rows:
        for name in row:
            if name not in names:
                names.append(name)
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------------
# Automatic tracking
# --------------------------------------------------------------------------

def link_field(trackset: TrackSet, info: FieldInfo, by_t: Dict[int, List[Detection]]) -> None:
    """Link one field's detections frame to frame, allowing gaps."""
    params = trackset.params
    limit = max(params.max_displacement_px, 1e-6)
    open_tracks: List[dict] = []
    for t in sorted(info.frames):
        frame = info.frames[t]
        current = by_t.get(t, [])
        candidates = [
            track for track in open_tracks
            if trackset.skipped_frames(info.field_id, track["t"], t) <= params.max_gap
        ]
        assigned = set()
        if candidates and current:
            ref = np.array([[d.y - frame.offset_dy, d.x - frame.offset_dx] for d in current])
            cost = np.full((len(candidates), len(current)), np.inf)
            for i, track in enumerate(candidates):
                skipped = trackset.skipped_frames(info.field_id, track["t"], t)
                distance = np.hypot(ref[:, 0] - track["y"], ref[:, 1] - track["x"])
                areas = np.array([max(d.area, 1.0) for d in current])
                size = np.abs(np.log(areas / max(track["area"], 1.0)))
                row = distance / limit + 0.5 * size + 0.5 * skipped
                row[distance > limit * (1 + skipped)] = np.inf
                cost[i] = row
            finite = np.where(np.isfinite(cost), cost, 1e9)
            rows, cols = linear_sum_assignment(finite)
            for i, j in zip(rows, cols):
                if not np.isfinite(cost[i, j]):
                    continue
                track, det = candidates[i], current[j]
                trackset.track_of[det.key] = track["id"]
                assigned.add(j)
                # Near-tie: another vesicle for this track, or another track for
                # this vesicle, was almost as cheap.
                row_alt = np.delete(cost[i], j)
                col_alt = np.delete(cost[:, j], i)
                margin = params.ambiguity_margin
                if (row_alt.size and np.min(row_alt) - cost[i, j] < margin) or \
                        (col_alt.size and np.min(col_alt) - cost[i, j] < margin):
                    trackset.ambiguous.add(det.key)
                track.update(t=t, y=ref[j, 0], x=ref[j, 1], area=det.area, key=det.key)
        for j, det in enumerate(current):
            if j in assigned:
                continue
            track_id = trackset._new_track()
            trackset.track_of[det.key] = track_id
            open_tracks.append({"id": track_id, "t": t, "y": det.y - frame.offset_dy,
                                "x": det.x - frame.offset_dx, "area": det.area, "key": det.key})


def track_experiment(manifest_path: Path, mask_dir: Path, image_dir: Optional[Path] = None,
                     params: Optional[TrackingParams] = None,
                     progress: Optional[Callable[[int, int, str], None]] = None) -> TrackSet:
    """Run the automatic matching over every field of view."""
    params = params or TrackingParams()
    fields, timepoints, problems = discover_frames(manifest_path, mask_dir, image_dir)
    trackset = TrackSet(fields, timepoints, params, {
        "manifest": str(Path(manifest_path).resolve()),
        "mask_dir": str(Path(mask_dir).resolve()),
        "image_dir": str(Path(image_dir).resolve()) if image_dir else "",
    })
    trackset.problems = list(problems)
    for number, info in enumerate(fields, start=1):
        if progress:
            progress(number, len(fields), info.label)
        labels: Dict[int, np.ndarray] = {}
        by_t: Dict[int, List[Detection]] = {}
        images: Dict[int, Optional[np.ndarray]] = {}
        for t, frame in sorted(info.frames.items()):
            try:
                labels[t] = load_mask(Path(mask_dir) / frame.mask_file)
            except Exception as error:  # a broken mask must not stop the others
                trackset.problems.append(f"{frame.mask_file}: could not be read ({error}).")
                labels[t] = None
                by_t[t] = []
                continue
            by_t[t] = detections_from_labels(labels[t], info.field_id, t)
            for det in by_t[t]:
                trackset.detections[det.key] = det
            images[t] = None
            if params.correct_drift and image_dir and frame.image_file:
                try:
                    images[t] = display_plane(Path(image_dir) / frame.image_file)
                except Exception:
                    images[t] = None
        ordered = sorted(info.frames)
        for previous_t, t in zip(ordered, ordered[1:]):
            frame, previous = info.frames[t], info.frames[previous_t]
            if params.correct_drift:
                dy, dx, method = estimate_drift(by_t[previous_t], by_t[t],
                                                images.get(previous_t), images.get(t))
            else:
                dy, dx, method = 0.0, 0.0, "off"
            frame.drift_dy, frame.drift_dx, frame.drift_method = dy, dx, method
            frame.offset_dy, frame.offset_dx = previous.offset_dy + dy, previous.offset_dx + dx
            if labels.get(previous_t) is not None and labels.get(t) is not None:
                for (a, b), value in overlap_iou(labels[previous_t], labels[t], (dy, dx)).items():
                    trackset.pair_iou[((info.field_id, previous_t, a), (info.field_id, t, b))] = value
        link_field(trackset, info, by_t)
    for track_id in set(trackset.track_of.values()):
        trackset.status.setdefault(track_id, STATUS_UNREVIEWED)
    trackset.touch()
    return trackset


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", required=True, help="experiment_manifest.json from Step 1")
    parser.add_argument("--mask-dir", required=True, help="label masks reviewed in Step 3")
    parser.add_argument("--image-dir", default="", help="segmentation images, for drift estimation")
    parser.add_argument("--out-dir", required=True, help="where tracking_review.json is written")
    parser.add_argument("--micron-per-pixel", type=float, default=0.233)
    parser.add_argument("--max-displacement-um", type=float, default=5.0)
    parser.add_argument("--max-gap", type=int, default=1)
    parser.add_argument("--no-drift", action="store_true", help="do not correct whole-image drift")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing tracking_review.json (discards its corrections)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    if (out_dir / REVIEW_FILE).exists() and not args.overwrite:
        print(f"ERROR: {out_dir / REVIEW_FILE} exists; pass --overwrite to replace it "
              "and lose any corrections made in it.")
        return 2
    params = TrackingParams(
        micron_per_pixel=args.micron_per_pixel, max_displacement_um=args.max_displacement_um,
        max_gap=args.max_gap, correct_drift=not args.no_drift,
    )
    trackset = track_experiment(
        Path(args.manifest), Path(args.mask_dir), Path(args.image_dir) if args.image_dir else None,
        params, progress=lambda n, total, label: print(f"[{n}/{total}] {label}"),
    )
    for problem in trackset.problems:
        print(f"NOTE: {problem}")
    path = trackset.save(out_dir)
    counts = trackset.counts()
    print(f"{counts['tracks']} tracks over {len(trackset.timepoints)} time points; "
          f"{counts['complete']} complete, {counts['flagged']} flagged for review.")
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
