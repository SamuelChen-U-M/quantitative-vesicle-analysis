"""The two timelapse-mode steps, and the tab widget that hosts them.

* :class:`TrackingTab` ("4b. Track Vesicles") matches each vesicle across time
  points and offers two review screens - a filmstrip per vesicle and two time
  points side by side - where any match can be corrected by clicking.
* :class:`TimeCourseTab` ("7. Time Course") plots and exports each tracked
  vesicle's Step 4 measurements over time.

Both tabs are hidden unless timelapse mode is switched on in Step 1. The
matching, the corrections and every figure are done by the Qt-free modules
``vesicle_tracking``, ``tracking_render`` and ``vesicle_timecourse``; this file
only draws them and passes clicks through.
"""

from __future__ import annotations

import io
import math
import shutil
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFrame,
    QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar,
    QPushButton, QRadioButton, QScrollArea, QSpinBox, QTabWidget, QTableWidget,
    QTableWidgetItem, QTextEdit, QVBoxLayout, QWidget, QAbstractItemView, QHeaderView,
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap

import compute_ratio_summary as crs
import tracking_render as render
import vesicle_timecourse as timecourse
import vesicle_tracking as tracking
from vesicle_io import load_mask


# --------------------------------------------------------------------------
# The tab widget
# --------------------------------------------------------------------------

class PipelineTabWidget(QTabWidget):
    """Tab widget whose step numbers survive the timelapse tabs being inserted.

    Steps 1-5 move to the next step with ``setCurrentIndex(<step number>)``,
    numbered 0-5 as they always were. Inserting "4b. Track Vesicles" before
    Step 5 shifts the real tab positions, so this widget maps a step number to
    that step's page instead. In timelapse mode the Step 4 "Next" button lands
    on the tracking step first; otherwise every step behaves exactly as before.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._steps: List[QWidget] = []
        self._timelapse: Dict[str, QWidget] = {}
        self._timelapse_visible = False

    def register_steps(self, pages) -> None:
        self._steps = list(pages)

    def register_timelapse_pages(self, tracking: QWidget, time_course: QWidget) -> None:
        self._timelapse = {"tracking": tracking, "time_course": time_course}

    def step_page(self, step: int) -> Optional[QWidget]:
        return self._steps[step] if 0 <= step < len(self._steps) else None

    def timelapse_page(self, name: str) -> Optional[QWidget]:
        return self._timelapse.get(name)

    def timelapse_visible(self) -> bool:
        return self._timelapse_visible

    def set_timelapse_visible(self, visible: bool) -> None:
        self._timelapse_visible = bool(visible)
        for page in self._timelapse.values():
            index = self.indexOf(page)
            if index < 0:
                continue
            if not visible and self.currentIndex() == index:
                super().setCurrentIndex(self.indexOf(self._steps[0]) if self._steps else 0)
            self.setTabVisible(index, bool(visible))

    def show_page(self, page: Optional[QWidget]) -> None:
        index = self.indexOf(page) if page is not None else -1
        if index >= 0:
            super().setCurrentIndex(index)

    def show_step(self, step: int, detour: bool = True) -> None:
        """Show a step by its number; Step 4's Next detours via tracking in timelapse mode."""
        tracking_page = self._timelapse.get("tracking")
        if (detour and step == 4 and self._timelapse_visible and tracking_page is not None
                and self.currentWidget() is not tracking_page):
            self.show_page(tracking_page)
            return
        self.show_page(self.step_page(step))

    def setCurrentIndex(self, index: int) -> None:  # noqa: N802 - Qt name
        if self._steps and 0 <= index < len(self._steps):
            self.show_step(index)
        else:
            super().setCurrentIndex(index)

    def mark_page_complete(self, page: Optional[QWidget]) -> None:
        index = self.indexOf(page) if page is not None else -1
        if index < 0:
            return
        text = self.tabText(index)
        if not text.startswith("✓"):
            self.setTabText(index, f"✓ {text}")


def _pipeline_tabs(widget: QWidget) -> Optional[PipelineTabWidget]:
    parent = widget.parent()
    while parent is not None and not isinstance(parent, PipelineTabWidget):
        parent = parent.parent()
    return parent


# --------------------------------------------------------------------------
# Small widgets
# --------------------------------------------------------------------------

def _hint(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet("QLabel { color: #666; font-style: italic; }")
    return label


def _folder_row(caption: str, edit: QLineEdit, browse) -> QHBoxLayout:
    row = QHBoxLayout()
    row.addWidget(QLabel(caption))
    row.addWidget(edit)
    button = QPushButton("Browse...")
    button.clicked.connect(browse)
    row.addWidget(button)
    return row


def _optional_number(text: str) -> Optional[float]:
    text = str(text or "").strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


class ClickableImage(QLabel):
    """Shows an RGB array at a chosen scale and reports clicks in image pixels.

    ``annotations`` are drawn on top: ``{"x", "y", "text", "colour"}`` for a
    track number, plus ``"circle": radius`` for a predicted position.
    """

    clicked = pyqtSignal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scale = 1.0
        self._shape = (0, 0)
        self.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def set_rgb(self, rgb: np.ndarray, scale: float = 1.0, annotations=(), border=None) -> None:
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        height, width = rgb.shape[:2]
        self._shape = (height, width)
        self._scale = max(float(scale), 0.05)
        buffer = rgb.tobytes()  # QImage borrows this memory until .copy() detaches it
        image = QImage(buffer, width, height, 3 * width, QImage.Format.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(image).scaled(
            max(1, int(round(width * self._scale))), max(1, int(round(height * self._scale))),
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.FastTransformation if self._scale >= 1
            else Qt.TransformationMode.SmoothTransformation,
        )
        if annotations or border:
            painter = QPainter(pixmap)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            font = QFont()
            font.setPointSize(9)
            font.setBold(True)
            painter.setFont(font)
            for note in annotations:
                x, y = note["x"] * self._scale, note["y"] * self._scale
                colour = QColor(*note.get("colour", (255, 255, 255)))
                if note.get("circle"):
                    radius = note["circle"] * self._scale
                    painter.setPen(QPen(colour, 2, Qt.PenStyle.DashLine))
                    painter.drawEllipse(int(x - radius), int(y - radius),
                                        int(2 * radius), int(2 * radius))
                text = note.get("text", "")
                if text:
                    painter.setPen(QPen(QColor(0, 0, 0)))
                    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        painter.drawText(int(x) + dx, int(y) + dy, text)
                    painter.setPen(QPen(colour))
                    painter.drawText(int(x), int(y), text)
            if border:
                painter.setPen(QPen(QColor(*border), 4))
                painter.drawRect(1, 1, pixmap.width() - 3, pixmap.height() - 3)
            painter.end()
        self.setPixmap(pixmap)
        self.setFixedSize(pixmap.size())

    def mousePressEvent(self, event):  # noqa: N802 - Qt name
        if event.button() == Qt.MouseButton.LeftButton and self._shape[0]:
            position = event.position()
            self.clicked.emit(position.y() / self._scale, position.x() / self._scale)
        super().mousePressEvent(event)


class FrameCache:
    """Recently used frames: (display image as uint8, label image) per (field, t)."""

    def __init__(self, capacity: int = 48):
        self.capacity = capacity
        self._items: "OrderedDict[Tuple[int, int], Tuple[np.ndarray, Optional[np.ndarray]]]" = OrderedDict()
        self.mask_dir: Optional[Path] = None
        self.image_dir: Optional[Path] = None

    def clear(self):
        self._items.clear()

    def get(self, trackset: tracking.TrackSet, field_id: int, t: int):
        key = (field_id, t)
        if key in self._items:
            self._items.move_to_end(key)
            return self._items[key]
        frame = trackset.fields[field_id].frames.get(t)
        labels = plane = None
        if frame is not None and self.mask_dir is not None:
            try:
                labels = load_mask(self.mask_dir / frame.mask_file)
            except Exception:
                labels = None
        if frame is not None and frame.image_file and self.image_dir is not None:
            try:
                plane = tracking.display_plane(self.image_dir / frame.image_file)
            except Exception:
                plane = None
        shape = labels.shape if labels is not None else (256, 256)
        gray = render.normalise_for_display(plane, shape)
        if labels is not None and gray.shape != labels.shape:
            gray = np.zeros(labels.shape, dtype=np.uint8)
        self._items[key] = (gray, labels)
        while len(self._items) > self.capacity:
            self._items.popitem(last=False)
        return self._items[key]


def _colours_for_frame(trackset: tracking.TrackSet, field_id: int, t: int) -> Dict[int, tuple]:
    return {det.label: render.track_colour(trackset.track_of.get(det.key))
            for det in trackset.field_detections(field_id, t)}


def _number_annotations(trackset: tracking.TrackSet, field_id: int, t: int) -> List[dict]:
    notes = []
    for det in trackset.field_detections(field_id, t):
        track_id = trackset.track_of.get(det.key)
        notes.append({"x": det.x - 6, "y": det.y + 4, "text": f"{track_id}",
                      "colour": render.track_colour(track_id)})
    return notes


# --------------------------------------------------------------------------
# Full-frame correction dialog
# --------------------------------------------------------------------------

class FrameDialog(QDialog):
    """One time point of one field: click the vesicle this track should be."""

    def __init__(self, trackset: tracking.TrackSet, cache: FrameCache, track_id: int, t: int,
                 parent=None):
        super().__init__(parent)
        self.trackset, self.cache, self.track_id, self.t = trackset, cache, track_id, t
        self.changed = False
        field_id = trackset.track_field(track_id)
        self.field_id = field_id
        info = trackset.fields[field_id]
        self.setWindowTitle(f"Track {track_id} at {trackset.timepoints[t]} - {info.label}")
        layout = QVBoxLayout()
        layout.addWidget(QLabel(
            f"<b>Track {track_id}</b> at <b>{trackset.timepoints[t]}</b>. Its vesicle is outlined in "
            "white (or circled, if it is missing here). Every vesicle carries its track number. "
            "Click the vesicle that is really track "
            f"{track_id} at this time point."
        ))
        mode_row = QHBoxLayout()
        self.follow_mode = QRadioButton("Follow the clicked vesicle from this time point on")
        self.follow_mode.setToolTip(
            "Swaps the two tracks' futures from here. Use this when the tracks swapped "
            "identities: one click fixes every later time point.")
        self.single_mode = QRadioButton("Use the clicked vesicle at this time point only")
        self.follow_mode.setChecked(True)
        mode_row.addWidget(self.follow_mode)
        mode_row.addWidget(self.single_mode)
        mode_row.addStretch()
        layout.addLayout(mode_row)

        gray, labels = cache.get(trackset, field_id, t)
        self.labels = labels
        own = trackset.key_at(track_id, t)
        picture = render.render_frame(gray, labels, _colours_for_frame(trackset, field_id, t),
                                      highlight=own[2] if own else None)
        notes = _number_annotations(trackset, field_id, t)
        if own is None:
            predicted = trackset.predicted_position(track_id, t)
            radius = max(trackset.detections[k].radius for k in trackset.track_keys(track_id))
            if predicted:
                notes.append({"x": predicted[1], "y": predicted[0], "circle": radius,
                              "colour": (255, 255, 255)})
        height, width = gray.shape
        scale = min(1.0, 900.0 / max(width, 1), 650.0 / max(height, 1)) if max(height, width) > 0 else 1
        self.image = ClickableImage()
        self.image.set_rgb(picture, scale, notes)
        self.image.clicked.connect(self._clicked)
        scroll = QScrollArea()
        scroll.setWidget(self.image)
        scroll.setMinimumSize(min(940, int(width * scale) + 30), min(690, int(height * scale) + 30))
        layout.addWidget(scroll)

        self.message = QLabel("")
        self.message.setStyleSheet("QLabel { color: #b00020; }")
        layout.addWidget(self.message)
        buttons = QHBoxLayout()
        none_here = QPushButton("No match at this time point")
        none_here.setToolTip("The track has no vesicle here; the outlined one becomes its own track.")
        none_here.clicked.connect(self._no_match)
        end_here = QPushButton("End the track before this time point")
        end_here.setToolTip("Everything from this time point on becomes a separate track.")
        end_here.clicked.connect(self._end_here)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        buttons.addWidget(none_here)
        buttons.addWidget(end_here)
        buttons.addStretch()
        buttons.addWidget(close)
        layout.addLayout(buttons)
        self.setLayout(layout)

    def _clicked(self, y: float, x: float):
        if self.labels is None:
            self.message.setText("No mask could be read for this time point.")
            return
        row, column = int(y), int(x)
        if not (0 <= row < self.labels.shape[0] and 0 <= column < self.labels.shape[1]):
            return
        label = int(self.labels[row, column])
        if label <= 0:
            self.message.setText("That is background - click inside a vesicle's outline.")
            return
        if self.follow_mode.isChecked():
            self._apply(self.trackset.relink, label)
        else:
            self._apply(self.trackset.assign, label)

    def _no_match(self):
        self._apply(self.trackset.assign, None)

    def _end_here(self):
        self._apply(self.trackset.relink, None)

    def _apply(self, edit, label):
        """Run one correction; a failure is reported here instead of closing the app."""
        try:
            edit(self.track_id, self.t, label)
        except Exception as error:
            self.message.setText(
                f"Could not apply that change ({error}). If the masks were edited after "
                "matching, run the matching again.")
            return
        self.changed = True
        self.accept()


# --------------------------------------------------------------------------
# Step 4b: tracking and review
# --------------------------------------------------------------------------

class TrackRow(QFrame):
    """One track in the filmstrip: header, buttons and a crop per time point."""

    open_frame = pyqtSignal(int, int)        # track, time index
    status_requested = pyqtSignal(int, str)  # track, status

    def __init__(self, trackset: tracking.TrackSet, cache: FrameCache, track_id: int,
                 crop_px: int, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        info = trackset.fields[trackset.track_field(track_id)]
        keys = trackset.track_keys(track_id)
        flags = trackset.track_flags(track_id)
        status = trackset.status.get(track_id, tracking.STATUS_UNREVIEWED)
        colour = render.track_colour(track_id)
        layout = QVBoxLayout()
        layout.setContentsMargins(6, 4, 6, 4)
        header = QHBoxLayout()
        badge = {tracking.STATUS_ACCEPTED: "✓ accepted", tracking.STATUS_EXCLUDED: "✗ excluded",
                 tracking.STATUS_UNREVIEWED: "unreviewed"}[status]
        title = QLabel(
            f"<b style='color: rgb{colour}'>■</b> <b>Track {track_id}</b> &nbsp; {info.label} &nbsp; "
            f"{len(keys)}/{len(info.frames)} time points &nbsp; <i>{badge}</i>"
            + (f" &nbsp; <span style='color:#b35c00'>⚠ {', '.join(flags)}</span>" if flags else "")
        )
        title.setToolTip("\n".join(f"{f}: {tracking.FLAG_HELP.get(f, '')}" for f in flags))
        header.addWidget(title)
        header.addStretch()
        for text, value in (("Accept", tracking.STATUS_ACCEPTED), ("Exclude", tracking.STATUS_EXCLUDED),
                            ("Unreviewed", tracking.STATUS_UNREVIEWED)):
            button = QPushButton(text)
            button.setEnabled(status != value)
            button.clicked.connect(lambda _c=False, v=value: self.status_requested.emit(track_id, v))
            header.addWidget(button)
        layout.addLayout(header)

        strip = QHBoxLayout()
        radius = max(trackset.detections[k].radius for k in keys)
        half = render.crop_half_size(radius)
        scale = crop_px / float(2 * half + 1)
        by_t = {k[1]: k for k in keys}
        previous = None
        for t in sorted(info.frames):
            cell = QVBoxLayout()
            gray, labels = cache.get(trackset, info.field_id, t)
            key = by_t.get(t)
            if key is not None:
                det = trackset.detections[key]
                cy, cx = det.y, det.x
            else:
                cy, cx = trackset.predicted_position(track_id, t) or (0, 0)
            crop_gray = render.crop(gray, cy, cx, half)
            crop_labels = render.crop(labels, cy, cx, half) if labels is not None else None
            own_label = key[2] if key else None
            picture = render.render_frame(crop_gray, crop_labels,
                                          {own_label: colour} if own_label else {}, own_label)
            notes = []
            if key is None:
                notes.append({"x": half, "y": half, "circle": radius, "colour": (255, 255, 255)})
            caption = "missing"
            border = (200, 200, 200)
            if key is not None:
                if previous is None:
                    caption, border = "start", (120, 120, 120)
                else:
                    link_flags = trackset.link_metrics(previous, key)["flags"]
                    shown = [f for f in link_flags if f != "edited"]
                    if shown:
                        caption, border = "⚠ " + ", ".join(shown), (230, 140, 0)
                    else:
                        caption, border = ("✓ edited" if "edited" in link_flags else "✓"), (60, 170, 90)
                previous = key
            image = ClickableImage()
            image.set_rgb(picture, scale, notes, border)
            image.setToolTip(f"{info.frames[t].timepoint}: click to correct this time point")
            image.clicked.connect(lambda _y, _x, tt=t: self.open_frame.emit(track_id, tt))
            cell.addWidget(image)
            text = QLabel(f"{info.frames[t].timepoint}\n{caption}")
            text.setAlignment(Qt.AlignmentFlag.AlignHCenter)
            text.setMaximumWidth(max(crop_px, 70))
            text.setWordWrap(True)
            text.setStyleSheet("QLabel { font-size: 10px; }")
            cell.addWidget(text)
            strip.addLayout(cell)
        strip.addStretch()
        layout.addLayout(strip)
        self.setLayout(layout)


class TrackingTab(QWidget):
    """Step 4b: match vesicles across time points, then review the matches."""

    step_completed = pyqtSignal(dict)

    FILTERS = (
        ("review", "Needs review (flagged, not yet accepted)"),
        ("unreviewed", "Unreviewed"),
        ("all", "All tracks"),
        ("accepted", "Accepted"),
        ("excluded", "Excluded"),
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self.trackset: Optional[tracking.TrackSet] = None
        self.cache = FrameCache()
        self.results_dir = ""
        self._page = 0
        self._pair_selected: Optional[tracking.DetKey] = None
        self.init_ui()

    # ---- layout -----------------------------------------------------------

    def init_ui(self):
        layout = QVBoxLayout()
        layout.addWidget(_hint(
            "Timelapse mode. Each time point was segmented and measured on its own in Steps 2-4. "
            "This step works out which mask at one time point is the same vesicle at the next, "
            "using images with the same file name (the same field of view). Run the matching, "
            "then check it below; corrections are saved as you make them."
        ))

        inputs = QGroupBox("Inputs")
        grid = QVBoxLayout()
        self.manifest_edit = QLineEdit()
        grid.addLayout(_folder_row("Experiment manifest:", self.manifest_edit, self._browse_manifest))
        self.mask_dir_edit = QLineEdit()
        grid.addLayout(_folder_row("Masks (Step 3):", self.mask_dir_edit,
                                   lambda: self._browse_dir(self.mask_dir_edit)))
        self.image_dir_edit = QLineEdit()
        grid.addLayout(_folder_row("Segmentation images:", self.image_dir_edit,
                                   lambda: self._browse_dir(self.image_dir_edit)))
        self.output_dir_edit = QLineEdit()
        grid.addLayout(_folder_row("Tracking output folder:", self.output_dir_edit,
                                   lambda: self._browse_dir(self.output_dir_edit)))
        grid.addWidget(_hint(
            "The segmentation images are used to measure whole-field drift and to show the "
            "vesicles while you review. The output folder must not be the Step 4 results folder."
        ))
        inputs.setLayout(grid)
        layout.addWidget(inputs)

        settings = QGroupBox("Matching settings")
        form = QGridLayout()
        self.micron_per_pixel = QDoubleSpinBox()
        self.micron_per_pixel.setRange(0.0001, 10.0)
        self.micron_per_pixel.setDecimals(4)
        self.micron_per_pixel.setValue(0.233)
        self.micron_per_pixel.setSuffix(" µm/px")
        self.max_displacement = QDoubleSpinBox()
        self.max_displacement.setRange(0.1, 500.0)
        self.max_displacement.setDecimals(1)
        self.max_displacement.setValue(5.0)
        self.max_displacement.setSuffix(" µm")
        self.max_displacement.setToolTip(
            "Largest distance a vesicle may move between consecutive time points, after "
            "whole-field drift is removed. Pairs further apart are never matched.")
        self.max_gap = QSpinBox()
        self.max_gap.setRange(0, 10)
        self.max_gap.setValue(1)
        self.max_gap.setToolTip(
            "How many time points in a row a vesicle may be missing (out of focus, missed by "
            "segmentation) and still be picked up again as the same track.")
        self.correct_drift = QCheckBox("Correct whole-field drift between time points")
        self.correct_drift.setChecked(True)
        self.jump_fraction = QDoubleSpinBox()
        self.jump_fraction.setRange(0.05, 5.0)
        self.jump_fraction.setSingleStep(0.05)
        self.jump_fraction.setValue(0.5)
        self.jump_fraction.setToolTip("Flag a match when the move exceeds this fraction of the radius.")
        self.size_tolerance = QDoubleSpinBox()
        self.size_tolerance.setRange(0.01, 5.0)
        self.size_tolerance.setSingleStep(0.05)
        self.size_tolerance.setValue(0.25)
        self.size_tolerance.setToolTip("Flag a match when the area changes by more than this fraction.")
        self.min_overlap = QDoubleSpinBox()
        self.min_overlap.setRange(0.0, 1.0)
        self.min_overlap.setSingleStep(0.05)
        self.min_overlap.setValue(0.3)
        self.min_overlap.setToolTip(
            "Flag a match when the two masks overlap less than this (intersection over union) "
            "after drift correction.")
        form.addWidget(QLabel("Pixel size:"), 0, 0)
        form.addWidget(self.micron_per_pixel, 0, 1)
        form.addWidget(QLabel("Largest move between time points:"), 0, 2)
        form.addWidget(self.max_displacement, 0, 3)
        form.addWidget(QLabel("Time points a vesicle may be missing:"), 1, 0)
        form.addWidget(self.max_gap, 1, 1)
        form.addWidget(self.correct_drift, 1, 2, 1, 2)
        form.addWidget(QLabel("Flag jumps above (× radius):"), 2, 0)
        form.addWidget(self.jump_fraction, 2, 1)
        form.addWidget(QLabel("Flag area changes above:"), 2, 2)
        form.addWidget(self.size_tolerance, 2, 3)
        form.addWidget(QLabel("Flag overlap below:"), 3, 0)
        form.addWidget(self.min_overlap, 3, 1)
        settings.setLayout(form)
        layout.addWidget(settings)

        run_row = QHBoxLayout()
        self.run_button = QPushButton("Match Vesicles Across Time Points")
        self.run_button.setStyleSheet("QPushButton { font-weight: bold; }")
        self.run_button.clicked.connect(self.run_tracking)
        self.load_button = QPushButton("Load Saved Review")
        self.load_button.clicked.connect(self.load_review)
        run_row.addWidget(self.run_button)
        run_row.addWidget(self.load_button)
        layout.addLayout(run_row)
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        self.summary_label = QLabel("No tracks yet.")
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)

        layout.addWidget(self._build_review_group())

        next_row = QHBoxLayout()
        self.complete_button = QPushButton("Save Review and Continue")
        self.complete_button.setToolTip(
            "Saves the review and hands the tracks to the Time Course step.")
        self.complete_button.clicked.connect(self.complete_step)
        self.next_button = QPushButton("Next: Validate Signal Thresholds →")
        self.next_button.clicked.connect(self.go_to_next_step)
        self.next_button.setStyleSheet(
            "QPushButton:enabled { background-color: #2196F3; color: white; font-weight: bold; }")
        self.time_course_button = QPushButton("Go to Time Course →")
        self.time_course_button.clicked.connect(self.go_to_time_course)
        next_row.addWidget(self.complete_button)
        next_row.addWidget(self.next_button)
        next_row.addWidget(self.time_course_button)
        layout.addLayout(next_row)

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(120)
        layout.addWidget(QLabel("Log:"))
        layout.addWidget(self.log_text)
        layout.addStretch()
        self.setLayout(layout)
        self._set_review_enabled(False)

    def _build_review_group(self) -> QGroupBox:
        group = QGroupBox("Review the matches")
        layout = QVBoxLayout()
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Show:"))
        self.filter_combo = QComboBox()
        for key, label in self.FILTERS:
            self.filter_combo.addItem(label, key)
        self.filter_combo.currentIndexChanged.connect(self._filters_changed)
        bar.addWidget(self.filter_combo)
        bar.addWidget(QLabel("Field:"))
        self.field_combo = QComboBox()
        self.field_combo.currentIndexChanged.connect(self._filters_changed)
        bar.addWidget(self.field_combo)
        self.undo_button = QPushButton("Undo")
        self.undo_button.clicked.connect(self.undo)
        bar.addWidget(self.undo_button)
        self.accept_clean_button = QPushButton("Accept All Unflagged")
        self.accept_clean_button.setToolTip(
            "Accept every unreviewed track that has no warning flag (in the chosen field, "
            "or everywhere when All fields is shown).")
        self.accept_clean_button.clicked.connect(self.accept_unflagged)
        bar.addWidget(self.accept_clean_button)
        bar.addStretch()
        self.saved_label = QLabel("")
        self.saved_label.setStyleSheet("QLabel { color: #2e7d32; }")
        bar.addWidget(self.saved_label)
        layout.addLayout(bar)

        self.review_tabs = QTabWidget()
        self.review_tabs.addTab(self._build_filmstrip_page(), "Filmstrip per vesicle")
        self.review_tabs.addTab(self._build_pair_page(), "Two time points side by side")
        self.review_tabs.currentChanged.connect(self._review_tab_changed)
        layout.addWidget(self.review_tabs)
        group.setLayout(layout)
        return group

    def _build_filmstrip_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout()
        layout.addWidget(_hint(
            "One row per vesicle, flagged tracks first. A green border is a confident match, "
            "orange has a warning, a dashed circle marks where a missing vesicle was expected. "
            "Click any picture to open that time point and click the right vesicle."
        ))
        controls = QHBoxLayout()
        self.prev_page_button = QPushButton("◀ Previous")
        self.prev_page_button.clicked.connect(lambda: self._change_page(-1))
        self.next_page_button = QPushButton("Next ▶")
        self.next_page_button.clicked.connect(lambda: self._change_page(1))
        self.page_label = QLabel("")
        self.per_page = QSpinBox()
        self.per_page.setRange(2, 50)
        self.per_page.setValue(8)
        self.per_page.valueChanged.connect(self._filters_changed)
        self.crop_size = QSpinBox()
        self.crop_size.setRange(48, 240)
        self.crop_size.setSingleStep(16)
        self.crop_size.setValue(96)
        self.crop_size.setSuffix(" px")
        self.crop_size.valueChanged.connect(self.refresh_filmstrip)
        controls.addWidget(self.prev_page_button)
        controls.addWidget(self.page_label)
        controls.addWidget(self.next_page_button)
        controls.addStretch()
        controls.addWidget(QLabel("Tracks per page:"))
        controls.addWidget(self.per_page)
        controls.addWidget(QLabel("Picture size:"))
        controls.addWidget(self.crop_size)
        layout.addLayout(controls)
        self.film_container = QWidget()
        self.film_layout = QVBoxLayout()
        self.film_layout.setContentsMargins(0, 0, 0, 0)
        self.film_container.setLayout(self.film_layout)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.film_container)
        scroll.setMinimumHeight(420)
        layout.addWidget(scroll)
        page.setLayout(layout)
        return page

    def _build_pair_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout()
        layout.addWidget(_hint(
            "Matched vesicles share a colour and a number. Click a vesicle on the left to select "
            "it (white outline) - its current partner is outlined on the right. Then click the "
            "vesicle on the right that is really the same one to relink them; the two tracks "
            "swap their later time points, which fixes a swapped pair in one click."
        ))
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Field:"))
        self.pair_field_combo = QComboBox()
        self.pair_field_combo.currentIndexChanged.connect(self._pair_field_changed)
        controls.addWidget(self.pair_field_combo)
        controls.addWidget(QLabel("Time points:"))
        self.pair_combo = QComboBox()
        self.pair_combo.currentIndexChanged.connect(self.refresh_pair)
        controls.addWidget(self.pair_combo)
        previous_pair = QPushButton("◀")
        previous_pair.clicked.connect(lambda: self._step_pair(-1))
        next_pair = QPushButton("▶")
        next_pair.clicked.connect(lambda: self._step_pair(1))
        controls.addWidget(previous_pair)
        controls.addWidget(next_pair)
        controls.addWidget(QLabel("Zoom:"))
        self.pair_zoom = QDoubleSpinBox()
        self.pair_zoom.setRange(0.1, 4.0)
        self.pair_zoom.setSingleStep(0.1)
        self.pair_zoom.setValue(1.0)
        self.pair_zoom.valueChanged.connect(self.refresh_pair)
        controls.addWidget(self.pair_zoom)
        controls.addStretch()
        layout.addLayout(controls)
        actions = QHBoxLayout()
        self.break_button = QPushButton("Break Link of Selected")
        self.break_button.setToolTip("The selected vesicle's track ends here; "
                                     "its later time points become a new track.")
        self.break_button.clicked.connect(self.break_selected)
        self.pair_accept_button = QPushButton("Accept Selected Track")
        self.pair_accept_button.clicked.connect(
            lambda: self._status_selected(tracking.STATUS_ACCEPTED))
        self.pair_exclude_button = QPushButton("Exclude Selected Track")
        self.pair_exclude_button.clicked.connect(
            lambda: self._status_selected(tracking.STATUS_EXCLUDED))
        self.pair_message = QLabel("")
        actions.addWidget(self.break_button)
        actions.addWidget(self.pair_accept_button)
        actions.addWidget(self.pair_exclude_button)
        actions.addWidget(self.pair_message)
        actions.addStretch()
        layout.addLayout(actions)
        images = QHBoxLayout()
        self.left_title, self.right_title = QLabel(""), QLabel("")
        self.left_image, self.right_image = ClickableImage(), ClickableImage()
        self.left_image.clicked.connect(self._left_clicked)
        self.right_image.clicked.connect(self._right_clicked)
        for title, image in ((self.left_title, self.left_image), (self.right_title, self.right_image)):
            column = QVBoxLayout()
            column.addWidget(title)
            scroll = QScrollArea()
            scroll.setWidget(image)
            scroll.setMinimumHeight(420)
            column.addWidget(scroll)
            images.addLayout(column)
        layout.addLayout(images)
        page.setLayout(layout)
        return page

    # ---- inputs -----------------------------------------------------------

    def _browse_manifest(self):
        path, _ = QFileDialog.getOpenFileName(self, "Experiment manifest", "", "JSON (*.json)")
        if path:
            self.manifest_edit.setText(path)

    def _browse_dir(self, edit: QLineEdit):
        path = QFileDialog.getExistingDirectory(self, "Select Folder")
        if path:
            edit.setText(path)

    def set_input_from_previous(self, data: dict) -> None:
        """Fill the inputs from what Steps 1-4 produced."""
        if data.get("manifest_path"):
            self.manifest_edit.setText(str(data["manifest_path"]))
        if data.get("mask_dir"):
            self.mask_dir_edit.setText(str(data["mask_dir"]))
        segmentation = data.get("seg_output") or data.get("seg_output_raw")
        if segmentation:
            self.image_dir_edit.setText(str(segmentation))
        if data.get("micron_per_pixel"):
            self.micron_per_pixel.setValue(float(data["micron_per_pixel"]))
        if data.get("csv_output"):
            self.results_dir = str(data["csv_output"])
            if not self.output_dir_edit.text().strip():
                self.output_dir_edit.setText(str(Path(self.results_dir).parent / "Tracking"))
        elif data.get("manifest_path") and not self.output_dir_edit.text().strip():
            self.output_dir_edit.setText(str(Path(data["manifest_path"]).parent / "Tracking"))

    def params(self) -> tracking.TrackingParams:
        return tracking.TrackingParams(
            micron_per_pixel=self.micron_per_pixel.value(),
            max_displacement_um=self.max_displacement.value(),
            max_gap=self.max_gap.value(),
            correct_drift=self.correct_drift.isChecked(),
            jump_fraction=self.jump_fraction.value(),
            size_tolerance=self.size_tolerance.value(),
            min_overlap=self.min_overlap.value(),
        )

    def settings(self) -> dict:
        return {
            "manifest_path": self.manifest_edit.text(), "mask_dir": self.mask_dir_edit.text(),
            "image_dir": self.image_dir_edit.text(), "output_dir": self.output_dir_edit.text(),
            "results_dir": self.results_dir, "params": asdict(self.params()),
        }

    def apply_settings(self, settings: Optional[dict]) -> None:
        settings = settings or {}
        self.manifest_edit.setText(settings.get("manifest_path", ""))
        self.mask_dir_edit.setText(settings.get("mask_dir", ""))
        self.image_dir_edit.setText(settings.get("image_dir", ""))
        self.output_dir_edit.setText(settings.get("output_dir", ""))
        self.results_dir = settings.get("results_dir", "")
        self._apply_params(tracking.TrackingParams.from_dict(settings.get("params")))

    def _apply_params(self, params: tracking.TrackingParams) -> None:
        self.micron_per_pixel.setValue(params.micron_per_pixel)
        self.max_displacement.setValue(params.max_displacement_um)
        self.max_gap.setValue(params.max_gap)
        self.correct_drift.setChecked(params.correct_drift)
        self.jump_fraction.setValue(params.jump_fraction)
        self.size_tolerance.setValue(params.size_tolerance)
        self.min_overlap.setValue(params.min_overlap)

    def _output_dir(self) -> Optional[Path]:
        text = self.output_dir_edit.text().strip()
        return Path(text) if text else None

    def _check_inputs(self) -> Optional[str]:
        manifest = self.manifest_edit.text().strip()
        if not manifest or not Path(manifest).is_file():
            return "Choose the experiment manifest that Step 1 wrote (experiment_manifest.json)."
        if not self.mask_dir_edit.text().strip() or not Path(self.mask_dir_edit.text().strip()).is_dir():
            return "Choose the masks folder reviewed in Step 3."
        out = self._output_dir()
        if out is None:
            return "Choose a tracking output folder."
        if self.results_dir and Path(self.results_dir).exists():
            results = Path(self.results_dir).resolve()
            target = out.resolve()
            if target == results or results in target.parents:
                return ("The tracking output folder must not be inside the Step 4 results folder: "
                        "Steps 5 and 6 read every CSV there.")
        return None

    # ---- running ----------------------------------------------------------

    def run_tracking(self):
        problem = self._check_inputs()
        if problem:
            QMessageBox.warning(self, "Tracking", problem)
            return
        out = self._output_dir()
        review = out / tracking.REVIEW_FILE
        if review.exists():
            answer = QMessageBox.question(
                self, "Replace the saved review?",
                "A tracking review already exists in this folder. Matching again replaces it, "
                "and the corrections and accept/exclude decisions in it are lost (a backup copy "
                "is kept as tracking_review.backup.json).\n\nMatch again?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            shutil.copy2(review, out / "tracking_review.backup.json")
        image_text = self.image_dir_edit.text().strip()
        image_dir = Path(image_text) if image_text and Path(image_text).is_dir() else None
        if image_dir is None:
            self.log_text.append("No segmentation image folder: drift is estimated from vesicle "
                                 "positions only, and the review shows outlines on black.")
        self.run_button.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.log_text.clear()
        try:
            def progress(number, total, label):
                self.progress_bar.setRange(0, total)
                self.progress_bar.setValue(number)
                self.log_text.append(f"[{number}/{total}] {label}")
                QApplication.processEvents()

            trackset = tracking.track_experiment(
                Path(self.manifest_edit.text().strip()), Path(self.mask_dir_edit.text().strip()),
                image_dir, self.params(), progress)
            for note in trackset.problems:
                self.log_text.append(f"NOTE: {note}")
            trackset.save(out)
            self.log_text.append(f"Saved {out / tracking.REVIEW_FILE}")
            self._show_trackset(trackset)
        except Exception as error:
            self.log_text.append(f"ERROR: {error}")
            QMessageBox.critical(self, "Tracking failed", str(error))
        finally:
            self.run_button.setEnabled(True)
            self.progress_bar.setVisible(False)

    def load_review(self):
        out = self._output_dir()
        if out is None or not (out / tracking.REVIEW_FILE).is_file():
            path = QFileDialog.getExistingDirectory(self, "Folder holding tracking_review.json")
            if not path:
                return
            out = Path(path)
            self.output_dir_edit.setText(path)
        try:
            trackset = tracking.load_tracks(out)
        except Exception as error:
            QMessageBox.critical(self, "Could not load the review", str(error))
            return
        sources = trackset.sources
        if not self.manifest_edit.text().strip():
            self.manifest_edit.setText(sources.get("manifest", ""))
        if not self.mask_dir_edit.text().strip():
            self.mask_dir_edit.setText(sources.get("mask_dir", ""))
        if not self.image_dir_edit.text().strip():
            self.image_dir_edit.setText(sources.get("image_dir", ""))
        self._apply_params(trackset.params)
        self._show_trackset(trackset)
        self.log_text.append(f"Loaded {out / tracking.REVIEW_FILE}")

    def _show_trackset(self, trackset: tracking.TrackSet) -> None:
        self.trackset = trackset
        self.cache.clear()
        mask_text = self.mask_dir_edit.text().strip() or trackset.sources.get("mask_dir", "")
        image_text = self.image_dir_edit.text().strip() or trackset.sources.get("image_dir", "")
        self.cache.mask_dir = Path(mask_text) if mask_text else None
        self.cache.image_dir = Path(image_text) if image_text else None
        self._page = 0
        self._pair_selected = None
        for combo in (self.field_combo, self.pair_field_combo):
            combo.blockSignals(True)
            combo.clear()
        self.field_combo.addItem("All fields", None)
        for info in trackset.fields.values():
            self.field_combo.addItem(info.label, info.field_id)
            self.pair_field_combo.addItem(info.label, info.field_id)
        for combo in (self.field_combo, self.pair_field_combo):
            combo.blockSignals(False)
        self._set_review_enabled(True)
        self._pair_field_changed()
        self.refresh_all()

    def _set_review_enabled(self, enabled: bool) -> None:
        for widget in (self.filter_combo, self.field_combo, self.undo_button,
                       self.accept_clean_button, self.review_tabs, self.complete_button):
            widget.setEnabled(enabled)

    # ---- after every change ----------------------------------------------

    def _changed(self) -> None:
        """Save, then redraw. Called after every correction."""
        if self.trackset is None:
            return
        out = self._output_dir()
        if out is not None:
            try:
                self.trackset.save(out, tables=False)
                self.saved_label.setText("All changes saved")
            except Exception as error:
                self.saved_label.setText("")
                self.log_text.append(f"ERROR: could not save the review: {error}")
        self.refresh_all()

    def refresh_all(self) -> None:
        """Redraw the summary and whichever review screen is showing."""
        self._refresh_summary()
        if self.review_tabs.currentIndex() == 1:
            self.refresh_pair()
        else:
            self.refresh_filmstrip()

    def _review_tab_changed(self, _index=None) -> None:
        self.refresh_all()

    def _refresh_summary(self) -> None:
        if self.trackset is None:
            self.summary_label.setText("No tracks yet.")
            return
        counts = self.trackset.counts()
        self.summary_label.setText(
            f"{counts['tracks']} tracks in {len(self.trackset.fields)} fields over "
            f"{len(self.trackset.timepoints)} time points: {counts['complete']} present at every "
            f"time point, {counts['flagged']} flagged. Reviewed: {counts['accepted']} accepted, "
            f"{counts['excluded']} excluded."
        )
        self.undo_button.setEnabled(self.trackset.can_undo())

    def _filtered_track_ids(self) -> List[int]:
        if self.trackset is None:
            return []
        mode = self.filter_combo.currentData()
        field_id = self.field_combo.currentData()
        chosen = []
        for row in self.trackset.track_summaries():
            if field_id is not None and row["field_id"] != field_id:
                continue
            flagged = any(f in tracking.REVIEW_FLAGS for f in row["flags"])
            status = row["status"]
            if mode == "review" and not (flagged and status == tracking.STATUS_UNREVIEWED):
                continue
            if mode in ("unreviewed", "accepted", "excluded") and status != mode:
                continue
            chosen.append(row["track_id"])
        return chosen

    def _filters_changed(self, *_args) -> None:
        self._page = 0
        self.refresh_filmstrip()

    def _change_page(self, delta: int) -> None:
        self._page = max(0, self._page + delta)
        self.refresh_filmstrip()

    def refresh_filmstrip(self, *_args) -> None:
        while self.film_layout.count():
            item = self.film_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        if self.trackset is None:
            self.page_label.setText("")
            return
        ids = self._filtered_track_ids()
        per_page = self.per_page.value()
        pages = max(1, math.ceil(len(ids) / per_page))
        self._page = min(self._page, pages - 1)
        shown = ids[self._page * per_page:(self._page + 1) * per_page]
        self.page_label.setText(f"Page {self._page + 1} of {pages}  ({len(ids)} tracks)")
        self.prev_page_button.setEnabled(self._page > 0)
        self.next_page_button.setEnabled(self._page < pages - 1)
        if not shown:
            self.film_layout.addWidget(QLabel(
                "Nothing to show here. "
                + ("Every flagged track has been reviewed." if self.filter_combo.currentData() == "review"
                   else "")))
        for track_id in shown:
            row = TrackRow(self.trackset, self.cache, track_id, self.crop_size.value())
            row.open_frame.connect(self.open_frame)
            row.status_requested.connect(self.set_track_status)
            self.film_layout.addWidget(row)
        self.film_layout.addStretch()

    # ---- corrections ------------------------------------------------------

    def open_frame(self, track_id: int, t: int) -> None:
        if self.trackset is None:
            return
        try:
            dialog = FrameDialog(self.trackset, self.cache, track_id, t, self)
        except Exception as error:
            self.log_text.append(f"ERROR: could not open that time point: {error}")
            return
        dialog.exec()
        if dialog.changed:
            self._changed()

    def set_track_status(self, track_id: int, status: str) -> None:
        if self.trackset is None:
            return
        self.trackset.set_status([track_id], status)
        self._changed()

    def accept_unflagged(self) -> None:
        if self.trackset is None:
            return
        count = self.trackset.accept_unflagged(self.field_combo.currentData())
        self.log_text.append(f"Accepted {count} unflagged track(s).")
        self._changed()

    def undo(self) -> None:
        if self.trackset is not None and self.trackset.undo():
            self._pair_selected = None
            self._changed()

    # ---- side-by-side view -----------------------------------------------

    def _pair_field_changed(self, *_args) -> None:
        self.pair_combo.blockSignals(True)
        self.pair_combo.clear()
        field_id = self.pair_field_combo.currentData()
        if self.trackset is not None and field_id is not None:
            times = sorted(self.trackset.fields[field_id].frames)
            for a, b in zip(times, times[1:]):
                self.pair_combo.addItem(
                    f"{self.trackset.timepoints[a]} → {self.trackset.timepoints[b]}", (a, b))
        self.pair_combo.blockSignals(False)
        self._pair_selected = None
        self.refresh_pair()

    def _step_pair(self, delta: int) -> None:
        index = self.pair_combo.currentIndex() + delta
        if 0 <= index < self.pair_combo.count():
            self.pair_combo.setCurrentIndex(index)

    def _pair_times(self) -> Optional[Tuple[int, int, int]]:
        field_id = self.pair_field_combo.currentData()
        times = self.pair_combo.currentData()
        if self.trackset is None or field_id is None or not times:
            return None
        return field_id, times[0], times[1]

    def refresh_pair(self, *_args) -> None:
        pair = self._pair_times()
        if pair is None:
            self.left_title.setText("")
            self.right_title.setText("")
            self.left_image.clear()
            self.right_image.clear()
            return
        field_id, a, b = pair
        if self._pair_selected is not None and self._pair_selected[:2] != (field_id, a):
            # A selection belongs to the pair it was made on.
            self._pair_selected = None
        selected_track = self.trackset.track_of.get(self._pair_selected) if self._pair_selected else None
        partner = self.trackset.key_at(selected_track, b) if selected_track else None
        scale = self.pair_zoom.value()
        for image, title, t, own in ((self.left_image, self.left_title, a, self._pair_selected),
                                     (self.right_image, self.right_title, b, partner)):
            gray, labels = self.cache.get(self.trackset, field_id, t)
            picture = render.render_frame(gray, labels, _colours_for_frame(self.trackset, field_id, t),
                                          highlight=own[2] if own else None)
            notes = _number_annotations(self.trackset, field_id, t)
            if own is None and selected_track is not None and t == b:
                predicted = self.trackset.predicted_position(selected_track, t)
                radius = self.trackset.detections[self._pair_selected].radius
                if predicted:
                    notes.append({"x": predicted[1], "y": predicted[0], "circle": radius,
                                  "colour": (255, 255, 255)})
            image.set_rgb(picture, scale, notes)
            title.setText(f"<b>{self.trackset.timepoints[t]}</b>")
        if selected_track is None:
            self.pair_message.setText("Click a vesicle on the left.")
        else:
            flags = self.trackset.track_flags(selected_track)
            status = self.trackset.status.get(selected_track, tracking.STATUS_UNREVIEWED)
            self.pair_message.setText(
                f"Track {selected_track} selected ({status}"
                + (f"; {', '.join(flags)}" if flags else "") + "). Now click its partner on the right.")
        for button in (self.break_button, self.pair_accept_button, self.pair_exclude_button):
            button.setEnabled(selected_track is not None)

    def _label_at(self, field_id: int, t: int, y: float, x: float) -> int:
        _gray, labels = self.cache.get(self.trackset, field_id, t)
        if labels is None:
            return 0
        row, column = int(y), int(x)
        if 0 <= row < labels.shape[0] and 0 <= column < labels.shape[1]:
            return int(labels[row, column])
        return 0

    def _left_clicked(self, y: float, x: float) -> None:
        pair = self._pair_times()
        if pair is None:
            return
        field_id, a, _b = pair
        label = self._label_at(field_id, a, y, x)
        self._pair_selected = (field_id, a, label) if label else None
        self.refresh_pair()

    def _right_clicked(self, y: float, x: float) -> None:
        pair = self._pair_times()
        if pair is None:
            return
        field_id, a, b = pair
        label = self._label_at(field_id, b, y, x)
        if not label:
            return
        if self._pair_selected is None:
            # No selection yet: select whatever this vesicle is linked from.
            track_id = self.trackset.track_of.get((field_id, b, label))
            source = self.trackset.key_at(track_id, a) if track_id else None
            self._pair_selected = source
            self.pair_message.setText("" if source else "That vesicle has no partner on the left.")
            self.refresh_pair()
            return
        track_id = self.trackset.track_of[self._pair_selected]
        self._pair_edit(self.trackset.relink, track_id, b, label)

    def _pair_edit(self, edit, *args) -> None:
        """Run one correction from the side-by-side view, reporting any failure."""
        try:
            edit(*args)
        except Exception as error:
            self.pair_message.setText(f"Could not apply that change: {error}")
            return
        self._changed()

    def break_selected(self) -> None:
        pair = self._pair_times()
        if pair is None or self._pair_selected is None:
            return
        _field_id, _a, b = pair
        self._pair_edit(self.trackset.relink, self.trackset.track_of[self._pair_selected], b, None)

    def _status_selected(self, status: str) -> None:
        if self._pair_selected is None:
            return
        self.trackset.set_status([self.trackset.track_of[self._pair_selected]], status)
        self._changed()

    # ---- leaving ----------------------------------------------------------

    def complete_step(self) -> None:
        if self.trackset is None:
            QMessageBox.warning(self, "Tracking", "Match the vesicles (or load a saved review) first.")
            return
        out = self._output_dir()
        if out is None:
            QMessageBox.warning(self, "Tracking", "Choose a tracking output folder first.")
            return
        self.trackset.save(out)
        counts = self.trackset.counts()
        self.step_completed.emit({
            "tracking_dir": str(out),
            "csv_output": self.results_dir,
        })
        QMessageBox.information(
            self, "Review saved",
            f"Saved {counts['tracks']} tracks ({counts['accepted']} accepted, "
            f"{counts['excluded']} excluded).\n\nThe Time Course step can now plot them; "
            "Steps 5 and 6 are unaffected by tracking.")

    def go_to_next_step(self) -> None:
        tabs = _pipeline_tabs(self)
        if tabs is not None:
            tabs.show_step(4, detour=False)

    def go_to_time_course(self) -> None:
        tabs = _pipeline_tabs(self)
        if tabs is not None:
            tabs.show_page(tabs.timelapse_page("time_course"))


# --------------------------------------------------------------------------
# Step 7: time courses
# --------------------------------------------------------------------------

class TimeCourseTab(QWidget):
    """Step 7: each tracked vesicle's Step 4 measurement over time."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.trackset: Optional[tracking.TrackSet] = None
        self.rows: List[dict] = []
        self.fieldnames: List[str] = []
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(350)
        self._preview_timer.timeout.connect(self.update_preview)
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()
        layout.addWidget(_hint(
            "Timelapse mode. Plots each tracked vesicle's Step 4 measurement over time, joined "
            "on image and mask label - nothing is measured again. The usual population figures "
            "(every vesicle at every time point) stay in Step 6; use Time-point as a level there."
        ))
        inputs = QGroupBox("Inputs")
        box = QVBoxLayout()
        self.tracking_dir_edit = QLineEdit()
        box.addLayout(_folder_row("Tracking folder (tracking_review.json):", self.tracking_dir_edit,
                                  lambda: self._browse_dir(self.tracking_dir_edit)))
        self.results_dir_edit = QLineEdit()
        box.addLayout(_folder_row("Step 4 results folder:", self.results_dir_edit,
                                  lambda: self._browse_dir(self.results_dir_edit)))
        self.output_dir_edit = QLineEdit()
        box.addLayout(_folder_row("Save figures and tables to:", self.output_dir_edit,
                                  lambda: self._browse_dir(self.output_dir_edit)))
        load = QPushButton("Load Tracks and Measurements")
        load.setStyleSheet("QPushButton { font-weight: bold; }")
        load.clicked.connect(self.load_data)
        box.addWidget(load)
        self.data_label = QLabel("Nothing loaded.")
        self.data_label.setWordWrap(True)
        box.addWidget(self.data_label)
        inputs.setLayout(box)
        layout.addWidget(inputs)

        options = QGroupBox("What to plot")
        grid = QGridLayout()
        self.channel_combo = QComboBox()
        self.metric_combo = QComboBox()
        self.include_combo = QComboBox()
        for key, label in timecourse.INCLUDE_CHOICES:
            self.include_combo.addItem(label, key)
        self.min_timepoints = QSpinBox()
        self.min_timepoints.setRange(1, 1000)
        self.min_timepoints.setValue(1)
        self.min_timepoints.setToolTip("Leave out tracks found at fewer time points than this.")
        self.group_combo = QComboBox()
        for key, label in timecourse.GROUP_LEVELS:
            self.group_combo.addItem(label, key)
        self.require_qc = QCheckBox("Leave out measurements that failed Step 4 QC")
        self.require_qc.setChecked(True)
        self.allowed_flags = QLineEdit()
        self.allowed_flags.setPlaceholderText("QC flags to tolerate, comma-separated")
        self.even_spacing = QCheckBox("Space time points evenly")
        grid.addWidget(QLabel("Signal channel:"), 0, 0)
        grid.addWidget(self.channel_combo, 0, 1)
        grid.addWidget(QLabel("Metric:"), 0, 2)
        grid.addWidget(self.metric_combo, 0, 3)
        grid.addWidget(QLabel("Tracks:"), 1, 0)
        grid.addWidget(self.include_combo, 1, 1)
        grid.addWidget(QLabel("Present at least at (time points):"), 1, 2)
        grid.addWidget(self.min_timepoints, 1, 3)
        grid.addWidget(QLabel("One panel per:"), 2, 0)
        grid.addWidget(self.group_combo, 2, 1)
        grid.addWidget(self.even_spacing, 2, 2, 1, 2)
        grid.addWidget(self.require_qc, 3, 0, 1, 2)
        grid.addWidget(self.allowed_flags, 3, 2, 1, 2)
        options.setLayout(grid)
        layout.addWidget(options)

        style = QGroupBox("Axes and colours")
        style_grid = QGridLayout()
        self.y_min_edit, self.y_max_edit = QLineEdit(), QLineEdit()
        self.v_min_edit, self.v_max_edit = QLineEdit(), QLineEdit()
        for edit in (self.y_min_edit, self.y_max_edit, self.v_min_edit, self.v_max_edit):
            edit.setPlaceholderText("auto")
            edit.setMaximumWidth(90)
        self.log_scale = QCheckBox("Log y axis")
        self.show_tracks = QCheckBox("Individual vesicles")
        self.show_tracks.setChecked(True)
        self.show_mean = QCheckBox("Mean ± SEM")
        self.show_mean.setChecked(True)
        self.sort_combo = QComboBox()
        for key, label in (("first", "First value"), ("mean", "Mean value"), ("track", "Track number")):
            self.sort_combo.addItem(label, key)
        self.colormap_combo = QComboBox()
        self.colormap_combo.addItems(["viridis", "magma", "cividis", "plasma", "inferno"])
        style_grid.addWidget(QLabel("Trace y min / max:"), 0, 0)
        style_grid.addWidget(self.y_min_edit, 0, 1)
        style_grid.addWidget(self.y_max_edit, 0, 2)
        style_grid.addWidget(self.log_scale, 0, 3)
        style_grid.addWidget(self.show_tracks, 0, 4)
        style_grid.addWidget(self.show_mean, 0, 5)
        style_grid.addWidget(QLabel("Heatmap colour min / max:"), 1, 0)
        style_grid.addWidget(self.v_min_edit, 1, 1)
        style_grid.addWidget(self.v_max_edit, 1, 2)
        style_grid.addWidget(QLabel("Sort rows by:"), 1, 3)
        style_grid.addWidget(self.sort_combo, 1, 4)
        style_grid.addWidget(self.colormap_combo, 1, 5)
        style.setLayout(style_grid)
        layout.addWidget(style)

        for combo in (self.channel_combo, self.metric_combo, self.include_combo, self.group_combo,
                      self.sort_combo, self.colormap_combo):
            combo.currentIndexChanged.connect(self.schedule_preview)
        for box in (self.require_qc, self.even_spacing, self.log_scale, self.show_tracks,
                    self.show_mean):
            box.toggled.connect(self.schedule_preview)
        for edit in (self.y_min_edit, self.y_max_edit, self.v_min_edit, self.v_max_edit,
                     self.allowed_flags):
            edit.editingFinished.connect(self.schedule_preview)
        self.min_timepoints.valueChanged.connect(self.schedule_preview)

        self.preview_tabs = QTabWidget()
        self.trace_preview, self.heatmap_preview = QLabel(), QLabel()
        for label, title in ((self.trace_preview, "Traces"), (self.heatmap_preview, "Heatmap")):
            label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
            scroll = QScrollArea()
            scroll.setWidget(label)
            scroll.setWidgetResizable(True)
            scroll.setMinimumHeight(420)
            self.preview_tabs.addTab(scroll, title)
        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.preview_tabs.addTab(self.table, "Summary table")
        layout.addWidget(self.preview_tabs)

        buttons = QHBoxLayout()
        export = QPushButton("Export Figures and Tables")
        export.setStyleSheet(
            "QPushButton { background-color: #2196F3; color: white; font-weight: bold; }")
        export.clicked.connect(self.export)
        buttons.addWidget(export)
        buttons.addStretch()
        layout.addLayout(buttons)
        layout.addWidget(_hint(
            "Export writes, for the chosen channel and metric: the long table (every Step 4 "
            "column for each tracked vesicle and time point), a wide table (one row per vesicle, "
            "one column per time point), a summary table (n, mean, SD, SEM, median, quartiles), "
            "and the trace plot and heatmap as PNG, SVG and PDF with editable text."
        ))
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(110)
        layout.addWidget(self.log_text)
        layout.addStretch()
        self.setLayout(layout)

    def _browse_dir(self, edit: QLineEdit):
        path = QFileDialog.getExistingDirectory(self, "Select Folder")
        if path:
            edit.setText(path)

    def set_input_from_previous(self, data: dict) -> None:
        if data.get("tracking_dir"):
            self.tracking_dir_edit.setText(str(data["tracking_dir"]))
            if not self.output_dir_edit.text().strip():
                self.output_dir_edit.setText(str(Path(data["tracking_dir"]) / "time_course"))
        if data.get("csv_output"):
            self.results_dir_edit.setText(str(data["csv_output"]))
        if self.tracking_dir_edit.text().strip() and self.results_dir_edit.text().strip():
            self.load_data(show_errors=False)

    def settings(self) -> dict:
        return {
            "tracking_dir": self.tracking_dir_edit.text(),
            "results_dir": self.results_dir_edit.text(),
            "output_dir": self.output_dir_edit.text(),
            "channel": self.channel_combo.currentText(),
            "metric": self.metric_combo.currentText(),
            "include": self.include_combo.currentData(),
            "min_timepoints": self.min_timepoints.value(),
            "group_by": self.group_combo.currentData(),
            "require_qc": self.require_qc.isChecked(),
            "allowed_flags": self.allowed_flags.text(),
            "even_spacing": self.even_spacing.isChecked(),
            "y_min": self.y_min_edit.text(), "y_max": self.y_max_edit.text(),
            "log_scale": self.log_scale.isChecked(),
            "show_tracks": self.show_tracks.isChecked(), "show_mean": self.show_mean.isChecked(),
            "v_min": self.v_min_edit.text(), "v_max": self.v_max_edit.text(),
            "sort_by": self.sort_combo.currentData(),
            "colormap": self.colormap_combo.currentText(),
        }

    def apply_settings(self, settings: Optional[dict]) -> None:
        settings = settings or {}
        self.tracking_dir_edit.setText(settings.get("tracking_dir", ""))
        self.results_dir_edit.setText(settings.get("results_dir", ""))
        self.output_dir_edit.setText(settings.get("output_dir", ""))
        for combo, key in ((self.include_combo, "include"), (self.group_combo, "group_by"),
                           (self.sort_combo, "sort_by")):
            index = combo.findData(settings.get(key))
            if index >= 0:
                combo.setCurrentIndex(index)
        self.min_timepoints.setValue(int(settings.get("min_timepoints", 1)))
        self.require_qc.setChecked(bool(settings.get("require_qc", True)))
        self.allowed_flags.setText(settings.get("allowed_flags", ""))
        self.even_spacing.setChecked(bool(settings.get("even_spacing", False)))
        self.y_min_edit.setText(settings.get("y_min", ""))
        self.y_max_edit.setText(settings.get("y_max", ""))
        self.log_scale.setChecked(bool(settings.get("log_scale", False)))
        self.show_tracks.setChecked(bool(settings.get("show_tracks", True)))
        self.show_mean.setChecked(bool(settings.get("show_mean", True)))
        self.v_min_edit.setText(settings.get("v_min", ""))
        self.v_max_edit.setText(settings.get("v_max", ""))
        self.colormap_combo.setCurrentText(settings.get("colormap", "viridis"))
        if self.tracking_dir_edit.text().strip() and self.results_dir_edit.text().strip():
            self.load_data(show_errors=False)
            if settings.get("channel"):
                self.channel_combo.setCurrentText(settings["channel"])
            if settings.get("metric"):
                self.metric_combo.setCurrentText(settings["metric"])

    # ---- data -------------------------------------------------------------

    def load_data(self, show_errors: bool = True) -> None:
        try:
            trackset = tracking.load_tracks(Path(self.tracking_dir_edit.text().strip()))
            rows, fieldnames = crs.read_measurement_rows(Path(self.results_dir_edit.text().strip()))
        except Exception as error:
            if show_errors:
                QMessageBox.warning(self, "Time course", f"Could not load the data:\n{error}")
            self.data_label.setText(f"Not loaded: {error}")
            return
        self.trackset, self.rows, self.fieldnames = trackset, rows, fieldnames
        if not self.output_dir_edit.text().strip():
            self.output_dir_edit.setText(str(Path(self.tracking_dir_edit.text().strip()) / "time_course"))
        for combo, values in ((self.channel_combo, timecourse.signal_channels(rows)),
                              (self.metric_combo, timecourse.metric_columns(rows, fieldnames))):
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(values)
            if current in values:
                combo.setCurrentText(current)
            combo.blockSignals(False)
        self.min_timepoints.setMaximum(max(1, len(trackset.timepoints)))
        counts = trackset.counts()
        self.data_label.setText(
            f"{counts['tracks']} tracks over {len(trackset.timepoints)} time points "
            f"({counts['accepted']} accepted, {counts['excluded']} excluded, "
            f"{counts['tracks'] - counts['accepted'] - counts['excluded']} unreviewed); "
            f"{len(rows)} Step 4 rows."
        )
        if counts["accepted"] == 0 and self.include_combo.currentData() == timecourse.INCLUDE_ACCEPTED:
            self.log_text.append("No track has been accepted yet: review them in step 4b, or "
                                 "choose 'All tracks except excluded' to preview.")
        self.update_preview()

    def _long_rows(self) -> List[dict]:
        if self.trackset is None:
            return []
        return timecourse.build_long_table(
            self.trackset, self.rows, self.channel_combo.currentText(),
            self.include_combo.currentData(), self.min_timepoints.value(),
            self.require_qc.isChecked(), self._allowed_flags())

    def _allowed_flags(self) -> List[str]:
        return [flag.strip() for flag in self.allowed_flags.text().split(",") if flag.strip()]

    def schedule_preview(self, *_args) -> None:
        self._preview_timer.start()

    @staticmethod
    def _pixmap(fig) -> QPixmap:
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=100)
        pixmap = QPixmap()
        pixmap.loadFromData(buffer.getvalue(), "PNG")
        return pixmap

    def update_preview(self) -> None:
        if self.trackset is None or not self.metric_combo.currentText():
            return
        try:
            self._draw_preview()
        except Exception as error:
            self.log_text.append(f"ERROR: preview failed: {error}")

    def _draw_preview(self) -> None:
        metric = self.metric_combo.currentText()
        level = self.group_combo.currentData()
        long_rows = self._long_rows()
        groups = len({timecourse.group_label(r, level) for r in long_rows}) or 1
        tracks = len({r["track_id"] for r in long_rows})
        traces = timecourse.new_figure(timecourse.traces_figure_size(groups))
        timecourse.draw_traces(
            traces, long_rows, metric, self.trackset.timepoints, level,
            self.even_spacing.isChecked(), _optional_number(self.y_min_edit.text()),
            _optional_number(self.y_max_edit.text()), self.log_scale.isChecked(),
            self.show_tracks.isChecked(), self.show_mean.isChecked())
        self.trace_preview.setPixmap(self._pixmap(traces))
        heat = timecourse.new_figure(timecourse.heatmap_figure_size(tracks, groups))
        timecourse.draw_heatmap(
            heat, long_rows, metric, self.trackset.timepoints, level,
            _optional_number(self.v_min_edit.text()), _optional_number(self.v_max_edit.text()),
            self.sort_combo.currentData(), self.colormap_combo.currentText())
        self.heatmap_preview.setPixmap(self._pixmap(heat))
        summary = timecourse.summary_table(long_rows, metric, self.trackset.timepoints, level,
                                           self.even_spacing.isChecked())
        self._fill_table(summary)

    def _fill_table(self, rows: List[dict]) -> None:
        columns = ["group", "timepoint", "n_vesicles", "mean", "sd", "sem", "median", "q1", "q3"]
        self.table.clear()
        self.table.setColumnCount(len(columns))
        self.table.setHorizontalHeaderLabels(columns)
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, name in enumerate(columns):
                value = row.get(name, "")
                text = f"{value:.4g}" if isinstance(value, float) else str(value)
                self.table.setItem(r, c, QTableWidgetItem(text))
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)

    def export(self) -> None:
        if self.trackset is None:
            QMessageBox.warning(self, "Time course", "Load the tracks and measurements first.")
            return
        out_text = self.output_dir_edit.text().strip()
        if not out_text:
            QMessageBox.warning(self, "Time course", "Choose where to save the figures and tables.")
            return
        results = Path(self.results_dir_edit.text().strip()).resolve()
        out = Path(out_text)
        if out.resolve() == results or results in out.resolve().parents:
            QMessageBox.warning(self, "Time course",
                                "Save somewhere other than the Step 4 results folder: Steps 5 "
                                "and 6 read every CSV there.")
            return
        try:
            written = timecourse.export_time_course(
                self.trackset, self.rows, out, self.metric_combo.currentText(),
                self.channel_combo.currentText(), self.include_combo.currentData(),
                self.min_timepoints.value(), self.require_qc.isChecked(), self._allowed_flags(),
                self.group_combo.currentData(), self.even_spacing.isChecked(),
                _optional_number(self.y_min_edit.text()), _optional_number(self.y_max_edit.text()),
                self.log_scale.isChecked(), _optional_number(self.v_min_edit.text()),
                _optional_number(self.v_max_edit.text()), self.sort_combo.currentData(),
                show_tracks=self.show_tracks.isChecked(), show_mean=self.show_mean.isChecked(),
                colormap=self.colormap_combo.currentText(),
            )
        except Exception as error:
            QMessageBox.critical(self, "Export failed", str(error))
            return
        self.log_text.append(f"Exported {written['n_tracks']} tracks to {out}")
        QMessageBox.information(self, "Exported", f"Wrote figures and tables for "
                                f"{written['n_tracks']} tracks to:\n{out}")
