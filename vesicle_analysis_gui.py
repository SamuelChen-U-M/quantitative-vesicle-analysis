#!/usr/bin/env python3
"""
Quantitative Vesicle Analysis GUI
A comprehensive interface for vesicle segmentation, verification, and analysis.
"""

import sys
import os
from pathlib import Path
import json
import shutil
import subprocess
import tempfile
import csv
import copy
import math
import re
import importlib.util
from importlib import metadata as importlib_metadata
import numpy as np
from typing import List, Dict, Optional, Tuple

# On some Conda + pip mixed installs, PyQt6 can load Qt runtime libraries
# from Conda while searching plugins in site-packages, causing version mismatch.
# Force the platform plugin path to Conda's Qt plugins when available on macOS.
if sys.platform == "darwin":
    conda_qt_platforms = Path(sys.prefix) / "lib" / "qt6" / "plugins" / "platforms"
    if conda_qt_platforms.exists() and not os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH"):
        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(conda_qt_platforms)

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTabWidget, QPushButton, QLabel, QLineEdit, QComboBox, QSpinBox,
    QDoubleSpinBox, QCheckBox, QTextEdit, QFileDialog, QGroupBox,
    QListWidget, QListWidgetItem, QMessageBox, QProgressBar, QScrollArea,
    QTableWidget, QTableWidgetItem, QSplitter, QColorDialog, QStackedWidget,
    QAbstractItemView, QGridLayout, QDialog, QDialogButtonBox,
)
from PyQt6.QtCore import (
    Qt, QThread, pyqtSignal, QSize, QPoint, QPointF, QSettings, QTimer, QEvent,
)
from PyQt6.QtGui import (
    QPixmap, QImage, QPainter, QPen, QColor, QFont, QMouseEvent,
    QShortcut, QKeySequence, QPolygonF,
)

import matplotlib
matplotlib.use('QtAgg')
from matplotlib.figure import Figure
from vesicle_plot_preview import PlotPreviewCanvas, MAX_WIDGET_SIDE

from experiment_metadata import (
    DEFAULT_IDENTIFIER_ROLES,
    DEFAULT_LEVEL_NAMES,
    FOLDER_ROLES,
    GROUPING_LEVEL_KEYS,
    IDENTIFIER_ROLES,
    MAX_FOLDER_LAYERS,
    NO_CONDITION_2,
    NO_SUBCONDITION,
    NO_TIMEPOINT,
    branch_keys,
    describe_collisions,
    find_output_collisions,
    folder_depth,
    load_manifest,
    natural_key,
    normalise_folder_roles,
    normalise_identifier_roles,
    normalise_level_names,
    normalise_shared_values,
    scan_experiment,
    write_manifest,
)
from cytation_metadata import (
    CYTATION_LEVEL_NAMES,
    DEFAULT_CYTATION_CHANNELS,
    DEFAULT_PLATE_FORMAT,
    NAMING_CONFOCAL,
    NAMING_CYTATION,
    NAMING_SYSTEMS,
    PLATE_FORMATS,
    PLATE_LAYERS,
    PlateMap,
    load_plate_map,
    normalise_channels,
    parse_clipboard_grid,
    plate_wells,
    row_letters,
    scan_cytation,
    well_of,
    wells_with_images,
    write_plate_map_csv,
)
from measure_vesicles import PLAN_VERSION, discover_signal_channels
from vesicle_reference import LUMEN_REFERENCE_WARNING
from vesicle_version import __version__
from vesicle_mask_editor import guard_mask_event
from vesicle_review import (ReviewGeometry, review_settings, boundary, overlay_regions)
from vesicle_comparisons import STATISTICS_DEFAULTS, statistics_options, resolve_pair, normalise_experiment_id
from vesicle_tracking import timelapse_coverage
from timelapse_gui import PipelineTabWidget, TimeCourseTab, TrackingTab
# Imported after matplotlib.use("QtAgg") above so the live preview keeps the Qt
# canvas; the backend module only forces Agg when nothing interactive is active.
import compute_ratio_summary as summary_backend
import vesicle_experiment_bars as experiment_bars_backend
from vesicle_io import (
    SignalMatchError,
    find_signal_for_mask,
    load_mask,
    load_signal_plane,
    read_array,
    standardized_stem_from_mask,
)

try:
    import tifffile
except ImportError:
    tifffile = None

try:
    from PIL import Image as PILImage, ImageDraw
except ImportError:
    PILImage = None
    ImageDraw = None

def subprocess_environment():
    """Return a child-process environment with predictable Unicode I/O.

    Windows consoles default to a legacy code page, so a child that prints a
    non-ASCII character would raise UnicodeEncodeError. Forcing UTF-8 for the
    child only, never for this process, keeps the logs readable everywhere.
    """
    environment = os.environ.copy()
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["PYTHONUTF8"] = "1"
    return environment


CELLPOSE_LOG = Path.home() / ".cellpose" / "run.log"


def cellpose_log_is_locked():
    """True when another Cellpose process is holding ~/.cellpose/run.log.

    Cellpose deletes this one shared file at startup, so a second run launched
    while the first is still alive dies with a PermissionError before it does
    any work. Detecting it here turns a traceback into a sentence.
    """
    if not CELLPOSE_LOG.exists():
        return False
    try:
        # Renaming to itself needs the same exclusive access the delete needs,
        # and does nothing when it succeeds.
        CELLPOSE_LOG.rename(CELLPOSE_LOG)
        return False
    except OSError:
        return True


def subprocess_flags():
    """Extra Popen keyword arguments for the host platform.

    Launched through pythonw.exe on Windows, every child process would otherwise
    flash its own console window. CREATE_NO_WINDOW suppresses that; the flag does
    not exist on macOS or Linux.
    """
    if sys.platform == "win32":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {}


from vesicle_editor import MaskHistory


class InteractiveMaskLabel(QLabel):
    """Custom QLabel with mouse interaction for mask editing"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent_tab = parent
        self.setMouseTracking(True)
        self.drawing = False
        self.last_point = None
        self.scale_factor = 1.0
        self.zoom_level = 1.0
        # For polygon tracing mode
        self.polygon_points = []
        self.tracing_active = False
        # For circle drawing mode
        self.circle_start = None
        self.circle_end = None
        # For panning
        self.panning = False
        self.pan_start_pos = None

    @guard_mask_event
    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.MouseButton.LeftButton and self.parent_tab:
            if self.parent_tab.view_mode_btn.isChecked():
                # Start panning in view mode
                self.panning = True
                self.pan_start_pos = event.pos()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
            elif self.parent_tab.edit_shape_btn.isChecked():
                pos = self.get_mask_coordinates(event.pos())
                if pos is not None:
                    self.parent_tab.edit_existing_shape(int(self.parent_tab.current_mask[pos[1], pos[0]]))
            elif self.parent_tab.circle_btn.isChecked():
                self.circle_start = self.get_mask_coordinates(event.pos())
                self.circle_end = self.circle_start
                self.drawing = self.circle_start is not None
            elif not self.parent_tab.draw_mode_btn.isChecked():
                # Original delete mode behavior
                self.drawing = True
                self.last_point = event.pos()
                self.handle_mouse_action(event.pos())
        elif event.button() == Qt.MouseButton.RightButton and self.parent_tab:
            if self.parent_tab.draw_mode_btn.isChecked():
                # Toggle polygon tracing mode
                if not self.tracing_active:
                    # Start tracing
                    self.tracing_active = True
                    self.polygon_points = []
                    pos = self.get_mask_coordinates(event.pos())
                    if pos:
                        self.polygon_points.append(pos)
                        self.parent_tab.status_label.setText("Tracing started - move mouse to trace edge, right-click to close")
                else:
                    # End tracing and fill polygon
                    if len(self.polygon_points) >= 3:
                        self.fill_polygon()
                        self.parent_tab.status_label.setText(f"Filled polygon with {len(self.polygon_points)} points")
                    self.tracing_active = False
                    self.polygon_points = []
                    self.parent_tab.update_display()

    @guard_mask_event
    def mouseMoveEvent(self, event: QMouseEvent):
        if self.panning and self.pan_start_pos:
            # Pan the scroll area
            scroll_area = self.parent_tab.scroll_area
            delta = event.pos() - self.pan_start_pos
            scroll_area.horizontalScrollBar().setValue(
                scroll_area.horizontalScrollBar().value() - delta.x()
            )
            scroll_area.verticalScrollBar().setValue(
                scroll_area.verticalScrollBar().value() - delta.y()
            )
            self.pan_start_pos = event.pos()
        elif self.drawing and self.parent_tab and self.circle_start is not None:
            end = self.get_mask_coordinates(event.pos())
            if end is not None:
                self.circle_end = end
                self.update()  # Paint the preview without rebuilding the image.
        elif self.drawing and self.parent_tab and self.last_point:
            # Original drag behavior for delete mode
            self.handle_mouse_action(event.pos())
            self.last_point = event.pos()
        elif self.tracing_active and self.parent_tab:
            # Add point to polygon trace
            pos = self.get_mask_coordinates(event.pos())
            if pos and (not self.polygon_points or pos != self.polygon_points[-1]):
                self.polygon_points.append(pos)
                # Update display with temporary polygon overlay
                self.parent_tab.update_display_with_polygon(self.polygon_points)

    @guard_mask_event
    def mouseReleaseEvent(self, event: QMouseEvent):
        if event.button() == Qt.MouseButton.LeftButton:
            if self.panning:
                self.panning = False
                self.pan_start_pos = None
                self.setCursor(Qt.CursorShape.ArrowCursor)
            start = self.circle_start
            end = self.get_mask_coordinates(event.pos()) or self.circle_end
            self.drawing = False
            self.last_point = None
            # Reset the circle before entering the nested dialog, but do not
            # discard an active right-click trace on an unrelated left release.
            if start is not None:
                self.cancel_gesture()
            if start is not None and end is not None and self.parent_tab:
                self.parent_tab.add_circle_shape(start, end)

    def cancel_gesture(self):
        self.circle_start = self.circle_end = None
        self.drawing = self.panning = self.tracing_active = False
        self.last_point = self.pan_start_pos = None
        self.polygon_points = []
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        tab = self.parent_tab
        pixmap = self.pixmap()
        if tab is None or tab.current_mask is None or pixmap is None or pixmap.isNull():
            return
        from vesicle_mask_editor import paint_mask_contours, outline_pen, circle_points
        p = QPainter(self)
        try:
            h, w = tab.current_mask.shape
            p.translate((self.width()-pixmap.width())/2, (self.height()-pixmap.height())/2)
            p.scale(pixmap.width()/w, pixmap.height()/h)
            p.translate(.5, .5)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setBrush(Qt.BrushStyle.NoBrush)
            if tab.show_mask_overlay and tab.show_outlines.isChecked():
                paint_mask_contours(p, tab.mask_outline_paths(), tab.get_color_for_label,
                                    tab.outline_opacity.value())
            # A drawing guide stays visible even when the saved mask overlay is hidden.
            p.setPen(outline_pen('#3ef8f4', 85))
            if self.circle_start is not None and self.circle_end is not None:
                if np.hypot(self.circle_end[0]-self.circle_start[0], self.circle_end[1]-self.circle_start[1]) >= 1.5:
                    p.drawPolygon(QPolygonF([QPointF(x, y) for y, x in circle_points(self.circle_start, self.circle_end)]))
            if len(self.polygon_points) > 1:
                p.drawPolyline(QPolygonF([QPointF(x, y) for x, y in self.polygon_points]))
        finally:
            p.end()

    def get_mask_coordinates(self, pos: QPoint):
        """Convert QLabel position to mask coordinates"""
        if not self.pixmap() or not self.parent_tab or self.parent_tab.current_mask is None:
            return None

        pixmap = self.pixmap()
        label_rect = self.rect()

        # Get the actual displayed pixmap rect (accounts for alignment)
        pixmap_rect = pixmap.rect()

        # Calculate where the pixmap is positioned within the label (centered)
        x_offset = (label_rect.width() - pixmap_rect.width()) / 2.0
        y_offset = (label_rect.height() - pixmap_rect.height()) / 2.0

        # Adjust click position for offset (no manual zoom adjustment - it's in the math)
        x = pos.x() - x_offset
        y = pos.y() - y_offset

        # Check if click is within the pixmap bounds
        if x < 0 or y < 0 or x >= pixmap_rect.width() or y >= pixmap_rect.height():
            return None

        # The pixmap is the original image scaled by zoom
        # So we need to divide by zoom to get back to original coordinates
        mask_h, mask_w = self.parent_tab.current_mask.shape[:2]

        # Account for zoom: displayed size = base_size * zoom
        # pixmap_rect.width() = (mask_w scaled to fit 800) * zoom
        # We need to work backwards: x / pixmap_rect.width() gives position in [0,1]
        # Then multiply by mask_w to get original coordinate
        # Pixmap coordinates start at pixel edges, not pixel centres. Rounding
        # here shifted clicks in the second half of a pixel into its neighbour.
        orig_x = int((x / pixmap_rect.width()) * mask_w)
        orig_y = int((y / pixmap_rect.height()) * mask_h)

        # Clamp to valid range
        orig_x = max(0, min(mask_w - 1, orig_x))
        orig_y = max(0, min(mask_h - 1, orig_y))

        # Debug output
        if self.tracing_active:
            self.parent_tab.status_label.setText(
                f"Zoom: {self.zoom_level:.2f}x | Pos: ({pos.x()},{pos.y()}) Offset: ({x_offset:.1f},{y_offset:.1f}) → Rel: ({x:.1f},{y:.1f}) → Mask: ({orig_x},{orig_y})"
            )

        return (orig_x, orig_y)

    def handle_mouse_action(self, pos: QPoint):
        """Handle mouse click/drag based on current mode"""
        if self.parent_tab is None or self.parent_tab.current_mask is None:
            return

        coords = self.get_mask_coordinates(pos)
        if not coords:
            return

        orig_x, orig_y = coords

        # Perform action based on mode
        if self.parent_tab.delete_mode_btn.isChecked():
            self.delete_at_position(orig_x, orig_y)

    def delete_at_position(self, x, y):
        """Delete the mask region at the given position"""
        mask = self.parent_tab.current_mask
        if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1]:
            label_to_delete = mask[y, x]
            if label_to_delete > 0:
                self.parent_tab.remember_mask_edit()
                mask[mask == label_to_delete] = 0
                self.parent_tab.mark_mask_dirty()
                self.parent_tab.update_display()
                self.parent_tab.status_label.setText(f"Deleted label {label_to_delete}")

    def fill_polygon(self):
        """Fill the traced polygon with a new mask label"""
        if len(self.polygon_points) < 3:
            return

        mask = self.parent_tab.current_mask

        self.parent_tab.remember_mask_edit()

        # Get next available label ID
        max_label = int(mask.max()) + 1

        # Convert polygon points to numpy array
        polygon = np.array(self.polygon_points, dtype=np.int32)

        # Use OpenCV to fill polygon if available, otherwise use PIL
        try:
            import cv2
            # Create a temporary mask for the polygon
            temp_mask = np.zeros(mask.shape, dtype=np.uint8)
            # cv2.fillPoly expects points in (x,y) format, same as polylines
            cv2.fillPoly(temp_mask, [polygon], 1)
            # Apply to main mask only where background
            mask[(temp_mask == 1) & (mask == 0)] = max_label
        except ImportError:
            # Fallback to PIL
            if PILImage and ImageDraw:
                temp_img = PILImage.new('L', (mask.shape[1], mask.shape[0]), 0)
                draw = ImageDraw.Draw(temp_img)
                # Convert to list of tuples for PIL
                poly_coords = [(int(x), int(y)) for x, y in self.polygon_points]
                draw.polygon(poly_coords, fill=255)
                temp_mask = np.array(temp_img) > 0
                mask[temp_mask & (mask == 0)] = max_label

        self.parent_tab.mark_mask_dirty()
        self.parent_tab.update_display()



class WorkerThread(QThread):
    """Generic worker thread for running background tasks"""
    finished = pyqtSignal(bool, str)
    progress = pyqtSignal(str)

    def __init__(self, func, *args, **kwargs):
        super().__init__()
        self.func = func
        self.args = args
        self.kwargs = kwargs

    def run(self):
        try:
            result = self.func(*self.args, **self.kwargs, progress_callback=self.progress.emit)
            self.finished.emit(True, str(result))
        except Exception as e:
            self.finished.emit(False, str(e))


class PlateGrid(QTableWidget):
    """A plate-shaped table that accepts a block pasted straight from Excel.

    Ctrl+V / Cmd+V pastes the clipboard into the grid. A block that carries its
    own 1..N / A..P labels lands where those labels say; an unlabelled block
    lands with its top-left cell at the selected well, the way a spreadsheet
    paste behaves. Delete / Backspace clears the selected wells.
    """

    pasted = pyqtSignal(dict)       # {well: value}
    cleared = pyqtSignal(list)      # [well, ...]

    def __init__(self, plate_format: int = DEFAULT_PLATE_FORMAT, parent=None):
        super().__init__(parent)
        self.plate_format = int(plate_format)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.reshape(self.plate_format)

    def reshape(self, plate_format: int) -> None:
        self.plate_format = int(plate_format)
        n_rows, n_columns = PLATE_FORMATS[self.plate_format]
        self.setRowCount(n_rows)
        self.setColumnCount(n_columns)
        self.setVerticalHeaderLabels(row_letters(n_rows))
        self.setHorizontalHeaderLabels([str(n) for n in range(1, n_columns + 1)])
        for column in range(n_columns):
            self.setColumnWidth(column, 64)

    def well_at(self, row: int, column: int) -> str:
        return f"{row_letters(self.rowCount())[row]}{column + 1}"

    def keyPressEvent(self, event):
        if event.matches(QKeySequence.StandardKey.Paste):
            text = QApplication.clipboard().text()
            if text.strip():
                anchor = (max(0, self.currentRow()), max(0, self.currentColumn()))
                values = parse_clipboard_grid(text, self.plate_format, anchor)
                if values:
                    self.pasted.emit(values)
            event.accept()
            return
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            wells = sorted({self.well_at(index.row(), index.column())
                            for index in self.selectedIndexes()})
            if wells:
                self.cleared.emit(wells)
            event.accept()
            return
        super().keyPressEvent(event)


class FileOrganizationTab(QWidget):
    """Tab for organizing raw image files by wavelength"""

    step_completed = pyqtSignal(dict)  # Signal to notify completion with output data
    #: Emitted with True when timelapse mode (confocal only) becomes active, so the
    #: main window can show the tracking and time-course steps.
    timelapse_changed = pyqtSignal(bool)
    SUPPORTED_IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}

    def __init__(self, parent=None):
        super().__init__(parent)
        # Folder-layer settings to restore when timelapse mode is switched off.
        self._layers_before_timelapse = None
        self.experiment_records = []
        self.metadata_errors = []
        self.metadata_overrides = {}
        self._syncing_roles = False
        self._loading_metadata_table = False
        # Cytation 5 state. Kept apart from every confocal setting, so switching
        # systems and back restores each exactly as it was left.
        self.plate_map = PlateMap(plate_format=DEFAULT_PLATE_FORMAT)
        self._wells_with_images = []
        # Channel selections remembered per naming system.
        self._channel_memory = {
            NAMING_CONFOCAL: {"segmentation": "488nm", "signals": ["640nm"]},
            NAMING_CYTATION: {"segmentation": "RFP", "signals": ["RFP"]},
        }
        self._active_naming = NAMING_CONFOCAL
        self.init_ui()
        self.naming_system_combo.currentIndexChanged.connect(self._naming_system_changed)
        self.seg_reference_kind.currentIndexChanged.connect(self._warn_lumen_reference)
        self.seg_wavelength.currentTextChanged.connect(self._select_dic_reference)

    def _select_dic_reference(self, value):
        if str(value).strip().upper() == 'DIC':
            self.seg_reference_kind.setCurrentIndex(self.seg_reference_kind.findData('dic'))
        elif self.seg_reference_kind.currentData() == 'dic':
            self.seg_reference_kind.setCurrentIndex(self.seg_reference_kind.findData('membrane'))

    def _warn_lumen_reference(self):
        if self.seg_reference_kind.currentData() == "lumen":
            QMessageBox.warning(self, "Lumen reference: experimental", LUMEN_REFERENCE_WARNING)

    @staticmethod
    def _supported_image_file(file_path: Path) -> bool:
        return file_path.suffix.lower() in {".tif", ".tiff", ".png", ".jpg", ".jpeg"}

    def _run_flatfield_correction(self, source_dir: Path, output_dir: Path, label: str) -> bool:
        """Apply the shared calibration to a fluorescence image tree."""
        script = Path(__file__).parent / "preprocess_flatfield.py"
        cmd = [
            sys.executable, str(script),
            "--input-dir", str(source_dir),
            "--output-dir", str(output_dir),
            "--micron-per-pixel", str(self.flatfield_micron_per_pixel.value()),
            "--smoothing-um", str(self.flatfield_smoothing_um.value()),
            "--reference-dir", self.flatfield_reference.text().strip(),
            "--min-field", str(self.flatfield_min_field.value()),
        ]
        dark_dir = self.dark_frame_edit.text().strip()
        if dark_dir:
            cmd.extend(["--dark-frame-dir", dark_dir])
        elif self.camera_offset_known.isChecked():
            cmd.extend(["--camera-offset", str(self.camera_offset_value.value())])

        self.log_text.append(f"[{label}] " + " ".join(cmd))
        process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", bufsize=1, env=subprocess_environment(),
            **subprocess_flags(),
        )
        for line in process.stdout:
            self.log_text.append(line.rstrip())
            QApplication.processEvents()
        process.wait()
        if process.returncode != 0:
            self.log_text.append(f"[{label}] flat-field correction failed (code {process.returncode})")
            return False
        return True

    def init_ui(self):
        layout = QVBoxLayout()

        # Input directory
        input_group = QGroupBox("Input Directory")
        input_layout = QVBoxLayout()

        input_row = QHBoxLayout()
        self.input_dir_edit = QLineEdit()
        input_browse = QPushButton("Browse...")
        input_browse.clicked.connect(self.browse_input_dir)
        input_row.addWidget(QLabel("Input Folder:"))
        input_row.addWidget(self.input_dir_edit)
        input_row.addWidget(input_browse)
        input_layout.addLayout(input_row)

        input_group.setLayout(input_layout)
        layout.addWidget(input_group)

        # Which filename grammar these images follow. The two systems are kept
        # fully separate: each has its own parser, channel names, level names and
        # settings, and switching back restores the other exactly as it was left.
        naming_group = QGroupBox("Naming System")
        naming_layout = QHBoxLayout()
        naming_layout.addWidget(QLabel("Images were named by:"))
        self.naming_system_combo = QComboBox()
        for key, label in NAMING_SYSTEMS:
            self.naming_system_combo.addItem(label, key)
        self.naming_system_combo.setToolTip(
            "Confocal: names such as Initial_CAPS_4_2_w1488.TIF.\n"
            "Cytation 5: names written by Gen5, such as B4_01_1_12_RFP_001.tif - "
            "well, read step, channel number, image, channel, time point. Condition "
            "and replicate come from a plate map."
        )
        naming_layout.addWidget(self.naming_system_combo)
        naming_layout.addStretch()
        naming_group.setLayout(naming_layout)
        layout.addWidget(naming_group)

        # Wavelength selection
        wavelength_group = QGroupBox("Channel Configuration")
        wavelength_layout = QVBoxLayout()

        seg_row = QHBoxLayout()
        seg_row.addWidget(QLabel("Segmentation Channel:"))
        self.seg_wavelength = QComboBox()
        self.seg_wavelength.addItems(["405nm", "488nm", "561nm", "640nm", "DIC"])
        self.seg_wavelength.setCurrentText("488nm")
        seg_row.addWidget(self.seg_wavelength)
        seg_row.addStretch()
        wavelength_layout.addLayout(seg_row)

        reference_row = QHBoxLayout()
        reference_row.addWidget(QLabel("Segmentation image labels:"))
        self.seg_reference_kind = QComboBox()
        self.seg_reference_kind.addItem("Membrane (center band on fluorescence peak)", "membrane")
        self.seg_reference_kind.addItem("Lumen (center band on lumen edge)", "lumen")
        self.seg_reference_kind.addItem("Other / use mask perimeter", "mask")
        self.seg_reference_kind.addItem("DIC bead mask (fixed surface capture)", "dic")
        self.seg_reference_kind.setToolTip(
            "The segmentation image locates the measurement contour for every signal channel. "
            "Membrane uses its local peak; lumen uses its steepest outward fall. "
            "Channel alignment and signal-specific background exclusions are configured in Step 4.")
        reference_row.addWidget(self.seg_reference_kind)
        wavelength_layout.addLayout(reference_row)

        sig_row = QHBoxLayout()
        sig_row.addWidget(QLabel("Signal Channels:"))
        self.signal_channel_list = QListWidget()
        self.signal_channel_list.setMaximumHeight(115)
        for channel in ["405nm", "488nm", "561nm", "640nm", "DIC"]:
            item = QListWidgetItem(channel)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                Qt.CheckState.Checked if channel == "640nm" else Qt.CheckState.Unchecked
            )
            self.signal_channel_list.addItem(item)
        sig_row.addWidget(self.signal_channel_list)
        signal_hint = QLabel(
            "Check every channel to quantify. The segmentation channel may also be a signal."
        )
        signal_hint.setWordWrap(True)
        signal_hint.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        sig_row.addWidget(signal_hint)
        wavelength_layout.addLayout(sig_row)

        wavelength_group.setLayout(wavelength_layout)
        layout.addWidget(wavelength_group)

        # Folder role, identifier interpretation, level naming, and preview.
        hierarchy_group = QGroupBox("Experiment Hierarchy Preview")
        hierarchy_layout = QVBoxLayout()

        # Two fully separate naming systems share this group. Each has its own
        # panel; switching the system swaps the panel, the channel names and the
        # preview columns, and never touches the other system's settings.
        self.naming_stack = QStackedWidget()
        self.confocal_panel = QWidget()
        confocal_layout = QVBoxLayout()
        confocal_layout.setContentsMargins(0, 0, 0, 0)

        # Timelapse mode belongs to the confocal system. It fixes the folder
        # layout to one folder per time point; everything else in Step 1 is as
        # usual, and only with it on do the tracking and time-course steps appear.
        self.timelapse_mode = QCheckBox("Timelapse mode: each subfolder is one time point")
        self.timelapse_mode.setToolTip(
            "For timelapse data laid out as <data>/0min, <data>/5min, ... with the same "
            "file name for the same field of view in every time-point folder.\n"
            "Adds a step after Step 4 that matches each vesicle across time points, and "
            "a step after Step 6 that plots each vesicle over time."
        )
        confocal_layout.addWidget(self.timelapse_mode)
        self.timelapse_hint = QLabel(
            "Timelapse mode: every folder directly inside the data folder is one time point "
            "(0min, 5min, 10min ...), and an image keeps the same file name in every "
            "time-point folder - that is how the same field of view is recognised. Type the "
            "condition for this session under Shared condition 1. Steps 2 to 6 run as usual "
            "on every time point; the tracking step after Step 4 then follows each vesicle "
            "through time."
        )
        self.timelapse_hint.setWordWrap(True)
        self.timelapse_hint.setStyleSheet("QLabel { color: #1a5e9a; }")
        self.timelapse_hint.setVisible(False)
        confocal_layout.addWidget(self.timelapse_hint)

        # Subfolder layers. Each layer of folders below the data folder carries one
        # hierarchy level; because the three roles are distinct, at most two of them
        # can be conditions. Roles are read outermost-folder-first, so a file that
        # sits one layer shallower simply leaves the deepest role unfilled.
        folder_row = QHBoxLayout()
        folder_row.addWidget(QLabel("Subfolder layers:"))
        self.folder_layer_spin = QSpinBox()
        self.folder_layer_spin.setRange(0, MAX_FOLDER_LAYERS)
        self.folder_layer_spin.setValue(1)
        self.folder_layer_spin.setToolTip(
            "How many levels of folders sit between the data folder and the images. "
            "Detected automatically when you choose a data folder."
        )
        folder_row.addWidget(self.folder_layer_spin)
        self.folder_role_labels = []
        self.folder_role_combos = []
        for layer in range(MAX_FOLDER_LAYERS):
            if layer == 0:
                caption = "Layer 1 (outermost) is:"
            else:
                caption = f"Layer {layer + 1} is:"
            label = QLabel(caption)
            combo = QComboBox()
            combo.addItems(list(FOLDER_ROLES))
            combo.setCurrentText(FOLDER_ROLES[min(layer, len(FOLDER_ROLES) - 1)])
            combo.currentTextChanged.connect(
                lambda _text, index=layer: self._folder_role_changed(index)
            )
            folder_row.addWidget(label)
            folder_row.addWidget(combo)
            self.folder_role_labels.append(label)
            self.folder_role_combos.append(combo)
        folder_row.addStretch()
        confocal_layout.addLayout(folder_row)
        self.folder_layer_spin.valueChanged.connect(self._folder_layers_changed)
        self.timelapse_mode.toggled.connect(self._timelapse_toggled)

        # A role that no folder layer supplies takes one value for the whole session.
        shared_row = QHBoxLayout()
        self.shared_value_labels = {}
        self.shared_value_edits = {}
        for role in FOLDER_ROLES:
            label = QLabel(f"Shared {role.lower()}:")
            edit = QLineEdit()
            edit.setMaximumWidth(170)
            edit.setPlaceholderText(
                "blank = none" if role == "Condition 2" else "applies to every image"
            )
            edit.editingFinished.connect(self._rescan_if_ready)
            shared_row.addWidget(label)
            shared_row.addWidget(edit)
            self.shared_value_labels[role] = label
            self.shared_value_edits[role] = edit
        self.shared_value_edits["Time-point"].setText("Timepoint 1")
        shared_row.addStretch()
        confocal_layout.addLayout(shared_row)

        folder_hint = QLabel(
            "Folders are read from the data folder inward: with two layers, "
            "<data>/CAPS_deltaCCS-SBP/2hr makes CAPS_deltaCCS-SBP the layer-1 role and "
            "2hr the layer-2 role. Images sitting shallower than the configured depth "
            "keep the layers they do have and leave the rest blank."
        )
        folder_hint.setWordWrap(True)
        folder_hint.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        confocal_layout.addWidget(folder_hint)
        self._update_folder_layer_widgets()

        role_row = QHBoxLayout()
        role_row.addWidget(QLabel("First number (three-number names):"))
        self.identifier_1_role = QComboBox()
        self.identifier_1_role.addItems(list(IDENTIFIER_ROLES))
        self.identifier_1_role.setCurrentText(DEFAULT_IDENTIFIER_ROLES[0])
        role_row.addWidget(self.identifier_1_role)
        role_row.addWidget(QLabel("Second number:"))
        self.identifier_2_role = QComboBox()
        self.identifier_2_role.addItems(
            [role for role in IDENTIFIER_ROLES if role != DEFAULT_IDENTIFIER_ROLES[0]]
        )
        self.identifier_2_role.setCurrentText(DEFAULT_IDENTIFIER_ROLES[1])
        role_row.addWidget(self.identifier_2_role)
        role_row.addStretch()
        confocal_layout.addLayout(role_row)
        self.identifier_1_role.currentTextChanged.connect(
            lambda: self._sync_identifier_roles(self.identifier_1_role)
        )
        self.identifier_2_role.currentTextChanged.connect(
            lambda: self._sync_identifier_roles(self.identifier_2_role)
        )
        role_hint = QLabel(
            "The final number is always the Image. The first two take two unique roles; "
            "an unselected Replicate defaults to 1, and an unselected sub-level is absent. "
            "One- and two-number filenames are unaffected."
        )
        role_hint.setWordWrap(True)
        role_hint.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        confocal_layout.addWidget(role_hint)

        # Give the generic levels meaningful names once, here, so that every
        # later table, CSV column header, and figure axis reads in your terms
        # rather than "sub_2".
        names_row = QHBoxLayout()
        names_row.addWidget(QLabel("Name your levels:"))
        self.level_name_edits = {}
        for level in ("condition_2", "timepoint", "subcondition", "sub_2", "sub_3"):
            names_row.addWidget(QLabel(f"{DEFAULT_LEVEL_NAMES[level]} →"))
            edit = QLineEdit(DEFAULT_LEVEL_NAMES[level])
            edit.setMaximumWidth(130)
            edit.editingFinished.connect(self._level_names_changed)
            self.level_name_edits[level] = edit
            names_row.addWidget(edit)
        names_row.addStretch()
        confocal_layout.addLayout(names_row)

        advanced_row = QHBoxLayout()
        self.allow_alphanumeric_levels = QCheckBox("Allow letters in sub-levels (A, B, 2x)")
        self.allow_alphanumeric_levels.setToolTip(
            "Off by default. When on, the identifiers before the image number may "
            "contain letters. This changes how some names split, so check the preview."
        )
        self.allow_alphanumeric_levels.toggled.connect(self._rescan_if_ready)
        advanced_row.addWidget(self.allow_alphanumeric_levels)
        advanced_row.addWidget(QLabel("Custom pattern (optional):"))
        self.custom_pattern_edit = QLineEdit()
        self.custom_pattern_edit.setPlaceholderText(
            r"regex with named groups, e.g. donor(?P<sub_2>[A-Z])-img(?P<image_number>\d+)"
        )
        self.custom_pattern_edit.editingFinished.connect(self._rescan_if_ready)
        advanced_row.addWidget(self.custom_pattern_edit)
        confocal_layout.addLayout(advanced_row)
        self.confocal_panel.setLayout(confocal_layout)
        self.naming_stack.addWidget(self.confocal_panel)
        self.cytation_panel = self._build_cytation_panel()
        self.naming_stack.addWidget(self.cytation_panel)
        hierarchy_layout.addWidget(self.naming_stack)

        preview_button = QPushButton("Scan Names / Refresh Preview")
        preview_button.clicked.connect(self.scan_metadata)
        self.clear_overrides_button = QPushButton("Clear Manual Corrections")
        self.clear_overrides_button.clicked.connect(self.clear_overrides)
        preview_row = QHBoxLayout()
        preview_row.addWidget(preview_button)
        preview_row.addWidget(self.clear_overrides_button)
        hierarchy_layout.addLayout(preview_row)

        self.metadata_summary = QLabel("Select a data folder, then scan its image names.")
        self.metadata_summary.setWordWrap(True)
        hierarchy_layout.addWidget(self.metadata_summary)

        self.edit_hint = QLabel(self.CONFOCAL_EDIT_HINT)
        self.edit_hint.setWordWrap(True)
        self.edit_hint.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        hierarchy_layout.addWidget(self.edit_hint)

        self.metadata_table = QTableWidget()
        self.metadata_table.setColumnCount(self.METADATA_COLUMN_COUNT)
        self._refresh_metadata_headers()
        self.metadata_table.setMinimumHeight(240)
        self.metadata_table.itemChanged.connect(self._metadata_cell_edited)
        hierarchy_layout.addWidget(self.metadata_table)

        hierarchy_group.setLayout(hierarchy_layout)
        layout.addWidget(hierarchy_group)

        # Output folders
        output_group = QGroupBox("Output Folders")
        output_layout = QVBoxLayout()

        seg_out_row = QHBoxLayout()
        self.seg_output_edit = QLineEdit()
        seg_out_browse = QPushButton("Browse...")
        seg_out_browse.clicked.connect(lambda: self.browse_output_dir(self.seg_output_edit))
        seg_out_row.addWidget(QLabel("Segmentation Output:"))
        seg_out_row.addWidget(self.seg_output_edit)
        seg_out_row.addWidget(seg_out_browse)
        output_layout.addLayout(seg_out_row)

        sig_out_row = QHBoxLayout()
        self.sig_output_edit = QLineEdit()
        sig_out_browse = QPushButton("Browse...")
        sig_out_browse.clicked.connect(lambda: self.browse_output_dir(self.sig_output_edit))
        sig_out_row.addWidget(QLabel("Signal Output Root:"))
        sig_out_row.addWidget(self.sig_output_edit)
        sig_out_row.addWidget(sig_out_browse)
        output_layout.addLayout(sig_out_row)

        output_group.setLayout(output_layout)
        layout.addWidget(output_group)

        # Options
        options_group = QGroupBox("Options")
        options_layout = QVBoxLayout()
        self.ignore_thumbnails = QCheckBox("Ignore thumbnail files")
        self.ignore_thumbnails.setChecked(True)
        options_layout.addWidget(self.ignore_thumbnails)

        self.apply_flatfield = QCheckBox("Also write flat-field corrected copies (originals are kept)")
        self.apply_flatfield.setChecked(False)
        options_layout.addWidget(self.apply_flatfield)

        ref_row=QHBoxLayout()
        ref_row.addWidget(QLabel("Fluorescein reference images:"))
        self.flatfield_reference=QLineEdit()
        self.flatfield_reference.setPlaceholderText("Separate calibration folder · shared by all fluorescence channels")
        ref_row.addWidget(self.flatfield_reference)
        ref_button=QPushButton("Browse…")
        ref_button.clicked.connect(lambda:self.browse_output_dir(self.flatfield_reference))
        ref_row.addWidget(ref_button);options_layout.addLayout(ref_row)
        flatfield_widgets=[self.flatfield_reference,ref_button]
        for widget in flatfield_widgets:widget.setEnabled(False)

        def _flatfield_row(label, widget):
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            row.addWidget(widget)
            row.addStretch()
            options_layout.addLayout(row)
            widget.setEnabled(False)
            flatfield_widgets.append(widget)

        self.flatfield_micron_per_pixel = QDoubleSpinBox()
        self.flatfield_micron_per_pixel.setRange(0.0001, 10.0)
        self.flatfield_micron_per_pixel.setDecimals(4)
        self.flatfield_micron_per_pixel.setValue(0.233)
        self.flatfield_micron_per_pixel.setSuffix(" µm/px")
        _flatfield_row("Pixel calibration:", self.flatfield_micron_per_pixel)

        self.flatfield_smoothing_um = QDoubleSpinBox()
        self.flatfield_smoothing_um.setRange(1.0, 200.0)
        self.flatfield_smoothing_um.setValue(18.0)
        self.flatfield_smoothing_um.setSingleStep(1.0)
        self.flatfield_smoothing_um.setSuffix(" µm")
        _flatfield_row("Illumination-field smoothing:", self.flatfield_smoothing_um)


        self.flatfield_min_field = QDoubleSpinBox()
        self.flatfield_min_field.setRange(0.05, 0.95)
        self.flatfield_min_field.setDecimals(2)
        self.flatfield_min_field.setSingleStep(0.05)
        self.flatfield_min_field.setValue(0.30)
        self.flatfield_min_field.setToolTip("Field values below this are written as NaN rather than amplified")
        _flatfield_row("Minimum invertible field value:", self.flatfield_min_field)

        self.camera_offset_known = QCheckBox("Detector pedestal is known:")
        self.camera_offset_known.setChecked(True)
        options_layout.addWidget(self.camera_offset_known)
        self.camera_offset_value = QDoubleSpinBox()
        self.camera_offset_value.setRange(0.0, 65535.0)
        self.camera_offset_value.setDecimals(2)
        self.camera_offset_value.setValue(100.0)
        self.camera_offset_value.setSuffix(" counts")
        self.camera_offset_value.setEnabled(True)
        self.camera_offset_known.toggled.connect(self.camera_offset_value.setEnabled)
        _flatfield_row("Detector pedestal (camera offset):", self.camera_offset_value)
        flatfield_widgets.remove(self.camera_offset_value)
        self.camera_offset_value.setEnabled(self.camera_offset_known.isChecked())
        self.camera_offset_known.setToolTip("Confocal preset: 100 raw counts for your iXon3, assumed Baseline Clamp. Override or uncheck for other acquisitions. Plate-reader settings are separate.")
        self._offset_memory = {NAMING_CONFOCAL: (True, 100.0), NAMING_CYTATION: (False, 0.0)}

        dark_row = QHBoxLayout()
        dark_row.addWidget(QLabel("Dark-frame folder (optional, best):"))
        self.dark_frame_edit = QLineEdit()
        self.dark_frame_edit.setPlaceholderText("Folder of shutter-closed frames at the same exposure")
        dark_browse = QPushButton("Browse...")
        dark_browse.clicked.connect(lambda: self.browse_output_dir(self.dark_frame_edit))
        dark_row.addWidget(self.dark_frame_edit)
        dark_row.addWidget(dark_browse)
        options_layout.addLayout(dark_row)

        def _toggle_flatfield(enabled):
            for widget in flatfield_widgets:
                widget.setEnabled(enabled)
            self.camera_offset_value.setEnabled(self.camera_offset_known.isChecked())
            self.dark_frame_edit.setEnabled(enabled)
            dark_browse.setEnabled(enabled)

        self.dark_frame_edit.setEnabled(False)
        dark_browse.setEnabled(False)
        self.apply_flatfield.toggled.connect(_toggle_flatfield)

        hint_label = QLabel(
            "One fluorescein reference set corrects all fluorescence channels; DIC stays raw. "
            "Use uniform, non-clipped reference exposures at matching image geometry. "
            "The manifest identifies the shared reference. Original images are kept."
        )
        hint_label.setWordWrap(True)
        hint_label.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        options_layout.addWidget(hint_label)

        options_group.setLayout(options_layout)
        layout.addWidget(options_group)

        # Run button
        self.run_button = QPushButton("Organize Files")
        self.run_button.clicked.connect(self.run_organization)
        layout.addWidget(self.run_button)

        # Next step button
        self.next_button = QPushButton("Next: Cellpose Segmentation →")
        self.next_button.clicked.connect(self.go_to_next_step)
        self.next_button.setEnabled(False)
        self.next_button.setStyleSheet("QPushButton:enabled { background-color: #2196F3; color: white; font-weight: bold; }")
        layout.addWidget(self.next_button)

        # Log
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(150)
        layout.addWidget(QLabel("Log:"))
        layout.addWidget(self.log_text)

        layout.addStretch()
        self.setLayout(layout)

    def browse_input_dir(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Select Input Directory")
        if dir_path:
            self.input_dir_edit.setText(dir_path)
            # Auto-populate output folders
            parent = Path(dir_path).parent
            self.seg_output_edit.setText(str(parent / "Segmentation"))
            self.sig_output_edit.setText(str(parent / "Signal"))
            # Gen5 exports are one flat folder per experiment, so subfolder
            # layers belong to the confocal system only.
            if not self.is_cytation() and not self.is_timelapse():
                self._autodetect_folder_layers()
            self.scan_metadata()

    # ------------------------------------------------------------------
    # Hierarchy configuration
    # ------------------------------------------------------------------

    #: Preview table columns that map onto an override key.
    OVERRIDE_COLUMNS = {
        1: "condition", 2: "condition_2", 3: "timepoint", 4: "subcondition",
        5: "sub_2", 6: "sub_3", 7: "replicate", 8: "image_number", 9: "wavelength",
    }
    #: Columns the preview fills but never accepts an override for.
    METADATA_READONLY_COLUMNS = (0, 10)
    METADATA_COLUMN_COUNT = 11

    #: Channel names the confocal system offers, as it always has.
    CONFOCAL_CHANNELS = ("405nm", "488nm", "561nm", "640nm", "DIC")

    #: The Cytation preview is read-only: condition and replicate are edited in
    #: the plate map, which is the single place they come from.
    CYTATION_PREVIEW_HEADERS = (
        "Source", "Well", "Condition", "Condition 2", "Replicate",
        "Read step", "Time point", "Image", "Channel", "Saved name",
    )
    CONFOCAL_EDIT_HINT = (
        "Rows in white parsed cleanly. Rows in red could not be parsed — type values "
        "into the hierarchy cells to correct them by hand; a wavelength and an image "
        "number are enough to rescue a file. Corrections apply to that file only and "
        "never rename anything on disk."
    )
    CYTATION_EDIT_HINT = (
        "Rows in white are ready. Rows in red name the fix: a well missing from the "
        "plate map, or a channel not in the channel list. Condition and replicate are "
        "edited in the plate map above, not here. Nothing on disk is renamed."
    )

    # ------------------------------------------------------------------
    # Naming system
    # ------------------------------------------------------------------

    def naming_system(self) -> str:
        combo = getattr(self, "naming_system_combo", None)
        return str(combo.currentData() or NAMING_CONFOCAL) if combo else NAMING_CONFOCAL

    def is_cytation(self) -> bool:
        return self.naming_system() == NAMING_CYTATION

    def set_naming_system(self, system: str) -> None:
        index = self.naming_system_combo.findData(system)
        if index >= 0:
            self.naming_system_combo.setCurrentIndex(index)

    def _naming_system_changed(self, _index=None):
        """Swap panel, channel names and preview columns; keep both settings."""
        previous = self._active_naming
        self._offset_memory[previous] = (self.camera_offset_known.isChecked(), self.camera_offset_value.value())
        known, value = self._offset_memory.get(self.naming_system(), (False, 0.0))
        self.camera_offset_known.setChecked(known)
        self.camera_offset_value.setValue(value)
        self._remember_channels(previous)
        system = self.naming_system()
        self._active_naming = system
        self.naming_stack.setCurrentWidget(
            self.cytation_panel if system == NAMING_CYTATION else self.confocal_panel)
        self._populate_channel_pickers(system)
        cytation = system == NAMING_CYTATION
        self.clear_overrides_button.setVisible(not cytation)
        self.edit_hint.setText(self.CYTATION_EDIT_HINT if cytation else self.CONFOCAL_EDIT_HINT)
        self.metadata_table.setColumnCount(
            len(self.CYTATION_PREVIEW_HEADERS) if cytation else self.METADATA_COLUMN_COUNT)
        self._refresh_metadata_headers()
        self.experiment_records, self.metadata_errors = [], []
        self.metadata_table.setRowCount(0)
        # Timelapse mode lives inside the confocal system.
        self.timelapse_changed.emit(self.is_timelapse())
        self._rescan_if_ready()

    # ---- channel pickers ---------------------------------------------

    def cytation_channels(self):
        return normalise_channels(
            self.cytation_channel_list.item(i).text()
            for i in range(self.cytation_channel_list.count())
        )

    def _channel_names(self, system: str):
        if system == NAMING_CYTATION:
            return list(self.cytation_channels())
        return list(self.CONFOCAL_CHANNELS)

    def _remember_channels(self, system: str) -> None:
        self._channel_memory[system] = {
            "segmentation": self.seg_wavelength.currentText(),
            "reference_kind": self.seg_reference_kind.currentData(),
            "signals": [
                self.signal_channel_list.item(i).text()
                for i in range(self.signal_channel_list.count())
                if self.signal_channel_list.item(i).checkState() == Qt.CheckState.Checked
            ],
        }

    def _populate_channel_pickers(self, system: str) -> None:
        """Fill the segmentation and signal pickers with this system's names."""
        names = self._channel_names(system)
        memory = self._channel_memory.get(system, {})
        reference_index = self.seg_reference_kind.findData(memory.get("reference_kind", "mask" if system == NAMING_CYTATION else "membrane"))
        if reference_index >= 0:
            self.seg_reference_kind.setCurrentIndex(reference_index)
        self.seg_wavelength.blockSignals(True)
        self.seg_wavelength.clear()
        self.seg_wavelength.addItems(names)
        segmentation = memory.get("segmentation", "")
        if segmentation in names:
            self.seg_wavelength.setCurrentText(segmentation)
        self.seg_wavelength.blockSignals(False)

        wanted = {str(n).casefold() for n in memory.get("signals", [])}
        self.signal_channel_list.clear()
        for name in names:
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if name.casefold() in wanted
                               else Qt.CheckState.Unchecked)
            self.signal_channel_list.addItem(item)

    # ---- the Cytation panel ------------------------------------------

    def _build_cytation_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)

        gen5_hint = QLabel(
            "Gen5 names each image Well_ReadStep_ChannelNo_Image_Channel_Time, "
            "e.g. B4_01_1_12_RFP_001. Read step and time point become levels only "
            "when they vary across the folder. Condition and replicate come from the "
            "plate map below; the well is always kept in the saved file name."
        )
        gen5_hint.setWordWrap(True)
        gen5_hint.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        layout.addWidget(gen5_hint)

        channel_row = QHBoxLayout()
        channel_row.addWidget(QLabel("Cytation channel names:"))
        self.cytation_channel_list = QListWidget()
        self.cytation_channel_list.setMaximumHeight(92)
        self.cytation_channel_list.setToolTip(
            "Channel names exactly as your Gen5 protocol writes them into file "
            "names. Matching ignores case, spaces and underscores. Double-click to "
            "rename."
        )
        for name in DEFAULT_CYTATION_CHANNELS:
            self._add_cytation_channel_item(name)
        self.cytation_channel_list.itemChanged.connect(self._cytation_channels_changed)
        channel_row.addWidget(self.cytation_channel_list)
        channel_buttons = QVBoxLayout()
        add_channel = QPushButton("Add...")
        add_channel.clicked.connect(self.add_cytation_channel)
        remove_channel = QPushButton("Remove")
        remove_channel.clicked.connect(self.remove_cytation_channel)
        channel_buttons.addWidget(add_channel)
        channel_buttons.addWidget(remove_channel)
        channel_buttons.addStretch()
        channel_row.addLayout(channel_buttons)
        layout.addLayout(channel_row)

        plate_row = QHBoxLayout()
        plate_row.addWidget(QLabel("Plate:"))
        self.plate_format_combo = QComboBox()
        for wells in sorted(PLATE_FORMATS, reverse=True):
            self.plate_format_combo.addItem(f"{wells}-well", wells)
        self.plate_format_combo.setCurrentIndex(
            self.plate_format_combo.findData(DEFAULT_PLATE_FORMAT))
        self.plate_format_combo.currentIndexChanged.connect(self._plate_format_changed)
        plate_row.addWidget(self.plate_format_combo)
        plate_row.addWidget(QLabel("Editing layer:"))
        self.plate_layer_combo = QComboBox()
        for key, title in PLATE_LAYERS:
            self.plate_layer_combo.addItem(title, key)
        self.plate_layer_combo.currentIndexChanged.connect(self._refresh_plate_grid)
        plate_row.addWidget(self.plate_layer_combo)
        plate_row.addStretch()
        layout.addLayout(plate_row)

        self.plate_grid = PlateGrid(DEFAULT_PLATE_FORMAT)
        self.plate_grid.setMinimumHeight(260)
        self.plate_grid.itemChanged.connect(self._plate_cell_edited)
        self.plate_grid.pasted.connect(self._plate_pasted)
        self.plate_grid.cleared.connect(self._plate_cleared)
        layout.addWidget(self.plate_grid)

        plate_buttons = QHBoxLayout()
        for label, slot in (
            ("Import Plate Map...", self.import_plate_map),
            ("Save Plate Map...", self.save_plate_map),
            ("New Excel Template...", self.save_plate_template),
            ("Clear Layer", self.clear_plate_layer),
        ):
            button = QPushButton(label)
            button.clicked.connect(slot)
            plate_buttons.addWidget(button)
        layout.addLayout(plate_buttons)

        self.plate_status = QLabel("")
        self.plate_status.setWordWrap(True)
        layout.addWidget(self.plate_status)

        self.well_as_level = QCheckBox(
            "Also keep Well as a grouping level (one figure column per well)")
        self.well_as_level.setToolTip(
            "Off: wells are replicates, so Steps 4-6 group by condition and count each "
            "replicate well separately - what you want for statistics.\n"
            "On: each well is also its own level, for checking a plate for edge or "
            "position effects well by well."
        )
        self.well_as_level.toggled.connect(self._rescan_if_ready)
        layout.addWidget(self.well_as_level)

        panel.setLayout(layout)
        self._refresh_plate_grid()
        return panel

    def _add_cytation_channel_item(self, name: str) -> None:
        item = QListWidgetItem(str(name))
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
        self.cytation_channel_list.addItem(item)

    def add_cytation_channel(self):
        from PyQt6.QtWidgets import QInputDialog
        name, ok = QInputDialog.getText(
            self, "Add Channel", "Channel name as it appears in Gen5 file names:")
        name = name.strip()
        if not ok or not name:
            return
        if name.casefold() in {c.casefold() for c in self.cytation_channels()}:
            return
        self._add_cytation_channel_item(name)
        self._cytation_channels_changed()

    def remove_cytation_channel(self):
        row = self.cytation_channel_list.currentRow()
        if row < 0 or self.cytation_channel_list.count() <= 1:
            return
        self.cytation_channel_list.takeItem(row)
        self._cytation_channels_changed()

    def _cytation_channels_changed(self, _item=None):
        if self.is_cytation():
            self._remember_channels(NAMING_CYTATION)
            self._populate_channel_pickers(NAMING_CYTATION)
        self._rescan_if_ready()

    # ---- plate map ---------------------------------------------------

    def _plate_layer(self) -> str:
        return str(self.plate_layer_combo.currentData() or "condition")

    def _refresh_plate_grid(self, _index=None):
        """Draw the current layer, marking wells that have images but no mapping."""
        grid = self.plate_grid
        layer = self._plate_layer()
        values = self.plate_map.layer(layer)
        with_images = set(self._wells_with_images)
        grid.blockSignals(True)
        try:
            for row in range(grid.rowCount()):
                for column in range(grid.columnCount()):
                    well = grid.well_at(row, column)
                    value = values.get(well, "")
                    item = QTableWidgetItem("" if value in (None, "") else str(value))
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    item.setToolTip(well)
                    mapped = bool(self.plate_map.condition.get(well)) and well in self.plate_map.replicate
                    if well in with_images and not mapped:
                        item.setBackground(QColor("#ffd9d9"))
                    elif value not in (None, ""):
                        item.setBackground(QColor("#fff2cc"))
                    if well in with_images:
                        font = item.font()
                        font.setBold(True)
                        item.setFont(font)
                    grid.setItem(row, column, item)
        finally:
            grid.blockSignals(False)
        problems = self.plate_map.problems()
        status = self.plate_map.summary()
        if with_images:
            unmapped = [w for w in self._wells_with_images
                        if not (self.plate_map.condition.get(w) and w in self.plate_map.replicate)]
            status += (f". {len(with_images)} well(s) have images"
                       + (f"; {len(unmapped)} of them are not fully mapped (red)" if unmapped else ""))
        if problems:
            status += f". {len(problems)} layer mismatch(es): " + "; ".join(problems[:4])
        self.plate_status.setText(status + ".")
        self.plate_status.setStyleSheet(
            "QLabel { color: #8a2b2b; }" if problems else "QLabel { color: #444; }")

    def _plate_cell_edited(self, item):
        well = self.plate_grid.well_at(item.row(), item.column())
        try:
            self.plate_map.set_value(self._plate_layer(), well, item.text())
        except Exception as error:
            QMessageBox.warning(self, "Plate Map", f"{well}: {error}")
        self._refresh_plate_grid()
        self._rescan_if_ready()

    def _plate_pasted(self, values):
        layer = self._plate_layer()
        bad = []
        for well, value in values.items():
            try:
                self.plate_map.set_value(layer, well, value)
            except Exception as error:
                bad.append(f"{well}: {error}")
        if bad:
            QMessageBox.warning(
                self, "Some Cells Not Pasted",
                f"{len(bad)} cell(s) were not accepted:\n\n" + "\n".join(bad[:12]))
        self._refresh_plate_grid()
        self._rescan_if_ready()

    def _plate_cleared(self, wells):
        layer = self._plate_layer()
        for well in wells:
            self.plate_map.set_value(layer, well, "")
        self._refresh_plate_grid()
        self._rescan_if_ready()

    def _plate_format_changed(self, _index=None):
        wells = int(self.plate_format_combo.currentData() or DEFAULT_PLATE_FORMAT)
        if wells == self.plate_map.plate_format:
            return
        if self.plate_map.mapped_wells():
            answer = QMessageBox.question(
                self, "Change Plate Format",
                "Changing the plate format clears the plate map. Continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                self.plate_format_combo.blockSignals(True)
                self.plate_format_combo.setCurrentIndex(
                    self.plate_format_combo.findData(self.plate_map.plate_format))
                self.plate_format_combo.blockSignals(False)
                return
        self.plate_map = PlateMap(plate_format=wells)
        self.plate_grid.reshape(wells)
        self._refresh_plate_grid()
        self._rescan_if_ready()

    def set_plate_map(self, plate: PlateMap) -> None:
        self.plate_map = plate
        self.plate_format_combo.blockSignals(True)
        self.plate_format_combo.setCurrentIndex(
            self.plate_format_combo.findData(plate.plate_format))
        self.plate_format_combo.blockSignals(False)
        self.plate_grid.reshape(plate.plate_format)
        self._refresh_plate_grid()

    def import_plate_map(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Import Plate Map", "",
            "Plate maps (*.xlsx *.xlsm *.csv);;Excel (*.xlsx *.xlsm);;CSV (*.csv)")
        if not path:
            return
        try:
            plate = load_plate_map(Path(path), self.plate_map.plate_format)
        except Exception as error:
            QMessageBox.warning(self, "Could Not Import Plate Map", str(error))
            return
        self.set_plate_map(plate)
        self.log_text.append(f"Imported plate map: {path} ({plate.summary()})")
        self._rescan_if_ready()

    def save_plate_map(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Plate Map", "plate_map.csv", "CSV (*.csv)")
        if not path:
            return
        try:
            write_plate_map_csv(Path(path), self.plate_map)
            self.log_text.append(f"Saved plate map: {path}")
        except OSError as error:
            QMessageBox.warning(self, "Could Not Save", str(error))

    def save_plate_template(self):
        wells = self.plate_map.plate_format
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Excel Plate-Map Template", f"plate_map_template_{wells}.xlsx",
            "Excel (*.xlsx)")
        if not path:
            return
        try:
            from plate_template import write_plate_template
            write_plate_template(Path(path), wells)
            self.log_text.append(f"Wrote plate-map template: {path}")
        except Exception as error:
            QMessageBox.warning(self, "Could Not Write Template", str(error))

    def clear_plate_layer(self):
        layer = self._plate_layer()
        if not self.plate_map.layer(layer):
            return
        answer = QMessageBox.question(
            self, "Clear Layer",
            f"Clear every well's {self.plate_layer_combo.currentText()}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.plate_map.clear(layer)
            self._refresh_plate_grid()
            self._rescan_if_ready()

    def naming_settings(self) -> dict:
        """The active system's configuration, for the manifest."""
        if self.is_cytation():
            return self.cytation_settings()
        # Confocal writes nothing here unless timelapse mode is on, so a normal
        # manifest is byte-for-byte what earlier versions wrote.
        return {"timelapse": True} if self.is_timelapse() else {}

    # ---- timelapse mode (confocal) -------------------------------------

    def is_timelapse(self) -> bool:
        return not self.is_cytation() and self.timelapse_mode.isChecked()

    def set_timelapse(self, enabled: bool) -> None:
        self.timelapse_mode.setChecked(bool(enabled))

    def _timelapse_toggled(self, checked: bool) -> None:
        """Fix the layout to one time-point folder layer, or restore the old one."""
        if checked:
            self._layers_before_timelapse = (
                list(self.folder_roles()) if self.folder_layer_spin.value() else [],
                {role: edit.text() for role, edit in self.shared_value_edits.items()},
            )
            self.set_folder_layers(["Time-point"])
            self._seed_shared_condition()
        elif self._layers_before_timelapse is not None:
            roles, shared = self._layers_before_timelapse
            self.set_folder_layers(roles)
            for role, text in shared.items():
                self.shared_value_edits[role].setText(text)
            self._layers_before_timelapse = None
        self.folder_layer_spin.setEnabled(not checked)
        for combo in self.folder_role_combos:
            combo.setEnabled(not checked)
        self.timelapse_hint.setVisible(checked)
        self.timelapse_changed.emit(self.is_timelapse())
        self._rescan_if_ready()

    def _timelapse_report(self):
        """Coverage of the scanned records, or None outside timelapse mode."""
        if not self.is_timelapse():
            return None
        return timelapse_coverage(
            self.experiment_records, self._channel_key(self.seg_wavelength.currentText()))

    def cytation_settings(self) -> dict:
        """The Cytation 5 configuration, whichever system is active."""
        return {
            "plate_map": self.plate_map.to_dict(),
            "channels": list(self.cytation_channels()),
            "well_as_level": self.well_as_level.isChecked(),
        }

    def apply_cytation_settings(self, settings) -> None:
        settings = settings or {}
        channels = settings.get("channels")
        if channels:
            self.cytation_channel_list.blockSignals(True)
            self.cytation_channel_list.clear()
            for name in normalise_channels(channels):
                self._add_cytation_channel_item(name)
            self.cytation_channel_list.blockSignals(False)
        if settings.get("plate_map"):
            self.set_plate_map(PlateMap.from_dict(settings["plate_map"]))
        self.well_as_level.setChecked(bool(settings.get("well_as_level", False)))
        if self.is_cytation():
            self._populate_channel_pickers(NAMING_CYTATION)

    def _scan_cytation(self, input_dir: Path) -> None:
        records, errors = scan_cytation(
            input_dir, self.plate_map, self.cytation_channels(),
            self.ignore_thumbnails.isChecked(), self.well_as_level.isChecked(),
        )
        self.experiment_records, self.metadata_errors = records, errors
        self._wells_with_images = wells_with_images(
            records, errors, self.cytation_channels(), self.plate_map.plate_format)
        self._refresh_plate_grid()

        self._loading_metadata_table = True
        try:
            table = self.metadata_table
            table.setRowCount(len(records) + len(errors))
            for row, record in enumerate(records):
                values = (
                    record.source_relative, well_of(record), record.condition,
                    "" if record.condition_2 == NO_CONDITION_2 else record.condition_2,
                    record.replicate, record.subsubcondition or "",
                    "" if record.timepoint == NO_TIMEPOINT else record.timepoint,
                    record.image_number, record.wavelength, record.standardized_name,
                )
                for column, value in enumerate(values):
                    item = QTableWidgetItem(str(value))
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    table.setItem(row, column, item)
            for offset, error in enumerate(errors, start=len(records)):
                for column in range(len(self.CYTATION_PREVIEW_HEADERS)):
                    text = ""
                    if column == 0:
                        text = error["source_relative"]
                    elif column == len(self.CYTATION_PREVIEW_HEADERS) - 1:
                        text = f"NOT READY: {error['error']}"
                    item = QTableWidgetItem(text)
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    item.setBackground(QColor("#ffd9d9"))
                    table.setItem(offset, column, item)
            table.resizeColumnsToContents()
        finally:
            self._loading_metadata_table = False

        conditions = {r.condition for r in records}
        replicates = {(r.condition, r.replicate) for r in records}
        wells = {well_of(r) for r in records}
        summary = (
            f"Read {len(records)} images from {len(wells)} wells: "
            f"{len(conditions)} condition(s), {len(replicates)} condition-replicate(s)."
        )
        if errors:
            summary += (f" {len(errors)} image(s) are not ready - see the red rows; "
                        "they will be skipped unless fixed.")
        self.metadata_summary.setText(summary)

    def _identifier_roles(self):
        return normalise_identifier_roles(
            (self.identifier_1_role.currentText(), self.identifier_2_role.currentText())
        )

    def level_names(self):
        # Each system names its own levels. The manifest carries these, which is
        # how Steps 4 and 6 come to show "Well" or "Read step" unchanged.
        if self.is_cytation():
            return dict(CYTATION_LEVEL_NAMES)
        return normalise_level_names(
            {level: edit.text() for level, edit in self.level_name_edits.items()}
        )

    def set_level_names(self, names):
        resolved = normalise_level_names(names)
        for level, edit in self.level_name_edits.items():
            edit.setText(resolved[level])
        self._refresh_metadata_headers()

    def custom_pattern(self):
        return self.custom_pattern_edit.text().strip()

    def _refresh_metadata_headers(self):
        if self.is_cytation():
            self.metadata_table.setHorizontalHeaderLabels(list(self.CYTATION_PREVIEW_HEADERS))
            return
        names = self.level_names()
        self.metadata_table.setHorizontalHeaderLabels([
            "Source", names["condition"], names["condition_2"], names["timepoint"],
            names["subcondition"], names["sub_2"], names["sub_3"], names["replicate"],
            names["image"], "Wavelength", "Saved name",
        ])

    def _level_names_changed(self):
        self._refresh_metadata_headers()
        self._rescan_if_ready()

    def _rescan_if_ready(self):
        if self.input_dir_edit.text().strip():
            self.scan_metadata()

    # ------------------------------------------------------------------
    # Subfolder layers
    # ------------------------------------------------------------------

    def folder_roles(self):
        """Return the role assigned to each visible folder layer, outermost first."""
        count = self.folder_layer_spin.value()
        return normalise_folder_roles(
            [combo.currentText() for combo in self.folder_role_combos[:count]]
        )

    def shared_values(self):
        """Return the session-wide value for each role no folder layer supplies."""
        covered = set(self.folder_roles()) if self.folder_layer_spin.value() else set()
        return normalise_shared_values({
            role: edit.text().strip()
            for role, edit in self.shared_value_edits.items()
            if role not in covered
        })

    def set_folder_layers(self, roles, shared=None):
        """Restore layer roles and shared values (used when loading a manifest)."""
        resolved = normalise_folder_roles(roles) if roles else []
        self.folder_layer_spin.blockSignals(True)
        self.folder_layer_spin.setValue(len(resolved))
        self.folder_layer_spin.blockSignals(False)
        for index, combo in enumerate(self.folder_role_combos):
            combo.blockSignals(True)
            if index < len(resolved):
                combo.setCurrentText(resolved[index])
            combo.blockSignals(False)
        for role, value in normalise_shared_values(shared).items():
            self.shared_value_edits[role].setText(value)
        self._update_folder_layer_widgets()

    def _update_folder_layer_widgets(self):
        """Show one role picker per configured layer and one shared field per gap."""
        count = self.folder_layer_spin.value()
        for index, (label, combo) in enumerate(
            zip(self.folder_role_labels, self.folder_role_combos)
        ):
            visible = index < count
            label.setVisible(visible)
            combo.setVisible(visible)
        covered = set(self.folder_roles()) if count else set()
        for role in FOLDER_ROLES:
            visible = role not in covered
            self.shared_value_labels[role].setVisible(visible)
            self.shared_value_edits[role].setVisible(visible)

    def _folder_layers_changed(self, _value=None):
        self._deduplicate_folder_roles()
        self._update_folder_layer_widgets()
        self._seed_shared_condition()
        self._rescan_if_ready()

    def _folder_role_changed(self, index):
        """Keep the visible layer pickers on distinct roles, swapping on collision."""
        if self._syncing_roles:
            return
        self._syncing_roles = True
        try:
            count = self.folder_layer_spin.value()
            if index >= count:
                return
            chosen = self.folder_role_combos[index].currentText()
            for other_index in range(count):
                if other_index == index:
                    continue
                other = self.folder_role_combos[other_index]
                if other.currentText() != chosen:
                    continue
                # Hand the clashing picker the role this one just gave up, so the
                # user never has to fix a second combo by hand.
                spare = next(
                    role for role in FOLDER_ROLES
                    if role not in {
                        self.folder_role_combos[i].currentText() for i in range(count)
                        if i != other_index
                    }
                )
                other.blockSignals(True)
                other.setCurrentText(spare)
                other.blockSignals(False)
        finally:
            self._syncing_roles = False
        self._update_folder_layer_widgets()
        self._seed_shared_condition()
        self._rescan_if_ready()

    def _deduplicate_folder_roles(self):
        """Force the visible pickers onto distinct roles after a layer-count change."""
        count = self.folder_layer_spin.value()
        used = []
        for index in range(count):
            combo = self.folder_role_combos[index]
            if combo.currentText() in used:
                spare = next(role for role in FOLDER_ROLES if role not in used)
                combo.blockSignals(True)
                combo.setCurrentText(spare)
                combo.blockSignals(False)
            used.append(combo.currentText())

    def _seed_shared_condition(self):
        """Default an uncovered Condition 1 to the data folder's own name."""
        edit = self.shared_value_edits["Condition 1"]
        if "Condition 1" in self.folder_roles() and self.folder_layer_spin.value():
            return
        if edit.text().strip():
            return
        input_text = self.input_dir_edit.text().strip()
        edit.setText(Path(input_text).name if input_text else "Condition 1")

    def _autodetect_folder_layers(self):
        """Set the layer count from how deeply the chosen folder actually nests."""
        input_text = self.input_dir_edit.text().strip()
        if not input_text or not Path(input_text).is_dir():
            return
        try:
            detected = folder_depth(
                Path(input_text), self.ignore_thumbnails.isChecked()
            )
        except OSError:
            return
        self.folder_layer_spin.blockSignals(True)
        self.folder_layer_spin.setValue(detected)
        self.folder_layer_spin.blockSignals(False)
        self._deduplicate_folder_roles()
        self._update_folder_layer_widgets()
        self._seed_shared_condition()
        if detected:
            self.log_text.append(
                f"Detected {detected} subfolder layer(s) below the data folder."
            )

    def clear_overrides(self):
        """Discard every manual correction and re-parse from the filenames."""
        if not self.metadata_overrides:
            return
        self.metadata_overrides = {}
        self.log_text.append("Cleared all manual hierarchy corrections.")
        self._rescan_if_ready()

    def _metadata_cell_edited(self, item):
        """Record an edited preview cell as a per-file override and re-parse."""
        if self._loading_metadata_table or self.is_cytation():
            return
        column = item.column()
        level = self.OVERRIDE_COLUMNS.get(column)
        if level is None:
            return
        source_item = self.metadata_table.item(item.row(), 0)
        if source_item is None:
            return
        source = source_item.text().strip()
        if not source:
            return
        text = item.text().strip()
        entry = dict(self.metadata_overrides.get(source, {}))
        if text:
            entry[level] = text
        else:
            entry.pop(level, None)
        if entry:
            self.metadata_overrides[source] = entry
        else:
            self.metadata_overrides.pop(source, None)
        self.scan_metadata()

    def _channel_key(self, text: str) -> str:
        """The folder/wavelength name for a picker entry.

        Confocal pickers read "561nm" for a wavelength stored as "561". Cytation
        channel names are stored exactly as listed, so nothing is stripped - a
        channel someone names "Alexa 568nm" must keep its "nm".
        """
        text = str(text)
        return text if self.is_cytation() else text.replace("nm", "")

    def selected_signal_channels(self):
        return [
            self._channel_key(self.signal_channel_list.item(index).text())
            for index in range(self.signal_channel_list.count())
            if self.signal_channel_list.item(index).checkState() == Qt.CheckState.Checked
        ]

    def set_selected_signal_channels(self, channels):
        normalized = {str(channel).replace("nm", "").casefold() for channel in channels}
        for index in range(self.signal_channel_list.count()):
            item = self.signal_channel_list.item(index)
            value = item.text().replace("nm", "").casefold()
            item.setCheckState(
                Qt.CheckState.Checked if value in normalized else Qt.CheckState.Unchecked
            )

    def _sync_identifier_roles(self, changed_combo):
        """Keep the two three-number role pickers on distinct roles."""
        if self._syncing_roles:
            return
        self._syncing_roles = True
        try:
            other = (
                self.identifier_2_role if changed_combo is self.identifier_1_role
                else self.identifier_1_role
            )
            chosen = changed_combo.currentText()
            previous = other.currentText()
            choices = [role for role in IDENTIFIER_ROLES if role != chosen]
            other.blockSignals(True)
            other.clear()
            other.addItems(choices)
            other.setCurrentText(previous if previous in choices else choices[0])
            other.blockSignals(False)
        finally:
            self._syncing_roles = False
        self._rescan_if_ready()

    def scan_metadata(self):
        """Parse all supported files and display their inferred hierarchy.

        Files that cannot be parsed are listed alongside the successes rather
        than aborting the scan, so they can be corrected in place.
        """
        input_text = self.input_dir_edit.text().strip()
        if not input_text or not Path(input_text).is_dir():
            self.experiment_records = []
            self.metadata_errors = []
            self.metadata_table.setRowCount(0)
            self.metadata_summary.setText("Select a valid data folder before scanning.")
            return
        if self.is_cytation():
            self._scan_cytation(Path(input_text))
            return

        try:
            records, errors = scan_experiment(
                Path(input_text),
                self._identifier_roles(),
                self.ignore_thumbnails.isChecked(),
                folder_roles=self.folder_roles(),
                shared_values=self.shared_values(),
                overrides=self.metadata_overrides,
                custom_pattern=self.custom_pattern() or None,
                allow_alphanumeric_levels=self.allow_alphanumeric_levels.isChecked(),
            )
        except re.error as exc:
            self.metadata_summary.setText(f"Custom pattern is not a valid regex: {exc}")
            return

        self.experiment_records = records
        self.metadata_errors = errors

        self._loading_metadata_table = True
        try:
            self.metadata_table.setRowCount(len(records) + len(errors))
            for row, record in enumerate(records):
                values = (
                    record.source_relative,
                    record.condition,
                    record.condition_2,
                    record.timepoint,
                    record.subcondition,
                    "" if record.subsubcondition is None else record.subsubcondition,
                    "" if record.subsubsubcondition is None else record.subsubsubcondition,
                    record.replicate,
                    record.image_number,
                    record.wavelength,
                    record.standardized_name,
                )
                corrected = record.source_relative in self.metadata_overrides
                for column, value in enumerate(values):
                    item = QTableWidgetItem(str(value))
                    if column in self.METADATA_READONLY_COLUMNS:
                        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    if corrected:
                        item.setBackground(QColor("#fff4d6"))
                    self.metadata_table.setItem(row, column, item)
            for offset, error in enumerate(errors, start=len(records)):
                source_item = QTableWidgetItem(error["source_relative"])
                source_item.setFlags(source_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                source_item.setBackground(QColor("#ffd9d9"))
                self.metadata_table.setItem(offset, 0, source_item)
                for column in range(1, self.METADATA_COLUMN_COUNT):
                    item = QTableWidgetItem("")
                    if column == self.METADATA_COLUMN_COUNT - 1:
                        item.setText(f"PARSE ERROR: {error['error']}")
                        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    item.setBackground(QColor("#ffd9d9"))
                    self.metadata_table.setItem(offset, column, item)
            self.metadata_table.resizeColumnsToContents()
        finally:
            self._loading_metadata_table = False

        names = self.level_names()
        conditions = {record.condition for record in records}
        timepoints = {
            record.timepoint for record in records
            if record.timepoint and record.timepoint != NO_TIMEPOINT
        }
        subconditions = {
            record.subcondition for record in records
            if record.subcondition != NO_SUBCONDITION
        }
        corrected = sum(
            1 for record in records if record.source_relative in self.metadata_overrides
        )
        conditions_2 = {
            record.condition_2 for record in records
            if record.condition_2 and record.condition_2 != NO_CONDITION_2
        }
        summary = (
            f"Parsed {len(records)} images across {len(conditions)} "
            f"{names['condition'].lower()}s, {len(timepoints)} {names['timepoint'].lower()}s, "
            f"and {len(subconditions)} named {names['subcondition'].lower()}s."
        )
        if conditions_2:
            summary += f" {len(conditions_2)} {names['condition_2'].lower()}s."
        if corrected:
            summary += f" {corrected} corrected by hand."
        if errors:
            summary += (
                f" {len(errors)} could not be parsed — fill in their cells to include them, "
                "or they will be skipped."
            )
        report = self._timelapse_report()
        if report is not None:
            summary += (
                f"\nTimelapse: {len(report['timepoints'])} time points "
                f"({', '.join(report['timepoints'][:8])}"
                f"{' ...' if len(report['timepoints']) > 8 else ''}), "
                f"{report['n_fields']} fields of view."
            )
            if report["incomplete"]:
                summary += (f" {len(report['incomplete'])} field(s) are missing from some "
                            f"time point, e.g. {report['incomplete'][0][0]} at "
                            f"{', '.join(report['incomplete'][0][1])}.")
            if report["loose"]:
                summary += (f" {len(report['loose'])} image(s) are not in a time-point "
                            "folder and will not be tracked.")
        self.metadata_summary.setText(summary)

    def browse_output_dir(self, line_edit):
        dir_path = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if dir_path:
            line_edit.setText(dir_path)

    def run_organization(self):
        if self.apply_flatfield.isChecked() and (not self.flatfield_reference.text().strip() or not Path(self.flatfield_reference.text().strip()).is_dir()):
            QMessageBox.warning(self,"Reference images required","Select a separate fluorescein calibration folder or turn off correction.")
            self.next_button.setEnabled(False)
            return
        input_text = self.input_dir_edit.text().strip()
        seg_output_text = self.seg_output_edit.text().strip()
        sig_output_text = self.sig_output_edit.text().strip()

        if not input_text or not seg_output_text or not sig_output_text:
            QMessageBox.warning(self, "Error", "Select the input and both output directories.")
            return

        input_dir = Path(input_text)
        seg_output = Path(seg_output_text)
        sig_output = Path(sig_output_text)

        if not input_dir.is_dir():
            QMessageBox.warning(self, "Error", "Input directory does not exist!")
            return

        if seg_output.resolve() == sig_output.resolve():
            QMessageBox.warning(self, "Error", "Segmentation and signal outputs must be different directories.")
            return

        input_resolved = input_dir.resolve()
        if self.apply_flatfield.isChecked():
            from vesicle_io import list_images
            ref = Path(self.flatfield_reference.text()).resolve()
            if not list_images(ref) or any(ref.is_relative_to(q) or q.is_relative_to(ref)
                                           for q in (input_resolved, seg_output.resolve(), sig_output.resolve())):
                QMessageBox.warning(self, "Separate calibration images required",
                                    "Use a nonempty fluorescein calibration folder outside the specimen and organized image folders.")
                return
        if any(input_resolved in output.resolve().parents or output.resolve() == input_resolved
               for output in (seg_output, sig_output)):
            QMessageBox.warning(self, "Error", "Output directories must be outside the input directory.")
            return

        signal_channels = self.selected_signal_channels()
        if not signal_channels:
            QMessageBox.warning(self, "Error", "Select at least one signal channel.")
            return

        self.log_text.clear()
        self.log_text.append("Starting file organization...")

        # Cytation 5: condition and replicate come only from the plate map, so an
        # empty map would leave every image unassigned.
        if self.is_cytation() and not self.plate_map.mapped_wells():
            QMessageBox.warning(
                self,
                "No Plate Map",
                "The Cytation 5 system takes each well's condition and replicate from "
                "the plate map, which is empty. Import the plate-map template or type "
                "the wells into the grid, then try again.",
            )
            return

        # Condition 1 is what every later grouping keys on, so it must come from
        # somewhere: either a folder layer or a shared value. The other two roles
        # fall back to their own placeholders and need no value.
        if (not self.is_cytation()
                and "Condition 1" not in self.folder_roles()
                and not self.shared_value_edits["Condition 1"].text().strip()):
            QMessageBox.warning(
                self,
                "Missing Shared Hierarchy Value",
                "No folder layer supplies Condition 1. Enter the shared condition "
                "that applies to every image in this session, or assign Condition 1 "
                "to one of the subfolder layers.",
            )
            return

        self.scan_metadata()
        if self.metadata_errors:
            listed = "\n".join(
                f"  {error['source_relative']}: {error['error']}"
                for error in self.metadata_errors[:8]
            )
            if len(self.metadata_errors) > 8:
                listed += f"\n  ... and {len(self.metadata_errors) - 8} more"
            answer = QMessageBox.question(
                self,
                "Filename Parsing Errors",
                f"{len(self.metadata_errors)} image names could not be parsed:\n\n{listed}\n\n"
                "You can correct them in the preview table (a wavelength and an image "
                "number are enough), or continue and leave them out of the analysis.\n\n"
                "Skip these files and continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            self.log_text.append(
                f"Continuing without {len(self.metadata_errors)} unparseable files."
            )
        report = self._timelapse_report()
        if report is not None:
            if len(report["timepoints"]) < 2:
                QMessageBox.warning(
                    self,
                    "Timelapse Needs Time-point Folders",
                    "Timelapse mode found fewer than two time-point folders. Put each time "
                    "point's images in its own folder inside the data folder (for example "
                    "0min, 5min, 10min), or switch timelapse mode off.",
                )
                return
            problems = []
            if report["loose"]:
                problems.append(f"{len(report['loose'])} image(s) sit directly in the data "
                                f"folder, e.g. {report['loose'][0]}; they cannot be tracked.")
            if report["incomplete"]:
                listed = "\n".join(f"  {name}: missing at {', '.join(missing)}"
                                   for name, missing in report["incomplete"][:6])
                if len(report["incomplete"]) > 6:
                    listed += f"\n  ... and {len(report['incomplete']) - 6} more"
                problems.append("Some fields of view are not present at every time point "
                                "(their vesicles will have gaps):\n" + listed)
            if problems:
                answer = QMessageBox.question(
                    self,
                    "Timelapse Coverage",
                    "\n\n".join(problems) + "\n\nContinue anyway?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return
        collisions = find_output_collisions(self.experiment_records)
        if collisions:
            QMessageBox.warning(
                self,
                "Duplicate Standardized Names",
                "Two or more source images would receive the same saved name. "
                "No files were copied.\n\n"
                f"{describe_collisions(collisions)}\n\n"
                "Correct the identifiers in the preview table before continuing.",
            )
            return

        seg_channel = self._channel_key(self.seg_wavelength.currentText())
        seg_stems = {
            record.standardized_stem.casefold()
            for record in self.experiment_records
            if record.wavelength.casefold() == seg_channel.casefold()
        }
        signal_stems = {
            channel: {
                record.standardized_stem.casefold()
                for record in self.experiment_records
                if record.wavelength.casefold() == channel.casefold()
            }
            for channel in signal_channels
        }
        missing_channels = [channel for channel, stems in signal_stems.items() if not stems]
        if not seg_stems or missing_channels:
            QMessageBox.warning(
                self,
                "Missing Selected Channel",
                f"Found {len(seg_stems)} segmentation images. Signal channels with no images: "
                f"{', '.join(missing_channels) if missing_channels else 'none'}. "
                "Review the channel selections and preview.",
            )
            return
        unpaired = {
            channel: (len(seg_stems - stems), len(stems - seg_stems))
            for channel, stems in signal_stems.items()
            if stems != seg_stems
        }
        if unpaired:
            details = ", ".join(
                f"{channel}: {missing_signal} missing signal / {missing_seg} missing segmentation"
                for channel, (missing_signal, missing_seg) in unpaired.items()
            )
            QMessageBox.warning(
                self,
                "Unpaired Channels",
                f"The standardized image sets do not match ({details}). No files were copied.",
            )
            return

        # Create output directories
        seg_output.mkdir(parents=True, exist_ok=True)
        sig_output.mkdir(parents=True, exist_ok=True)
        signal_output_dirs = {channel: sig_output / channel for channel in signal_channels}
        for channel_dir in signal_output_dirs.values():
            channel_dir.mkdir(parents=True, exist_ok=True)

        if not self.experiment_records:
            QMessageBox.warning(self, "Error", "No supported image files were found in the input folder or its subfolders!")
            return

        # Move files
        seg_count = 0
        sig_counts = {channel: 0 for channel in signal_channels}

        for record in self.experiment_records:
            file = input_dir / Path(record.source_relative)
            output_name = record.standardized_name
            if record.wavelength.casefold() == seg_channel.casefold():
                shutil.copy2(str(file), str(seg_output / output_name))
                seg_count += 1
                self.log_text.append(f"Copied to segmentation: {output_name}")
            for channel, channel_dir in signal_output_dirs.items():
                if record.wavelength.casefold() == channel.casefold():
                    shutil.copy2(str(file), str(channel_dir / output_name))
                    sig_counts[channel] += 1
                    self.log_text.append(f"Copied to signal {channel}: {output_name}")

        self.log_text.append(f"\nTotal copied to segmentation: {seg_count}")
        self.log_text.append(
            "Total copied to signals: "
            + ", ".join(f"{channel}={count}" for channel, count in sig_counts.items())
        )

        seg_for_pipeline = seg_output
        sig_for_pipeline = sig_output
        plate_calibration = None
        if self.is_cytation():
            from vesicle_calibration import folder_cytation_calibration
            try:
                plate_calibration = folder_cytation_calibration(seg_output)
            except (ValueError, OSError) as exc:
                self.log_text.append(f"Calibration error: {exc}")
                QMessageBox.warning(self, "Image calibration error", str(exc))
                return
            if plate_calibration:
                self.flatfield_micron_per_pixel.setValue(plate_calibration["micron_per_pixel"])
                self.log_text.append(f"Gen5 TIFF calibration: {plate_calibration['micron_per_pixel']:.6f} µm/pixel; ceiling {plate_calibration['saturation_level']} counts")
        manifest_path = seg_output.parent / "experiment_manifest.json"
        write_manifest(
            manifest_path,
            input_dir,
            self._identifier_roles(),
            self.experiment_records,
            seg_channel,
            signal_channels[0],
            signal_wavelengths=signal_channels,
            # A Cytation manifest carries none of the confocal settings: the two
            # systems stay separate even in the file that records them.
            folder_roles=[] if self.is_cytation() else self.folder_roles(),
            shared_values={} if self.is_cytation() else self.shared_values(),
            level_names=self.level_names(),
            custom_pattern="" if self.is_cytation() else self.custom_pattern(),
            allow_alphanumeric_levels=(
                False if self.is_cytation() else self.allow_alphanumeric_levels.isChecked()),
            overrides={} if self.is_cytation() else self.metadata_overrides,
            detector_offset=self.camera_offset_value.value() if self.camera_offset_known.isChecked() else None,
            detector_offset_source="Step 1 user-assumed offset",
            naming_system=self.naming_system(),
            naming_settings=self.naming_settings(),
            segmentation_reference_kind=str(self.seg_reference_kind.currentData()),
            segmentation_reference_dir=str(seg_output.resolve()),
        )
        self.log_text.append(f"Saved experiment metadata: {manifest_path}")

        # Optional illumination correction step (applies to both segmentation and signal folders).
        flatfield_manifest = ""
        sig_corrected_dir = sig_output.parent / f"{sig_output.name}_flatfield"
        seg_corrected_dir = seg_output.parent / f"{seg_output.name}_flatfield"
        if self.apply_flatfield.isChecked():
            # A retry never overwrites an earlier calibration or partial run.
            for index in range(2,100000):
                if not sig_corrected_dir.exists() and not seg_corrected_dir.exists():break
                sig_corrected_dir=sig_output.with_name(f"{sig_output.name}_flatfield_{index}")
                seg_corrected_dir=seg_output.with_name(f"{seg_output.name}_flatfield_{index}")
            self.log_text.append("\nRunning flat-field correction (originals are kept)...")
            try:
                segmentation_ok = False
                if str(self.seg_wavelength.currentText()).upper()!='DIC' and self.seg_reference_kind.currentData()!='dic':
                    segmentation_ok = self._run_flatfield_correction(seg_output, seg_corrected_dir, "segmentation")
                    if not segmentation_ok: raise ValueError("Segmentation fluorescence correction failed; check the log.")
                signal_ok = self._run_flatfield_correction(sig_output, sig_corrected_dir, "signal")
                if not signal_ok: raise ValueError("Fluorescence correction failed; check the log.")
                if segmentation_ok:
                    # Segmentation runs on the corrected copies because Cellpose
                    # benefits from even illumination.
                    seg_for_pipeline = seg_corrected_dir
                if signal_ok:
                    flatfield_manifest = str(sig_corrected_dir / "flatfield_manifest.json")
                    self.log_text.append(
                        "Corrected signal images written. Step 4 defaults to measuring them; "
                        "switch the Signal source there to compare against the originals."
                    )
                self.log_text.append(f"Using segmentation input: {seg_for_pipeline}")
            except Exception as e:
                self.log_text.append(f"Flat-field correction failed: {e}")
                QMessageBox.warning(
                    self,
                    "Flat-field Correction Failed",
                    f"Requested correction did not complete. Choose valid references or turn correction off to use originals.\n\nDetails:\n{e}"
                )

                self.next_button.setEnabled(False)
                return

        manifest_payload = load_manifest(manifest_path)
        if plate_calibration:
            manifest_payload["pixel_calibration"] = plate_calibration
        manifest_payload["segmentation_reference_dir"] = os.path.relpath(seg_for_pipeline, manifest_path.parent)
        manifest_path.write_text(json.dumps(manifest_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        self.log_text.append("\n✓ File organization complete!")

        # Enable next button and emit completion signal
        self.next_button.setEnabled(True)
        output_data = {
            'seg_output': str(seg_for_pipeline),
            'sig_output': str(sig_output),
            'seg_output_raw': str(seg_output),
            'segmentation_reference_kind': str(self.seg_reference_kind.currentData()),
            'sig_output_raw': str(sig_output),
            'sig_output_flatfield': str(sig_corrected_dir) if flatfield_manifest else "",
            'flatfield_manifest': flatfield_manifest,
            'sig_outputs': {
                channel: str(sig_output / channel) for channel in signal_channels
            },
            'sig_outputs_raw': {
                channel: str(path) for channel, path in signal_output_dirs.items()
            },
            'signal_channels': signal_channels,
            'flatfield_enabled': bool(flatfield_manifest),
            'flatfield_smoothing_um': float(self.flatfield_smoothing_um.value()),
            'camera_offset': (float(self.camera_offset_value.value())
                              if self.camera_offset_known.isChecked() else None),
            'dark_frame_dir': self.dark_frame_edit.text().strip(),
            'input_dir': str(input_dir),
            'manifest_path': str(manifest_path),
            'timelapse': self.is_timelapse(),
        }
        self.step_completed.emit(output_data)

        QMessageBox.information(
            self,
            "Success",
            f"Files organized successfully!\n\n"
            f"Segmentation: {seg_count} files\n"
            f"Signals: {', '.join(f'{channel}={count}' for channel, count in sig_counts.items())}\n"
            f"Flat-field corrected copies: {'Written' if flatfield_manifest else 'Not written'}"
        )

    def go_to_next_step(self):
        """Navigate to next tab"""
        parent = self.parent()
        while parent and not isinstance(parent, QTabWidget):
            parent = parent.parent()
        if parent:
            parent.setCurrentIndex(1)  # Go to Cellpose tab


class CellposeTab(QWidget):
    """Tab for running Cellpose segmentation"""

    step_completed = pyqtSignal(dict)  # Signal to notify completion with output data

    def __init__(self, parent=None):
        super().__init__(parent)
        self.worker = None
        self.active_process = None
        self.init_ui()
        self.load_persistent_settings()
        self._connect_persistent_settings()

    def set_input_from_previous(self, data):
        """Set input directory from previous step"""
        if 'seg_output' in data:
            self.input_dir_edit.setText(data['seg_output'])
            # Auto-populate output
            parent = Path(data['seg_output']).parent
            self.output_dir_edit.setText(str(parent / "Masks"))
            self.log_text.append("✓ Input auto-populated from previous step")

    def init_ui(self):
        layout = QVBoxLayout()

        # Input/Output
        io_group = QGroupBox("Input/Output")
        io_layout = QVBoxLayout()

        input_row = QHBoxLayout()
        self.input_dir_edit = QLineEdit()
        input_browse = QPushButton("Browse...")
        input_browse.clicked.connect(self.browse_input_dir)
        input_row.addWidget(QLabel("Input Images:"))
        input_row.addWidget(self.input_dir_edit)
        input_row.addWidget(input_browse)
        io_layout.addLayout(input_row)

        output_row = QHBoxLayout()
        self.output_dir_edit = QLineEdit()
        output_browse = QPushButton("Browse...")
        output_browse.clicked.connect(self.browse_output_dir)
        output_row.addWidget(QLabel("Output Masks:"))
        output_row.addWidget(self.output_dir_edit)
        output_row.addWidget(output_browse)
        io_layout.addLayout(output_row)

        io_group.setLayout(io_layout)
        layout.addWidget(io_group)

        # Cellpose parameters
        params_group = QGroupBox("Cellpose Parameters")
        params_layout = QVBoxLayout()

        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        self.model_combo.addItem("cpsam_v2 — recommended starting point", "cpsam_v2")
        self.model_combo.addItem("cpdino — high-capacity challenger", "cpdino")
        self.model_combo.addItem("cpdino-vitb — smaller/faster DINO", "cpdino-vitb")
        self.model_combo.addItem("cpsam — original Cellpose-SAM", "cpsam")
        self.model_combo.addItem("Custom model file...", "__custom__")
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        model_row.addWidget(self.model_combo)
        model_row.addStretch()
        params_layout.addLayout(model_row)

        custom_model_row = QHBoxLayout()
        custom_model_row.addWidget(QLabel("Custom model:"))
        self.custom_model_edit = QLineEdit()
        self.custom_model_edit.setPlaceholderText("Select a fine-tuned Cellpose model file")
        self.custom_model_edit.setEnabled(False)
        custom_model_row.addWidget(self.custom_model_edit)
        self.custom_model_browse = QPushButton("Browse...")
        self.custom_model_browse.clicked.connect(self.browse_custom_model)
        self.custom_model_browse.setEnabled(False)
        custom_model_row.addWidget(self.custom_model_browse)
        params_layout.addLayout(custom_model_row)

        try:
            cellpose_version = importlib_metadata.version("cellpose")
            version_text = f"Detected Cellpose {cellpose_version}"
        except importlib_metadata.PackageNotFoundError:
            version_text = "Cellpose is not installed in this Python environment"
        self.cellpose_version_label = QLabel(version_text)
        self.cellpose_version_label.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        params_layout.addWidget(self.cellpose_version_label)

        diameter_row = QHBoxLayout()
        diameter_row.addWidget(QLabel("Diameter (pixels):"))
        self.diameter_spin = QDoubleSpinBox()
        self.diameter_spin.setRange(0, 500)
        self.diameter_spin.setValue(0)
        self.diameter_spin.setSpecialValueText("Auto")
        diameter_row.addWidget(self.diameter_spin)
        diameter_row.addStretch()
        params_layout.addLayout(diameter_row)

        flow_row = QHBoxLayout()
        flow_row.addWidget(QLabel("Flow QC threshold:"))
        self.flow_threshold_spin = QDoubleSpinBox()
        self.flow_threshold_spin.setRange(0.0, 5.0)
        self.flow_threshold_spin.setDecimals(2)
        self.flow_threshold_spin.setSingleStep(0.05)
        self.flow_threshold_spin.setValue(0.4)
        self.flow_threshold_spin.setToolTip("Increase to retain more masks; decrease to reject ill-shaped masks")
        flow_row.addWidget(self.flow_threshold_spin)
        flow_row.addStretch()
        params_layout.addLayout(flow_row)

        probability_row = QHBoxLayout()
        probability_row.addWidget(QLabel("Cell probability threshold:"))
        self.cellprob_threshold_spin = QDoubleSpinBox()
        self.cellprob_threshold_spin.setRange(-10.0, 10.0)
        self.cellprob_threshold_spin.setDecimals(2)
        self.cellprob_threshold_spin.setSingleStep(0.25)
        self.cellprob_threshold_spin.setValue(0.0)
        self.cellprob_threshold_spin.setToolTip("Lower values find more/larger masks; higher values suppress dim detections")
        probability_row.addWidget(self.cellprob_threshold_spin)
        probability_row.addStretch()
        params_layout.addLayout(probability_row)

        min_size_row = QHBoxLayout()
        min_size_row.addWidget(QLabel("Minimum mask size (pixels):"))
        self.min_size_spin = QSpinBox()
        self.min_size_spin.setRange(-1, 1000000)
        self.min_size_spin.setValue(15)
        self.min_size_spin.setSpecialValueText("Disabled")
        min_size_row.addWidget(self.min_size_spin)
        min_size_row.addStretch()
        params_layout.addLayout(min_size_row)

        niter_row = QHBoxLayout()
        niter_row.addWidget(QLabel("Dynamics iterations:"))
        self.niter_spin = QSpinBox()
        self.niter_spin.setRange(0, 10000)
        self.niter_spin.setValue(0)
        self.niter_spin.setSpecialValueText("Auto")
        self.niter_spin.setToolTip("Auto is recommended; very large/long objects may benefit from more iterations")
        niter_row.addWidget(self.niter_spin)
        niter_row.addStretch()
        params_layout.addLayout(niter_row)

        self.use_gpu = QCheckBox("Use GPU")
        self.use_gpu.setChecked(True)
        params_layout.addWidget(self.use_gpu)

        self.verbose = QCheckBox("Verbose output")
        self.verbose.setChecked(True)
        params_layout.addWidget(self.verbose)

        self.save_png = QCheckBox("Save PNG masks")
        self.save_png.setChecked(True)
        params_layout.addWidget(self.save_png)

        self.save_tif = QCheckBox("Save TIFF masks")
        self.save_tif.setChecked(True)
        params_layout.addWidget(self.save_tif)

        params_group.setLayout(params_layout)
        layout.addWidget(params_group)

        # Run button
        self.run_button = QPushButton("Run Cellpose Segmentation")
        self.run_button.clicked.connect(self.run_cellpose)
        layout.addWidget(self.run_button)

        # Next step button
        self.next_button = QPushButton("Next: Verify/Edit Masks →")
        self.next_button.clicked.connect(self.go_to_next_step)
        self.next_button.setEnabled(False)
        self.next_button.setStyleSheet("QPushButton:enabled { background-color: #2196F3; color: white; font-weight: bold; }")
        layout.addWidget(self.next_button)

        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        # Log
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(200)
        layout.addWidget(QLabel("Log:"))
        layout.addWidget(self.log_text)

        layout.addStretch()
        self.setLayout(layout)

    def _on_model_changed(self):
        is_custom = self.model_combo.currentData() == "__custom__"
        self.custom_model_edit.setEnabled(is_custom)
        self.custom_model_browse.setEnabled(is_custom)

    def browse_custom_model(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Fine-tuned Cellpose Model", "", "All Files (*)"
        )
        if file_path:
            self.custom_model_edit.setText(file_path)

    def selected_model(self):
        model = self.model_combo.currentData()
        if model == "__custom__":
            return self.custom_model_edit.text().strip()
        return str(model)

    @staticmethod
    def _setting_bool(value, default):
        if value is None:
            return default
        return str(value).casefold() in {"1", "true", "yes", "on"}

    def load_persistent_settings(self):
        """Restore Cellpose choices automatically across application launches."""
        settings = QSettings("SynCellLab", "VesicleAnalysisPipeline")
        model = settings.value("cellpose/model_choice", "cpsam_v2")
        model_index = self.model_combo.findData(model)
        if model_index >= 0:
            self.model_combo.setCurrentIndex(model_index)
        self.custom_model_edit.setText(settings.value("cellpose/custom_model_path", ""))
        self.diameter_spin.setValue(float(settings.value("cellpose/diameter", 0)))
        self.flow_threshold_spin.setValue(float(settings.value("cellpose/flow_threshold", 0.4)))
        self.cellprob_threshold_spin.setValue(float(settings.value("cellpose/cellprob_threshold", 0.0)))
        self.min_size_spin.setValue(int(settings.value("cellpose/min_size", 15)))
        self.niter_spin.setValue(int(settings.value("cellpose/niter", 0)))
        self.use_gpu.setChecked(self._setting_bool(settings.value("cellpose/use_gpu"), True))
        self.verbose.setChecked(self._setting_bool(settings.value("cellpose/verbose"), True))
        self.save_png.setChecked(self._setting_bool(settings.value("cellpose/save_png"), True))
        self.save_tif.setChecked(self._setting_bool(settings.value("cellpose/save_tif"), True))
        self._on_model_changed()

    def save_persistent_settings(self):
        settings = QSettings("SynCellLab", "VesicleAnalysisPipeline")
        settings.setValue("cellpose/model_choice", self.model_combo.currentData())
        settings.setValue("cellpose/custom_model_path", self.custom_model_edit.text())
        settings.setValue("cellpose/diameter", self.diameter_spin.value())
        settings.setValue("cellpose/flow_threshold", self.flow_threshold_spin.value())
        settings.setValue("cellpose/cellprob_threshold", self.cellprob_threshold_spin.value())
        settings.setValue("cellpose/min_size", self.min_size_spin.value())
        settings.setValue("cellpose/niter", self.niter_spin.value())
        settings.setValue("cellpose/use_gpu", self.use_gpu.isChecked())
        settings.setValue("cellpose/verbose", self.verbose.isChecked())
        settings.setValue("cellpose/save_png", self.save_png.isChecked())
        settings.setValue("cellpose/save_tif", self.save_tif.isChecked())
        settings.sync()

    def _connect_persistent_settings(self):
        self.model_combo.currentIndexChanged.connect(self.save_persistent_settings)
        self.custom_model_edit.textChanged.connect(self.save_persistent_settings)
        for widget in (
            self.diameter_spin,
            self.flow_threshold_spin,
            self.cellprob_threshold_spin,
            self.min_size_spin,
            self.niter_spin,
        ):
            widget.valueChanged.connect(self.save_persistent_settings)
        for checkbox in (self.use_gpu, self.verbose, self.save_png, self.save_tif):
            checkbox.toggled.connect(self.save_persistent_settings)

    def browse_input_dir(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Select Input Directory")
        if dir_path:
            self.input_dir_edit.setText(dir_path)
            # Auto-populate output
            parent = Path(dir_path).parent
            self.output_dir_edit.setText(str(parent / "Masks"))

    def browse_output_dir(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if dir_path:
            self.output_dir_edit.setText(dir_path)

    def run_cellpose(self):
        input_dir = self.input_dir_edit.text().strip()
        output_dir = self.output_dir_edit.text().strip()

        if not input_dir or not Path(input_dir).is_dir():
            QMessageBox.warning(self, "Error", "Input directory does not exist!")
            return
        if not output_dir:
            QMessageBox.warning(self, "Error", "Please select an output directory!")
            return

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        self.save_persistent_settings()

        # Build command
        python_exe = sys.executable
        cmd = [python_exe, "-m", "cellpose", "--dir", input_dir, "--savedir", output_dir]

        model = self.selected_model()
        if not model:
            QMessageBox.warning(self, "Error", "Please select a custom model file.")
            return
        if self.model_combo.currentData() == "__custom__" and not Path(model).is_file():
            QMessageBox.warning(self, "Error", "The selected custom model file does not exist.")
            return
        if model in {"cpdino", "cpdino-vitb"} and importlib.util.find_spec("dinov3") is None:
            QMessageBox.warning(
                self,
                "DINOv3 dependency missing",
                "CellposeDINO requires the separate DINOv3 package. Install it in this "
                "environment before using cpdino or cpdino-vitb."
            )
            return
        cmd += ["--pretrained_model", model]

        diameter = self.diameter_spin.value()
        if diameter > 0:
            cmd += ["--diameter", str(diameter)]

        cmd += ["--flow_threshold", str(self.flow_threshold_spin.value())]
        cmd += ["--cellprob_threshold", str(self.cellprob_threshold_spin.value())]
        cmd += ["--min_size", str(self.min_size_spin.value())]
        if self.niter_spin.value() > 0:
            cmd += ["--niter", str(self.niter_spin.value())]

        if self.use_gpu.isChecked():
            cmd += ["--use_gpu"]

        if self.verbose.isChecked():
            cmd += ["--verbose"]

        if self.save_png.isChecked():
            cmd += ["--save_png"]

        if self.save_tif.isChecked():
            cmd += ["--save_tif"]

        if cellpose_log_is_locked():
            QMessageBox.warning(
                self,
                "A Cellpose run is already in progress",
                "Another Cellpose process is still running and is holding its shared log file:\n\n"
                f"    {CELLPOSE_LOG}\n\n"
                "Cellpose clears that file when it starts, so a second run cannot begin until the "
                "first one finishes or is stopped.\n\n"
                "Wait for it to finish, or close this application and end any leftover "
                "python.exe / pythonw.exe processes in Task Manager, then try again."
            )
            return

        self.log_text.clear()
        self.log_text.append(f"Running command:\n{' '.join(cmd)}\n")
        self.run_button.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # Indeterminate

        # Run in subprocess
        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=subprocess_environment(),
                **subprocess_flags(),
            )
            # Held so the window can stop it on close: a Popen child outlives its
            # parent, and an orphaned Cellpose run keeps the log file locked.
            self.active_process = process

            # Read output
            for line in process.stdout:
                self.log_text.append(line.rstrip())
                QApplication.processEvents()

            process.wait()

            if process.returncode == 0:
                self.log_text.append("\n✓ Cellpose segmentation complete!")

                # Enable next button and emit completion signal
                self.next_button.setEnabled(True)
                output_data = {
                    'mask_output': output_dir,
                    'seg_images': input_dir,
                    'segmentation_model': model,
                }
                self.step_completed.emit(output_data)

                QMessageBox.information(self, "Success", "Cellpose segmentation completed successfully!")
            else:
                self.log_text.append(f"\n✗ Error: Process returned code {process.returncode}")
                QMessageBox.warning(self, "Error", f"Cellpose failed with return code {process.returncode}")

        except Exception as e:
            self.log_text.append(f"\n✗ Error: {str(e)}")
            QMessageBox.critical(self, "Error", f"Failed to run Cellpose:\n{str(e)}")

        finally:
            self.active_process = None
            self.run_button.setEnabled(True)
            self.progress_bar.setVisible(False)

    def go_to_next_step(self):
        """Navigate to next tab"""
        parent = self.parent()
        while parent and not isinstance(parent, QTabWidget):
            parent = parent.parent()
        if parent:
            parent.setCurrentIndex(2)  # Go to Mask Editor tab


class MaskEditorTab(QWidget):
    """Tab for verifying and editing segmentation masks"""

    step_completed = pyqtSignal(dict)  # Signal to notify completion with output data

    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_image = None
        self.current_mask = None
        self.original_image_path = None
        self.mask_path = None
        self.drawing = False
        self.last_point = None
        self.brightness = 0
        self.contrast = 1.0
        self.mask_history = MaskHistory()
        self._fit_zoom = True
        self.show_mask_overlay = True  # Toggle for mask overlay
        self.mask_dirty = False
        self._outline_cache = None
        self._outline_mask = None
        self.init_ui()

    def set_input_from_previous(self, data):
        """Set input directories from previous step"""
        if 'mask_output' in data and 'seg_images' in data:
            self.image_dir_edit.setText(data['seg_images'])
            self.mask_dir_edit.setText(data['mask_output'])

    def init_ui(self):
        layout = QHBoxLayout()

        # Left panel - file list and controls
        left_panel = QWidget()
        left_layout = QVBoxLayout()

        # Directory selection
        dir_group = QGroupBox("Directories")
        dir_layout = QVBoxLayout()

        img_row = QHBoxLayout()
        self.image_dir_edit = QLineEdit()
        img_browse = QPushButton("Browse...")
        img_browse.clicked.connect(self.browse_image_dir)
        img_row.addWidget(QLabel("Images:"))
        img_row.addWidget(self.image_dir_edit)
        img_row.addWidget(img_browse)
        dir_layout.addLayout(img_row)

        mask_row = QHBoxLayout()
        self.mask_dir_edit = QLineEdit()
        mask_browse = QPushButton("Browse...")
        mask_browse.clicked.connect(self.browse_mask_dir)
        mask_row.addWidget(QLabel("Masks:"))
        mask_row.addWidget(self.mask_dir_edit)
        mask_row.addWidget(mask_browse)
        dir_layout.addLayout(mask_row)

        load_btn = QPushButton("Load Files")
        load_btn.clicked.connect(self.load_file_list)
        dir_layout.addWidget(load_btn)

        dir_group.setLayout(dir_layout)
        left_layout.addWidget(dir_group)

        # File list
        left_layout.addWidget(QLabel("Files:"))
        self.file_list = QListWidget()
        self.file_list.currentItemChanged.connect(self.load_image_and_mask)
        left_layout.addWidget(self.file_list)

        self.next_file_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Down), self)
        self.previous_file_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Up), self)
        for shortcut in (self.next_file_shortcut, self.previous_file_shortcut):
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.next_file_shortcut.activated.connect(lambda: self.navigate_file(1))
        self.previous_file_shortcut.activated.connect(lambda: self.navigate_file(-1))

        tools_group = QGroupBox("Mask tools")
        tools_layout = QVBoxLayout()
        mode_grid = QGridLayout()
        tools_layout.addLayout(mode_grid)
        self.view_mode_btn = QPushButton("Navigate")
        self.edit_shape_btn = QPushButton("Edit outline")
        self.circle_btn = QPushButton("Add circle")
        self.draw_mode_btn = QPushButton("Trace outline")
        self.delete_mode_btn = QPushButton("Delete mask")
        for index, (button, mode) in enumerate((
                (self.view_mode_btn, "view"), (self.edit_shape_btn, "edit"),
                (self.circle_btn, "circle"), (self.draw_mode_btn, "draw"),
                (self.delete_mode_btn, "delete"))):
            button.setCheckable(True)
            button.clicked.connect(lambda unused=False, m=mode: self.set_mode(m))
            mode_grid.addWidget(button, index//2, index%2)
        self.view_mode_btn.setChecked(True)
        self.mode_help = QLabel("Drag to pan. Use Fit window to see the whole image.")
        self.mode_help.setWordWrap(True)
        tools_layout.addWidget(self.mode_help)
        self.circle_btn.setToolTip("Drag from the centre to the rim, then reshape in the editor.")
        self.object_selector = QComboBox()
        self.object_selector.addItem("Edit object by ID…", None)
        self.object_selector.activated.connect(lambda i: self.edit_existing_shape(self.object_selector.itemData(i)))
        tools_layout.addWidget(self.object_selector)
        self.cancel_draw_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self.cancel_draw_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.cancel_draw_shortcut.activated.connect(lambda: self.display_label.cancel_gesture())

        self.undo_button = QPushButton("Undo mask edit (⌘Z / Ctrl+Z)")
        self.undo_button.setEnabled(False)
        self.undo_button.clicked.connect(self.undo_mask_edit)
        tools_layout.addWidget(self.undo_button)
        self.undo_shortcut = QShortcut(QKeySequence(QKeySequence.StandardKey.Undo), self)
        self.undo_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.undo_shortcut.activated.connect(self.undo_mask_edit)

        save_btn = QPushButton("Save Edited Mask")
        save_btn.clicked.connect(lambda: self.save_mask(show_message=True))
        tools_layout.addWidget(save_btn)

        tools_group.setLayout(tools_layout)
        left_layout.addWidget(tools_group)
        review_group = QGroupBox("Finish verification")
        review_layout = QVBoxLayout(review_group)

        # Mark verification complete button
        self.complete_btn = QPushButton("✓ Verification Complete")
        self.complete_btn.clicked.connect(self.mark_complete)
        self.complete_btn.setStyleSheet("QPushButton { background-color: #4CAF50; color: white; font-weight: bold; }")
        review_layout.addWidget(self.complete_btn)

        # Next step button
        self.next_button = QPushButton("Next: Measure Vesicles →")
        self.next_button.clicked.connect(self.go_to_next_step)
        self.next_button.setEnabled(False)
        self.next_button.setStyleSheet("QPushButton:enabled { background-color: #2196F3; color: white; font-weight: bold; }")
        review_layout.addWidget(self.next_button)
        left_layout.addWidget(review_group)

        left_panel.setLayout(left_layout)
        left_panel.setMaximumWidth(320)

        # Right panel - image display
        right_panel = QWidget()
        right_layout = QVBoxLayout()

        # Display controls
        display_controls = QVBoxLayout()

        # First row - Zoom
        zoom_row = QHBoxLayout()
        zoom_row.addWidget(QLabel("Zoom:"))
        self.zoom_slider = QDoubleSpinBox()
        self.zoom_slider.setRange(0.001, 20.0)
        self.zoom_slider.setDecimals(3)
        self.zoom_slider.setValue(1.0)
        self.zoom_slider.setSingleStep(0.1)
        self.zoom_slider.setSuffix("x")
        self.zoom_slider.valueChanged.connect(self.adjust_zoom)
        zoom_row.addWidget(self.zoom_slider)
        self.fit_window_button = QPushButton("Fit window")
        self.fit_window_button.clicked.connect(self.fit_image_to_window)
        zoom_row.addWidget(self.fit_window_button)
        zoom_row.addStretch()
        display_controls.addLayout(zoom_row)

        # Second row - Brightness
        brightness_row = QHBoxLayout()
        brightness_row.addWidget(QLabel("Brightness:"))
        self.brightness_slider = QSpinBox()
        self.brightness_slider.setRange(-100, 100)
        self.brightness_slider.setValue(0)
        self.brightness_slider.valueChanged.connect(self.adjust_brightness_contrast)
        brightness_row.addWidget(self.brightness_slider)
        brightness_row.addStretch()
        display_controls.addLayout(brightness_row)

        # Brightness and contrast share an image-adjustment row.
        contrast_row = brightness_row
        contrast_row.addWidget(QLabel("Contrast:"))
        self.contrast_slider = QDoubleSpinBox()
        self.contrast_slider.setRange(0.5, 2.0)
        self.contrast_slider.setValue(1.0)
        self.contrast_slider.setSingleStep(0.1)
        self.contrast_slider.valueChanged.connect(self.adjust_brightness_contrast)
        contrast_row.addWidget(self.contrast_slider)
        contrast_row.addStretch()

        right_layout.addLayout(display_controls)

        mask_group = QGroupBox("Mask display · display only")
        mask_controls = QGridLayout(mask_group)
        self.mask_fill = QSpinBox()
        self.mask_fill.setRange(0, 80)
        self.mask_fill.setSuffix("%")
        self.mask_fill.setValue(12)
        self.mask_fill.setToolTip("0% leaves the image unfilled; outlines can be shown separately.")
        self.mask_fill.valueChanged.connect(lambda _: self.update_display())
        mask_controls.addWidget(QLabel("Fill opacity"), 0, 0)
        mask_controls.addWidget(self.mask_fill, 0, 1)
        self.show_outlines = QCheckBox("Dashed outlines")
        self.show_outlines.setChecked(True)
        self.show_outlines.toggled.connect(lambda _: self.display_label.update())
        mask_controls.addWidget(self.show_outlines, 0, 2)
        self.outline_opacity = QSpinBox()
        self.outline_opacity.setRange(0, 100)
        self.outline_opacity.setSuffix("%")
        self.outline_opacity.setValue(55)
        self.outline_opacity.valueChanged.connect(lambda _: self.display_label.update())
        mask_controls.addWidget(QLabel("Outline opacity"), 1, 0)
        mask_controls.addWidget(self.outline_opacity, 1, 1)
        self.toggle_mask_btn = QPushButton("Hide Mask Overlay")
        self.toggle_mask_btn.setCheckable(True)
        self.toggle_mask_btn.clicked.connect(self.toggle_mask_overlay)
        mask_controls.addWidget(self.toggle_mask_btn, 1, 2)
        mask_controls.setColumnStretch(3, 1)
        right_layout.addWidget(mask_group)

        # Image display area with mouse interaction
        self.display_label = InteractiveMaskLabel(self)
        self.display_label.setText("Load an image to begin")
        self.display_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.display_label.setMinimumSize(1, 1)
        self.display_label.setStyleSheet("QLabel { background-color: #2b2b2b; color: white; }")

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidget(self.display_label)
        self.scroll_area.setWidgetResizable(False)
        self.scroll_area.viewport().installEventFilter(self)
        right_layout.addWidget(self.scroll_area)

        # Status
        self.status_label = QLabel("Ready")
        right_layout.addWidget(self.status_label)

        right_panel.setLayout(right_layout)

        # Add panels to main layout
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(1, 3)

        layout.addWidget(splitter)
        self.setLayout(layout)

    def set_mode(self, mode):
        self.edit_shape_btn.setChecked(mode == "edit")
        self.circle_btn.setChecked(mode == "circle")
        self.display_label.cancel_gesture()
        self.display_label.drawing = False
        self.view_mode_btn.setChecked(mode == "view")
        self.delete_mode_btn.setChecked(mode == "delete")
        self.draw_mode_btn.setChecked(mode == "draw")
        self.display_label.tracing_active = False
        self.display_label.polygon_points = []
        self.mode_help.setText({
            "view": "Drag to pan. Use Fit window to see the whole image.",
            "circle": "Drag from centre to rim, then reshape and save. Esc cancels drawing.",
            "edit": "Click a mask, or choose its ID, to reshape or move it.",
            "draw": "Right-click to start tracing; right-click again to close. Esc cancels.",
            "delete": "Click a mask to delete it. Undo restores the mask."
        }[mode])

    def navigate_file(self, delta):
        """Load the previous/next file; the selection change triggers autosave."""
        if self.file_list.count() == 0:
            return
        row = self.file_list.currentRow()
        row = 0 if row < 0 else max(0, min(self.file_list.count() - 1, row + delta))
        self.file_list.setCurrentRow(row)

    def browse_image_dir(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Select Image Directory")
        if dir_path:
            self.image_dir_edit.setText(dir_path)

    def browse_mask_dir(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Select Mask Directory")
        if dir_path:
            self.mask_dir_edit.setText(dir_path)

    def load_file_list(self):
        image_dir = Path(self.image_dir_edit.text())
        mask_dir = Path(self.mask_dir_edit.text())

        if not image_dir.exists() or not mask_dir.exists():
            QMessageBox.warning(self, "Error", "Please select valid directories!")
            return

        self.autosave_current_mask()
        self.file_list.clear()

        # Find matching image and mask pairs.
        #
        # Pairing is on the EXACT stem, using the same suffix-stripping helper
        # Step 4 uses, so the pair edited here is the pair measured later. A
        # previous build globbed "<stem>*cp_masks*", which is a prefix match:
        # image 1 also matched 10, 11, 12..., and because "1_" sorts after "10"
        # the first candidate was the wrong mask. Editing then wrote image 10's
        # mask while image 1 was on screen.
        image_files = sorted(
            (
                file_path for file_path in image_dir.rglob('*')
                if file_path.is_file()
                and file_path.suffix.lower() in FileOrganizationTab.SUPPORTED_IMAGE_EXTENSIONS
            ),
            key=lambda path: natural_key(path.as_posix()),
        )

        # Index the mask folder once by acquisition stem. Only true label
        # matrices are editable: RGB overlay PNGs do not retain the original
        # object IDs and cannot be reconstructed reliably.
        masks_by_stem = {}
        for candidate in mask_dir.rglob('*'):
            if not candidate.is_file() or candidate.suffix.lower() not in {'.tif', '.tiff', '.npy'}:
                continue
            if candidate.stem.casefold().endswith("_cp_masks_overlay"):
                continue
            stem = standardized_stem_from_mask(candidate.name).casefold()
            masks_by_stem.setdefault(stem, []).append(candidate)

        unmatched, ambiguous = [], []
        for img_file in image_files:
            candidates = sorted(
                masks_by_stem.get(img_file.stem.casefold(), []),
                key=lambda path: natural_key(path.as_posix()),
            )
            if not candidates:
                unmatched.append(img_file.name)
                continue
            if len(candidates) > 1:
                # Two mask files claim this image, usually because the folder was
                # segmented twice into different subfolders. Guessing would
                # reintroduce exactly the bug above.
                ambiguous.append(f"{img_file.name}: {', '.join(c.name for c in candidates)}")
                continue
            item = QListWidgetItem(img_file.stem)
            item.setData(Qt.ItemDataRole.UserRole, (str(img_file), str(candidates[0])))
            self.file_list.addItem(item)

        status = f"Loaded {self.file_list.count()} image-mask pairs"
        if unmatched:
            status += f" - {len(unmatched)} image(s) have no mask"
        if ambiguous:
            status += f" - {len(ambiguous)} ambiguous"
        self.status_label.setText(status)

        if ambiguous:
            listed = "\n".join(ambiguous[:8])
            if len(ambiguous) > 8:
                listed += f"\n... and {len(ambiguous) - 8} more"
            QMessageBox.warning(
                self, "Ambiguous Masks",
                f"{len(ambiguous)} image(s) match more than one mask file and were "
                f"left out rather than paired by guesswork:\n\n{listed}\n\n"
                "Keep one mask per image in the mask folder.",
            )
        if self.file_list.count() > 0:
            self.file_list.setCurrentRow(0)

    def load_image_and_mask(self, item, previous=None):
        """Load and display image with mask overlay"""
        if item is None:
            return
        if previous is not None and not self.autosave_current_mask():
            self.file_list.blockSignals(True)
            self.file_list.setCurrentItem(previous)
            self.file_list.blockSignals(False)
            return
        paths = item.data(Qt.ItemDataRole.UserRole)
        if not paths:
            return

        self.display_label.cancel_gesture()
        self.mask_history.clear()
        self.undo_button.setEnabled(False)
        self.current_image = self.current_mask = None
        img_path, mask_path = paths
        self.original_image_path = img_path
        self.mask_path = mask_path

        try:
            # Load image
            if tifffile and Path(img_path).suffix.lower() in ['.tif', '.tiff']:
                self.current_image = tifffile.imread(img_path)
            elif PILImage:
                self.current_image = np.array(PILImage.open(img_path))
            else:
                raise Exception("No image loading library available")

            # Load the label mask.
            mask_ext = Path(mask_path).suffix.lower()
            if mask_ext == '.npy':
                self.current_mask = np.load(mask_path, allow_pickle=False)
            elif tifffile and mask_ext in ['.tif', '.tiff']:
                self.current_mask = tifffile.imread(mask_path)
            elif PILImage:
                self.current_mask = np.array(PILImage.open(mask_path))
            else:
                raise Exception("No mask loading library available")

            # Ensure mask is 2D integer array
            self.current_mask = np.squeeze(np.asarray(self.current_mask))
            while self.current_mask.ndim > 3:
                self.current_mask = self.current_mask[0]
            if self.current_mask.ndim == 3:
                self.current_mask = (
                    self.current_mask[..., 0]
                    if self.current_mask.shape[-1] in (3, 4)
                    else self.current_mask[0]
                )
            if self.current_mask.ndim != 2:
                raise ValueError(f"Mask must be a 2D label image; got {self.current_mask.shape}")
            self.current_mask = self.current_mask.astype(int)
            self.mask_dirty = False

            image_shape = self._display_plane(self.current_image).shape
            if image_shape != self.current_mask.shape:
                raise ValueError(
                    f"Image and mask dimensions differ: {image_shape} vs {self.current_mask.shape}"
                )

            # Display
            self.refresh_mask_ids()
            self.fit_image_to_window()
            self.status_label.setText(f"Loaded: {Path(img_path).name}")

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load files:\n{str(e)}")

    def refresh_mask_ids(self):
        self._outline_cache = None
        self.object_selector.clear()
        self.object_selector.addItem("Edit object by ID…", None)
        for n in np.unique(self.current_mask):
            if n:
                self.object_selector.addItem(f"Object {n}", int(n))

    def edit_existing_shape(self, ident):
        from vesicle_outline import extract_outline
        if not ident or self.current_mask is None:
            return
        try:
            self.edit_shape(ident, extract_outline(self.current_mask == ident))
        except ValueError:
            self.status_label.setText("This mask has holes or separate pieces. Delete it and replace it with Add circle or Trace.")

    def add_circle_shape(self, start, end):
        from vesicle_mask_editor import circle_points
        try:
            self.edit_shape(int(self.current_mask.max()) + 1, circle_points(start, end))
        except ValueError as exc:
            self.status_label.setText(str(exc))
        self.update_display()

    def edit_shape(self, ident, points):
        from vesicle_mask_editor import ShapeDialog
        dlg = ShapeDialog(self, ident, points)
        if dlg.exec() and dlg.result_mask is not None:
            self.remember_mask_edit()
            self.current_mask = dlg.result_mask
            self.mask_dirty = False
            self.mask_fill.setValue(dlg.fill.value())
            self.refresh_mask_ids()
            self.status_label.setText(f"Saved mask · Object {ident}")
        self.object_selector.setCurrentIndex(0)
        self.update_display()

    def display_gray(self):
        img = self._display_plane(self.current_image).astype(np.float32)
        finite = np.isfinite(img)
        if not finite.any():
            return np.zeros(img.shape, np.uint8)
        lo, hi = img[finite].min(), img[finite].max()
        img = (np.where(finite, img, lo) - lo) * (255. / max(float(hi-lo), 1e-10))
        return np.clip(img * self.contrast + self.brightness, 0, 255).astype(np.uint8)

    def update_display(self):
        """Update the display with current image and mask"""
        if self.current_image is None or self.current_mask is None:
            return

        from vesicle_mask_editor import overlay_image
        img = self.display_gray()
        overlay = (overlay_image(img, self.current_mask, self.mask_fill.value(), self.get_color_for_label)
                   if self.show_mask_overlay else np.repeat(img[..., None], 3, axis=2))

        # Convert to QPixmap
        h, w = overlay.shape[:2]
        # Ensure overlay is C-contiguous for proper QImage conversion
        overlay = np.ascontiguousarray(overlay)
        bytes_per_line = w * 3  # 3 bytes per pixel (RGB)
        q_img = QImage(overlay.data.tobytes(), w, h, bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img)

        # Apply zoom and scale to fit display
        scaled = pixmap.scaled(max(1, int(w * self.display_label.zoom_level)), max(1, int(h * self.display_label.zoom_level)), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.display_label.setPixmap(scaled)

        # Resize label to pixmap size to enable scrolling when zoomed
        self.display_label.resize(scaled.size())

    def update_display_with_polygon(self, polygon_points):
        """Update display showing the polygon being traced"""
        self.display_label.polygon_points = list(polygon_points)
        self.display_label.update()

    def adjust_brightness_contrast(self):
        """Update brightness and contrast values and refresh display"""
        self.brightness = self.brightness_slider.value()
        self.contrast = self.contrast_slider.value()
        self.update_display()

    def adjust_zoom(self):
        """Update zoom level and refresh display"""
        self._fit_zoom = False
        self.display_label.zoom_level = self.zoom_slider.value()
        self.update_display()

    def toggle_mask_overlay(self):
        """Toggle mask overlay visibility"""
        self.show_mask_overlay = not self.show_mask_overlay
        self.toggle_mask_btn.setText("Show Mask Overlay" if not self.show_mask_overlay else "Hide Mask Overlay")
        self.update_display()

    def mask_outline_paths(self):
        from vesicle_mask_editor import mask_contours
        if self._outline_cache is None or self._outline_mask is not self.current_mask:
            self._outline_cache = mask_contours(self.current_mask)
            self._outline_mask = self.current_mask
        return self._outline_cache

    def get_color_for_label(self, label_id):
        """Generate a consistent color for each label"""
        generator = np.random.default_rng(int(label_id))
        return tuple(generator.integers(50, 255, 3).tolist())

    @staticmethod
    def _display_plane(image):
        """Reduce grayscale, RGB(A), or stacked data to a 2D display plane."""
        arr = np.squeeze(np.asarray(image))
        if arr.ndim >= 3 and arr.shape[-1] in (3, 4):
            arr = arr.mean(axis=-1)
        if arr.ndim > 2:
            arr = arr.mean(axis=tuple(range(arr.ndim - 2)))
        if arr.ndim != 2:
            raise ValueError(f"Image must reduce to two dimensions; got {arr.shape}")
        return arr

    def eventFilter(self, obj, event):
        if hasattr(self, "scroll_area") and obj is self.scroll_area.viewport() and event.type() == QEvent.Type.Resize and self._fit_zoom:
            QTimer.singleShot(0, self.fit_image_to_window)
        return super().eventFilter(obj, event)

    def fit_image_to_window(self):
        self._fit_zoom = True
        if self.current_image is None:
            return
        height, width = self._display_plane(self.current_image).shape
        viewport = self.scroll_area.viewport()
        zoom = max(.001, min(20., (viewport.width()-4)/width, (viewport.height()-4)/height))
        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(zoom)
        self.zoom_slider.blockSignals(False)
        self.display_label.zoom_level = zoom
        self.update_display()

    def remember_mask_edit(self):
        self._outline_cache = None
        if self.current_mask is not None:
            self.mask_history.push(self.current_mask)
            self.undo_button.setEnabled(True)

    def undo_mask_edit(self):
        self.display_label.tracing_active = False
        self.display_label.polygon_points = []
        self.display_label.cancel_gesture()
        self.display_label.drawing = False
        if self.current_mask is None:
            return
        previous = self.mask_history.undo(self.current_mask)
        if previous is not None:
            self.current_mask = previous
            self.mask_dirty = True
            self.status_label.setText("Mask edit undone (save pending)")
            self.refresh_mask_ids()
        self.undo_button.setEnabled(bool(self.mask_history.snapshots))
        self.update_display()

    def mark_mask_dirty(self):
        self.mask_dirty = True
        self.refresh_mask_ids()

    def autosave_current_mask(self):
        if self.mask_dirty and self.current_mask is not None and self.mask_path:
            return self.save_mask(show_message=False)
        return True

    def write_label_mask(self, labels):
        from vesicle_mask_editor import atomic_mask_write
        dtype = np.uint16 if labels.max() <= 65535 else np.uint32
        atomic_mask_write(self.mask_path, labels.astype(dtype))

    def save_mask(self, show_message=True):
        """Save the edited mask"""
        if self.current_mask is None or self.mask_path is None:
            QMessageBox.warning(self, "Error", "No mask loaded!")
            return

        try:
            self.write_label_mask(self.current_mask)
            self.mask_dirty = False
            self.status_label.setText(f"Saved: {Path(self.mask_path).name}")
            if show_message:
                QMessageBox.information(self, "Success", "Mask saved successfully!")
            return True

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save mask:\n{str(e)}")
            return False

    def mark_complete(self):
        """Mark mask verification as complete"""
        mask_dir = self.mask_dir_edit.text()
        image_dir = self.image_dir_edit.text()

        if not mask_dir or not image_dir:
            QMessageBox.warning(self, "Warning", "Please load files first!")
            return

        if not self.autosave_current_mask():
            return

        reply = QMessageBox.question(
            self,
            "Confirm Completion",
            "Have you reviewed and edited all necessary masks?\n\nThis will proceed to the measurement step.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )

        if reply == QMessageBox.StandardButton.Yes:
            self.next_button.setEnabled(True)
            output_data = {
                'verified_masks': mask_dir,
                'seg_images': image_dir
            }
            self.step_completed.emit(output_data)
            self.status_label.setText("✓ Verification complete - Ready for next step")

    def go_to_next_step(self):
        """Navigate to next tab"""
        parent = self.parent()
        while parent and not isinstance(parent, QTabWidget):
            parent = parent.parent()
        if parent:
            parent.setCurrentIndex(3)  # Go to Measurement tab


class MeasurementTab(QWidget):
    """Tab for measuring vesicles from segmentation masks"""

    step_completed = pyqtSignal(dict)  # Signal to notify completion with output data

    def __init__(self, parent=None):
        super().__init__(parent)
        self.hierarchy_rows = []
        self.signal_dir_raw = ""
        self.signal_dir_flatfield = ""
        self.flatfield_manifest_path = ""
        self.init_ui()

    def set_input_from_previous(self, data):
        """Set input directories from previous step"""
        if 'verified_masks' in data:
            self.mask_dir_edit.setText(data['verified_masks'])
            parent = Path(data['verified_masks']).parent
            self.output_dir_edit.setText(str(parent / "Results"))
        self.set_signal_sources(data)

    def set_signal_sources(self, data):
        """Record both the original and the flat-field corrected signal folders.

        Correction never replaces the originals in v5, so the measurement step
        offers an explicit choice between them and records which was used in
        every CSV row.
        """
        if data.get('sig_output_raw'):
            self.signal_dir_raw = data['sig_output_raw']
            self.signal_dir_flatfield = data.get('sig_output_flatfield', '')
            self.flatfield_manifest_path = data.get('flatfield_manifest', '')
        if data.get('sig_output_flatfield'):
            self.signal_dir_flatfield = data['sig_output_flatfield']
        if data.get('flatfield_manifest'):
            self.flatfield_manifest_path = data['flatfield_manifest']
        self.raw_camera_offset = data.get('camera_offset')
        self.camera_offset_known.setChecked(data.get('camera_offset') is not None)
        if data.get('camera_offset') is not None:
            self.camera_offset_known.setChecked(True)
            self.camera_offset_value.setValue(float(data['camera_offset']))
        self._refresh_signal_source_combo()

    def _refresh_signal_source_combo(self):
        has_corrected = bool(getattr(self, "signal_dir_flatfield", ""))
        self.signal_source_combo.blockSignals(True)
        self.signal_source_combo.clear()
        self.signal_source_combo.addItem("Original images", "raw")
        if has_corrected:
            self.signal_source_combo.addItem("Flat-field corrected images", "flatfield")
            self.signal_source_combo.setCurrentIndex(1)
        self.signal_source_combo.blockSignals(False)
        self._apply_signal_source()

    def _apply_signal_source(self):
        choice = str(self.signal_source_combo.currentData() or "raw")
        if choice == "flatfield" and getattr(self, "signal_dir_flatfield", ""):
            self.signal_dir_edit.setText(self.signal_dir_flatfield)
            if self.flatfield_manifest_path and Path(self.flatfield_manifest_path).is_file():
                calibration = json.loads(Path(self.flatfield_manifest_path).read_text())
                known = str(calibration.get("pedestal_source", "")).startswith(("user", "measured"))
                self.camera_offset_known.setChecked(known)
                if known: self.camera_offset_value.setValue(float(calibration["pedestal"]))
        elif getattr(self, "signal_dir_raw", ""):
            self.signal_dir_edit.setText(self.signal_dir_raw)
            offset = getattr(self, "raw_camera_offset", None)
            self.camera_offset_known.setChecked(offset is not None)
            if offset is not None: self.camera_offset_value.setValue(float(offset))

    def init_ui(self):
        layout = QVBoxLayout()
        self.measurement_mode = QComboBox()
        self.measurement_mode.addItem("Full fluorescence measurement", "fluorescence")
        self.measurement_mode.addItem("Fast: segmentation counts and morphology only", "segmentation")
        self.measurement_mode.setToolTip("Plate-reader default. Counts each acquisition once across channels, includes empty fields, and skips fluorescence processing.")
        layout.addWidget(self.measurement_mode)
        self.fast_calibration_known = QCheckBox("Fast mode: use the supplied µm/pixel calibration (otherwise report pixels only)")
        self.fast_calibration_known.setChecked(False)
        layout.addWidget(self.fast_calibration_known)
        self.counts_table = QTableWidget()
        self.counts_table.setMaximumHeight(220)
        self.counts_table.setVisible(False)
        layout.addWidget(self.counts_table)

        # Directories
        dirs_group = QGroupBox("Input/Output Directories")
        dirs_layout = QVBoxLayout()

        mask_row = QHBoxLayout()
        self.mask_dir_edit = QLineEdit()
        mask_browse = QPushButton("Browse...")
        mask_browse.clicked.connect(lambda: self.browse_dir(self.mask_dir_edit, "Select Mask Directory"))
        mask_row.addWidget(QLabel("Masks:"))
        mask_row.addWidget(self.mask_dir_edit)
        mask_row.addWidget(mask_browse)
        dirs_layout.addLayout(mask_row)

        signal_row = QHBoxLayout()
        self.signal_dir_edit = QLineEdit()
        signal_browse = QPushButton("Browse...")
        signal_browse.clicked.connect(lambda: self.browse_dir(self.signal_dir_edit, "Select Signal Directory"))
        signal_row.addWidget(QLabel("Signal Images:"))
        signal_row.addWidget(self.signal_dir_edit)
        signal_row.addWidget(signal_browse)
        dirs_layout.addLayout(signal_row)

        output_row = QHBoxLayout()
        self.output_dir_edit = QLineEdit()
        output_browse = QPushButton("Browse...")
        output_browse.clicked.connect(lambda: self.browse_dir(self.output_dir_edit, "Select Output Directory"))
        output_row.addWidget(QLabel("Output CSVs:"))
        output_row.addWidget(self.output_dir_edit)
        output_row.addWidget(output_browse)
        dirs_layout.addLayout(output_row)

        dirs_group.setLayout(dirs_layout)
        layout.addWidget(dirs_group)

        # Experiment hierarchy from Step 1.
        mapping_group = QGroupBox("Experiment Hierarchy & Analysis Groups")
        mapping_layout = QVBoxLayout()

        manifest_row = QHBoxLayout()
        manifest_row.addWidget(QLabel("Step 1 metadata:"))
        self.manifest_edit = QLineEdit()
        manifest_row.addWidget(self.manifest_edit)
        manifest_browse = QPushButton("Browse...")
        manifest_browse.clicked.connect(self.browse_manifest)
        manifest_row.addWidget(manifest_browse)
        refresh_hierarchy = QPushButton("Refresh")
        refresh_hierarchy.clicked.connect(self.load_hierarchy)
        manifest_row.addWidget(refresh_hierarchy)
        mapping_layout.addLayout(manifest_row)

        self.pool_replicates = QCheckBox("Pool replicates in downstream summary groups")
        self.pool_replicates.setChecked(True)
        mapping_layout.addWidget(self.pool_replicates)

        mapping_hint = QLabel(
            "Uncheck Include to omit a branch. To combine branches, give their Output fields "
            "the same names. Original hierarchy and replicate values remain in the CSV metadata."
        )
        mapping_hint.setWordWrap(True)
        mapping_hint.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        mapping_layout.addWidget(mapping_hint)

        self.hierarchy_table = QTableWidget()
        self.hierarchy_table.setColumnCount(self.HIERARCHY_IMAGE_COLUMN + 1)
        self.hierarchy_level_names = dict(DEFAULT_LEVEL_NAMES)
        self._refresh_hierarchy_headers()
        self.hierarchy_table.setMinimumHeight(260)
        mapping_layout.addWidget(self.hierarchy_table)

        mapping_group.setLayout(mapping_layout)
        layout.addWidget(mapping_group)

        # Measurement parameters
        params_group = QGroupBox("Measurement Parameters")
        params_layout = QVBoxLayout()

        info_label = QLabel("Background is measured outside objects, with optional aggregate and halo exclusions.")
        info_label.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        params_layout.addWidget(info_label)

        # Micron to pixel conversion
        micron_row = QHBoxLayout()
        micron_row.addWidget(QLabel("Micron/Pixel Ratio:"))
        self.micron_per_pixel = QDoubleSpinBox()
        self.micron_per_pixel.setRange(0.001, 10.0)
        self.micron_per_pixel.setValue(0.233)
        self.micron_per_pixel.setDecimals(4)
        self.micron_per_pixel.setSuffix(" µm/px")
        micron_row.addWidget(self.micron_per_pixel)
        micron_row.addStretch()
        params_layout.addLayout(micron_row)

        # Size filtering
        self.enable_size_filter = QCheckBox("Exclude objects smaller than:")
        self.enable_size_filter.setChecked(False)
        params_layout.addWidget(self.enable_size_filter)

        size_row = QHBoxLayout()
        size_row.addSpacing(30)  # Indent
        self.min_diameter = QDoubleSpinBox()
        self.min_diameter.setRange(0.1, 1000.0)
        self.min_diameter.setValue(10.0)
        self.min_diameter.setSuffix(" µm diameter")
        self.min_diameter.setEnabled(False)
        self.enable_size_filter.toggled.connect(self.min_diameter.setEnabled)
        size_row.addWidget(self.min_diameter)
        size_row.addStretch()
        params_layout.addLayout(size_row)

        # GUV compartment measurements
        source_row = QHBoxLayout()
        source_row.addWidget(QLabel("Signal source:"))
        self.signal_source_combo = QComboBox()
        self.signal_source_combo.addItem("Original images", "raw")
        self.signal_source_combo.currentIndexChanged.connect(self._apply_signal_source)
        self.signal_source_combo.setToolTip(
            "Measure the originals or the flat-field corrected copies. Both are kept, so you can "
            "run the analysis twice and confirm the correction did not create the effect.")
        source_row.addWidget(self.signal_source_combo)
        source_row.addStretch()
        params_layout.addLayout(source_row)

        params_layout.addWidget(QLabel(""))
        guv_label = QLabel("GUV Compartment Measurements:")
        guv_label.setStyleSheet("font-weight: bold;")
        params_layout.addWidget(guv_label)

        guv_hint = QLabel(
            "A membrane reference centers the capture band on the structural fluorescence peak; "
            "a lumen reference centers it on the lumen edge. The same regions measure every "
            "signal channel after the selected alignment. The lumen guard and "
            "outside annulus follow the detected contour. Widths are in microns."
        )
        guv_hint.setWordWrap(True)
        guv_hint.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        params_layout.addWidget(guv_hint)

        from vesicle_correction_gui import CorrectionControls
        self.correction_controls = CorrectionControls()
        params_layout.addWidget(self.correction_controls)

        reference_row = QHBoxLayout()
        reference_row.addWidget(QLabel("Contour reference (from Step 1):"))
        self.reference_kind = QComboBox()
        self.reference_kind.addItem("Mask perimeter (legacy)", "mask")
        self.reference_kind.addItem("Membrane fluorescence peak", "membrane")
        self.reference_kind.addItem("Lumen edge", "lumen")
        self.reference_kind.addItem("DIC bead mask (fixed surface capture)", "dic")
        self.reference_kind.currentIndexChanged.connect(self._warn_lumen_reference)
        reference_row.addWidget(self.reference_kind)
        params_layout.addLayout(reference_row)
        reference_dir_row = QHBoxLayout()
        reference_dir_row.addWidget(QLabel("Reference images:"))
        self.reference_dir_edit = QLineEdit()
        reference_dir_row.addWidget(self.reference_dir_edit)
        reference_browse = QPushButton("Browse...")
        reference_browse.clicked.connect(lambda: self.browse_dir(self.reference_dir_edit, "Select Structural Reference Images"))
        reference_dir_row.addWidget(reference_browse)
        params_layout.addLayout(reference_dir_row)

        method_row = QHBoxLayout()
        method_row.addSpacing(30)
        method_row.addWidget(QLabel("Membrane measurement:"))
        self.membrane_method = QComboBox()
        self.membrane_method.addItem("Legacy radial profile peak (includes soluble signal)", "profile")
        self.membrane_method.addItem("Joint compartment fit (recommended with calibrated PSF)", "fit")
        self.membrane_method.addItem("Band mean", "band")
        method_row.addWidget(self.membrane_method)
        method_row.addStretch()
        params_layout.addLayout(method_row)

        def _um_row(label, default, minimum=0.0, maximum=20.0, tip=""):
            row = QHBoxLayout()
            row.addSpacing(30)
            row.addWidget(QLabel(label))
            spin = QDoubleSpinBox()
            spin.setRange(minimum, maximum)
            spin.setDecimals(3)
            spin.setSingleStep(0.05)
            spin.setValue(default)
            spin.setSuffix(" µm")
            if tip:
                spin.setToolTip(tip)
            row.addWidget(spin)
            row.addStretch()
            params_layout.addLayout(row)
            return spin

        self.membrane_half_width = _um_row(
            "Membrane band half-width:", 0.47, 0.01, 20.0,
            "Roughly the optical resolution. Only affects the band columns; the profile columns are independent of it.")
        self.reference_search = _um_row(
            "Reference search half-width:", 1.2, .05, 20.0,
            "Search this far inward/outward from the mask for the structural membrane peak or lumen edge. "
            "Increase only if the initial mask is displaced further. Failed placements are flagged.")
        self.lumen_gap = _um_row(
            "Lumen guard band:", 0.47, 0.0, 20.0,
            "Extra clearance between the membrane band and the lumen. v3 had none, which inflated the lumen.")
        self.outside_gap = _um_row("Outside exclusion gap:", 0.47, 0.0, 20.0)
        self.outside_width = _um_row("Local-background annulus width:", 1.17, 0.05, 40.0)
        self.neighbour_margin = _um_row(
            "Clearance from neighbouring objects:", 0.70, 0.0, 20.0,
            "Annulus pixels within this distance of another vesicle are excluded, so a neighbour's "
            "point-spread skirt is never sampled as background.")
        self.profile_extent = _um_row(
            "Radial profile half-length:", 1.2, 0.2, 20.0,
            "How far each profile reaches on either side of the contour.")

        self.membrane_psf_fwhm = _um_row(
            "Measured PSF FWHM for joint fit:", 0.0, 0.0, 10.0,
            "Effective lateral Gaussian PSF FWHM at these settings; zero means unset. "
            "Geometry must follow the NBD membrane.")
        self.membrane_psf_fwhm.setSpecialValueText("Not calibrated")
        psf_row = QHBoxLayout()
        psf_row.addWidget(QLabel("Per-channel PSF overrides (channel=µm):"))
        self.membrane_psf_channels = QLineEdit()
        self.membrane_psf_channels.setPlaceholderText("Enter measured widths, separated by commas")
        psf_row.addWidget(self.membrane_psf_channels)
        params_layout.addLayout(psf_row)
        object_row = QHBoxLayout()
        object_row.addWidget(QLabel("Object type:"))
        self.object_type = QComboBox()
        self.object_type.addItem("GUV / synthetic cell", "guv")
        self.object_type.addItem("SUPER template (solid core; no lumen)", "super")
        self.object_type.addItem("DIC-segmented agarose / magnetic bead", "bead")
        object_row.addWidget(self.object_type)
        params_layout.addLayout(object_row)
        from vesicle_correction_gui import BeadControls
        self.bead_controls = BeadControls()
        self.bead_controls.setVisible(False)
        params_layout.addWidget(self.bead_controls)
        self.object_type.currentIndexChanged.connect(self._apply_bead_mode)
        self.reference_kind.currentIndexChanged.connect(self._reference_mode_changed)
        fit_hint = QLabel(
            "The fit writes membrane_fit_integral_mean, a signed component in intensity × µm. "
            "Legacy ratios stay unchanged for comparison. This section model does not separate "
            "unresolved SUPER reservoirs or calibrate absolute surface density.")
        fit_hint.setWordWrap(True)
        params_layout.addWidget(fit_hint)

        min_lumen_snr_row = QHBoxLayout()
        min_lumen_snr_row.addSpacing(30)
        min_lumen_snr_row.addWidget(QLabel("Minimum lumen SNR for enrichment:"))
        self.min_lumen_snr = QDoubleSpinBox()
        self.min_lumen_snr.setRange(0.0, 100.0)
        self.min_lumen_snr.setDecimals(2)
        self.min_lumen_snr.setValue(3.0)
        self.min_lumen_snr.setToolTip(
            "Below this, membrane_enrichment_ratio is censored and the row is marked, rather than "
            "producing an unbounded ratio from a near-zero denominator.")
        min_lumen_snr_row.addWidget(self.min_lumen_snr)
        min_lumen_snr_row.addStretch()
        params_layout.addLayout(min_lumen_snr_row)

        params_layout.addWidget(QLabel(""))
        detector_label = QLabel("Detector Calibration:")
        detector_label.setStyleSheet("font-weight: bold;")
        params_layout.addWidget(detector_label)

        detector_hint = QLabel(
            "The pedestal cannot be estimated from an image whose medium carries fluorophore. "
            "Without it, membrane_enrichment_ratio and the *_excess_/_contrast_snr columns stay "
            "valid; the *_to_outside_ratio columns are offset-inclusive and are marked as such."
        )
        detector_hint.setWordWrap(True)
        detector_hint.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        params_layout.addWidget(detector_hint)

        self.camera_offset_known = QCheckBox("Detector pedestal is known:")
        params_layout.addWidget(self.camera_offset_known)
        offset_row = QHBoxLayout()
        offset_row.addSpacing(30)
        self.camera_offset_value = QDoubleSpinBox()
        self.camera_offset_value.setRange(0.0, 65535.0)
        self.camera_offset_value.setDecimals(2)
        self.camera_offset_value.setValue(100.0)
        self.camera_offset_value.setSuffix(" counts")
        self.camera_offset_value.setEnabled(False)
        self.camera_offset_known.toggled.connect(self.camera_offset_value.setEnabled)
        offset_row.addWidget(self.camera_offset_value)
        offset_row.addStretch()
        params_layout.addLayout(offset_row)

        self.saturation_level = QDoubleSpinBox()
        self.saturation_level.setRange(0, 4294967295)
        self.saturation_level.setSpecialValueText("Auto (inferred, not calibrated)")
        self.saturation_level.setToolTip("Enter the actual clipping ceiling for this acquisition. Zero leaves the existing inference active.")
        params_layout.addWidget(QLabel("Detector clipping ceiling (counts):"))
        params_layout.addWidget(self.saturation_level)

        self.estimate_camera_offset = QCheckBox(
            "Estimate the pedestal from the background (only if the medium is dye-free)")
        params_layout.addWidget(self.estimate_camera_offset)

        self.use_raw_for_saturation = QCheckBox(
            "Detect clipping against the original images (required when measuring corrected data)")
        self.use_raw_for_saturation.setChecked(True)
        params_layout.addWidget(self.use_raw_for_saturation)

        min_region_row = QHBoxLayout()
        min_region_row.addSpacing(30)
        min_region_row.addWidget(QLabel("Minimum pixels per compartment (QC):"))
        self.min_region_pixels = QSpinBox()
        self.min_region_pixels.setRange(1, 1000000)
        self.min_region_pixels.setValue(20)
        min_region_row.addWidget(self.min_region_pixels)
        min_region_row.addStretch()
        params_layout.addLayout(min_region_row)

        circularity_row = QHBoxLayout()
        circularity_row.addSpacing(30)
        circularity_row.addWidget(QLabel("Minimum circularity (QC):"))
        self.min_circularity = QDoubleSpinBox()
        self.min_circularity.setRange(0.0, 1.0)
        self.min_circularity.setDecimals(2)
        self.min_circularity.setSingleStep(0.05)
        self.min_circularity.setValue(0.70)
        circularity_row.addWidget(self.min_circularity)
        circularity_row.addStretch()
        params_layout.addLayout(circularity_row)

        aspect_row = QHBoxLayout()
        aspect_row.addSpacing(30)
        aspect_row.addWidget(QLabel("Maximum aspect ratio (QC):"))
        self.max_aspect_ratio = QDoubleSpinBox()
        self.max_aspect_ratio.setRange(1.0, 100.0)
        self.max_aspect_ratio.setDecimals(2)
        self.max_aspect_ratio.setSingleStep(0.1)
        self.max_aspect_ratio.setValue(2.0)
        aspect_row.addWidget(self.max_aspect_ratio)
        aspect_row.addStretch()
        params_layout.addLayout(aspect_row)

        params_group.setLayout(params_layout)
        layout.addWidget(params_group)

        # Run button
        self.run_button = QPushButton("Measure Vesicles")
        self.run_button.clicked.connect(self.run_measurement)
        layout.addWidget(self.run_button)

        # Next step button
        self.next_button = QPushButton("Next: Validate Signal Thresholds →")
        self.next_button.clicked.connect(self.go_to_next_step)
        self.next_button.setEnabled(False)
        self.next_button.setStyleSheet("QPushButton:enabled { background-color: #2196F3; color: white; font-weight: bold; }")
        layout.addWidget(self.next_button)

        # Progress
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        # Log
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(200)
        layout.addWidget(QLabel("Log:"))
        layout.addWidget(self.log_text)

        layout.addStretch()
        self.setLayout(layout)

    def set_manifest_from_path(self, manifest_path):
        self.manifest_edit.setText(str(manifest_path))
        self.load_hierarchy()
        if Path(manifest_path).is_file():
            payload = load_manifest(Path(manifest_path))
            self.measurement_mode.setCurrentIndex(self.measurement_mode.findData("segmentation" if payload.get("naming_system") == NAMING_CYTATION else "fluorescence"))
            calibration = payload.get("pixel_calibration")
            if calibration:
                self.micron_per_pixel.setValue(calibration["micron_per_pixel"])
                self.fast_calibration_known.setChecked(True)
                if calibration.get("saturation_level"):
                    self.saturation_level.setValue(calibration["saturation_level"])
            else:
                self.fast_calibration_known.setChecked(False)
                self.saturation_level.setValue(0)
            self.raw_camera_offset = payload.get("detector_offset")
            self.camera_offset_known.setChecked(payload.get("detector_offset") is not None)
            if payload.get("detector_offset") is not None:
                self.camera_offset_value.setValue(float(payload["detector_offset"]))
            kind = payload.get("segmentation_reference_kind", "mask")
            if str(payload.get('segmentation_wavelength','')).strip().upper() == 'DIC':
                kind = 'dic'
            if kind == 'dic':
                self.object_type.setCurrentIndex(self.object_type.findData('bead'))
            elif self.object_type.currentData() == 'bead':
                self.object_type.setCurrentIndex(self.object_type.findData('guv'))
            index = self.reference_kind.findData(kind)
            if index >= 0:
                self.reference_kind.setCurrentIndex(index)
            directory = payload.get("segmentation_reference_dir", "")
            if directory:
                path = Path(directory)
                if not path.is_absolute():
                    path = Path(manifest_path).resolve().parent / path
                self.reference_dir_edit.setText(str(path))
            else:
                candidate = Path(manifest_path).resolve().parent / 'Segmentation'
                self.reference_dir_edit.setText(str(candidate) if kind == 'dic' and candidate.is_dir() else '')
            self.membrane_method.setCurrentIndex(self.membrane_method.findData("band" if kind != "mask" else "profile"))

    def _warn_lumen_reference(self):
        if self.reference_kind.currentData() == "lumen":
            QMessageBox.warning(self, "Lumen reference: experimental", LUMEN_REFERENCE_WARNING)

    def _reference_mode_changed(self):
        if self.reference_kind.currentData() == 'dic' and self.object_type.currentData() != 'bead':
            self.object_type.setCurrentIndex(self.object_type.findData('bead'))

    def _apply_bead_mode(self):
        bead = self.object_type.currentData() == 'bead'
        self.bead_controls.setVisible(bead)
        for widget in (self.membrane_method,self.reference_kind,self.reference_search,
                       self.membrane_half_width,self.outside_gap,self.outside_width,
                       self.membrane_psf_fwhm,self.membrane_psf_channels):
            widget.setEnabled(not bead)
        if bead:
            self.reference_kind.setCurrentIndex(self.reference_kind.findData('dic'))
            self.membrane_method.setCurrentIndex(self.membrane_method.findData('band'))
        elif self.reference_kind.currentData() == 'dic':
            self.reference_kind.setCurrentIndex(self.reference_kind.findData('mask'))

    def browse_manifest(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Step 1 Experiment Manifest", "", "JSON Files (*.json)"
        )
        if file_path:
            self.set_manifest_from_path(file_path)

    #: Step 4 hierarchy key components, in table-column order.
    HIERARCHY_KEY_FIELDS = (
        "condition", "condition_2", "timepoint", "subcondition",
        "subsubcondition", "subsubsubcondition", "replicate",
    )
    #: Column index -> analysis plan output field.
    HIERARCHY_OUTPUT_COLUMNS = {
        8: "output_condition",
        9: "output_condition_2",
        10: "output_timepoint",
        11: "output_subcondition",
        12: "output_subsubcondition",
        13: "output_subsubsubcondition",
    }
    #: First output column, and the column holding the per-branch image count.
    HIERARCHY_FIRST_OUTPUT_COLUMN = 8
    HIERARCHY_IMAGE_COLUMN = 14

    @staticmethod
    def _display_metadata_value(value, empty_label):
        return empty_label if value in (None, "") else str(value)

    def _refresh_hierarchy_headers(self):
        """Rebuild the Step 4 headers using the level names chosen in Step 1."""
        names = self.hierarchy_level_names
        self.hierarchy_table.setHorizontalHeaderLabels([
            "Include",
            names["condition"], names["condition_2"], names["timepoint"],
            names["subcondition"], names["sub_2"], names["sub_3"], names["replicate"],
            f"Output {names['condition'].lower()}",
            f"Output {names['condition_2'].lower()}",
            f"Output {names['timepoint'].lower()}",
            f"Output {names['subcondition'].lower()}",
            f"Output {names['sub_2'].lower()}",
            f"Output {names['sub_3'].lower()}",
            "Images",
        ])

    def load_hierarchy(self):
        """Populate editable analysis groups from Step 1 metadata."""
        manifest_path = self.manifest_edit.text().strip()
        if not manifest_path:
            return
        try:
            payload = load_manifest(Path(manifest_path))
            self.hierarchy_level_names = normalise_level_names(payload.get("level_names"))
            self._refresh_hierarchy_headers()

            grouped = {}
            for record in payload["records"]:
                key = (
                    record["condition"],
                    record.get("condition_2", "") or NO_CONDITION_2,
                    record.get("timepoint", ""),
                    record["subcondition"],
                    record.get("subsubcondition"),
                    record.get("subsubsubcondition"),
                    int(record.get("replicate", 1)),
                )
                grouped.setdefault(key, set()).add(record.get("image_number"))

            # Natural ordering, so 5min precedes 10min and rep2 precedes rep10.
            self.hierarchy_rows = sorted(
                grouped, key=lambda key: tuple(natural_key(value) for value in key)
            )
            self.hierarchy_table.setRowCount(len(self.hierarchy_rows))
            for row, key in enumerate(self.hierarchy_rows):
                (condition, condition_2, timepoint, subcondition,
                 subsubcondition, subsubsubcondition, replicate) = key

                include_item = QTableWidgetItem("Include")
                include_item.setFlags(include_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                include_item.setCheckState(Qt.CheckState.Checked)
                self.hierarchy_table.setItem(row, 0, include_item)

                original_values = (
                    condition,
                    self._display_metadata_value(condition_2, "—"),
                    self._display_metadata_value(timepoint, "—"),
                    subcondition,
                    self._display_metadata_value(subsubcondition, "—"),
                    self._display_metadata_value(subsubsubcondition, "—"),
                    replicate,
                )
                for column, value in enumerate(original_values, start=1):
                    item = QTableWidgetItem(str(value))
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    self.hierarchy_table.setItem(row, column, item)

                outputs = (
                    condition,
                    "" if condition_2 in (None, "", NO_CONDITION_2) else str(condition_2),
                    "" if timepoint in (None, "", NO_TIMEPOINT) else str(timepoint),
                    "" if subcondition == NO_SUBCONDITION else subcondition,
                    "" if subsubcondition is None else str(subsubcondition),
                    "" if subsubsubcondition is None else str(subsubsubcondition),
                )
                for column, value in enumerate(
                    outputs, start=self.HIERARCHY_FIRST_OUTPUT_COLUMN
                ):
                    self.hierarchy_table.setItem(row, column, QTableWidgetItem(value))

                images_item = QTableWidgetItem(str(len(grouped[key])))
                images_item.setFlags(images_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.hierarchy_table.setItem(row, self.HIERARCHY_IMAGE_COLUMN, images_item)
            self.hierarchy_table.resizeColumnsToContents()
            self.log_text.append(
                f"Loaded {len(self.hierarchy_rows)} experiment hierarchy branches."
            )
        except Exception as exc:
            QMessageBox.warning(
                self, "Metadata Error", f"Could not load experiment metadata:\n{exc}"
            )

    def build_analysis_plan(self, validate=True):
        if not self.hierarchy_rows:
            raise ValueError("Load the Step 1 experiment metadata before measuring vesicles.")
        rules = []
        for row, key in enumerate(self.hierarchy_rows):
            include_item = self.hierarchy_table.item(row, 0)
            included = include_item.checkState() == Qt.CheckState.Checked
            outputs = {
                field: self.hierarchy_table.item(row, column).text().strip()
                for column, field in self.HIERARCHY_OUTPUT_COLUMNS.items()
            }
            if validate and included and not outputs["output_condition"]:
                raise ValueError(
                    f"Row {row + 1} requires an Output "
                    f"{self.hierarchy_level_names['condition'].lower()} name."
                )
            rule = dict(zip(self.HIERARCHY_KEY_FIELDS, key))
            rule["include"] = included
            rule.update(outputs)
            rules.append(rule)
        return {
            "plan_version": PLAN_VERSION,
            "pool_replicates": self.pool_replicates.isChecked(),
            "level_names": dict(self.hierarchy_level_names),
            "rules": rules,
        }

    def apply_analysis_plan(self, plan):
        if not plan or not self.hierarchy_rows:
            return
        self.pool_replicates.setChecked(bool(plan.get("pool_replicates", True)))
        if plan.get("level_names"):
            self.hierarchy_level_names = normalise_level_names(plan["level_names"])
            self._refresh_hierarchy_headers()

        def rule_key(rule):
            return (
                rule.get("condition"),
                rule.get("condition_2") or NO_CONDITION_2,
                rule.get("timepoint", ""),
                rule.get("subcondition"),
                rule.get("subsubcondition"),
                rule.get("subsubsubcondition"),
                int(rule.get("replicate", 1) or 1),
            )

        rule_lookup = {rule_key(rule): rule for rule in plan.get("rules", [])}
        for row, key in enumerate(self.hierarchy_rows):
            rule = rule_lookup.get(key)
            if rule is None:
                continue
            self.hierarchy_table.item(row, 0).setCheckState(
                Qt.CheckState.Checked if rule.get("include", True) else Qt.CheckState.Unchecked
            )
            for column, field in self.HIERARCHY_OUTPUT_COLUMNS.items():
                self.hierarchy_table.item(row, column).setText(str(rule.get(field, "") or ""))

    def browse_dir(self, line_edit, title):
        dir_path = QFileDialog.getExistingDirectory(self, title)
        if dir_path:
            line_edit.setText(dir_path)
            # If setting mask directory and output is empty, auto-populate output
            if line_edit == self.mask_dir_edit and not self.output_dir_edit.text():
                parent = Path(dir_path).parent
                self.output_dir_edit.setText(str(parent / "Results"))

    def run_measurement(self):
        mask_dir = self.mask_dir_edit.text().strip()
        signal_dir = self.signal_dir_edit.text().strip()
        output_dir = self.output_dir_edit.text().strip()

        fast_mode = self.measurement_mode.currentData() == "segmentation"
        if not mask_dir or not Path(mask_dir).is_dir() or (not fast_mode and (not signal_dir or not Path(signal_dir).is_dir())):
            QMessageBox.warning(self, "Error", "Please select valid input directories!")
            return
        if not output_dir:
            QMessageBox.warning(self, "Error", "Please select an output directory!")
            return

        Path(output_dir).parent.mkdir(parents=True, exist_ok=True)

        self.log_text.clear()
        self.log_text.append("Starting vesicle measurement...")
        self.next_button.setEnabled(False)
        self.run_button.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)

        plan_folder = None
        try:
            analysis_plan = self.build_analysis_plan()
            plan_folder = tempfile.TemporaryDirectory(prefix="vesicle-plan-", dir=Path(output_dir).parent)
            analysis_plan_path = Path(plan_folder.name) / "analysis_plan.json"
            with analysis_plan_path.open("w", encoding="utf-8") as handle:
                json.dump(analysis_plan, handle, indent=2, ensure_ascii=False)

            # Run measure_vesicles.py
            python_exe = sys.executable
            script_path = Path(__file__).parent / "measure_vesicles.py"

            cmd = [
                python_exe, str(script_path),
                "--mask-dir", mask_dir,
                "--signal-dir", signal_dir or ".",
                "--measurement-mode", str(self.measurement_mode.currentData()),
                "--out-dir", output_dir,
                "--metadata-manifest", self.manifest_edit.text().strip(),
                "--analysis-plan", str(analysis_plan_path),
            ]

            if fast_mode and not self.fast_calibration_known.isChecked():
                cmd.append("--pixel-units-only")
            if not fast_mode:
                cmd.extend(self.correction_controls.arguments())
                if self.object_type.currentData() == 'bead':cmd.extend(self.bead_controls.arguments())

            # Add micron/pixel ratio
            cmd.extend(["--micron-per-pixel", str(self.micron_per_pixel.value())])

            if self.enable_size_filter.isChecked():
                cmd.extend(["--min-diameter-um", str(self.min_diameter.value())])

            # Compartment geometry, in microns
            cmd.extend([
                "--membrane-method", str(self.membrane_method.currentData() or "profile"),
                "--membrane-half-width-um", str(self.membrane_half_width.value()),
                "--lumen-gap-um", str(self.lumen_gap.value()),
                "--outside-gap-um", str(self.outside_gap.value()),
                "--outside-width-um", str(self.outside_width.value()),
                "--neighbour-margin-um", str(self.neighbour_margin.value()),
                "--profile-extent-um", str(self.profile_extent.value()),
                "--min-region-pixels", str(self.min_region_pixels.value()),
                "--min-circularity", str(self.min_circularity.value()),
                "--max-aspect-ratio", str(self.max_aspect_ratio.value()),
                "--min-lumen-snr", str(self.min_lumen_snr.value()),
            ])

            cmd.extend(["--object-type", str(self.object_type.currentData())])
            cmd.extend(["--reference-kind", str(self.reference_kind.currentData()),
                        "--reference-search-um", str(self.reference_search.value())])
            if self.reference_dir_edit.text().strip():
                cmd.extend(["--reference-dir", self.reference_dir_edit.text().strip()])
            if self.membrane_psf_fwhm.value() > 0:
                cmd.extend(["--membrane-psf-fwhm-um", str(self.membrane_psf_fwhm.value())])
            for entry in self.membrane_psf_channels.text().replace(",", " ").split():
                cmd.extend(["--membrane-psf-channel", entry])

            # Detector calibration
            if self.saturation_level.value() > 0:
                cmd.extend(["--saturation-level", str(self.saturation_level.value())])
            if self.camera_offset_known.isChecked():
                cmd.extend(["--camera-offset", str(self.camera_offset_value.value())])
            elif self.estimate_camera_offset.isChecked():
                cmd.append("--estimate-camera-offset")
            if self.signal_source_combo.currentData() == "flatfield" and getattr(self, "flatfield_manifest_path", "") and Path(self.flatfield_manifest_path).is_file():
                cmd.extend(["--flatfield-manifest", self.flatfield_manifest_path])
            measuring_corrected = str(self.signal_source_combo.currentData() or "raw") == "flatfield"
            if (self.use_raw_for_saturation.isChecked() and measuring_corrected
                    and getattr(self, "signal_dir_raw", "")):
                cmd.extend(["--saturation-reference-dir", self.signal_dir_raw])

            self.log_text.append(f"Running: {' '.join(cmd)}\n")

            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=subprocess_environment(),
                **subprocess_flags(),
            )

            for line in process.stdout:
                self.log_text.append(line.rstrip())
                QApplication.processEvents()

            process.wait()

            if process.returncode == 0:
                manifest_status = json.loads((Path(output_dir) / "current_measurements.json").read_text()).get("run_status", "complete")
                if manifest_status != "complete":
                    self.next_button.setEnabled(False)
                    QMessageBox.warning(self, "Incomplete run", "Some input pairings were deliberately skipped. Review the run provenance before analysis.")
                    return
                self.log_text.append("\n✓ Measurement complete!")

                if fast_mode:
                    with (Path(output_dir) / "segmentation_counts_by_condition.csv").open(newline="", encoding="utf-8") as handle:
                        reader = csv.DictReader(handle)
                        counts = list(reader)
                        fields = reader.fieldnames
                    self.counts_table.setColumnCount(len(fields))
                    self.counts_table.setHorizontalHeaderLabels(fields)
                    self.counts_table.setRowCount(len(counts))
                    for i, record in enumerate(counts):
                        for j, name in enumerate(fields):
                            self.counts_table.setItem(i, j, QTableWidgetItem(record[name]))
                    self.counts_table.setVisible(True)
                    self.counts_table.resizeColumnsToContents()
                    self.next_button.setEnabled(False)
                    QMessageBox.information(self, "Fast analysis complete", "Counts and morphology exported. No fluorescence was measured. Counts are shown in Step 4.")
                    return
                self.counts_table.setVisible(False)
                # Enable next button and emit completion signal
                self.next_button.setEnabled(True)
                output_data = {
                    'csv_output': output_dir,
                    'preferred_metric': ("surface_background_corrected_mean" if self.object_type.currentData() == 'bead' else "membrane_fit_integral_mean"
                                         if self.membrane_method.currentData() == "fit"
                                         else "membrane_background_corrected_mean"
                                         if self.membrane_method.currentData() == "band" else ""),
                    'mask_dir': mask_dir,
                    'signal_dir': signal_dir,
                    'signal_source': str(self.signal_source_combo.currentData() or "raw"),
                }
                self.step_completed.emit(output_data)

                QMessageBox.information(self, "Success", "Vesicle measurement completed successfully!")
            else:
                self.log_text.append(f"\n✗ Error: Process returned code {process.returncode}")
                QMessageBox.warning(self, "Error", f"Measurement failed with return code {process.returncode}")

        except Exception as e:
            self.log_text.append(f"\n✗ Error: {str(e)}")
            QMessageBox.critical(self, "Error", f"Failed to run measurement:\n{str(e)}")

        finally:
            if plan_folder is not None:
                plan_folder.cleanup()
            self.run_button.setEnabled(True)
            self.progress_bar.setVisible(False)

    def go_to_next_step(self):
        """Navigate to next tab"""
        parent = self.parent()
        while parent and not isinstance(parent, QTabWidget):
            parent = parent.parent()
        if parent:
            parent.setCurrentIndex(4)  # Go to signal-threshold validation tab


#: What each Step 4 quality-control flag means, shown as a tooltip in Step 5.
QC_FLAG_HELP = {
    "review_excluded": "Excluded from plotting. Use the individual Validate choice in Step 5 to restore an object.",
    "invalid_review_decision": "The saved review record is invalid. Reload an intact reviewed run.",
    "review_recalculation_pending": "Queued field edits must be recalculated before interpreting this value.",
    "bead_surface_outside_band": "A supported fluorescence ring extends outside the fixed bead surface band. Review alignment/mask/widths; this object's surface outputs are unavailable.",
    "bead_merged_or_irregular": "The DIC mask is unusually nonconvex or elongated and may combine touching beads. Review the mask before accepting this object.",
    "alignment_unverified": "Shared structures did not support a reliable channel shift. Review alignment; primary fluorescence metrics are unavailable until resolved.",
    "alignment_touches_image_edge": "An aligned object reaches the signal-image border; its sampling region may be truncated.",
    "background_insufficient": "Background support failed, or a bead surface-capture failure prevents using the corrected value. Review the detailed geometry and background evidence separately.",
    "halo_incomplete": "A stable background could not be established in enough halo sectors. Inspect the outward profiles and available sampling area.",
    "aggregate_contact": "An aggregate exclusion approaches the membrane. Membrane/interior signal was retained; inspect this object before accepting it.",
    "saturated_outside": "Clipped pixels occur in the exterior background used for correction or ratios.",
    "saturated_profile": "Raw clipped pixels contribute to radial cargo profiles.",
    "saturation_unavailable": "No usable detector ceiling or raw clipping evidence; fluorescence saturation was not assessed.",
    "reference_weak_or_incomplete_reference": "Structural reference was too weak or too many arcs were unusable. Regions fall back to the original mask and are diagnostic only.",
    "reference_large_reference_gap": "A missing structural-reference arc exceeded one quarter of the perimeter. Placement was not accepted.",
    "reference_invalid_refined_geometry": "The detected contour produced invalid geometry or intersected another object.",
    "reference_overlapping_refined_contours": "Two detected contours overlapped. Both placements were rejected and fall back to their original masks.",
    "reference_touches_image_edge": "The object is cut off by the image edge; a closed reference contour cannot be located.",
    "reference_insufficient_geometry": "Too few pixels or a fragmented mask prevented structural-reference placement.",
    "touches_image_edge": "The mask reaches the image border, so the vesicle is "
                          "truncated. Common and often harmless for a ratio.",
    "fragmented_mask": "The mask has more than one connected component.",
    "insufficient_lumen": "Too few pixels left in the lumen to measure.",
    "insufficient_membrane": "Too few pixels in the membrane band to measure.",
    "insufficient_outside": "Too few pixels in the background annulus.",
    "outside_obstructed": "Neighbouring objects block too much of the annulus, so "
                          "the local background is unreliable.",
    "membrane_obstructed": "Too little of the membrane band is unobstructed.",
    "profile_unreliable": "Too few radial profiles were usable (profile method).",
    "morphology_unavailable": "Circularity could not be computed at all.",
    "low_circularity": "Below the circularity cut - usually debris or a bad mask. "
                       "Note this cut is size-dependent and penalises small vesicles.",
    "high_aspect_ratio": "Too elongated to be a vesicle.",
    "saturated_signal": "Clipped pixels in the membrane band.",
    "low_lumen_snr": "The lumen is too close to background to trust an enrichment "
                     "ratio. These are also marked enrichment_censored.",
    "local_background_unavailable": "A usable local annulus background was not established. In corrected runs the background-dependent values are unavailable; older run modes may record a fallback.",
    "qc_pass=False": "An older CSV recorded only the pass/fail boolean, with no "
                     "flag names.",
}


def parse_qc_flags(row):
    """Quality-control flags recorded for one vesicle in Step 4.

    Kept at module level, free of Qt, so the classification Step 5 depends on
    can be tested on a machine without PyQt6 installed.
    """
    if not row:
        return []
    raw = str(row.get("qc_flags", "") or "").strip()
    if raw:
        return [flag.strip() for flag in raw.replace(",", ";").split(";") if flag.strip()]
    # Older CSVs wrote only the boolean.
    passed = str(row.get("qc_pass", "") or "").strip().casefold()
    if passed in {"false", "0", "no"}:
        return ["qc_pass=False"]
    return []


def enforced_qc_flags(row, tolerated, metric=""):
    """The flags on this row that are still being enforced.

    Matches ``compute_ratio_summary.qc_excluded``: a vesicle is a QC failure
    when it carries any flag that is not tolerated, so Step 5 and Step 6 keep
    or drop exactly the same vesicles.
    """
    if not row:
        return []  # A filtered/unmeasured mask label is unavailable, not a QC row.
    ignored = {str(flag) for flag in (tolerated or ())}
    from vesicle_metrics import metric_qc_flags
    flags = metric_qc_flags(row, metric)
    return [flag for flag in flags if flag not in ignored or flag in {'review_excluded','invalid_review_decision','review_recalculation_pending'}]


class ThresholdValidationTab(QWidget):
    """Interactive bridge from quantitative measurements to a chosen threshold."""

    step_completed = pyqtSignal(dict)
    NON_METRIC_COLUMNS = {
        "image_file", "mask_file", "signal_channel", "signal_source",
        "condition", "datapoint", "original_condition", "timepoint",
        "subcondition", "subsubcondition", "subsubsubcondition", "replicate",
        "image_number", "wavelength",
        "analysis_condition", "analysis_timepoint", "analysis_subcondition",
        "analysis_subsubcondition", "analysis_subsubsubcondition",
        "vesicle_id", "qc_flags", "qc_pass", "schema_version",
        "membrane_method", "morphology_backend", "parse_source",
        "software_version", "object_type", "membrane_fit_model", "membrane_fit_status",
        "reference_kind", "reference_status", "reference_valid_fraction", "reference_n_points",
        "reference_validation",
        "reference_shift_median_um", "reference_shift_min_um", "reference_shift_max_um",
        "reference_file", "reference_sha256", "geometry_mask_file", "geometry_metadata_file",
        "geometry_overlay_file", "measurement_enclosed_area_px",
        "membrane_fit_qc_pass", "membrane_fit_qc_flags", "membrane_fit_uncertainty_method",
        "correction_artifact", "alignment_status", "alignment_accepted", "alignment_dy_px", "alignment_dx_px",
        "alignment_residual_px", "alignment_landmarks", "aligned_centroid_x_px", "aligned_centroid_y_px",
        "background_correction_enabled", "background_angular_coverage", "background_adequate",
        "aggregate_excluded_fraction", "aggregate_contact", "halo_extent_um", "halo_unresolved_sectors",
        "halo_aware_background", "review_flags", "diagnostic_membrane_mean_unverified_alignment",
        "surface_inner_width_um", "surface_outer_width_um", "surface_background_gap_um",
        "surface_capture_status", "surface_ring_coverage", "surface_ring_offset_um",
        "review_decisions",
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.channel_dirs = []
        self.rows_by_key = {}
        # Flag name -> enforced. Unticked flags are tolerated, exactly as
        # Step 6's --allow-qc-flags does, so the two stages agree.
        self.qc_flag_state = {}
        self.qc_flag_totals = {}
        self._loading_qc_flags = False
        self.current_mask = None
        self.current_signal = None
        self.current_mask_path = None
        self.review_settings = None
        self.review_geometry = None
        self.geometry_note = "Load measurements to review compartment geometry."
        self.projection_note = ""
        self.init_ui()

    def init_ui(self):
        from vesicle_review_queue_gui import ReviewQueuePanel, collapsible
        main_layout = QHBoxLayout()
        left_panel = QWidget()
        left_layout = QVBoxLayout()
        open_results=QPushButton('Open Results…')
        open_results.clicked.connect(self.open_review_results)
        left_layout.addWidget(open_results)

        dirs_group = QGroupBox("Measurement Inputs")
        dirs_layout = QVBoxLayout()
        for label, attr, title in (
            ("Measurement CSVs:", "csv_dir_edit", "Select Measurement CSV Directory"),
            ("Masks:", "mask_dir_edit", "Select Mask Directory"),
            ("Signal root:", "signal_dir_edit", "Select Signal Root or Single-channel Folder"),
        ):
            row = QHBoxLayout()
            edit = QLineEdit()
            setattr(self, attr, edit)
            button = QPushButton("Browse...")
            button.clicked.connect(
                lambda checked=False, target=edit, dialog_title=title: self.browse_dir(
                    target, dialog_title
                )
            )
            row.addWidget(QLabel(label))
            row.addWidget(edit)
            row.addWidget(button)
            dirs_layout.addLayout(row)
        load_button = QPushButton("Load Validation Data")
        load_button.clicked.connect(self.load_validation_data)
        dirs_layout.addWidget(load_button)
        dirs_group.setLayout(dirs_layout)
        self.review_paths_panel=collapsible('Folder paths / load inputs',dirs_group)
        left_layout.addWidget(self.review_paths_panel)

        self.file_list = QListWidget()
        self.file_list.currentItemChanged.connect(self.load_current_image)
        left_layout.addWidget(collapsible('Browse all images',self.file_list))

        controls_group = QGroupBox("Image Review and Visual Threshold")
        controls_layout = QVBoxLayout()

        channel_row = QHBoxLayout()
        channel_row.addWidget(QLabel("Signal channel:"))
        self.channel_combo = QComboBox()
        self.channel_combo.currentIndexChanged.connect(self.load_current_image)
        channel_row.addWidget(self.channel_combo)
        controls_layout.addLayout(channel_row)

        self.review_mode_combo = QComboBox()
        self.review_mode_combo.addItem("Measurement regions", "geometry")
        self.review_mode_combo.addItem("Threshold classification", "threshold")
        self.review_mode_combo.currentIndexChanged.connect(self.update_display)
        controls_layout.addWidget(self.review_mode_combo)

        self.show_signal = QCheckBox("Show signal image")
        self.show_signal.setChecked(True)
        self.show_signal.toggled.connect(self.update_display)
        controls_layout.addWidget(self.show_signal)
        self.show_outlines = QCheckBox("Show original mask outlines")
        self.show_outlines.setChecked(True)
        self.show_outlines.toggled.connect(self.update_display)
        controls_layout.addWidget(self.show_outlines)

        self.geometry_controls = QGroupBox("Saved Measurement Geometry")
        geometry_layout = QVBoxLayout()
        self.geometry_elements = {}
        for key, caption in (
            ("contour", "Measurement contour (yellow)"),
            ("membrane", "Membrane band (orange)"),
            ("surface_guard", "Bead background protection (gold)"),
            ("lumen", "Guarded interior / lumen (cyan)"),
            ("outside", "Exterior annulus (violet)"),
            ("aggregate", "Aggregate exclusions (red)"),
            ("halo", "Halo exclusions (blue)"),
            ("original", "Original structural boundary (grey)"),
        ):
            check = QCheckBox(caption)
            check.setChecked(key != 'surface_guard')
            check.toggled.connect(self.update_display)
            self.geometry_elements[key] = check
            geometry_layout.addWidget(check)
        self.geometry_object_combo = QComboBox()
        self.geometry_object_combo.addItem("All measured objects", None)
        self.geometry_object_combo.currentIndexChanged.connect(self.update_display)
        geometry_layout.addWidget(self.geometry_object_combo)
        opacity_row = QHBoxLayout()
        opacity_row.addWidget(QLabel("Region opacity:"))
        self.geometry_opacity = QDoubleSpinBox()
        self.geometry_opacity.setRange(.05, 1.0)
        self.geometry_opacity.setSingleStep(.05)
        self.geometry_opacity.setValue(.28)
        self.geometry_opacity.valueChanged.connect(self.update_display)
        opacity_row.addWidget(self.geometry_opacity)
        geometry_layout.addLayout(opacity_row)
        self.geometry_controls.setLayout(geometry_layout)
        controls_layout.addWidget(self.geometry_controls)
        self.correction_review_button = QPushButton("Review alignment / edit background exclusions…")
        self.correction_review_button.clicked.connect(self.review_corrections)
        controls_layout.addWidget(self.correction_review_button)

        metric_row = QHBoxLayout()
        metric_row.addWidget(QLabel("Metric:"))
        self.metric_combo = QComboBox()
        self.metric_combo.currentIndexChanged.connect(self.update_display)
        metric_row.addWidget(self.metric_combo)
        controls_layout.addLayout(metric_row)

        direction_row = QHBoxLayout()
        direction_row.addWidget(QLabel("Pass when value is:"))
        self.direction_combo = QComboBox()
        self.direction_combo.addItem("Above threshold", "above")
        self.direction_combo.addItem("Below threshold", "below")
        self.direction_combo.currentIndexChanged.connect(self.update_display)
        direction_row.addWidget(self.direction_combo)
        controls_layout.addLayout(direction_row)

        threshold_row = QHBoxLayout()
        threshold_row.addWidget(QLabel("Current threshold:"))
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(-1.0e12, 1.0e12)
        self.threshold_spin.setDecimals(5)
        self.threshold_spin.setSingleStep(0.05)
        self.threshold_spin.setValue(1.4)
        self.threshold_spin.valueChanged.connect(self.update_display)
        threshold_row.addWidget(self.threshold_spin)
        controls_layout.addLayout(threshold_row)

        self.mark_qc_failures = QCheckBox("Mark vesicles that failed quality control")
        self.mark_qc_failures.setChecked(True)
        self.mark_qc_failures.setToolTip(
            "Step 6 discards these by default. Marking them here shows the threshold "
            "against the population Step 6 will actually score."
        )
        self.mark_qc_failures.toggled.connect(self.update_display)
        controls_layout.addWidget(self.mark_qc_failures)

        self.use_threshold_button = QPushButton("Use Current Threshold")
        self.use_threshold_button.clicked.connect(self.use_current_threshold)
        controls_layout.addWidget(self.use_threshold_button)
        controls_layout.addWidget(QLabel("Threshold(s) for Step 6 (comma-separated):"))
        self.thresholds_edit = QLineEdit("1.4")
        controls_layout.addWidget(self.thresholds_edit)

        self.outline_legend = QLabel(
            "Outline legend:   GREEN = pass   RED = fail   "
            "BLUE = failed QC (Step 6 discards it)   YELLOW = no usable value"
        )
        self.outline_legend.setWordWrap(True)
        self.outline_legend.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        controls_layout.addWidget(self.outline_legend)

        qc_caption = QLabel("Quality-control flags (count in this image):")
        controls_layout.addWidget(qc_caption)
        qc_hint = QLabel(
            "Ticked flags are enforced. Untick one to tolerate it, and vesicles "
            "carrying only tolerated flags go back to being scored green or red. "
            "The list carries forward to Step 6."
        )
        qc_hint.setWordWrap(True)
        qc_hint.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        controls_layout.addWidget(qc_hint)

        self.qc_flag_list = QListWidget()
        self.qc_flag_list.setMinimumHeight(150)
        self.qc_flag_list.setToolTip(
            "Counts are for the image on screen. The flags themselves come from "
            "the whole dataset, so the list does not change as you page through."
        )
        self.qc_flag_list.itemChanged.connect(self._qc_selection_changed)
        controls_layout.addWidget(self.qc_flag_list)

        qc_buttons = QHBoxLayout()
        enforce_all = QPushButton("Enforce All")
        enforce_all.clicked.connect(lambda: self._set_all_qc_flags(True))
        tolerate_all = QPushButton("Tolerate All")
        tolerate_all.clicked.connect(lambda: self._set_all_qc_flags(False))
        qc_buttons.addWidget(enforce_all)
        qc_buttons.addWidget(tolerate_all)
        controls_layout.addLayout(qc_buttons)

        self.complete_button = QPushButton("Set Thresholds & Continue to Analysis →")
        self.complete_button.clicked.connect(self.complete_validation)
        self.complete_button.setStyleSheet(
            "QPushButton { background-color: #2196F3; color: white; font-weight: bold; }"
        )
        controls_layout.addWidget(self.complete_button)
        controls_group.setLayout(controls_layout)
        left_layout.addWidget(collapsible('Display, thresholds and dataset-wide QC options',controls_group))
        self.review_queue=ReviewQueuePanel(self)
        left_layout.insertWidget(1,self.review_queue)
        self.metric_combo.currentIndexChanged.connect(self.review_queue.refresh)
        left_panel.setLayout(left_layout)
        left_panel.setMaximumWidth(410)
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setWidget(left_panel)
        left_scroll.setMinimumWidth(340)
        left_scroll.setMaximumWidth(440)

        right_panel = QWidget()
        right_layout = QVBoxLayout()
        self.display_label = QLabel("Complete Step 4, or select the inputs and load validation data.")
        self.display_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.display_label.setMinimumSize(600, 600)
        self.display_label.setStyleSheet("QLabel { background-color: #202020; color: white; }")
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setWidget(self.display_label)
        right_layout.addWidget(self.scroll_area)
        self.status_label = QLabel("Ready")
        self.status_label.setWordWrap(True)
        right_layout.addWidget(self.status_label)
        self.geometry_status = QLabel(self.geometry_note)
        self.geometry_status.setWordWrap(True)
        self.geometry_status.setStyleSheet("QLabel { color: #666; }")
        right_layout.addWidget(self.geometry_status)
        right_panel.setLayout(right_layout)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left_scroll)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(1, 3)
        main_layout.addWidget(splitter)
        from PyQt6.QtWidgets import QStackedWidget
        from vesicle_image_review_gui import ImageReview
        self.review_pages=QStackedWidget()
        self.image_review=ImageReview(self);self.review_pages.addWidget(self.image_review)
        advanced=QWidget();advanced_box=QVBoxLayout(advanced)
        back=QPushButton('← Return to image review')
        back.clicked.connect(self.return_image_review);advanced_box.addWidget(back);advanced_box.addLayout(main_layout)
        self.review_pages.addWidget(advanced)
        layout=QVBoxLayout(self);layout.setContentsMargins(0,0,0,0);layout.addWidget(self.review_pages)

    def return_image_review(self):
        self.review_pages.setCurrentIndex(0)
        if self.review_queue.session:self.image_review.bind(self.review_queue.rows)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if self.current_mask is not None:
            from PyQt6.QtCore import QTimer
            QTimer.singleShot(0,self.update_display)

    def showEvent(self,event):
        super().showEvent(event)
        if self.current_mask is not None:
            from PyQt6.QtCore import QTimer
            QTimer.singleShot(0,self.update_display)

    def set_input_from_previous(self, data):
        if data.get("csv_output"):
            self.csv_dir_edit.setText(data["csv_output"])
        if data.get("mask_dir"):
            self.mask_dir_edit.setText(data["mask_dir"])
        if data.get("signal_dir"):
            self.signal_dir_edit.setText(data["signal_dir"])
        if all((self.csv_dir_edit.text(), self.mask_dir_edit.text(), self.signal_dir_edit.text())):
            self.load_validation_data(show_errors=False)
            if data.get("preferred_metric"):
                index = self.metric_combo.findData(data["preferred_metric"])
                if index >= 0:
                    self.metric_combo.setCurrentIndex(index)

    def browse_dir(self, target, title):
        directory = QFileDialog.getExistingDirectory(self, title)
        if directory:
            target.setText(directory)

    def open_review_results(self):
        directory=QFileDialog.getExistingDirectory(self,'Open completed Results folder')
        if not directory:return
        self.csv_dir_edit.setText(directory)
        root=Path(directory)
        try:
            data=json.loads((root/'measurement_provenance.json').read_text(encoding='utf-8'))
        except (OSError,ValueError):data={}
        settings=data.get('settings',{})
        for attr,key,folder in [('mask_dir_edit','mask_dir','Masks'),('signal_dir_edit','signal_dir','Signal')]:
            candidates=[data.get(key),settings.get(key),root.parent/folder,root.parent.parent/folder]
            found=next((str(p) for p in candidates if p and Path(p).is_dir()),'')
            edit=getattr(self,attr)
            edit.setText(found)
        if Path(self.mask_dir_edit.text()).is_dir() and Path(self.signal_dir_edit.text()).is_dir() and self.mask_dir_edit.text() and self.signal_dir_edit.text():
            self.load_validation_data()
        else:
            self.review_pages.setCurrentIndex(1)
            self.review_paths_panel.findChild(QPushButton).setChecked(True)
            QMessageBox.information(self,'Locate input images once','Select the matching Masks and Signal folders, then Load Validation Data. Keep the complete Results folder and matching Segmentation images.')

    def load_validation_data(self, show_errors=True):
        self.image_review.clear()
        csv_dir = Path(self.csv_dir_edit.text().strip())
        mask_dir = Path(self.mask_dir_edit.text().strip())
        signal_dir = Path(self.signal_dir_edit.text().strip())
        if not csv_dir.is_dir() or not mask_dir.is_dir() or not signal_dir.is_dir():
            if show_errors:
                QMessageBox.warning(self, "Invalid Inputs", "Select valid CSV, mask, and signal directories.")
            return
        try:
            self.channel_dirs = discover_signal_channels(signal_dir)
            rows, fieldnames = summary_backend.read_measurement_rows(csv_dir)
            if not rows:
                raise ValueError("No measurement rows were found in the selected CSV folder.")
            self.review_queue.session=None

            self.current_mask = self.current_signal = None
            self.current_mask_path = None
            self.review_geometry = None
            try:
                self.review_settings = review_settings(csv_dir)
                self.geometry_note = ""
            except (ValueError, OSError) as exc:
                self.review_settings = None
                self.geometry_note = f"Measurement regions unavailable: {exc}"

            measured_channels = {
                str(row.get("signal_channel") or "").casefold()
                for row in rows if str(row.get("signal_channel") or "").strip()
            }
            if measured_channels:
                self.channel_dirs = [
                    pair for pair in self.channel_dirs
                    if pair[0].casefold() in measured_channels
                ]
                if not self.channel_dirs:
                    raise ValueError(
                        "Measurement CSV channels do not match the selected signal root."
                    )

            self.rows_by_key = {}
            for row in rows:
                try:
                    vesicle_id = int(float(row.get("vesicle_id", "")))
                except (TypeError, ValueError):
                    continue
                key = (
                    Path(str(row.get("mask_file") or "").replace("\\", "/")).name.casefold(),
                    str(row.get("signal_channel") or "").casefold(),
                    vesicle_id,
                )
                self.rows_by_key[key] = row

            self._populate_qc_flags(rows)

            metrics = []
            seen = set()
            for name in fieldnames:
                if name in seen or name in self.NON_METRIC_COLUMNS or name.endswith(("_qc_flags", "_qc_eligible")) or name in {"saturation_assessed", "camera_offset_validation", "measurement_mode"}:
                    continue
                seen.add(name)
                if any(self._finite_float(row.get(name)) is not None for row in rows):
                    metrics.append(name)
            preferred = [
                "surface_background_corrected_mean", "surface_integral_per_length", "surface_mean_intensity",
                "ratio", "membrane_enrichment_ratio", "lumen_to_outside_ratio",
                "membrane_to_outside_ratio", "lumen_to_membrane_ratio",
                "lumen_mean_intensity", "membrane_mean_intensity", "outside_mean_intensity",
            ]
            metrics.sort(key=lambda name: (preferred.index(name) if name in preferred else 999, name))
            self.metric_combo.blockSignals(True)
            self.metric_combo.clear()
            for metric in metrics:
                self.metric_combo.addItem(metric, metric)
            self.metric_combo.blockSignals(False)

            self.channel_combo.blockSignals(True)
            self.channel_combo.clear()
            for channel, directory in self.channel_dirs:
                self.channel_combo.addItem(channel or "Signal", channel)
            self.channel_combo.blockSignals(False)

            masks = sorted(
                path for path in mask_dir.iterdir()
                if path.is_file() and path.suffix.lower() in {".tif", ".tiff", ".npy"}
            )
            self.file_list.blockSignals(True)
            self.file_list.clear()
            for mask_path in masks:
                item = QListWidgetItem(mask_path.name)
                item.setData(Qt.ItemDataRole.UserRole, str(mask_path))
                self.file_list.addItem(item)
            self.file_list.blockSignals(False)
            if not masks:
                raise ValueError("No editable label masks were found in the mask folder.")
            self.file_list.setCurrentRow(0)
            self.load_current_image()
            self.review_queue.bind(rows)
            self.image_review.bind(rows)
        except Exception as exc:
            self.current_mask = self.current_signal = None
            self.review_geometry = None
            self.display_label.setText(f"Could not load validation data: {exc}")
            self.image_review.clear();self.image_review.message.setText(f'Could not load review data: {exc}')
            if show_errors:
                QMessageBox.critical(self, "Validation Load Failed", str(exc))
            else:
                self.status_label.setText(f"Could not auto-load validation data: {exc}")

    @staticmethod
    def _finite_float(value):
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if np.isfinite(number) else None

    @staticmethod
    def _load_display_plane(signal_path, settings=None):
        """Return ``(plane, note)`` for the threshold viewer.

        Measurement refuses to guess how to flatten a Z/T stack or a colour
        image, because a silent mean projection defocuses the membrane ring and
        changes every number derived from it. This viewer only has to show the
        operator a picture, so it falls back to a maximum projection and says so
        in the status bar rather than refusing to display anything.
        """
        array = read_array(signal_path)
        if settings is not None:
            plane = load_signal_plane(array, plane=settings.get("signal_plane"),
                channel=settings.get("signal_channel_index"),
                projection=settings.get("signal_projection") or "none", source=str(signal_path))
            return plane, "Displaying the signal plane/projection recorded by Step 4."
        try:
            return load_signal_plane(array, source=str(signal_path)), ""
        except ValueError:
            plane = load_signal_plane(array, projection="max", source=str(signal_path))
            return plane, (
                f"Displaying a maximum projection of {signal_path.name}; measurement "
                "requires an explicit plane or channel in Step 4."
            )

    def load_current_image(self, *args):
        item = self.file_list.currentItem()
        channel_index = self.channel_combo.currentIndex()
        if item is None or channel_index < 0 or channel_index >= len(self.channel_dirs):
            return
        self.review_geometry = None
        try:
            self.current_mask_path = Path(item.data(Qt.ItemDataRole.UserRole))
            channel, signal_directory = self.channel_dirs[channel_index]
            try:
                signal_path = find_signal_for_mask(self.current_mask_path.name, signal_directory)
            except SignalMatchError as exc:
                raise ValueError(
                    f"No {channel or 'signal'} image matches {self.current_mask_path.name}: {exc}"
                ) from exc
            self.current_mask = np.squeeze(load_mask(self.current_mask_path)).astype(int)
            self.current_signal_path = signal_path
            self.current_signal, self.projection_note = self._load_display_plane(
                signal_path, self.review_settings)
            if self.current_signal.shape != self.current_mask.shape:
                raise ValueError(
                    f"Signal and mask shapes differ: {self.current_signal.shape} vs {self.current_mask.shape}"
                )
            self.geometry_object_combo.blockSignals(True)
            self.geometry_object_combo.clear()
            self.geometry_object_combo.addItem("All measured objects", None)
            for label_id in np.unique(self.current_mask[self.current_mask > 0]):
                row = self._row_for_label(label_id)
                suffix = "" if row else " — no measurement row"
                self.geometry_object_combo.addItem(f"Object {label_id}{suffix}", int(label_id))
            self.geometry_object_combo.blockSignals(False)
            if self.review_settings is not None:
                try:
                    image_rows = {int(i): self._row_for_label(i) for i in np.unique(self.current_mask)
                                  if i > 0 and self._row_for_label(i) is not None}
                    self.review_geometry = ReviewGeometry(
                        Path(self.csv_dir_edit.text().strip()), self.current_mask_path,
                        self.current_mask, self.current_signal, image_rows, self.review_settings)
                    self.geometry_note = self.review_geometry.note
                    if self.review_geometry.correction_data is not None:
                        self.current_mask = self.review_geometry.labels
                except (ValueError, OSError, TypeError, KeyError) as exc:
                    self.geometry_note = f"Measurement regions unavailable: {exc}"
            self.geometry_elements["lumen"].setText(
                "Guarded bead core (cyan; not a lumen)" if (self.review_settings or {}).get('object_type') == 'bead' else
                "Guarded core (cyan; silica, not lumen)" if
                (self.review_settings or {}).get("object_type") == "super" else
                "Guarded interior / lumen (cyan)")
            self.geometry_elements['membrane'].setText('Bead surface band (orange)' if
                (self.review_settings or {}).get('object_type') == 'bead' else 'Membrane band (orange)')
            self.update_display()
        except Exception as exc:
            self.current_mask = None
            self.current_signal = None
            self.review_geometry = None
            self.display_label.setText(str(exc))
            self.status_label.setText(f"Could not load image: {exc}")

    def review_corrections(self):
        if self.review_geometry is None or self.review_geometry.correction_data is None:
            QMessageBox.information(self,"No saved corrections", "Run Step 4 with channel alignment or background correction enabled first.")
            return
        from vesicle_correction_gui import CorrectionReviewDialog
        session=self.review_queue.session
        draft=session.prepare_overrides() if session else None
        dialog = CorrectionReviewDialog(self.csv_dir_edit.text().strip(),self.mask_dir_edit.text().strip(),
                self.signal_dir_edit.text().strip(),self.current_mask_path,self.current_signal_path,
                self.review_geometry,self,draft_dir=draft,initial_object=self.geometry_object_combo.currentData() or 'field')
        if dialog.exec() and dialog.result_directory:
            self.csv_dir_edit.setText(dialog.result_directory)
            self.load_validation_data()
        elif dialog.queued_artifact and session:
            session.mark_pending(dialog.queued_artifact)
            self.review_queue.refresh()

    FLAG_ROLE = Qt.ItemDataRole.UserRole

    def _populate_qc_flags(self, rows):
        """List every flag present anywhere in the loaded measurements.

        Built from the whole dataset rather than the current image so the list
        and its tick states stay put while paging through images.
        """
        totals = {}
        for row in rows:
            for flag in self._qc_flags(row):
                totals[flag] = totals.get(flag, 0) + 1
        # Most common first, so the flags that actually cost you data lead.
        ordered = sorted(totals, key=lambda flag: (-totals[flag], flag))
        self.qc_flag_totals = dict(totals)
        for flag in ordered:
            self.qc_flag_state.setdefault(flag, True)

        self._loading_qc_flags = True
        try:
            self.qc_flag_list.clear()
            for flag in ordered:
                item = QListWidgetItem(f"{flag}  -  0 here, {totals[flag]} in all images")
                item.setData(self.FLAG_ROLE, flag)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(
                    Qt.CheckState.Checked if self.qc_flag_state[flag]
                    else Qt.CheckState.Unchecked
                )
                item.setToolTip(QC_FLAG_HELP.get(flag, flag))
                self.qc_flag_list.addItem(item)
            if not ordered:
                placeholder = QListWidgetItem("No quality-control flags in this dataset")
                placeholder.setFlags(Qt.ItemFlag.NoItemFlags)
                self.qc_flag_list.addItem(placeholder)
        finally:
            self._loading_qc_flags = False

    def _qc_selection_changed(self, item):
        if self._loading_qc_flags:
            return
        flag = item.data(self.FLAG_ROLE)
        if flag is None:
            return
        self.qc_flag_state[flag] = item.checkState() == Qt.CheckState.Checked
        self.update_display()

    def _set_all_qc_flags(self, enforced):
        self._loading_qc_flags = True
        try:
            for index in range(self.qc_flag_list.count()):
                item = self.qc_flag_list.item(index)
                flag = item.data(self.FLAG_ROLE)
                if flag is None:
                    continue
                self.qc_flag_state[flag] = bool(enforced)
                item.setCheckState(
                    Qt.CheckState.Checked if enforced else Qt.CheckState.Unchecked
                )
        finally:
            self._loading_qc_flags = False
        self.update_display()

    def tolerated_qc_flags(self):
        """Flags the user has unticked, in the shape Step 6's option expects."""
        return sorted(flag for flag, enforced in self.qc_flag_state.items()
                      if not enforced)

    def _enforced_flags(self, row):
        """The flags on this row that are still being enforced."""
        return enforced_qc_flags(row, self.tolerated_qc_flags(),
                                 str(self.metric_combo.currentData() or ""))

    @staticmethod
    def _qc_flags(row):
        """Flags recorded for this vesicle in Step 4, newest schema or legacy."""
        flags = parse_qc_flags(row)
        if row and row.get("membrane_fit_status") not in (None, "", "not_requested"):
            flags += str(row.get("membrane_fit_qc_flags", "") or "").split(";")
        return list(dict.fromkeys(flag for flag in flags if flag))

    def _row_for_label(self, label_id):
        if self.current_mask_path is None:
            return None
        channel = str(self.channel_combo.currentData() or "").casefold()
        name = self.current_mask_path.name.casefold()
        row = (
            self.rows_by_key.get((name, channel, int(label_id)))
            or self.rows_by_key.get((name, "", int(label_id)))
        )
        session=getattr(getattr(self,'review_queue',None),'session',None)
        return session.effective(row) if row and session else row

    def update_display(self, *args):
        if self.current_mask is None or self.current_signal is None:
            return
        geometry_mode = self.review_mode_combo.currentData() == "geometry"
        queue=getattr(self,'review_queue',None)
        raw=bool(queue and queue.raw.isChecked())
        self.geometry_controls.setEnabled(geometry_mode)
        self.outline_legend.setText(
            "WHITE = original mask; YELLOW = measurement contour (or mask fallback). "
            "Filled regions exclude guard gaps, invalid pixels and neighbouring objects."
            if geometry_mode else
            "Outline legend: GREEN = pass; RED = fail; BLUE = failed QC; YELLOW = no usable value.")
        if self.show_signal.isChecked() or raw:
            image = np.asarray(self.current_signal, dtype=float)
            finite = np.isfinite(image)
            values = image[finite]
            low, high = np.percentile(values, [1, 99]) if values.size else (0., 1.)
            gray = np.zeros(image.shape, dtype=np.uint8)
            gray[finite] = (np.clip((image[finite] - low) / max(high - low, 1e-12), 0, 1) * 255).astype(np.uint8)
            rgb = np.stack([gray, gray, gray], axis=-1)
        else:
            rgb = np.zeros(self.current_mask.shape + (3,), dtype=np.uint8)

        selected = self.geometry_object_combo.currentData() if geometry_mode else None
        enabled = {key for key, check in self.geometry_elements.items() if check.isChecked()}
        layers = None
        if geometry_mode and self.review_geometry is not None and not raw:
            try:
                layers = self.review_geometry.layers(selected)
                rgb = overlay_regions(rgb, layers, enabled - {"contour"}, self.geometry_opacity.value())
            except (ValueError, TypeError, KeyError) as exc:
                self.geometry_note = f"Measurement regions unavailable: {exc}"
                self.review_geometry = None

        passed = failed = unavailable = qc_failed = missing_rows = 0
        flag_tally = {}
        metric = str(self.metric_combo.currentData() or self.metric_combo.currentText())
        direction = str(self.direction_combo.currentData() or "above")
        threshold = self.threshold_spin.value()
        mark_qc = self.mark_qc_failures.isChecked()
        tolerated = self.tolerated_qc_flags()
        # Counts are independent of visibility controls and the selected overlay object.
        for label_id in np.unique(self.current_mask):
            if label_id <= 0:
                continue
            row = self._row_for_label(label_id)
            missing_rows += int(row is None)
            value = self._finite_float(row.get(metric)) if row else None
            for flag in self._qc_flags(row):
                flag_tally[flag] = flag_tally.get(flag, 0) + 1
            flags = enforced_qc_flags(row, tolerated, metric)
            if flags:
                color = (60, 120, 255) if mark_qc else (255, 215, 0)
                qc_failed += 1
            elif value is None:
                color = (255, 215, 0)
                unavailable += 1
            else:
                is_pass = value > threshold if direction == "above" else value < threshold
                color = (0, 255, 0) if is_pass else (255, 0, 0)
                passed += int(is_pass)
                failed += int(not is_pass)
            if self.show_outlines.isChecked() and not raw and (not geometry_mode or selected is None or selected == label_id):
                rgb[boundary(self.current_mask == label_id)] = (235, 235, 235) if geometry_mode else color
        if layers is not None and "contour" in enabled:
            rgb = overlay_regions(rgb, layers, {"contour"})
        self._last_display_rgb = rgb
        if queue and queue.focus.isChecked() and selected is not None:
            yy,xx=np.where(self.current_mask==selected)
            if len(yy):
                pad=30
                rgb=rgb[max(0,yy.min()-pad):min(rgb.shape[0],yy.max()+pad+1),
                        max(0,xx.min()-pad):min(rgb.shape[1],xx.max()+pad+1)]
        rgb = np.ascontiguousarray(rgb)
        height, width = rgb.shape[:2]
        qimage = QImage(rgb.data.tobytes(), width, height, width * 3, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimage)
        target = self.scroll_area.viewport().size()
        if target.width() > 20 and target.height() > 20:
            pixmap = pixmap.scaled(target, Qt.AspectRatioMode.KeepAspectRatio,
                                  Qt.TransformationMode.SmoothTransformation)
        self.display_label.setPixmap(pixmap)
        operator = ">" if direction == "above" else "<"
        summary = (f"{metric} {operator} {threshold:g}: {passed} pass, {failed} fail, "
                   f"{qc_failed} failed QC, {unavailable} unavailable")
        scored = passed + failed
        if scored:
            summary += f"  ({100.0 * passed / scored:.0f}% of the {scored} Step 6 will score)"
        if geometry_mode:
            summary=f"This image: {scored} usable values, {qc_failed} with enforced QC flags, {unavailable} unavailable."
            if queue and queue.session and queue.session.dirty:summary+=' Draft decisions are included; publish before plotting.'
        if missing_rows:
            summary += f". {missing_rows} mask label(s) have no measurement row; check size/plan filters or CSV matching."
        self.status_label.setText(summary)
        details = [self.geometry_note, self.projection_note]
        if selected is not None:
            row = self._row_for_label(selected)
            if row:
                details.append(f"Object {selected}: reference={row.get('reference_status') or 'not recorded'}; "
                               f"background={row.get('local_background_source') or 'not recorded'}.")
            else:
                details.append(f"Object {selected}: not measured; no compartment overlay.")
        self.geometry_status.setText(" ".join(detail for detail in details if detail))
        self._update_qc_counts(flag_tally)

    def _update_qc_counts(self, flag_tally):
        """Refresh the per-image counts without disturbing the tick states."""
        self._loading_qc_flags = True
        try:
            for index in range(self.qc_flag_list.count()):
                item = self.qc_flag_list.item(index)
                flag = item.data(self.FLAG_ROLE)
                if flag is None:
                    continue
                here = flag_tally.get(flag, 0)
                total = self.qc_flag_totals.get(flag, 0)
                item.setText(f"{flag}  -  {here} here, {total} in all images")
                # A flag absent from this image is dimmed so the ones actually
                # costing you data on screen stand out.
                item.setForeground(QColor("#0b0b0b" if here else "#9a9a96"))
        finally:
            self._loading_qc_flags = False

    def use_current_threshold(self):
        self.thresholds_edit.setText(f"{self.threshold_spin.value():g}")

    def complete_validation(self):
        if self.review_queue.session and self.review_queue.session.dirty:
            QMessageBox.information(self,'Publish reviews first','Publish the reviewed run before continuing so Step 6 uses the same decisions and completed corrections.')
            return
        try:
            thresholds = [
                float(value.strip()) for value in self.thresholds_edit.text().split(",")
                if value.strip()
            ]
            if not thresholds or not all(np.isfinite(thresholds)):
                raise ValueError
        except ValueError:
            QMessageBox.warning(self, "Invalid Thresholds", "Enter one or more finite numbers.")
            return
        metric = str(self.metric_combo.currentData() or self.metric_combo.currentText())
        data = {
            "csv_output": self.csv_dir_edit.text().strip(),
            "metric": metric,
            "threshold_direction": str(self.direction_combo.currentData() or "above"),
            "thresholds": thresholds,
            "signal_channel": str(self.channel_combo.currentData() or ""),
            "allow_qc_flags": self.tolerated_qc_flags(),
        }
        self.step_completed.emit(data)
        parent = self.parent()
        while parent and not isinstance(parent, QTabWidget):
            parent = parent.parent()
        if parent:
            parent.setCurrentIndex(5)


def fit_zoom_factor(width_in, height_in, viewport_w_px, viewport_h_px,
                    base_dpi=100.0, margin_px=18, limits=(0.05, 4.0)):
    """Zoom that makes a figure of the given size fit a viewport.

    Pure arithmetic, kept out of the widget so it can be tested without Qt.
    Returns the smaller of the width and height ratios, so the whole figure
    fits and its aspect ratio is preserved.
    """
    if width_in <= 0 or height_in <= 0 or base_dpi <= 0:
        return 1.0
    available_w = max(1, viewport_w_px - margin_px) / base_dpi
    available_h = max(1, viewport_h_px - margin_px) / base_dpi
    low, high = limits
    return max(low, min(available_w / width_in, available_h / height_in, high))


def natural_sorted_values(values):
    """Sort values numerically-aware, so 5min precedes 10min."""
    return sorted(values, key=natural_key)


class AnalysisSummaryTab(QWidget):
    """Tab for computing ratio summaries and generating plots"""

    step_completed = pyqtSignal(dict)  # Signal to notify completion with output data

    def __init__(self, parent=None):
        super().__init__(parent)
        # Figure hierarchy state. Labels and colours are keyed on the ORIGINAL
        # hierarchy values so a Step 4 relabel never silently drops them.
        self.hierarchy_branches = {}
        self.level_settings = {}
        # Colour per row-1 value, keyed on the ORIGINAL hierarchy value so a
        # Step 4 relabel never silently drops it.
        self.legend_colours = {}
        self.figure_level_names = dict(DEFAULT_LEVEL_NAMES)
        self._loading_lists = False
        self.preview_ready = False
        # Measurement rows are cached so live preview never re-reads the disk;
        # Reload Data is the only thing that invalidates them.
        self._cached_rows = None
        self._cached_fields = None
        self._cached_dir = ""
        self.comparison_pairs = []
        self.experiment_style_overrides = {}
        self.saved_experiment_order = []
        self.bar_colours = {}
        self.bar_colour_level = "condition"
        self.bar_normalization = dict(enabled=False, level="condition", reference="")
        # None means "fit to the panel"; a number is an explicit zoom factor.
        self._zoom = None
        self._preview_error = ""
        self._fit_timer = QTimer(self)
        self._fit_timer.setSingleShot(True)
        self._fit_timer.timeout.connect(self._apply_preview_zoom)
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(self.update_preview)
        self.init_ui()
        self._new_project_config = self.build_plot_config()

    def set_input_from_previous(self, data):
        """Set input directory from previous step"""
        if 'csv_output' in data:
            self.csv_dir_edit.setText(data['csv_output'])
            self.refresh_signal_channels(data.get("signal_channel", ""))
            self.reload_hierarchy_data()
        if data.get("metric"):
            metric = str(data["metric"])
            matches = self.metric_combo.findText(metric, Qt.MatchFlag.MatchStartsWith)
            if matches < 0:
                self.metric_combo.addItem(metric)
                matches = self.metric_combo.count() - 1
            self.metric_combo.setCurrentIndex(matches)
            self.refresh_metric_availability()
        if data.get("threshold_direction"):
            self.threshold_direction.setCurrentText(
                "Below threshold" if data["threshold_direction"] == "below" else "Above threshold"
            )
        if data.get("thresholds"):
            self.threshold_edit.setText(", ".join(f"{value:g}" for value in data["thresholds"]))
        if "allow_qc_flags" in data:
            # Whatever was tolerated while choosing the threshold in Step 5 must
            # be tolerated here too, or the two stages score different vesicles.
            self.allow_qc_flags.setText(" ".join(data["allow_qc_flags"]))
            self.schedule_preview()

    def init_ui(self):
        main_layout = QHBoxLayout()

        # Left panel - controls
        left_panel = QWidget()
        left_layout = QVBoxLayout()

        # Directories
        dirs_group = QGroupBox("Directories")
        dirs_layout = QVBoxLayout()

        csv_row = QHBoxLayout()
        self.csv_dir_edit = QLineEdit()
        csv_browse = QPushButton("Browse...")
        csv_browse.clicked.connect(self.browse_csv_dir)
        csv_row.addWidget(QLabel("CSV Directory:"))
        csv_row.addWidget(self.csv_dir_edit)
        csv_row.addWidget(csv_browse)
        dirs_layout.addLayout(csv_row)

        project_row = QHBoxLayout()
        self.combine_button = QPushButton("Combine reviewed runs…")
        self.combine_button.clicked.connect(self.combine_reviewed_runs)
        open_button = QPushButton("Open combined project…")
        open_button.clicked.connect(self.browse_combined_project)
        project_row.addWidget(self.combine_button)
        project_row.addWidget(open_button)
        import_button = QPushButton("Import replicate data…")
        import_button.setToolTip("Mean bars from Excel/CSV: one measurement per independent replicate and condition.")
        import_button.clicked.connect(self.import_replicate_data)
        project_row.addWidget(import_button)
        dirs_layout.addLayout(project_row)

        channel_row = QHBoxLayout()
        channel_row.addWidget(QLabel("Signal Channel:"))
        self.signal_channel_combo = QComboBox()
        self.csv_dir_edit.editingFinished.connect(self.analysis_directory_edited)
        self.selected_replicates = None
        self.hierarchy_selection = {}
        self._normalization_values = None
        self.replicate_button = QPushButton("Data selection: all")
        self.replicate_button.setToolTip("Select values for plots, associated statistics and exports. Hidden reference and control data remain available.")
        self.replicate_button.clicked.connect(self.edit_replicate_selection)
        channel_row.addWidget(self.signal_channel_combo)
        dirs_layout.addLayout(channel_row)
        dirs_layout.addWidget(self.replicate_button)

        dirs_group.setLayout(dirs_layout)
        left_layout.addWidget(dirs_group)

        # Metric selection
        metric_group = QGroupBox("Metric Selection")
        metric_layout = QVBoxLayout()

        metric_layout.addWidget(QLabel("Select metric for analysis:"))
        from vesicle_metric_picker import MetricPicker
        self.metric_combo = MetricPicker()
        self.signal_channel_combo.currentIndexChanged.connect(self.refresh_metric_availability)
        # Ordered by how safe the metric is to threshold on. Everything above the
        # separator is independent of the detector pedestal.
        self.metric_combo.addItems([
            "membrane_enrichment_ratio (membrane/lumen, background-corrected)",
            "membrane_fit_integral_mean (signed membrane component, intensity × µm)",
            "membrane_fit_inside_mean_intensity (fitted lumen/core level)",
            "membrane_fit_outside_mean_intensity (fitted exterior level)",
            "membrane_profile_integral_mean (legacy positive profile excess; includes soluble signal)",
            "membrane_profile_peak_corrected_mean (membrane peak above local background)",
            "lumen_background_corrected_mean (lumen above local background)",
            "lumen_excess_over_outside (lumen minus local background)",
            "membrane_excess_over_outside (membrane minus local background)",
            "lumen_contrast_snr (lumen excess in background sigmas)",
            "membrane_contrast_snr (membrane excess in background sigmas)",
            "log2_membrane_enrichment_ratio (symmetric scale for statistics)",
            "--- needs a known detector pedestal ---",
            "lumen_to_outside_ratio (concentration ratio vs external solution)",
            "membrane_to_outside_ratio (concentration ratio vs external solution)",
            "lumen_to_membrane_ratio",
            "--- morphology ---",
            "equivalent_diameter_um",
            "area_um2",
            "circularity",
            "aspect_ratio",
            "solidity",
            "membrane_profile_fwhm_um",
            "--- compartment intensities ---",
            "lumen_mean_intensity",
            "membrane_mean_intensity",
            "membrane_background_corrected_mean (reference-centered band above local background)",
            "surface_background_corrected_mean (DIC bead surface above local background; counts)",
            "surface_integral_per_length (DIC bead surface excess; counts × µm)",
            "surface_mean_intensity (DIC bead surface raw counts)",
            "surface_to_outside_ratio (DIC bead surface ratio; depends on detector offset)",
            "outside_median_intensity",
            "lumen_integrated_corrected",
            "membrane_integrated_corrected",
            "lumen_cv (normalised lumen dispersion)",
            "lumen_p90_p10_norm",
            "lumen_p95_p5_norm",
            "--- optional metrics (enable in Step 4) ---",
            "glcm_contrast",
            "glcm_dissimilarity",
            "glcm_homogeneity",
            "glcm_entropy",
            "speckle_count",
            "speckle_density_per_um2",
            "speckle_count_lumen",
        ])
        self.metric_combo.setCurrentText(
            "membrane_enrichment_ratio (membrane/lumen, background-corrected)")
        metric_layout.addWidget(self.metric_combo)

        # Threshold direction
        direction_row = QHBoxLayout()
        direction_row.addWidget(QLabel("Count values:"))
        self.threshold_direction = QComboBox()
        self.threshold_direction.addItems(["Above threshold", "Below threshold"])
        self.threshold_direction.setCurrentText("Above threshold")
        direction_row.addWidget(self.threshold_direction)
        direction_row.addStretch()
        metric_layout.addLayout(direction_row)

        metric_group.setLayout(metric_layout)
        left_layout.addWidget(metric_group)

        # Thresholds
        threshold_group = QGroupBox("Analysis Thresholds")
        threshold_layout = QVBoxLayout()

        threshold_layout.addWidget(QLabel("Manual cutoff (uses the first value if a list is entered):"))
        self.threshold_edit = QLineEdit("1.3, 1.4, 1.5")
        threshold_layout.addWidget(self.threshold_edit)

        self.use_control_threshold = QCheckBox("Derive the threshold from a negative control instead")
        self.use_control_threshold.setToolTip(
            "Choosing the cut by eye on the same data it scores is circular. This sets it from the "
            "control distribution, so the comparison is honest.")
        threshold_layout.addWidget(self.use_control_threshold)

        control_row = QHBoxLayout()
        control_row.addSpacing(20)
        control_row.addWidget(QLabel("Control condition:"))
        self.control_condition = QLineEdit()
        self.control_condition.setPlaceholderText("e.g. Blank")
        self.control_condition.setEnabled(False)
        control_row.addWidget(self.control_condition)
        control_row.addWidget(QLabel("Percentile:"))
        self.control_percentile = QDoubleSpinBox()
        self.control_percentile.setRange(50.0, 99.9)
        self.control_percentile.setDecimals(1)
        self.control_percentile.setValue(95.0)
        self.control_percentile.setEnabled(False)
        control_row.addWidget(self.control_percentile)
        threshold_layout.addLayout(control_row)
        self.use_control_threshold.toggled.connect(self.control_condition.setEnabled)
        self.use_control_threshold.toggled.connect(self.control_percentile.setEnabled)
        self.use_control_threshold.toggled.connect(self.threshold_edit.setDisabled)
        self.control_condition.setToolTip("Use the condition name in the measurement data, before plot labels are renamed.")

        threshold_group.setLayout(threshold_layout)
        left_layout.addWidget(threshold_group)

        quality_group = QGroupBox("Quality Control")
        quality_layout = QVBoxLayout()
        self.require_qc_pass = QCheckBox("Exclude vesicles that failed quality control")
        self.require_qc_pass.setChecked(True)
        self.require_qc_pass.setToolTip(
            "Step 4 flags edge-truncated, fragmented, obstructed and saturated vesicles. "
            "v3 computed those flags and then never read them.")
        quality_layout.addWidget(self.require_qc_pass)

        allow_row = QHBoxLayout()
        allow_row.addWidget(QLabel("Tolerate these flags:"))
        self.allow_qc_flags = QLineEdit()
        self.allow_qc_flags.setPlaceholderText("space-separated, e.g. touches_image_edge")
        allow_row.addWidget(self.allow_qc_flags)
        quality_layout.addLayout(allow_row)

        stats_note = QLabel(
            "Threshold-percentage bars show the mean over replicates with SEM when Step 4 kept replicates separate; "
            "individual replicate values are overlaid. With a single unit, error bars fall back to "
            "a Wilson interval on pooled vesicles, which describes measurement precision rather "
            "than biological reproducibility."
        )
        stats_note.setWordWrap(True)
        stats_note.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        quality_layout.addWidget(stats_note)

        quality_group.setLayout(quality_layout)
        left_layout.addWidget(quality_group)

        # ---- The distribution figure --------------------------------------
        # Its own group rather than a line in Quality Control: a single cut
        # discards most of what a continuous metric knows, so this figure is
        # often the one worth presenting.
        dist_group = QGroupBox("Distribution SuperPlot")
        dist_layout = QVBoxLayout()
        dist_layout.setSpacing(8)

        dist_hint = QLabel(
            "Overlapping objects show the distribution. Larger, slightly offset "
            "symbols show each experiment's mean. The black line and caps show "
            "the equally weighted mean ± SEM across experiments. Log scale also sets the metric axis "
            "for the optional ECDF and affects which values appear in distribution tables. Experiment colors "
            "and shapes are set under Shared. With SuperPlot off, the classic distribution uses the Threshold % legend settings."
        )
        dist_hint.setWordWrap(True)
        dist_hint.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        dist_layout.addWidget(dist_hint)

        self.plot_distribution = QCheckBox("Save the distribution figure")
        self.plot_distribution.setChecked(True)
        self.plot_distribution.setToolTip(
            "Shows the range and shape of the metric per column, with one point per vesicle. "
            "This is the figure that shows whether a difference comes from a shifted "
            "distribution, a long tail, or one replicate carrying the result.")
        self.plot_distribution.toggled.connect(self._describe_preview_target)
        dist_layout.addWidget(self.plot_distribution)

        dist_y_row = QHBoxLayout()
        dist_y_caption = QLabel("Y axis label:")
        dist_y_caption.setMinimumWidth(105)
        dist_y_row.addWidget(dist_y_caption)
        self.distribution_y_label_edit = QLineEdit()
        self.distribution_y_label_edit.setPlaceholderText("blank = the metric name")
        self.distribution_y_label_edit.textChanged.connect(self.schedule_preview)
        dist_y_row.addWidget(self.distribution_y_label_edit)
        dist_layout.addLayout(dist_y_row)

        dist_range_row = QHBoxLayout()
        range_caption = QLabel("Y range:")
        range_caption.setMinimumWidth(105)
        dist_range_row.addWidget(range_caption)
        dist_range_row.addWidget(QLabel("min"))
        self.distribution_y_min = QLineEdit()
        self.distribution_y_min.setPlaceholderText("auto")
        self.distribution_y_min.setMaximumWidth(80)
        self.distribution_y_min.textChanged.connect(self.schedule_preview)
        dist_range_row.addWidget(self.distribution_y_min)
        dist_range_row.addWidget(QLabel("max"))
        self.distribution_y_max = QLineEdit()
        self.distribution_y_max.setPlaceholderText("auto")
        self.distribution_y_max.setMaximumWidth(80)
        self.distribution_y_max.textChanged.connect(self.schedule_preview)
        dist_range_row.addWidget(self.distribution_y_max)
        self.distribution_log_scale = QCheckBox("Log scale")
        self.distribution_log_scale.setChecked(False)
        self.distribution_log_scale.setToolTip(
            "Useful for ratio metrics with a long upper tail, where a linear axis compresses "
            "everything below the median into a sliver. Zero and negative values cannot be "
            "shown on a log axis and are left out.")
        self.distribution_log_scale.toggled.connect(self.schedule_preview)
        dist_range_row.addWidget(self.distribution_log_scale)
        dist_range_row.addStretch()
        dist_layout.addLayout(dist_range_row)

        elements_row = QHBoxLayout()
        elements_caption = QLabel("Show:")
        elements_caption.setMinimumWidth(105)
        elements_row.addWidget(elements_caption)
        self.distribution_elements = {}
        for key, label, default, tip in (
            ("show_violin", "Violin", True,
             "The density curve. Needs at least 5 values with some spread."),
            ("show_box", "Quartile box", False, "Optional pooled median, quartiles and whiskers."),
            ("show_points", "Vesicles", True, "One jittered point per vesicle."),
            ("show_threshold", "Threshold line", False,
             "The dashed line at the threshold the bar chart scores against."),
        ):
            check = QCheckBox(label)
            check.setChecked(default)
            check.setToolTip(tip)
            check.toggled.connect(self.schedule_preview)
            self.distribution_elements[key] = check
            elements_row.addWidget(check)
        elements_row.addStretch()
        dist_layout.addLayout(elements_row)

        for specs in (
            (("superplot", "SuperPlot", "Experiment colours and means; turn off for classic distribution styling."),
             ("show_replicate_means", "Experiment means", "Use all eligible values, regardless of the display cap."),
             ("show_summary", "Mean ± SEM", "Each independent experiment has equal weight.")),
            (("show_replicate_legend", "Experiment legend", "Blue, amber, charcoal and brick red with distinct shapes."),
             ("show_counts", "Sample counts", "Report independent experiments and object observations.")),
        ):
            row = QHBoxLayout()
            for key, label, tip in specs:
                check = QCheckBox(label)
                check.setChecked(True)
                check.setToolTip(tip)
                check.toggled.connect(self.schedule_preview)
                self.distribution_elements[key] = check
                row.addWidget(check)
            row.addStretch()
            dist_layout.addLayout(row)
        mean_row = QHBoxLayout()
        self.distribution_extra_spins = {}
        for key, label, minimum, maximum, step in (
            ("replicate_mean_size", "Mean size:", 5., 200., 1.),
            ("mean_spread", "Mean spacing:", 0., .8, .02),
            ("line_width", "Line width:", .2, 3., .1),
        ):
            spin = QDoubleSpinBox()
            spin.setRange(minimum, maximum); spin.setSingleStep(step)
            spin.setValue(float(summary_backend.DISTRIBUTION_DEFAULTS[key]))
            spin.valueChanged.connect(self.schedule_preview)
            self.distribution_extra_spins[key] = spin
            mean_row.addWidget(QLabel(label)); mean_row.addWidget(spin)
        dist_layout.addLayout(mean_row)

        shape_row = QHBoxLayout()
        shape_caption = QLabel("Violin width:")
        shape_caption.setMinimumWidth(105)
        shape_row.addWidget(shape_caption)
        self.distribution_violin_width = QDoubleSpinBox()
        self.distribution_violin_width.setRange(0.10, 2.00)
        self.distribution_violin_width.setSingleStep(0.05)
        self.distribution_violin_width.setValue(1.00)
        self.distribution_violin_width.setToolTip(
            "A multiple of the slot each column gets. Raise it to fill the gaps "
            "between columns, lower it to separate them."
        )
        self.distribution_violin_width.valueChanged.connect(self.schedule_preview)
        shape_row.addWidget(self.distribution_violin_width)
        shape_row.addWidget(QLabel("Violin opacity:"))
        self.distribution_violin_alpha = QDoubleSpinBox()
        self.distribution_violin_alpha.setRange(0.02, 1.00)
        self.distribution_violin_alpha.setSingleStep(0.05)
        self.distribution_violin_alpha.setDecimals(2)
        self.distribution_violin_alpha.setValue(0.18)
        self.distribution_violin_alpha.valueChanged.connect(self.schedule_preview)
        shape_row.addWidget(self.distribution_violin_alpha)
        shape_row.addWidget(QLabel("Box width:"))
        self.distribution_box_width = QDoubleSpinBox()
        self.distribution_box_width.setRange(0.05, 1.00)
        self.distribution_box_width.setSingleStep(0.05)
        self.distribution_box_width.setValue(0.42)
        self.distribution_box_width.setToolTip("A fraction of the violin width.")
        self.distribution_box_width.valueChanged.connect(self.schedule_preview)
        shape_row.addWidget(self.distribution_box_width)
        shape_row.addStretch()
        dist_layout.addLayout(shape_row)

        points_row = QHBoxLayout()
        points_caption = QLabel("Point size:")
        points_caption.setMinimumWidth(105)
        points_row.addWidget(points_caption)
        self.distribution_point_size = QDoubleSpinBox()
        self.distribution_point_size.setRange(1.0, 60.0)
        self.distribution_point_size.setSingleStep(1.0)
        self.distribution_point_size.setValue(7.0)
        self.distribution_point_size.valueChanged.connect(self.schedule_preview)
        points_row.addWidget(self.distribution_point_size)
        points_row.addWidget(QLabel("Opacity:"))
        self.distribution_point_alpha = QDoubleSpinBox()
        self.distribution_point_alpha.setRange(0.02, 1.00)
        self.distribution_point_alpha.setSingleStep(0.05)
        self.distribution_point_alpha.setDecimals(2)
        self.distribution_point_alpha.setValue(0.35)
        self.distribution_point_alpha.valueChanged.connect(self.schedule_preview)
        points_row.addWidget(self.distribution_point_alpha)
        points_row.addWidget(QLabel("Max per column:"))
        self.distribution_max_points = QSpinBox()
        self.distribution_max_points.setRange(0, 100000)
        self.distribution_max_points.setSingleStep(100)
        self.distribution_max_points.setValue(0)
        self.distribution_max_points.setSpecialValueText("all")
        self.distribution_max_points.setToolTip(
            "A populous column drawn in full becomes a solid block. Above this "
            "count a random sample is drawn instead; the violin and box still use "
            "every vesicle. Experiment means and tests always use all eligible "
            "objects. 0 draws them all (default)."
        )
        self.distribution_max_points.valueChanged.connect(self.schedule_preview)
        points_row.addWidget(self.distribution_max_points)
        points_row.addStretch()
        dist_layout.addLayout(points_row)

        self.plot_ecdf = QCheckBox("Also save the cumulative distribution (ECDF)")
        self.plot_ecdf.setChecked(False)
        self.plot_ecdf.setToolTip(
            "A separate figure: one curve per colour group rather than one per column."
        )
        dist_layout.addWidget(self.plot_ecdf)

        # Reflow dense control rows so the sidebar needs only vertical scrolling.
        def compact_row(parent_layout, row, columns, omit=()):
            index = parent_layout.indexOf(row)
            widgets = []
            while row.count():
                item = row.takeAt(0)
                if item.widget():
                    widget = item.widget()
                    if widget in omit:
                        widget.hide(); widget.deleteLater()
                    else:
                        widgets.append(widget)
            parent_layout.takeAt(index)
            grid = QGridLayout()
            for index_widget, widget in enumerate(widgets):
                grid.addWidget(widget, index_widget // columns, index_widget % columns)
            parent_layout.insertLayout(index, grid)
            row.deleteLater()
        dist_range_row.removeWidget(self.distribution_log_scale)
        dist_layout.insertWidget(dist_layout.indexOf(dist_range_row) + 1, self.distribution_log_scale)
        compact_row(dist_layout, dist_range_row, 4, (range_caption,))
        compact_row(dist_layout, elements_row, 2, (elements_caption,))
        for control_row in (mean_row, shape_row, points_row):
            compact_row(dist_layout, control_row, 4)

        dist_group.setLayout(dist_layout)
        left_layout.addWidget(dist_group)

        experiment_bars_group = self._create_experiment_bar_controls()
        experiment_group = QGroupBox("Experiment colours and symbols · SuperPlot and Mean bars")
        experiment_layout = QVBoxLayout(experiment_group)
        self.experiment_style_combo = QComboBox()
        self.experiment_style_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.experiment_style_combo.setMinimumContentsLength(16)
        experiment_layout.addWidget(self.experiment_style_combo)
        self.experiment_style_combo.currentIndexChanged.connect(self._select_experiment_style)
        experiment_row = QHBoxLayout()
        self.experiment_colour_button = QPushButton("Change colour")
        self.experiment_colour_button.clicked.connect(self.change_experiment_colour)
        experiment_row.addWidget(self.experiment_colour_button)
        self.experiment_marker_combo = QComboBox()
        for label, marker in (("Circle", "o"), ("Triangle", "^"), ("Square", "s"), ("Diamond", "D"),
                              ("Down triangle", "v"), ("Plus", "P"), ("Cross", "X"), ("Left triangle", "<"), ("Right triangle", ">")):
            self.experiment_marker_combo.addItem(label, marker)
        self.experiment_marker_combo.currentIndexChanged.connect(self.change_experiment_marker)
        experiment_row.addWidget(self.experiment_marker_combo)
        experiment_layout.addLayout(experiment_row)
        reset_experiments = QPushButton("Reset to blue / amber / charcoal / brick red")
        reset_experiments.clicked.connect(self.reset_experiment_styles)
        experiment_layout.addWidget(reset_experiments)

        comparisons_group = self._create_comparisons_controls()
        left_layout.addWidget(comparisons_group)

        # ---- Figure text ------------------------------------------------
        threshold_group_style = QGroupBox("Threshold-percentage bars")
        threshold_form = QVBoxLayout(threshold_group_style)
        text_group = QGroupBox("Shared figure text")
        text_form = QVBoxLayout()
        text_form.setSpacing(8)

        def text_row(caption_text, placeholder, form=text_form):
            row = QHBoxLayout()
            caption = QLabel(caption_text)
            caption.setMinimumWidth(105)
            row.addWidget(caption)
            edit = QLineEdit()
            edit.setPlaceholderText(placeholder)
            edit.textChanged.connect(self.schedule_preview)
            row.addWidget(edit)
            form.addLayout(row)
            return edit

        self.title_edit = text_row(
            "Title:", "Osmotic shock dye leakage quantification")
        self.y_label_edit = text_row(
            "Y label:", "leave blank for the automatic label", threshold_form)
        self.x_label_edit = text_row(
            "X axis label:", "usually blank - the table below names the columns")

        scale_row = QHBoxLayout()
        scale_caption = QLabel("Bar Y axis:")
        scale_caption.setMinimumWidth(105)
        scale_row.addWidget(scale_caption)
        self.y_scale_combo = QComboBox()
        self.y_scale_combo.addItem("Percentage (0-100)", "percent")
        self.y_scale_combo.addItem("Ratio (0-1)", "fraction")
        self.y_scale_combo.currentIndexChanged.connect(self.schedule_preview)
        scale_row.addWidget(self.y_scale_combo)
        scale_row.addWidget(QLabel("Max:"))
        self.y_max_edit = QLineEdit()
        self.y_max_edit.setPlaceholderText("auto")
        self.y_max_edit.setToolTip(
            "Maximum for Threshold % only. SuperPlot and Mean bars each have their own Y range."
        )
        self.y_max_edit.setMaximumWidth(70)
        self.y_max_edit.textChanged.connect(self.schedule_preview)
        scale_row.addWidget(self.y_max_edit)
        scale_row.addStretch()
        threshold_form.addLayout(scale_row)

        legend_row = QHBoxLayout()
        self.show_legend = QCheckBox("Bar legend")
        self.show_legend.setToolTip(
            "The table under the x axis already names every column, so a legend is "
            "usually redundant. Turn it on when you want the colour key spelled out."
        )
        self.show_legend.toggled.connect(self.schedule_preview)
        legend_row.addWidget(self.show_legend)
        legend_row.addWidget(QLabel("Legend title:"))
        self.legend_title_edit = QLineEdit()
        self.legend_title_edit.setPlaceholderText("defaults to the first table row's name")
        self.legend_title_edit.textChanged.connect(self.schedule_preview)
        legend_row.addWidget(self.legend_title_edit)
        threshold_form.addLayout(legend_row)

        text_group.setLayout(text_form)
        left_layout.addWidget(text_group)

        # ---- The label table under the x axis ---------------------------
        tier_group = QGroupBox("X-axis Label Table")
        tier_layout = QVBoxLayout()
        tier_layout.setSpacing(8)
        tier_hint = QLabel(
            "Each row becomes a labelled band beneath the x axis, with repeated "
            "values merged into one cell. Row 1 is the innermost level - it varies "
            "fastest across the columns. Names and order apply to all three figures. Choose mean bar colors in Figure → Mean bars."
        )
        tier_hint.setWordWrap(True)
        tier_hint.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        tier_layout.addWidget(tier_hint)

        rows_row = QHBoxLayout()
        rows_row.addWidget(QLabel("Number of rows:"))
        self.tier_count_spin = QSpinBox()
        self.tier_count_spin.setRange(1, len(GROUPING_LEVEL_KEYS))
        self.tier_count_spin.setValue(2)
        self.tier_count_spin.valueChanged.connect(self._tier_count_changed)
        rows_row.addWidget(self.tier_count_spin)
        rows_row.addStretch()
        refresh_hierarchy_btn = QPushButton("Reload Data")
        refresh_hierarchy_btn.setToolTip(
            "Re-read the measurement CSVs. Labels, colours and order you have set "
            "are kept."
        )
        refresh_hierarchy_btn.clicked.connect(self.reload_hierarchy_data)
        rows_row.addWidget(refresh_hierarchy_btn)
        tier_layout.addLayout(rows_row)

        header_row = QHBoxLayout()
        header_row.addWidget(QLabel("  "), 0)
        hierarchy_caption = QLabel("Hierarchy level")
        hierarchy_caption.setStyleSheet("QLabel { color: #666; }")
        header_row.addWidget(hierarchy_caption, 1)
        display_caption = QLabel("Shown on the figure as")
        display_caption.setStyleSheet("QLabel { color: #666; }")
        header_row.addWidget(display_caption, 1)
        tier_layout.addLayout(header_row)

        self.tier_rows = []
        self.tier_rows_layout = QVBoxLayout()
        self.tier_rows_layout.setSpacing(6)
        tier_layout.addLayout(self.tier_rows_layout)

        tier_group.setLayout(tier_layout)
        left_layout.addWidget(tier_group)

        # ---- Value names, order and colours ------------------------------
        order_group = QGroupBox("Value Names, Order and Colours")
        order_layout = QVBoxLayout()
        order_layout.setSpacing(8)
        order_hint = QLabel(
            "Pick a level, then drag its values into the order you want and "
            "double-click any of them to type the name that should appear on the "
            "figure. The colors below apply only to threshold-percentage bars."
        )
        order_hint.setWordWrap(True)
        order_hint.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        order_layout.addWidget(order_hint)

        level_header = QHBoxLayout()
        level_header.addWidget(QLabel("Values in:"))
        self.level_edit_combo = QComboBox()
        self.level_edit_combo.currentIndexChanged.connect(self._level_selection_changed)
        level_header.addWidget(self.level_edit_combo, 1)
        order_layout.addLayout(level_header)

        self.condition_order_list = QListWidget()
        self.condition_order_list.setDragDropMode(QListWidget.DragDropMode.InternalMove)
        self.condition_order_list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.condition_order_list.setMinimumHeight(150)
        self.condition_order_list.setToolTip(
            "Drag to set this level's order. Double-click a value to rename it for "
            "the figure; the underlying data is untouched."
        )
        self.condition_order_list.itemChanged.connect(self._level_item_renamed)
        self.condition_order_list.model().rowsMoved.connect(self._level_rows_moved)
        order_layout.addWidget(self.condition_order_list)

        order_buttons = QHBoxLayout()
        sort_order = QPushButton("Sort Naturally")
        sort_order.setToolTip("Numeric-aware: 5min lands before 10min.")
        sort_order.clicked.connect(self.sort_order_lists)
        reverse_order = QPushButton("Reverse")
        reverse_order.clicked.connect(self.reverse_order_lists)
        reset_names = QPushButton("Reset Names")
        reset_names.clicked.connect(self.reset_series_style)
        for button in (sort_order, reverse_order, reset_names):
            order_buttons.addWidget(button)
        order_layout.addLayout(order_buttons)

        colour_caption = QLabel("Threshold-percentage bar colors (row 1):")
        order_layout.addWidget(colour_caption)
        self.datapoint_order_list = QListWidget()
        self.datapoint_order_list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.datapoint_order_list.setMinimumHeight(120)
        self.datapoint_order_list.setToolTip(
            "Select a value and press Set Colour, or double-click it."
        )
        self.datapoint_order_list.itemDoubleClicked.connect(
            lambda item: self.set_series_colour()
        )
        order_layout.addWidget(self.datapoint_order_list)

        colour_buttons = QHBoxLayout()
        set_colour = QPushButton("Set Colour...")
        set_colour.clicked.connect(self.set_series_colour)
        reset_colours = QPushButton("Reset Colours")
        reset_colours.clicked.connect(self.reset_colours)
        colour_buttons.addWidget(set_colour)
        colour_buttons.addWidget(reset_colours)
        order_layout.addLayout(colour_buttons)

        order_group.setLayout(order_layout)
        left_layout.addWidget(order_group)

        # ---- Figure style -------------------------------------------------
        style_group = QGroupBox("Figure Style")
        style_layout = QVBoxLayout()
        style_layout.setSpacing(8)
        family_row = QHBoxLayout()
        family_row.addWidget(QLabel("Font family:"))
        self.figure_font_family = QComboBox()
        self.figure_font_family.addItems(["Arial", "Helvetica", "DejaVu Sans"])
        self.figure_font_family.currentTextChanged.connect(self.schedule_preview)
        family_row.addWidget(self.figure_font_family)
        style_layout.addLayout(family_row)

        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("Plot size (in):"))
        self.fig_width_spin = QDoubleSpinBox()
        self.fig_width_spin.setRange(0.0, 30.0)
        self.fig_width_spin.setSingleStep(0.5)
        self.fig_width_spin.setSpecialValueText("auto")
        self.fig_width_spin.setToolTip("Auto uses closer column spacing for Bars + experiment means. An explicit width applies to all figures.")
        self.fig_width_spin.setValue(0.0)
        self.fig_width_spin.valueChanged.connect(self.schedule_preview)
        size_row.addWidget(self.fig_width_spin)
        size_row.addWidget(QLabel("x"))
        self.fig_height_spin = QDoubleSpinBox()
        self.fig_height_spin.setRange(1.5, 20.0)
        self.fig_height_spin.setSingleStep(0.5)
        self.fig_height_spin.setValue(4.6)
        self.fig_height_spin.valueChanged.connect(self.schedule_preview)
        size_row.addWidget(self.fig_height_spin)
        size_row.addStretch()
        style_layout.addLayout(size_row)

        font_row = QHBoxLayout()
        font_row.addWidget(QLabel("Base font:"))
        self.base_font_spin = QDoubleSpinBox()
        self.base_font_spin.setRange(5.0, 28.0)
        self.base_font_spin.setSingleStep(0.5)
        self.base_font_spin.setValue(11.0)
        self.base_font_spin.setToolTip(
            "Moves every piece of text that is left on 'auto' below."
        )
        self.base_font_spin.valueChanged.connect(self.schedule_preview)
        font_row.addWidget(self.base_font_spin)
        font_row.addWidget(QLabel("Bar width (in):"))
        self.bar_width_spin = QDoubleSpinBox()
        self.bar_width_spin.setRange(0.05, 2.0)
        self.bar_width_spin.setSingleStep(0.05)
        self.bar_width_spin.setValue(0.42)
        self.bar_width_spin.valueChanged.connect(self.schedule_preview)
        font_row.addWidget(self.bar_width_spin)
        font_row.addStretch()
        style_layout.addLayout(font_row)

        sizes_caption = QLabel(
            "Font size per element - 'auto' follows the base font above:"
        )
        sizes_caption.setWordWrap(True)
        sizes_caption.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        style_layout.addWidget(sizes_caption)

        self.font_spins = {}
        font_grid = QVBoxLayout()
        font_grid.setSpacing(4)
        pairs = (
            (("title", "Title"), ("tick", "Axis numbers")),
            (("y_label", "Y axis label"), ("x_label", "X axis label")),
            (("table", "Table text"), ("table_row", "Table row names")),
            (("value", "Annotations"), ("legend", "Legend")),
        )
        for left_role, right_role in pairs:
            row = QHBoxLayout()
            for role, label in (left_role, right_role):
                caption = QLabel(f"{label}:")
                caption.setMinimumWidth(108)
                row.addWidget(caption)
                spin = QDoubleSpinBox()
                spin.setRange(0.0, 60.0)
                spin.setSingleStep(0.5)
                spin.setSpecialValueText("auto")
                spin.setValue(0.0)
                spin.setMaximumWidth(78)
                spin.valueChanged.connect(self.schedule_preview)
                self.font_spins[role] = spin
                row.addWidget(spin)
            row.addStretch()
            font_grid.addLayout(row)
        style_layout.addLayout(font_grid)

        self.shrink_table_text = QCheckBox(
            "Shrink table text that will not fit its cell"
        )
        self.shrink_table_text.setChecked(True)
        self.shrink_table_text.setToolTip(
            "Measures each label and reduces the table font until the longest one "
            "fits, so a long name cannot spill across the neighbouring cell."
        )
        self.shrink_table_text.toggled.connect(self.schedule_preview)
        style_layout.addWidget(self.shrink_table_text)

        toggles_row = QHBoxLayout()
        self.show_value_labels = QCheckBox("Threshold values")
        self.show_value_labels.setChecked(True)
        self.show_value_labels.toggled.connect(self.schedule_preview)
        self.show_error_bars = QCheckBox("Threshold errors")
        self.show_error_bars.setChecked(True)
        self.show_error_bars.toggled.connect(self.schedule_preview)
        self.show_replicate_points = QCheckBox("Threshold points")
        self.show_replicate_points.setChecked(True)
        self.show_replicate_points.toggled.connect(self.schedule_preview)
        for widget in (self.show_value_labels, self.show_error_bars,
                       self.show_replicate_points):
            toggles_row.addWidget(widget)
        threshold_form.addLayout(toggles_row)

        style_group.setLayout(style_layout)
        left_layout.addWidget(style_group)

        # Exclude images
        exclude_group = QGroupBox("Exclude Images")
        exclude_layout = QVBoxLayout()

        exclude_layout.addWidget(QLabel("Enter image names to exclude (one per line):"))
        self.exclude_text = QTextEdit()
        self.exclude_text.setMaximumHeight(150)
        for signal in (self.threshold_edit.textChanged, self.threshold_direction.currentIndexChanged,
                       self.use_control_threshold.toggled, self.control_condition.textChanged,
                       self.control_percentile.valueChanged, self.require_qc_pass.toggled,
                       self.allow_qc_flags.textChanged, self.exclude_text.textChanged):
            signal.connect(self.schedule_preview)
        self.exclude_text.setPlaceholderText("Example:\nOvernight_High shock_3_MscL-SUV_GUV_1\nOvernight_High shock_3_MscL-SUV_GUV_2")
        exclude_layout.addWidget(self.exclude_text)

        exclude_group.setLayout(exclude_layout)
        left_layout.addWidget(exclude_group)

        # ---- Preview and export -------------------------------------------
        export_group = QGroupBox("Preview and Export")
        export_layout = QVBoxLayout()
        export_layout.setSpacing(8)

        formats_row = QHBoxLayout()
        formats_row.addWidget(QLabel("Save as:"))
        self.format_checks = {}
        for suffix, label, default in (
            ("png", "PNG", True), ("pdf", "PDF", True), ("svg", "SVG", True),
        ):
            check = QCheckBox(label)
            check.setChecked(default)
            self.format_checks[suffix] = check
            formats_row.addWidget(check)
        formats_row.addWidget(QLabel("DPI:"))
        self.dpi_spin = QSpinBox()
        self.dpi_spin.setRange(72, 1200)
        self.dpi_spin.setSingleStep(50)
        self.dpi_spin.setValue(300)
        formats_row.addWidget(self.dpi_spin)
        formats_row.addStretch()
        export_layout.addLayout(formats_row)
        self.save_bar_figure = QCheckBox("Also save the threshold-percentage bar chart")
        self.save_bar_figure.setChecked(False)
        threshold_form.insertWidget(0, self.save_bar_figure)
        export_hint = QLabel("Choose which figures to save on their Figure tabs. These formats and DPI apply to all three. "
                            "PDF/SVG keep text and marks editable. SuperPlot and experiment-bar exports include source values, "
                            "experiment means, comparison results and the complete statistics configuration.")
        export_hint.setWordWrap(True)
        export_layout.addWidget(export_hint)

        extras_row = QHBoxLayout()
        self.save_csvs = QCheckBox("Summary + per-image CSVs")
        self.save_csvs.setChecked(True)
        self.save_config = QCheckBox("Figure config JSON")
        self.save_config.setChecked(True)
        extras_row.addWidget(self.save_csvs)
        extras_row.addWidget(self.save_config)
        export_layout.addLayout(extras_row)

        dist_csv_row = QHBoxLayout()
        self.save_distribution_stats = QCheckBox("Distribution statistics CSV")
        self.save_distribution_stats.setChecked(True)
        self.save_distribution_stats.setToolTip(
            "One row per column of the distribution figure: n, mean, SD, the "
            "quartiles and percentiles, min/max, the box-plot whisker ends and "
            "outlier count, and the geometric mean and SD. Computed from exactly "
            "the vesicles the violin and box were drawn from."
        )
        self.save_distribution_values = QCheckBox("Per-vesicle values CSV")
        self.save_distribution_values.setChecked(False)
        self.save_distribution_values.setToolTip(
            "One row per plotted vesicle, with its column, label-table values, "
            "replicate and image. Lets the distribution be re-plotted elsewhere "
            "without re-running Step 4. One row per vesicle, so this can be large."
        )
        dist_csv_row.addWidget(self.save_distribution_stats)
        dist_csv_row.addWidget(self.save_distribution_values)
        export_layout.addLayout(dist_csv_row)

        self.auto_preview = QCheckBox("Update the preview automatically")
        self.auto_preview.setChecked(True)
        self.auto_preview.setToolTip(
            "Redraws shortly after you change a setting. The CSVs are only re-read "
            "when you press Reload Data, so this stays fast on large datasets."
        )
        export_layout.addWidget(self.auto_preview)

        buttons_row = QHBoxLayout()
        self.preview_button = QPushButton("Preview")
        self.preview_button.setToolTip("Redraw the figure. Nothing is written to disk.")
        self.preview_button.clicked.connect(self.update_preview)
        self.run_button = QPushButton("Graph and Save")
        self.run_button.setToolTip("Write the figure, and whatever else is ticked above.")
        self.run_button.clicked.connect(self.run_analysis)
        buttons_row.addWidget(self.preview_button)
        buttons_row.addWidget(self.run_button)
        export_layout.addLayout(buttons_row)

        export_group.setLayout(export_layout)
        left_layout.addWidget(export_group)

        # Progress
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        left_layout.addWidget(self.progress_bar)

        # Log
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMinimumHeight(110)
        self.log_text.setMaximumHeight(180)
        left_layout.addWidget(self.log_text)

        # Keep the figure visible while editing a focused page of controls.
        while left_layout.count():
            left_layout.takeAt(0)
        self.plot_controls_tabs = QTabWidget()
        def controls_page(widgets):
            page = QWidget()
            page_layout = QVBoxLayout(page)
            for widget in widgets:
                page_layout.addWidget(widget)
            page_layout.addStretch()
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(page)
            return scroll

        def note(text):
            label = QLabel(text)
            label.setWordWrap(True)
            return label

        self.figure_edit_tabs = QTabWidget()
        self.figure_targets = ("bars", "distribution", "experiment_bars")
        for name, widgets in (
            ("Threshold %", [threshold_group_style, note("Set the cutoff in Data → Analysis Thresholds. It also sets the optional threshold guides on the other figures. The bar legend and its title also apply to the classic distribution (SuperPlot off).")]),
            ("SuperPlot", [dist_group]),
            ("Mean bars", [experiment_bars_group]),
            ("Shared", [note("Title, X label, figure size, fonts and hierarchy layout apply to all three figures. Mean bars can override the title and X label. Shared bar width applies to Threshold % and to Mean bars when its width is set to Shared."),
                        text_group, style_group, experiment_group]),
        ):
            self.figure_edit_tabs.addTab(controls_page(widgets), name)
        self.figure_edit_tabs.setCurrentIndex(1)
        for name, widgets in (
            ("Data", [dirs_group, metric_group, quality_group, exclude_group, threshold_group]),
            ("Hierarchy", [tier_group, order_group]),
            ("Figure", []),
            ("Compare", [note("Comparisons and annotations apply to SuperPlot and Mean bars. Normalized mean bars always pair by replicate."), comparisons_group]),
            ("Export", [export_group, self.log_text]),
        ):
            self.plot_controls_tabs.addTab(self.figure_edit_tabs if name == "Figure" else controls_page(widgets), name)
        left_layout.addWidget(self.plot_controls_tabs)
        export_layout.removeItem(buttons_row)
        left_layout.addLayout(buttons_row)
        left_layout.addWidget(self.progress_bar)
        left_panel.setLayout(left_layout)

        # The controls scroll on their own, so the figure beside them keeps the
        # full height of the window however long this column grows.
        left_scroll = QScrollArea()
        left_scroll.setWidget(left_panel)
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left_scroll.setMinimumWidth(500)
        left_scroll.setMaximumWidth(620)

        # Right panel - plot display
        right_panel = QWidget()
        right_layout = QVBoxLayout()

        zoom_row = QHBoxLayout()
        zoom_row.addWidget(QLabel("Preview:"))
        self.preview_target_combo = QComboBox()
        self.preview_target_combo.addItem("Threshold-percentage bars", "bars")
        self.preview_target_combo.addItem("Distribution SuperPlot",
                                          "distribution")
        self.preview_target_combo.addItem("Bars + experiment means", "experiment_bars")
        self.preview_target_combo.setCurrentIndex(1)
        self.preview_target_combo.setToolTip(
            "All figures are drawn by the same code that writes the files, and "
            "share their hierarchy columns and order. Switch freely; nothing is "
            "written to disk until you press Graph and Save."
        )
        self.preview_target_combo.currentIndexChanged.connect(self._preview_target_changed)
        self.figure_edit_tabs.currentChanged.connect(self._figure_editor_changed)
        zoom_row.addWidget(self.preview_target_combo)
        zoom_row.addStretch()
        self.fit_button = QPushButton("Fit")
        self.fit_button.setToolTip("Scale the whole figure to the panel.")
        self.fit_button.clicked.connect(self.fit_preview)
        zoom_out_button = QPushButton("-")
        zoom_out_button.setMaximumWidth(34)
        zoom_out_button.setToolTip("Zoom out (Ctrl + scroll wheel also works).")
        zoom_out_button.clicked.connect(self.zoom_out)
        self.zoom_label = QLabel("Fit")
        self.zoom_label.setMinimumWidth(56)
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        zoom_in_button = QPushButton("+")
        zoom_in_button.setMaximumWidth(34)
        zoom_in_button.setToolTip("Zoom in (Ctrl + scroll wheel also works).")
        zoom_in_button.clicked.connect(self.zoom_in)
        self.actual_size_button = QPushButton("100%")
        self.actual_size_button.setToolTip("Show 100 logical screen pixels per figure inch.")
        self.actual_size_button.clicked.connect(lambda: self.set_zoom(1.0))
        for widget in (self.fit_button, zoom_out_button, self.zoom_label,
                       zoom_in_button, self.actual_size_button):
            zoom_row.addWidget(widget)
        right_layout.addLayout(zoom_row)

        # The canvas keeps the figure's true aspect and is scrolled rather than
        # squashed, so the preview always matches the file that gets saved.
        self.figure = Figure(figsize=(8, 5))
        self.preview_scroll = QScrollArea()
        self.canvas = PlotPreviewCanvas(self.figure)
        self.canvas.renderFailed.connect(self._preview_failed)
        self.canvas.installEventFilter(self)
        self._preview_viewport = self.preview_scroll.viewport()
        self._preview_viewport.installEventFilter(self)
        self.preview_scroll.setWidget(self.canvas)
        self.preview_scroll.setWidgetResizable(False)
        self.preview_scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_scroll.setStyleSheet("QScrollArea { background: #6e6e6e; }")
        right_layout.addWidget(self.preview_scroll, 1)

        self.preview_status = QLabel(
            "The preview is live and vector-drawn by the same code that writes the "
            "file. Ctrl + scroll wheel zooms."
        )
        self.preview_status.setWordWrap(True)
        self.preview_status.setTextFormat(Qt.TextFormat.PlainText)
        self.preview_status.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        right_layout.addWidget(self.preview_status)

        right_panel.setLayout(right_layout)

        # Add to main layout
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left_scroll)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([520, 900])

        main_layout.addWidget(splitter)
        self.setLayout(main_layout)

        self._rebuild_tier_rows()

    def _create_experiment_bar_controls(self):
        group = QGroupBox("Bars + experiment means")
        layout = QVBoxLayout(group)
        note = QLabel("Each bar is the equally weighted mean of experiment means. Large symbols keep "
                      "the SuperPlot experiment colors and shapes. Pale bar colors identify conditions.")
        note.setWordWrap(True)
        note.setStyleSheet("color: #5c6670;")
        layout.addWidget(note)
        self.plot_experiment_bars = QCheckBox("Save the experiment-means bar figure")
        self.plot_experiment_bars.setChecked(True)
        self.plot_experiment_bars.toggled.connect(self._describe_preview_target)
        layout.addWidget(self.plot_experiment_bars)
        row = QHBoxLayout()
        row.addWidget(QLabel("Color bars by:"))
        self.bar_colour_level_combo = QComboBox()
        self.bar_colour_level_combo.setToolTip("Choose an x-axis hierarchy row. Colors use original labels and stay the same across time points.")
        self.bar_colour_level_combo.currentIndexChanged.connect(self._bar_colour_level_changed)
        row.addWidget(self.bar_colour_level_combo, 1)
        row.addWidget(QLabel("Errors:"))
        self.bar_error_combo = QComboBox()
        self.bar_error_combo.addItem("SD", "sd")
        self.bar_error_combo.addItem("SEM", "sem")
        self.bar_error_combo.currentIndexChanged.connect(self.schedule_preview)
        row.addWidget(self.bar_error_combo)
        layout.addLayout(row)
        self.bar_colour_rows = QWidget()
        self.bar_colour_layout = QVBoxLayout(self.bar_colour_rows)
        self.bar_colour_layout.setContentsMargins(0, 0, 6, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.bar_colour_rows)
        scroll.setMaximumHeight(190)
        scroll.setMinimumHeight(90)
        scroll.setStyleSheet("QScrollArea { border: 1px solid #dde3e8; border-radius: 5px; background: white; }")
        layout.addWidget(scroll)
        row = QHBoxLayout()
        self.bar_palette_name = QLineEdit("Condition colors")
        self.bar_palette_name.setPlaceholderText("Palette name")
        row.addWidget(self.bar_palette_name, 1)
        for caption, slot in (("Save palette…", self.save_bar_palette), ("Load palette…", self.load_bar_palette)):
            button = QPushButton(caption)
            button.clicked.connect(slot)
            row.addWidget(button)
        layout.addLayout(row)
        self.bar_palette_status = QLabel("Save colors for reuse across experiments. Only label colors are stored in a palette.")
        self.bar_palette_status.setWordWrap(True)
        self.bar_palette_status.setStyleSheet("color: #5c6670; font-size: 11px;")
        layout.addWidget(self.bar_palette_status)
        from vesicle_bar_display_gui import BarDisplayControls
        self.bar_display = BarDisplayControls(self.schedule_preview)
        layout.insertWidget(2, self.bar_display)
        hint = QLabel("These axis and mark settings affect only Mean bars. Blank limits use the data range; "
                      "the automatic linear axis includes zero. A cropped or log axis changes the display only. "
                      "Experiment colors and shapes come from Shared; hierarchy and comparisons also apply to SuperPlot.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #5c6670; font-size: 11px;")
        layout.addWidget(hint)
        self.bar_normalize_check = QCheckBox("Normalize to reference within each replicate")
        self.bar_normalize_check.setToolTip("Bars only: divide each experiment mean by its own matched reference mean.")
        self.bar_normalize_check.toggled.connect(self._bar_normalization_changed)
        layout.addWidget(self.bar_normalize_check)
        row = QHBoxLayout()
        row.addWidget(QLabel("Reference level:"))
        self.bar_norm_level_combo = QComboBox()
        self.bar_norm_level_combo.currentIndexChanged.connect(self._bar_normalization_level_changed)
        row.addWidget(self.bar_norm_level_combo, 1)
        row.addWidget(QLabel("Reference:"))
        self.bar_norm_reference_combo = QComboBox()
        self.bar_norm_reference_combo.currentIndexChanged.connect(self._bar_normalization_changed)
        row.addWidget(self.bar_norm_reference_combo, 1)
        layout.addLayout(row)
        self.add_norm_level_button = QPushButton()
        self.add_norm_level_button.setToolTip("Append the reference level as an x-axis row shared by all figures. Existing rows and their order stay in place.")
        self.add_norm_level_button.clicked.connect(self._add_normalization_level)
        layout.addWidget(self.add_norm_level_button)
        self.bar_norm_note = QLabel("Only the reference level varies. Time-point compares each time to the chosen baseline "
            "in the same replicate and other plotted groups. For other reference levels, time must also match. "
            "Reference means must be positive. Missing references are reported, never substituted. "
            "Normalized bar tests use paired replicate means; scale and correction follow Compare. SuperPlots stay unchanged.")
        self.bar_norm_note.setWordWrap(True)
        self.bar_norm_note.setStyleSheet("color: #5c6670; font-size: 11px;")
        layout.addWidget(self.bar_norm_note)
        self._refresh_bar_normalization_controls()
        return group

    def _refresh_bar_normalization_controls(self):
        if not hasattr(self, "bar_norm_level_combo"):
            return
        tiers = self.tier_config() if hasattr(self, "tier_rows") else []
        norm = self.bar_normalization
        combo = self.bar_norm_level_combo
        combo.blockSignals(True); combo.clear()
        plotted = {t["level"]: t["display_name"] for t in tiers}
        for level in experiment_bars_backend.REFERENCE_LEVELS:
            name = plotted.get(level) or self.figure_level_names[level]
            combo.addItem(name if level in plotted else name + " (not plotted)", level)
        # Never offer Replicate, including when an invalid config requests it.
        combo.setCurrentIndex(combo.findData(norm["level"]))
        can_add = norm["level"] in experiment_bars_backend.REFERENCE_LEVELS and norm["level"] not in plotted
        self.add_norm_level_button.setVisible(norm["enabled"] and can_add)
        self.add_norm_level_button.setText("Add " + self.figure_level_names.get(norm["level"], "level") + " to plot hierarchy")
        combo.blockSignals(False)
        settings = self.level_settings.get(norm["level"], {})
        labels = list(settings.get("order", []))
        combo = self.bar_norm_reference_combo
        combo.blockSignals(True); combo.clear()
        combo.addItem("Select reference…", None)
        for label in labels:
            alias = str(settings.get("aliases", {}).get(label, label))
            combo.addItem(alias or "(blank)", label)
        if norm["reference"] not in labels and norm["reference"]:
            combo.addItem(norm["reference"] + " (unavailable)", norm["reference"])
        combo.setCurrentIndex(max(0, combo.findData(norm["reference"])))
        combo.blockSignals(False)
        self.bar_normalize_check.blockSignals(True)
        self.bar_normalize_check.setChecked(norm["enabled"])
        self.bar_normalize_check.blockSignals(False)
        self.bar_norm_level_combo.setEnabled(norm["enabled"])
        self.bar_norm_reference_combo.setEnabled(norm["enabled"])

    def _add_normalization_level(self):
        level = self.bar_norm_level_combo.currentData()
        if level not in experiment_bars_backend.REFERENCE_LEVELS or level in self._tier_levels():
            return
        # Normalization works on separately displayed means: make adding a shared
        # row deliberate, without silently changing the SuperPlot or existing pairs.
        self.tier_count_spin.setValue(len(self.tier_rows) + 1)
        combo = self.tier_rows[-1]["combo"]
        combo.setCurrentIndex(combo.findData(level))
        self._refresh_bar_normalization_controls()
        self.schedule_preview()

    def _bar_normalization_level_changed(self):
        if self._loading_lists:
            return
        self.bar_normalization.update(level=str(self.bar_norm_level_combo.currentData() or ""), reference="")
        self._refresh_bar_normalization_controls()
        self.schedule_preview()

    def _bar_normalization_changed(self):
        if self._loading_lists:
            return
        self.bar_normalization.update(enabled=self.bar_normalize_check.isChecked(),
                                      reference=str(self.bar_norm_reference_combo.currentData() or ""))
        self._refresh_bar_normalization_controls()
        self.schedule_preview()

    def _refresh_bar_colour_controls(self):
        if not hasattr(self, "bar_colour_level_combo") or not hasattr(self, "tier_rows"):
            return
        self._refresh_bar_normalization_controls()
        tiers = self.tier_config()
        levels = [t["level"] for t in tiers]
        if not levels:
            return
        if self.bar_colour_level not in levels:
            self.bar_colour_level = "condition" if "condition" in levels else levels[0]
        self.bar_colour_level_combo.blockSignals(True)
        self.bar_colour_level_combo.clear()
        for tier in tiers:
            self.bar_colour_level_combo.addItem(tier["display_name"], tier["level"])
        self.bar_colour_level_combo.setCurrentIndex(self.bar_colour_level_combo.findData(self.bar_colour_level))
        self.bar_colour_level_combo.blockSignals(False)
        settings = self.level_settings.get(self.bar_colour_level, {})
        labels = list(settings.get("order", []))
        self.bar_colours = experiment_bars_backend.assign_colours(self.bar_colours, self.bar_colour_level, labels)
        while self.bar_colour_layout.count():
            item = self.bar_colour_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for label in labels:
            colour = self.bar_colours[self.bar_colour_level][label]
            row = QWidget()
            line = QHBoxLayout(row)
            line.setContentsMargins(8, 2, 2, 2)
            alias = str(settings.get("aliases", {}).get(label, label))
            text = QLabel(alias or "(blank)")
            text.setTextFormat(Qt.TextFormat.PlainText)
            text.setToolTip(f"Original label: {label}")
            line.addWidget(text, 1)
            button = QPushButton(colour)
            button.setFixedWidth(108)
            button.setToolTip(f"Choose the bar color for {label}")
            ink = "#ffffff" if QColor(colour).lightnessF() < .57 else "#15202b"
            button.setStyleSheet(f"background-color: {colour}; color: {ink}; border: 1px solid #c6cdd3; border-radius: 4px; padding: 5px;")
            button.clicked.connect(lambda checked=False, value=label: self.change_bar_colour(value))
            line.addWidget(button)
            self.bar_colour_layout.addWidget(row)
        if not labels:
            self.bar_colour_layout.addWidget(QLabel("Load measurement data to choose colors for each label."))
        self.bar_colour_layout.addStretch()

    def _bar_colour_level_changed(self):
        if self._loading_lists:
            return
        self.bar_colour_level = str(self.bar_colour_level_combo.currentData() or "condition")
        self._refresh_bar_colour_controls()
        self.schedule_preview()

    def change_bar_colour(self, label):
        colour = QColorDialog.getColor(QColor(self.bar_colours[self.bar_colour_level][label]), self,
                                       f"Bar color: {label}")
        if colour.isValid():
            self.bar_colours[self.bar_colour_level][label] = colour.name().upper()
            self._refresh_bar_colour_controls()
            self.schedule_preview()

    def save_bar_palette(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save reusable condition colors", "condition_colors.json", "Color palettes (*.json)")
        if path:
            try:
                if not path.lower().endswith(".json"):
                    path += ".json"
                experiment_bars_backend.save_palette(path, self.bar_palette_name.text(), self.bar_colours, self.bar_colour_level)
                self.bar_palette_status.setText(f"Saved palette: {path}")
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Could not save palette", str(exc))

    def apply_bar_palette_file(self, path):
        # Parse and validate fully before touching current settings. Only colors change.
        payload = experiment_bars_backend.load_palette(path)
        merged = copy.deepcopy(self.bar_colours)
        for level, mapping in payload["colors"].items():
            merged.setdefault(level, {}).update(mapping)
        self.bar_colours = merged
        available = self._tier_levels()
        if payload["color_level"] in available:
            self.bar_colour_level = payload["color_level"]
        self.bar_palette_name.setText(payload["name"])
        self._refresh_bar_colour_controls()
        note = "" if payload["color_level"] in available else " Add the saved palette level to Hierarchy to use it."
        self.bar_palette_status.setText(f"Loaded {payload['name']}. Matching original labels keep their saved colors." + note)
        self.schedule_preview()

    def load_bar_palette(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load reusable condition colors", "", "Color palettes (*.json)")
        if path:
            try:
                self.apply_bar_palette_file(path)
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Could not load palette", str(exc))

    def _refresh_experiment_styles(self, styles):
        previous = self.experiment_style_combo.currentData()
        self._resolved_experiment_styles = styles
        self.experiment_style_combo.blockSignals(True)
        self.experiment_style_combo.clear()
        for identity in styles:
            if identity:
                self.experiment_style_combo.addItem(identity, identity)
        index = self.experiment_style_combo.findData(previous)
        self.experiment_style_combo.setCurrentIndex(max(0, index))
        self.experiment_style_combo.blockSignals(False)
        self._select_experiment_style()

    def _select_experiment_style(self):
        identity = self.experiment_style_combo.currentData()
        colour, marker = getattr(self, "_resolved_experiment_styles", {}).get(identity, ("#0072B2", "o"))
        self.experiment_colour_button.setStyleSheet(f"QPushButton {{ border: 3px solid {colour}; }}")
        self.experiment_marker_combo.blockSignals(True)
        self.experiment_marker_combo.setCurrentIndex(self.experiment_marker_combo.findData(marker))
        self.experiment_marker_combo.blockSignals(False)

    def change_experiment_colour(self):
        identity = self.experiment_style_combo.currentData()
        if not identity:
            return
        current = self._resolved_experiment_styles[identity][0]
        colour = QColorDialog.getColor(QColor(current), self, f"Colour for {identity}")
        if colour.isValid():
            self.experiment_style_overrides.setdefault(identity, {})["colour"] = colour.name()
            self.schedule_preview()

    def change_experiment_marker(self):
        identity = self.experiment_style_combo.currentData()
        if identity:
            self.experiment_style_overrides.setdefault(identity, {})["marker"] = self.experiment_marker_combo.currentData()
            self.schedule_preview()

    def reset_experiment_styles(self):
        self.experiment_style_overrides = {}
        self.schedule_preview()

    def _create_comparisons_controls(self):
        group = QGroupBox("Experiment-level Comparisons")
        layout = QVBoxLayout(group)
        self.statistics_enabled = QCheckBox("Enable statistical comparisons")
        self.statistics_enabled.setChecked(False)
        self.statistics_enabled.toggled.connect(self.schedule_preview)
        layout.addWidget(self.statistics_enabled)
        hint = QLabel("Replicate IDs identify independent preparations. In paired mode, the same "
                      "ID must identify the matched experiment in both columns. Objects and time "
                      "points are not additional independent experiments.")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.statistics_combos = {}
        for key, label, choices in (
            ("method", "Test", [("Paired t-test (matched experiments)", "paired"),
                                ("Welch t-test (independent groups)", "welch")]),
            ("correction", "Multiplicity", [("Holm — selected comparison family", "holm"),
                                            ("None — unadjusted P values", "none")]),
            ("scale", "Test scale", [("Raw experiment means", "raw"),
                                     ("Log2 of experiment means", "log2_means")]),
            ("annotation", "Labels", [("Significance stars", "stars"), ("Exact P values", "pvalue")]),
        ):
            row = QHBoxLayout(); row.addWidget(QLabel(label + ":"))
            combo = QComboBox()
            for text, value in choices:
                combo.addItem(text, value)
            combo.currentIndexChanged.connect(self.schedule_preview)
            self.statistics_combos[key] = combo
            row.addWidget(combo); layout.addLayout(row)
        self.show_stat_annotations = QCheckBox("Show comparison brackets")
        self.show_stat_annotations.setChecked(True)
        self.show_stat_annotations.setToolTip("Hiding brackets does not remove tests from the correction family.")
        self.show_stat_annotations.toggled.connect(self.schedule_preview)
        layout.addWidget(self.show_stat_annotations)
        spacing = QHBoxLayout(); spacing.addWidget(QLabel("Bracket spacing:"))
        self.bracket_spacing = QDoubleSpinBox()
        self.bracket_spacing.setRange(.05, .3); self.bracket_spacing.setSingleStep(.01)
        self.bracket_spacing.setValue(.09)
        self.bracket_spacing.valueChanged.connect(self.schedule_preview)
        spacing.addWidget(self.bracket_spacing); layout.addLayout(spacing)
        refresh = QPushButton("Refresh available hierarchy columns")
        refresh.clicked.connect(self.refresh_comparison_columns)
        layout.addWidget(refresh)
        self.comparison_a = QComboBox(); self.comparison_b = QComboBox()
        for label, combo in (("Column A", self.comparison_a), ("Column B", self.comparison_b)):
            layout.addWidget(QLabel(label)); layout.addWidget(combo)
        add = QPushButton("Add selected comparison")
        add.clicked.connect(self.add_comparison)
        layout.addWidget(add)
        self.comparison_list = QListWidget()
        self.comparison_list.setMinimumHeight(150)
        self.comparison_list.setToolTip("Tick to show the bracket. Every listed comparison stays in the family, even unticked.")
        self.comparison_list.itemChanged.connect(self._comparison_visibility_changed)
        layout.addWidget(self.comparison_list)
        remove = QPushButton("Remove selected comparison from family")
        remove.clicked.connect(self.remove_comparison)
        layout.addWidget(remove)
        self.statistics_status = QLabel("Add the planned comparisons. Tests use experiment means after the current QC filters.")
        self.statistics_status.setWordWrap(True)
        layout.addWidget(self.statistics_status)
        note = QLabel("Comparisons are two-sided. Display limits and point subsampling do not change tests. "
                      "A joint treatment-by-time model is not calculated by these pairwise comparisons.")
        note.setWordWrap(True); layout.addWidget(note)
        return group

    def statistics_config(self):
        return dict(enabled=self.statistics_enabled.isChecked(),
                    **{key: combo.currentData() for key, combo in self.statistics_combos.items()},
                    show_annotations=self.show_stat_annotations.isChecked(),
                    bracket_spacing=float(self.bracket_spacing.value()),
                    comparisons=copy.deepcopy(self.comparison_pairs))

    def apply_statistics_config(self, config):
        options = statistics_options({"statistics": config or {}})
        self.statistics_enabled.setChecked(bool(options["enabled"]))
        for key, combo in self.statistics_combos.items():
            combo.setCurrentIndex(combo.findData(options[key]))
        self.show_stat_annotations.setChecked(bool(options["show_annotations"]))
        self.bracket_spacing.setValue(float(options["bracket_spacing"]))
        self.comparison_pairs = copy.deepcopy(options["comparisons"])
        self._populate_comparison_list()

    def _populate_comparison_list(self):
        self.comparison_list.blockSignals(True)
        self.comparison_list.clear()
        config = {"tiers": self.tier_config(), "levels": self.level_settings}
        alias = summary_backend._alias_fn(config)
        tiers = summary_backend.tier_levels(config)
        for index, pair in enumerate(self.comparison_pairs):
            a, b, error = resolve_pair(pair, config)
            def label(values):
                if error:
                    return " | ".join(values)
                return " | ".join(alias(tier["level"], value) for tier, value in zip(tiers, values))
            item = QListWidgetItem(label(a) + "  ↔  " + label(b) + (" [reselect: hierarchy changed]" if error else ""))
            item.setData(Qt.ItemDataRole.UserRole, index)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if pair.get("show", True) else Qt.CheckState.Unchecked)
            self.comparison_list.addItem(item)
        self.comparison_list.blockSignals(False)

    def refresh_comparison_columns(self):
        try:
            config, _, _, metric, _, rows = self._build_records()
            values = self._collect_preview_values(rows, metric)
            columns, _ = summary_backend._distribution_groups(values, config)
            self._set_comparison_columns(columns)
            self.statistics_status.setText(f"{len(columns)} hierarchy columns available. Select a pair and add it.")
        except Exception as exc:
            self.statistics_status.setText(str(exc))

    def _set_comparison_columns(self, columns):
        self._comparison_levels = [t["level"] for t in self.tier_config()]
        self._populate_comparison_list()
        for combo in (self.comparison_a, self.comparison_b):
            previous = combo.currentData()
            combo.clear()
            for column in columns:
                combo.addItem(" | ".join(column["display"]), list(column["values"]))
            if previous is not None:
                for index in range(combo.count()):
                    if combo.itemData(index) == previous:
                        combo.setCurrentIndex(index); break
        if self.comparison_a.currentData() == self.comparison_b.currentData() and self.comparison_b.count() > 1:
            self.comparison_b.setCurrentIndex(1)

    def add_comparison(self):
        levels = [t["level"] for t in self.tier_config()]
        if levels != getattr(self, "_comparison_levels", []):
            self.refresh_comparison_columns()
            self.statistics_status.setText("Columns refreshed after hierarchy change; select the pair to add.")
            return
        a, b = self.comparison_a.currentData(), self.comparison_b.currentData()
        if not a or not b or a == b:
            self.statistics_status.setText("Select two different hierarchy columns."); return
        if any({resolve_pair(p, {"tiers": self.tier_config()})[0],
                resolve_pair(p, {"tiers": self.tier_config()})[1]} == {tuple(a), tuple(b)}
               for p in self.comparison_pairs):
            self.statistics_status.setText("That comparison is already in the family."); return
        self.comparison_pairs.append(dict(a=list(a), b=list(b), levels=levels, show=True))
        self.statistics_enabled.setChecked(True)
        self._populate_comparison_list()
        self.schedule_preview()

    def remove_comparison(self):
        row = self.comparison_list.currentRow()
        if row >= 0:
            self.comparison_pairs.pop(row)
            self._populate_comparison_list()
            self.schedule_preview()

    def _comparison_visibility_changed(self, item):
        self.comparison_pairs[item.data(Qt.ItemDataRole.UserRole)]["show"] = item.checkState() == Qt.CheckState.Checked
        self.schedule_preview()

    def import_replicate_data(self):
        from vesicle_replicate_import_gui import ReplicateImportDialog
        try:
            dialog = ReplicateImportDialog(self, self.build_plot_config())
            dialog.exec()
        except Exception as exc:
            QMessageBox.warning(self, "Cannot open replicate importer", str(exc))

    def combine_reviewed_runs(self):
        from vesicle_combine_gui import CombineDialog
        dialog = CombineDialog(self, self.csv_dir_edit.text().strip(),
                [self.metric_combo.itemText(i).split()[0] for i in range(self.metric_combo.count())],
                self._current_metric(), self.signal_channel_combo.currentData() or "",
                self.require_qc_pass.isChecked(), self.allow_qc_flags.text().split())
        try:
            if dialog.exec() and dialog.project:
                self.open_combined_project(dialog.project, dialog.axis.currentData(),
                                           dialog.metric.currentText(), dialog.ch.currentData())
        finally:
            # A parent-owned dialog otherwise keeps all loaded source rows and
            # its plot alive every time this workflow is reopened.
            dialog.deleteLater()

    def browse_combined_project(self):
        from vesicle_combine import PROJECT
        filename, _ = QFileDialog.getOpenFileName(self, "Open combined plotting project", "",
                                                   f"Combined plotting project ({PROJECT})")
        if filename:
            self.open_combined_project(Path(filename))

    def open_combined_project(self, path, axis=None, metric=None, channel=None):
        from vesicle_combine import get_json, PROJECT, read_snapshot
        try:
            path = Path(path)
            if path.name != PROJECT:
                raise ValueError("Choose combined_project.json.")
            read_snapshot(path.parent)
            audit = get_json(path)
            saved = path.parent / "step6_plot_hierarchy.json"
            config = summary_backend.load_plot_config(saved) if saved.is_file() else copy.deepcopy(self._new_project_config)
            if not saved.is_file():
                config["level_names"] = audit["level_names"]
                initial = audit.get("preview", {})
                axis = axis or initial.get("group_by") or "subcondition"
                config["tiers"] = [dict(level=axis, display_name=audit["level_names"][axis])]
                config["experiment_bars"]["color_level"] = axis
                config["analysis"].update(require_qc=initial.get("require_qc",self.require_qc_pass.isChecked()),
                                           allow_qc_flags=initial.get("allow_qc_flags",self.allow_qc_flags.text().split()),
                                           metric=metric or initial.get("metric") or self._current_metric(),
                                           signal_channel=channel or initial.get("signal_channel") or "")
                config["preview_target"] = "experiment_bars"
                config["export"]["experiment_bars"] = True
            self.csv_dir_edit.setText(str(path.parent))
            self._cached_rows = None
            self.refresh_signal_channels(config["analysis"].get("signal_channel", ""))
            if not saved.is_file() and not config["analysis"].get("signal_channel"):
                config["analysis"]["signal_channel"] = self.signal_channel_combo.currentData() or ""
            self.apply_plot_config(config)
            self.reload_hierarchy_data()
        except (KeyError, OSError, ValueError, TypeError, AttributeError, OverflowError) as exc:
            QMessageBox.warning(self, "Cannot open combined project", str(exc))

    def browse_csv_dir(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Select CSV Directory")
        if dir_path:
            if (Path(dir_path) / "combined_project.json").is_file():
                self.open_combined_project(Path(dir_path) / "combined_project.json")
                return
            self.csv_dir_edit.setText(dir_path)
            self.refresh_signal_channels()
            self.reload_hierarchy_data()

    # ------------------------------------------------------------------
    # Figure hierarchy (Step 6)
    # ------------------------------------------------------------------

    #: Fallback chains for the ORIGINAL hierarchy value of each level. Labels and
    #: colours are keyed on these, so renaming a group in Step 4 changes the
    #: default label without discarding the styling already chosen here.
    ORIGINAL_COLUMNS = {
        "condition": ("original_condition", "condition"),
        "condition_2": ("condition_2",),
        "timepoint": ("timepoint",),
        "subcondition": ("subcondition", "datapoint"),
        "sub_2": ("subsubcondition",),
        "sub_3": ("subsubsubcondition",),
        "replicate": ("replicate",),
    }
    #: Fallback chains for the Step 4 output value, used to seed default labels.
    DISPLAY_COLUMNS = {
        "condition": ("analysis_condition", "original_condition", "condition"),
        "condition_2": ("analysis_condition_2", "condition_2"),
        "timepoint": ("analysis_timepoint", "timepoint"),
        "subcondition": ("analysis_subcondition", "subcondition", "datapoint"),
        "sub_2": ("analysis_subsubcondition", "subsubcondition"),
        "sub_3": ("analysis_subsubsubcondition", "subsubsubcondition"),
        "replicate": ("replicate",),
    }
    LEGEND_COLOURS = (
        "#2a78d6", "#eb6834", "#1baf7a", "#eda100",
        "#e87ba4", "#008300", "#4a3aa7", "#e34948",
    )
    ORIGINAL_ROLE = Qt.ItemDataRole.UserRole + 1
    COLOUR_ROLE = Qt.ItemDataRole.UserRole + 2

    @staticmethod
    def _list_items(widget):
        return [widget.item(i).text() for i in range(widget.count())]

    @staticmethod
    def _set_list_items(widget, values):
        widget.clear()
        for value in values:
            widget.addItem(str(value))

    @staticmethod
    def _first_value(row, columns):
        for column in columns:
            value = str(row.get(column, "") or "").strip()
            if value:
                return value
        return ""

    # ---- the x-axis label table --------------------------------------

    def _rebuild_tier_rows(self):
        """Create one level-picker + display-name pair per table row."""
        wanted = self.tier_count_spin.value()
        self._loading_lists = True
        try:
            while len(self.tier_rows) > wanted:
                row = self.tier_rows.pop()
                for widget in (row["label"], row["combo"], row["name"]):
                    widget.setParent(None)
                    widget.deleteLater()
                self.tier_rows_layout.removeItem(row["layout"])
                row["layout"].deleteLater()
            while len(self.tier_rows) < wanted:
                index = len(self.tier_rows)
                layout = QHBoxLayout()
                caption = QLabel(f"Row {index + 1}:")
                caption.setMinimumWidth(52)
                layout.addWidget(caption)
                combo = QComboBox()
                for level in GROUPING_LEVEL_KEYS:
                    combo.addItem(self.figure_level_names[level], level)
                default = GROUPING_LEVEL_KEYS[min(index, len(GROUPING_LEVEL_KEYS) - 1)]
                combo.setCurrentIndex(max(0, combo.findData(default)))
                combo.currentIndexChanged.connect(self._tier_changed)
                layout.addWidget(combo, 1)
                name = QLineEdit()
                name.setPlaceholderText("name shown on the figure")
                name.textChanged.connect(self._tier_name_changed)
                layout.addWidget(name, 1)
                self.tier_rows_layout.addLayout(layout)
                self.tier_rows.append(
                    {"layout": layout, "label": caption, "combo": combo, "name": name}
                )
            self._apply_default_tier_selection()
        finally:
            self._loading_lists = False
        self._populate_level_combo()
        self._populate_level_list()
        self._populate_colour_list()
        self.schedule_preview()

    def _apply_default_tier_selection(self):
        """Give each row a distinct level and a sensible default display name."""
        used = []
        for row in self.tier_rows:
            level = str(row["combo"].currentData() or "")
            if level in used:
                spare = [key for key in GROUPING_LEVEL_KEYS if key not in used]
                if spare:
                    level = spare[0]
                    row["combo"].blockSignals(True)
                    row["combo"].setCurrentIndex(row["combo"].findData(level))
                    row["combo"].blockSignals(False)
            used.append(level)
            if not row["name"].text().strip():
                row["name"].blockSignals(True)
                row["name"].setText(self.figure_level_names.get(level, level))
                row["name"].blockSignals(False)

    def _tier_count_changed(self):
        self._rebuild_tier_rows()

    def _tier_changed(self):
        """A row now points at a different level: rename it and recolour."""
        if self._loading_lists:
            return
        self._loading_lists = True
        try:
            for row in self.tier_rows:
                level = str(row["combo"].currentData() or "")
                previous = row.get("level")
                if previous != level:
                    row["level"] = level
                    row["name"].blockSignals(True)
                    row["name"].setText(self.figure_level_names.get(level, level))
                    row["name"].blockSignals(False)
            self._apply_default_tier_selection()
        finally:
            self._loading_lists = False
        self._populate_level_combo()
        self._populate_level_list()
        self._populate_colour_list()
        self.schedule_preview()

    def _tier_name_changed(self):
        if self._loading_lists:
            return
        self.schedule_preview()

    def tier_config(self):
        """The table rows as the plot config wants them, innermost row first."""
        tiers = []
        for index, row in enumerate(self.tier_rows):
            level = str(row["combo"].currentData() or "")
            if not level:
                continue
            name = row["name"].text().strip() or self.figure_level_names.get(level, level)
            tiers.append({"level": level, "display_name": name})
        return tiers

    def colour_level(self):
        tiers = self.tier_config()
        return tiers[0]["level"] if tiers else GROUPING_LEVEL_KEYS[0]

    def _tier_levels(self):
        return [tier["level"] for tier in self.tier_config()]

    # ---- reading the data --------------------------------------------

    def _read_branches(self):
        """Read unique (original, display) hierarchy branches from the CSVs."""
        directory = Path(self.csv_dir_edit.text().strip())
        branches = {}
        if not directory.is_dir():
            return branches
        if (directory / "combined_project.json").exists() or (directory / "combined_measurements.csv").exists():
            try:
                rows, _ = self._load_rows()
            except (OSError, ValueError):
                return branches
            for row in rows:
                original = tuple(self._first_value(row, self.ORIGINAL_COLUMNS[k]) for k in GROUPING_LEVEL_KEYS)
                display = tuple(self._first_value(row, self.DISPLAY_COLUMNS[k]) for k in GROUPING_LEVEL_KEYS)
                branches.setdefault(original, display)
            return branches
        for path in directory.glob("*.csv"):
            name = path.name.casefold()
            if name.startswith(("analysis_summary_", "ratio_summary_")) or name.endswith(
                "_per_image.csv"
            ):
                continue
            try:
                with path.open("r", newline="", encoding="utf-8-sig") as handle:
                    for row in csv.DictReader(handle):
                        original = tuple(
                            self._first_value(row, self.ORIGINAL_COLUMNS[level])
                            for level in GROUPING_LEVEL_KEYS
                        )
                        if not original[0]:
                            continue
                        display = tuple(
                            self._first_value(row, self.DISPLAY_COLUMNS[level])
                            for level in GROUPING_LEVEL_KEYS
                        )
                        branches.setdefault(original, display)
            except OSError:
                continue
        return branches

    def _level_alias(self, level, value):
        return self.level_settings.get(level, {}).get("aliases", {}).get(value, value)

    def refresh_order_lists(self, preserve=True):
        """Rebuild the level and colour lists from the measurement CSVs.

        Names, colours and ordering are keyed on the original hierarchy values,
        so they survive both a refresh and a Step 4 relabel; only genuinely new
        values are appended.
        """
        self.hierarchy_branches = self._read_branches()

        index = {level: i for i, level in enumerate(GROUPING_LEVEL_KEYS)}
        for level in GROUPING_LEVEL_KEYS:
            settings = self.level_settings.setdefault(level, {"aliases": {}, "order": []})
            values = []
            for original, display in self.hierarchy_branches.items():
                value = original[index[level]]
                if not value or value in values:
                    continue
                values.append(value)
                default = display[index[level]] or value
                if level == "replicate":
                    default = f"rep{value}"
                settings["aliases"].setdefault(value, default)
            kept = [v for v in settings["order"] if v in values] if preserve else []
            added = natural_sorted_values(v for v in values if v not in kept)
            settings["order"] = kept + added

        self._populate_level_combo()
        self._populate_level_list()
        self._populate_colour_list()

    def reload_hierarchy_data(self):
        """Re-read the CSVs, then redraw. The only step that touches the disk."""
        self.refresh_order_lists(preserve=True)
        self._cached_rows = None
        self.refresh_metric_availability()
        self.update_preview()

    def refresh_metric_availability(self,*args):
        from vesicle_metric_picker import update_picker
        directory=self.csv_dir_edit.text().strip()
        if not directory:return
        try:rows,fields=self._load_rows()
        except (OSError,ValueError):rows,fields=[],[]
        try:settings=json.loads((Path(directory)/'measurement_provenance.json').read_text(encoding='utf-8')).get('settings',{})
        except (ValueError,OSError):settings={}
        update_picker(self.metric_combo,rows,fields,self.signal_channel_combo.currentData() or '',settings)

    def _populate_level_combo(self):
        current = self.level_edit_combo.currentData()
        self.level_edit_combo.blockSignals(True)
        self.level_edit_combo.clear()
        for level in GROUPING_LEVEL_KEYS:
            if self.level_settings.get(level, {}).get("order"):
                self.level_edit_combo.addItem(self.figure_level_names[level], level)
        if current is not None:
            found = self.level_edit_combo.findData(current)
            if found >= 0:
                self.level_edit_combo.setCurrentIndex(found)
        self.level_edit_combo.blockSignals(False)

    def _current_edit_level(self):
        return str(self.level_edit_combo.currentData() or self.colour_level())

    def _populate_level_list(self):
        level = self._current_edit_level()
        settings = self.level_settings.get(level, {"aliases": {}, "order": []})
        self._loading_lists = True
        try:
            self.condition_order_list.clear()
            for value in settings["order"]:
                item = QListWidgetItem(str(settings["aliases"].get(value, value)))
                item.setData(self.ORIGINAL_ROLE, value)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
                item.setToolTip(f"Original value: {value}")
                self.condition_order_list.addItem(item)
        finally:
            self._loading_lists = False

    def _populate_colour_list(self):
        self._refresh_bar_colour_controls()
        """Colours belong to row 1 of the label table, one entry per value."""
        level = self.colour_level()
        settings = self.level_settings.get(level, {"aliases": {}, "order": []})
        self._loading_lists = True
        try:
            self.datapoint_order_list.clear()
            for position, value in enumerate(settings["order"]):
                label = str(settings["aliases"].get(value, value))
                colour = self.legend_colours.get(value) or self.LEGEND_COLOURS[
                    position % len(self.LEGEND_COLOURS)
                ]
                item = QListWidgetItem(label)
                item.setData(self.ORIGINAL_ROLE, value)
                item.setData(self.COLOUR_ROLE, colour)
                item.setForeground(QColor(colour))
                font = item.font()
                font.setBold(True)
                item.setFont(font)
                item.setToolTip(f"{self.figure_level_names.get(level, level)}: {value}")
                self.datapoint_order_list.addItem(item)
                self.legend_colours[value] = colour
        finally:
            self._loading_lists = False

    def _level_item_renamed(self, item):
        if self._loading_lists:
            return
        level = self._current_edit_level()
        original = item.data(self.ORIGINAL_ROLE)
        if original is None:
            return
        text = item.text().strip() or str(original)
        self.level_settings.setdefault(level, {"aliases": {}, "order": []})
        self.level_settings[level]["aliases"][original] = text
        self._populate_colour_list()
        self.schedule_preview()

    def _level_rows_moved(self, *args):
        if self._loading_lists:
            return
        level = self._current_edit_level()
        order = [
            self.condition_order_list.item(i).data(self.ORIGINAL_ROLE)
            for i in range(self.condition_order_list.count())
        ]
        self.level_settings.setdefault(level, {"aliases": {}, "order": []})
        self.level_settings[level]["order"] = [v for v in order if v is not None]
        self._populate_colour_list()
        self.schedule_preview()

    def _level_selection_changed(self):
        self._populate_level_list()

    def set_series_colour(self):
        item = self.datapoint_order_list.currentItem()
        if item is None:
            QMessageBox.information(self, "Set Colour", "Select a value first.")
            return
        current = QColor(str(item.data(self.COLOUR_ROLE) or "#2a78d6"))
        chosen = QColorDialog.getColor(current, self, "Bar colour")
        if not chosen.isValid():
            return
        item.setData(self.COLOUR_ROLE, chosen.name())
        item.setForeground(chosen)
        original = item.data(self.ORIGINAL_ROLE)
        if original is not None:
            self.legend_colours[original] = chosen.name()
        self.schedule_preview()

    def reset_colours(self):
        self.legend_colours = {}
        self._populate_colour_list()
        self.schedule_preview()

    def sort_order_lists(self):
        level = self._current_edit_level()
        settings = self.level_settings.setdefault(level, {"aliases": {}, "order": []})
        settings["order"] = natural_sorted_values(settings["order"])
        self._populate_level_list()
        self._populate_colour_list()
        self.schedule_preview()

    def reverse_order_lists(self):
        level = self._current_edit_level()
        settings = self.level_settings.setdefault(level, {"aliases": {}, "order": []})
        settings["order"] = list(reversed(settings["order"]))
        self._populate_level_list()
        self._populate_colour_list()
        self.schedule_preview()

    def reset_series_style(self):
        """Discard hand-typed names, returning to the Step 4 labels."""
        for settings in self.level_settings.values():
            settings["aliases"] = {}
        self.refresh_order_lists(preserve=False)
        self.schedule_preview()

    # ---- the plot configuration ---------------------------------------

    @staticmethod
    def _optional_number(text):
        """Parse a blank-means-auto numeric box. Rubbish reads as blank."""
        text = str(text).strip()
        if not text:
            return None
        try:
            value = float(text)
        except ValueError:
            return None
        return value if math.isfinite(value) else None

    def distribution_options(self):
        """The distribution figure's own settings, as the backend expects them."""
        return {
            **{key: check.isChecked() for key, check in self.distribution_elements.items()},
            **{key: float(spin.value()) for key, spin in self.distribution_extra_spins.items()},
            "point_jitter": float(getattr(self, "_point_jitter", .90)),
            "log_scale": self.distribution_log_scale.isChecked(),
            "y_min": self._optional_number(self.distribution_y_min.text()),
            "y_max": self._optional_number(self.distribution_y_max.text()),
            "show_violin": self.distribution_elements["show_violin"].isChecked(),
            "show_box": self.distribution_elements["show_box"].isChecked(),
            "show_points": self.distribution_elements["show_points"].isChecked(),
            "show_threshold": self.distribution_elements["show_threshold"].isChecked(),
            "violin_width": float(self.distribution_violin_width.value()),
            "violin_alpha": float(self.distribution_violin_alpha.value()),
            "box_width": float(self.distribution_box_width.value()),
            "point_size": float(self.distribution_point_size.value()),
            "point_alpha": float(self.distribution_point_alpha.value()),
            "max_points": int(self.distribution_max_points.value()),
        }

    def apply_distribution_options(self, options):
        """Restore the distribution settings from a saved config.

        Missing settings use the new SuperPlot defaults; explicit settings from
        older configurations remain available.
        """
        resolved = dict(summary_backend.DISTRIBUTION_DEFAULTS)
        for key, value in (options or {}).items():
            if key in resolved:
                resolved[key] = value

        def _text(value):
            return "" if value in (None, "") else f"{float(value):g}"

        self.distribution_log_scale.setChecked(bool(resolved["log_scale"]))
        self.distribution_y_min.setText(_text(resolved["y_min"]))
        self.distribution_y_max.setText(_text(resolved["y_max"]))
        for key, check in self.distribution_elements.items():
            check.setChecked(bool(resolved[key]))
        for key, spin in self.distribution_extra_spins.items():
            spin.setValue(float(resolved[key]))
        self._point_jitter = float(resolved["point_jitter"])
        for widget, key in (
            (self.distribution_violin_width, "violin_width"),
            (self.distribution_violin_alpha, "violin_alpha"),
            (self.distribution_box_width, "box_width"),
            (self.distribution_point_size, "point_size"),
            (self.distribution_point_alpha, "point_alpha"),
        ):
            try:
                widget.setValue(float(resolved[key]))
            except (TypeError, ValueError):
                widget.setValue(float(summary_backend.DISTRIBUTION_DEFAULTS[key]))
        try:
            self.distribution_max_points.setValue(int(resolved["max_points"]))
        except (TypeError, ValueError):
            self.distribution_max_points.setValue(
                int(summary_backend.DISTRIBUTION_DEFAULTS["max_points"]))

    def build_plot_config(self):
        """Serialise the figure, keyed on ORIGINAL hierarchy values."""
        tiers = self.tier_config()
        colour_key = self.colour_level()
        colour_settings = self.level_settings.get(colour_key, {"aliases": {}, "order": []})
        colours = {}
        for value, colour in self.legend_colours.items():
            label = str(colour_settings.get("aliases", {}).get(value, value))
            colours[label] = colour
        y_max = self.y_max_edit.text().strip()
        try:
            y_max_value = float(y_max) if y_max else None
        except ValueError:
            y_max_value = None
        return {
            "distribution": self.distribution_options(),
            "experiment_bars": {"color_level": self.bar_colour_level,
                                "colors": copy.deepcopy(self.bar_colours),
                                "palette_name": self.bar_palette_name.text(),
                                "error": self.bar_error_combo.currentData(), **self.bar_display.settings(),
                                "normalization": copy.deepcopy(self.bar_normalization)},
            "preview_target": self.preview_target(),
            "statistics": self.statistics_config(),
            "plot_config_version": 8,
            "experiment_styles": copy.deepcopy(self.experiment_style_overrides),
            "experiment_order": list(dict.fromkeys(self.saved_experiment_order + sorted({
                summary_backend.analysis_replicate_id(row)
                for row in (self._cached_rows or []) if summary_backend.analysis_replicate_id(row)}, key=natural_key))),
            "save_bar_figure": self.save_bar_figure.isChecked(),
            "export": {"formats": [k for k, v in self.format_checks.items() if v.isChecked()],
                       "distribution": self.plot_distribution.isChecked(), "ecdf": self.plot_ecdf.isChecked(),
                       "experiment_bars": self.plot_experiment_bars.isChecked()},
            "analysis": {"hierarchy_selection": copy.deepcopy(self.hierarchy_selection),
                         "selection_scope": "plots_and_associated_statistics_exports",
                         "selected_replicates": self.selected_replicates, "metric": self._current_metric(), "signal_channel": self.signal_channel_combo.currentData() or "",
                         "require_qc": self.require_qc_pass.isChecked(),
                         "allow_qc_flags": self.allow_qc_flags.text().split(),
                         "exclude_images": self._excluded_images(),
                         "threshold": self._current_threshold(), "direction": self._direction(),
                         "manual_threshold_text": self.threshold_edit.text(),
                         "use_control_threshold": self.use_control_threshold.isChecked(),
                         "control_condition": self.control_condition.text().strip(),
                         "control_percentile": self.control_percentile.value()},
            "tiers": tiers,
            "level_names": dict(self.figure_level_names),
            "levels": {
                level: {
                    "aliases": dict(settings.get("aliases", {})),
                    "order": list(settings.get("order", [])),
                }
                for level, settings in self.level_settings.items()
            },
            "colours": colours,
            "title": self.title_edit.text().strip(),
            "x_label": self.x_label_edit.text().strip(),
            "y_label": self.y_label_edit.text().strip(),
            "distribution_y_label": self.distribution_y_label_edit.text().strip(),
            "show_legend": self.show_legend.isChecked(),
            "legend_title": self.legend_title_edit.text().strip(),
            "figure": {
                "font_family": self.figure_font_family.currentText(),
                "width_in": float(self.fig_width_spin.value()),
                "height_in": float(self.fig_height_spin.value()),
                "base_font": float(self.base_font_spin.value()),
                "bar_width_in": float(self.bar_width_spin.value()),
                "dpi": int(self.dpi_spin.value()),
                "y_scale": str(self.y_scale_combo.currentData() or "percent"),
                "y_max": y_max_value,
                "show_value_labels": self.show_value_labels.isChecked(),
                "show_error_bars": self.show_error_bars.isChecked(),
                "show_replicate_points": self.show_replicate_points.isChecked(),
                "shrink_table_text": self.shrink_table_text.isChecked(),
                # 0 means "follow the base font"; the backend resolves it.
                "fonts": {role: float(spin.value())
                          for role, spin in self.font_spins.items()},
            },
            # Kept so a v2 config written by an earlier build still round-trips.
            "x_axis_level": tiers[-1]["level"] if tiers else "condition",
            "legend_entries": [],
        }

    def apply_plot_config(self, config):
        """Restore a saved figure configuration."""
        if not config:
            return
        self._loading_lists = True
        try:
            self.figure_level_names = normalise_level_names(config.get("level_names"))
            self.level_settings = {
                key: {
                    "aliases": dict(value.get("aliases", {})),
                    "order": list(value.get("order", [])),
                }
                for key, value in (config.get("levels") or {}).items()
            }
            tiers = list(config.get("tiers") or [])
            if not tiers:
                # A v1/v2 config: the x-axis level becomes the outer row and the
                # remaining levels that carry data become inner rows.
                x_level = str(config.get("x_axis_level", "condition"))
                inner = [
                    level for level in GROUPING_LEVEL_KEYS
                    if level != x_level and self.level_settings.get(level, {}).get("order")
                ]
                tiers = [{"level": level} for level in inner[:1]]
                tiers.append({"level": x_level})
            self.tier_count_spin.blockSignals(True)
            self.tier_count_spin.setValue(max(1, min(len(GROUPING_LEVEL_KEYS), len(tiers))))
            self.tier_count_spin.blockSignals(False)
        finally:
            self._loading_lists = False

        self._rebuild_tier_rows()
        self._loading_lists = True
        try:
            for row, tier in zip(self.tier_rows, tiers):
                level = str(tier.get("level", "") or "")
                found = row["combo"].findData(level)
                if found >= 0:
                    row["combo"].setCurrentIndex(found)
                row["level"] = level
                row["name"].setText(
                    str(tier.get("display_name", "") or self.figure_level_names.get(level, level))
                )

            figure = config.get("figure") or {}
            self.title_edit.setText(str(config.get("title", "") or ""))
            self.x_label_edit.setText(str(config.get("x_label", "") or ""))
            self.y_label_edit.setText(str(config.get("y_label", "") or ""))
            self.distribution_y_label_edit.setText(
                str(config.get("distribution_y_label", "") or ""))
            self.apply_distribution_options(config.get("distribution"))
            block = config.get("experiment_bars") or {}
            self.bar_display.restore(config)
            # Validate before applying palette state; old configurations keep sensible defaults.
            self.bar_normalization = dict(enabled=False, level="condition", reference="")
            self.bar_normalization.update(block.get("normalization") or {})
            ref = self.bar_normalization.get("reference")
            self.bar_normalization["reference"] = "" if ref is None else str(ref)
            self.bar_colours = experiment_bars_backend.validate_colours(block.get("colors", {}))
            self.bar_colour_level = block.get("color_level") or "condition"
            self.bar_palette_name.setText(str(block.get("palette_name") or "Condition colors"))
            self.bar_error_combo.setCurrentIndex(max(0, self.bar_error_combo.findData(block.get("error", "sd"))))
            self.preview_target_combo.blockSignals(True)
            self.preview_target_combo.setCurrentIndex(max(0, self.preview_target_combo.findData(config.get("preview_target", "distribution"))))
            self.preview_target_combo.blockSignals(False)
            self._sync_figure_editor()
            self.apply_statistics_config(config.get("statistics"))
            self.experiment_style_overrides = copy.deepcopy(config.get("experiment_styles") or {})
            self.saved_experiment_order = list(config.get("experiment_order") or [])
            self.save_bar_figure.setChecked(bool(config.get("save_bar_figure", False)))
            export = config.get("export") or {}
            if "formats" in export:
                for key, check in self.format_checks.items():
                    check.setChecked(key in export["formats"])
            self.plot_distribution.setChecked(bool(export.get("distribution", True)))
            self.plot_ecdf.setChecked(bool(export.get("ecdf", False)))
            self.plot_experiment_bars.setChecked(bool(export.get("experiment_bars", False)))
            self.figure_font_family.setCurrentText(str(figure.get("font_family") or "Arial"))
            analysis = config.get("analysis") or {}
            if analysis.get("metric"):
                wanted = str(analysis["metric"])
                index = self.metric_combo.findText(wanted, Qt.MatchFlag.MatchStartsWith)
                if index < 0:
                    self.metric_combo.addItem(wanted); index = self.metric_combo.count() - 1
                self.metric_combo.setCurrentIndex(index)
            if "signal_channel" in analysis:
                index = self.signal_channel_combo.findData(analysis["signal_channel"])
                if index >= 0:
                    self.signal_channel_combo.setCurrentIndex(index)
            from vesicle_data_selection import selection_from_analysis
            self.set_hierarchy_selection(selection_from_analysis(analysis))
            if "require_qc" in analysis:
                self.require_qc_pass.setChecked(bool(analysis["require_qc"]))
            if "allow_qc_flags" in analysis:
                self.allow_qc_flags.setText(" ".join(analysis["allow_qc_flags"]))
            if "exclude_images" in analysis:
                self.exclude_text.setPlainText("\n".join(analysis["exclude_images"]))
            if "manual_threshold_text" in analysis:
                self.threshold_edit.setText(str(analysis["manual_threshold_text"]))
            elif "threshold" in analysis:
                self.threshold_edit.setText(str(analysis["threshold"]))
            self.use_control_threshold.setChecked(bool(analysis.get("use_control_threshold",False)))
            self.control_condition.setText(str(analysis.get("control_condition") or ""))
            self.control_percentile.setValue(float(analysis.get("control_percentile",95.0)))
            if "direction" in analysis:
                self.threshold_direction.setCurrentText("Below threshold" if analysis["direction"] == "below" else "Above threshold")
            self.show_legend.setChecked(bool(config.get("show_legend", False)))
            self.legend_title_edit.setText(str(config.get("legend_title", "") or ""))
            scale = self.y_scale_combo.findData(str(figure.get("y_scale", "percent")))
            if scale >= 0:
                self.y_scale_combo.setCurrentIndex(scale)
            self.y_max_edit.setText(
                "" if figure.get("y_max") in (None, "", 0, 0.0) else str(figure["y_max"])
            )
            self.fig_width_spin.setValue(float(figure.get("width_in", 0.0) or 0.0))
            self.fig_height_spin.setValue(float(figure.get("height_in", 4.6) or 4.6))
            self.base_font_spin.setValue(float(figure.get("base_font", 11.0) or 11.0))
            self.bar_width_spin.setValue(float(figure.get("bar_width_in", 0.42) or 0.42))
            self.dpi_spin.setValue(int(figure.get("dpi", 300) or 300))
            self.show_value_labels.setChecked(bool(figure.get("show_value_labels", True)))
            self.show_error_bars.setChecked(bool(figure.get("show_error_bars", True)))
            self.show_replicate_points.setChecked(
                bool(figure.get("show_replicate_points", True))
            )
            self.shrink_table_text.setChecked(bool(figure.get("shrink_table_text", True)))
            saved_fonts = figure.get("fonts") or {}
            for role, spin in self.font_spins.items():
                try:
                    spin.setValue(float(saved_fonts.get(role, 0.0) or 0.0))
                except (TypeError, ValueError):
                    spin.setValue(0.0)

            colour_key = self.colour_level()
            aliases = self.level_settings.get(colour_key, {}).get("aliases", {})
            reverse = {str(alias): value for value, alias in aliases.items()}
            self.legend_colours = {}
            for label, colour in (config.get("colours") or {}).items():
                self.legend_colours[reverse.get(str(label), str(label))] = str(colour)
        finally:
            self._loading_lists = False

        self.refresh_order_lists(preserve=True)
        self.schedule_preview()

    # ---- preview -------------------------------------------------------

    def schedule_preview(self):
        """Coalesce rapid edits into one redraw a moment after typing stops."""
        if self._loading_lists or not getattr(self, "auto_preview", None):
            return
        if not self.auto_preview.isChecked():
            return
        self._preview_timer.start(280)

    def _current_metric(self):
        index=self.metric_combo.currentIndex()
        if index<0 or not self.metric_combo.model().item(index).isEnabled():return ""
        text = self.metric_combo.currentText()
        name = text.split()[0] if text else ""
        return "" if name.startswith("---") else name

    def _current_threshold(self):
        chunks = self.threshold_edit.text().replace(",", " ").split()
        try:
            value = float(chunks[0])
        except (ValueError, IndexError):
            return None
        return value if math.isfinite(value) else None

    def _excluded_images(self):
        return [line.strip() for line in self.exclude_text.toPlainText().splitlines()
                if line.strip()]

    def _load_rows(self, force=False):
        """Measurement rows, cached so live preview does not re-read the disk."""
        directory = Path(self.csv_dir_edit.text().strip())
        if not directory.is_dir():
            raise ValueError("Select a valid measurement CSV directory first.")
        if (directory / "combined_project.json").exists() or (directory / "combined_measurements.csv").exists():
            sources = [directory / "combined_project.json", directory / "combined_measurements.csv"]
        else:
            sources = list(directory.glob("*.csv")) + [directory / "current_measurements.json"]
        fingerprint = tuple(sorted((path.name, path.stat().st_size, path.stat().st_mtime_ns)
                                   for path in sources if path.is_file()))
        if (force or self._cached_rows is None or self._cached_dir != str(directory)
                or getattr(self, "_cached_fingerprint", None) != fingerprint):
            rows, fieldnames = summary_backend.read_measurement_rows(directory)
            self._cached_rows = rows
            self._cached_fields = fieldnames
            self._cached_dir = str(directory)
            self._cached_fingerprint = fingerprint
        # Each draw rewrites condition/datapoint, so hand out a fresh copy.
        return [dict(row) for row in self._cached_rows], self._cached_fields

    def _build_records(self, force_reload=False):
        """Summarise the CSVs under the current figure configuration."""
        metric = self._current_metric()
        if not metric:
            raise ValueError("Select a metric, not a section heading.")
        rows, fieldnames = self._load_rows(force=force_reload)
        if not self.signal_channel_combo.currentData() and not (rows and all(r.get("measurement_mode") == "segmentation" for r in rows)):
            raise ValueError("No fluorescence channel selected. Open Results with a named fluorescence channel.")
        self._normalization_values = None
        if metric not in (fieldnames or []):
            raise ValueError(f"The measurement CSVs have no column named {metric!r}.")
        config = self.build_plot_config()
        if not config["tiers"]:
            raise ValueError("Add at least one row to the x-axis label table.")
        analysis = config["analysis"]
        from vesicle_data_selection import split_rows
        rows, reference_rows, control_rows = split_rows(rows, config)
        if not rows:
            raise ValueError("No rows match the data selection. Open Data selection to choose available values.")
        threshold = analysis["threshold"]
        if analysis["use_control_threshold"]:
            threshold = summary_backend.derive_control_threshold(
                control_rows, metric, analysis["control_condition"], analysis["control_percentile"],
                self._direction(), analysis["require_qc"], analysis["allow_qc_flags"],
                analysis["signal_channel"], analysis["exclude_images"])
        elif threshold is None:
            raise ValueError("Enter a finite number for the manual cutoff.")
        analysis["threshold"] = threshold  # export the value actually used, along with its settings
        summary_backend.apply_tier_config(rows, config)
        if self.bar_normalization["enabled"]:
            summary_backend.apply_tier_config(reference_rows, config)
            self._normalization_values = self._collect_preview_values(reference_rows, metric)
        self._selection_note = summary_backend.selection_note(
            rows, metric, self.require_qc_pass.isChecked(), self.allow_qc_flags.text().split(),
            self._excluded_images(), str(self.signal_channel_combo.currentData() or ''))
        self._selection_note += f"  Cutoff: {threshold:g}" + (f" (control: {analysis['control_condition']})." if analysis["use_control_threshold"] else ".")
        if self.hierarchy_selection:
            self._selection_note += " Data selection limits plots and their statistics/exports; hidden references and controls remain eligible."
        self._describe_preview_target()
        records, per_image = summary_backend.summarise(
            rows, metric, threshold, self._direction(), self.require_qc_pass.isChecked(),
            self.allow_qc_flags.text().split(), self._excluded_images(),
            str(self.signal_channel_combo.currentData() or ""),
        )
        if not records:
            raise ValueError("No measurement rows survived the current filters.")
        return config, records, per_image, metric, threshold, rows

    def _direction(self):
        return "below" if "Below" in self.threshold_direction.currentText() else "above"

    # ---- preview zoom --------------------------------------------------

    #: Screen pixels per figure inch at 100%. The export DPI is deliberately not
    #: used here: a 300 dpi figure would render three times life size on screen,
    #: which is what made the preview look broken.
    PREVIEW_BASE_DPI = 100.0
    ZOOM_STEPS = (0.25, 0.33, 0.5, 0.67, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)

    def _fit_zoom(self):
        """Zoom that fits the whole figure in the preview panel."""
        width_in, height_in = self.figure.get_size_inches()
        viewport = self.preview_scroll.viewport().size()
        return fit_zoom_factor(float(width_in), float(height_in),
                               viewport.width(), viewport.height(),
                               self.PREVIEW_BASE_DPI, margin_px=4, limits=(0., float("inf")))

    def _apply_preview_zoom(self):
        """Resize the canvas to the figure's true aspect at the current zoom."""
        if getattr(self, "preview_scroll", None) is None:
            return
        width_in, height_in = self.figure.get_size_inches()
        if not all(math.isfinite(v) and v > 0 for v in (width_in,height_in)):
            return
        fit = self._zoom is None
        policy = Qt.ScrollBarPolicy.ScrollBarAlwaysOff if fit else Qt.ScrollBarPolicy.ScrollBarAsNeeded
        self.preview_scroll.setHorizontalScrollBarPolicy(policy)
        self.preview_scroll.setVerticalScrollBarPolicy(policy)
        zoom = self._fit_zoom() if fit else min(self._zoom,MAX_WIDGET_SIDE/(self.PREVIEW_BASE_DPI*max(width_in,height_in)))
        logical_dpi = self.PREVIEW_BASE_DPI * zoom
        pixels = QSize(max(1,round(width_in*logical_dpi)), max(1,round(height_in*logical_dpi)))
        if pixels != self.canvas.size() or self.canvas.minimumSize() != pixels:
            self.canvas.setFixedSize(pixels)
        self.zoom_label.setText("Fit" if self._zoom is None else f"{zoom * 100:.0f}%")

    def fit_preview(self):
        self._zoom = None
        self._apply_preview_zoom()

    def set_zoom(self, zoom):
        if not math.isfinite(float(zoom)):
            return
        self._zoom = max(0.05, min(float(zoom), 8.0))
        self._apply_preview_zoom()

    def _current_zoom(self):
        if self._zoom is None:
            return self._fit_zoom()
        return min(self._zoom, MAX_WIDGET_SIDE/(self.PREVIEW_BASE_DPI*max(self.figure.get_size_inches())))

    def zoom_in(self):
        current = self._current_zoom()
        for step in self.ZOOM_STEPS:
            if step > current + 1e-6:
                self.set_zoom(step)
                return
        self.set_zoom(current * 1.25)

    def zoom_out(self):
        current = self._current_zoom()
        for step in reversed(self.ZOOM_STEPS):
            if step < current - 1e-6:
                self.set_zoom(step)
                return
        self.set_zoom(current / 1.25)

    def eventFilter(self, source, event):
        """Use the actual plot viewport, including splitter and scrollbar changes."""
        viewport=getattr(self,"_preview_viewport",None)
        if source is viewport and event.type() in (QEvent.Type.Resize,QEvent.Type.Show) and self._zoom is None:
            self._fit_timer.start(0)
        if ((source is getattr(self, "canvas", None) or source is viewport)
                and event.type() == QEvent.Type.Wheel
                and event.modifiers() & Qt.KeyboardModifier.ControlModifier):
            delta = event.angleDelta().y()
            if delta > 0:
                self.zoom_in()
            elif delta < 0:
                self.zoom_out()
            event.accept()
            return True
        return super().eventFilter(source, event)

    def resizeEvent(self, event):
        """Keep a fitted preview fitted as the window changes size."""
        super().resizeEvent(event)
        if getattr(self, "_zoom", "missing") is None:
            self._fit_timer.start(0)

    def preview_target(self):
        """Which figure the preview panel is showing: 'bars' or 'distribution'."""
        combo = getattr(self, "preview_target_combo", None)
        return str(combo.currentData() or "bars") if combo is not None else "bars"

    def _figure_editor_changed(self, index):
        if 0 <= index < len(self.figure_targets):
            self.preview_target_combo.setCurrentIndex(self.preview_target_combo.findData(self.figure_targets[index]))

    def _sync_figure_editor(self):
        target = self.preview_target()
        if target in self.figure_targets:
            self.figure_edit_tabs.blockSignals(True)
            self.figure_edit_tabs.setCurrentIndex(self.figure_targets.index(target))
            self.figure_edit_tabs.blockSignals(False)

    def _preview_target_changed(self):
        # Always redraw, even with auto-preview off: switching the target is an
        # explicit request to see the other figure. The zoom is deliberately
        # kept — both figures are laid out at the same size.
        self._sync_figure_editor()
        self.update_preview()
        self._describe_preview_target()

    def _describe_preview_target(self):
        """Say which figure is on screen, and whether it will actually be saved."""
        if getattr(self, "preview_status", None) is None:
            return
        if self._preview_error:
            self.preview_status.setText("Preview unavailable: "+self._preview_error)
            return
        if self.preview_target() == "experiment_bars":
            saving = "" if self.plot_experiment_bars.isChecked() else " Tick 'Save the experiment-means bar figure' in Figure → Mean bars to export it."
            self.preview_status.setText(
                "Bars + experiment means: equal experiment weights, " + self.bar_error_combo.currentText() +
                "; edit its axes and marks in Figure → Mean bars." +
                (" Normalized within replicate to " + str(self.bar_norm_reference_combo.currentText()) + "."
                 if self.bar_normalization["enabled"] else "") + saving +
                "\n" + getattr(self, '_selection_note', ''))
            return
        if self.preview_target() != "distribution":
            self.preview_status.setText(
                "Showing the bar chart. The preview is live and vector-drawn by "
                "the same code that writes the file. Ctrl + scroll wheel zooms.\n" + getattr(self, '_selection_note', '')
            )
            return
        note = ("Showing the distribution SuperPlot with the selected hierarchy. "
                "Ctrl + scroll wheel zooms. Source values and experiment-level results are saved with the figure.")
        if not self.plot_distribution.isChecked():
            note += " To export it, tick 'Save the distribution figure' in Figure → SuperPlot."
        self.preview_status.setText(note+'\n'+getattr(self, '_selection_note', ''))

    def _collect_preview_values(self, tier_rows, metric):
        """Per-vesicle values for the distribution, filtered exactly as Step 6 saves."""
        return summary_backend.collect_values(
            tier_rows, metric, self.require_qc_pass.isChecked(),
            self.allow_qc_flags.text().split(), self._excluded_images(),
            str(self.signal_channel_combo.currentData() or ""),
        )

    def update_preview(self):
        """Redraw the selected figure on the canvas. Nothing is written to disk."""
        self._preview_timer.stop()
        self._preview_error = ""
        try:
            config, records, _per_image, metric, threshold, tier_rows = self._build_records()
            # Render at screen resolution; the export DPI only applies on save.
            preview_config = copy.deepcopy(config)
            preview_config["figure"]["dpi"] = self.PREVIEW_BASE_DPI
            summary_backend.apply_chart_style()
            if self.preview_target() in ("distribution", "experiment_bars"):
                values = self._collect_preview_values(tier_rows, metric)
                if not values:
                    raise ValueError(
                        "No vesicle values survived the current filters, so the "
                        "distribution has nothing to draw."
                    )
                draw = (summary_backend.draw_experiment_bar_figure if self.preview_target() == "experiment_bars"
                        else summary_backend.draw_tiered_distribution_figure)
                layout = draw(
                    self.figure, values, preview_config, metric,
                    self._direction(), threshold,
                    **({"reference_values": self._normalization_values} if self.preview_target() == "experiment_bars" else {}),
                )
                self._set_comparison_columns(layout["columns"])
                self._refresh_experiment_styles(layout.get("replicate_styles", {}))
                results = layout.get("comparisons", [])
                unavailable = [r for r in results if r["status"] != "ok"]
                details = [f"{len(results)} comparisons; {len(results) - len(unavailable)} testable."] if results else []
                for r in results:
                    sample = (f"{r['n_pairs']} matched pairs" if r.get('method') == 'paired'
                              else f"n = {r['n_a']} and {r['n_b']}")
                    details.append(f"{r['column_a']} ↔ {r['column_b']}: {sample}" +
                                   (f" · {r['reason']}" if r.get('status') != 'ok' else ""))
                if any(r.get("unmatched_a") != "[]" or r.get("unmatched_b") != "[]" for r in results):
                    details.append("Only matched experiment IDs enter paired tests; unmatched IDs are recorded in the export.")
                details += layout.get("notes", [])
                self.statistics_status.setText("\n".join(details) or "Select comparisons in the Compare controls. No tests selected.")
            else:
                summary_backend.draw_tiered_bar_figure(
                    self.figure, records, preview_config, metric,
                    self._direction(), threshold
                )
            self._apply_preview_zoom()
            self.canvas.content_changed()
            self.preview_ready = True
            self._describe_preview_target()
        except Exception as exc:
            self.figure.clear()
            self.figure.set_size_inches(7.0, 4.0, forward=False)
            self.canvas.show_message(str(exc))
            self._preview_failed(str(exc))
            self._apply_preview_zoom()

    def _preview_failed(self,message):
        self.preview_ready = False
        self._preview_error = message or "The figure could not be drawn."
        self._describe_preview_target()

    def set_hierarchy_selection(self, selected):
        from vesicle_data_selection import validate_selection
        self.hierarchy_selection = validate_selection(selected)
        self.selected_replicates = self.hierarchy_selection.get("replicate")
        n = len(self.hierarchy_selection)
        self.replicate_button.setText("Data selection: " + (f"{n} level(s) filtered" if n else "all"))

    def set_replicate_selection(self, selected):
        # Retained for existing automation/configuration integrations.
        updated = dict(self.hierarchy_selection)
        if selected is None:
            updated.pop("replicate", None)
        else:
            updated["replicate"] = selected
        self.set_hierarchy_selection(updated)

    def edit_replicate_selection(self):
        from vesicle_data_selection_gui import DataSelectionDialog
        try:
            rows, _ = self._load_rows()
        except (ValueError, OSError) as exc:
            QMessageBox.information(self, "Data selection", str(exc))
            return
        channel = str(self.signal_channel_combo.currentData() or "").casefold()
        rows = [r for r in rows if str(r.get("signal_channel") or "").casefold() == channel]
        if not rows:
            QMessageBox.information(self, "Data selection", "No measurement rows for this channel.")
            return
        dlg = DataSelectionDialog(rows, self.hierarchy_selection, self.figure_level_names,
                                  self.bar_normalization,
                                  self.control_condition.text() if self.use_control_threshold.isChecked() else "",
                                  self)
        if dlg.exec():
            self.set_hierarchy_selection(dlg.result_selection)
            self.schedule_preview()

    def analysis_directory_edited(self):
        directory = self.csv_dir_edit.text().strip()
        if directory and directory != getattr(self, "_selection_directory", None):
            if (Path(directory) / "combined_project.json").is_file():
                self.open_combined_project(Path(directory) / "combined_project.json")
            else:
                self.refresh_signal_channels()
                self.reload_hierarchy_data()

    def refresh_signal_channels(self, selected=""):
        directory = self.csv_dir_edit.text().strip()
        if directory != getattr(self, "_selection_directory", None):
            self.set_hierarchy_selection({})
        self._selection_directory = directory
        rows = []
        if directory and Path(directory).is_dir():
            try:
                rows, _ = self._load_rows()
            except (OSError, ValueError):
                pass
        self.signal_channel_combo.blockSignals(True)
        self.signal_channel_combo.clear()
        for ch in summary_backend.fluorescence_channels(rows):
            self.signal_channel_combo.addItem(ch, ch)
        if not self.signal_channel_combo.count() and rows and all(r.get("measurement_mode") == "segmentation" for r in rows):
            self.signal_channel_combo.addItem("Segmentation morphology", "")
        index = self.signal_channel_combo.findData(selected)
        self.signal_channel_combo.setCurrentIndex(max(0, index))
        self.signal_channel_combo.blockSignals(False)
        self.replicate_button.setEnabled(bool(self.signal_channel_combo.count()))
        self.refresh_metric_availability()

    def run_analysis(self):
        """Write the figure the preview is showing, plus whatever else is ticked.

        Nothing reaches the disk until this is pressed, so the figure can be
        tuned freely without leaving half-finished files behind.
        """
        csv_dir = self.csv_dir_edit.text().strip()
        if not csv_dir or not Path(csv_dir).is_dir():
            QMessageBox.warning(self, "Error", "Select a valid measurement CSV directory.")
            return

        formats = [suffix for suffix, check in self.format_checks.items()
                   if check.isChecked()]
        if not formats:
            QMessageBox.warning(
                self, "Nothing to Save",
                "Tick at least one image format (PNG, PDF or SVG).",
            )
            return

        self.log_text.clear()
        self.run_button.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.repaint()  # do not dispatch more user actions during export setup

        try:
            config, records, per_image, metric, threshold, tier_rows = self._build_records()
            if self.plot_experiment_bars.isChecked():
                experiment_bars_backend.display_options(config)
            directory = Path(csv_dir)
            channel = str(self.signal_channel_combo.currentData() or "")
            suffix = f"_{channel}" if channel else ""
            stem = (f"analysis_summary_{metric}_{self._direction()}"
                    f"_{threshold:g}{suffix}")
            written = []

            summary_backend.apply_chart_style()
            if self.save_bar_figure.isChecked():
                written.extend(summary_backend.plot_tiered_bars(
                    records, config, metric, self._direction(), threshold,
                    directory / stem, formats,
                ))

            if self.save_csvs.isChecked():
                # The grouping key is an internal join; give the CSV readable
                # columns for each label-table row instead.
                tiers = config["tiers"]
                readable = []
                for record in records:
                    row = dict(record)
                    values = str(row.get("condition", "")).split(
                        summary_backend.TIER_SEPARATOR)
                    for index, tier in enumerate(tiers):
                        name = tier.get("display_name") or tier["level"]
                        row[name] = values[index] if index < len(values) else ""
                    row["condition"] = " | ".join(values)
                    readable.append(row)
                csv_path = directory / f"{stem}.csv"
                summary_backend.write_csv(csv_path, readable)
                summary_backend.write_csv(
                    csv_path.with_name(csv_path.stem + "_per_image.csv"), per_image)
                written.extend([csv_path,
                                csv_path.with_name(csv_path.stem + "_per_image.csv")])

            # The distribution uses exactly the bar chart's columns, so every
            # row of the label table is honoured rather than only the first.
            wants_distribution = (
                self.plot_distribution.isChecked() or self.plot_experiment_bars.isChecked() or self.plot_ecdf.isChecked()
                or self.save_distribution_stats.isChecked()
                or self.save_distribution_values.isChecked()
                or self.statistics_enabled.isChecked()
            )
            if wants_distribution:
                values = self._collect_preview_values(tier_rows, metric)
                if not values:
                    self.log_text.append(
                        "No vesicle values survived the filters; "
                        "skipped the distribution figure and its tables."
                    )
                else:
                    written.extend(summary_backend.write_experiment_outputs(
                        values, config, metric, directory / stem, channel))
                    log_scale = self.distribution_log_scale.isChecked()
                    if self.save_distribution_stats.isChecked():
                        table = summary_backend.distribution_statistics(
                            values, config, metric, log_scale, channel)
                        if table:
                            path = directory / f"{stem}_distribution_stats.csv"
                            summary_backend.write_csv(path, table)
                            written.append(path)
                            dropped = sum(r["n_excluded_non_positive"] for r in table)
                            if dropped:
                                self.log_text.append(
                                    f"{dropped} non-positive value(s) are not "
                                    "plottable on a log axis and were excluded "
                                    "from the plotted distribution and its descriptive table. "
                                    "Experiment means and tests still use all eligible values.")
                    if self.save_distribution_values.isChecked():
                        long_rows = summary_backend.distribution_values_long(
                            values, config, metric, log_scale, channel)
                        if long_rows:
                            path = directory / f"{stem}_distribution_values.csv"
                            summary_backend.write_csv(path, long_rows)
                            written.append(path)
                    if self.plot_experiment_bars.isChecked():
                        written.extend(summary_backend.plot_experiment_bars(
                            values, config, metric, self._direction(), threshold,
                            directory / f"{stem}_experiment_bars", formats,
                            reference_values=self._normalization_values))
                    if self.plot_distribution.isChecked():
                        # The options ride in the config, so the saved file is the
                        # figure the preview was showing.
                        written.extend(summary_backend.plot_tiered_distribution(
                            values, config, metric, self._direction(), threshold,
                            directory / f"{stem}_distribution", formats,
                        ))
                    if self.plot_ecdf.isChecked():
                        # The ECDF is one curve per colour group, so it keeps the
                        # condition/series split rather than one line per column.
                        tiers = config["tiers"]
                        levels = config.get("levels", {})
                        order = {level: index for index, level
                                 in enumerate(summary_backend.PLOT_LEVELS)}

                        def alias(level, value):
                            return str(levels.get(level, {})
                                       .get("aliases", {}).get(value, value))

                        flat = [dict(row) for row in tier_rows]
                        for row in flat:
                            hierarchy = summary_backend.row_hierarchy(row)
                            outer, inner = tiers[-1]["level"], tiers[0]["level"]
                            row["condition"] = alias(outer, hierarchy[order[outer]]) or "All"
                            row["datapoint"] = alias(inner, hierarchy[order[inner]]) or "All"
                        ecdf_values = summary_backend.collect_values(
                            flat, metric, self.require_qc_pass.isChecked(),
                            self.allow_qc_flags.text().split(),
                            self._excluded_images(), channel)
                        path = directory / f"{stem}_ecdf.png"
                        summary_backend.plot_ecdf(
                            ecdf_values, metric, threshold, path,
                            [alias(tiers[-1]["level"], v) for v in
                             levels.get(tiers[-1]["level"], {}).get("order", [])],
                            [alias(tiers[0]["level"], v) for v in
                             levels.get(tiers[0]["level"], {}).get("order", [])],
                            self.distribution_log_scale.isChecked())
                        written.append(path)

            if self.save_config.isChecked():
                config_path = directory / "step6_plot_hierarchy.json"
                with config_path.open("w", encoding="utf-8") as handle:
                    json.dump(config, handle, indent=2, ensure_ascii=False)
                written.append(config_path)

            for path in written:
                self.log_text.append(f"Wrote {path}")
            self.log_text.append(f"\nSaved {len(written)} files.")

            self.preview_status.setText(
                f"Last saved: {stem} ({len(written)} files). The preview above is "
                "still live - keep editing and save again."
            )

            self.step_completed.emit({
                "summary_csv": str(directory / f"{stem}.csv"),
                "figures": [str(path) for path in written],
            })
            QMessageBox.information(
                self, "Saved",
                f"Wrote {len(written)} files to:\n{directory}",
            )
        except Exception as exc:
            self.log_text.append(f"Error: {exc}")
            QMessageBox.critical(self, "Could Not Save", str(exc))
        finally:
            self.progress_bar.setVisible(False)
            self.progress_bar.setRange(0, 1)
            self.run_button.setEnabled(True)

    def update_plot_display(self):
        """Redraw the live preview.

        Earlier builds loaded the saved PNG back into the canvas here, which
        replaced a vector preview with a raster of itself. The preview is now
        authoritative, so this just redraws it.
        """
        self.update_preview()


class VesicleAnalysisGUI(QMainWindow):
    """Main window.

    ``closeEvent`` stops any running Cellpose child. Without it, closing the
    window during segmentation leaves an orphaned process holding Cellpose's
    shared log file, and the next run fails with a PermissionError that names
    the log rather than the cause.
    """

    """Main window for Quantitative Vesicle Analysis"""

    def __init__(self):
        super().__init__()
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle(f"Quantitative Vesicle Analysis v{__version__}")

        # Size the window to the usable screen area. A fixed 1400x900 window can
        # extend below smaller laptop displays (especially with a menu bar or dock).
        screen = QApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            width = min(1400, max(640, int(available.width() * 0.95)), available.width())
            height = min(900, max(500, int(available.height() * 0.90)), available.height())
            self.resize(width, height)
            self.move(
                available.x() + max(0, (available.width() - width) // 2),
                available.y() + max(0, (available.height() - height) // 2),
            )
        else:
            self.resize(1200, 800)

        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        layout = QVBoxLayout()

        # Header
        header = QLabel(f"Quantitative Vesicle Analysis  ·  v{__version__}")
        header_font = QFont()
        header_font.setPointSize(16)
        header_font.setBold(True)
        header.setFont(header_font)
        header.setAlignment(Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(header)

        # Tab widget. Steps 1-5 move on with setCurrentIndex(<their step number>);
        # PipelineTabWidget maps those numbers to tab positions, so the two
        # timelapse steps can sit between the others without changing any step.
        self.tabs = PipelineTabWidget()
        self.tabs.setStyleSheet("QTabBar::tab {padding:7px 10px;} QTabBar::tab:selected {color:#17609a;border-bottom:2px solid #17609a;}")

        # Add tabs
        self.file_org_tab = FileOrganizationTab()
        self._add_scrollable_tab(self.file_org_tab, "1. Organize Files")

        self.cellpose_tab = CellposeTab()
        self._add_scrollable_tab(self.cellpose_tab, "2. Cellpose Segmentation")

        self.mask_editor_tab = MaskEditorTab()
        self._add_scrollable_tab(self.mask_editor_tab, "3. Verify/Edit Masks")

        self.measurement_tab = MeasurementTab()
        self._add_scrollable_tab(self.measurement_tab, "4. Measure Vesicles")

        self.validation_tab = ThresholdValidationTab()
        self._add_scrollable_tab(self.validation_tab, "5. Review Measurements")

        self.analysis_tab = AnalysisSummaryTab()
        self._add_scrollable_tab(self.analysis_tab, "6. Analysis Summary")
        self.tabs.register_steps([self.tabs.widget(i) for i in range(self.tabs.count())])

        # Timelapse mode only: matching after Step 4, time courses after Step 6.
        # Both stay hidden unless timelapse mode is switched on in Step 1.
        self.tracking_tab = TrackingTab()
        self._add_scrollable_tab(self.tracking_tab, "4b. Track Vesicles (timelapse)", position=4)
        self.timecourse_tab = TimeCourseTab()
        self._add_scrollable_tab(self.timecourse_tab, "7. Time Course (timelapse)")
        self.tabs.register_timelapse_pages(
            tracking=self.tabs.widget(4), time_course=self.tabs.widget(self.tabs.count() - 1))
        self.tabs.set_timelapse_visible(False)

        layout.addWidget(self.tabs)

        # Connect signals for sequential workflow
        self.setup_sequential_workflow()

        # Pipeline state tracking
        self.pipeline_data = {}

        # Bottom controls
        bottom_controls = QHBoxLayout()

        save_config_btn = QPushButton("Save Configuration")
        save_config_btn.clicked.connect(self.save_configuration)
        bottom_controls.addWidget(save_config_btn)

        load_config_btn = QPushButton("Load Configuration")
        load_config_btn.clicked.connect(self.load_configuration)
        bottom_controls.addWidget(load_config_btn)

        layout.addLayout(bottom_controls)

        central_widget.setLayout(layout)

    def _add_scrollable_tab(self, tab_widget, title, position=None):
        """Add a workflow tab that remains usable on short or narrow screens."""
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll_area.setWidget(tab_widget)
        if position is None:
            self.tabs.addTab(scroll_area, title)
        else:
            self.tabs.insertTab(position, scroll_area, title)

    def setup_sequential_workflow(self):
        """Connect signals between tabs for sequential data flow"""
        # Connect step completion signals
        self.file_org_tab.step_completed.connect(self.on_file_org_complete)
        self.cellpose_tab.step_completed.connect(self.on_cellpose_complete)
        self.mask_editor_tab.step_completed.connect(self.on_mask_editor_complete)
        self.measurement_tab.step_completed.connect(self.on_measurement_complete)
        self.validation_tab.step_completed.connect(self.on_validation_complete)
        self.analysis_tab.step_completed.connect(self.on_analysis_complete)
        self.file_org_tab.timelapse_changed.connect(self.tabs.set_timelapse_visible)
        self.tracking_tab.step_completed.connect(self.on_tracking_complete)

    def on_file_org_complete(self, data):
        """Handle file organization completion"""
        self.pipeline_data.update(data)
        self.cellpose_tab.set_input_from_previous(data)
        self.mark_tab_complete(0)

    def on_cellpose_complete(self, data):
        """Handle Cellpose completion"""
        self.pipeline_data.update(data)
        self.mask_editor_tab.set_input_from_previous(data)
        self.mark_tab_complete(1)

    def on_mask_editor_complete(self, data):
        """Handle mask editor completion"""
        self.pipeline_data.update(data)
        self.measurement_tab.set_input_from_previous(data)
        # Also pass signal directory from first step
        if 'sig_output' in self.pipeline_data:
            self.measurement_tab.signal_dir_edit.setText(self.pipeline_data['sig_output'])
            # Hand Step 4 both the originals and any corrected copies so the user
            # can measure either without re-running Step 1.
            self.measurement_tab.set_signal_sources(self.pipeline_data)
        if 'manifest_path' in self.pipeline_data:
            self.measurement_tab.set_manifest_from_path(self.pipeline_data['manifest_path'])
        self.mark_tab_complete(2)

    def on_measurement_complete(self, data):
        """Handle measurement completion"""
        self.pipeline_data.update(data)
        self.validation_tab.set_input_from_previous(data)
        self.mark_tab_complete(3)
        # The tracking step needs the manifest, the masks and the images Step 1
        # organised; it only reads them, so this is harmless outside timelapse mode.
        self.tracking_tab.set_input_from_previous({
            **self.pipeline_data,
            "manifest_path": self.measurement_tab.manifest_edit.text().strip()
            or self.pipeline_data.get("manifest_path", ""),
            "micron_per_pixel": self.measurement_tab.micron_per_pixel.value(),
        })

    def on_tracking_complete(self, data):
        """Hand the reviewed tracks to the time-course step."""
        self.pipeline_data.update(data)
        self.timecourse_tab.set_input_from_previous(self.pipeline_data)
        self.tabs.mark_page_complete(self.tabs.timelapse_page("tracking"))

    def on_validation_complete(self, data):
        """Propagate the visually chosen metric and thresholds to analysis."""
        self.pipeline_data.update(data)
        self.analysis_tab.set_input_from_previous(data)
        self.mark_tab_complete(4)

    def on_analysis_complete(self, data):
        """Handle analysis completion"""
        self.pipeline_data.update(data)
        self.mark_tab_complete(5)
        QMessageBox.information(
            self,
            "Pipeline Complete!",
            "🎉 The entire analysis pipeline has been completed successfully!\n\nAll results are ready for review."
        )

    def mark_tab_complete(self, tab_index):
        """Mark a step's tab as complete; ``tab_index`` is the step number (0-5)."""
        self.tabs.mark_page_complete(self.tabs.step_page(tab_index))

    def save_configuration(self):
        """Save current settings to a JSON file"""
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Configuration",
            "",
            "JSON Files (*.json)"
        )

        if not file_path:
            return

        config = {
            "config_version": 3,
            "file_organization": {
                "input_dir": self.file_org_tab.input_dir_edit.text(),
                "seg_output": self.file_org_tab.seg_output_edit.text(),
                "sig_output": self.file_org_tab.sig_output_edit.text(),
                "seg_wavelength": self.file_org_tab.seg_wavelength.currentText(),
                "segmentation_reference_kind": self.file_org_tab.seg_reference_kind.currentData(),
                "signal_wavelengths": self.file_org_tab.selected_signal_channels(),
                "apply_flatfield": self.file_org_tab.apply_flatfield.isChecked(),
                "flatfield_micron_per_pixel": self.file_org_tab.flatfield_micron_per_pixel.value(),
                "flatfield_reference": self.file_org_tab.flatfield_reference.text(),
                "flatfield_smoothing_um": self.file_org_tab.flatfield_smoothing_um.value(),
                "flatfield_min_field": self.file_org_tab.flatfield_min_field.value(),
                "offset_settings_by_mode": {**self.file_org_tab._offset_memory,
                    self.file_org_tab.naming_system(): (self.file_org_tab.camera_offset_known.isChecked(), self.file_org_tab.camera_offset_value.value())},
                "flatfield_camera_offset_known": self.file_org_tab.camera_offset_known.isChecked(),
                "flatfield_camera_offset": self.file_org_tab.camera_offset_value.value(),
                "dark_frame_dir": self.file_org_tab.dark_frame_edit.text(),
                "flatfield_manifest": getattr(self.measurement_tab, "flatfield_manifest_path", ""),
                "ignore_thumbnails": self.file_org_tab.ignore_thumbnails.isChecked(),
                "identifier_1_role": self.file_org_tab.identifier_1_role.currentText(),
                "identifier_2_role": self.file_org_tab.identifier_2_role.currentText(),
                "folder_roles": self.file_org_tab.folder_roles(),
                "shared_values": self.file_org_tab.shared_values(),
                "level_names": self.file_org_tab.level_names(),
                "custom_pattern": self.file_org_tab.custom_pattern(),
                "allow_alphanumeric_levels":
                    self.file_org_tab.allow_alphanumeric_levels.isChecked(),
                "naming_system": self.file_org_tab.naming_system(),
                "cytation": self.file_org_tab.cytation_settings(),
                "timelapse": self.file_org_tab.timelapse_mode.isChecked(),
            },
            "cellpose": {
                "input_dir": self.cellpose_tab.input_dir_edit.text(),
                "output_dir": self.cellpose_tab.output_dir_edit.text(),
                "model": self.cellpose_tab.selected_model(),
                "model_choice": self.cellpose_tab.model_combo.currentData(),
                "custom_model_path": self.cellpose_tab.custom_model_edit.text(),
                "diameter": self.cellpose_tab.diameter_spin.value(),
                "flow_threshold": self.cellpose_tab.flow_threshold_spin.value(),
                "cellprob_threshold": self.cellpose_tab.cellprob_threshold_spin.value(),
                "min_size": self.cellpose_tab.min_size_spin.value(),
                "niter": self.cellpose_tab.niter_spin.value(),
                "use_gpu": self.cellpose_tab.use_gpu.isChecked(),
                "verbose": self.cellpose_tab.verbose.isChecked(),
                "save_png": self.cellpose_tab.save_png.isChecked(),
                "save_tif": self.cellpose_tab.save_tif.isChecked(),
            },
            "measurement": {
                "mask_dir": self.measurement_tab.mask_dir_edit.text(),
                "signal_dir": self.measurement_tab.signal_dir_edit.text(),
                "output_dir": self.measurement_tab.output_dir_edit.text(),
                "manifest_path": self.measurement_tab.manifest_edit.text(),
                "hierarchy_plan": (
                    self.measurement_tab.build_analysis_plan(validate=False)
                    if self.measurement_tab.hierarchy_rows else None
                ),
                "micron_per_pixel": self.measurement_tab.micron_per_pixel.value(),
                "enable_size_filter": self.measurement_tab.enable_size_filter.isChecked(),
                "min_diameter": self.measurement_tab.min_diameter.value(),
                "membrane_half_width": self.measurement_tab.membrane_half_width.value(),
                "outside_gap": self.measurement_tab.outside_gap.value(),
                "outside_width": self.measurement_tab.outside_width.value(),
                "min_region_pixels": self.measurement_tab.min_region_pixels.value(),
                "min_circularity": self.measurement_tab.min_circularity.value(),
                "max_aspect_ratio": self.measurement_tab.max_aspect_ratio.value(),
                "membrane_method": self.measurement_tab.membrane_method.currentData(),
                "reference_kind": self.measurement_tab.reference_kind.currentData(),
                "reference_dir": self.measurement_tab.reference_dir_edit.text(),
                "reference_search_um": self.measurement_tab.reference_search.value(),
                "membrane_psf_fwhm_um": self.measurement_tab.membrane_psf_fwhm.value(),
                "membrane_psf_channel": self.measurement_tab.membrane_psf_channels.text(),
                "object_type": self.measurement_tab.object_type.currentData(),
                "bead_settings": self.measurement_tab.bead_controls.settings(),
                "correction_settings": self.measurement_tab.correction_controls.settings(),
                "membrane_half_width_um": self.measurement_tab.membrane_half_width.value(),
                "lumen_gap_um": self.measurement_tab.lumen_gap.value(),
                "outside_gap_um": self.measurement_tab.outside_gap.value(),
                "outside_width_um": self.measurement_tab.outside_width.value(),
                "neighbour_margin_um": self.measurement_tab.neighbour_margin.value(),
                "profile_extent_um": self.measurement_tab.profile_extent.value(),
                "min_lumen_snr": self.measurement_tab.min_lumen_snr.value(),
                "fast_calibration_known": self.measurement_tab.fast_calibration_known.isChecked(),
                "saturation_level": self.measurement_tab.saturation_level.value(),
                "measurement_mode": self.measurement_tab.measurement_mode.currentData(),
                "camera_offset_known": self.measurement_tab.camera_offset_known.isChecked(),
                "camera_offset": self.measurement_tab.camera_offset_value.value(),
                "estimate_camera_offset": self.measurement_tab.estimate_camera_offset.isChecked(),
                "use_raw_for_saturation": self.measurement_tab.use_raw_for_saturation.isChecked(),
                "signal_source": self.measurement_tab.signal_source_combo.currentData(),
            },
            "validation": {
                "csv_dir": self.validation_tab.csv_dir_edit.text(),
                "mask_dir": self.validation_tab.mask_dir_edit.text(),
                "signal_dir": self.validation_tab.signal_dir_edit.text(),
                "metric": self.validation_tab.metric_combo.currentData(),
                "threshold_direction": self.validation_tab.direction_combo.currentData(),
                "current_threshold": self.validation_tab.threshold_spin.value(),
                "thresholds": self.validation_tab.thresholds_edit.text(),
                "signal_channel": self.validation_tab.channel_combo.currentData(),
                "show_signal": self.validation_tab.show_signal.isChecked(),
                "show_outlines": self.validation_tab.show_outlines.isChecked(),
            },
            "analysis": {
                "csv_dir": self.analysis_tab.csv_dir_edit.text(),
                "thresholds": self.analysis_tab.threshold_edit.text(),
                "excluded_images": self.analysis_tab.exclude_text.toPlainText(),
                "plot_hierarchy": self.analysis_tab.build_plot_config(),
                "require_qc_pass": self.analysis_tab.require_qc_pass.isChecked(),
                "allow_qc_flags": self.analysis_tab.allow_qc_flags.text(),
                "plot_distribution": self.analysis_tab.plot_distribution.isChecked(),
                "plot_ecdf": self.analysis_tab.plot_ecdf.isChecked(),
                "distribution_log_scale": self.analysis_tab.distribution_log_scale.isChecked(),
                "use_control_threshold": self.analysis_tab.use_control_threshold.isChecked(),
                "control_condition": self.analysis_tab.control_condition.text(),
                "control_percentile": self.analysis_tab.control_percentile.value(),
                "metric": self.analysis_tab.metric_combo.currentText(),
                "threshold_direction": self.analysis_tab.threshold_direction.currentText(),
                "signal_channel": self.analysis_tab.signal_channel_combo.currentData(),
            },
            "tracking": self.tracking_tab.settings(),
            "time_course": self.timecourse_tab.settings(),
        }

        try:
            with open(file_path, 'w') as f:
                json.dump(config, f, indent=2)
            QMessageBox.information(self, "Success", "Configuration saved successfully!")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save configuration:\n{str(e)}")

    def closeEvent(self, event):
        """Stop a running Cellpose child before the window goes away.

        subprocess.Popen children outlive their parent. An orphaned Cellpose run
        keeps holding ~/.cellpose/run.log, and the next launch then fails with a
        PermissionError naming the log file rather than the real cause.
        """
        worker = getattr(self.validation_tab.review_queue, "worker", None)
        if worker is not None and worker.isRunning():
            QMessageBox.information(self, "Publishing reviewed results",
                                    "Please wait for the reviewed run to finish publishing before closing.")
            event.ignore()
            return
        process = getattr(self.cellpose_tab, "active_process", None)
        if process is not None and process.poll() is None:
            answer = QMessageBox.question(
                self,
                "Segmentation is still running",
                "Cellpose is still segmenting. Closing now will stop it; masks already "
                "written are kept, the remaining images are not processed.\n\nClose anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            try:
                process.terminate()
                process.wait(timeout=10)
            except Exception:
                try:
                    process.kill()
                except Exception:
                    pass
        event.accept()

    def load_configuration(self):
        """Load settings from a JSON file"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Configuration",
            "",
            "JSON Files (*.json)"
        )

        if not file_path:
            return

        try:
            with open(file_path, 'r') as f:
                config = json.load(f)
            if not isinstance(config, dict):
                raise ValueError("Configuration root must be a JSON object")

            # Restore settings
            if "file_organization" in config:
                fo = config["file_organization"]
                self.file_org_tab.apply_cytation_settings(fo.get("cytation"))
                self.file_org_tab.set_naming_system(fo.get("naming_system", NAMING_CONFOCAL))
                self.file_org_tab.input_dir_edit.setText(fo.get("input_dir", ""))
                self.file_org_tab.seg_output_edit.setText(fo.get("seg_output", ""))
                self.file_org_tab.sig_output_edit.setText(fo.get("sig_output", ""))
                self.file_org_tab.seg_wavelength.setCurrentText(fo.get("seg_wavelength", "488nm"))
                reference_index = self.file_org_tab.seg_reference_kind.findData(fo.get("segmentation_reference_kind", "mask"))
                if reference_index >= 0:
                    self.file_org_tab.seg_reference_kind.setCurrentIndex(reference_index)
                signals = fo.get("signal_wavelengths")
                if signals is None:
                    signals = [fo.get("sig_wavelength", "640nm")]
                self.file_org_tab.set_selected_signal_channels(signals)
                self.file_org_tab.apply_flatfield.setChecked(fo.get("apply_flatfield", False))
                self.file_org_tab.flatfield_micron_per_pixel.setValue(fo.get("flatfield_micron_per_pixel", 0.233))
                self.file_org_tab.flatfield_reference.setText(fo.get("flatfield_reference",""))
                self.file_org_tab.flatfield_smoothing_um.setValue(fo.get("flatfield_smoothing_um", 18.0))
                self.file_org_tab.flatfield_min_field.setValue(fo.get("flatfield_min_field", 0.30))
                self.file_org_tab.camera_offset_known.setChecked(fo.get("flatfield_camera_offset_known", False))
                self.file_org_tab.camera_offset_value.setValue(fo.get("flatfield_camera_offset", 100.0))
                if fo.get("offset_settings_by_mode"):
                    self.file_org_tab._offset_memory.update(fo["offset_settings_by_mode"])
                self.file_org_tab.dark_frame_edit.setText(fo.get("dark_frame_dir", ""))
                self.measurement_tab.flatfield_manifest_path = fo.get("flatfield_manifest", "")
                self.file_org_tab.ignore_thumbnails.setChecked(fo.get("ignore_thumbnails", True))
                self.file_org_tab.identifier_1_role.setCurrentText(fo.get("identifier_1_role", "Sub-condition"))
                self.file_org_tab.identifier_2_role.setCurrentText(fo.get("identifier_2_role", "Replicate"))
                # Pre-v5.3 configurations carried a single folder role and one
                # shared value; normalise_* migrates both shapes.
                if "folder_roles" in fo or "folder_role" in fo:
                    self.file_org_tab.set_folder_layers(
                        fo.get("folder_roles", fo.get("folder_role")),
                        fo.get("shared_values")
                        or normalise_shared_values(
                            None,
                            legacy_roles=fo.get("folder_role"),
                            legacy_value=fo.get("shared_dimension_value", ""),
                        ),
                    )
                if fo.get("level_names"):
                    self.file_org_tab.set_level_names(fo["level_names"])
                self.file_org_tab.custom_pattern_edit.setText(fo.get("custom_pattern", ""))
                self.file_org_tab.allow_alphanumeric_levels.setChecked(
                    bool(fo.get("allow_alphanumeric_levels", False))
                )
                self.file_org_tab.set_timelapse(bool(fo.get("timelapse", False)))
                self.file_org_tab.scan_metadata()

            if "cellpose" in config:
                cp = config["cellpose"]
                self.cellpose_tab.input_dir_edit.setText(cp.get("input_dir", ""))
                self.cellpose_tab.output_dir_edit.setText(cp.get("output_dir", ""))
                model_choice = cp.get("model_choice", cp.get("model", "cpsam_v2"))
                model_index = self.cellpose_tab.model_combo.findData(model_choice)
                # Cellpose 3 built-ins such as cyto/cyto2 are not Cellpose 4
                # built-ins; old configurations migrate to the v4 default.
                custom_path = cp.get("custom_model_path", "")
                if model_index < 0 and model_choice not in {"cyto", "cyto2", "nuclei", "Custom..."}:
                    model_index = self.cellpose_tab.model_combo.findData("__custom__")
                    custom_path = custom_path or str(model_choice)
                self.cellpose_tab.model_combo.setCurrentIndex(max(0, model_index))
                self.cellpose_tab.custom_model_edit.setText(custom_path)
                self.cellpose_tab.diameter_spin.setValue(cp.get("diameter", 0))
                self.cellpose_tab.flow_threshold_spin.setValue(cp.get("flow_threshold", 0.4))
                self.cellpose_tab.cellprob_threshold_spin.setValue(cp.get("cellprob_threshold", 0.0))
                self.cellpose_tab.min_size_spin.setValue(cp.get("min_size", 15))
                self.cellpose_tab.niter_spin.setValue(cp.get("niter", 0))
                self.cellpose_tab.use_gpu.setChecked(cp.get("use_gpu", True))
                self.cellpose_tab.verbose.setChecked(cp.get("verbose", True))
                self.cellpose_tab.save_png.setChecked(cp.get("save_png", True))
                self.cellpose_tab.save_tif.setChecked(cp.get("save_tif", True))

            if "measurement" in config:
                ms = config["measurement"]
                self.measurement_tab.mask_dir_edit.setText(ms.get("mask_dir", ""))
                self.measurement_tab.signal_dir_edit.setText(ms.get("signal_dir", ""))
                self.measurement_tab.output_dir_edit.setText(ms.get("output_dir", ""))
                manifest_path = ms.get("manifest_path", "")
                if manifest_path:
                    self.measurement_tab.set_manifest_from_path(manifest_path)
                    self.measurement_tab.apply_analysis_plan(ms.get("hierarchy_plan"))
                self.measurement_tab.micron_per_pixel.setValue(ms.get("micron_per_pixel", 0.233))
                self.measurement_tab.enable_size_filter.setChecked(ms.get("enable_size_filter", False))
                self.measurement_tab.min_diameter.setValue(ms.get("min_diameter", 10.0))
                self.measurement_tab.membrane_half_width.setValue(ms.get("membrane_half_width", 2.0))
                self.measurement_tab.outside_gap.setValue(ms.get("outside_gap", 2.0))
                self.measurement_tab.outside_width.setValue(ms.get("outside_width", 5.0))
                self.measurement_tab.min_region_pixels.setValue(ms.get("min_region_pixels", 20))
                self.measurement_tab.min_circularity.setValue(ms.get("min_circularity", 0.70))
                self.measurement_tab.max_aspect_ratio.setValue(ms.get("max_aspect_ratio", 2.0))
                index = self.measurement_tab.membrane_method.findData(ms.get("membrane_method", "profile"))
                if index >= 0:
                    self.measurement_tab.membrane_method.setCurrentIndex(index)
                if "reference_kind" in ms:
                    reference_index = self.measurement_tab.reference_kind.findData(ms["reference_kind"])
                    if reference_index >= 0:
                        self.measurement_tab.reference_kind.setCurrentIndex(reference_index)
                if "reference_dir" in ms:
                    self.measurement_tab.reference_dir_edit.setText(ms["reference_dir"] or "")
                self.measurement_tab.reference_search.setValue(ms.get("reference_search_um", 1.2))
                self.measurement_tab.membrane_half_width.setValue(ms.get("membrane_half_width_um", 0.47))
                self.measurement_tab.lumen_gap.setValue(ms.get("lumen_gap_um", 0.47))
                self.measurement_tab.outside_gap.setValue(ms.get("outside_gap_um", 0.47))
                self.measurement_tab.outside_width.setValue(ms.get("outside_width_um", 1.17))
                self.measurement_tab.neighbour_margin.setValue(ms.get("neighbour_margin_um", 0.70))
                self.measurement_tab.profile_extent.setValue(ms.get("profile_extent_um", 1.2))
                self.measurement_tab.membrane_psf_fwhm.setValue(ms.get("membrane_psf_fwhm_um") or 0.0)
                self.measurement_tab.membrane_psf_channels.setText(ms.get("membrane_psf_channel", ""))
                object_index = self.measurement_tab.object_type.findData(ms.get("object_type", "guv"))
                if object_index >= 0:
                    self.measurement_tab.object_type.setCurrentIndex(object_index)
                self.measurement_tab.bead_controls.restore(ms.get('bead_settings',{}))
                self.measurement_tab.correction_controls.restore(ms.get('correction_settings',{}))
                self.measurement_tab.min_lumen_snr.setValue(ms.get("min_lumen_snr", 3.0))
                self.measurement_tab.fast_calibration_known.setChecked(ms.get("fast_calibration_known", False))
                self.measurement_tab.saturation_level.setValue(ms.get("saturation_level", 0))
                self.measurement_tab.measurement_mode.setCurrentIndex(self.measurement_tab.measurement_mode.findData(ms.get("measurement_mode", "fluorescence")))
                self.measurement_tab.camera_offset_known.setChecked(ms.get("camera_offset_known", False))
                self.measurement_tab.camera_offset_value.setValue(ms.get("camera_offset", 100.0))
                self.measurement_tab.estimate_camera_offset.setChecked(ms.get("estimate_camera_offset", False))
                self.measurement_tab.use_raw_for_saturation.setChecked(ms.get("use_raw_for_saturation", True))

            if "validation" in config:
                val = config["validation"]
                self.validation_tab.csv_dir_edit.setText(val.get("csv_dir", ""))
                self.validation_tab.mask_dir_edit.setText(val.get("mask_dir", ""))
                self.validation_tab.signal_dir_edit.setText(val.get("signal_dir", ""))
                self.validation_tab.threshold_spin.setValue(val.get("current_threshold", 1.4))
                self.validation_tab.thresholds_edit.setText(val.get("thresholds", "1.4"))
                self.validation_tab.show_signal.setChecked(val.get("show_signal", True))
                self.validation_tab.show_outlines.setChecked(val.get("show_outlines", True))
                if all((
                    self.validation_tab.csv_dir_edit.text(),
                    self.validation_tab.mask_dir_edit.text(),
                    self.validation_tab.signal_dir_edit.text(),
                )):
                    self.validation_tab.load_validation_data(show_errors=False)
                    metric_index = self.validation_tab.metric_combo.findData(val.get("metric", "ratio"))
                    if metric_index >= 0:
                        self.validation_tab.metric_combo.setCurrentIndex(metric_index)
                    direction_index = self.validation_tab.direction_combo.findData(
                        val.get("threshold_direction", "above")
                    )
                    if direction_index >= 0:
                        self.validation_tab.direction_combo.setCurrentIndex(direction_index)
                    channel_index = self.validation_tab.channel_combo.findData(
                        val.get("signal_channel", "")
                    )
                    if channel_index >= 0:
                        self.validation_tab.channel_combo.setCurrentIndex(channel_index)

            if "analysis" in config:
                an = config["analysis"]
                self.analysis_tab.csv_dir_edit.setText(an.get("csv_dir", ""))
                self.analysis_tab.threshold_edit.setText(an.get("thresholds", "1.3, 1.4, 1.5"))
                self.analysis_tab.exclude_text.setPlainText(an.get("excluded_images", ""))
                # Restore the saved figure hierarchy first, then merge in anything
                # new in the data, so labels, colours and order survive adding a
                # condition or relabelling one in Step 4.
                if an.get("plot_hierarchy"):
                    self.analysis_tab.apply_plot_config(an["plot_hierarchy"])
                else:
                    self.analysis_tab.refresh_order_lists(preserve=True)
                self.analysis_tab.require_qc_pass.setChecked(an.get("require_qc_pass", True))
                self.analysis_tab.allow_qc_flags.setText(an.get("allow_qc_flags", ""))
                self.analysis_tab.plot_distribution.setChecked(an.get("plot_distribution", True))
                self.analysis_tab.plot_ecdf.setChecked(an.get("plot_ecdf", False))
                # The figure config owns the distribution options now. Only a
                # session saved before that carries the flag at this level, and
                # applying it unconditionally would undo what was just restored.
                if not (an.get("plot_hierarchy") or {}).get("distribution"):
                    self.analysis_tab.distribution_log_scale.setChecked(
                        an.get("distribution_log_scale", False))
                self.analysis_tab.use_control_threshold.setChecked(an.get("use_control_threshold", False))
                self.analysis_tab.control_condition.setText(an.get("control_condition", ""))
                self.analysis_tab.control_percentile.setValue(an.get("control_percentile", 95.0))
                self.analysis_tab.metric_combo.setCurrentText(an.get("metric", "ratio (mean intensity ratio)"))
                self.analysis_tab.threshold_direction.setCurrentText(an.get("threshold_direction", "Above threshold"))
                self.analysis_tab.refresh_signal_channels(an.get("signal_channel", ""))
                from vesicle_data_selection import selection_from_analysis
                self.analysis_tab.set_hierarchy_selection(selection_from_analysis((an.get("plot_hierarchy") or {}).get("analysis", {})))

            if "tracking" in config:
                self.tracking_tab.apply_settings(config["tracking"])
            if "time_course" in config:
                self.timecourse_tab.apply_settings(config["time_course"])

            QMessageBox.information(self, "Success", "Configuration loaded successfully!")

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load configuration:\n{str(e)}")


def main():
    app = QApplication(sys.argv)

    # Set application style
    app.setStyle('Fusion')

    window = VesicleAnalysisGUI()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
