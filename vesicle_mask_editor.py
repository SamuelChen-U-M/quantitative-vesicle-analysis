"""Step 3 segmentation editing, using the same rim controls as Step 5."""
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
from functools import wraps
import logging
from PyQt6.QtCore import Qt, QPointF, QRectF
from PyQt6.QtGui import QPainter, QPen, QColor, QPolygonF
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
                             QComboBox, QSpinBox, QDialogButtonBox, QCheckBox)
from vesicle_review_canvas import FieldCanvas
from vesicle_outline import rasterize


def circle_points(start, end):
    x, y = start
    radius = np.hypot(end[0]-x, end[1]-y)
    if radius < 1.5:
        raise ValueError("Drag from the centre to the rim to set the radius.")
    t = np.linspace(0, 2*np.pi, min(768, max(48, int(2*np.pi*radius))), endpoint=False)
    return np.column_stack((y+radius*np.sin(t), x+radius*np.cos(t)))


def replace_shape(labels, ident, points):
    mask = rasterize(points, labels.shape)
    conflicts = np.unique(labels[mask & (labels != ident) & (labels != 0)])
    if len(conflicts):
        raise ValueError("Overlaps mask " + ", ".join(map(str, conflicts)) + ". Adjust the outline.")
    result = labels.astype(np.result_type(labels.dtype, np.min_scalar_type(ident)), copy=True)
    result[result == ident] = 0
    result[mask] = ident
    return result


def overlay_image(gray, labels, percent, color_for):
    """Fill only. Boundaries are painted separately at one screen pixel wide."""
    rgb = np.repeat(gray[..., None], 3, axis=2)
    occupied = labels != 0
    ids, inverse = np.unique(labels[occupied], return_inverse=True)
    if len(ids):
        colors = np.asarray([color_for(int(i)) for i in ids])[inverse.ravel()]
        alpha = np.clip(percent / 100., 0, 1)
        rgb[occupied] = rgb[occupied] * (1-alpha) + colors * alpha
    return rgb


def mask_contours(labels):
    """Contour each tight bounding box, including holes and border contacts."""
    from skimage.measure import find_contours
    from vesicle_review_labels import object_boxes
    paths = []
    for ident, (x0, y0, x1, y1) in object_boxes(labels).items():
        x0, y0, x1, y1 = (int(v + .5) for v in (x0, y0, x1, y1))
        crop = np.pad(labels[y0:y1, x0:x1] == ident, 1)
        for points in find_contours(crop, .5):
            polygon = QPolygonF([QPointF(float(x+x0-1), float(y+y0-1)) for y, x in points])
            paths.append((ident, polygon))
    return paths


def outline_pen(color, opacity):
    color = QColor(color)
    color.setAlphaF(np.clip(opacity / 100., 0, 1))
    pen = QPen(color, 1, Qt.PenStyle.DashLine)
    pen.setCosmetic(True)  # One logical screen pixel, even when zoomed in.
    return pen


def paint_mask_contours(painter, paths, color_for, opacity, skip=None):
    painter.setBrush(Qt.BrushStyle.NoBrush)
    for ident, polygon in paths:
        if ident != skip:
            painter.setPen(outline_pen(QColor(*color_for(ident)), opacity))
            painter.drawPolygon(polygon)


def guard_mask_event(method):
    """Contain a failed Qt mouse callback so the application remains usable."""
    @wraps(method)
    def guarded(self, *args):
        try:
            return method(self, *args)
        except Exception as exc:
            logging.exception("Step 3 mask interaction failed")
            self.cancel_gesture()
            self.parent_tab.status_label.setText(f"Mask action stopped: {exc}")
    return guarded


class MaskShapeCanvas(FieldCanvas):
    """Step 3 presentation; Step 5's canvas and editing semantics stay unchanged."""
    def __init__(self, tab, ident):
        super().__init__()
        self.tab, self.ident = tab, ident
        self.outlines_visible = tab.show_outlines.isChecked() and tab.show_mask_overlay
        self.outline_opacity = tab.outline_opacity.value()
        self.paths = tab.mask_outline_paths()

    def paintEvent(self, event):
        p = QPainter(self)
        try:
            p.fillRect(self.rect(), QColor('#191c20'))
            if self.image is None:
                return
            scale, left, top = self.geometry_map()
            p.translate(left, top)
            p.scale(scale, scale)
            p.drawImage(QRectF(-.5, -.5, self.image.width(), self.image.height()), self.image)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            if not self.outlines_visible:
                return
            paint_mask_contours(p, self.paths, self.tab.get_color_for_label, self.outline_opacity, self.ident)
            if self.points is not None:
                if not np.array_equal(self.start, self.points):
                    p.setPen(outline_pen('#ffffff', self.outline_opacity * .55))
                    p.drawPolygon(QPolygonF([QPointF(x, y) for y, x in self.start]))
                p.setPen(outline_pen('#3ef8f4', self.outline_opacity))
                p.drawPolygon(QPolygonF([QPointF(x, y) for y, x in self.points]))
        finally:
            p.end()


def atomic_mask_write(path, mask):
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, prefix=".mask-", delete=False) as handle:
        temp = Path(handle.name)
    try:
        if path.suffix.lower() == ".npy":
            with temp.open("wb") as f:
                np.save(f, mask, allow_pickle=False)
        elif path.suffix.lower() in (".tiff", ".tif"):
            import tifffile
            tifffile.imwrite(temp, mask)
        else:
            from PIL import Image
            Image.fromarray(mask).save(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


class ShapeDialog(QDialog):
    def __init__(self, tab, ident, points):
        super().__init__(tab)
        self.setWindowTitle(f"Edit mask · Object {ident}")
        self.resize(720, 620)
        self.result_mask = None
        self.tab, self.ident = tab, ident
        layout = QVBoxLayout(self)
        help_text = QLabel("Drag the cyan dashed rim to reshape, or drag inside to move. Faint white: starting outline.")
        help_text.setWordWrap(True)
        layout.addWidget(help_text)
        self.canvas = MaskShapeCanvas(tab, ident)
        layout.addWidget(self.canvas, 1)
        row = QHBoxLayout()
        layout.addLayout(row)
        row.addWidget(QLabel("Rim drag reach"))
        reach = QComboBox()
        reach.addItems(["Small", "Medium", "Large"])
        reach.setCurrentIndex(1)
        self.canvas.reach = .16
        reach.currentIndexChanged.connect(lambda i: setattr(self.canvas, "reach", (.08, .16, .24)[i]))
        row.addWidget(reach)
        row.addWidget(QLabel("Mask fill"))
        self.fill = QSpinBox()
        self.fill.setRange(0, 80)
        self.fill.setSuffix("%")
        self.fill.setValue(tab.mask_fill.value())
        row.addWidget(self.fill)
        undo = QPushButton("Undo drag")
        undo.setAutoDefault(False)
        undo.clicked.connect(self.canvas.undo_drag)
        row.addWidget(undo)
        display_row = QHBoxLayout()
        layout.addLayout(display_row)
        self.outlines = QCheckBox("Show dashed outlines")
        self.outlines.setChecked(self.canvas.outlines_visible)
        self.opacity = QSpinBox()
        self.opacity.setRange(0, 100)
        self.opacity.setSuffix("%")
        self.opacity.setValue(self.canvas.outline_opacity)
        display_row.addWidget(self.outlines)
        display_row.addWidget(QLabel("Outline opacity"))
        display_row.addWidget(self.opacity)
        display_row.addStretch()
        self.outlines.toggled.connect(self.update_outlines)
        self.opacity.valueChanged.connect(self.update_outlines)
        self.note = QLabel("")
        layout.addWidget(self.note)
        self.canvas.notice.connect(self.note.setText)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Save)
        save = buttons.button(QDialogButtonBox.StandardButton.Save)
        save.setText("Save mask (Enter)")
        save.setDefault(True)
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.refresh_image()
        self.fill.valueChanged.connect(self.refresh_image)
        empty = np.zeros(tab.current_mask.shape, bool)
        self.canvas.begin(points, empty, empty)

    def refresh_image(self, *unused):
        rgb = overlay_image(self.tab.display_gray(), self.tab.current_mask,
                            self.fill.value(), self.tab.get_color_for_label)
        self.canvas.image_data(rgb, self.tab.current_mask, {})

    def update_outlines(self, *unused):
        self.canvas.outlines_visible = self.outlines.isChecked()
        self.canvas.outline_opacity = self.opacity.value()
        self.canvas.update()

    def save(self):
        try:
            proposed = replace_shape(self.tab.current_mask, self.ident, self.canvas.points)
            self.tab.write_label_mask(proposed)
        except (ValueError, OSError, RuntimeError) as exc:
            self.note.setText(str(exc))
            return
        self.result_mask = proposed
        self.accept()
