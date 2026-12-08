"""Real mouse-event coverage for Step 3 drawing and display-only boundaries."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
from PyQt6.QtCore import QPoint, QPointF, QEvent, Qt, QTimer
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog
from vesicle_analysis_gui import MaskEditorTab
from vesicle_mask_editor import ShapeDialog, circle_points, mask_contours, outline_pen, overlay_image


def crowded_field():
    yy, xx = np.indices((320, 320))
    image = np.full(xx.shape, 35., dtype=float)
    labels = np.zeros(xx.shape, np.uint16)
    for i, (x, y) in enumerate(((x, y) for y in range(20, 290, 30) for x in range(20, 290, 30)), 1):
        radius = np.hypot(xx-x, yy-y)
        labels[radius <= 12] = i
        image += 170*np.exp(-((radius-12)/1.2)**2)
    image += np.random.default_rng(704).normal(0, 3, image.shape)
    return image, labels


class Step3StabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tab = MaskEditorTab()
        self.tab.current_image, self.tab.current_mask = crowded_field()
        self.tab.mask_path = Path(self.temp.name)/'crowded.tif'
        tifffile.imwrite(self.tab.mask_path, self.tab.current_mask)
        self.original = self.tab.mask_path.read_bytes()
        self.tab.refresh_mask_ids()
        self.tab.resize(1100, 800)
        self.tab.show()
        self.app.processEvents()
        self.tab.fit_image_to_window()
        self.app.processEvents()

    def tearDown(self):
        for widget in self.app.topLevelWidgets():
            if isinstance(widget, ShapeDialog):
                widget.reject()
                widget.deleteLater()
        self.tab.close()
        self.tab.deleteLater()
        self.app.processEvents()
        self.temp.cleanup()

    def point(self, x, y):
        label = self.tab.display_label
        pm = label.pixmap()
        h, w = self.tab.current_mask.shape
        return QPoint(round((label.width()-pm.width())/2 + (x+.5)*pm.width()/w),
                      round((label.height()-pm.height())/2 + (y+.5)*pm.height()/h))

    def start_circle(self, start=(295, 295), end=(304, 295)):
        self.tab.set_mode('circle')
        label = self.tab.display_label
        QTest.mousePress(label, Qt.MouseButton.LeftButton, pos=self.point(*start))
        QTest.mouseMove(label, self.point(*end))
        self.app.processEvents()
        self.assertTrue(label.drawing)
        self.assertIsNotNone(label.circle_end)
        # Rendering this frame exercised the old crashing preview branch.
        self.assertFalse(label.grab().isNull())
        return self.point(*end)

    def finish_circle(self, end, action):
        failures, seen = [], []
        def act():
            dlg = self.app.activeModalWidget()
            try:
                self.assertIsInstance(dlg, ShapeDialog)
                seen.append(True)
                self.assertFalse(self.tab.display_label.drawing)
                self.assertIsNone(self.tab.display_label.circle_start)
                action(dlg)
            except Exception as exc:
                failures.append(exc)
            finally:
                if isinstance(dlg, QDialog) and dlg.isVisible():
                    dlg.reject()
        QTimer.singleShot(40, act)
        QTest.mouseRelease(self.tab.display_label, Qt.MouseButton.LeftButton, pos=end)
        self.assertEqual(seen, [True])
        if failures:
            raise failures[0]

    def test_circle_mouse_drag_enter_saves_then_undo_restores_original(self):
        before = self.tab.current_mask.copy()
        end = self.start_circle()
        self.finish_circle(end, lambda dlg: QTest.keyClick(dlg.canvas, Qt.Key.Key_Return))
        saved = tifffile.imread(self.tab.mask_path)
        self.assertGreater(np.count_nonzero(saved == 82), 100)
        np.testing.assert_array_equal(saved[before != 0], before[before != 0])
        np.testing.assert_array_equal(saved, self.tab.current_mask)
        self.tab.undo_mask_edit()
        np.testing.assert_array_equal(self.tab.current_mask, before)
        self.assertTrue(self.tab.save_mask(show_message=False))
        np.testing.assert_array_equal(tifffile.imread(self.tab.mask_path), before)

    def test_circle_cancel_and_tiny_drag_leave_file_unchanged(self):
        self.finish_circle(self.start_circle(), lambda dlg: QTest.keyClick(dlg, Qt.Key.Key_Escape))
        self.assertEqual(self.original, self.tab.mask_path.read_bytes())
        self.tab.set_mode('circle')
        QTest.mouseClick(self.tab.display_label, Qt.MouseButton.LeftButton, pos=self.point(295, 295))
        self.assertIn('centre to the rim', self.tab.status_label.text())
        self.assertEqual(self.original, self.tab.mask_path.read_bytes())

    def test_overlap_is_rejected_after_real_circle_drag(self):
        def reject_overlap(dlg):
            dlg.save()
            self.assertIn('Overlaps mask 1', dlg.note.text())
            self.assertEqual(dlg.result(), QDialog.DialogCode.Rejected)
        self.finish_circle(self.start_circle((20, 20), (27, 20)), reject_overlap)
        self.assertEqual(self.original, self.tab.mask_path.read_bytes())

    def test_switch_tool_and_escape_discard_unfinished_preview(self):
        self.start_circle()
        self.tab.set_mode('view')
        self.assertIsNone(self.tab.display_label.circle_start)
        self.assertFalse(self.tab.display_label.drawing)
        self.start_circle()
        QTest.keyClick(self.tab, Qt.Key.Key_Escape)
        self.assertIsNone(self.tab.display_label.circle_start)
        self.assertEqual(self.original, self.tab.mask_path.read_bytes())

    def test_mouse_callback_failure_is_reported_without_quitting(self):
        end = self.start_circle()
        with patch.object(self.tab, 'add_circle_shape', side_effect=RuntimeError('synthetic failure')):
            with self.assertLogs(level='ERROR'):
                QTest.mouseRelease(self.tab.display_label, Qt.MouseButton.LeftButton, pos=end)
        self.assertIn('synthetic failure', self.tab.status_label.text())
        self.assertFalse(self.tab.display_label.drawing)
        self.assertEqual(self.original, self.tab.mask_path.read_bytes())

    def test_failed_save_keeps_dialog_and_disk_unchanged(self):
        dlg = ShapeDialog(self.tab, 82, circle_points((295, 295), (304, 295)))
        with patch('vesicle_mask_editor.atomic_mask_write', side_effect=OSError('Read-only location')):
            dlg.save()
        self.assertIsNone(dlg.result_mask)
        self.assertIn('Read-only location', dlg.note.text())
        self.assertEqual(self.original, self.tab.mask_path.read_bytes())

    def test_display_controls_do_not_change_geometry_and_hide_edges_completely(self):
        before = self.tab.current_mask.copy()
        self.assertTrue(self.tab.show_outlines.isChecked())
        self.assertEqual(self.tab.outline_opacity.value(), 55)
        self.tab.mask_fill.setValue(0)
        with_edges = self.tab.display_label.grab().toImage()
        self.tab.show_outlines.setChecked(False)
        hidden = self.tab.display_label.grab().toImage()
        self.assertNotEqual(with_edges, hidden)
        self.tab.show_outlines.setChecked(True)
        self.tab.outline_opacity.setValue(0)
        self.assertEqual(hidden, self.tab.display_label.grab().toImage())
        self.tab.toggle_mask_overlay()
        self.assertEqual(hidden, self.tab.display_label.grab().toImage())
        np.testing.assert_array_equal(self.tab.current_mask, before)
        self.assertEqual(self.original, self.tab.mask_path.read_bytes())
        # Zero fill leaves membrane pixels unchanged, including at mask edges.
        gray = self.tab.display_gray()
        np.testing.assert_array_equal(overlay_image(gray, before, 0, self.tab.get_color_for_label),
                                      np.repeat(gray[..., None], 3, axis=2))
        pen = outline_pen('#ffffff', 55)
        self.assertTrue(pen.isCosmetic())
        self.assertEqual(pen.widthF(), 1)
        self.assertEqual(pen.style(), Qt.PenStyle.DashLine)

    def test_contours_support_holes_border_contact_and_sparse_ids(self):
        mask = np.zeros((40, 40), np.uint32)
        mask[:12, :12] = 100000
        mask[3:7, 3:7] = 0
        mask[24:28, 24:28] = 100000
        paths = mask_contours(mask)
        self.assertEqual(len(paths), 3)
        self.assertEqual({ident for ident, _ in paths}, {100000})
        self.assertEqual(min(p.boundingRect().left() for _, p in paths), -.5)

    def test_contour_cache_invalidates_after_delete_and_undo(self):
        original_paths = self.tab.mask_outline_paths()
        self.assertIs(original_paths, self.tab.mask_outline_paths())
        self.tab.set_mode('delete')
        QTest.mouseClick(self.tab.display_label, Qt.MouseButton.LeftButton, pos=self.point(20, 20))
        self.assertNotIn(1, [n for n, p in self.tab.mask_outline_paths()])
        self.tab.undo_mask_edit()
        self.assertIn(1, [n for n, p in self.tab.mask_outline_paths()])
        self.assertEqual(self.original, self.tab.mask_path.read_bytes())

    def test_zoomed_pixel_centres_select_the_correct_mask_pixel(self):
        self.tab.zoom_slider.setValue(2)
        for x, y in [(0, 0), (19, 20), (20, 20), (31, 20), (319, 319)]:
            self.assertEqual(self.tab.display_label.get_mask_coordinates(self.point(x, y)), (x, y))

    def test_left_click_does_not_discard_active_right_click_trace(self):
        self.tab.set_mode('draw')
        label = self.tab.display_label
        QTest.mouseClick(label, Qt.MouseButton.RightButton, pos=self.point(290, 290))
        # Offscreen QTest may coalesce an unpressed cursor move with the last
        # window's cursor position; dispatch the actual Qt move event explicitly.
        pos = self.point(305, 290)
        self.app.sendEvent(label, QMouseEvent(QEvent.Type.MouseMove, QPointF(pos),
                           QPointF(label.mapToGlobal(pos)), Qt.MouseButton.NoButton,
                           Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
        points = list(label.polygon_points)
        self.assertGreaterEqual(len(points), 2)
        QTest.mouseClick(label, Qt.MouseButton.LeftButton, pos=self.point(305, 290))
        self.assertTrue(label.tracing_active)
        self.assertEqual(label.polygon_points, points)
        QTest.keyClick(self.tab, Qt.Key.Key_Escape)
        self.assertFalse(label.tracing_active)
        self.assertEqual(self.original, self.tab.mask_path.read_bytes())
