"""Quick Save preserves review intent, resumes geometry and defers measurement safely."""
import copy
import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PyQt6.QtWidgets import QApplication, QMessageBox

from compute_ratio_summary import read_measurement_rows
from test_review_session import full_run, METRIC
from vesicle_alignment import transform_points
from vesicle_analysis_gui import ThresholdValidationTab
from vesicle_field_review import geometry_directory, recheck, status
from vesicle_io import find_signal_for_mask, load_mask, load_signal
from vesicle_metrics import metric_qc_flags
from vesicle_outline import extract_outline
from vesicle_review import ReviewGeometry
from vesicle_review_draft import stage_object, restore_overlay, override_file
from vesicle_review_session import ReviewSession, identity, records, included, publish_session


class DeferredReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.original = tempfile.TemporaryDirectory()
        cls.raw = Path(cls.original.name)
        full_run(cls.raw, 2)

    @classmethod
    def tearDownClass(cls):
        cls.original.cleanup()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / 'Results'
        shutil.copytree(self.raw / 'Results', self.source)
        self.rows, _ = read_measurement_rows(self.source)
        self.session = ReviewSession(self.source, self.rows)
        self.field = [r for r in self.rows if r['mask_file'] == self.rows[0]['mask_file']]
        self.artifact = self.field[0]['correction_artifact']

    def tearDown(self):
        self.temp.cleanup()

    def geometry(self, session=None):
        session = session or self.session
        mask = self.raw / 'Masks' / self.field[0]['mask_file']
        signal, _ = load_signal(find_signal_for_mask(mask.name, self.raw / 'Signal/561'))
        settings = json.loads((self.source / 'measurement_provenance.json').read_text())['settings']
        result = ReviewGeometry(geometry_directory(session, self.artifact), mask, load_mask(mask), signal,
                                {int(r['vesicle_id']): session.effective(r) for r in self.field}, settings)
        restore_overlay(session, self.artifact, result)
        return result

    def edit(self, n=0, scale=.97, reinstate=True, session=None):
        session = session or self.session
        geometry = self.geometry(session)
        ident = int(self.field[n]['vesicle_id'])
        points = extract_outline(geometry.measured == ident)
        points = points.mean(axis=0) + scale * (points - points.mean(axis=0))
        native = transform_points(points, np.linalg.inv(geometry.correction_data['alignment']['matrix_rc']))
        kwargs = dict(labels=geometry.labels, measured=geometry.measured,
                      matrix=geometry.correction_data['alignment']['matrix_rc'], object_id=ident,
                      metric=METRIC, reinstate=reinstate,
                      arrays=(geometry.correction_arrays['manual_add'], geometry.correction_arrays['manual_remove']))
        stage_object(session, self.field, {'outlines': {str(ident): native.tolist()}}, **kwargs)
        return native, kwargs

    def test_save_runs_no_measurement_keeps_choices_and_marks_values_stale(self):
        self.session.decide([self.field[1]], METRIC, 'include')
        self.session.decide([self.field[2]], METRIC, 'exclude')
        neighbors = [records(self.session.effective(r)) for r in self.field[1:3]]
        before = (self.source / 'current_measurements.json').read_bytes()
        with patch('measure_vesicles.process_channel', side_effect=AssertionError('measurement during Save')):
            self.edit()
        self.assertTrue(included(self.session.effective(self.field[0])))
        self.assertEqual([records(self.session.effective(r)) for r in self.field[1:3]], neighbors)
        self.assertIn('review_recalculation_pending', metric_qc_flags(self.session.effective(self.field[0]), METRIC))
        self.assertEqual(status(self.session.effective(self.field[0]), METRIC), 'included')
        self.assertEqual(self.session.data['schema_version'], 2)
        self.assertEqual((self.source / 'current_measurements.json').read_bytes(), before)
        bundle = self.session.bundle_path(self.session.data['pending'][self.artifact]['bundle'])
        self.assertEqual({p.name for p in bundle.iterdir()}, {'Override'})

    def test_multiple_edits_resume_and_image_approval_keeps_include_exclude(self):
        self.session.decide([self.field[2]], METRIC, 'exclude')
        first, _ = self.edit(0)
        second, _ = self.edit(1)
        resumed = ReviewSession(self.source, self.rows)
        data = json.loads(override_file(resumed, self.artifact).read_text())
        for row, points in zip(self.field[:2], [first, second]):
            np.testing.assert_array_equal(data['outlines'][row['vesicle_id']], points)
        a, b = self.geometry(), self.geometry(resumed)
        np.testing.assert_array_equal(a.measured, b.measured)
        resumed.decide(self.field, METRIC, 'image')
        self.assertTrue(all(included(resumed.effective(r)) for r in self.field[:2]))
        self.assertEqual(status(resumed.effective(self.field[2]), METRIC), 'excluded')
        resumed.decide([self.field[3]], METRIC, 'include')
        self.assertTrue(included(resumed.effective(self.field[3])))

    def test_failed_atomic_save_rolls_back_and_leaves_previous_bundle_usable(self):
        self.edit()
        before = copy.deepcopy(self.session.data)
        disk = (self.session.path / 'session.json').read_bytes()
        bundles = set((self.session.path / 'Fields').iterdir())
        with patch.object(self.session, 'save', side_effect=OSError('disk full')), self.assertRaises(OSError):
            self.edit(1)
        self.assertEqual(self.session.data, before)
        self.assertEqual((self.session.path / 'session.json').read_bytes(), disk)
        self.assertEqual(set((self.session.path / 'Fields').iterdir()), bundles)
        self.geometry(ReviewSession(self.source, self.rows))

    def test_save_without_include_preserves_exclusion(self):
        self.session.decide([self.field[0]], METRIC, 'exclude')
        self.edit(reinstate=False)
        self.assertEqual(status(self.session.effective(self.field[0]), METRIC), 'excluded')

    def test_optional_recheck_replaces_pending_values_and_remains_resumable(self):
        self.edit()
        recheck(self.session, self.field, self.raw / 'Masks', self.raw / 'Signal', {},
                object_id=int(self.field[0]['vesicle_id']), metric=METRIC)
        self.assertFalse(self.session.effective(self.field[0]).get('_review_pending'))
        measured = self.session.effective(self.field[0])[METRIC]
        self.edit(1)
        resumed = ReviewSession(self.source, self.rows)
        self.assertEqual(resumed.effective(self.field[0])[METRIC], measured)
        self.assertTrue(resumed.effective(self.field[0])['_review_pending'])
        self.assertTrue(resumed.data['pending'][self.artifact]['preview_bundle'])
        self.geometry(resumed)

    def test_deferred_publication_matches_recheck_then_publication(self):
        self.session.decide([self.field[2]], METRIC, 'exclude')
        self.edit(0)
        self.edit(1)
        # Both routes start from exactly the same saved outlines and decisions.
        snapshot = self.root / 'snapshot'
        shutil.copytree(self.session.path, snapshot)
        first = self.root / 'Deferred'
        publish_session(self.session, self.raw / 'Masks', self.raw / 'Signal', first)
        shutil.copytree(snapshot, self.session.path, dirs_exist_ok=True)
        immediate = ReviewSession(self.source, self.rows)
        recheck(immediate, self.field, self.raw / 'Masks', self.raw / 'Signal', {})
        second = self.root / 'Checked'
        publish_session(immediate, self.raw / 'Masks', self.raw / 'Signal', second)
        a = {identity(r): r for r in read_measurement_rows(first)[0]}
        b = {identity(r): r for r in read_measurement_rows(second)[0]}
        self.assertEqual(set(a), set(b))
        numerical = 0
        for key in a:
            for name, value in a[key].items():
                try: x, y = float(value), float(b[key][name])
                except (ValueError, TypeError): continue
                self.assertTrue((math.isnan(x) and math.isnan(y)) or x == y, (key, name, x, y))
                numerical += 1
            self.assertEqual(a[key]['qc_flags'], b[key]['qc_flags'])
        self.assertGreater(numerical, 100)
        self.assertTrue(included(a[identity(self.field[0])]))
        self.assertEqual(status(a[identity(self.field[2])], METRIC), 'excluded')

    def test_gui_save_keeps_display_and_allows_next_object_without_rereading_images(self):
        tab = ThresholdValidationTab()
        tab.csv_dir_edit.setText(str(self.source)); tab.mask_dir_edit.setText(str(self.raw / 'Masks'))
        tab.signal_dir_edit.setText(str(self.raw / 'Signal')); tab.load_validation_data()
        view = tab.image_review; view.filter.setCurrentIndex(1)
        first = view.groups[view.key]; ident = int(first[0]['vesicle_id'])
        try:
            from PyQt6.QtCore import Qt
            from PyQt6.QtTest import QTest
            tab.show(); tab.activateWindow(); view.canvas.setFocus(); self.app.processEvents()
            view.begin_edit(ident)
            QTest.keyClick(view.canvas, Qt.Key.Key_Return)
            self.assertEqual(view.edit_id, ident)  # nothing to save; never advance
            view.canvas.history.append((view.canvas.points.copy(), view.canvas.add.copy(), view.canvas.remove.copy()))
            center = view.canvas.points.mean(axis=0)
            view.canvas.points = center + .97 * (view.canvas.points - center)
            view.edit_buttons()
            with patch('measure_vesicles.process_channel', side_effect=AssertionError('Save ran measurement')), \
                 patch.object(view, 'show_field', side_effect=AssertionError('Save reread field')), \
                 patch.object(QMessageBox, 'warning', side_effect=AssertionError('Save failed')):
                view.recheck_btn.setFocus()
                QTest.keyClick(view.recheck_btn, Qt.Key.Key_Return)
            self.assertIsNone(view.edit_id)
            self.assertTrue(view.deferred_field())
            self.assertTrue(view.accept.isEnabled())
            # Keypad Enter outside the editor validates the rest of THIS field
            # and advances once. Previously excluded objects stay excluded.
            view.decision(int(first[1]['vesicle_id']), 'exclude')
            original_key = view.key
            QTest.keyClick(view.canvas, Qt.Key.Key_Enter, Qt.KeyboardModifier.KeypadModifier)
            self.assertNotEqual(view.key, original_key)
            self.assertTrue(all(included(view.session.effective(r)) for r in first if r != first[1]))
            self.assertEqual(status(view.session.effective(first[1]), METRIC), 'excluded')
            view.reset_filter(prefer=original_key)
            self.assertIn('pending publication', view.legend.text())
            saved = view.labels.copy()
            view.show_field()
            np.testing.assert_array_equal(view.labels, saved)
            view.begin_edit(ident)
            self.assertTrue(view.recheck_btn.isEnabled())
            self.assertFalse(view.save_btn.isEnabled())
            view.recheck_btn.click()
            self.assertFalse(view.deferred_field())
            self.assertIsNone(view.edit_id)
        finally:
            tab.close()


if __name__ == '__main__':
    unittest.main()
