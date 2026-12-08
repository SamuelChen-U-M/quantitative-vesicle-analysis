"""Step 5 regression: missing CSV rows and faithful measurement-region review."""
import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile

import compute_ratio_summary as summary
import measure_vesicles as measurement
from vesicle_io import load_mask, load_signal
from vesicle_regions import derive_regions
from vesicle_review import (ReviewGeometry, GeometryUnavailable, review_settings,
                            artifact_path, overlay_regions, boundary)

ROOT = Path(__file__).resolve().parents[1]


class ReviewGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.masks, cls.signals, cls.reference = [cls.root / name for name in ('Masks', 'Signal', 'Reference')]
        for path in (cls.masks, cls.signals, cls.reference):
            path.mkdir()
        yy, xx = np.indices((112, 112))
        radius = np.hypot(yy - 56, xx - 56)
        cls.labels = (radius <= 26).astype(np.uint16)
        # Object 2 is deliberately below the size filter, but must still exclude background pixels.
        cls.labels[(yy - 56)**2 + (xx - 88)**2 <= 2**2] = 2
        cls.mask_path = cls.masks / 'a_cp_masks.tif'
        tifffile.imwrite(cls.mask_path, cls.labels)
        cls.signal = 100 + 50 * np.exp(-.5 * ((radius - 23) / .8)**2)
        np.save(cls.signals / 'a.npy', cls.signal)
        np.save(cls.reference / 'a.npy', cls.signal)
        for kind in ('mask', 'membrane'):
            out = cls.root / kind
            args = ['--mask-dir', str(cls.masks), '--signal-dir', str(cls.signals),
                    '--out-dir', str(out), '--micron-per-pixel', '.23',
                    '--min-diameter-um', '4', '--membrane-method', 'band',
                    '--reference-kind', kind, '--camera-offset', '100']
            if kind != 'mask':
                args += ['--reference-dir', str(cls.reference)]
            with contextlib.redirect_stdout(io.StringIO()):
                measurement.main(args)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def review(self, kind='membrane', **changes):
        directory = self.root / kind
        rows, _ = summary.read_measurement_rows(directory)
        rows = {int(row['vesicle_id']): row for row in rows}
        kwargs = dict(directory=directory, mask_path=self.mask_path, labels=self.labels,
                      signal=self.signal, rows=rows, settings=review_settings(directory))
        kwargs.update(changes)
        return ReviewGeometry(**kwargs)

    def test_reference_regions_match_measurement_pixels_and_csv_means(self):
        review = self.review()
        layers = review.layers()
        row = review.rows[1]
        for name in ('membrane', 'lumen', 'outside'):
            self.assertEqual(int(layers[name].sum()), int(row[name + '_area_px']))
            self.assertAlmostEqual(float(self.signal[layers[name]].mean()), float(row[name + '_mean_intensity']))

    def test_mask_geometry_uses_saved_settings(self):
        review = self.review('mask')
        expected = derive_regions(self.labels == 1, self.labels, review.geometry, np.isfinite(self.signal))
        for name in ('membrane', 'lumen', 'outside'):
            np.testing.assert_array_equal(review.layers()[name], expected[name])

    def test_sub_size_filter_object_has_no_row_but_still_excludes_neighbours(self):
        review = self.review()
        self.assertEqual(set(review.rows), {1})
        self.assertTrue((self.labels == 2).any())
        self.assertFalse(review.layers(2)['membrane'].any())
        from scipy.ndimage import distance_transform_edt
        near = distance_transform_edt(self.labels != 2) <= review.geometry.neighbour_margin_px
        self.assertFalse((review.layers()['outside'] & near).any())

    def test_saved_subpixel_contour_is_used(self):
        review = self.review()
        self.assertEqual(review.placements['1']['status'], 'ok')
        self.assertFalse(np.array_equal(review.layers()['contour'], boundary(self.labels == 1)))

    def test_changed_original_mask_disables_reference_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / self.mask_path.name
            altered = self.labels.copy(); altered[0, 0] = 9
            tifffile.imwrite(path, altered)
            with self.assertRaisesRegex(GeometryUnavailable, 'Mask changed'):
                self.review(mask_path=path, labels=altered)

    def test_moved_results_resolve_windows_recorded_paths_locally(self):
        review = self.review()
        row = review.rows[1]
        name = Path(row['geometry_metadata_file']).name
        self.assertEqual(artifact_path(self.root / 'membrane', 'C:\\old\\Results\\Measurement_geometry\\' + name),
                         self.root / 'membrane' / 'Measurement_geometry' / name)

    def test_missing_settings_do_not_invent_compartment_widths(self):
        with self.assertRaisesRegex(GeometryUnavailable, 'settings are missing'):
            self.review(settings={})

    def test_segmentation_only_has_no_fluorescence_overlay(self):
        with self.assertRaisesRegex(GeometryUnavailable, 'Segmentation-only'):
            self.review(settings={'measurement_mode': 'segmentation'})

    def test_missing_rows_do_not_invent_measured_regions(self):
        with self.assertRaisesRegex(GeometryUnavailable, 'No measurement rows'):
            self.review(rows={})

    def test_nonfinite_signal_pixels_are_excluded(self):
        review = self.review()
        signal = self.signal.copy()
        signal[review.layers()['membrane']] = np.nan
        rows = {1: dict(review.rows[1], membrane_area_px=0)}
        altered = self.review(signal=signal, rows=rows)
        self.assertFalse(altered.layers()['membrane'].any())

    def test_reconstruction_mismatch_is_visible_instead_of_plausible_wrong_overlay(self):
        review = self.review('mask')
        review.rows[1]['membrane_area_px'] = '-1'
        with self.assertRaisesRegex(GeometryUnavailable, 'pixels differ'):
            review.layers()

    def test_null_provenance_is_reported_as_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'measurement_provenance.json').write_text('null')
            with self.assertRaisesRegex(GeometryUnavailable, 'no valid settings'):
                review_settings(tmp)

    def test_region_rendering_does_not_modify_original_data(self):
        review = self.review()
        rgb = np.full((*self.labels.shape, 3), 20, dtype=np.uint8)
        before = rgb.copy()
        render = overlay_regions(rgb, review.layers(), {'membrane', 'contour'})
        np.testing.assert_array_equal(rgb, before)
        self.assertFalse(np.array_equal(rgb, render))
        np.testing.assert_array_equal(self.labels, load_mask(self.mask_path))


class MissingMeasurementRowTests(unittest.TestCase):
    def test_missing_row_with_selected_metric_no_longer_calls_get_on_none(self):
        tree = ast.parse((ROOT / 'vesicle_analysis_gui.py').read_text(encoding='utf-8'))
        namespace = {'summary_backend': summary}
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in ('parse_qc_flags', 'enforced_qc_flags')]
        exec(compile(ast.Module(functions, []), '<Step5>', 'exec'), namespace)
        self.assertEqual(namespace['enforced_qc_flags'](None, [], 'membrane_to_outside_ratio'), [])
        self.assertEqual(namespace['enforced_qc_flags'](
            {'qc_flags': 'low_circularity'}, [], 'membrane_to_outside_ratio'), ['low_circularity'])


try:
    from PyQt6.QtWidgets import QApplication, QListWidgetItem
    from PyQt6.QtCore import Qt
    import vesicle_analysis_gui as gui
    QT_AVAILABLE = True
except ImportError:
    QT_AVAILABLE = False


@unittest.skipUnless(QT_AVAILABLE, 'PyQt6 unavailable')
class ReviewGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tab = gui.ThresholdValidationTab()
        self.tab.metric_combo.addItem('membrane_to_outside_ratio', 'membrane_to_outside_ratio')
        self.tab.channel_combo.addItem('561', '561')
        self.tab.current_mask_path = Path('a_cp_masks.tif')
        self.labels = np.zeros((40, 40), dtype=int)
        self.labels[8:24, 8:24] = 1
        self.labels[30:32, 30:32] = 2
        self.tab.current_mask = self.labels
        self.tab.current_signal = np.ones((40, 40)) * 100
        self.tab.rows_by_key = {('a_cp_masks.tif', '561', 1):
            dict(membrane_to_outside_ratio='2', qc_flags='', qc_pass='True')}

    def tearDown(self):
        self.tab.close()
        self.tab.deleteLater()

    def test_image_with_objects_and_missing_row_still_displays(self):
        self.tab.update_display()
        self.assertFalse(self.tab.display_label.pixmap().isNull())
        text = self.tab.status_label.text()
        self.assertIn('1 usable values', text)
        self.assertIn('1 unavailable', text)
        self.assertIn('1 mask label(s) have no measurement row', text)

    def test_hide_outlines_does_not_change_counts(self):
        self.tab.update_display()
        text = self.tab.status_label.text()
        self.tab.show_outlines.setChecked(False)
        self.assertEqual(self.tab.status_label.text(), text)

    def test_zero_objects_is_valid_image_not_a_none_error(self):
        self.tab.current_mask[:] = 0
        self.tab.update_display()
        self.assertIn('0 usable values, 0 with enforced QC flags', self.tab.status_label.text())

    def test_all_nonfinite_image_displays_without_percentile_error(self):
        self.tab.current_signal[:] = np.nan
        self.tab.update_display()
        self.assertFalse(self.tab.display_label.pixmap().isNull())

    def test_threshold_mode_marks_unmeasured_objects_yellow(self):
        self.tab.review_mode_combo.setCurrentIndex(1)
        self.assertEqual(tuple(self.tab._last_display_rgb[30, 30]), (255, 215, 0))
        self.assertEqual(tuple(self.tab._last_display_rgb[8, 8]), (0, 255, 0))

    def test_saved_plane_is_used_instead_of_automatic_max_projection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'stack.npy'
            stack = np.stack([np.ones((20, 20)), np.full((20, 20), 9)])
            np.save(path, stack)
            plane, note = self.tab._load_display_plane(path, {'signal_plane': 0})
            np.testing.assert_array_equal(plane, stack[0])
            self.assertIn('recorded by Step 4', note)

    def test_geometry_toggles_render_real_compartments(self):
        settings = dict(membrane_half_width_um=.47, lumen_gap_um=.47,
                        outside_gap_um=.47, outside_width_um=1.17,
                        micron_per_pixel=.23, neighbour_margin_um=.7)
        self.tab.review_geometry = ReviewGeometry('.', self.tab.current_mask_path,
            self.labels, self.tab.current_signal, {1: self.tab._row_for_label(1)}, settings)
        self.tab.update_display()
        filled = self.tab._last_display_rgb.copy()
        self.tab.geometry_elements['membrane'].setChecked(False)
        self.assertFalse(np.array_equal(filled, self.tab._last_display_rgb))


if __name__ == '__main__':
    unittest.main()
