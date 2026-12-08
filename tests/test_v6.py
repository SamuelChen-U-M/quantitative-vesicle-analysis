"""v6 regression tests for measurement integrity and requested workflow changes."""
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import measure_vesicles as mv
import compute_ratio_summary as summary
import vesicle_timecourse as tc
from vesicle_regions import CompartmentGeometry, derive_regions, image_background, membrane_radial_profile
from vesicle_io import saturation_evidence
from vesicle_editor import MaskHistory

class V6Tests(unittest.TestCase):
    def setUp(self):
        yy, xx = np.mgrid[:128, :128]
        self.radius = np.hypot(yy-64, xx-64)
        self.labels = (self.radius <= 26).astype(np.int32)
        self.geometry = CompartmentGeometry(.47, .47, .47, 1.17, .23)
        self.regions = derive_regions(self.labels > 0, self.labels, self.geometry)
        self.image = np.full(self.labels.shape, 100.)
        self.image[self.regions['membrane']] = 300

    def measure(self, image, method='band'):
        options = mv.build_parser().parse_args(['--mask-dir', '.', '--signal-dir', '.',
            '--micron-per-pixel', '.23', '--membrane-method', method])
        return mv.measure_one_object(1, self.labels, image, image, self.geometry,
            image_background(image, self.labels, 12), 100, 'user', 4095, options, (0,4095))

    def test_saturated_annulus_rejects_corrected_but_not_raw_band(self):
        self.image[self.regions['outside']] = 4095
        row = self.measure(self.image)
        self.assertIn('saturated_outside', row['qc_flags'])
        self.assertTrue(summary.qc_excluded(row, [], 'membrane_background_corrected_mean'))
        self.assertFalse(summary.qc_excluded(row, [], 'membrane_mean_intensity'))

    def test_clipped_guard_is_flagged_for_profile(self):
        self.image[self.regions['lumen']] = 200
        self.image[(self.radius > 28.3) & (self.radius < 29.2)] = 4095
        row = self.measure(self.image, 'profile')
        self.assertIn('saturated_profile', row['qc_flags'])
        self.assertTrue(summary.qc_excluded(row, [], 'membrane_profile_peak_mean'))

    def test_projection_keeps_raw_clipping_evidence(self):
        stack = np.stack([self.image, self.image])
        stack[0,64,90] = 4095
        self.assertLess(stack.mean(axis=0)[64,90], 4095)
        self.assertEqual(saturation_evidence(stack, projection='mean')[64,90], 4095)
        self.assertEqual(saturation_evidence(stack, plane=1)[64,90], 300)

    def test_log_profile_ratios_retain_profile_saturation(self):
        row=dict(qc_flags='saturated_profile', qc_pass=False, membrane_method='profile')
        for metric in ('membrane_to_outside_ratio','membrane_enrichment_ratio'):
            self.assertTrue(summary.qc_excluded(row, [], metric))
            self.assertTrue(summary.qc_excluded(row, [], 'log2_'+metric))

    def test_no_half_height_crossings_is_unavailable(self):
        result = membrane_radial_profile(np.full(self.labels.shape,200.), self.labels>0,
                                        self.labels,self.geometry,100)
        self.assertTrue(np.isnan(result['fwhm_mean']))

    def test_band_aliases_and_timecourse_agree(self):
        row = self.measure(self.image)
        row.update(membrane_method='band', measured=True, qc_require=True,
                   qc_allowed_flags='', qc_excluded=True)
        for metric in ('membrane_background_corrected_mean', 'membrane_integrated_intensity',
                       'membrane_to_outside_ratio', 'membrane_to_outside_ratio_band'):
            self.assertFalse(summary.qc_excluded(row, [], metric))
        self.assertEqual(tc.usable_value(row, 'membrane_background_corrected_mean'), 200)

    def run_data(self, root, extra=(), broken=False):
        masks, signal, out = [root/x for x in ('Masks','Signal','Results')]
        masks.mkdir(exist_ok=True); signal.mkdir(exist_ok=True)
        np.save(masks/'a_cp_masks.npy', self.labels)
        np.save(signal/'a.npy',self.image)
        if broken:
            np.save(masks/'b_cp_masks.npy', self.labels)
            np.save(signal/'b.npy',np.zeros((2,2)))
        with contextlib.redirect_stdout(io.StringIO()):
            mv.main(['--mask-dir',str(masks),'--signal-dir',str(signal),'--out-dir',str(out),
                     '--micron-per-pixel','.23','--membrane-method','band',
                     '--saturation-level','4095',*extra])
        return out

    def test_failed_run_preserves_previous_publication(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            out=self.run_data(root)
            old=(out/'current_measurements.json').read_bytes()
            with self.assertRaisesRegex(ValueError,'Invalid input'):
                self.run_data(root, broken=True)
            self.assertEqual((out/'current_measurements.json').read_bytes(), old)
            self.assertEqual(len(summary.read_measurement_rows(out)[0]),1)
            self.assertFalse(list(root.glob('*.pending-*')))

    def test_missing_requested_raw_reference_is_error(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); raw=root/'Raw';raw.mkdir()
            np.save(raw/'other.npy',self.image)
            with self.assertRaises(RuntimeError):
                self.run_data(root,['--saturation-reference-dir',str(raw)])
            self.assertFalse((root/'Results/current_measurements.json').exists())

    def test_geometry_hash_is_enforced(self):
        with tempfile.TemporaryDirectory() as folder:
            out=self.run_data(Path(folder))
            path=out/'current_measurements.json';manifest=json.loads(path.read_text())
            manifest['geometry_files']=[dict(name='missing.tif',sha256='0'*64)]
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'Geometry artifact'):
                summary.read_measurement_rows(out)

    def test_fast_counts_include_empty_fields_and_no_fluorescence(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); masks=root/'Masks';masks.mkdir()
            np.save(masks/'b_cp_masks.npy',np.zeros_like(self.labels))
            out=self.run_data(root,['--measurement-mode','segmentation','--reference-kind','membrane',
                                   '--reference-dir',str(root/'missing')])
            with (out/'segmentation_counts_by_condition.csv').open() as f: counts=list(csv.DictReader(f))
            self.assertEqual(sum(int(r['n_images']) for r in counts),2)
            self.assertEqual(sum(int(r['n_segmented']) for r in counts),1)
            rows,_=summary.read_measurement_rows(out)
            self.assertNotIn('lumen_mean_intensity',rows[0])
            self.assertEqual(float(rows[0]['centroid_x_px']),64)
            self.assertFalse((out/'Measurement_geometry').exists())

    def test_undo_snapshots_are_independent_and_reset(self):
        history=MaskHistory(max_steps=2)
        mask=self.labels.copy();history.push(mask);mask[:]=0
        np.testing.assert_array_equal(history.undo(mask),self.labels)
        history.push(mask);history.clear();self.assertIsNone(history.undo(mask))

    def test_fast_pixel_units_do_not_inherit_confocal_scale(self):
        with tempfile.TemporaryDirectory() as folder:
            out=self.run_data(Path(folder), ['--measurement-mode','segmentation','--pixel-units-only'])
            rows,_=summary.read_measurement_rows(out)
            row=rows[0]
            self.assertEqual(row['area_um2'], '')
            self.assertEqual(row['micron_per_pixel'], '')
            self.assertEqual(int(row['area_px']), int(self.labels.sum()))
            self.assertEqual(float(row['centroid_x_px']),64)

    def test_fast_physical_filter_requires_calibration(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError,'physical size filter'):
                self.run_data(Path(folder), ['--measurement-mode','segmentation',
                    '--pixel-units-only','--min-diameter-um','5'])

    def test_fast_all_empty_acquisitions_publish_zero_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            self.labels[:]=0
            out=self.run_data(Path(folder), ['--measurement-mode','segmentation','--pixel-units-only'])
            with (out/'segmentation_counts_by_condition.csv').open() as f:
                counts=list(csv.DictReader(f))
            self.assertEqual(counts[0]['n_segmented'],'0')
            with (out/'segmentation_objects.csv').open() as f:
                reader=csv.DictReader(f)
                self.assertIn('area_px', reader.fieldnames)
                self.assertIn('micron_per_pixel', reader.fieldnames)
                self.assertEqual(list(reader),[])


class CalibrationTests(unittest.TestCase):
    def write_gen5(self, path, width=20, height=10, microns_x=6.4, microns_y=3.2, ceiling=65520):
        import tifffile
        description=(f'<BTIImageMetaData><PixelWidth>{width}</PixelWidth>'
            f'<PixelHeight>{height}</PixelHeight><ImageWidthMicrons>{microns_x}</ImageWidthMicrons>'
            f'<ImageHeightMicrons>{microns_y}</ImageHeightMicrons>'
            f'<SaturationLevel>{ceiling}</SaturationLevel><ObjectiveSize>20</ObjectiveSize>'
            '<Binning>None</Binning><Camera><Model>Fixture camera</Model></Camera></BTIImageMetaData>')
        tifffile.imwrite(path,np.zeros((10,20),dtype=np.uint16),description=description,metadata=None)

    def test_header_calibration_and_nonstandard_detector_ceiling(self):
        from vesicle_calibration import read_cytation_calibration
        from vesicle_io import infer_saturation_level
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'gen5.tif';self.write_gen5(path)
            result=read_cytation_calibration(path)
            self.assertAlmostEqual(result['micron_per_pixel'],.32)
            self.assertEqual(result['objective_magnification'],20)
            self.assertEqual(infer_saturation_level([path])['level'],65520)
            self.assertEqual(infer_saturation_level([path],explicit=4095)['level'],4095)

    def test_resized_or_invalid_header_is_rejected(self):
        from vesicle_calibration import read_cytation_calibration
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'gen5.tif'
            for changes in (dict(width=40), dict(microns_x=0), dict(microns_y=30)):
                self.write_gen5(path,**changes)
                with self.assertRaises(ValueError): read_cytation_calibration(path)

    def test_mixed_acquisition_calibrations_are_rejected(self):
        from vesicle_calibration import folder_cytation_calibration
        from vesicle_io import infer_saturation_level
        with tempfile.TemporaryDirectory() as folder:
            a,b=Path(folder)/'a.tif',Path(folder)/'b.tif'
            self.write_gen5(a); self.write_gen5(b,microns_x=12.8,microns_y=6.4)
            with self.assertRaisesRegex(ValueError,'Mixed'): folder_cytation_calibration(folder)
            self.write_gen5(b,ceiling=4095)
            with self.assertRaisesRegex(ValueError,'Mixed'): infer_saturation_level([a,b])

    def test_plain_tiff_has_no_assumed_cytation_calibration(self):
        import tifffile
        from vesicle_calibration import read_cytation_calibration
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'ordinary.tif';tifffile.imwrite(path,np.zeros((10,20),np.uint16))
            self.assertIsNone(read_cytation_calibration(path))

try:
    from PyQt6.QtWidgets import QApplication
    from PyQt6.QtGui import QKeySequence
    import vesicle_analysis_gui as gui
    QT=True
except ImportError:
    QT=False

@unittest.skipUnless(QT,'Qt not available')
class V6GuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])

    def test_confocal_offset_and_plate_reader_are_separate(self):
        tab=gui.FileOrganizationTab()
        self.assertTrue(tab.camera_offset_known.isChecked())
        self.assertEqual(tab.camera_offset_value.value(),100)
        self.assertTrue(tab.camera_offset_value.isEnabled())
        tab.camera_offset_value.setValue(123)
        tab.set_naming_system(gui.NAMING_CYTATION)
        self.assertFalse(tab.camera_offset_known.isChecked())
        tab.set_naming_system(gui.NAMING_CONFOCAL)
        self.assertEqual(tab.camera_offset_value.value(),123)

    def test_editor_defaults_fit_and_undo_button(self):
        tab=gui.MaskEditorTab();tab.resize(1000,700);tab.show();self.app.processEvents()
        self.assertEqual(tab.brightness_slider.value(),0)
        self.assertEqual(tab.contrast_slider.value(),1.0)
        self.assertEqual(tab.undo_shortcut.key(),QKeySequence(QKeySequence.StandardKey.Undo))
        tab.current_image=np.zeros((512,1024),np.uint16)
        tab.current_mask=np.zeros((512,1024),np.int32)
        tab.current_mask[20:40,20:40]=1
        original=tab.current_mask.copy()
        tab.fit_image_to_window();self.app.processEvents()
        self.assertLessEqual(tab.display_label.pixmap().width(),tab.scroll_area.viewport().width())
        self.assertLessEqual(tab.display_label.pixmap().height(),tab.scroll_area.viewport().height())
        tab.display_label.delete_at_position(25,25)
        self.assertFalse(tab.current_mask.any())
        tab.undo_button.click()
        np.testing.assert_array_equal(tab.current_mask,original)
        self.assertTrue(tab.mask_dirty)
        tab.close()

    def test_manifest_sets_fast_mode_and_only_declared_offset(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'experiment_manifest.json'
            path.write_text(json.dumps(dict(manifest_version=4,records=[],naming_system='cytation5')))
            tab=gui.MeasurementTab();tab.set_manifest_from_path(path)
            self.assertEqual(tab.measurement_mode.currentData(),'segmentation')
            self.assertFalse(tab.camera_offset_known.isChecked())
            path.write_text(json.dumps(dict(manifest_version=4,records=[],naming_system='confocal',detector_offset=100)))
            tab.set_manifest_from_path(path)
            self.assertEqual(tab.measurement_mode.currentData(),'fluorescence')
            self.assertEqual(tab.camera_offset_value.value(),100)
            self.assertTrue(tab.camera_offset_known.isChecked())

    def test_manifest_applies_acquisition_pixel_calibration(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'experiment_manifest.json'
            path.write_text(json.dumps(dict(manifest_version=4,records=[],naming_system='cytation5',
                pixel_calibration=dict(micron_per_pixel=.321899,saturation_level=65520))))
            tab=gui.MeasurementTab();tab.set_manifest_from_path(path)
            self.assertAlmostEqual(tab.micron_per_pixel.value(),.3219,places=4)
            self.assertTrue(tab.fast_calibration_known.isChecked())
            self.assertEqual(tab.saturation_level.value(),65520)

    def test_step_four_fast_run_lists_counts_and_skips_fluorescence_viewer(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); masks=root/'Masks';masks.mkdir()
            label=np.zeros((64,64),np.int32);label[20:40,20:40]=1
            np.save(masks/'a_cp_masks.npy',label)
            record=dict(standardized_stem='a',condition='Control',subcondition='All',replicate=1)
            manifest=root/'experiment_manifest.json'
            manifest.write_text(json.dumps(dict(manifest_version=4,records=[record],naming_system='cytation5')))
            tab=gui.MeasurementTab();tab.mask_dir_edit.setText(str(masks))
            tab.output_dir_edit.setText(str(root/'Results'));tab.set_manifest_from_path(manifest)
            # A real subprocess exercises command construction and publication.
            with patch.object(gui.QMessageBox,'information'), patch.object(gui.QMessageBox,'warning') as warning, patch.object(gui.QMessageBox,'critical') as error:
                tab.run_measurement()
            self.assertFalse(error.called, str(error.call_args))
            self.assertFalse(warning.called, str(warning.call_args))
            self.assertEqual(tab.counts_table.rowCount(),1)
            self.assertFalse(tab.next_button.isEnabled())
            self.assertTrue((root/'Results/segmentation_counts_by_condition.csv').is_file())
            self.assertFalse((root/'Results/Measurement_geometry').exists())
            before={p.name:p.read_bytes() for p in (root/'Results').iterdir() if p.is_file()}
            self.assertIn('analysis_plan.json',before)
            # A failed second GUI run must not change the old results or plan.
            np.save(masks/'a_cp_masks.npy',np.full((64,64),-1))
            with patch.object(gui.QMessageBox,'information'), patch.object(gui.QMessageBox,'warning'), patch.object(gui.QMessageBox,'critical'):
                tab.run_measurement()
            after={p.name:p.read_bytes() for p in (root/'Results').iterdir() if p.is_file()}
            self.assertEqual(before,after)
            self.assertFalse(list(root.glob('vesicle-plan-*')))

    def test_undo_trace_and_shortcut_wiring(self):
        tab=gui.MaskEditorTab();tab.current_image=np.zeros((64,64))
        tab.current_mask=np.zeros((64,64),np.int32)
        tab.display_label.polygon_points = [(10,10), (30,10), (30,30), (10,30)]
        tab.display_label.fill_polygon()
        self.assertTrue(tab.current_mask.any())
        tab.undo_shortcut.activated.emit()
        self.assertFalse(tab.current_mask.any())

    def test_corrected_dark_frames_do_not_subtract_raw_offset_twice(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); manifest=root/'flatfield_manifest.json'
            manifest.write_text(json.dumps(dict(pedestal=0,pedestal_source='measured dark frames')))
            tab=gui.MeasurementTab()
            tab.set_signal_sources(dict(sig_output_raw=str(root/'Raw'),
                sig_output_flatfield=str(root/'Corrected'),flatfield_manifest=str(manifest),camera_offset=100))
            self.assertEqual(tab.camera_offset_value.value(),0)
            tab.signal_source_combo.setCurrentIndex(tab.signal_source_combo.findData('raw'))
            self.assertEqual(tab.camera_offset_value.value(),100)
