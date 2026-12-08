import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import tifffile
from test_beads import fixture,options,geometry

try:
    from PyQt6.QtWidgets import QApplication,QMessageBox,QFileDialog
    import vesicle_analysis_gui as gui
    from vesicle_correction_gui import CorrectionReviewDialog
    QT=True
except ImportError:QT=False


@unittest.skipUnless(QT,'PyQt6 unavailable')
class BeadGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])

    def test_bead_selection_uses_band_and_locks_conflicting_controls(self):
        tab=gui.MeasurementTab()
        tab.object_type.setCurrentIndex(tab.object_type.findData('bead'))
        self.assertEqual(tab.reference_kind.currentData(),'dic')
        self.assertEqual(tab.membrane_method.currentData(),'band')
        self.assertFalse(tab.membrane_half_width.isEnabled())
        self.assertIn('--bead-surface-inner-um',tab.bead_controls.arguments())
        tab.object_type.setCurrentIndex(tab.object_type.findData('guv'))
        self.assertTrue(tab.membrane_half_width.isEnabled())
        self.assertEqual(tab.reference_kind.currentData(),'mask')
        tab.close()

    def test_session_round_trip_preserves_bead_and_correction_settings(self):
        with tempfile.TemporaryDirectory() as d:
            path=str(Path(d)/'config.json')
            window=gui.VesicleAnalysisGUI();tab=window.measurement_tab
            tab.object_type.setCurrentIndex(tab.object_type.findData('bead'))
            tab.bead_controls.fields['bead_surface_inner_um'].setValue(1.55)
            tab.correction_controls.fields['aggregate_threshold_sigma'].setValue(9.5)
            tab.correction_controls.alignment.setCurrentIndex(tab.correction_controls.alignment.findData('off'))
            with patch.object(QFileDialog,'getSaveFileName',return_value=(path,'')),patch.object(QMessageBox,'information'):
                window.save_configuration()
            tab.object_type.setCurrentIndex(tab.object_type.findData('guv'))
            tab.bead_controls.fields['bead_surface_inner_um'].setValue(.4)
            with patch.object(QFileDialog,'getOpenFileName',return_value=(path,'')),patch.object(QMessageBox,'information'),patch.object(QMessageBox,'warning') as warn:
                window.load_configuration();warn.assert_not_called()
            self.assertEqual(tab.object_type.currentData(),'bead')
            self.assertEqual(tab.bead_controls.fields['bead_surface_inner_um'].value(),1.55)
            self.assertEqual(tab.correction_controls.fields['aggregate_threshold_sigma'].value(),9.5)
            self.assertEqual(tab.correction_controls.alignment.currentData(),'off')
            window.close()

    def test_dic_channel_corrects_legacy_membrane_reference_selection(self):
        step1=gui.FileOrganizationTab();step1.seg_wavelength.setCurrentText('DIC')
        self.assertEqual(step1.seg_reference_kind.currentData(),'dic');step1.close()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'Segmentation').mkdir();path=root/'experiment_manifest.json'
            path.write_text(json.dumps(dict(manifest_version=4,records=[],naming_system='confocal',
                segmentation_wavelength='DIC',segmentation_reference_kind='membrane',
                segmentation_reference_dir='Segmentation',detector_offset=100)))
            before=path.read_bytes();tab=gui.MeasurementTab();tab.set_manifest_from_path(path)
            self.assertEqual(tab.reference_kind.currentData(),'dic')
            self.assertEqual(tab.object_type.currentData(),'bead')
            self.assertEqual(tab.membrane_method.currentData(),'band')
            self.assertEqual(Path(tab.reference_dir_edit.text()),(root/'Segmentation').resolve())
            self.assertEqual(before,path.read_bytes());tab.close()

    def test_bead_review_profile_and_exact_guard_layer(self):
        from vesicle_corrections import CorrectionRun
        from vesicle_review import ReviewGeometry
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);labels,signal,_=fixture()
            mask=root/'a_cp_masks.tif';image=root/'a.tif'
            tifffile.imwrite(mask,labels);tifffile.imwrite(image,signal)
            opt=options(root);opt.reference_dir=None;g=geometry(opt)
            c=CorrectionRun(mask,image,labels,signal,None,None,g,opt,'561')
            c.record_regions(1);c.save(root)
            rows={1:{**c.stats_for_row(1),**{k+'_area_px':int(c.regions(1)[k].sum()) for k in ('membrane','lumen','outside')}}}
            review=ReviewGeometry(root,mask,labels,signal,rows,{**vars(opt),**vars(g)})
            with patch.object(QMessageBox,'warning') as warn:
                dialog=CorrectionReviewDialog(root,root,root,mask,image,review)
                warn.assert_not_called();self.assertIsNotNone(dialog.context)
                self.assertIn('DIC mask edge',dialog.profile_ax.get_xlabel())
                self.assertIn('surface_guard',dialog.toggles)
                dialog.close()


if __name__=='__main__':unittest.main()
