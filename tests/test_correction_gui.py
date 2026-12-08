import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import tifffile
from test_corrections import fixture,options,geometry

try:
    from PyQt6.QtWidgets import QApplication,QMessageBox
    from vesicle_correction_gui import CorrectionControls,CorrectionReviewDialog
    QT=True
except ImportError:QT=False


@unittest.skipUnless(QT,'PyQt6 unavailable')
class CorrectionGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])

    def test_controls_forward_recommended_modes(self):
        controls=CorrectionControls();args=controls.arguments()
        self.assertEqual(args[args.index('--alignment-mode')+1],'auto')
        self.assertIn('--background-correction',args)
        self.assertEqual(args[args.index('--halo-mode')+1],'auto')
        controls.close()

    def test_review_preview_and_brush_undo_do_not_change_source(self):
        from vesicle_corrections import CorrectionRun
        from vesicle_review import ReviewGeometry
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);labels,signal=fixture()
            mask=root/'a_cp_masks.tif';image=root/'a.tif'
            tifffile.imwrite(mask,labels);tifffile.imwrite(image,signal)
            opt=options();g=geometry()
            correction=CorrectionRun(mask,image,labels,signal,None,None,g,opt,'561')
            correction.record_regions(1);correction.save(root)
            rows={1:{**correction.stats_for_row(1),**{k+'_area_px':int(correction.regions(1)[k].sum()) for k in ('membrane','lumen','outside')}}}
            review=ReviewGeometry(root,mask,labels,signal,rows,{**vars(opt),**vars(g)})
            with patch.object(QMessageBox,'warning') as warn:
                dialog=CorrectionReviewDialog(root,root,root,mask,image,review)
                self.assertIsNotNone(dialog.context);warn.assert_not_called()
                original=tifffile.imread(image).copy()
                dialog.history.append((dialog.add.copy(),dialog.remove.copy()))
                dialog.add[20:25,20:25]=True;dialog.undo()
                self.assertFalse(dialog.add.any())
                dialog.manual.setChecked(True);dialog.dy.setValue(1.5);dialog.dx.setValue(-.5);dialog.preview()
                self.assertEqual(dialog.context.alignment['status'],'manual_reviewed')
                self.assertAlmostEqual(dialog.context.alignment['matrix_rc'][0][2],1.5)
                np.testing.assert_array_equal(original,tifffile.imread(image))
                dialog.close()


if __name__=='__main__':unittest.main()
