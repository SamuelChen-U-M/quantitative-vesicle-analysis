"""Regressions for image-first adjudication, native drawing and retryable revisions."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from vesicle_review_session import ReviewSession, next_revision, publish_session, recover_review, records, finite
from vesicle_field_review import status
from vesicle_metrics import metric_qc_flags
from test_review_session import minimal_run,METRIC
from compute_ratio_summary import read_measurement_rows, collect_values
from vesicle_outline import extract_outline, apply_outlines
from vesicle_beads import estimate_bead_translation
from vesicle_run import RETRY_DELAYS
from PyQt6.QtCore import Qt,QPoint,QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
from vesicle_review_canvas import FieldCanvas
from vesicle_image_review_gui import ObjectMenu
from vesicle_metric_picker import MetricPicker, update_picker


class DataTests(unittest.TestCase):
    def test_image_approval_preserves_explicit_keep_and_missing_data(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'Results';rows=minimal_run(root);s=ReviewSession(root,rows)
            s.decide([rows[1]],METRIC,'include')
            s.decide(rows,METRIC,'image')
            self.assertEqual(status(s.effective(rows[1]),METRIC),'included')
            self.assertFalse(finite(s.effective(rows[1]),METRIC))
            self.assertEqual(status(s.effective(rows[0]),METRIC),'accepted')
            self.assertEqual(status(s.effective(rows[2]),METRIC),'excluded')
            s.undo()
            self.assertEqual(status(s.effective(rows[0]),METRIC),'warning')
            self.assertEqual(status(s.effective(rows[1]),METRIC),'included')
            s.decide(rows,'surface_to_outside_ratio','image')
            self.assertNotIn('*',records(s.effective(rows[1])))
            s=ReviewSession(root,rows)
            self.assertEqual(status(s.effective(rows[1]),METRIC),'included')

    def test_include_is_object_scoped_and_reaches_plots(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'Results';rows=minimal_run(root);s=ReviewSession(root,rows)
            s.decide([rows[0]],METRIC,'exclude');s.decide([rows[0]],METRIC,'include')
            (root/'analysis_summary_old.svg').write_text('earlier plot')
            (root/'step6_plot_hierarchy.json').write_text('{}')
            dst=next_revision(root);publish_session(s,t,t,dst)
            self.assertFalse((dst/'analysis_summary_old.svg').exists())
            self.assertTrue((dst/'step6_plot_hierarchy.json').is_file())
            revised,_=read_measurement_rows(dst)
            self.assertEqual(revised[0]['qc_flags'],'aggregate_contact')
            self.assertEqual(metric_qc_flags(revised[0],METRIC),[])
            self.assertEqual(metric_qc_flags(revised[0],'surface_to_outside_ratio'),[])
            self.assertIn(10,[r['value'] for r in collect_values(revised,METRIC,True,[],[],'561')])

    def test_failed_review_publish_can_retry_verified_stage_without_remeasurement(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'Results';rows=minimal_run(root);s=ReviewSession(root,rows);s.decide([rows[0]],METRIC,'include')
            dst=next_revision(root);native=Path.rename
            def denied(path,target):
                if path.name.startswith('.vr-'):
                    error=PermissionError(13,'sharing violation',str(path));error.winerror=32;raise error
                return native(path,target)
            with patch.object(Path,'rename',denied),patch('vesicle_run.RETRY_DELAYS',()),self.assertRaisesRegex(RuntimeError,'WinError 32'):
                publish_session(s,t,t,dst)
            stage,=Path(t).glob('.vr-*')
            with patch('vesicle_corrections.rerun_review',side_effect=AssertionError('Unexpected remeasurement')):
                recover_review(s,stage,dst)
            self.assertTrue(stage.exists());self.assertEqual(next_revision(dst).name,'Results_r02')
            self.assertEqual(status(read_measurement_rows(dst)[0][0],METRIC),'included')
            (stage/'review_audit.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'verification'):recover_review(s,stage,next_revision(dst))

    def test_only_dominant_bounded_distributed_candidates_are_promoted(self):
        labels=np.arange(1,8,dtype=int).reshape(1,7)
        def estimate(shifts,max_shift=6,span=1):
            def ring(signal,mask,n,search):
                return dict(accepted=True,shift_rc=[0,shifts[n-1]],center_rc=[0,span*n],
                            radial_offset_px=0)
            with patch('vesicle_beads.ring_observation',side_effect=ring):
                return estimate_bead_translation(np.zeros((8,8)),labels,max_shift,10,True)['status']
        self.assertEqual(estimate([4,4.2,4.4,4.6,0,1,2]),'auto_suggested')
        self.assertEqual(estimate([4,4.2,4.4,4.6,0,1,2],max_shift=2),'alignment_unverified')
        self.assertEqual(estimate([4,4.2,4.4,4.6,0,1,2],span=.01),'alignment_unverified')
        self.assertEqual(estimate([4,4.2,4.4,0,1,2,8]),'alignment_unverified')

    def test_outline_collision_rejected(self):
        labels=np.zeros((64,64),int);labels[6:18,6:18]=1;labels[6:18,26:38]=2
        points=extract_outline(labels==1)+[0,20]
        with self.assertRaisesRegex(ValueError,'overlaps'):apply_outlines(labels,labels.copy(),{},{'1':points},np.eye(3))


class InterfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])

    def test_native_drag_translates_whole_mask_and_smoothly_moves_an_arc(self):
        yy,xx=np.indices((140,140));labels=((yy-70)**2+(xx-70)**2<35**2).astype(int)
        original=extract_outline(labels==1);c=FieldCanvas();c.resize(400,400)
        c.image_data(np.zeros((140,140,3),np.uint8),labels,{1:'failed'})
        c.begin(original,np.zeros_like(labels,bool),np.zeros_like(labels,bool));c.show();self.app.processEvents()
        def screen(pos):
            scale,left,top=c.geometry_map()
            return QPoint(round(pos[1]*scale+left),round(pos[0]*scale+top))
        def drag(start,delta):
            QTest.mousePress(c,Qt.MouseButton.LeftButton,pos=screen(start))
            QTest.mouseMove(c,screen(start+delta))
            QTest.mouseRelease(c,Qt.MouseButton.LeftButton,pos=screen(start+delta))
        try:
            drag(np.array([70,70]),[3,6]);displacement=c.points-original
            np.testing.assert_allclose(displacement,np.tile(displacement[0],(len(original),1)))
            self.assertGreater(displacement[0,1],5);c.undo_drag()
            drag(original[0],[0,7]);delta=c.points-original
            self.assertGreater((np.abs(delta[:,1])>1).sum(),len(delta)*.25)
            self.assertGreater((np.abs(delta[:,1])<.01).sum(),len(delta)*.4)
            self.assertLess(np.max(np.abs(np.roll(delta,-1,axis=0)-delta)),.7)
            c.undo_drag();np.testing.assert_array_equal(c.points,original)
        finally:c.close()

    def test_popup_shortcuts_address_the_selected_action(self):
        for key in ('C','V','X'):
            menu=ObjectMenu();seen=[]
            for k in ('C','V','X'):
                a=menu.addAction(k);a.setData(k);a.triggered.connect(lambda checked=False,k=k:seen.append(k))
            QTimer.singleShot(20,lambda:QTest.keyClick(menu,getattr(Qt.Key,'Key_'+key)))
            menu.exec(QPoint(100,100));self.assertEqual(seen,[key])

    def test_metric_picker_updates_for_channel_and_known_mode(self):
        picker=MetricPicker();picker.addItems(['glcm_contrast','surface_mean_intensity','lumen_to_membrane_ratio'])
        rows=[{'signal_channel':'561','surface_mean_intensity':'nan'},{'signal_channel':'488','surface_mean_intensity':'12'}]
        settings={'texture':False,'object_type':'bead'}
        update_picker(picker,rows,list(rows[0]),'561',settings)
        self.assertEqual(picker.currentIndex(),-1);self.assertIn('turned off',picker.model().item(0).toolTip())
        update_picker(picker,rows,list(rows[0]),'488',settings);self.assertEqual(picker.currentIndex(),1)
