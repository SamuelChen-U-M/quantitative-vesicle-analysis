import csv
import hashlib
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import tifffile
from vesicle_review_session import ReviewSession, queue_items, publish_session, identity, records, excluded
from vesicle_metrics import metric_qc_flags
from compute_ratio_summary import read_measurement_rows, collect_values, summarise, derive_control_threshold

METRIC='surface_background_corrected_mean'


def minimal_run(root):
    root.mkdir()
    rows=[]
    for mask,i,flags,value in [('a',1,'aggregate_contact',10),('a',2,'background_insufficient',float('nan')),
                              ('b',1,'alignment_unverified',float('nan')),('b',2,'alignment_unverified',float('nan')),
                              ('a',3,'',12)]:
        rows.append(dict(mask_file=mask+'_cp_masks.tif',image_file=mask+'.tif',signal_channel='561',
            vesicle_id=i,condition='test',datapoint='sample',replicate=1,object_type='bead',
            qc_flags=flags,qc_pass=not flags,membrane_method='band',surface_background_corrected_mean=value,
            surface_to_outside_ratio=2,correction_artifact=mask+'.json'))
    with (root/'data.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    digest=hashlib.sha256((root/'data.csv').read_bytes()).hexdigest()
    (root/'current_measurements.json').write_text(json.dumps(dict(manifest_version=1,run_status='complete',files=[dict(name='data.csv',sha256=digest)],geometry_files=[])))
    (root/'measurement_provenance.json').write_text(json.dumps(dict(settings={})))
    return read_measurement_rows(root)[0]


def full_run(root,images=2):
    from test_beads import fixture
    from measure_vesicles import main
    from scipy import ndimage as ndi
    for name in ('Masks','Signal/561','Segmentation'):(root/name).mkdir(parents=True)
    for i in range(images):
        labels,signal,_=fixture(seed=i+10)
        yy,xx=np.indices(labels.shape)
        signal+=250*np.exp(-.5*((yy-65)**2+(xx-97)**2)/9)
        tifffile.imwrite(root/f'Masks/field{i}_cp_masks.tif',labels)
        tifffile.imwrite(root/f'Signal/561/field{i}.tif',signal)
        tifffile.imwrite(root/f'Segmentation/field{i}.tif',ndi.sobel((labels>0).astype(float)))
    main(['--mask-dir',str(root/'Masks'),'--signal-dir',str(root/'Signal'),
        '--reference-dir',str(root/'Segmentation'),'--object-type','bead','--out-dir',str(root/'Results'),
        '--micron-per-pixel','.23','--alignment-mode','auto','--background-correction','--halo-mode','off',
        '--camera-offset','100','--saturation-level','65535'])
    return read_measurement_rows(root/'Results')[0]


class ReviewPolicyTests(unittest.TestCase):
    def test_acceptance_is_scoped_and_preserves_measurements_and_raw_flags(self):
        with tempfile.TemporaryDirectory() as d:
            rows=minimal_run(Path(d)/'Results');s=ReviewSession(Path(d)/'Results',rows)
            before=dict(rows[0]);s.decide([rows[0]],METRIC,'accept','Bound edge fluorescence is intended')
            reviewed=s.effective(rows[0])
            self.assertEqual(metric_qc_flags(reviewed,METRIC),[])
            self.assertEqual(metric_qc_flags(reviewed,'surface_to_outside_ratio'),['aggregate_contact'])
            self.assertEqual(rows[0],before)
            self.assertEqual(reviewed[METRIC],before[METRIC]);self.assertEqual(reviewed['qc_flags'],'aggregate_contact')

    def test_cannot_approve_missing_values_or_hard_failure(self):
        with tempfile.TemporaryDirectory() as d:
            rows=minimal_run(Path(d)/'Results');s=ReviewSession(Path(d)/'Results',rows)
            for row in rows[1:4]:
                with self.assertRaises(ValueError):s.decide([row],METRIC,'accept')
            malicious={**rows[1],'review_decisions':json.dumps({METRIC:dict(action='accept',flags=['background_insufficient'])})}
            self.assertIn('background_insufficient',metric_qc_flags(malicious,METRIC))

    def test_malformed_review_metadata_fails_closed_without_a_type_error(self):
        for decision in (None, {'action':'accept','flags':None},
                         {'action':'accept','flags':'aggregate_contact'},
                         {'action':'accept','flags':[{}]}, {'action':'unknown'}):
            row=dict(qc_flags='aggregate_contact',review_decisions=json.dumps({METRIC:decision}))
            self.assertIn('invalid_review_decision',metric_qc_flags(row,METRIC))
            self.assertTrue(excluded(row))

    def test_draft_resume_undo_and_clear(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'Results';rows=minimal_run(root);s=ReviewSession(root,rows)
            s.decide([rows[0]],METRIC,'accept');s.decide([rows[4]],METRIC,'exclude')
            s=ReviewSession(root,rows);self.assertTrue(excluded(s.effective(rows[4])))
            s.undo();self.assertFalse(excluded(s.effective(rows[4])))
            self.assertFalse(metric_qc_flags(s.effective(rows[0]),METRIC))
            s.decide([rows[0]],METRIC,'clear');self.assertIn('aggregate_contact',metric_qc_flags(s.effective(rows[0]),METRIC))

    def test_field_alignment_is_one_queue_item_and_deferral_persists(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'Results';rows=minimal_run(root);s=ReviewSession(root,rows)
            items=queue_items(rows,METRIC,s);fields=[i for i in items if i['kind']=='alignment']
            self.assertEqual(len(fields),1);self.assertEqual(len(fields[0]['rows']),2)
            self.assertEqual(sum(i['kind']=='ready' for i in items),1)
            s.decide(fields[0]['rows'],METRIC,'defer')
            deferred=[i for i in queue_items(rows,METRIC,ReviewSession(root,rows)) if i['kind']=='deferred']
            self.assertEqual(len(deferred),1);self.assertTrue(deferred[0]['field'])

    def test_publication_preserves_source_and_needs_no_remeasurement_for_decisions(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/'Results';rows=minimal_run(source);before=(source/'data.csv').read_bytes()
            s=ReviewSession(source,rows);s.decide([rows[0]],METRIC,'accept');s.decide([rows[4]],METRIC,'exclude')
            with patch('vesicle_corrections.rerun_review') as measure:
                publish_session(s,root,root,root/'Reviewed');measure.assert_not_called()
            result,names=read_measurement_rows(root/'Reviewed')
            self.assertEqual((source/'data.csv').read_bytes(),before)
            self.assertFalse(metric_qc_flags(result[0],METRIC));self.assertEqual(result[0]['qc_flags'],'aggregate_contact')
            self.assertIn('review_decisions',names)
            for qc in (True,False):
                kept=collect_values(result,METRIC,qc,['review_excluded'],[],'561')
                self.assertEqual(len(kept),1);self.assertEqual(kept[0]['value'],10)
            summary,_=summarise(result,METRIC,0,'above',False,['review_excluded'],[],'561')
            self.assertEqual(summary[0]['n_analysed'],1)
            self.assertEqual(derive_control_threshold(result,METRIC,'test',50,'above',False,[],'561'),10)
            (root/'Reviewed/review_audit.json').write_text('{}')
            with self.assertRaises(ValueError):read_measurement_rows(root/'Reviewed')

    def test_changed_source_cannot_reuse_decisions(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'Results';rows=minimal_run(root);s=ReviewSession(root,rows)
            s.decide([rows[0]],METRIC,'accept')
            p=root/'current_measurements.json';p.write_text(p.read_text()+'\n')
            with self.assertRaises(ValueError):publish_session(s,root,root,root.parent/'Reviewed')
            self.assertFalse(ReviewSession(root,rows).dirty)

    def test_manual_exclusion_applies_to_timecourse_even_when_general_qc_is_off(self):
        from vesicle_timecourse import usable_value
        row=dict(measured=True,qc_require=False,review_decisions=json.dumps({'*':dict(action='exclude')}),value=5)
        self.assertTrue(math.isnan(usable_value(row,'value')))

    def test_multiple_field_edits_remeasure_once_and_invalidate_affected_acceptances(self):
        from vesicle_corrections import rerun_review
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);rows=full_run(root,3);s=ReviewSession(root/'Results',rows)
            warnings=[r for r in rows if set(unreviewed_flags(r,METRIC))=={'aggregate_contact'}]
            self.assertGreaterEqual(len(warnings),3)
            selected=[next(r for r in warnings if r['image_file']==f'field{i}.tif') for i in range(3)]
            s.decide(selected,METRIC,'accept');overrides=s.prepare_overrides()
            for row in selected[:2]:
                artifact=row['correction_artifact'];data=json.loads((root/'Results/Corrections'/artifact).read_text())
                (overrides/artifact).write_text(json.dumps(dict(input_hashes=data['input_hashes'],shift_rc=[0.,0.])))
                s.mark_pending(artifact)
            pending=[i for i in queue_items(rows,METRIC,s) if i['kind']=='pending']
            self.assertEqual(len(pending),2)
            with self.assertRaises(ValueError):s.decide([selected[0]],METRIC,'accept')
            source_hash=hashlib.sha256((root/'Results/current_measurements.json').read_bytes()).hexdigest()
            with patch('vesicle_corrections.rerun_review',wraps=rerun_review) as measure:
                publish_session(s,root/'Masks',root/'Signal',root/'Reviewed')
                self.assertEqual(measure.call_count,1)
            revised,_=read_measurement_rows(root/'Reviewed');indexed={identity(r):r for r in revised}
            self.assertNotIn(METRIC,records(indexed[identity(selected[0])]))
            self.assertNotIn(METRIC,records(indexed[identity(selected[1])]))
            self.assertEqual(records(indexed[identity(selected[2])])[METRIC]['action'],'accept')
            self.assertEqual(hashlib.sha256((root/'Results/current_measurements.json').read_bytes()).hexdigest(),source_hash)
            from vesicle_version import __version__
            for r in revised:self.assertEqual(r['software_version'],__version__)


try:
    from PyQt6.QtWidgets import QApplication,QMessageBox
    from vesicle_analysis_gui import ThresholdValidationTab
    from vesicle_correction_gui import CorrectionReviewDialog
    QT=True
except ImportError:QT=False


@unittest.skipUnless(QT,'Qt unavailable')
class ReviewQueueGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name);full_run(cls.root)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def setUp(self):
        self.tmp2=tempfile.TemporaryDirectory();self.root=Path(self.tmp2.name)
        shutil.copytree(self.__class__.root/'Results',self.root/'Results')
        self.tab=ThresholdValidationTab()
        self.tab.csv_dir_edit.setText(str(self.root/'Results'))
        self.tab.mask_dir_edit.setText(str(self.__class__.root/'Masks'))
        self.tab.signal_dir_edit.setText(str(self.__class__.root/'Signal'))
        self.tab.load_validation_data()
    def tearDown(self):self.tab.close();self.tmp2.cleanup()

    def test_assisted_queue_skips_passes_and_supports_single_object_decision_and_undo(self):
        q=self.tab.review_queue
        self.assertEqual(q.filter.currentData(),'attention');self.assertIsNotNone(q.session)
        self.assertTrue(all(q.list.item(i).data(Qt.ItemDataRole.UserRole)['kind']!='ready' for i in range(q.list.count())))
        item=q.current();self.assertEqual(item['kind'],'warning')
        row=item['rows'][0];q.act('accept')
        self.assertEqual(records(q.session.effective(row))[METRIC]['action'],'accept')
        self.assertTrue(q.publish.isEnabled());q.act('undo')
        self.assertNotIn(METRIC,records(q.session.effective(row)))
        self.assertTrue(q.focus.isChecked())

    def test_editor_stages_changes_and_one_pending_field_replaces_per_object_work(self):
        q=self.tab.review_queue;s=q.session;item=q.current()
        with patch.object(QMessageBox,'warning') as warning:
            dialog=CorrectionReviewDialog(self.root/'Results',self.__class__.root/'Masks',self.__class__.root/'Signal',
                self.tab.current_mask_path,self.tab.current_signal_path,self.tab.review_geometry,
                draft_dir=s.prepare_overrides(),initial_object=1)
            warning.assert_not_called()
            self.assertTrue(dialog.toggles['membrane'].isChecked())
            dialog.use_suggested_shift();self.assertIsNone(dialog.object.currentData())
            dialog.object.setCurrentIndex(dialog.object.findData(1));self.assertTrue(dialog.profile_ax.axison)
            dialog.add[5,5]=True
            with patch('vesicle_corrections.rerun_review') as measure:
                dialog.stage_changes();measure.assert_not_called()
            s.mark_pending(dialog.queued_artifact);dialog.close()
        q.filter.setCurrentIndex(q.filter.findData('pending'));q.refresh()
        self.assertEqual(q.list.count(),1);self.assertTrue(q.current()['field'])
        self.assertEqual(len(q.current()['rows']),8)
        q.discard_edits();self.assertFalse(s.data['pending'])

    def test_publish_button_loads_the_new_run_and_keeps_previous_results(self):
        import time
        q=self.tab.review_queue;row=q.current()['rows'][0];source=self.root/'Results'
        before=(source/'current_measurements.json').read_bytes()
        q.act('accept');q.publish_run()
        deadline=time.monotonic()+10
        while time.monotonic()<deadline and (q.worker.isRunning() or self.tab.csv_dir_edit.text()==str(source)):
            self.app.processEvents();time.sleep(.01)
        self.assertNotEqual(self.tab.csv_dir_edit.text(),str(source))
        self.assertEqual((source/'current_measurements.json').read_bytes(),before)
        revised,_=read_measurement_rows(Path(self.tab.csv_dir_edit.text()))
        match=next(r for r in revised if identity(r)==identity(row))
        self.assertFalse(metric_qc_flags(match,METRIC))
        self.assertFalse(q.session.dirty)

    def test_window_cannot_destroy_an_active_publication_worker(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from vesicle_analysis_gui import VesicleAnalysisGUI
        window=SimpleNamespace(validation_tab=SimpleNamespace(review_queue=SimpleNamespace(
            worker=SimpleNamespace(isRunning=lambda:True))))
        event=Mock()
        with patch.object(QMessageBox,'information') as message:
            VesicleAnalysisGUI.closeEvent(window,event)
        event.ignore.assert_called_once();event.accept.assert_not_called();message.assert_called_once()


from vesicle_review_session import unreviewed_flags
if QT:
    from PyQt6.QtCore import Qt
if __name__=='__main__':unittest.main()
