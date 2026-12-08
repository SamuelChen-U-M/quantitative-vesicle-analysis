"""Keep review intent across repeated single-object remeasurement."""
import copy
import csv
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PyQt6.QtWidgets import QApplication
from test_review_session import minimal_run, full_run, METRIC
from vesicle_review_session import ReviewSession, identity, records, publish_session, next_revision, queue_items
from vesicle_field_review import recheck, status
from vesicle_metrics import metric_qc_flags
from compute_ratio_summary import read_measurement_rows, collect_values, summarise
from vesicle_timecourse import usable_value
from vesicle_analysis_gui import ThresholdValidationTab


def preview(session, rows, token, flag=None):
    directory=session.bundle_path(token)
    directory.mkdir(parents=True)
    fresh=[{k:v for k,v in r.items() if k!='review_decisions'} for r in rows]
    if flag:
        fresh[0]['qc_flags']=flag
    (directory/'rows.json').write_text(json.dumps(fresh))
    return directory


class PersistentChoiceTests(unittest.TestCase):
    def test_changed_and_missing_values_keep_neighbors_and_undo_only_the_decision(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'Results';rows=minimal_run(root);s=ReviewSession(root,rows)
            neighbor,edited,excluded=rows[0],rows[1],rows[4]
            s.decide([neighbor],METRIC,'include');s.decide([edited,excluded],METRIC,'exclude')
            kept_before=records(s.effective(neighbor));excluded_before=records(s.effective(excluded))
            field=[r for r in rows if r['correction_artifact']=='a.json']
            token='123456789abc'
            preview(s,field,token,'aggregate_contact;outside_obstructed')
            with patch.object(s,'save',wraps=s.save) as saved:
                s.commit_field('a.json',token,edited_row=edited,metric=METRIC)
                saved.assert_called_once()
            self.assertEqual(status(s.effective(edited),METRIC),'included')
            self.assertTrue(math.isnan(float(s.effective(edited)[METRIC])))
            self.assertEqual(records(s.effective(neighbor)),kept_before)
            self.assertEqual(records(s.effective(excluded)),excluded_before)
            self.assertEqual(metric_qc_flags(s.effective(neighbor),METRIC),[])
            self.assertEqual(metric_qc_flags(s.effective(neighbor),'surface_to_outside_ratio'),[])
            self.assertEqual(status(s.effective(excluded),METRIC),'excluded')
            s=ReviewSession(root,rows)
            s.decide(field,METRIC,'image')
            self.assertEqual(records(s.effective(excluded)),excluded_before)
            self.assertEqual(status(s.effective(edited),METRIC),'included')
            self.assertIn('included',{i['kind'] for i in queue_items(rows,METRIC,s)})
            s.undo()
            self.assertEqual(status(s.effective(edited),METRIC),'excluded')
            self.assertEqual(records(s.effective(neighbor)),kept_before)
            self.assertEqual(s.data['pending']['a.json']['bundle'],token)

    def test_legacy_include_remains_visible_when_bundle_is_replaced(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'Results';rows=minimal_run(root);s=ReviewSession(root,rows)
            s.decide([rows[0]],METRIC,'include')
            token='abcdef123456'
            preview(s,[r for r in rows if r['correction_artifact']=='a.json'],token)
            s.data['pending']['a.json']={'bundle':token,'edited_ids':[2]}
            s.save()
            restored=ReviewSession(root,rows)
            self.assertEqual(status(restored.effective(rows[0]),METRIC),'included')
            self.assertEqual(restored.data['decisions'],s.data['decisions'])

    def test_failed_atomic_commit_preserves_draft_and_previous_preview(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'Results';rows=minimal_run(root);s=ReviewSession(root,rows)
            s.decide([rows[0]],METRIC,'include')
            before=copy.deepcopy(s.data);on_disk=(s.path/'session.json').read_bytes()
            preview(s,[r for r in rows if r['correction_artifact']=='a.json'],'abcdef123456')
            with patch.object(s,'save',side_effect=OSError('disk full')),self.assertRaises(OSError):
                s.commit_field('a.json','abcdef123456',edited_row=rows[1],metric=METRIC)
            self.assertEqual(s.data,before);self.assertFalse(s.previews)
            self.assertEqual((s.path/'session.json').read_bytes(),on_disk)

    def test_conditional_acceptance_survives_object_edits_but_full_field_edit_rechecks_it(self):
        with tempfile.TemporaryDirectory() as t:
            rows=minimal_run(Path(t)/'Results');s=ReviewSession(Path(t)/'Results',rows)
            s.decide([rows[0]],METRIC,'accept');prior=records(s.effective(rows[0]))
            field=[r for r in rows if r['correction_artifact']=='a.json']
            for token in ('111111111111','222222222222'):
                preview(s,field,token)
                s.commit_field('a.json',token,edited_row=rows[1],metric=METRIC)
                self.assertEqual(records(s.effective(rows[0])),prior)
            preview(s,field,'333333333333')
            s.commit_field('a.json','333333333333')
            self.assertNotIn(METRIC,records(s.effective(rows[0])))
            self.assertEqual(status(s.effective(rows[1]),METRIC),'included')


class EditEntryPointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])
        cls.fixture=tempfile.TemporaryDirectory()
        cls.root=Path(cls.fixture.name)
        full_run(cls.root,2)

    @classmethod
    def tearDownClass(cls):
        cls.fixture.cleanup()

    def test_two_gui_edits_resume_publish_then_edit_again_preserve_neighbor_choices(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);source=root/'Results'
            shutil.copytree(self.root/'Results',source)
            tab=ThresholdValidationTab()
            tab.csv_dir_edit.setText(str(source));tab.mask_dir_edit.setText(str(self.root/'Masks'))
            tab.signal_dir_edit.setText(str(self.root/'Signal'));tab.load_validation_data()
            view=tab.image_review;view.filter.setCurrentIndex(1)
            first=view.groups[view.key];ids=[int(r['vesicle_id']) for r in first]
            a,b,c=ids[:3]
            view.decision(a,'include');view.decision(b,'exclude');view.decision(c,'exclude')
            prior_a=records(view.session.effective(view.row(a)))
            prior_b=records(view.session.effective(view.row(b)))
            try:
                for n in range(2):
                    view.begin_edit(c)
                    self.assertTrue(view.reinstate.isChecked())
                    self.assertEqual(view.reinstate.text(),'Validate this object after saving')
                    view.canvas.history.append((view.canvas.points.copy(),view.canvas.add.copy(),view.canvas.remove.copy()))
                    if n==0:
                        center=view.canvas.points.mean(axis=0)
                        view.canvas.points=center+.98*(view.canvas.points-center)
                    else:
                        view.canvas.add[5+n,5]=True
                    view.edit_buttons()
                    self.assertTrue(view.save_btn.isEnabled())
                    view.save_btn.click()
                    self.assertIsNone(view.edit_id)
                    self.assertEqual(status(view.session.effective(view.row(c)),METRIC),'included')
                    self.assertEqual(records(view.session.effective(view.row(a))),prior_a)
                    self.assertEqual(records(view.session.effective(view.row(b))),prior_b)
                latest=ReviewSession(source,view.session.rows.values())
                a_row=view.row(a);b_row=view.row(b);c_row=view.row(c)
                latest.decide(first,METRIC,'image')
                destination=next_revision(source)
                publish_session(latest,self.root/'Masks',self.root/'Signal',destination)
                revised,_=read_measurement_rows(destination)
                by_id={identity(r):r for r in revised}
                self.assertEqual(records(by_id[identity(a_row)]),prior_a)
                self.assertEqual(records(by_id[identity(b_row)]),prior_b)
                self.assertEqual(status(by_id[identity(c_row)],METRIC),'included')
                for qc in (True,False):
                    values=collect_values(revised,METRIC,qc,[],[],'561')
                    self.assertFalse(any(r['image']=='field0' and int(r['vesicle_id'])==b for r in values))
                second=ReviewSession(destination,revised)
                field=[r for r in revised if r['mask_file']==c_row['mask_file']]
                recheck(second,field,self.root/'Masks',self.root/'Signal',{},
                        object_id=c,metric=METRIC,arrays=(np.zeros(view.signal.shape,bool),np.zeros(view.signal.shape,bool)))
                self.assertEqual(records(second.effective(by_id[identity(a_row)])),prior_a)
                self.assertEqual(records(second.effective(by_id[identity(b_row)])),prior_b)
                dst2=next_revision(destination)
                publish_session(second,self.root/'Masks',self.root/'Signal',dst2)
                again={identity(r):r for r in read_measurement_rows(dst2)[0]}
                self.assertEqual(records(again[identity(a_row)]),prior_a)
                self.assertEqual(records(again[identity(b_row)]),prior_b)
                self.assertEqual(status(again[identity(c_row)],METRIC),'included')
            finally:tab.close()

