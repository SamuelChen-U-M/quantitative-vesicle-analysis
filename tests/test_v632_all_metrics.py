"""Whole-object inclusion, old-run recovery and undefined-value safeguards."""
import csv
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi

from test_review_session import minimal_run, METRIC
from test_beads import fixture
from measure_vesicles import main
from vesicle_review_session import (ReviewSession, records, identity, included, excluded,
    publish_session, placement_remeasurement_needed, queue_items)
from vesicle_field_review import recheck, status
from vesicle_metrics import metric_qc_flags
from vesicle_timecourse import usable_value
from compute_ratio_summary import read_measurement_rows, collect_values, selection_note

RATIO = 'surface_to_outside_ratio'


def weak_run(root):
    for name in ('Masks', 'Signal/561', 'Segmentation'):
        (root/name).mkdir(parents=True)
    labels, signal, _ = fixture(amplitude=0)
    tifffile.imwrite(root/'Masks/field_cp_masks.tif', labels)
    tifffile.imwrite(root/'Signal/561/field.tif', signal)
    tifffile.imwrite(root/'Segmentation/field.tif', ndi.sobel((labels>0).astype(float)))
    main(['--mask-dir',str(root/'Masks'),'--signal-dir',str(root/'Signal'),
          '--reference-dir',str(root/'Segmentation'),'--out-dir',str(root/'Results'),
          '--object-type','bead','--micron-per-pixel','.23','--alignment-mode','auto',
          '--background-correction','--halo-mode','off','--camera-offset','100',
          '--saturation-level','65535'])
    return read_measurement_rows(root/'Results')[0]


class AllMetricPolicyTests(unittest.TestCase):
    def test_legacy_include_applies_to_every_finite_metric_and_never_another_channel(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'Results'; rows=minimal_run(root); session=ReviewSession(root, rows)
            record={'action':'include','flags':['aggregate_contact'],'basis':None}
            session.data['decisions'][identity(rows[0])]={METRIC:record}
            session.save(); session=ReviewSession(root, rows)
            row=session.effective(rows[0])
            for metric in (METRIC,RATIO):
                self.assertEqual(metric_qc_flags(row,metric),[])
                self.assertEqual(status(row,metric),'included')
                self.assertEqual(len(collect_values([row],metric,True,[],[],'561')),1)
            other={**rows[0],'signal_channel':'488'}
            self.assertFalse(included(session.effective(other)))
            self.assertEqual(records(row)[METRIC],record)

    def test_undefined_values_and_global_exclusion_remain_effective(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'Results'; rows=minimal_run(root); session=ReviewSession(root,rows)
            session.decide([rows[1]],METRIC,'include')
            row=session.effective(rows[1])
            self.assertTrue(included(row))
            self.assertFalse(collect_values([row],METRIC,True,[],[],'561'))
            self.assertEqual(len(collect_values([row],RATIO,True,[],[],'561')),1)
            self.assertTrue(math.isnan(usable_value({**row,'measured':True},METRIC)))
            session.decide([rows[1]],RATIO,'exclude')
            row=session.effective(rows[1])
            self.assertFalse(included(row))
            for qc in (True,False):self.assertFalse(collect_values([row],RATIO,qc,[],[],'561'))
            session.undo();self.assertTrue(included(session.effective(rows[1])))
            session.decide([rows[1]],RATIO,'clear')
            self.assertFalse(included(session.effective(rows[1])))

    def test_corrupt_and_pending_review_cannot_be_waived_by_include(self):
        row={METRIC:5,RATIO:2,'qc_flags':'aggregate_contact',
             'review_decisions':{METRIC:{'action':'include','flags':[]}},'_review_pending':True}
        self.assertIn('review_recalculation_pending',metric_qc_flags(row,RATIO))
        row.pop('_review_pending'); row['review_decisions']['*']={'action':'exclude'}
        self.assertIn('review_excluded',metric_qc_flags(row,RATIO))
        row['review_decisions']['*']=None
        self.assertIn('invalid_review_decision',metric_qc_flags(row,RATIO))


class PlacementRecoveryTests(unittest.TestCase):
    def test_publication_remeasures_only_approved_objects_and_retains_original_flags(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); rows=weak_run(root); source=root/'Results'
            self.assertTrue(all(r['alignment_status']=='alignment_unverified' for r in rows))
            self.assertTrue(all(math.isnan(float(r[RATIO])) for r in rows))
            original=(source/'current_measurements.json').read_bytes()
            session=ReviewSession(source,rows)
            session.decide([rows[0]],METRIC,'include');session.decide([rows[1]],RATIO,'exclude')
            self.assertTrue(placement_remeasurement_needed(session.effective(rows[0])))
            self.assertIn('1 publish reviewed placement',selection_note(
                [session.effective(r) for r in rows],RATIO,True,[],[],'561'))
            destination=root/'Reviewed';publish_session(session,root/'Masks',root/'Signal',destination)
            revised,_=read_measurement_rows(destination); keyed={identity(r):r for r in revised}
            approved=keyed[identity(rows[0])]
            for metric in (METRIC,RATIO,'membrane_to_outside_ratio','surface_mean_intensity'):
                self.assertTrue(math.isfinite(float(approved[metric])),metric)
                self.assertEqual(metric_qc_flags(approved,metric),[])
            self.assertEqual(approved['object_placement_reviewed'],'True')
            self.assertIn('alignment_unverified',approved['qc_flags'])
            self.assertEqual(approved['alignment_accepted'],'False')
            self.assertFalse(placement_remeasurement_needed(approved))
            self.assertEqual(len(collect_values(revised,RATIO,True,[],[],'561')),1)
            self.assertTrue(excluded(keyed[identity(rows[1])]))
            self.assertTrue(math.isnan(float(keyed[identity(rows[2])][RATIO])))
            self.assertEqual((source/'current_measurements.json').read_bytes(),original)
            self.assertFalse(ReviewSession(destination,revised).dirty)
            session=ReviewSession(destination,revised)
            session.decide([keyed[identity(rows[2])]],RATIO,'include')
            recheck(session,revised,root/'Masks',root/'Signal',{},object_id=int(rows[0]['vesicle_id']),metric=METRIC)
            second=root/'Reviewed2';publish_session(session,root/'Masks',root/'Signal',second)
            again,_=read_measurement_rows(second)
            self.assertEqual(len(collect_values(again,RATIO,True,[],[],'561')),2)
            self.assertEqual(sum(excluded(r) for r in again),1)

    def test_existing_published_legacy_includes_enable_publication_without_new_decisions(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);rows=weak_run(root);source=root/'Results'
            manifest=json.loads((source/'current_measurements.json').read_text())
            file=source/manifest['files'][0]['name']
            with file.open(newline='') as f:
                reader=csv.DictReader(f);names=reader.fieldnames;data=list(reader)
            names=names+['review_decisions']
            data[0]['review_decisions']=json.dumps({METRIC:{'action':'include','flags':['alignment_unverified']}})
            with file.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=names);writer.writeheader();writer.writerows(data)
            manifest['files'][0]['sha256']=hashlib.sha256(file.read_bytes()).hexdigest()
            (source/'current_measurements.json').write_text(json.dumps(manifest))
            rows,_=read_measurement_rows(source);session=ReviewSession(source,rows)
            self.assertEqual(session.data['decisions'],{})
            self.assertTrue(session.dirty)
            self.assertEqual(next(i for i in queue_items(rows,RATIO,session) if not i.get('field'))['kind'],'included')
            destination=root/'Recovered';publish_session(session,root/'Masks',root/'Signal',destination)
            revised,_=read_measurement_rows(destination)
            self.assertEqual(len(collect_values(revised,RATIO,True,[],[],'561')),1)
            self.assertFalse(ReviewSession(destination,revised).dirty)

    def test_single_object_save_approves_placement_without_accepting_neighbors(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);rows=weak_run(root);s=ReviewSession(root/'Results',rows)
            s.decide([rows[1]],METRIC,'exclude')
            recheck(s,rows,root/'Masks',root/'Signal',{},object_id=int(rows[0]['vesicle_id']),metric=METRIC)
            changed=s.effective(rows[0])
            self.assertTrue(included(changed));self.assertTrue(math.isfinite(float(changed[RATIO])))
            self.assertEqual(metric_qc_flags(changed,RATIO),[])
            self.assertTrue(excluded(s.effective(rows[1])))
            self.assertTrue(math.isnan(float(s.effective(rows[2])[RATIO])))
