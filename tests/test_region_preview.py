"""Preview-only geometry matches production regions without measuring or changing QC."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PyQt6.QtCore import Qt, QThreadPool
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from test_beads import fixture, options, geometry
from test_corrections import fixture as cell_fixture, options as cell_options, geometry as cell_geometry
from test_review_session import full_run
from vesicle_beads import preview_bead_regions, derive_bead_regions
from vesicle_background import BackgroundScene
from vesicle_region_preview import build_preview
from vesicle_analysis_gui import ThresholdValidationTab
from vesicle_review_canvas import FieldCanvas
from vesicle_outline import extract_outline


class RegionPreviewTests(unittest.TestCase):
    def test_cropped_bead_regions_match_edges_neighbors_and_invalid_pixels(self):
        labels,image,_=fixture()
        labels[:30,:27]=9;labels[87:104,70:82]=10
        valid=np.ones(image.shape,bool);valid[:5]=False;valid[40:60,30:45]=False
        for pixel in (.23,.46):
            opt=options('.',micron_per_pixel=pixel);g=geometry(opt)
            for ident in range(1,11):
                a=derive_bead_regions(labels==ident,labels,g,valid,opt,ident)
                b=preview_bead_regions(labels==ident,labels,g,valid,opt,ident)
                for key in ('membrane','lumen','outside'):
                    np.testing.assert_array_equal(a[key],b[key])
                    np.testing.assert_allclose(a[key+'_valid_fraction'],b[key+'_valid_fraction'],equal_nan=True)

    def test_fresh_aggregate_and_halo_preview_matches_production_for_all_object_types(self):
        for kind,halo in [('bead','off'),('guv','off'),('super','on')]:
            with self.subTest(kind=kind):
                if kind=='bead':
                    labels,image,_=fixture();opt=options('.',background_correction=True);g=geometry(opt)
                else:
                    labels,image=cell_fixture();opt=cell_options(object_type=kind,halo_mode=halo);g=cell_geometry()
                image[80:88,100:110]+=1500
                valid=np.ones(image.shape,bool);add=np.zeros_like(valid);remove=add.copy()
                add[73:78,100:105]=True;remove[80:83,101:105]=True
                placements={} if kind=='bead' else {n:dict(contour=extract_outline(labels==n)) for n in range(1,int(labels.max())+1)}
                expected=BackgroundScene(image,labels,labels,placements,g,opt,valid,add,remove)
                with patch('vesicle_beads.ring_observation',side_effect=AssertionError('preview ran ring QC')), \
                     patch('measure_vesicles.measure_one_object',side_effect=AssertionError('preview measured object')):
                    scene=BackgroundScene(image,labels,labels,placements,g,opt,valid,add,remove,preview_only=True)
                self.assertGreater(scene.aggregate.sum(),0)
                for name in ('aggregate','halo','surface_guard'):np.testing.assert_array_equal(getattr(scene,name),getattr(expected,name))
                for ident in scene.records:
                    for name in ('membrane','lumen','outside'):
                        np.testing.assert_array_equal(scene.records[ident]['regions'][name],expected.records[ident]['regions'][name])
                    self.assertNotIn('adequate',scene.records[ident]);self.assertNotIn('ring',scene.records[ident])
                settings=vars(opt).copy();settings.update(vars(g))
                metadata=dict(alignment=dict(matrix_rc=np.eye(3)),source_placements=placements)
                layers=build_preview(image,labels,labels,valid,add,remove,settings,metadata,{},display_ids=[1])
                np.testing.assert_array_equal(layers['membrane'],scene.records[1]['regions']['membrane'])
                np.testing.assert_array_equal(layers['aggregate'],scene.aggregate)


class PreviewGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])

    def test_validate_shortcut_v_replaces_i_on_canvas(self):
        canvas=FieldCanvas();canvas.selected=1;seen=[]
        canvas.shortcut.connect(lambda n,key:seen.append((n,key)))
        try:
            QTest.keyClick(canvas,Qt.Key.Key_I)
            self.assertEqual(seen,[])
            QTest.keyClick(canvas,Qt.Key.Key_V)
            self.assertEqual(seen,[(1,'V')])
        finally:canvas.close()

    def test_save_queues_fresh_preview_and_old_job_cannot_replace_new_field(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);full_run(root,1)
            tab=ThresholdValidationTab()
            tab.csv_dir_edit.setText(str(root/'Results'));tab.mask_dir_edit.setText(str(root/'Masks'))
            tab.signal_dir_edit.setText(str(root/'Signal'));tab.load_validation_data()
            view=tab.image_review;view.filter.setCurrentIndex(1)
            jobs=[]
            class Pool:
                def start(self,job):jobs.append(job)
            try:
                ident=int(view.groups[view.key][0]['vesicle_id'])
                before=copy.deepcopy(view.session.rows)
                with patch.object(QThreadPool,'globalInstance',return_value=Pool()), \
                     patch('measure_vesicles.measure_one_object',side_effect=AssertionError('Save measured object')):
                    view.begin_edit(ident)
                    center=view.canvas.points.mean(axis=0)
                    view.canvas.points=center+.97*(view.canvas.points-center)
                    view.save_edit()
                    self.assertEqual(len(jobs),1)
                    self.assertIsNone(view._preview_layers)
                    # A new requested preview supersedes the in-flight one.
                    view.queue_band_preview()
                    jobs[0].run();self.app.processEvents()
                    self.assertIsNone(view._preview_layers)
                    self.assertEqual(len(jobs),2)
                    jobs[1].run();self.app.processEvents()
                    self.assertIsNotNone(view._preview_layers)
                    self.assertIn('fresh aggregate',view.legend.text())
                    self.assertTrue(view.deferred_field())
                    self.assertEqual(view.session.rows,before)
                    view.queue_band_preview();last=jobs[-1]
                    view.invalidate_band_preview()
                    last.run();self.app.processEvents()
                    self.assertIsNone(view._preview_layers)
            finally:tab.close()


if __name__=='__main__':unittest.main()
