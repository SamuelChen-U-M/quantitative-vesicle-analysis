import argparse
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
import tifffile
from vesicle_alignment import estimate_translation,fit_calibration,transform_points,warp_geometry,load_calibration
from vesicle_background import BackgroundScene
from vesicle_regions import CompartmentGeometry
from vesicle_corrections import CorrectionRun,read_override
from vesicle_review import ReviewGeometry,GeometryUnavailable
from measure_vesicles import build_parser,measure_one_object
from vesicle_regions import image_background


def fixture(seed=13):
    rng=np.random.default_rng(seed)
    yy,xx=np.indices((240,240));labels=np.zeros((240,240),np.int32)
    ref=np.full(labels.shape,100.,float)
    for i,(y,x) in enumerate([(40,40),(42,110),(40,187),(110,43),(115,116),(110,187),(186,40),(187,109),(186,185)],1):
        r=np.hypot(yy-y,xx-x);radius=8+i%4
        labels[r<radius]=i
        ref+=(150+15*i)*np.exp(-.5*((r-radius)/1.1)**2)
    return labels,ref+rng.normal(0,1,labels.shape)


def options(**kwargs):
    p=build_parser().parse_args(['--mask-dir','.','--signal-dir','.','--micron-per-pixel','.23'])
    p.reference_kind='mask';p.membrane_method='band';p.glcm_angles_rad=[0.]
    p.background_correction=True;p.halo_mode='off'
    for key,value in kwargs.items(): setattr(p,key,value)
    return p


def geometry():
    return CompartmentGeometry(.47,.47,.47,1.5,.23,.7)


class AlignmentTests(unittest.TestCase):
    def test_known_subpixel_shift_and_aggregate_distractors(self):
        labels,reference=fixture()
        signal=ndi.shift(reference,(1.4,-2.25),order=3,mode='constant',cval=100)
        signal[50:65,65:80]+=2000
        estimate=estimate_translation(reference,signal,labels,8)
        self.assertTrue(estimate['accepted'],estimate)
        np.testing.assert_allclose([estimate['dy_px'],estimate['dx_px']],[1.4,-2.25],atol=.2)

    def test_absent_shared_structures_are_not_registered(self):
        labels,reference=fixture()
        estimate=estimate_translation(reference,np.ones(reference.shape)*100,labels,8)
        self.assertFalse(estimate['accepted'])

    def test_translation_calibration_and_held_out_error(self):
        source=np.array([[10,10],[10,80],[80,10],[80,80],[40,40]],float)
        target=source+[1.25,-2.5]
        calibration=fit_calibration(source,target)
        np.testing.assert_allclose(transform_points(source,calibration['matrix_rc']),target)
        self.assertLess(calibration['validation_rms_px'],1e-8)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'calibration.json'
            path.write_text(json.dumps(dict(schema_version=1,direction='structural_to_signal_rc',
                image_shape=[100,100],micron_per_pixel=.23,channels={'561':calibration})))
            load_calibration(path,'561',(100,100),.23)
            with self.assertRaises(ValueError): load_calibration(path,'561',(101,100),.23)
            with self.assertRaises(ValueError): load_calibration(path,'488',(100,100),.23)

    def test_affine_degeneracy_rejected(self):
        p=np.array([[x,x] for x in range(6)],float)
        with self.assertRaises(ValueError): fit_calibration(p,p,'affine')

    def test_no_wrap_or_signal_interpolation(self):
        labels=np.zeros((32,32),int);labels[1:5,1:5]=7
        matrix=np.eye(3);matrix[:2,2]=[-4,3]
        moved,valid=warp_geometry(labels,matrix)
        self.assertFalse(moved[-4:].any());self.assertFalse(valid[-4:].any())
        self.assertEqual(set(np.unique(moved)),{0,7})


class BackgroundTests(unittest.TestCase):
    def scene(self,image,labels,**kwargs):
        return BackgroundScene(image,labels,labels,{},geometry(),options(**kwargs),np.ones(labels.shape,bool))

    def test_clean_background_not_trimmed_and_signal_regions_preserved(self):
        labels,signal=fixture()
        scene=self.scene(signal,labels)
        values=np.concatenate([signal[r['regions']['outside']] for r in scene.records.values()])
        self.assertLess(abs(np.median(values)-100),.3)
        self.assertLess(scene.aggregate.mean(),.005)
        from vesicle_regions import derive_regions
        for label_id,rec in scene.records.items():
            original=derive_regions(labels==label_id,labels,geometry())
            np.testing.assert_array_equal(rec['regions']['membrane'],original['membrane'])
            np.testing.assert_array_equal(rec['regions']['lumen'],original['lumen'])

    def test_bright_aggregate_excluded_but_original_pixels_unchanged(self):
        labels,signal=fixture();signal[20:30,35:47]+=1000
        original=signal.copy();scene=self.scene(signal,labels)
        self.assertGreater(scene.aggregate[21:29,36:46].mean(),.8)
        self.assertFalse(np.any(scene.records[1]['regions']['outside'] & scene.aggregate))
        np.testing.assert_array_equal(signal,original)

    def test_halo_moves_sampling_outward_and_is_bounded(self):
        yy,xx=np.indices((160,160));r=np.hypot(yy-80,xx-80)
        labels=(r<15).astype(int)
        image=100+200*np.exp(-.5*((r-15)/3)**2)+np.random.default_rng(1).normal(0,1,r.shape)
        scene=self.scene(image,labels,halo_mode='on',halo_max_extent_um=4.)
        rec=scene.records[1]
        self.assertGreater(rec['halo_extent_um'],.94)
        self.assertLessEqual(rec['halo_extent_um'],4.01)
        self.assertTrue(rec['adequate'])
        self.assertLess(np.median(image[rec['regions']['outside']]),103)
        self.assertGreater(rec['before_median'],np.median(image[rec['regions']['outside']])+3)

    def test_no_clean_halo_support_means_unavailable(self):
        yy,xx=np.indices((120,120));r=np.hypot(yy-60,xx-60)
        labels=(r<14).astype(int);image=100+200*np.exp(-r/30)
        scene=self.scene(image,labels,halo_mode='on',halo_max_extent_um=2.)
        self.assertFalse(scene.records[1]['adequate'])


class ArtifactTests(unittest.TestCase):
    def test_full_publish_review_recalculation_preserves_old_run_and_ids(self):
        from measure_vesicles import main
        from vesicle_corrections import rerun_review
        import csv
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);labels,image=fixture()
            for name in ('Masks','Signal','Segmentation'): (root/name).mkdir()
            mask=root/'Masks/a_cp_masks.tif';signal=root/'Signal/a.tif'
            tifffile.imwrite(mask,labels);tifffile.imwrite(signal,image)
            tifffile.imwrite(root/'Segmentation/a.tif',image)
            output=root/'Results'
            main(['--mask-dir',str(root/'Masks'),'--signal-dir',str(root/'Signal'),
                  '--reference-dir',str(root/'Segmentation'),'--reference-kind','mask',
                  '--out-dir',str(output),'--micron-per-pixel','.23','--membrane-method','band',
                  '--alignment-mode','auto','--background-correction','--halo-mode','off','--camera-offset','0'])
            artifact=next((output/'Corrections').glob('*.json'));data=json.loads(artifact.read_text())
            self.assertTrue(data['alignment']['accepted'])
            old_manifest=(output/'current_measurements.json').read_bytes()
            edits=root/'edits';edits.mkdir()
            (edits/artifact.name).write_text(json.dumps({'input_hashes':data['input_hashes'],'shift_rc':[1.5,-.5]}))
            rerun_review(output,root/'Masks',root/'Signal',edits,root/'Revised')
            self.assertEqual(old_manifest,(output/'current_measurements.json').read_bytes())
            with next((root/'Revised').glob('*.csv')).open() as f:rows=list(csv.DictReader(f))
            self.assertEqual({int(r['vesicle_id']) for r in rows},set(range(1,10)))
            self.assertTrue(all(r['alignment_status']=='manual_reviewed' for r in rows))
            review=ReviewGeometry(root/'Revised',mask,labels,image,{int(r['vesicle_id']):r for r in rows},
                                  json.loads((root/'Revised/measurement_provenance.json').read_text())['settings'])
            self.assertGreater(review.layers()['outside'].sum(),0)
            self.assertTrue((root/'Revised/Review_overrides'/artifact.name).exists())

    def test_insufficient_background_never_falls_back_to_field(self):
        from vesicle_metrics import metric_qc_flags
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);labels,image=fixture()
            mask=root/'a_cp_masks.tif';signal=root/'a.tif'
            tifffile.imwrite(mask,labels);tifffile.imwrite(signal,image)
            opt=options();g=geometry()
            c=CorrectionRun(mask,signal,labels,image,None,None,g,opt)
            c.scene.records[1]['adequate']=False
            row=measure_one_object(1,c.labels,image,image,g,image_background(image,labels,15),0,'test',65535,opt,(0,500),measurement_labels=c.measured,correction=c)
            self.assertTrue(np.isnan(row['local_background_intensity']))
            self.assertTrue(np.isnan(row['membrane_to_outside_ratio']))
            self.assertTrue(np.isfinite(row['membrane_mean_intensity']))
            self.assertIn('background_insufficient',metric_qc_flags(row,'membrane_to_outside_ratio'))
            self.assertNotIn('background_insufficient',metric_qc_flags(row,'membrane_mean_intensity'))

    def test_saved_geometry_exact_and_input_changes_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);labels,image=fixture();image[20:30,35:47]+=1000
            mask=root/'a_cp_masks.tif';signal=root/'a.tif'
            tifffile.imwrite(mask,labels);tifffile.imwrite(signal,image.astype(np.float32))
            image=tifffile.imread(signal).astype(float);opt=options();g=geometry()
            c=CorrectionRun(mask,signal,labels,image,None,None,g,opt,'561')
            fields=image_background(image,labels,15,exclusion_mask=c.scene.exclusion)
            row=measure_one_object(1,c.labels,image,image,g,fields,0,'test',65535,opt,(0,500),measurement_labels=c.measured,correction=c)
            c.save(root)
            settings={**vars(opt),**vars(g)}
            review=ReviewGeometry(root,mask,labels,image,{1:row},settings)
            for name in ('membrane','lumen','outside'):
                np.testing.assert_array_equal(review.layers(1)[name],c.regions(1)[name])
            changed=image.copy();changed[0,0]+=1
            with self.assertRaises(GeometryUnavailable): ReviewGeometry(root,mask,labels,changed,{1:row},settings)
            override=root/'edits';override.mkdir()
            (override/(c.key+'.json')).write_text(json.dumps({'input_hashes':{'mask':'wrong'},'shift_rc':[0,0]}))
            with self.assertRaises(ValueError): read_override(override,c.key,c.hashes,labels.shape)

    def test_unverified_alignment_does_not_publish_ratios(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);labels,image=fixture()
            mask=root/'a_cp_masks.tif';signal=root/'a.tif'
            tifffile.imwrite(mask,labels);tifffile.imwrite(signal,image)
            opt=options(alignment_mode='auto');g=geometry()
            c=CorrectionRun(mask,signal,labels,image,None,None,g,opt)
            row=measure_one_object(1,c.labels,image,image,g,image_background(image,labels,15),0,'test',65535,opt,(0,500),measurement_labels=c.measured,correction=c)
            self.assertFalse(row['alignment_accepted']);self.assertFalse(row['qc_pass'])
            self.assertTrue(np.isnan(row['membrane_to_outside_ratio']))
            self.assertTrue(np.isfinite(row['diagnostic_membrane_mean_unverified_alignment']))


if __name__=='__main__': unittest.main()
