import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import tifffile
from scipy import ndimage as ndi
from measure_vesicles import build_parser,main,measure_one_object
from vesicle_reference_io import resolve_reference_options
from vesicle_beads import derive_bead_regions,estimate_bead_translation
from vesicle_regions import CompartmentGeometry,image_background,derive_regions
from vesicle_corrections import CorrectionRun,rerun_review
from vesicle_review import ReviewGeometry


def fixture(shift=(0.,0.), radial=2., amplitude=70., seed=5):
    yy,xx=np.indices((340,340));labels=np.zeros(yy.shape,np.int32)
    image=np.full(yy.shape,130.,float);truth=np.zeros(yy.shape,float)
    for i,(y,x) in enumerate([(65,65),(65,175),(65,280),(180,70),(180,185),(280,70),(280,185),(280,280)],1):
        radius=19+i%4
        labels[np.hypot(yy-y,xx-x)<radius]=i
        delta=radial[i-1] if isinstance(radial,(list,tuple)) else radial
        ring=amplitude*np.exp(-.5*((np.hypot(yy-y-shift[0],xx-x-shift[1])-radius-delta)/1.1)**2)
        truth+=ring
    image+=truth+np.random.default_rng(seed).normal(0,2,yy.shape)
    return labels,image,truth


def options(directory,**changes):
    args=build_parser().parse_args(['--mask-dir',str(directory),'--signal-dir',str(directory),
        '--reference-dir',str(directory),'--object-type','bead','--micron-per-pixel','.23'])
    args.glcm_angles_rad=[0.];args.halo_mode='off'
    for k,v in changes.items():setattr(args,k,v)
    return resolve_reference_options(args)


def geometry(opt):
    return CompartmentGeometry(**{key:getattr(opt,key) for key in CompartmentGeometry.__dataclass_fields__})


class BeadGeometryTests(unittest.TestCase):
    def test_rim_outside_old_band_is_captured_and_never_background(self):
        labels,image,truth=fixture(radial=4.)
        with tempfile.TemporaryDirectory() as d:
            opt=options(d);g=geometry(opt)
            new=derive_bead_regions(labels==1,labels,g,np.isfinite(image),opt,1)
            old=derive_regions(labels==1,labels,CompartmentGeometry(.47,.47,.47,2.5,.23,.7))
            self.assertGreater(truth[new['membrane']].sum(),truth[old['membrane']].sum()*3)
            self.assertGreater(truth[old['outside']].sum(),truth[new['outside']].sum()*10)
            self.assertLess(truth[new['outside']].max(),.1)

    def test_background_excludes_every_neighbours_surface_and_guard(self):
        labels,image,_=fixture()
        labels[130:160,110:140]=9
        with tempfile.TemporaryDirectory() as d:
            opt=options(d);g=geometry(opt);surface=np.zeros(labels.shape,bool);outside=surface.copy()
            for i in np.unique(labels[labels>0]):
                r=derive_bead_regions(labels==i,labels,g,np.isfinite(image),opt,int(i))
                surface|=r['membrane'];outside|=r['outside']
            self.assertFalse(np.any(surface&outside))
            distance=ndi.distance_transform_edt(labels==0)-.5
            self.assertTrue(np.all(distance[outside]>(1.4+.7)/.23))

    def test_geometry_does_not_depend_on_brightness(self):
        labels,image,_=fixture()
        with tempfile.TemporaryDirectory() as d:
            opt=options(d);g=geometry(opt)
            a=derive_bead_regions(labels==1,labels,g,np.isfinite(image),opt,1)
            b=derive_bead_regions(labels==1,labels,g,np.isfinite(image*50),opt,1)
            for k in ('membrane','lumen','outside'):np.testing.assert_array_equal(a[k],b[k])

    def test_bead_preset_rejects_incompatible_method_and_widths(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(options(d).reference_kind,'dic')
            with self.assertRaises(ValueError):options(d,membrane_method='fit')
            with self.assertRaises(ValueError):options(d,bead_surface_inner_um=-1)


class BeadAlignmentTests(unittest.TestCase):
    def test_translation_not_confused_with_different_radial_offsets(self):
        labels,image,_=fixture(shift=(1.5,-2.5),radial=[1,3,2,1.5,2.5,1,3,2])
        r=estimate_bead_translation(image,labels,8,11)
        self.assertTrue(r['accepted'],r)
        np.testing.assert_allclose([r['dy_px'],r['dx_px']],[1.5,-2.5],atol=.4)

    def test_large_distractor_does_not_move_the_field(self):
        labels,image,_=fixture(shift=(-1.25,2.))
        image[60:80,85:100]+=2000
        r=estimate_bead_translation(image,labels,8,11)
        self.assertTrue(r['accepted'],r)
        np.testing.assert_allclose([r['dy_px'],r['dx_px']],[-1.25,2.],atol=.4)

    def test_noise_only_is_not_registered_in_twenty_trials(self):
        for seed in range(20):
            labels,image,_=fixture(amplitude=0,seed=seed)
            self.assertFalse(estimate_bead_translation(image,labels,8,11)['accepted'],seed)

    def test_single_bright_bead_is_not_enough(self):
        labels,image,_=fixture();labels[labels!=1]=0
        self.assertFalse(estimate_bead_translation(image,labels,8,11)['accepted'])


class BeadPipelineTests(unittest.TestCase):
    def test_manifest_reference_folder_is_resolved_before_result_snapshot(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);labels,image,_=fixture()
            for name in ('Masks','Signal','Segmentation'):(root/name).mkdir()
            tifffile.imwrite(root/'Masks/a_cp_masks.tif',labels)
            tifffile.imwrite(root/'Signal/a.tif',image)
            tifffile.imwrite(root/'Segmentation/a.tif',ndi.sobel((labels>0).astype(float)))
            branch=dict(condition='Beads',condition_2='No condition 2',timepoint='Initial',
                subcondition='Sample',subsubcondition=None,subsubsubcondition=None,replicate=1)
            manifest=root/'experiment_manifest.json'
            manifest.write_text(json.dumps(dict(manifest_version=4,
                records=[dict(branch,standardized_stem='a',image_number=1)],
                segmentation_reference_kind='dic',segmentation_reference_dir='Segmentation')))
            before=manifest.read_bytes()
            plan=root/'analysis_plan.json'
            plan.write_text(json.dumps(dict(plan_version=4,pool_replicates=False,
                rules=[dict(branch,include=True,output_condition='Beads',output_timepoint='Initial')])) )
            code=main(['--mask-dir',str(root/'Masks'),'--signal-dir',str(root/'Signal'),
                '--out-dir',str(root/'Results'),'--micron-per-pixel','.23','--object-type','bead',
                '--metadata-manifest',str(manifest),'--analysis-plan',str(plan),
                '--camera-offset','100','--saturation-level','65535'])
            self.assertEqual(code,0)
            self.assertEqual(manifest.read_bytes(),before)
            provenance=json.loads((root/'Results/measurement_provenance.json').read_text())
            self.assertEqual(Path(provenance['settings']['reference_dir']), (root/'Segmentation').resolve())
            self.assertEqual(Path(provenance['settings']['metadata_manifest']).parent,(root/'Results').resolve())
            with next((root/'Results').glob('*.csv')).open() as f:rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),8)
            self.assertTrue(all(r['reference_kind']=='dic' for r in rows))

    def test_supported_ring_outside_band_is_flagged_and_not_reported_as_surface(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);labels,image,_=fixture(radial=7.)
            mask=root/'a_cp_masks.tif';signal=root/'a.tif'
            tifffile.imwrite(mask,labels);tifffile.imwrite(signal,image)
            opt=options(root);opt.reference_dir=None;g=geometry(opt)
            c=CorrectionRun(mask,signal,labels,image,None,None,g,opt)
            row=measure_one_object(1,c.labels,image,image,g,image_background(image,labels,25),100,'user',65535,opt,(0,1000),measurement_labels=c.measured,correction=c)
            self.assertIn('bead_surface_outside_band',row['qc_flags'])
            self.assertFalse(row['surface_background_corrected_mean_qc_eligible'])
            self.assertTrue(np.isnan(row['surface_mean_intensity']))
            self.assertTrue(np.isnan(row['local_background_intensity']))

    def test_published_beads_use_dic_masks_and_survive_review_recalculation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);labels,image,_=fixture(shift=(1.,2.))
            for name in ('Masks','Signal','Segmentation'):(root/name).mkdir()
            mask=root/'Masks/a_cp_masks.tif';signal=root/'Signal/a.tif'
            tifffile.imwrite(mask,labels);tifffile.imwrite(signal,image)
            # DIC is deliberately unlike a fluorescent membrane; it is never
            # passed to the old fluorescence-reference ridge locator.
            tifffile.imwrite(root/'Segmentation/a.tif',ndi.sobel((labels>0).astype(float)))
            with patch('vesicle_reference_io.locate_reference_contour',side_effect=AssertionError('DIC peak refinement is invalid')):
                main(['--mask-dir',str(root/'Masks'),'--signal-dir',str(root/'Signal'),
                    '--reference-dir',str(root/'Segmentation'),'--object-type','bead',
                    '--out-dir',str(root/'Results'),'--micron-per-pixel','.23','--alignment-mode','auto',
                    '--camera-offset','100','--saturation-level','65535','--halo-mode','off'])
            with next((root/'Results').glob('*.csv')).open() as f:rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),8)
            self.assertTrue(all(r['reference_kind']=='dic' for r in rows))
            self.assertTrue(all(r['alignment_accepted']=='True' for r in rows))
            self.assertTrue(all(np.isnan(float(r['lumen_to_membrane_ratio'])) for r in rows))
            self.assertTrue(all(float(r['core_area_px'])>0 for r in rows))
            self.assertTrue(all(float(r['surface_background_corrected_mean'])>5 for r in rows))
            settings=json.loads((root/'Results/measurement_provenance.json').read_text())['settings']
            review=ReviewGeometry(root/'Results',mask,labels,image,{int(r['vesicle_id']):r for r in rows},settings)
            layers=review.layers()
            self.assertFalse(np.any(layers['outside']&layers['surface_guard']))
            self.assertFalse(np.any(layers['outside']&layers['membrane']))
            original=(root/'Results/current_measurements.json').read_bytes()
            edit=root/'edits';edit.mkdir()
            artifact=next((root/'Results/Corrections').glob('*.json'));record=json.loads(artifact.read_text())
            (edit/artifact.name).write_text(json.dumps({'input_hashes':record['input_hashes'],'shift_rc':[1.,2.]}))
            np.savez_compressed(edit/(record['key']+'.npz'),add=np.zeros(labels.shape,bool),remove=np.ones(labels.shape,bool))
            rerun_review(root/'Results',root/'Masks',root/'Signal',edit,root/'Revised')
            self.assertEqual(original,(root/'Results/current_measurements.json').read_bytes())
            with np.load(next((root/'Revised/Corrections').glob('*.npz'))) as arrays:
                data=json.loads(next((root/'Revised/Corrections').glob('*.json')).read_text())
                for key,rec in data['objects'].items():
                    y0,y1,x0,x1=rec['bbox'];out=(arrays['object_'+key]&4)>0
                    self.assertFalse(np.any(out&arrays['surface_guard'][y0:y1,x0:x1]))

    def test_flat_and_negative_surfaces_are_retained_without_lumen_snr_filter(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);labels,image,_=fixture(amplitude=-3)
            mask=root/'a_cp_masks.tif';signal=root/'a.tif'
            tifffile.imwrite(mask,labels);tifffile.imwrite(signal,image)
            opt=options(root);opt.reference_dir=None;g=geometry(opt)
            c=CorrectionRun(mask,signal,labels,image,None,None,g,opt)
            values=[]
            for label_id in range(1,9):
                row=measure_one_object(label_id,c.labels,image,image,g,image_background(image,labels,25),100,'user',65535,opt,(0,1000),measurement_labels=c.measured,correction=c)
                self.assertNotIn('low_lumen_snr',row['qc_flags'])
                self.assertTrue(row['surface_background_corrected_mean_qc_eligible'],row['qc_flags'])
                values.append(row['surface_background_corrected_mean'])
            self.assertLess(np.mean(values),-.3)


if __name__=='__main__':unittest.main()
