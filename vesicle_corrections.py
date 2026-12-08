"""Alignment/background integration, exact review artifacts and input-bound edits."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from vesicle_alignment import align, transform_points, warp_geometry
from vesicle_background import BackgroundScene
from vesicle_io import find_signal_for_mask, load_signal


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array,dtype=np.float64).tobytes()).hexdigest()


def correction_key(mask_name,channel):
    return hashlib.sha256((mask_name+'\n'+channel).encode()).hexdigest()[:24]


def enabled(options):
    return bool(getattr(options,'object_type','guv') == 'bead' or getattr(options,'background_correction',False) or
                getattr(options,'alignment_mode','off') != 'off' or
                getattr(options,'correction_overrides',None))


def validate_options(options):
    positive = ('alignment_max_shift_um','aggregate_threshold_sigma','aggregate_min_area_um2',
                'background_scale_um','halo_max_extent_um')
    for name in positive:
        value = getattr(options,name,None)
        if value is not None and (not np.isfinite(value) or value <= 0):
            raise ValueError(f'{name} must be finite and positive.')
    margin = getattr(options,'aggregate_margin_um',.35)
    coverage = getattr(options,'background_min_coverage',.5)
    if not np.isfinite(margin) or margin < 0 or not np.isfinite(coverage) or not 0 < coverage <= 1:
        raise ValueError('Invalid aggregate margin or minimum background coverage.')
    halo_enabled=(getattr(options,'halo_mode','auto')=='on' or
                  (getattr(options,'halo_mode','auto')=='auto' and getattr(options,'object_type','guv') == 'super'))
    required=options.membrane_half_width_um+options.outside_gap_um+3*max(options.micron_per_pixel,.35)
    if getattr(options,'background_correction',False) and halo_enabled and getattr(options,'halo_max_extent_um',4.) < required:
        raise ValueError(f'Halo search must reach at least {required:.2f} µm for three supported intervals beyond the membrane guard.')


def read_override(directory,key,hashes,shape):
    if not directory: return {},None,None
    path = Path(directory)/(key+'.json')
    if not path.exists(): return {},None,None
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('input_hashes') != hashes:
        raise ValueError(f'Review corrections are stale for {key}; input files or calibration changed.')
    arrays = Path(directory)/(key+'.npz')
    if not arrays.exists(): return data,None,None
    with np.load(arrays,allow_pickle=False) as saved:
        add,remove = saved['add'].astype(bool),saved['remove'].astype(bool)
    if add.shape != shape or remove.shape != shape: raise ValueError('Edited mask shape mismatch.')
    return data,add,remove


class CorrectionRun:
    def __init__(self,mask_path,signal_path,labels,signal,measured,entry,geometry,options,channel='',preview_override=None):
        validate_options(options)
        self.key = correction_key(Path(mask_path).name,channel)
        self.options,self.geometry,self.signal = options,geometry,signal
        self.original = labels.copy()
        self.hashes = dict(mask=sha(mask_path),signal=sha(signal_path),
                          calibration=sha(options.alignment_calibration) if getattr(options,'alignment_calibration',None) else None)
        reference = None; reference_path = None
        if getattr(options,'reference_dir',None):
            reference_path = find_signal_for_mask(Path(mask_path).name,Path(options.reference_dir))
            reference,_ = load_signal(reference_path,getattr(options,'reference_plane',None),
                        getattr(options,'reference_channel_index',None),getattr(options,'reference_projection','none'))
            if reference.shape != labels.shape: raise ValueError('Structural reference shape mismatch.')
            self.hashes['reference'] = sha(reference_path)
        override,add,remove = read_override(getattr(options,'correction_overrides',None),self.key,self.hashes,labels.shape)
        if preview_override is not None:
            override = preview_override
            add,remove = override.get('add'),override.get('remove')
        approved = override.get('reviewed_object_ids', [])
        if (not isinstance(approved, list) or any(type(i) is not int or i <= 0 for i in approved)
                or not set(approved) <= set(np.unique(labels))):
            raise ValueError('Invalid reviewed object placements for this acquisition.')
        self.reviewed_object_ids = set(approved)
        matrix,self.alignment = align(reference,signal,labels,options,channel,override)
        self.labels,self.valid = warp_geometry(labels,matrix)
        self.measured,_ = warp_geometry(labels if measured is None else measured,matrix)
        self.placements = {}
        for key,value in (entry or {}).get('objects',{}).items():
            record = dict(value)
            if record.get('contour') is not None:
                record['contour'] = transform_points(record['contour'],matrix)
            self.placements[int(key)] = record
        self.native_edits={}
        if override.get('outlines'):
            from vesicle_outline import apply_outlines,rasterize
            apply_outlines(self.labels, self.measured, self.placements, override['outlines'], matrix)
            for ident, contour in override['outlines'].items():
                self.native_edits[int(ident)]=rasterize(contour,self.original.shape)
        # Preserve original frame/object identity even if a transform clips it entirely.
        self.lost_ids = sorted(set(np.unique(labels[labels>0]))-(set(np.unique(self.labels[self.labels>0])) & set(np.unique(self.measured[self.measured>0]))))
        scene_options=argparse.Namespace(**vars(options))
        if 'halo_mode' in override: scene_options.halo_mode=override['halo_mode']
        validate_options(scene_options)
        self.scene = BackgroundScene(signal,self.labels,self.measured,self.placements,geometry,scene_options,self.valid,add,remove)
        self.arrays = dict(original_labels=labels,aligned_labels=self.labels,measurement_labels=self.measured,
                           aggregate=self.scene.aggregate,halo=self.scene.halo,valid=self.valid,
                           manual_add=self.scene.add,manual_remove=self.scene.remove,
                           source_measurement_labels=labels if measured is None else measured)
        if getattr(options,'object_type','guv') == 'bead':
            self.arrays['surface_guard'] = self.scene.surface_guard
        self.metadata = dict(schema_version=1,key=self.key,input_hashes=self.hashes,
                signal_array_sha256=array_sha(signal),channel=channel,
                mask_path=str(Path(mask_path).resolve()),signal_path=str(Path(signal_path).resolve()),
                reference_path=str(reference_path.resolve()) if reference_path else None,
                alignment=self.alignment,lost_object_ids=[int(i) for i in self.lost_ids],
                detection_model_support=self.scene.support,objects={},
                source_placements={str(k):{**v,'contour':np.asarray(v['contour']).tolist() if v.get('contour') is not None else None}
                                   for k,v in (entry or {}).get('objects',{}).items()},
                reviewed_outline_ids=sorted(self.native_edits),
                reviewed_object_ids=sorted(self.reviewed_object_ids),
                halo_mode=scene_options.halo_mode)
        self.artifact_file=self.key+'.json'

    def regions(self,label_id):
        return self.scene.records[label_id]['regions']

    def morphology_instance(self,label_id):
        if label_id in self.native_edits:
            return self.native_edits[label_id]
        return self.original==label_id

    def stats_for_row(self,label_id):
        rec = self.scene.records[label_id]
        return dict(correction_artifact=self.artifact_file,
            object_placement_reviewed=label_id in self.reviewed_object_ids,
            alignment_status=self.alignment['status'],alignment_accepted=self.alignment['accepted'],
            alignment_dy_px=self.alignment['matrix_rc'][0][2],alignment_dx_px=self.alignment['matrix_rc'][1][2],
            alignment_residual_px=self.alignment.get('residual_px'),
            alignment_landmarks=self.alignment.get('inliers',0),
            background_correction_enabled=self.scene.enabled,
            background_before_exclusion=rec['before_median'],background_angular_coverage=rec['coverage'],
            background_adequate=rec['adequate'],aggregate_excluded_fraction=rec['aggregate_fraction'],
            aggregate_contact=rec['contact'],halo_extent_um=rec.get('halo_extent_um',0.),
            halo_unresolved_sectors=rec.get('halo_unresolved_sectors',0),
            halo_aware_background=self.scene.halo_enabled)

    def finish_row(self,row,label_id,camera_offset):
        rec = self.scene.records[label_id]
        row.update(self.stats_for_row(label_id))
        cy,cx=ndi.center_of_mass(self.labels==label_id)
        row['aligned_centroid_y_px']=float(cy);row['aligned_centroid_x_px']=float(cx)
        flags = set(filter(None,row.get('qc_flags','').split(';')))
        if not self.alignment['accepted']: flags.add('alignment_unverified')
        if any(np.any(a[[0,-1],:] == label_id) or np.any(a[:,[0,-1]] == label_id)
               for a in (self.labels, self.measured)):
            flags.add('alignment_touches_image_edge')
        if rec['contact']: flags.add('aggregate_contact')
        if rec.get('surface_capture_failed', False): flags.add('bead_surface_outside_band')
        if rec.get('halo_unresolved_sectors',0) and not rec['adequate']: flags.add('halo_incomplete')
        row['review_flags']='halo_partially_obstructed' if rec.get('halo_unresolved_sectors',0) else ''
        if not rec['adequate']: flags.add('background_insufficient')
        row['background_after_exclusion'] = row['local_background_intensity']
        row['membrane_background_corrected_before_exclusion'] = row['membrane_mean_intensity']-rec['before_median']
        from vesicle_stats import safe_ratio
        row['membrane_to_outside_before_exclusion'] = safe_ratio(row['membrane_mean_intensity']-camera_offset,rec['before_median']-camera_offset)
        row['diagnostic_membrane_mean_unverified_alignment'] = row['membrane_mean_intensity'] if not self.alignment['accepted'] else float('nan')
        placement_approved = self.alignment['accepted'] or label_id in self.reviewed_object_ids
        if not placement_approved:
            # Geometry counts remain auditable; fluorescence outputs are not certified.
            for key in list(row):
                if key.startswith(('membrane_','lumen_','core_','mask_','outside_','log2_')) and not key.endswith(('_qc_flags','_qc_eligible')) and any(s in key for s in ('intensity','mean','median','ratio','integral','corrected','snr','contrast','excess','norm','cv')):
                    if isinstance(row[key],(int,float,np.number)): row[key] = float('nan')
            row['enrichment_censored'] = True
        row['qc_flags']=';'.join(sorted(flags));row['qc_pass']=not flags
        for key in list(row):
            if key.endswith('_qc_eligible'):
                metric=key[:-12]
                row[key]=bool(row[key] and placement_approved and np.isfinite(row.get(metric,np.nan)))
                if not self.alignment['accepted']:
                    row[metric+'_qc_flags']=';'.join(filter(None,[str(row.get(metric+'_qc_flags','')),'alignment_unverified']))
        self.record_regions(label_id)

    def record_regions(self,label_id):
        from vesicle_review import contour_pixels,boundary
        rec=self.scene.records[label_id];r=rec['regions']
        contour=self.placements.get(label_id,{}).get('contour')
        contour=boundary(self.measured==label_id) if contour is None else contour_pixels(contour,self.labels.shape)
        packed=(r['membrane'].astype(np.uint8) | (r['lumen'].astype(np.uint8)<<1) |
                (r['outside'].astype(np.uint8)<<2) | (contour.astype(np.uint8)<<3))
        yy,xx=np.where(packed)
        bbox=[int(yy.min()),int(yy.max()+1),int(xx.min()),int(xx.max()+1)] if len(yy) else [0,0,0,0]
        y0,y1,x0,x1=bbox
        self.arrays[f'object_{label_id}']=packed[y0:y1,x0:x1]
        self.metadata['objects'][str(label_id)]={**self.stats_for_row(label_id),'bbox':bbox,
                    'profile_distance_um':rec.get('profile_distance_um',[]),'profile_excess':rec.get('profile_excess',[]),
                    'halo_radii_um':rec.get('halo_radii_um',[]),
                    'region_counts':{name:int(r[name].sum()) for name in ('membrane','lumen','outside')}}
        if 'ring' in rec:
            self.metadata['objects'][str(label_id)]['surface_ring_diagnostic'] = rec['ring']
            self.metadata['objects'][str(label_id)]['surface_capture_failed'] = rec['surface_capture_failed']

    def save(self,directory):
        root=Path(directory)/'Corrections';root.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(root/(self.key+'.npz'),**self.arrays)
        self.metadata['arrays_sha256']=sha(root/(self.key+'.npz'))
        (root/self.artifact_file).write_text(json.dumps(self.metadata,indent=2,allow_nan=True),encoding='utf-8')


def add_arguments(parser):
    p=parser.add_argument_group('channel alignment and background exclusions')
    p.add_argument('--alignment-mode',choices=['off','auto','calibrated'],default='off')
    p.add_argument('--alignment-calibration',help='Validated structural-to-signal calibration JSON')
    p.add_argument('--alignment-max-shift-um',type=float,default=2.)
    p.add_argument('--strict-bead-alignment',dest='assisted_bead_alignment',action='store_false',
                   help='Use the original 60 percent bead consensus threshold.')
    p.add_argument('--background-correction',action='store_true',help='Enable large bright aggregate exclusions and background support checks')
    p.add_argument('--aggregate-threshold-sigma',type=float,default=8.)
    p.add_argument('--aggregate-min-area-um2',type=float,default=1.)
    p.add_argument('--aggregate-margin-um',type=float,default=.35)
    p.add_argument('--background-scale-um',type=float,default=12.)
    p.add_argument('--background-min-coverage',type=float,default=.5)
    p.add_argument('--halo-mode',choices=['auto','on','off'],default='auto',help='Auto enables halo estimation for SUPER only')
    p.add_argument('--halo-max-extent-um',type=float,default=4.)
    p.add_argument('--correction-overrides',help='Directory of input-bound reviewed alignment/mask edits')


def review_options(directory,mask_dir,signal_dir,override_dir,destination):
    from measure_vesicles import build_parser
    root=Path(directory)
    data=json.loads((root/'measurement_provenance.json').read_text(encoding='utf-8'))
    settings=vars(build_parser().parse_args(['--mask-dir',str(mask_dir),'--signal-dir',str(signal_dir),
                                          '--micron-per-pixel',str(data['settings']['micron_per_pixel'])]))
    settings.update({k: v for k, v in data['settings'].items() if k in settings})
    # Older published fields retain their original registration unless explicitly upgraded.
    settings['assisted_bead_alignment']=data['settings'].get('assisted_bead_alignment',False)
    # Plans are durable copies saved by publish_run, not the GUI temporary file.
    for key in ('analysis_plan','metadata_manifest','alignment_calibration','correction_overrides'):
        old=settings.get(key)
        if old and not Path(old).exists():
            local=root/Path(old.replace('\\','/')).name
            if local.exists(): settings[key]=str(local)
    if settings.get('reference_dir') and not Path(settings['reference_dir']).is_dir():
        settings['reference_dir']=str(Path(mask_dir).parent/'Segmentation')
    settings.update(mask_dir=str(mask_dir),signal_dir=str(signal_dir),out_dir=str(destination),
                    correction_overrides=str(override_dir))
    return argparse.Namespace(**settings)


def rerun_review(directory,mask_dir,signal_dir,override_dir,destination,progress_callback=None):
    """Recalculate into a NEW run; never patch CSVs behind the provenance record."""
    from measure_vesicles import process
    settings=review_options(directory,mask_dir,signal_dir,override_dir,destination)
    if Path(destination).exists(): raise ValueError('Recalculation destination must be a new folder.')
    if progress_callback: progress_callback('Recalculating the run with reviewed corrections; previous results are preserved.')
    process(Path(mask_dir),Path(signal_dir),Path(destination),settings)
    return str(destination)
