"""Recheck a single field at the original run's calibration and hierarchy."""
from pathlib import Path
import csv
import json
import shutil
import uuid
import numpy as np
from vesicle_review_session import identity, records, excluded, finite, SOFT_FLAGS, included, write_placement_approvals, preview_token
from vesicle_metrics import metric_qc_flags


def status(row, metric):
    decisions=records(row)
    if excluded(row):
        return 'excluded'
    if row.get('_review_pending') and not row.get('_review_deferred'):
        return 'pending'
    decision=decisions.get(metric,{}).get('action')
    if included(row):
        return 'included'
    basis=dict(row)
    if basis.get('_review_deferred'):basis.pop('_review_pending',None)
    flags=metric_qc_flags(basis,metric)
    if flags or not finite(row,metric):
        return 'warning' if finite(row,metric) and set(flags)<=SOFT_FLAGS else 'failed'
    return 'accepted' if decision=='accept' else 'ready'


def geometry_directory(session, artifact):
    token=preview_token(session.data['pending'].get(artifact,{}))
    return session.bundle_path(token)/'Preview' if token else session.directory


def suggestion_candidate(data, settings):
    """Shortlist older bead runs for rechecking with the v6.3 registration engine."""
    a=data['alignment']
    return (settings.get('object_type')=='bead' and a.get('status')=='alignment_unverified'
            and a.get('inliers',0)>=3 and a['inliers']>a.get('votes',0)*.5
            and a.get('residual_px') is not None and a['residual_px']<=.85
            and np.hypot(a['dy_px'],a['dx_px'])*settings['micron_per_pixel']<=settings.get('alignment_max_shift_um',2.))


def recheck(session, rows, masks, signal_root, updates, *, arrays=None, object_id=None, metric=None, reinstate=True):
    from measure_vesicles import process_channel, discover_signal_channels, psf_for_channel
    from vesicle_corrections import review_options
    row=rows[0]
    edited_row=None
    if object_id is not None:
        edited_row=next((r for r in rows if int(float(r['vesicle_id']))==object_id),None)
        if edited_row is None:
            raise ValueError('The selected object is absent from this field.')
    artifact=row['correction_artifact']
    if Path(artifact).name!=artifact or not artifact.endswith('.json'):
        raise ValueError('This field has no saved correction geometry.')
    source=json.loads((session.directory/'Corrections'/artifact).read_text(encoding='utf-8'))
    token=uuid.uuid4().hex[:12]
    bundle=session.bundle_path(token)
    override=bundle/'Override'
    override.mkdir(parents=True)
    try:
        previous=session.prepare_overrides()
        for suffix in ('.json','.npz'):
            src=(previous/artifact).with_suffix(suffix)
            if src.exists():
                shutil.copy2(src,override/src.name)
        f=override/artifact
        config=json.loads(f.read_text(encoding='utf-8')) if f.is_file() else {'input_hashes':source['input_hashes']}
        if config.get('input_hashes')!=source['input_hashes']:
            raise ValueError('The existing field correction belongs to another acquisition.')
        for name,value in updates.items():
            if name=='outlines':
                config.setdefault(name,{}).update(value)
            elif value is None:
                config.pop(name,None)
            else:
                config[name]=value
        f.write_text(json.dumps(config,indent=2,allow_nan=False),encoding='utf-8')
        write_placement_approvals(override, [session.effective(r) for r in rows], session.directory,
                                 additional_ids=(object_id,) if object_id is not None and reinstate and metric else ())
        if arrays is not None:
            np.savez_compressed(f.with_suffix('.npz'),add=arrays[0],remove=arrays[1])
        preview=bundle/'Preview'
        options=review_options(session.directory,masks,signal_root,override,preview)
        provenance=json.loads((session.directory/'measurement_provenance.json').read_text(encoding='utf-8'))
        channel=row.get('signal_channel','')
        calibrated=next(c for c in provenance['channels'] if c['signal_channel']==channel)
        folder=dict(discover_signal_channels(Path(signal_root))).get(channel)
        if folder is None:
            raise ValueError('The selected signal folder lacks the measured channel.')
        options.membrane_psf_fwhm_um=psf_for_channel(options,channel)
        mask=Path(masks)/Path(row['mask_file'].replace(chr(92),'/')).name
        result=process_channel(masks,folder,preview,options,channel,review_mask=mask,channel_calibration=calibrated)
        fresh=[]
        for name in result['files']:
            with Path(name).open(newline='',encoding='utf-8-sig') as stream:
                fresh.extend(csv.DictReader(stream))
        if {identity(r) for r in fresh}!={identity(r) for r in rows}:
            raise ValueError('The correction would lose an object or change its identity. Adjust the outline or alignment.')
        if updates.get('assess_suggestion') and not all(r['alignment_accepted'].lower()=='true' for r in fresh):
            shutil.rmtree(bundle)
            return False
        (bundle/'rows.json').write_text(json.dumps(fresh),encoding='utf-8')
        session.commit_field(artifact,token,edited_row=edited_row,metric=metric,include_edited=reinstate)
    except BaseException:
        shutil.rmtree(bundle,ignore_errors=True)
        raise
    return True
