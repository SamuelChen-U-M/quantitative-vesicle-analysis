"""Save input-bound object edits without running fluorescence measurement.

Draft overlays show only editable outlines and manual background strokes.
Measured regions/values remain explicitly pending until recheck or publication.
"""
import copy
import json
from pathlib import Path
import shutil
import uuid

import numpy as np

from vesicle_outline import apply_outlines, rasterize


def override_file(session, artifact):
    """Resolve just this field; do not copy overrides for all previous edits."""
    pending = session.data['pending'].get(artifact, {})
    if pending.get('bundle'):
        return session.bundle_path(pending['bundle']) / 'Override' / artifact
    local = session.overrides / artifact
    if local.is_file():
        return local
    settings = json.loads((session.directory / 'measurement_provenance.json').read_text())['settings']
    old = settings.get('correction_overrides')
    if old:
        sibling = session.directory / str(old).replace('\\', '/').split('/')[-1] / artifact
        if sibling.is_file():
            return sibling
        path = Path(old) / artifact
        if path.is_file():
            return path
    return local


def stage_object(session, rows, updates, *, labels, measured, matrix, object_id, metric,
                 arrays=None, reinstate=True):
    """Validate the outline and atomically point the draft to a new small bundle.

    No image files are read, no scientific calculations run, and no CSVs or
    full measurement-region arrays are written. A failed save retains the prior draft.
    """
    if set(updates) - {'outlines'}:
        raise ValueError('Quick Save supports object outlines and background strokes only.')
    edited = next((r for r in rows if int(float(r['vesicle_id'])) == object_id), None)
    if edited is None or not metric:
        raise ValueError('Select a measured object and metric before saving.')
    artifact = edited['correction_artifact']
    if Path(artifact).name != artifact or not artifact.endswith('.json'):
        raise ValueError('This object has no saved correction geometry.')
    if set(updates.get('outlines', {})) - {str(object_id)}:
        raise ValueError('Quick Save can change only the selected object outline.')
    new_labels, new_measured = labels.copy(), measured.copy()
    apply_outlines(new_labels, new_measured, {}, updates.get('outlines', {}), matrix)
    if updates.get('outlines'):
        settings = json.loads((session.directory / 'measurement_provenance.json').read_text())['settings']
        native = rasterize(updates['outlines'][str(object_id)], labels.shape)
        diameter = settings.get('min_diameter_um')
        if diameter and diameter > 0:
            minimum = np.pi * (diameter / (2 * settings['micron_per_pixel'])) ** 2
            if native.sum() < minimum:
                raise ValueError('This outline is smaller than the measurement size filter. Adjust it or exclude the object.')
    if arrays is not None:
        arrays = tuple(np.asarray(a) for a in arrays)
        if len(arrays) != 2 or any(a.shape != labels.shape or a.dtype != np.bool_ for a in arrays):
            raise ValueError('Background strokes must be two boolean masks matching this image.')
        if np.any(arrays[0] & arrays[1]):
            raise ValueError('A pixel cannot be both added and removed from background exclusions.')
    source = json.loads((session.directory / 'Corrections' / artifact).read_text())
    previous = override_file(session, artifact)
    config = json.loads(previous.read_text()) if previous.is_file() else {'input_hashes': source['input_hashes']}
    if config.get('input_hashes') != source['input_hashes']:
        raise ValueError('The existing correction belongs to another acquisition.')
    config = copy.deepcopy(config)
    config.setdefault('outlines', {}).update(updates.get('outlines', {}))
    token = uuid.uuid4().hex[:12]
    bundle = session.bundle_path(token)
    target = bundle / 'Override' / artifact
    try:
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps(config, indent=2, allow_nan=False), encoding='utf-8')
        if arrays is not None:
            np.savez_compressed(target.with_suffix('.npz'), add=arrays[0], remove=arrays[1])
        elif previous.with_suffix('.npz').is_file():
            shutil.copy2(previous.with_suffix('.npz'), target.with_suffix('.npz'))
        session.commit_field(artifact, token, edited_row=edited, metric=metric,
                             include_edited=reinstate, deferred=True)
    except BaseException:
        shutil.rmtree(bundle, ignore_errors=True)
        raise
    return new_labels, new_measured


def restore_overlay(session, artifact, geometry):
    """Overlay saved draft geometry onto the last measured field, without remeasurement."""
    if not session.data['pending'].get(artifact, {}).get('deferred'):
        return
    path = override_file(session, artifact)
    config = json.loads(path.read_text())
    if config.get('input_hashes') != geometry.correction_data['input_hashes']:
        raise ValueError('Saved draft does not match this acquisition.')
    # Copies avoid changing arrays holding the last measured geometry.
    labels, measured = geometry.labels.copy(), geometry.measured.copy()
    apply_outlines(labels, measured, {}, config.get('outlines', {}), geometry.correction_data['alignment']['matrix_rc'])
    geometry.labels, geometry.measured = labels, measured
    if path.with_suffix('.npz').is_file():
        with np.load(path.with_suffix('.npz'), allow_pickle=False) as masks:
            for name in ('add', 'remove'):
                arr = masks[name]
                if arr.dtype != np.bool_ or arr.shape != labels.shape:
                    raise ValueError('Invalid saved background strokes.')
                geometry.correction_arrays['manual_' + name] = arr.copy()
