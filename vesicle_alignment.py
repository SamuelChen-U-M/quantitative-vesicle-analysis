"""Conservative, channel-wide registration. Coordinates are (row, column).

Transforms map structural coordinates to native signal coordinates. Never
optimize an individual membrane's fluorescence; never interpolate signal data.
"""
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import match_template


def transform_points(points, matrix):
    p = np.asarray(points, float)
    return p @ np.asarray(matrix)[:2, :2].T + np.asarray(matrix)[:2, 2]


def warp_geometry(labels, matrix):
    inv = np.linalg.inv(matrix)
    aligned = ndi.affine_transform(labels, inv[:2, :2], offset=inv[:2, 2],
                                   order=0, mode='constant', cval=0, prefilter=False)
    valid = ndi.affine_transform(np.ones(labels.shape, np.uint8), inv[:2, :2],
                                offset=inv[:2, 2], order=0, mode='constant', cval=0) > 0
    return aligned, valid


def validate_matrix(matrix):
    a = np.asarray(matrix, float)
    if a.shape != (3, 3) or not np.isfinite(a).all() or not np.allclose(a[2], [0, 0, 1]):
        raise ValueError('Calibration must be a finite 3x3 affine matrix in row/column coordinates.')
    scales = np.linalg.svd(a[:2, :2], compute_uv=False)
    if np.linalg.det(a[:2, :2]) <= 0 or np.min(scales) < .8 or np.max(scales) > 1.2:
        raise ValueError('Calibration reverses axes or changes scale by more than 20%. Check pixel sizes/orientation.')
    return a


def fit_calibration(source, target, kind='translation'):
    """Matched bead centers; return model and leave-one-out error, not training error."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    minimum = 4 if kind == 'translation' else 6
    if kind not in ('translation', 'affine') or source.ndim != 2 or source.shape != target.shape or source.shape[1] != 2 or len(source) < minimum:
        raise ValueError(f'Provide at least {minimum} matched row/column landmark pairs.')
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError('Landmarks must be finite.')
    def fit(s, t):
        m = np.eye(3)
        if kind == 'translation':
            m[:2, 2] = np.median(t - s, axis=0)
        else:
            design = np.column_stack((s, np.ones(len(s))))
            if np.linalg.matrix_rank(design) != 3:
                raise ValueError('Affine landmarks must span two dimensions.')
            m[:2] = np.linalg.lstsq(design, t, rcond=None)[0].T
        return validate_matrix(m)
    residuals = []
    for i in range(len(source)):
        keep = np.arange(len(source)) != i
        residuals.append(np.linalg.norm(transform_points(source[i:i+1], fit(source[keep], target[keep]))[0] - target[i]))
    return dict(matrix_rc=fit(source, target).tolist(), kind=kind,
                landmark_count=len(source), validation_rms_px=float(np.sqrt(np.mean(np.square(residuals)))),
                validation_max_px=float(max(residuals)))


def load_calibration(path, channel, shape, micron_per_pixel):
    if not path:
        return np.eye(3), None
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('schema_version') != 1 or data.get('direction') != 'structural_to_signal_rc':
        raise ValueError('Unsupported calibration schema or direction.')
    if list(shape) != data.get('image_shape') or not np.isclose(micron_per_pixel, data.get('micron_per_pixel', -1), rtol=.001):
        raise ValueError('Calibration image shape or pixel size does not match this acquisition.')
    record = data.get('channels', {}).get(channel, data.get('channels', {}).get('default'))
    if not isinstance(record, dict):
        raise ValueError(f'Calibration has no entry for channel {channel!r}.')
    if not np.isfinite(record.get('validation_rms_px', np.nan)) or record['validation_rms_px'] > 1:
        raise ValueError('Calibration requires a finite validation RMS of at most 1 pixel.')
    return validate_matrix(record['matrix_rc']), record


def edge_image(image):
    a = np.asarray(image, float)
    a = np.where(np.isfinite(a), a, np.nanmedian(a))
    a = ndi.gaussian_filter(a, .9)
    e = np.hypot(ndi.sobel(a, axis=0), ndi.sobel(a, axis=1))
    return np.minimum(e, np.percentile(e, 99.5))


def estimate_translation(reference, signal, labels, max_shift_px=12):
    """Consensus of independent structural patches. Weak/ambiguous votes abstain."""
    ref, sig = edge_image(reference), edge_image(signal)
    radius = max(1, int(np.ceil(max_shift_px)))
    boxes = ndi.find_objects(labels.astype(int))
    candidates = [(i+1, b) for i, b in enumerate(boxes) if b is not None]
    # Deterministic sample, distributed over the object list; all IDs retained.
    indices = np.linspace(0, len(candidates)-1, min(48, len(candidates))).round().astype(int) if candidates else []
    votes, centers, scores = [], [], []
    for index in indices:
        label_id, box = candidates[index]
        y0, y1 = box[0].start-2, box[0].stop+2
        x0, x1 = box[1].start-2, box[1].stop+2
        if min(y0, x0) < radius or y1+radius > ref.shape[0] or x1+radius > ref.shape[1]:
            continue
        if min(y1-y0, x1-x0) < 8 or max(y1-y0, x1-x0) > 160:
            continue
        lab = labels[y0:y1, x0:x1]
        if np.count_nonzero((lab != 0) & (lab != label_id)) > .15*lab.size:
            continue
        template = ref[y0:y1, x0:x1]
        if np.std(template) <= 1e-9:
            continue
        corr = match_template(sig[y0-radius:y1+radius, x0-radius:x1+radius], template)
        peak = np.unravel_index(np.argmax(corr), corr.shape)
        score = float(corr[peak])
        if score < .35 or min(peak) == 0 or any(p == s-1 for p, s in zip(peak, corr.shape)):
            continue
        remainder = corr.copy()
        remainder[max(0,peak[0]-2):peak[0]+3, max(0,peak[1]-2):peak[1]+3] = -1
        if score - remainder.max() < .025:
            continue
        sub = np.array(peak, float)
        for axis in (0, 1):
            lo, hi = list(peak), list(peak)
            lo[axis] -= 1; hi[axis] += 1
            v0, v1, v2 = corr[tuple(lo)], score, corr[tuple(hi)]
            denom = v0-2*v1+v2
            if denom < -1e-9:
                sub[axis] += np.clip(.5*(v0-v2)/denom, -.5, .5)
        votes.append(sub-radius); centers.append([(y0+y1)/2, (x0+x1)/2]); scores.append(score)
    result = dict(accepted=False, status='alignment_unverified', dy_px=0., dx_px=0.,
                  votes=len(votes), inliers=0, residual_px=None, median_score=None)
    if len(votes) < 3:
        return result
    v = np.array(votes)
    # Largest tight consensus rather than an average attracted to mismatches.
    groups = [np.linalg.norm(v - candidate, axis=1) <= 1.0 for candidate in v]
    inliers = max(groups, key=np.count_nonzero)
    shift = np.median(v[inliers], axis=0)
    residual = float(np.sqrt(np.mean(np.sum((v[inliers]-shift)**2, axis=1))))
    spread = np.ptp(np.array(centers)[inliers], axis=0)
    accepted = (inliers.sum() >= 3 and inliers.mean() >= .6 and residual <= .75
                and np.max(spread/np.array(ref.shape)) >= .15
                and np.max(np.abs(shift)) <= max_shift_px)
    result.update(accepted=bool(accepted), status='auto_accepted' if accepted else 'alignment_unverified',
                  dy_px=float(shift[0]), dx_px=float(shift[1]), inliers=int(inliers.sum()),
                  residual_px=residual, median_score=float(np.median(np.array(scores)[inliers])))
    return result


def align(reference, signal, labels, options, channel='', override=None):
    mode = getattr(options, 'alignment_mode', 'off')
    base, calibration = load_calibration(getattr(options, 'alignment_calibration', None), channel, labels.shape, options.micron_per_pixel)
    status = dict(accepted=True, status='alignment_off', dy_px=0., dx_px=0.,
                  votes=0, inliers=0, residual_px=None, calibration=calibration)
    matrix = base.copy() if mode != 'off' else np.eye(3)
    if mode == 'calibrated' and calibration is None:
        raise ValueError('Calibrated alignment requires a calibration file.')
    if override and 'shift_rc' in override:
        # Manual shift is residual to the recorded calibration, not a second total shift.
        shift = np.asarray(override['shift_rc'], float)
        if shift.shape != (2,) or not np.isfinite(shift).all():
            raise ValueError('Manual alignment must contain finite dy, dx.')
        matrix = base.copy()
        matrix[:2, 2] += shift
        status.update(status='manual_reviewed', dy_px=float(shift[0]), dx_px=float(shift[1]))
    elif mode == 'auto':
        if reference is None:
            status.update(accepted=False, status='alignment_reference_missing')
        else:
            inv = np.linalg.inv(base)
            ref = ndi.affine_transform(reference.astype(float), inv[:2, :2], offset=inv[:2, 2], order=1, mode='constant', cval=float(np.nanmedian(reference)))
            lab, _ = warp_geometry(labels, base)
            if getattr(options, 'object_type', 'guv') == 'bead':
                from vesicle_beads import estimate_bead_translation
                status.update(estimate_bead_translation(signal, lab,
                    getattr(options, 'alignment_max_shift_um', 2.0)/options.micron_per_pixel,
                    options.bead_ring_search_um/options.micron_per_pixel,
                    assisted=getattr(options,'assisted_bead_alignment',False) or bool((override or {}).get('assess_suggestion'))))
            else:
                status.update(estimate_translation(ref, signal, lab, getattr(options, 'alignment_max_shift_um', 2.0)/options.micron_per_pixel))
            if status['accepted']:
                matrix[:2, 2] += [status['dy_px'], status['dx_px']]
    elif mode == 'calibrated':
        status['status'] = 'calibrated_only'
    status['matrix_rc'] = matrix.tolist()
    return matrix, status
