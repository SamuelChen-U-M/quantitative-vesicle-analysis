"""DIC-labelled bead surfaces: fixed capture geometry and ring diagnostics.

Fluorescence is never used to resize an individual bead or select its brightest
measurement pixels. Ring observations can support one translation for a field;
the radial offset is a nuisance parameter, not a change to the capture band.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from skimage.measure import find_contours
from vesicle_regions import _resample_contour, _outward_normals


def is_bead(options):
    return getattr(options, "object_type", "guv") == "bead"


def add_arguments(parser):
    group = parser.add_argument_group("DIC bead surface geometry")
    group.add_argument("--bead-surface-inner-um", type=float, default=1.20)
    group.add_argument("--bead-surface-outer-um", type=float, default=1.40)
    group.add_argument("--bead-background-gap-um", type=float, default=.70)
    group.add_argument("--bead-background-width-um", type=float, default=2.50)
    group.add_argument("--bead-ring-search-um", type=float, default=2.5,
                       help="Bounded diagnostic/registration search; does not resize the surface band")


def validate_options(options):
    for key in ("bead_surface_inner_um", "bead_surface_outer_um", "bead_background_gap_um", "bead_background_width_um", "bead_ring_search_um"):
        value = getattr(options, key)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if options.bead_surface_inner_um < options.micron_per_pixel / 2 or options.bead_surface_outer_um < options.micron_per_pixel / 2:
        raise ValueError("Bead surface widths must span at least half a pixel")


def derive_bead_regions(instance, labels, geometry, valid, options, label_id):
    """A fixed asymmetric band around the reviewed DIC mask, in signal space.

    Background must lie beyond the outer surface plus guard of EVERY labelled
    object. This also applies when aggregate/halo processing is disabled.
    """
    instance = np.asarray(instance, bool)
    inside = np.maximum(ndi.distance_transform_edt(instance) - .5, 0)
    outside = np.maximum(ndi.distance_transform_edt(~instance) - .5, 0)
    pixel = geometry.micron_per_pixel
    inner = options.bead_surface_inner_um / pixel
    outer = options.bead_surface_outer_um / pixel
    guard = options.bead_background_gap_um / pixel
    others = (labels > 0) & (labels != label_id)
    other_clear = (ndi.distance_transform_edt(~others) - .5 > outer + guard) if others.any() else np.ones(instance.shape, bool)
    all_clear = (labels == 0) & (ndi.distance_transform_edt(labels == 0) - .5 > outer + guard)
    candidates = {
        "membrane": (instance & (inside <= inner)) | (~instance & (outside <= outer)),
        "lumen": instance & (inside > inner + geometry.lumen_gap_px),
        "outside": ~instance & (outside > outer + guard) & (outside <= outer + guard + geometry.outside_width_px),
    }
    result = {}
    for name, candidate in candidates.items():
        kept = candidate & valid & (all_clear if name == "outside" else other_clear)
        result[name] = kept
        result[name + "_valid_fraction"] = float(kept.sum() / candidate.sum()) if candidate.any() else float("nan")
    result.update(inside_distance=inside, outside_distance=outside,
                  background_protected=~all_clear)
    return result


def preview_bead_regions(instance, labels, geometry, valid, options, label_id):
    """The same bead bands on a padded crop, for a display-only preview.

    The extra guard margin includes neighbors outside the displayed annulus.
    Production measurements continue using the full-image implementation.
    """
    yy, xx = np.nonzero(instance)
    if not len(yy):
        raise ValueError('Cannot preview an absent bead.')
    margin = (options.bead_surface_outer_um + options.bead_background_gap_um) / geometry.micron_per_pixel
    pad = int(np.ceil(2 * margin + geometry.outside_width_px + 3))
    sl = np.s_[max(0, yy.min()-pad):min(instance.shape[0], yy.max()+pad+1),
               max(0, xx.min()-pad):min(instance.shape[1], xx.max()+pad+1)]
    cropped = derive_bead_regions(instance[sl], labels[sl], geometry, valid[sl], options, label_id)
    result = {}
    for name in ('membrane', 'lumen', 'outside'):
        result[name] = np.zeros(instance.shape, bool)
        result[name][sl] = cropped[name]
        result[name + '_valid_fraction'] = cropped[name + '_valid_fraction']
    return result


def _sigma(values):
    a = np.asarray(values); a = a[np.isfinite(a)]
    return float(1.4826 * np.median(abs(a - np.median(a)))) if a.size else 0.


def ring_observation(signal, labels, label_id, search_px):
    """Diagnostic perimeter profiles, with strong, distributed support required."""
    instance = labels == label_id
    empty = dict(accepted=False, coverage=0., shift_rc=[0., 0.], radial_offset_px=None,
                 residual_px=None, points=0, offsets_px=[], profile_median=[])
    if not instance.any() or instance[[0, -1]].any() or instance[:, [0, -1]].any():
        return empty
    contours = find_contours(instance.astype(float), .5)
    if not contours:
        return empty
    points = _resample_contour(max(contours, key=len), 2., 1000)
    points = ndi.gaussian_filter1d(points, 1., axis=0, mode="wrap")
    normals = _outward_normals(points)
    offsets = np.arange(-search_px, search_px + .125, .25)
    coords = points[:, :, None] + normals[:, :, None] * offsets
    yy, xx = coords[:, 0], coords[:, 1]
    bounded = ((yy >= 0) & (yy <= signal.shape[0]-1) & (xx >= 0) & (xx <= signal.shape[1]-1)).all(axis=1)
    other = (labels > 0) & (labels != label_id)
    clear = ndi.map_coordinates(other.astype(float), [yy, xx], order=0, mode="constant", cval=1).max(axis=1) == 0
    finite = ndi.map_coordinates(np.isfinite(signal).astype(float), [yy, xx], order=1, mode="constant", cval=0).min(axis=1) > .999
    usable = bounded & clear & finite
    profiles = ndi.map_coordinates(np.nan_to_num(signal), [yy, xx], order=1, mode="nearest")
    # Smooth only diagnostic copies, keeping reported measurements untouched.
    profiles = ndi.gaussian_filter1d(profiles, 2., axis=1, mode="nearest")
    weight = ndi.gaussian_filter1d(usable.astype(float), 1.5, mode="wrap")
    profiles = ndi.gaussian_filter1d(profiles * usable[:, None], 1.5, axis=0, mode="wrap") / np.maximum(weight[:, None], 1e-12)
    yy0, xx0 = np.where(instance)
    pad = int(np.ceil(search_px)) + 2
    roi = signal[max(0, yy0.min()-pad):yy0.max()+pad+1, max(0, xx0.min()-pad):xx0.max()+pad+1]
    noise = max(.5, _sigma(np.diff(roi, axis=1)) / np.sqrt(2))
    index = profiles.argmax(axis=1)
    maximum = profiles[np.arange(len(points)), index]
    baseline = np.maximum(np.median(profiles[:, :6], axis=1), np.median(profiles[:, -6:], axis=1))
    # Noise for the smoothed detection profile, with a conservative raw-noise
    # floor; using the unsmoothed noise would reject faint distributed rims.
    smooth_noise = max(.35*noise, _sigma(np.diff(profiles[:, -6:], axis=0))/np.sqrt(2), .5)
    strong = usable & (index >= 4) & (index < len(offsets)-4) & (maximum-baseline > 4*smooth_noise)
    empty.update(coverage=float(strong.sum()/len(points)), points=int(strong.sum()),
                 offsets_px=offsets.tolist(), profile_median=np.median(profiles[usable], axis=0).tolist() if usable.any() else [])
    if strong.sum() < 24 or strong.mean() < .30:
        return empty
    radial = offsets[index[strong]]
    design = np.column_stack((normals[strong], np.ones(strong.sum())))
    if np.linalg.cond(design) > 5:
        return empty
    fit = least_squares(lambda value: design @ value-radial, np.linalg.lstsq(design, radial, rcond=None)[0],
                        loss="soft_l1", f_scale=.75)
    inliers = abs(design @ fit.x-radial) <= 1.5
    if inliers.sum() < 24 or inliers.mean() < .65 or np.linalg.cond(design[inliers]) > 5:
        return empty
    fit2 = np.linalg.lstsq(design[inliers], radial[inliers], rcond=None)[0]
    residual = float(np.sqrt(np.mean((design[inliers] @ fit2-radial[inliers])**2)))
    accepted = residual <= 1.0 and np.linalg.norm(fit2[:2]) <= search_px and abs(fit2[2]) <= search_px*.7
    empty.update(accepted=bool(accepted), shift_rc=fit2[:2].tolist(), radial_offset_px=float(fit2[2]),
                 residual_px=residual, center_rc=np.mean(points, axis=0).tolist())
    return empty


def estimate_bead_translation(signal, labels, max_shift_px, search_px, assisted=False):
    """One field translation, agreed by independent bead-ring observations."""
    observations = []
    for label_id in np.unique(labels[labels > 0]):
        r = ring_observation(signal, labels, int(label_id), search_px)
        if r["accepted"]:
            observations.append((int(label_id), r))
    result = dict(accepted=False, status="alignment_unverified", dy_px=0., dx_px=0.,
                  votes=len(observations), inliers=0, residual_px=None,
                  method="dic_mask_ring_consensus", landmark_ids=[])
    if len(observations) < 2:
        return result
    shifts = np.array([r["shift_rc"] for _, r in observations])
    groups = [np.linalg.norm(shifts-v, axis=1) <= 1.25 for v in shifts]
    good = max(groups, key=np.count_nonzero)
    shift = np.median(shifts[good], axis=0)
    residual = float(np.sqrt(np.mean(np.sum((shifts[good]-shift)**2, axis=1))))
    centers = np.array([r["center_rc"] for _, r in observations])[good]
    accepted = good.sum() >= 2 and good.mean() >= .6 and residual <= .85 and np.max(np.ptp(centers, axis=0)/np.array(signal.shape)) >= .15 and np.linalg.norm(shift) <= max_shift_px
    span = float(np.max(np.ptp(centers,axis=0)/np.array(signal.shape)))
    suggested = (not accepted and assisted and good.sum() >= 3 and good.mean() > .5
                 and residual <= .85 and span >= .15 and np.linalg.norm(shift) <= max_shift_px)
    status = "auto_suggested" if suggested else "auto_accepted" if accepted else "alignment_unverified"
    result.update(accepted=bool(accepted or suggested), status=status, spatial_span=span,
                  dy_px=float(shift[0]), dx_px=float(shift[1]), inliers=int(good.sum()), residual_px=residual,
                  landmark_ids=[i for use, (i, _) in zip(good, observations) if use],
                  radial_offsets_px=[r["radial_offset_px"] for use, (_, r) in zip(good, observations) if use])
    return result


SURFACE_METRICS = {
    "surface_mean_intensity": "membrane_mean_intensity",
    "surface_median_intensity": "membrane_median_intensity",
    "surface_background_corrected_mean": "membrane_background_corrected_mean",
    "surface_integrated_intensity": "membrane_integrated_intensity",
    "surface_integrated_corrected": "membrane_integrated_corrected",
    "surface_to_outside_ratio": "membrane_to_outside_ratio_band",
    "surface_integral_per_length": "membrane_integrated_corrected",
}


def add_surface_metrics(row, correction, label_id, options):
    """Clear bead terminology, with compatible membrane aliases retained."""
    from vesicle_metrics import metric_qc_flags
    rec = correction.scene.records[label_id]
    flags = set(filter(None, row['qc_flags'].split(';')))
    if row['solidity'] < .90 or row['aspect_ratio'] > 1.6:
        flags.add('bead_merged_or_irregular')
    row['qc_flags'] = ';'.join(sorted(flags)); row['qc_pass'] = not flags
    row.update(surface_inner_width_um=options.bead_surface_inner_um,
               surface_outer_width_um=options.bead_surface_outer_um,
               surface_background_gap_um=options.bead_background_gap_um,
               surface_area_px=row['membrane_area_px'], surface_area_um2=row['membrane_area_um2'],
               core_area_px=int(rec['regions']['lumen'].sum()),
               core_background_corrected_mean=row['core_mean_intensity']-row['local_background_intensity'],
               surface_capture_status='outside_band' if rec['surface_capture_failed'] else
                    ('supported_ring' if rec['ring']['accepted'] else 'weak_or_incomplete_ring'),
               surface_ring_coverage=rec['ring']['coverage'],
               surface_ring_offset_um=(rec['ring']['radial_offset_px']*options.micron_per_pixel
                                      if rec['ring']['radial_offset_px'] is not None else float('nan')))
    for metric, alias in SURFACE_METRICS.items():
        value = row[alias]
        if metric == 'surface_integral_per_length':
            value = value*options.micron_per_pixel**2 / row['perimeter_um'] if row['perimeter_um'] > 0 else float('nan')
        # A documented failure to capture the rim is not a valid surface value.
        row[metric] = float('nan') if rec['surface_capture_failed'] else value
        reasons = metric_qc_flags({**row, 'membrane_method':'band'}, metric)
        row[metric+'_qc_flags'] = ';'.join(reasons)
        row[metric+'_qc_eligible'] = not reasons and np.isfinite(row[metric])
