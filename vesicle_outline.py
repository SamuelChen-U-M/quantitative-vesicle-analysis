"""Review-space outline geometry. Points use image (row, column) coordinates."""
import numpy as np
from skimage.measure import find_contours
from skimage.draw import polygon
from scipy.ndimage import label


def extract_outline(mask):
    loops = find_contours(np.pad(mask.astype(float), 1), 0.5)
    if len(loops) != 1:
        raise ValueError("This outline has holes or multiple pieces. Use Step 3 to repair the mask.")
    return loops[0][:-1] - 1


def arc(points):
    steps = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    return np.r_[0., np.cumsum(steps[:-1])], steps


def nearest_edge(points, cursor):
    starts, steps = arc(points)
    edges = np.roll(points, -1, axis=0) - points
    t = np.clip(np.sum((cursor-points)*edges, axis=1)/np.maximum(steps**2, 1e-12), 0., 1.)
    distances = np.linalg.norm(points + t[:,None]*edges - cursor, axis=1)
    i = np.argmin(distances)
    return distances[i], (starts[i] + t[i]*steps[i]) / steps.sum()


def bend_weights(points, center, reach):
    starts, steps = arc(points)
    distance = np.abs(starts/steps.sum() - center)
    distance = np.minimum(distance, 1-distance)
    return .5 * (1 + np.cos(np.pi * np.minimum(1, distance/reach)))


def rasterize(points, shape):
    points = np.asarray(points, float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("Invalid reviewed contour.")
    if np.any(points < -.501) or np.any(points > np.asarray(shape)-.499):
        raise ValueError("Part of the edited outline falls outside the image.")
    # Test non-adjacent segments before filling a potentially folded contour.
    ends = np.roll(points,-1,axis=0)
    for i,(a,b) in enumerate(zip(points,ends)):
        start,stop = i+2, len(points)-(i==0)
        c,d = points[start:stop],ends[start:stop]
        if len(c):
            def side(vec, other):
                return vec[...,0]*other[...,1]-vec[...,1]*other[...,0]
            if np.any((side(b-a,c-a)*side(b-a,d-a)<0) & (side(d-c,a-c)*side(d-c,b-c)<0)):
                raise ValueError("The edited outline crosses itself. Undo the last drag.")
    mask = np.zeros(shape,bool)
    mask[polygon(points[:,0], points[:,1], shape)] = True
    if mask.sum()<3 or label(mask)[1]!=1:
        raise ValueError("The edited outline must enclose one connected object.")
    return mask


def apply_outlines(labels, measured, placements, edits, matrix):
    """Replace a batch of structural-frame outlines in both registered label maps.

    Old footprints of *all* edited objects will be replaced; only final footprints
    may conflict. Keep the caller's maps and placements intact if any edit fails.
    """
    from vesicle_alignment import transform_points
    if not edits:
        return
    by_id = {int(key): native for key, native in edits.items()}
    if len(by_id) != len(edits):
        raise ValueError("Duplicate object ID in saved outlines.")
    ids = sorted(by_id)
    for ident in ids:
        if ident <= 0 or not np.any(labels == ident):
            raise ValueError(f"Unknown edited object {ident}.")

    final_labels, final_measured = labels.copy(), measured.copy()
    for array in (final_labels, final_measured):
        array[np.isin(array, ids)] = 0
    updates = {}
    for ident in ids:
        points = transform_points(by_id[ident], matrix)
        mask = rasterize(points, labels.shape)
        structural, measurement = final_labels[mask], final_measured[mask]
        if np.any(structural > 0) or np.any(measurement > 0):
            other = int(min(np.min(a[a > 0]) for a in (structural, measurement) if np.any(a > 0)))
            count = np.count_nonzero((structural == other) | (measurement == other))
            raise ValueError(f"Object {ident} overlaps object {other} by {count} "
                             f"pixel{'s' if count != 1 else ''}. Check their outlines.")
        final_labels[mask] = final_measured[mask] = ident
        if ident in placements:
            updates[ident] = {**placements[ident], 'contour':points, 'status':'ok', 'n_points':len(points)}
    labels[...] = final_labels
    measured[...] = final_measured
    placements.update(updates)
