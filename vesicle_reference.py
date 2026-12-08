"""Place measurement contours from a structural image, independently of cargo.

Membrane references use the local fluorescence ridge; lumen references use the
steepest outward intensity fall. The segmentation supplies identity and a bounded
search neighborhood, not the final measurement perimeter. These contours remain
in structural coordinates; v6.1 maps them into each signal channel using its
recorded alignment transform. No PSF calibration is needed for this placement.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, map_coordinates, label
from scipy.spatial import cKDTree
from skimage.draw import polygon
from skimage.measure import find_contours

from vesicle_regions import _resample_contour, _outward_normals, CONNECTIVITY_8

LUMEN_REFERENCE_WARNING = (
    "Lumen-reference placement has been validated on synthetic images only. "
    "It has not yet been validated on real lumen-labeled segmentation images. "
    "The detected lumen edge is used as the membrane-band center. "
    "Review the saved reference overlays before using these measurements."
)

REFERENCE_QC_FLAGS = {
    "weak_or_incomplete_reference": "reference_weak_or_incomplete_reference",
    "large_reference_gap": "reference_large_reference_gap",
    "invalid_refined_geometry": "reference_invalid_refined_geometry",
    "overlapping_refined_contours": "reference_overlapping_refined_contours",
    "touches_image_edge": "reference_touches_image_edge",
    "insufficient_geometry": "reference_insufficient_geometry",
}


def locate_reference_contour(reference, instance, labels, micron_per_pixel,
                             kind="membrane", search_um=1.2,
                             min_valid_fraction=0.6):
    """Return a refined polygon and diagnostic offsets (outward is positive).

    Small missing arcs are interpolated. Large missing arcs, endpoint peaks,
    weak contrast and ambiguous ridges are rejected. Failure returns the input
    mask with an explicit status, for flagged diagnostic measurements only.
    """
    if kind not in ("membrane", "lumen"):
        raise ValueError("Reference kind must be membrane or lumen")
    if not np.isfinite(micron_per_pixel) or micron_per_pixel <= 0:
        raise ValueError("Reference pixel size must be finite and positive")
    if not np.isfinite(search_um) or search_um < micron_per_pixel:
        raise ValueError("Reference search half-width must span at least one pixel")
    if not np.isfinite(min_valid_fraction) or not 0 < min_valid_fraction <= 1:
        raise ValueError("Reference valid fraction must be in (0, 1]")
    image, instance, labels = np.asarray(reference, float), np.asarray(instance, bool), np.asarray(labels)
    if image.ndim != 2 or image.shape != instance.shape or image.shape != labels.shape:
        raise ValueError("Reference, mask and labels must be same-shaped 2-D images")
    result = dict(instance=instance, contour=None, status="insufficient_geometry",
                  valid_fraction=0.0, n_points=0, shift_median_um=float("nan"),
                  shift_min_um=float("nan"), shift_max_um=float("nan"))
    if instance.sum() < 20 or label(instance, CONNECTIVITY_8)[1] != 1:
        return result
    if instance[0].any() or instance[-1].any() or instance[:, 0].any() or instance[:, -1].any():
        result["status"] = "touches_image_edge"
        return result
    contour = max(find_contours(instance.astype(float), .5), key=len)
    points = _resample_contour(contour, 1.0, 2048)
    normals = _outward_normals(points)
    extent = search_um / micron_per_pixel
    offsets = np.linspace(-extent, extent, int(np.ceil(2 * extent / .25)) + 1)
    rows = points[:, 0, None] + normals[:, 0, None] * offsets
    cols = points[:, 1, None] + normals[:, 1, None] * offsets
    bounded = ((rows >= 0) & (rows <= image.shape[0] - 1)
               & (cols >= 0) & (cols <= image.shape[1] - 1)).all(axis=1)
    own_id = int(np.max(labels[instance]))
    lookup = labels[np.clip(np.rint(rows).astype(int), 0, image.shape[0] - 1),
                    np.clip(np.rint(cols).astype(int), 0, image.shape[1] - 1)]
    clear = ~((lookup != 0) & (lookup != own_id)).any(axis=1)
    finite = map_coordinates(np.isfinite(image).astype(float), [rows, cols], order=1, mode="nearest")
    profiles = map_coordinates(np.nan_to_num(image, nan=0.0), [rows, cols], order=1, mode="nearest")
    profiles = gaussian_filter1d(profiles, .5 / (offsets[1] - offsets[0]), axis=1, mode="nearest")
    # Estimate reference noise on a cropped image, without involving any cargo.
    ys, xs = np.where(instance)
    pad = int(np.ceil(extent)) + 2
    roi = image[max(0, ys.min()-pad):ys.max()+pad+1, max(0, xs.min()-pad):xs.max()+pad+1]
    differences = np.concatenate((np.diff(roi, axis=0).ravel(), np.diff(roi, axis=1).ravel()))
    differences = differences[np.isfinite(differences)]
    noise = np.median(np.abs(differences - np.median(differences))) / (.67448975 * np.sqrt(2)) if differences.size else 0.0
    finite_values = roi[np.isfinite(roi)]
    epsilon = max(1e-8, np.max(np.abs(finite_values)) * 1e-8) if finite_values.size else 1e-8
    valid = bounded & clear & (finite > .999).all(axis=1)
    # Pool neighboring structural profiles along the perimeter. Individual
    # NBD profiles can be much noisier than the vesicle's overall ridge.
    weights = gaussian_filter1d(valid.astype(float), 3.0, mode="wrap")
    profiles = (gaussian_filter1d(profiles * valid[:, None], 3.0, axis=0, mode="wrap")
                / np.maximum(weights[:, None], 1e-12))
    # Conservative effective sample count for overlapping bilinear samples.
    pooled_noise = noise / np.sqrt(6.0)
    target = profiles if kind == "membrane" else -np.gradient(profiles, offsets, axis=1)
    peak_indices = np.argmax(target, axis=1)
    shifts = np.full(len(points), np.nan)
    end_width = max(2, int(round(.5 / (offsets[1] - offsets[0]))))
    for i in np.flatnonzero(valid):
        j = peak_indices[i]
        if j <= end_width or j >= len(offsets) - 1 - end_width:
            continue
        left, right = np.median(profiles[i, :end_width]), np.median(profiles[i, -end_width:])
        contrast = profiles[i, j] - right if kind == "membrane" else left - right
        if contrast <= max(3 * pooled_noise, epsilon):
            continue
        if kind == "membrane":
            # Do not choose between equally strong, spatially distinct rings.
            local = np.flatnonzero((target[i, 1:-1] > target[i, :-2])
                                   & (target[i, 1:-1] >= target[i, 2:])) + 1
            competing = local[(np.abs(offsets[local] - offsets[j]) > 1.5)
                              & ((target[i, local] - max(left, right)) > .8 * contrast)]
            separated = False
            for other in competing:
                valley = np.min(target[i, min(j, other):max(j, other)+1])
                if min(target[i, j], target[i, other]) - valley > max(3*pooled_noise, .2*contrast):
                    separated = True
            if separated:
                continue
        a, b, c = target[i, j-1:j+2]
        denominator = a - 2*b + c
        subpixel = np.clip(.5 * (a-c) / denominator, -.5, .5) if denominator < 0 else 0.0
        shifts[i] = offsets[j] + subpixel * (offsets[1] - offsets[0])
    good = np.isfinite(shifts)
    result.update(n_points=len(points), valid_fraction=float(good.mean()))
    if good.mean() < min_valid_fraction or good.sum() < 8:
        result["status"] = "weak_or_incomplete_reference"
        return result
    # Never bridge an unsupported arc longer than a quarter of the perimeter.
    missing = np.tile(~good, 2)
    longest = current = 0
    for value in missing:
        current = current + 1 if value else 0
        longest = max(longest, current)
    if longest > .25 * len(points):
        result["status"] = "large_reference_gap"
        return result
    x = np.arange(len(points))
    support = x[good]
    shifts = np.interp(x, np.concatenate((support-len(points), support, support+len(points))),
                       np.tile(shifts[good], 3))
    # Suppress single-pixel jaggedness along the structural ridge.
    shifts = gaussian_filter1d(median_filter(shifts, size=5, mode="wrap"), 1.0, mode="wrap")
    refined = gaussian_filter1d(points + normals * shifts[:, None], 1.0, axis=0, mode="wrap")
    output = np.zeros(instance.shape, bool)
    rr, cc = polygon(refined[:, 0], refined[:, 1], shape=instance.shape)
    output[rr, cc] = True
    if (output.sum() < .25 * instance.sum() or output.sum() > 4 * instance.sum()
            or label(output, CONNECTIVITY_8)[1] != 1
            or np.any(output & (labels > 0) & (labels != own_id))):
        result["status"] = "invalid_refined_geometry"
        return result
    measured_shifts = np.sum((refined - points) * normals, axis=1) * micron_per_pixel
    result.update(instance=output, contour=refined, status="ok",
                  shift_median_um=float(np.median(measured_shifts)),
                  shift_min_um=float(np.min(measured_shifts)),
                  shift_max_um=float(np.max(measured_shifts)))
    return result


def contour_distance(contour, shape, instance, padding=20):
    """Signed pixel-center distance to the subpixel polyline (inside negative).

    Nearby line segments are searched rather than rounding the contour into a
    mask edge. This keeps the capture band centered at its detected position.
    """
    points = np.asarray(contour, float)
    starts = points
    vectors = np.roll(points, -1, axis=0) - starts
    # Dense contour vertices make nearby segment lookup reliable on curved arcs.
    lengths = np.linalg.norm(vectors, axis=1)
    dense = []
    for point, vector, length in zip(starts, vectors, lengths):
        t = np.linspace(0, 1, max(1, int(np.ceil(length / .5))), endpoint=False)
        dense.extend(point + t[:, None] * vector)
    starts = np.asarray(dense)
    ends = np.roll(starts, -1, axis=0)
    tree = cKDTree((starts + ends) / 2)
    low = np.maximum(0, np.floor(points.min(axis=0) - padding).astype(int))
    high = np.minimum(shape, np.ceil(points.max(axis=0) + padding + 1).astype(int))
    crop_shape = tuple(high - low)
    coordinates = np.indices(crop_shape).reshape(2, -1).T + low
    distance = np.empty(len(coordinates))
    for first in range(0, len(coordinates), 32768):
        query = coordinates[first:first+32768]
        _, indices = tree.query(query, k=min(8, len(starts)))
        a, v = starts[indices], ends[indices] - starts[indices]
        relative = query[:, None, :] - a
        t = np.clip(np.sum(relative * v, axis=2) / np.maximum(np.sum(v*v, axis=2), 1e-12), 0, 1)
        residual = relative - t[:, :, None] * v
        distance[first:first+len(query)] = np.sqrt(np.min(np.sum(residual*residual, axis=2), axis=1))
    output = np.full(shape, np.inf)
    output[low[0]:high[0], low[1]:high[1]] = distance.reshape(crop_shape)
    return np.where(instance, -output, output)
