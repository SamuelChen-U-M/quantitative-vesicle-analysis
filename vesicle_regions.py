"""GUV compartment geometry, radial membrane profiles and morphology (v5).

v5 change log
-------------
* Every compartment width is specified in microns and converted with the pixel
  calibration, so the same physical band is sampled at any magnification
  (fixes A4).
* The lumen is separated from the contour by ``membrane_half_width + lumen_gap``.
  In v3 the outer annulus got a 2 px guard band but the lumen got none, so
  point-spread-function bleed from the membrane inflated the lumen and deflated
  every enrichment ratio (fixes A4).
* ``membrane_radial_profile`` retains the legacy peak/positive-excess profile.
  These include soluble fluorescence and noise rectification; they are not
  isolated membrane binding. v5.9's separately named calibrated estimator is
  implemented in ``vesicle_membrane_fit``.
* Morphology is computed on the largest connected component with 8-connectivity
  and a single backend. v3 used 4-connectivity (splitting diagonally connected
  masks) and ran ``regionprops`` on the union of all fragments, silently
  reporting the shape of something that does not exist (fixes B2, B3, B4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.ndimage import distance_transform_edt, label as connected_components, map_coordinates

from vesicle_stats import safe_ratio

# 8-connectivity. Cellpose masks routinely contain diagonal pixel links; the
# scipy default (4-connectivity) reports those objects as fragmented.
CONNECTIVITY_8 = np.ones((3, 3), dtype=int)


@dataclass(frozen=True)
class CompartmentGeometry:
    """Compartment widths in both physical and pixel units."""

    membrane_half_width_um: float
    lumen_gap_um: float
    outside_gap_um: float
    outside_width_um: float
    micron_per_pixel: float
    neighbour_margin_um: float = 0.70

    @property
    def membrane_half_width_px(self) -> float:
        return self.membrane_half_width_um / self.micron_per_pixel

    @property
    def lumen_gap_px(self) -> float:
        return self.lumen_gap_um / self.micron_per_pixel

    @property
    def outside_gap_px(self) -> float:
        return self.outside_gap_um / self.micron_per_pixel

    @property
    def outside_width_px(self) -> float:
        return self.outside_width_um / self.micron_per_pixel

    @property
    def neighbour_margin_px(self) -> float:
        return self.neighbour_margin_um / self.micron_per_pixel

    @property
    def outside_stop_px(self) -> float:
        return self.membrane_half_width_px + self.outside_gap_px + self.outside_width_px

    def validate(self) -> None:
        if not all(np.isfinite(v) for v in vars(self).values()):
            raise ValueError("All geometry settings must be finite")
        if self.micron_per_pixel <= 0:
            raise ValueError("micron_per_pixel must be greater than zero")
        if self.membrane_half_width_um <= 0:
            raise ValueError("membrane half-width must be greater than zero")
        if self.lumen_gap_um < 0 or self.outside_gap_um < 0:
            raise ValueError("lumen and outside gaps must be zero or greater")
        if self.outside_width_um <= 0:
            raise ValueError("outside annulus width must be greater than zero")
        if self.neighbour_margin_um < 0:
            raise ValueError("neighbour margin must be zero or greater")
        if self.membrane_half_width_px < 0.5:
            raise ValueError(
                f"membrane half-width {self.membrane_half_width_um} um is only "
                f"{self.membrane_half_width_px:.2f} px at {self.micron_per_pixel} um/px; "
                "the band would be thinner than one pixel"
            )


def image_background(
    signal: np.ndarray,
    labels: np.ndarray,
    exclusion_distance_px: float,
    exclusion_mask=None,
) -> dict:
    """Estimate the field-level background outside every object plus a margin.

    v3 sampled ``mask == 0`` with no margin, so the diffraction skirt of every
    GUV, every unsegmented dim vesicle and all debris were counted as background
    (fixes A3). The margin removes the skirt; the mode and median remove the
    remaining contaminants that a mean would absorb.
    """
    from vesicle_stats import half_sample_mode, mad_sigma

    objects = np.asarray(labels) > 0
    if objects.any():
        distance_from_objects = distance_transform_edt(~objects)
        background_mask = distance_from_objects > float(exclusion_distance_px)
    else:
        background_mask = np.ones(objects.shape, dtype=bool)
    background_mask &= np.isfinite(signal)
    if exclusion_mask is not None:
        background_mask &= ~np.asarray(exclusion_mask,bool)

    values = np.asarray(signal, dtype=float)[background_mask]
    if values.size == 0:
        return {"n_px": 0, "median": float("nan"), "mean": float("nan"),
                "mode": float("nan"), "mad": float("nan"), "mask": background_mask}
    return {
        "n_px": int(values.size),
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "mode": half_sample_mode(values),
        "mad": mad_sigma(values),
        "mask": background_mask,
    }


def derive_regions(
    instance_mask: np.ndarray,
    all_labels: np.ndarray,
    geometry: CompartmentGeometry,
    finite_mask: Optional[np.ndarray] = None,
    contour_points: Optional[np.ndarray] = None,
    label_id: Optional[int] = None,
) -> dict:
    """Derive lumen, membrane band and local-background annulus for one object.

    The annulus and the outward half of the membrane band exclude every pixel
    belonging to another segmented object *and* everything within
    ``neighbour_margin`` of one, so neither a neighbouring vesicle nor its
    point-spread skirt is used as background. The lumen sits behind a guard band
    of ``lumen_gap`` so that membrane bleed does not enter it.
    """
    geometry.validate()
    instance = np.asarray(instance_mask, dtype=bool)
    labels = np.asarray(all_labels)
    if instance.shape != labels.shape:
        raise ValueError("Instance mask and label image must have the same shape")

    valid = np.ones(instance.shape, dtype=bool) if finite_mask is None else np.asarray(finite_mask, dtype=bool)

    if contour_points is not None:
        from vesicle_reference import contour_distance
        signed = contour_distance(contour_points, instance.shape, instance,
                                  geometry.outside_stop_px + 2)
        others = (labels > 0) & (labels != label_id) if label_id is not None else (labels > 0) & ~instance
        clear = distance_transform_edt(~others) > geometry.neighbour_margin_px if others.any() else ~others
        h = geometry.membrane_half_width_px
        candidates = {
            "lumen": signed < -(h + geometry.lumen_gap_px),
            "membrane": np.abs(signed) <= h,
            "outside": ((signed > h + geometry.outside_gap_px)
                        & (signed <= geometry.outside_stop_px)),
        }
        result = {}
        for name, candidate in candidates.items():
            kept = candidate & clear & valid
            result[name] = kept
            result[name + "_valid_fraction"] = float(kept.sum() / candidate.sum()) if candidate.any() else float("nan")
        result.update(inside_distance=np.maximum(-signed, 0), outside_distance=np.maximum(signed, 0))
        return result

    inside_distance = distance_transform_edt(instance)
    outside_distance = distance_transform_edt(~instance)

    # A neighbouring vesicle contaminates the background well beyond its own
    # mask: its point-spread skirt extends several pixels past the contour. v3
    # excluded only pixels *belonging* to another label, so that halo was still
    # sampled as "local background". v5 keeps a stated clearance from every other
    # object as well.
    others = (labels > 0) & (~instance)
    if others.any() and geometry.neighbour_margin_px > 0:
        clear = distance_transform_edt(~others) > geometry.neighbour_margin_px
    else:
        clear = ~others
    unsegmented = (labels == 0) & clear

    half_width = geometry.membrane_half_width_px
    lumen_start = half_width + geometry.lumen_gap_px
    outside_start = half_width + geometry.outside_gap_px
    outside_stop = outside_start + geometry.outside_width_px

    lumen_candidate = instance & (inside_distance > lumen_start)
    lumen = lumen_candidate & valid

    membrane_inside = instance & (inside_distance <= half_width)
    membrane_outside_candidate = (~instance) & (outside_distance <= half_width)
    membrane_candidate = membrane_inside | membrane_outside_candidate
    membrane = (membrane_inside | (membrane_outside_candidate & unsegmented)) & valid

    outside_candidate = (
        (~instance) & (outside_distance > outside_start) & (outside_distance <= outside_stop)
    )
    outside = outside_candidate & unsegmented & valid

    def _fraction(kept: np.ndarray, candidate: np.ndarray) -> float:
        total = int(candidate.sum())
        return float(kept.sum()) / total if total else float("nan")

    return {
        "lumen": lumen,
        "membrane": membrane,
        "outside": outside,
        "lumen_valid_fraction": _fraction(lumen, lumen_candidate),
        "membrane_valid_fraction": _fraction(membrane, membrane_candidate),
        "outside_valid_fraction": _fraction(outside, outside_candidate),
        "inside_distance": inside_distance,
        "outside_distance": outside_distance,
    }


def _resample_contour(contour: np.ndarray, spacing_px: float, max_points: int) -> np.ndarray:
    """Resample a closed contour to roughly uniform arc-length spacing."""
    deltas = np.diff(contour, axis=0)
    segment_lengths = np.hypot(deltas[:, 0], deltas[:, 1])
    arc = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    total = float(arc[-1])
    if total <= 0:
        return contour[:1]
    n_points = int(min(max_points, max(8, round(total / max(spacing_px, 1e-6)))))
    targets = np.linspace(0.0, total, n_points, endpoint=False)
    rows = np.interp(targets, arc, contour[:, 0])
    cols = np.interp(targets, arc, contour[:, 1])
    return np.column_stack((rows, cols))


def _outward_normals(points: np.ndarray, smoothing: int = 3) -> np.ndarray:
    """Unit normals of a closed contour, oriented away from the enclosed area."""
    n = points.shape[0]
    if n < 3:
        return np.zeros_like(points)
    window = max(1, min(smoothing, n // 3))
    ahead = np.roll(points, -window, axis=0)
    behind = np.roll(points, window, axis=0)
    tangents = ahead - behind
    lengths = np.hypot(tangents[:, 0], tangents[:, 1])
    lengths[lengths == 0] = 1.0
    tangents = tangents / lengths[:, None]
    # Rotate the tangent by 90 degrees; orientation is fixed below.
    normals = np.column_stack((tangents[:, 1], -tangents[:, 0]))

    # A closed contour traced counter-clockwise in (row, col) has a signed area
    # whose sign tells us which rotation points outward.
    signed_area = 0.5 * np.sum(
        points[:, 1] * np.roll(points[:, 0], -1) - np.roll(points[:, 1], -1) * points[:, 0]
    )
    if signed_area > 0:
        normals = -normals
    return normals


def membrane_radial_profile(
    signal: np.ndarray,
    instance_mask: np.ndarray,
    all_labels: np.ndarray,
    geometry: CompartmentGeometry,
    baseline: float,
    extent_um: float = 1.2,
    step_um: float = 0.05,
    contour_spacing_px: float = 1.0,
    max_points: int = 720,
    contour_points: Optional[np.ndarray] = None,
    label_id: Optional[int] = None,
    saturation_plane=None, saturation_level=float("nan"),
    exclusion_mask=None,
) -> dict:
    """Measure the membrane from intensity profiles along the contour normal.

    For every contour point an intensity profile is sampled from ``-extent`` to
    ``+extent`` microns across the boundary. Three quantities are derived:

    ``peak``
        The maximum of the profile, refined to sub-pixel position by a parabolic
        fit. Unlike a band mean it does not fall as the band widens.
    ``integral``
        Legacy positive excess above exterior, in intensity units times
        microns. It includes any soluble interior excess and rectified noise.
        Use the separately named v5.9 fit for calibrated component separation;
        this finite profile integral is not PSF independent.
    ``fwhm``
        Full width at half maximum of the profile, in microns. A value far above
        the optical resolution means the "membrane" is a thick shell or the
        contour is poorly placed.

    Profile points whose sampling line leaves the image, crosses a neighbouring
    object or hits a non-finite pixel are discarded and reported through
    ``valid_fraction``.
    """
    from skimage.measure import find_contours

    instance = np.asarray(instance_mask, dtype=bool)
    labels = np.asarray(all_labels)
    image = np.asarray(signal, dtype=float)
    empty = {
        "n_points": 0, "valid_fraction": float("nan"), "peak_mean": float("nan"),
        "peak_median": float("nan"), "peak_std": float("nan"),
        "peak_corrected_mean": float("nan"), "integral_mean": float("nan"),
        "integral_median": float("nan"), "fwhm_mean": float("nan"),
        "contour_length_um": float("nan"),
    }
    if instance.sum() < 4:
        return empty

    if contour_points is None:
        contours = find_contours(instance.astype(float), 0.5)
        if not contours:
            return empty
        contour = max(contours, key=len)
    else:
        contour = np.vstack((contour_points, contour_points[:1]))
    if contour.shape[0] < 8:
        return empty

    points = _resample_contour(contour, contour_spacing_px, max_points)
    normals = _outward_normals(points)

    extent_px = extent_um / geometry.micron_per_pixel
    step_px = max(step_um / geometry.micron_per_pixel, 0.05)
    offsets_px = np.arange(-extent_px, extent_px + 0.5 * step_px, step_px)
    step_um_actual = step_px * geometry.micron_per_pixel

    # Sample every profile at once: (n_points, n_offsets)
    rows = points[:, 0][:, None] + normals[:, 0][:, None] * offsets_px[None, :]
    cols = points[:, 1][:, None] + normals[:, 1][:, None] * offsets_px[None, :]

    height, width = image.shape
    in_bounds = (rows >= 0) & (rows <= height - 1) & (cols >= 0) & (cols <= width - 1)

    sampled = map_coordinates(
        np.nan_to_num(image, nan=0.0), [rows.ravel(), cols.ravel()], order=1, mode="nearest"
    ).reshape(rows.shape)
    finite_source = map_coordinates(
        np.isfinite(image).astype(float), [rows.ravel(), cols.ravel()], order=1, mode="nearest"
    ).reshape(rows.shape)

    # Nearest-neighbour label lookup along each sampling line.
    label_lookup = labels[
        np.clip(np.rint(rows).astype(int), 0, height - 1),
        np.clip(np.rint(cols).astype(int), 0, width - 1),
    ]
    own_label = label_id if label_id is not None else (int(np.max(labels[instance])) if instance.any() else 0)
    foreign = (label_lookup != 0) & (label_lookup != own_label)

    valid_rows = in_bounds.all(axis=1) & (finite_source > 0.999).all(axis=1) & ~foreign.any(axis=1)
    if exclusion_mask is not None:
        rejected = map_coordinates(np.asarray(exclusion_mask,float),[rows,cols],order=1,mode="constant",cval=1.)
        valid_rows &= ~(rejected > 0.001).any(axis=1)
    n_points = int(points.shape[0])
    if not valid_rows.any():
        result = dict(empty)
        result["n_points"] = n_points
        result["valid_fraction"] = 0.0
        return result

    saturated_profiles = 0
    if saturation_plane is not None and np.isfinite(saturation_level):
        clipped = np.asarray(saturation_plane) >= saturation_level
        supported = map_coordinates(clipped.astype(float), [rows, cols], order=1, mode="nearest")
        saturated_profiles = int(np.count_nonzero(valid_rows & (supported > 0).any(axis=1)))
    profiles = sampled[valid_rows]
    peak_index = np.argmax(profiles, axis=1)

    # Parabolic sub-pixel refinement of the peak height.
    peaks = profiles[np.arange(profiles.shape[0]), peak_index].astype(float)
    interior = (peak_index > 0) & (peak_index < profiles.shape[1] - 1)
    if interior.any():
        idx = np.where(interior)[0]
        centre = peak_index[idx]
        y0 = profiles[idx, centre - 1]
        y1 = profiles[idx, centre]
        y2 = profiles[idx, centre + 1]
        denominator = y0 - 2.0 * y1 + y2
        shift = np.zeros_like(y1, dtype=float)
        curved = denominator < 0
        shift[curved] = 0.5 * (y0[curved] - y2[curved]) / denominator[curved]
        shift = np.clip(shift, -0.5, 0.5)
        peaks[idx] = y1 - 0.25 * (y0 - y2) * shift

    corrected_profiles = profiles - baseline if np.isfinite(baseline) else profiles * np.nan
    integrals = np.sum(np.clip(corrected_profiles, 0.0, None), axis=1) * step_um_actual

    # FWHM about each peak, measured on the background-corrected profile.
    fwhm_values = []
    if np.isfinite(baseline):
        half = 0.5 * (peaks - baseline)
        for row, (profile, centre, level) in enumerate(zip(corrected_profiles, peak_index, half)):
            if not np.isfinite(level) or level <= 0:
                continue
            left = centre
            while left > 0 and profile[left] > level:
                left -= 1
            right = centre
            while right < profile.size - 1 and profile[right] > level:
                right += 1
            if left == centre or right == centre or profile[left] > level or profile[right] > level:
                continue  # No measured half-height crossing on both sides.
            l = left + (level - profile[left]) / (profile[left+1] - profile[left])
            r = right - 1 + (level - profile[right-1]) / (profile[right] - profile[right-1])
            fwhm_values.append((r - l) * step_um_actual)

    deltas = np.diff(np.vstack([points, points[:1]]), axis=0)
    contour_length_um = float(np.sum(np.hypot(deltas[:, 0], deltas[:, 1])) * geometry.micron_per_pixel)

    return {
        "n_points": n_points,
        "valid_fraction": float(valid_rows.sum()) / n_points,
        "saturated_profiles": saturated_profiles,
        "peak_mean": float(np.mean(peaks)),
        "peak_median": float(np.median(peaks)),
        "peak_std": float(np.std(peaks)),
        "peak_corrected_mean": float(np.mean(peaks) - baseline) if np.isfinite(baseline) else float("nan"),
        "integral_mean": float(np.mean(integrals)) if integrals.size else float("nan"),
        "integral_median": float(np.median(integrals)) if integrals.size else float("nan"),
        "fwhm_mean": float(np.mean(fwhm_values)) if fwhm_values else float("nan"),
        "contour_length_um": contour_length_um,
    }


def compute_morphology(instance_mask: np.ndarray, micron_per_pixel: float) -> dict:
    """Shape descriptors for one object, measured on its largest component.

    scikit-image is a hard requirement in v5. v3 carried an OpenCV fallback that
    computed ``solidity`` from a polygon area while computing ``circularity``
    from a pixel area, so the same vesicle received different shape numbers
    depending on which packages happened to be installed, and nothing in the CSV
    recorded which path had run.
    """
    from skimage.measure import regionprops

    instance = np.asarray(instance_mask, dtype=bool)
    area_total = int(instance.sum())
    values = {
        "centroid_x_px": float("nan"), "centroid_y_px": float("nan"),
        "area_px": area_total, "area_um2": float("nan"),
        "equivalent_diameter_px": float("nan"), "equivalent_diameter_um": float("nan"),
        "perimeter_px": float("nan"), "perimeter_um": float("nan"),
        "circularity": float("nan"), "major_axis_length_px": float("nan"),
        "minor_axis_length_px": float("nan"), "major_axis_length_um": float("nan"),
        "minor_axis_length_um": float("nan"), "aspect_ratio": float("nan"),
        "eccentricity": float("nan"), "solidity": float("nan"), "extent": float("nan"),
        "feret_diameter_max_px": float("nan"), "feret_diameter_max_um": float("nan"),
        "component_count": 0, "largest_component_fraction": float("nan"),
        "touches_image_edge": False, "morphology_backend": "skimage",
    }
    if area_total == 0:
        return values

    values["touches_image_edge"] = bool(
        instance[0, :].any() or instance[-1, :].any()
        or instance[:, 0].any() or instance[:, -1].any()
    )

    component_labels, component_count = connected_components(instance, structure=CONNECTIVITY_8)
    values["component_count"] = int(component_count)
    if component_count > 1:
        sizes = np.bincount(component_labels.ravel())[1:]
        largest = int(np.argmax(sizes)) + 1
        values["largest_component_fraction"] = float(sizes.max()) / area_total
        shape_mask = component_labels == largest
    else:
        values["largest_component_fraction"] = 1.0
        shape_mask = instance

    ys, xs = np.where(instance)
    values["centroid_x_px"] = float(np.mean(xs))
    values["centroid_y_px"] = float(np.mean(ys))

    prop = regionprops(shape_mask.astype(np.uint8))[0]
    shape_area = int(shape_mask.sum())
    perimeter = float(prop.perimeter_crofton)
    major = float(prop.axis_major_length)
    minor = float(prop.axis_minor_length)
    equivalent_diameter = float(2.0 * math.sqrt(shape_area / math.pi))

    values.update({
        "equivalent_diameter_px": equivalent_diameter,
        "perimeter_px": perimeter,
        "circularity": float(4.0 * math.pi * shape_area / perimeter ** 2) if perimeter > 0 else float("nan"),
        "major_axis_length_px": major,
        "minor_axis_length_px": minor,
        "aspect_ratio": safe_ratio(major, minor),
        "eccentricity": float(prop.eccentricity),
        "solidity": float(prop.solidity),
        "extent": float(prop.extent),
        "feret_diameter_max_px": float(prop.feret_diameter_max),
    })

    scale = float(micron_per_pixel)
    values.update({
        "area_um2": float(area_total * scale * scale),
        "equivalent_diameter_um": equivalent_diameter * scale,
        "perimeter_um": perimeter * scale,
        "major_axis_length_um": major * scale,
        "minor_axis_length_um": minor * scale,
        "feret_diameter_max_um": values["feret_diameter_max_px"] * scale,
    })
    return values
