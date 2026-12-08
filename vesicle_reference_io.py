"""Reference selection, exact pairing and review artifacts for measurement."""
from pathlib import Path
import hashlib
import json

import numpy as np
import tifffile

from experiment_metadata import load_manifest
from vesicle_io import find_signal_for_mask, load_signal, load_mask, require_same_shape, standardized_stem_from_mask
from vesicle_reference import locate_reference_contour
from vesicle_regions import derive_regions


def resolve_reference_options(options):
    manifest_path = getattr(options, "metadata_manifest", None)
    manifest = load_manifest(Path(manifest_path)) if manifest_path else {}
    kind = getattr(options, "reference_kind", None) or manifest.get("segmentation_reference_kind", "mask")
    from vesicle_beads import is_bead, validate_options
    if is_bead(options):
        validate_options(options)
        # Explicit bead mode uses the reviewed structural mask, never DIC
        # brightness as if it were a fluorescent membrane reference.
        kind = "dic"
        if getattr(options, "membrane_method", None) not in (None, "band"):
            raise ValueError("DIC bead surfaces require --membrane-method band")
        options.membrane_method = "band"
        options.membrane_half_width_um = options.bead_surface_outer_um
        options.outside_gap_um = options.bead_background_gap_um
        options.outside_width_um = options.bead_background_width_um
    if kind not in ("mask", "membrane", "lumen", "dic"):
        raise ValueError("Reference kind must be mask, membrane, lumen or dic")
    if kind == "dic" and not is_bead(options):
        raise ValueError("DIC bead reference requires --object-type bead")
    directory = getattr(options, "reference_dir", None) or manifest.get("segmentation_reference_dir")
    if directory and manifest_path and not getattr(options, 'reference_dir', None) and not Path(directory).is_absolute():
        directory = str(Path(manifest_path).resolve().parent / directory)
    if kind != "mask":
        if not directory or not Path(directory).is_dir():
            raise ValueError("Structural reference processing requires its image folder. "
                             "Use --reference-dir or the updated Step 1 manifest.")
        if kind != "dic" and (not np.isfinite(options.reference_search_um) or options.reference_search_um < options.micron_per_pixel):
            raise ValueError("Reference search half-width must span at least one pixel")
        if not 0 < options.reference_min_valid_fraction <= 1:
            raise ValueError("Reference valid fraction must be in (0, 1]")
    options.reference_kind = kind
    options.reference_dir = str(Path(directory).resolve()) if directory else None
    if getattr(options, "membrane_method", None) is None:
        options.membrane_method = "band" if kind != "mask" else "profile"
    return options


def prepare_reference(mask_path, labels, options, geometry, out_dir, cache):
    """Locate once per acquisition; reuse saved geometry for every cargo channel."""
    key = str(Path(mask_path).resolve())
    if key in cache:
        entry = cache[key]
        return entry, load_mask(Path(entry["geometry_mask_file"]))
    reference_path = find_signal_for_mask(Path(mask_path).name, Path(options.reference_dir))
    reference, _ = load_signal(reference_path, options.reference_plane,
                               options.reference_channel_index, options.reference_projection)
    require_same_shape(labels, reference, Path(mask_path).name, reference_path.name)
    corrected = np.zeros_like(labels)
    objects = {}
    for label_id in np.unique(labels[labels > 0]):
        placement = locate_reference_contour(reference, labels == label_id, labels,
                    options.micron_per_pixel, options.reference_kind,
                    options.reference_search_um, options.reference_min_valid_fraction)
        candidate = placement.pop("instance")
        conflicts = np.unique(corrected[candidate & (corrected > 0)])
        if conflicts.size:
            placement.update(contour=None, status="overlapping_refined_contours")
            candidate = labels == label_id
            for other_id in conflicts:
                corrected[corrected == other_id] = 0
                corrected[labels == other_id] = other_id
                objects[int(other_id)].update(contour=None, status="overlapping_refined_contours")
        corrected[candidate] = label_id
        objects[int(label_id)] = placement
    directory = Path(out_dir) / "Measurement_geometry"
    directory.mkdir(parents=True, exist_ok=True)
    stem = standardized_stem_from_mask(Path(mask_path).name)
    mask_file = directory / (stem + "_measurement_masks.tif")
    tifffile.imwrite(mask_file, corrected.astype(np.uint32))
    metadata_file = directory / (stem + "_reference_geometry.json")
    overlay_file = directory / (stem + "_reference_overlay.png")
    entry = dict(reference_file=str(reference_path.resolve()),
                 reference_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest(),
                 original_mask_sha256=hashlib.sha256(Path(mask_path).read_bytes()).hexdigest(),
                 geometry_mask_file=str(mask_file.resolve()),
                 geometry_metadata_file=str(metadata_file.resolve()),
                 geometry_overlay_file=str(overlay_file.resolve()),
                 reference_kind=options.reference_kind, objects=objects)
    serializable = {**entry, "objects": {str(k): {**v, "contour": v["contour"].tolist()
                    if v["contour"] is not None else None} for k, v in objects.items()}}
    metadata_file.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    # A structural-image overlay exposes placement before interpreting cargo.
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(7, 7), dpi=140)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    finite = reference[np.isfinite(reference)]
    lo, hi = np.percentile(finite, [1, 99.5]) if finite.size else (0, 1)
    ax.imshow(reference, cmap="gray", vmin=lo, vmax=hi)
    overlay = np.zeros((*labels.shape, 4), float)
    safety = np.where(labels > 0, labels, corrected)
    colors = {"outside": (0.25, .35, .8, .2), "lumen": (0, .7, .6, .2), "membrane": (1, .55, 0, .45)}
    for label_id, placement in objects.items():
        regions = derive_regions(corrected == label_id, safety, geometry,
                                 contour_points=placement["contour"], label_id=label_id)
        for name, color in colors.items():
            if name != "lumen" or getattr(options, "object_type", "guv") != "super":
                overlay[regions[name]] = color
        contour = placement["contour"]
        if contour is not None:
            closed = np.vstack((contour, contour[:1]))
            ax.plot(closed[:, 1], closed[:, 0], color="yellow", linewidth=.65)
        yy, xx = np.where(corrected == label_id)
        if len(yy):
            ax.text(np.mean(xx), np.mean(yy), str(label_id), color="white" if placement["status"] == "ok" else "red", fontsize=8)
    ax.imshow(overlay)
    ax.set_title("Reference-centered regions: orange membrane, teal lumen, blue outside\n"
                 "Yellow: detected contour. Red IDs: placement failed (mask fallback).", fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(overlay_file)
    fig.clear()
    entry["geometry_overlay_file"] = str(overlay_file.resolve())
    cache[key] = entry
    accepted = sum(value["status"] == "ok" for value in objects.values())
    print(f"Reference {Path(mask_path).name}: {accepted}/{len(objects)} contours accepted", flush=True)
    return entry, corrected
