"""Read-only reconstruction of Step 4 compartment masks for the Step 5 viewer."""
from pathlib import Path, PureWindowsPath
import hashlib
import json

import numpy as np
from scipy.ndimage import binary_erosion
from skimage.draw import line

from vesicle_io import load_mask, standardized_stem_from_mask
from vesicle_regions import CompartmentGeometry, derive_regions


class GeometryUnavailable(ValueError):
    """Measurements can still be reviewed when geometry cannot be verified."""


def review_settings(directory):
    path = Path(directory) / "measurement_provenance.json"
    if not path.is_file():
        raise GeometryUnavailable("No measurement_provenance.json; compartment overlays unavailable.")
    data = json.loads(path.read_text(encoding="utf-8"))
    settings = data.get("settings") if isinstance(data, dict) else None
    if not isinstance(settings, dict):
        raise GeometryUnavailable("Measurement provenance has no valid settings object.")
    return settings


def artifact_path(directory, recorded):
    """Use the selected Results folder even after it moves between OSes/drives."""
    name = PureWindowsPath(str(recorded).replace("/", "\\")).name
    if not name or name in (".", ".."):
        raise GeometryUnavailable("Missing geometry artifact filename.")
    path = Path(directory) / "Measurement_geometry" / name
    if not path.is_file():
        raise GeometryUnavailable(f"Missing saved geometry: {path.name}.")
    return path


def boundary(mask):
    mask = np.asarray(mask, dtype=bool)
    return mask & ~binary_erosion(mask, border_value=0)


def contour_pixels(points, shape):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise GeometryUnavailable("Invalid saved reference contour.")
    # Saved points are (row, column), including subpixel locations.
    rounded = np.rint(points).astype(int)
    result = np.zeros(shape, dtype=bool)
    for start, stop in zip(rounded, np.roll(rounded, -1, axis=0)):
        yy, xx = line(*start, *stop)
        valid = (yy >= 0) & (xx >= 0) & (yy < shape[0]) & (xx < shape[1])
        result[yy[valid], xx[valid]] = True
    return result


class ReviewGeometry:
    """Recreate masks using saved settings/contours and the measurement routine.

    No contour is re-detected, no default band width is substituted, and nothing
    is written to the acquisition or Results folders. Sub-size-filter objects
    remain in the neighbour exclusion labels even though they have no CSV row.
    """

    def __init__(self, directory, mask_path, labels, signal, rows, settings):
        self.labels = np.asarray(labels)
        self.finite = np.isfinite(signal)
        self.rows = rows
        self.settings = settings
        self.placements = {}
        self.measured = self.labels
        self.note = ""
        self._cache = {}
        self.correction_data = None
        files = {str(row.get('correction_artifact') or '') for row in rows.values()}
        files.discard('')
        if files:
            if len(files) != 1: raise GeometryUnavailable('Conflicting correction artifacts.')
            from vesicle_corrections import array_sha,sha
            name = PureWindowsPath(next(iter(files))).name
            root = Path(directory)/'Corrections'
            self.correction_data = json.loads((root/name).read_text(encoding='utf-8'))
            data = self.correction_data
            if data['input_hashes']['mask'] != sha(mask_path) or data['signal_array_sha256'] != array_sha(signal):
                raise GeometryUnavailable('Signal or mask changed since measurement; rerun Step 4.')
            archive = root/(data['key']+'.npz')
            if sha(archive) != data['arrays_sha256']:
                raise GeometryUnavailable('Saved correction geometry checksum mismatch.')
            with np.load(archive,allow_pickle=False) as saved:
                self.correction_arrays = {key:saved[key].copy() for key in saved.files}
            self.labels = self.correction_arrays['aligned_labels']
            self.measured = self.correction_arrays['measurement_labels']
            self.object_type = settings.get('object_type','guv')
            self.kind = settings.get('reference_kind','mask')
            a=data['alignment']
            self.note = (f"Exact saved regions. Alignment: {a['status']}; "
                f"dy={a['matrix_rc'][0][2]:.2f}, dx={a['matrix_rc'][1][2]:.2f} px. "
                "Red: aggregate exclusions; blue: halo exclusions. Optical crosstalk is not fully corrected.")
            return
        if settings.get("measurement_mode") == "segmentation":
            raise GeometryUnavailable("Segmentation-only run: no fluorescence compartments were measured.")
        if not rows:
            raise GeometryUnavailable("No measurement rows for this image/channel; no measured regions to overlay.")
        names = tuple(CompartmentGeometry.__dataclass_fields__)
        try:
            self.geometry = CompartmentGeometry(**{name: float(settings[name]) for name in names})
            self.geometry.validate()
        except (KeyError, TypeError, ValueError) as exc:
            raise GeometryUnavailable(f"Saved compartment settings are missing or invalid: {exc}") from exc
        self.object_type = str(settings.get("object_type", "guv"))
        self.kind = str(settings.get("reference_kind") or "mask")
        if self.kind != "mask":
            paths = {str(row.get("geometry_metadata_file") or "") for row in rows.values()}
            paths.discard("")
            if len(paths) > 1:
                raise GeometryUnavailable("Measurement rows refer to different geometry artifacts.")
            recorded = next(iter(paths), standardized_stem_from_mask(Path(mask_path).name)
                            + "_reference_geometry.json")
            metadata_path = artifact_path(directory, recorded)
            data = json.loads(metadata_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("objects"), dict):
                raise GeometryUnavailable("Saved geometry has no valid object records.")
            expected_hash = data.get("original_mask_sha256")
            if not expected_hash or hashlib.sha256(Path(mask_path).read_bytes()).hexdigest() != expected_hash:
                raise GeometryUnavailable("Mask changed since Step 4 (or its checksum is missing). "
                                          "Rerun Step 4 to review matching measurement geometry.")
            self.measured = load_mask(artifact_path(directory, data.get("geometry_mask_file", "")))
            if self.measured.shape != self.labels.shape:
                raise GeometryUnavailable("Saved measurement mask has a different image shape.")
            self.placements = data["objects"]
            for label_id in rows:
                placement = self.placements.get(str(label_id))
                if not isinstance(placement, dict):
                    raise GeometryUnavailable(f"No saved placement record for object {label_id}.")
                if placement.get("status") == "ok" and placement.get("contour") is None:
                    raise GeometryUnavailable(f"Accepted object {label_id} has no saved contour.")
            fallback = sum(self.placements[str(i)].get("contour") is None for i in rows)
            self.note = f"Saved reference geometry; {fallback} measured object(s) used mask fallback."
        else:
            self.note = ("Regions reconstructed from Step 4 settings and current masks; "
                         "this run has no saved original-mask checksum.")
        self.safety = np.where(self.labels > 0, self.labels, self.measured)
        if settings.get("membrane_method") in ("profile", "fit", "both"):
            self.note += " Compartment bands shown; radial sampling/fit weights are not displayed."

    def layers(self, selected=None):
        key = int(selected) if selected is not None else None
        if key in self._cache:
            return self._cache[key]
        ids = list(self.rows) if key is None else ([key] if key in self.rows else [])
        layers = {name: np.zeros(self.labels.shape, dtype=bool)
                  for name in ("membrane", "lumen", "outside", "contour")}
        if self.correction_data is not None:
            for label_id in ids:
                rec = self.correction_data['objects'].get(str(label_id))
                if rec is None: raise GeometryUnavailable(f'Missing saved object {label_id}.')
                y0,y1,x0,x1=rec['bbox']
                packed=self.correction_arrays[f'object_{label_id}']
                for name,bit in (('membrane',1),('lumen',2),('outside',4),('contour',8)):
                    region=(packed & bit)>0
                    if name in rec['region_counts']:
                        expected=self.rows[label_id].get(name+'_area_px')
                        if expected not in (None,'') and np.isfinite(float(expected)) and region.sum()!=int(float(expected)):
                            raise GeometryUnavailable('CSV and saved regions do not match.')
                    layers[name][y0:y1,x0:x1] |= region
            layers['aggregate']=self.correction_arrays['aggregate']
            layers['halo']=self.correction_arrays['halo']
            layers['surface_guard']=self.correction_arrays.get('surface_guard',np.zeros(self.labels.shape,bool)) & (self.measured == 0)
            layers['original']=boundary(self.correction_arrays['original_labels']>0)
            self._cache[key]=layers
            return layers
        for label_id in ids:
            placement = self.placements.get(str(label_id), {})
            points = placement.get("contour")
            points = None if points is None else np.asarray(points, dtype=float)
            instance = self.measured == label_id
            if not instance.any():
                raise GeometryUnavailable(f"Object {label_id} is absent from the measurement mask.")
            if points is not None:
                pixels = contour_pixels(points, self.labels.shape)
            else:
                pixels = boundary(instance)
            regions = derive_regions(instance, self.safety, self.geometry, self.finite,
                                     contour_points=points, label_id=label_id)
            for name in ("membrane", "lumen", "outside"):
                recorded = self.rows[label_id].get(name + "_area_px")
                if recorded not in (None, ""):
                    count = float(recorded)
                    if np.isfinite(count) and int(regions[name].sum()) != count:
                        raise GeometryUnavailable(
                            f"Object {label_id}: reconstructed {name} pixels differ from Step 4. "
                            "Check the selected masks/signal files or rerun Step 4.")
                layers[name] |= regions[name]
            layers["contour"] |= pixels
        # Bound memory while allowing repeated toggle/opacity changes to be cheap.
        if len(self._cache) >= 3:
            self._cache.clear()
        for name in ('aggregate','halo','original','surface_guard'):
            layers[name]=np.zeros(self.labels.shape,bool)
        self._cache[key] = layers
        return layers


REGION_COLOURS = {"membrane": (255, 140, 30), "lumen": (0, 200, 195),
                  "outside": (140, 105, 255), "contour": (255, 225, 30),
                  "aggregate": (255,60,60), "halo": (70,150,255), "original": (220,220,220),
                  "surface_guard": (235,195,80)}


def overlay_regions(rgb, layers, enabled, opacity=.28):
    """Blend compartment fills, then draw the saved contour at full opacity."""
    rgb = np.array(rgb, dtype=np.uint8, copy=True)
    for name in ("surface_guard", "halo", "aggregate", "outside", "lumen", "membrane", "original"):
        if name in enabled:
            mask = layers.get(name,np.zeros(rgb.shape[:2],bool))
            rgb[mask] = (rgb[mask] * (1 - opacity)
                         + np.asarray(REGION_COLOURS[name]) * opacity).astype(np.uint8)
    if "contour" in enabled:
        rgb[layers["contour"]] = REGION_COLOURS["contour"]
    return rgb
