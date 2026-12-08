"""In-memory, provisional compartment previews. Never writes measurement results."""
from argparse import Namespace
import copy
import numpy as np

from vesicle_alignment import transform_points
from vesicle_background import BackgroundScene
from vesicle_regions import CompartmentGeometry
from vesicle_review import boundary, contour_pixels


def build_preview(signal, labels, measured, valid, add, remove, settings, metadata, overrides, display_ids=None):
    geometry = CompartmentGeometry(**{k: float(settings[k]) for k in CompartmentGeometry.__dataclass_fields__})
    geometry.validate()
    options = Namespace(**copy.deepcopy(settings))
    if 'halo_mode' in overrides:
        options.halo_mode = overrides['halo_mode']
    matrix = metadata['alignment']['matrix_rc']
    placements = copy.deepcopy(metadata.get('source_placements') or {})
    placements = {int(k): v for k, v in placements.items()}
    for placement in placements.values():
        if placement.get('contour') is not None:
            placement['contour'] = transform_points(placement['contour'], matrix)
    for key, native in overrides.get('outlines', {}).items():
        if int(key) in placements:
            placements[int(key)].update(contour=transform_points(native, matrix), status='ok')
    scene = BackgroundScene(signal, labels, measured, placements, geometry, options, valid,
                            add, remove, preview_only=True)
    layers = {name: np.zeros(signal.shape, bool) for name in ('membrane', 'lumen', 'outside', 'contour')}
    for ident, record in scene.records.items():
        if display_ids is not None and ident not in display_ids:
            continue
        for name in ('membrane', 'lumen', 'outside'):
            layers[name] |= record['regions'][name]
        contour = placements.get(ident, {}).get('contour')
        layers['contour'] |= contour_pixels(contour, signal.shape) if contour is not None else boundary(measured == ident)
    layers.update(aggregate=scene.aggregate, halo=scene.halo,
                  surface_guard=scene.surface_guard & (measured == 0))
    return layers
