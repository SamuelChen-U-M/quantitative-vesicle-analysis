"""Pictures for the timelapse review screens, built with numpy only.

Kept free of Qt so that what the review screens show can be tested on a
machine without PyQt6: the GUI only turns these arrays into pixmaps and writes
track numbers on top.
"""

from __future__ import annotations

from typing import Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

#: Twenty colours that stay distinguishable on a grey image; repeats after 20.
TRACK_PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (255, 99, 71), (64, 196, 255), (255, 214, 0), (118, 255, 3), (255, 64, 129),
    (0, 229, 255), (255, 145, 0), (179, 136, 255), (29, 233, 182), (255, 110, 199),
    (198, 255, 0), (130, 177, 255), (255, 171, 64), (105, 240, 174), (234, 128, 252),
    (255, 235, 59), (0, 176, 255), (255, 82, 82), (178, 255, 89), (24, 255, 255),
)
UNTRACKED = (150, 150, 150)
HIGHLIGHT = (255, 255, 255)


def track_colour(track_id: Optional[int]) -> Tuple[int, int, int]:
    if track_id is None:
        return UNTRACKED
    return TRACK_PALETTE[(int(track_id) - 1) % len(TRACK_PALETTE)]


def normalise_for_display(plane: Optional[np.ndarray], shape: Sequence[int] = (256, 256),
                          low: float = 1.0, high: float = 99.5) -> np.ndarray:
    """Percentile-stretch a plane to uint8; a black frame when there is no image."""
    if plane is None:
        return np.zeros(tuple(shape), dtype=np.uint8)
    data = np.asarray(plane, dtype=float)
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return np.zeros(data.shape, dtype=np.uint8)
    lo, hi = np.percentile(finite, [low, high])
    if hi <= lo:
        hi = lo + 1.0
    scaled = np.clip((np.nan_to_num(data, nan=lo) - lo) / (hi - lo), 0, 1)
    return (scaled * 255).astype(np.uint8)


def label_boundaries(labels: np.ndarray, thickness: int = 1) -> np.ndarray:
    """Pixels within ``thickness`` of the inner edge of each label (a label
    touching another still gets an edge)."""
    labels = np.asarray(labels)
    size = (2 * int(thickness) + 1,) * 2
    eroded = ndimage.grey_erosion(labels, size=size)
    dilated = ndimage.grey_dilation(labels, size=size)
    return (labels > 0) & ((eroded != labels) | (dilated != labels))


def render_frame(gray: np.ndarray, labels: Optional[np.ndarray],
                 colours: Mapping[int, Tuple[int, int, int]],
                 highlight: Optional[int] = None, thickness: int = 2) -> np.ndarray:
    """Grey image with every mask outlined in its track's colour.

    ``colours`` maps mask label -> RGB; labels not in it are drawn grey. The
    outline sits on the inside of the mask edge, ``thickness`` pixels wide. The
    ``highlight`` label also gets a white ring a few pixels *outside* its mask,
    so the ring never hides the membrane or the colour.
    """
    gray = np.asarray(gray, dtype=np.uint8)
    rgb = np.repeat(gray[..., None], 3, axis=2).copy()
    if labels is None:
        return rgb
    labels = np.asarray(labels).astype(np.int64)
    if labels.shape != gray.shape:
        return rgb
    edges = label_boundaries(labels, thickness)
    lut = np.tile(np.array(UNTRACKED, dtype=np.uint8), (int(labels.max()) + 1, 1))
    for label, colour in colours.items():
        if 0 < int(label) < len(lut):
            lut[int(label)] = colour
    rgb[edges] = lut[labels[edges]]
    if highlight is not None and int(highlight) > 0:
        own = labels == int(highlight)
        ring = ndimage.binary_dilation(own, iterations=5) & ~ndimage.binary_dilation(own, iterations=3)
        rgb[ring] = HIGHLIGHT
    return rgb


def crop_half_size(radius: float, minimum: int = 20, factor: float = 1.8) -> int:
    """Half-width of a square crop that shows a vesicle and a margin around it."""
    return int(max(minimum, round(float(radius) * factor)))


def crop(array: np.ndarray, cy: float, cx: float, half: int) -> np.ndarray:
    """A ``(2 half + 1)``-pixel square centred on ``(cy, cx)``, padded with black."""
    array = np.asarray(array)
    size = 2 * int(half) + 1
    out = np.zeros((size, size) + array.shape[2:], dtype=array.dtype)
    cy, cx = int(round(cy)), int(round(cx))
    top, left = cy - half, cx - half
    r0, c0 = max(top, 0), max(left, 0)
    r1, c1 = min(top + size, array.shape[0]), min(left + size, array.shape[1])
    if r1 > r0 and c1 > c0:
        out[r0 - top:r1 - top, c0 - left:c1 - left] = array[r0:r1, c0:c1]
    return out
