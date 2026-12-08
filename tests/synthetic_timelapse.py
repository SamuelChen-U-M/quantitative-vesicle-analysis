"""A synthetic timelapse with known vesicle identities, for tracking tests.

Each field of view holds a handful of GUVs. Between time points the whole field
drifts (stage drift) and every vesicle also moves a little on its own. One
vesicle can be made to vanish at a chosen time point (out of focus) and come
back, and the lumen signal of every vesicle rises over time at a known rate, so
a correct track reproduces that rate exactly.

The raw files are written the way a timelapse sits on disk -
``Raw/<time point>/<name>_w1488.tif`` and ``_w2561.tif`` - so the real Step 1
parser is exercised too.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from synthetic import guv_field

TIMEPOINTS = ("0min", "5min", "10min", "15min")


def plan_field(seed: int, n_vesicles: int = 4, shape=(200, 200), n_timepoints: int = 4,
               drift_per_step=(6.0, -4.0), jitter: float = 1.0, margin: float = 45.0):
    """Positions and radii per time point: ``truth[t] = [(vesicle, y, x, r), ...]``."""
    rng = np.random.default_rng(seed)
    radii = rng.uniform(12, 18, n_vesicles)
    centres = []
    while len(centres) < n_vesicles:
        candidate = rng.uniform(margin, np.array(shape) - margin)
        if all(np.hypot(*(candidate - c)) > 48 for c in centres):
            centres.append(candidate)
    truth = []
    offset = np.zeros(2)
    position = np.array(centres, dtype=float)
    for t in range(n_timepoints):
        if t:
            offset = offset + np.asarray(drift_per_step)
            position = position + rng.normal(0, jitter, position.shape)
        truth.append([(v, *(position[v] + offset), radii[v]) for v in range(n_vesicles)])
    return truth


def write_timelapse(root: Path, fields: dict, vanish: dict = None, shape=(200, 200),
                    timepoints=TIMEPOINTS, lumen_start=40.0, lumen_rate=10.0):
    """Write raw two-channel images for ``fields = {name: truth}``.

    ``vanish = {name: (vesicle, t)}`` leaves one vesicle out of one time point.
    The 561 lumen level of vesicle ``v`` at time ``t`` is
    ``lumen_start + 5 v + lumen_rate t``. Returns the label arrays written for
    the 488 channel, keyed ``(name, timepoint)``, so a test can use them as the
    Step 3 masks.
    """
    vanish = vanish or {}
    labels_out = {}
    timepoints = tuple(timepoints)[:len(next(iter(fields.values())))]
    for t, timepoint in enumerate(timepoints):
        folder = Path(root) / timepoint
        folder.mkdir(parents=True, exist_ok=True)
        for name, truth in fields.items():
            present = [entry for entry in truth[t] if vanish.get(name) != (entry[0], t)]
            centres = [(y, x) for _, y, x, _ in present]
            radii = [r for *_, r in present]
            membrane, labels = guv_field(shape, centres, radii, membrane_amplitude=900.0,
                                         lumen_level=20.0, background=30.0, noise=3.0, seed=t)
            # Labels follow the order vesicles are drawn in, which is not the
            # vesicle identity once one is missing - just as Cellpose's are not.
            signal = np.full(shape, 30.0)
            for (v, y, x, r) in present:
                ring_signal, _ = guv_field(shape, [(y, x)], [r], membrane_amplitude=300.0,
                                           lumen_level=lumen_start + 5 * v + lumen_rate * t,
                                           background=0.0)
                signal = signal + ring_signal
            _write_tif(folder / f"{name}_w1488.tif", membrane)
            _write_tif(folder / f"{name}_w2561.tif", signal)
            labels_out[(name, timepoint)] = labels
    return labels_out


def _write_tif(path: Path, array: np.ndarray) -> None:
    import tifffile
    tifffile.imwrite(str(path), np.clip(array, 0, 65535).astype(np.uint16))


def truth_vesicle(truth, vanish, name, t, label):
    """Which planted vesicle carries mask ``label`` in field ``name`` at time ``t``."""
    present = [entry[0] for entry in truth[t] if (vanish or {}).get(name) != (entry[0], t)]
    return present[label - 1]
