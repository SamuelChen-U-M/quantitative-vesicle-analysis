#!/usr/bin/env python3
"""Correct fluorescence using a separate, shared fluorescein reference set. DIC is never divided by this field."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter

from vesicle_io import list_images, load_signal_plane, read_array

try:
    import tifffile
except Exception:  # pragma: no cover - optional dependency
    tifffile = None

FLATFIELD_VERSION = 2


def decimate(image: np.ndarray, factor: int) -> np.ndarray:
    """Anti-aliased decimation by an integer factor, with reflected borders."""
    if factor <= 1:
        return np.asarray(image, dtype=np.float32)
    smoothed = uniform_filter(np.asarray(image, dtype=np.float32), size=factor, mode="reflect")
    return smoothed[factor // 2::factor, factor // 2::factor]


def upsample_to(field: np.ndarray, shape: tuple) -> np.ndarray:
    """Bilinear resize of a small field onto an exact target shape."""
    height, width = shape
    small_h, small_w = field.shape
    rows = (np.arange(height) + 0.5) * small_h / height - 0.5
    cols = (np.arange(width) + 0.5) * small_w / width - 0.5
    grid_rows, grid_cols = np.meshgrid(rows, cols, indexing="ij")
    return map_coordinates(
        np.asarray(field, dtype=np.float32), [grid_rows.ravel(), grid_cols.ravel()],
        order=1, mode="nearest",
    ).reshape(height, width).astype(np.float32)


def session_name(relative: Path) -> str:
    """Turn a relative folder path into one filesystem-safe session label."""
    text = re.sub(r"[^\w.-]+", "_", relative.as_posix().replace("/", "_"))
    return text.strip("._") or "session"


def find_sessions(input_dir: Path, session_by: str) -> List[tuple]:
    """Return ``[(session_name, [image paths])]``."""
    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        raise ValueError(f"Input directory not found: {input_dir}")

    if session_by == "all":
        paths = sorted(p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in
                       {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".npy"})
        return [("all", paths)] if paths else []

    sessions = []
    direct = list_images(input_dir)
    if direct:
        sessions.append((input_dir.name or "root", direct))
    for child in sorted(p for p in input_dir.rglob("*") if p.is_dir()):
        images = list_images(child)
        if images:
            # as_posix() first: on Windows str(relative) uses backslashes, which
            # would survive into the session name and then into a filename.
            sessions.append((session_name(child.relative_to(input_dir)), images))
    return sessions


def load_dark_reference(dark_dir: Optional[Path], plane: Optional[int],
                        channel: Optional[int], projection: str) -> Optional[np.ndarray]:
    """Average a folder of dark frames into a per-pixel dark reference."""
    if dark_dir is None:
        return None
    paths = list_images(Path(dark_dir))
    if not paths:
        raise ValueError(f"No dark frames found in {dark_dir}")
    accumulator = None
    for path in paths:
        plane_2d = load_signal_plane(read_array(path), plane, channel, projection, source=str(path))
        if not np.isfinite(plane_2d).all() or (accumulator is not None and accumulator.shape != plane_2d.shape):
            raise ValueError("Dark frames must be finite and have the same shape")
        accumulator = plane_2d.astype(np.float64) if accumulator is None else accumulator + plane_2d
    return (accumulator / len(paths)).astype(np.float32)


def estimate_field(
    paths: Sequence[Path],
    smoothing_px: float,
    downsample: int,
    max_reference_images: int,
    dark: Optional[np.ndarray],
    camera_offset: Optional[float],
    plane: Optional[int],
    channel: Optional[int],
    projection: str,
) -> dict:
    """Build the relative illumination map from calibration exposures only."""
    if max_reference_images > 0 and len(paths) > max_reference_images:
        indices = np.linspace(0, len(paths) - 1, max_reference_images).round().astype(int)
        reference_paths = [paths[i] for i in sorted(set(indices.tolist()))]
    else:
        reference_paths = list(paths)

    stack = []
    full_shape = None
    for path in reference_paths:
        raw = read_array(path)
        plane_2d = load_signal_plane(raw, plane, channel, projection, source=str(path))
        if min(plane_2d.shape) < downsample:
            raise ValueError("Reference frames are smaller than the requested downsample factor.")
        if np.issubdtype(raw.dtype, np.integer) and np.any(plane_2d >= np.iinfo(raw.dtype).max):
            raise ValueError(f"Clipped fluorescein reference {path.name}; reacquire below detector saturation.")
        if full_shape is None:
            full_shape = plane_2d.shape
        elif plane_2d.shape != full_shape:
            raise ValueError(
                f"{path}: shape {plane_2d.shape} differs from {full_shape} in the same session. "
                "A session must contain images of one geometry."
            )
        if dark is not None:
            if dark.shape != plane_2d.shape:
                raise ValueError(f"Dark reference shape {dark.shape} does not match image shape {plane_2d.shape}")
            plane_2d = plane_2d - dark
        elif camera_offset is not None:
            plane_2d = plane_2d - float(camera_offset)
        if not np.isfinite(plane_2d).all():
            raise ValueError(f"Nonfinite values in fluorescein reference {path.name}")
        stack.append(decimate(plane_2d, downsample))

    if not stack:
        raise ValueError("No readable images in session")

    small = np.stack(stack, axis=0)
    raw_field = np.median(small, axis=0).astype(np.float32)
    pedestal = 0.0 if dark is not None else float(camera_offset or 0.0)

    smoothed = gaussian_filter(raw_field, sigma=max(smoothing_px / max(downsample, 1), 0.5), mode="reflect")
    centre = float(np.median(smoothed))
    if not np.isfinite(centre) or centre <= 0:
        raise ValueError(
            "Illumination field estimate is not positive; the session may be too dark, "
            "too crowded, or the dark reference may be wrong."
        )
    field_small = (smoothed / centre).astype(np.float32)
    field = upsample_to(field_small, full_shape)

    return {
        "field": field,
        "pedestal": float(pedestal),
        "n_reference": len(reference_paths),
        "reference_files": [p.name for p in reference_paths],
        "uniformity_p2_p98": [float(np.percentile(field, 2)), float(np.percentile(field, 98))],
    }


def write_float_tiff(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if tifffile is None:
        raise RuntimeError("tifffile is required to write float32 corrected images")
    tifffile.imwrite(str(path), np.asarray(array, dtype=np.float32))


def correct_session(
    session: str,
    paths: Sequence[Path],
    input_dir: Path,
    output_dir: Path,
    estimate: dict,
    min_field: float,
    plane: Optional[int],
    channel: Optional[int],
    projection: str,
    dark: Optional[np.ndarray],
) -> dict:
    field = estimate["field"]
    pedestal = estimate["pedestal"]
    invertible = field >= min_field
    excluded_fraction = float((~invertible).mean())

    records = []
    for path in paths:
        plane_2d = load_signal_plane(read_array(path), plane, channel, projection, source=str(path))
        if plane_2d.shape != field.shape:
            raise ValueError(f"{path.name}: shape {plane_2d.shape} does not match reference {field.shape}")
        signal = plane_2d - dark if dark is not None else plane_2d - pedestal
        corrected = np.full(signal.shape, np.nan, dtype=np.float32)
        corrected[invertible] = (signal[invertible] / field[invertible]).astype(np.float32)
        # Restore one known, dataset-wide pedestal so the corrected images have a
        # documented zero point rather than a per-image accident.
        corrected[invertible] += np.float32(pedestal)

        relative = path.relative_to(input_dir)
        out_path = Path(output_dir) / relative.with_suffix(".tif")
        if out_path.exists():
            raise ValueError(f"Two input images map to {out_path.name}. Rename the conflicting input copies.")
        write_float_tiff(out_path, corrected)
        records.append({
            "source": str(relative).replace("\\", "/"),
            "corrected": str(out_path.relative_to(output_dir)).replace("\\", "/"),
        })

    reference_dir = Path(output_dir) / "_flatfield_reference"
    reference_dir.mkdir(parents=True, exist_ok=True)
    write_float_tiff(reference_dir / f"field_{session}.tif", field)
    write_float_tiff(reference_dir / f"field_valid_{session}.tif", invertible.astype(np.float32))

    return {
        "session": session,
        "n_images": len(records),
        "n_reference_images": estimate["n_reference"],
        "reference_files": estimate["reference_files"],
        "pedestal": pedestal,
        "excluded_fraction": excluded_fraction,
        "field_p2_p98": estimate["uniformity_p2_p98"],
        "records": records,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", required=True, help="Folder of organised images (recursed one level per session)")
    parser.add_argument("--output-dir", required=True, help="Destination for float32 corrected copies")
    parser.add_argument("--micron-per-pixel", type=float, required=True)
    parser.add_argument("--smoothing-um", type=float, default=18.0,
                        help="Gaussian smoothing of the illumination field, in microns (default 18)")
    parser.add_argument("--reference-dir", required=True, help="Separate directory of uniform, non-clipped fluorescein calibration frames")
    parser.add_argument("--field-downsample", type=int, default=4,
                        help="Decimation factor for field estimation; the field is smooth, so this only removes noise (default 4)")
    parser.add_argument("--max-reference-images", type=int, default=60,
                        help="Cap on images used to build one field (0 = use all)")
    parser.add_argument("--min-field", type=float, default=0.3,
                        help="Field values below this are written as NaN instead of being amplified")
    parser.add_argument("--dark-frame-dir",
                        help="Folder of dark frames (shutter closed). The most correct additive reference")
    parser.add_argument("--camera-offset", type=float,
                        help="Known scalar detector pedestal, used when dark frames are unavailable")
    parser.add_argument("--signal-plane", type=int, help="Z/T plane index for stacked inputs")
    parser.add_argument("--signal-channel-index", type=int, help="Channel index for colour inputs")
    parser.add_argument("--signal-projection", choices=["none", "max", "mean"], default="none")
    parser.add_argument("--manifest", help="Path for the sidecar JSON (default <output-dir>/flatfield_manifest.json)")
    args = parser.parse_args(argv)

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    ref_dir = Path(args.reference_dir).resolve()
    if not ref_dir.is_dir():
        parser.error("Choose a folder of fluorescein reference images")
    def overlaps(a,b):
        return a.is_relative_to(b) or b.is_relative_to(a)
    if any(overlaps(a,b) for a,b in ((ref_dir,input_dir),(output_dir,input_dir),(output_dir,ref_dir))):
        parser.error("Reference, specimen, and output folders must be separate, non-nested directories")
    if output_dir.exists():
        parser.error("Choose a new output folder; existing data will not be overwritten")
    if args.manifest and Path(args.manifest).resolve() != output_dir/'flatfield_manifest.json':
        parser.error("The calibration manifest must remain with the corrected images")
    if not 0 < args.min_field <= 1:
        parser.error("--min-field must be in (0, 1]")
    references=list_images(ref_dir)
    if not references:
        parser.error("The fluorescein reference folder contains no calibration images")
    if args.field_downsample < 1:
        parser.error("--field-downsample must be at least 1")
    if args.max_reference_images < 0 or not math.isfinite(args.smoothing_um) or args.smoothing_um < 0:
        parser.error("Invalid reference count or smoothing length")
    if args.camera_offset is not None and not math.isfinite(args.camera_offset):
        parser.error("Camera offset must be finite")
    if not math.isfinite(args.micron_per_pixel) or args.micron_per_pixel <= 0:
        parser.error("--micron-per-pixel must be greater than zero")

    smoothing_px = args.smoothing_um / args.micron_per_pixel
    dark = load_dark_reference(
        Path(args.dark_frame_dir) if args.dark_frame_dir else None,
        args.signal_plane, args.signal_channel_index, args.signal_projection,
    )

    if dark is None and args.camera_offset is None:
        print(
            "WARNING: no dark frames and no --camera-offset given, so the correction is purely\n"
            "         multiplicative. Any detector pedestal will be amplified where the field is\n"
            "         dim. Supply --dark-frame-dir or --camera-offset for a quantitative result."
        )

    sessions = find_sessions(input_dir, "folder")
    if not sessions:
        parser.error(f"No images found under {input_dir}")
    estimate = estimate_field(references, smoothing_px, args.field_downsample, args.max_reference_images,
                              dark, args.camera_offset,args.signal_plane,args.signal_channel_index,args.signal_projection)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".qva-flat-",dir=output_dir.parent) as tmp:
        stage=Path(tmp)/"corrected"
        summaries=[]; skipped=[]
        for session,paths in sessions:
            if any(p.casefold()=="dic" for p in paths[0].parent.relative_to(input_dir).parts) or input_dir.name.casefold()=="dic":
                for source in paths:
                    target=stage/source.relative_to(input_dir)
                    target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(source,target)
                skipped.append(session)
                continue
            summary=correct_session(session,paths,input_dir,stage,estimate,args.min_field,args.signal_plane,
                                    args.signal_channel_index,args.signal_projection,dark)
            summaries.append(summary)
        if not summaries:
            parser.error("No fluorescence channels found; DIC is not flat-field corrected")
        pedestals = {s["session"]: s["pedestal"] for s in summaries}
        manifest_path = stage / "flatfield_manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "flatfield_version": FLATFIELD_VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "input_dir": str(input_dir.resolve()),
            "output_dir": str(output_dir.resolve()),
            "micron_per_pixel": args.micron_per_pixel,
            "smoothing_um": args.smoothing_um,
            "smoothing_px": smoothing_px,
            "reference_dir": str(ref_dir),
            "reference_method": "shared_fluorescein_median",
            "dic_copied_without_correction": skipped,
            "field_downsample": args.field_downsample,
            "min_field": args.min_field,
            "session_by": "shared_reference",
            "dark_frame_dir": args.dark_frame_dir or "",
            "pedestal_source": (
                "measured dark frames" if dark is not None
                else ("user --camera-offset" if args.camera_offset is not None
                      else "none (multiplicative-only correction)")
            ),
            # The single number the measurement step needs: the additive level left
            # in every corrected image.
            "pedestal": float(np.median(list(pedestals.values()))) if pedestals else 0.0,
            "pedestal_by_session": pedestals,
            "sessions": summaries,
        }
        with manifest_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        stage.rename(output_dir)
    manifest_path=output_dir/"flatfield_manifest.json"
    print(f"\nWrote {manifest_path}")
    print("Originals are untouched; pass either folder to measure_vesicles.py --signal-dir.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
