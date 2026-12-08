"""Regression tests for the v5 measurement fixes.

Each test names the audit finding it locks down. They run on synthetic GUVs with
known ground truth, so a future change that reintroduces one of these biases
fails here rather than in a figure.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from synthetic import guv_field, write_pair  # noqa: E402

import measure_vesicles  # noqa: E402
import vesicle_io  # noqa: E402
import vesicle_stats  # noqa: E402
from vesicle_regions import (  # noqa: E402
    CompartmentGeometry, compute_morphology, derive_regions, image_background,
    membrane_radial_profile,
)

MPP = 0.233


def geometry(half_um=0.47, lumen_gap_um=0.47, gap_um=0.47, width_um=1.17, mpp=MPP):
    return CompartmentGeometry(half_um, lumen_gap_um, gap_um, width_um, mpp)


def default_options(**overrides):
    parser = measure_vesicles.build_parser()
    args = parser.parse_args([
        "--mask-dir", ".", "--signal-dir", ".", "--micron-per-pixel", str(MPP),
    ])
    args.condition_map = None
    args.timepoint_map = None
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def measure_single(signal, labels, options=None, geom=None, label_id=1, camera_offset=0.0):
    options = options or default_options()
    geom = geom or geometry()
    background = image_background(signal, labels, geom.outside_stop_px + 3.0)
    return measure_vesicles.measure_one_object(
        label_id, labels, signal, signal, geom, background,
        camera_offset, "test", 65535.0, options, (float("nan"), float("nan")),
    )


class RatioCorrectionTests(unittest.TestCase):
    """A1: pedestal handling."""

    def test_enrichment_ratio_is_offset_invariant_by_construction(self):
        # Both numerator and denominator are local-background differences, so the
        # detector pedestal cancels without needing to be known.
        values = []
        for offset in (0.0, 100.0, 500.0):
            signal, labels = guv_field(offset=offset)
            values.append(measure_single(signal, labels)["membrane_enrichment_ratio"])
        self.assertLess(max(values) - min(values), 0.02 * abs(np.mean(values)),
                        f"membrane_enrichment_ratio moved with the camera offset: {values}")

    def test_contrast_metrics_are_offset_invariant(self):
        values = []
        for offset in (0.0, 100.0, 500.0):
            signal, labels = guv_field(offset=offset)
            values.append(measure_single(signal, labels)["lumen_excess_over_outside"])
        self.assertLess(max(values) - min(values), 0.02 * abs(np.mean(values)))

    def test_outside_ratios_are_correct_when_the_offset_is_supplied(self):
        values = []
        for offset in (0.0, 100.0, 500.0):
            signal, labels = guv_field(offset=offset)
            values.append(measure_single(signal, labels, camera_offset=offset)["membrane_to_outside_ratio"])
        self.assertLess(max(values) - min(values), 0.05 * np.mean(values),
                        f"supplying the offset did not stabilise the ratio: {values}")

    def test_unknown_offset_is_declared_not_invented(self):
        signal, labels = guv_field(offset=300.0)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_pair(root, "Cond_Initial_1", signal, labels)
            out = root / "results"
            measure_vesicles.main([
                "--mask-dir", str(root / "masks"), "--signal-dir", str(root / "signals"),
                "--out-dir", str(out), "--micron-per-pixel", str(MPP),
            ])
            with next(iter(sorted(out.glob("*.csv")))).open(newline="") as handle:
                row = next(csv.DictReader(handle))
        self.assertEqual(row["camera_offset"], "0.0")
        self.assertEqual(row["camera_offset_known"], "False")
        self.assertIn("assumed zero", row["camera_offset_source"])

class MembraneGeometryTests(unittest.TestCase):
    """A4: the membrane estimate must not depend on band width or vesicle size."""

    def _enrichment(self, radius, half_um):
        geom = geometry(half_um=half_um, lumen_gap_um=half_um)
        signal, labels = guv_field(shape=(320, 320), centres=((160, 160),), radii=(radius,))
        row = measure_single(signal, labels, geom=geom)
        return row

    def test_profile_enrichment_is_size_independent(self):
        radii = [20, 30, 45, 65]
        profile = [self._enrichment(r, 0.47)["membrane_enrichment_ratio_profile"] for r in radii]
        band = [self._enrichment(r, 0.47)["membrane_enrichment_ratio_band"] for r in radii]
        profile_spread = (max(profile) - min(profile)) / np.mean(profile)
        band_spread = (max(band) - min(band)) / np.mean(band)
        self.assertLess(profile_spread, 0.15, f"profile enrichment varied with radius: {profile}")
        self.assertLess(profile_spread, band_spread,
                        f"profile ({profile_spread:.3f}) should beat band ({band_spread:.3f})")

    def test_profile_enrichment_is_band_width_independent(self):
        widths = [0.25, 0.47, 0.70, 0.95]
        profile = [self._enrichment(45, w)["membrane_enrichment_ratio_profile"] for w in widths]
        band = [self._enrichment(45, w)["membrane_enrichment_ratio_band"] for w in widths]
        profile_spread = (max(profile) - min(profile)) / np.mean(profile)
        band_spread = (max(band) - min(band)) / np.mean(band)
        self.assertLess(profile_spread, 0.15, f"profile enrichment varied with band width: {profile}")
        self.assertLess(profile_spread, band_spread)

    def test_lumen_guard_band_reduces_membrane_bleed(self):
        signal, labels = guv_field(lumen_level=0.0)  # membrane-only dye
        geom_no_gap = geometry(lumen_gap_um=0.0)
        geom_gap = geometry(lumen_gap_um=0.47)
        background = image_background(signal, labels, geom_gap.outside_stop_px + 3.0)
        without = derive_regions(labels == 1, labels, geom_no_gap)
        with_gap = derive_regions(labels == 1, labels, geom_gap)
        mean_without = float(np.mean(signal[without["lumen"]]))
        mean_with = float(np.mean(signal[with_gap["lumen"]]))
        truth = 20.0  # background only; the true lumen signal is zero
        self.assertLess(abs(mean_with - truth), abs(mean_without - truth),
                        f"guard band did not reduce bleed: {mean_without} -> {mean_with}")

    def test_profile_integral_is_independent_of_psf_width(self):
        # A convolution preserves an integral, so the profile integral should be
        # far more stable across focus quality than the band mean.
        integrals, band_means = [], []
        for sigma in (1.0, 1.5, 2.2):
            signal, labels = guv_field(psf_sigma_px=sigma)
            row = measure_single(signal, labels)
            integrals.append(row["membrane_profile_integral_mean"])
            band_means.append(row["membrane_background_corrected_mean"])
        integral_spread = (max(integrals) - min(integrals)) / np.mean(integrals)
        band_spread = (max(band_means) - min(band_means)) / np.mean(band_means)
        self.assertLess(integral_spread, band_spread,
                        f"integral {integral_spread:.3f} should beat band mean {band_spread:.3f}")


class MorphologyTests(unittest.TestCase):
    """B2, B3: connectivity and fragmented-mask handling."""

    def test_diagonal_link_is_one_component(self):
        mask = np.array([
            [1, 1, 0, 0],
            [1, 1, 0, 0],
            [0, 0, 1, 1],
            [0, 0, 1, 1],
        ], dtype=bool)
        self.assertEqual(compute_morphology(mask, MPP)["component_count"], 1)

    def test_separated_fragments_are_counted_and_measured_on_the_largest(self):
        mask = np.zeros((20, 20), dtype=bool)
        mask[2:8, 2:8] = True       # 36 px
        mask[14:17, 14:17] = True   # 9 px
        result = compute_morphology(mask, MPP)
        self.assertEqual(result["component_count"], 2)
        self.assertAlmostEqual(result["largest_component_fraction"], 36 / 45, places=6)
        # Shape must describe the largest component, not the union of both.
        self.assertLess(result["feret_diameter_max_px"], 12.0)

    def test_area_and_diameter_scale_with_calibration(self):
        mask = np.zeros((40, 40), dtype=bool)
        yy, xx = np.mgrid[0:40, 0:40]
        mask[(yy - 20) ** 2 + (xx - 20) ** 2 <= 100] = True
        a = compute_morphology(mask, 0.2)
        b = compute_morphology(mask, 0.4)
        self.assertAlmostEqual(b["area_um2"] / a["area_um2"], 4.0, places=6)
        self.assertAlmostEqual(b["equivalent_diameter_um"] / a["equivalent_diameter_um"], 2.0, places=6)


class DetectorTests(unittest.TestCase):
    """A2, B1: offset and saturation estimation."""

    def test_robust_mode_beats_the_image_minimum(self):
        rng = np.random.default_rng(3)
        background = rng.normal(600.0, 25.0, 400 * 400)
        self.assertLess(abs(vesicle_stats.half_sample_mode(background) - 600.0), 6.0)
        self.assertGreater(abs(float(np.min(background)) - 600.0), 80.0)

    def test_saturation_level_detects_a_12_bit_sensor(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            data = np.full((16, 16), 3000, dtype=np.uint16)
            data[0, 0] = 4095
            np.save(directory / "a.npy", data)
            result = vesicle_io.infer_saturation_level([directory / "a.npy"])
            self.assertEqual(result["level"], 4095.0)

    def test_saturation_level_does_not_fire_when_nothing_clipped(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            np.save(directory / "a.npy", np.full((16, 16), 900, dtype=np.uint16))
            result = vesicle_io.infer_saturation_level([directory / "a.npy"])
            self.assertGreater(result["level"], 900.0)


class InputSafetyTests(unittest.TestCase):
    """A9, A10, C1: refuse to guess."""

    def test_exact_signal_match_required(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            np.save(directory / "GUV_10.npy", np.zeros((4, 4)))
            with self.assertRaises(vesicle_io.SignalMatchError):
                vesicle_io.find_signal_for_mask("GUV_1_cp_masks.npy", directory)
            np.save(directory / "GUV_1.npy", np.zeros((4, 4)))
            self.assertEqual(
                vesicle_io.find_signal_for_mask("GUV_1_cp_masks.npy", directory).name, "GUV_1.npy")

    def test_shape_mismatch_raises_instead_of_resampling(self):
        with self.assertRaises(ValueError):
            vesicle_io.require_same_shape(np.zeros((10, 10)), np.zeros((12, 12)), "m", "s")

    def test_stack_requires_explicit_plane(self):
        stack = np.zeros((5, 8, 8))
        with self.assertRaises(ValueError):
            vesicle_io.load_signal_plane(stack)
        self.assertEqual(vesicle_io.load_signal_plane(stack, plane=2).shape, (8, 8))
        self.assertEqual(vesicle_io.load_signal_plane(stack, projection="max").shape, (8, 8))

    def test_colour_image_requires_explicit_channel(self):
        rgb = np.zeros((8, 8, 3))
        with self.assertRaises(ValueError):
            vesicle_io.load_signal_plane(rgb)
        self.assertEqual(vesicle_io.load_signal_plane(rgb, channel=1).shape, (8, 8))

    def test_rgb_overlay_is_rejected_as_a_mask(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "overlay.npy"
            np.save(path, np.zeros((8, 8, 3), dtype=np.uint8))
            with self.assertRaises(ValueError):
                vesicle_io.load_mask(path)


class QualityControlTests(unittest.TestCase):
    """A5, B11: censoring and obstruction flags."""

    def test_membrane_only_vesicle_is_censored_not_silently_nan(self):
        signal, labels = guv_field(lumen_level=0.0, noise=1.0)
        row = measure_single(signal, labels)
        self.assertTrue(row["enrichment_censored"])
        self.assertIn("low_lumen_snr", row["qc_flags"])
        self.assertTrue(np.isnan(row["membrane_enrichment_ratio"]))
        # The outside-referenced ratios remain measurable and useful.
        self.assertTrue(np.isfinite(row["membrane_to_outside_ratio"]))

    def test_annulus_validity_falls_as_a_neighbour_approaches(self):
        fractions = []
        for gap in (0, 6, 20):
            centre_x = 80 + 84 + gap
            signal, labels = guv_field(
                shape=(200, 200 + centre_x), centres=((100, 80), (100, centre_x)), radii=(42, 42))
            fractions.append(measure_single(signal, labels, label_id=1)["outside_valid_fraction"])
        self.assertLess(fractions[0], fractions[1])
        self.assertLess(fractions[1], fractions[2])
        self.assertAlmostEqual(fractions[2], 1.0, places=3)

    def test_crowded_object_is_flagged_as_obstructed(self):
        signal, labels = guv_field(
            shape=(300, 300),
            centres=((150, 150), (150, 88), (150, 212), (88, 150), (212, 150)),
            radii=(28, 28, 28, 28, 28),
        )
        row = measure_single(signal, labels, label_id=1)
        self.assertLess(row["outside_valid_fraction"], 0.70)
        self.assertIn("outside_obstructed", row["qc_flags"])

    def test_neighbour_halo_is_excluded_from_the_annulus(self):
        # With the clearance disabled, the neighbour's point-spread skirt raises
        # the measured local background; the default clearance removes it.
        centre_x = 80 + 84 + 4
        signal, labels = guv_field(
            shape=(200, 200 + centre_x), centres=((100, 80), (100, centre_x)), radii=(42, 42))
        loose = measure_single(signal, labels, geom=geometry(), label_id=1)
        no_margin = CompartmentGeometry(0.47, 0.47, 0.47, 1.17, MPP, neighbour_margin_um=0.0)
        tight = measure_single(signal, labels, geom=no_margin, label_id=1)
        self.assertLess(loose["local_background_intensity"], tight["local_background_intensity"])

    def test_edge_object_is_flagged(self):
        signal, labels = guv_field(shape=(160, 160), centres=((20, 80),), radii=(40,))
        row = measure_single(signal, labels)
        self.assertTrue(row["touches_image_edge"])
        self.assertIn("touches_image_edge", row["qc_flags"])


class EndToEndTests(unittest.TestCase):
    """The measurement and summary scripts, run as a user would run them."""

    def _build_dataset(self, root: Path, n_images=6):
        for index in range(n_images):
            condition = "MscL" if index % 2 == 0 else "Blank"
            lumen = 90.0 if condition == "MscL" else 25.0
            signal, labels = guv_field(
                shape=(220, 220), centres=((110, 110),), radii=(45,),
                lumen_level=lumen, noise=2.0, seed=index,
            )
            write_pair(root, f"{condition}_Initial_rep{index % 3 + 1}_{index}", signal, labels)
        return root / "masks", root / "signals"

    def test_measure_then_summarise(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            masks, signals = self._build_dataset(root)
            out = root / "results"
            code = measure_vesicles.main([
                "--mask-dir", str(masks), "--signal-dir", str(signals), "--out-dir", str(out),
                "--micron-per-pixel", str(MPP), "--saturation-level", "65535",
            ])
            self.assertEqual(code, 0)

            files = sorted(out.glob("*.csv"))
            self.assertTrue(files)
            with files[0].open(newline="") as handle:
                row = next(csv.DictReader(handle))
            for column in ("membrane_enrichment_ratio", "membrane_profile_peak_mean",
                           "lumen_to_outside_ratio", "camera_offset", "qc_pass",
                           "schema_version"):
                self.assertIn(column, row)
            self.assertFalse(any(k.startswith(("glcm_", "speckle_", "legacy_uncorrected_")) for k in row))
            self.assertEqual(row["schema_version"], "6.0")
            self.assertTrue((out / "measurement_provenance.json").is_file())

            code = subprocess.run([
                sys.executable, str(ROOT / "compute_ratio_summary.py"),
                "--dir", str(out), "--metric", "lumen_to_outside_ratio",
                "--threshold", "1.5", "--plot-distribution",
            ], capture_output=True, text=True)
            self.assertEqual(code.returncode, 0, code.stderr)
            summaries = sorted(out.glob("analysis_summary_*.csv"))
            self.assertTrue(summaries)
            with summaries[0].open(newline="") as handle:
                records = list(csv.DictReader(handle))
            self.assertTrue(records)
            for record in records:
                self.assertIn("wilson_ci_low", record)
                self.assertIn("n_excluded_by_qc", record)
                self.assertIn("n_replicates", record)

    def test_summary_refuses_to_pool_channels(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fields = ["condition", "datapoint", "signal_channel", "lumen_to_outside_ratio",
                      "image_file", "qc_flags", "replicate"]
            with (root / "Cond_Initial.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for channel in ("488", "640"):
                    writer.writerow({"condition": "Cond", "datapoint": "Initial",
                                     "signal_channel": channel, "lumen_to_outside_ratio": 2.0,
                                     "image_file": "a.tif", "qc_flags": "", "replicate": "1"})
            result = subprocess.run([
                sys.executable, str(ROOT / "compute_ratio_summary.py"),
                "--dir", str(root), "--metric", "lumen_to_outside_ratio",
            ], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("more than one signal channel", result.stderr)

    def test_summary_enforces_qc_and_exact_exclusions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fields = ["condition", "datapoint", "signal_channel", "metric_x",
                      "image_file", "qc_flags", "replicate"]
            rows = [
                {"image_file": "GUV_1.tif", "qc_flags": "", "metric_x": 2.0},
                {"image_file": "GUV_10.tif", "qc_flags": "", "metric_x": 2.0},
                {"image_file": "GUV_2.tif", "qc_flags": "touches_image_edge", "metric_x": 2.0},
                {"image_file": "GUV_3.tif", "qc_flags": "", "metric_x": 0.5},
            ]
            with (root / "Cond_Initial.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for row in rows:
                    writer.writerow({"condition": "Cond", "datapoint": "Initial",
                                     "signal_channel": "640", "replicate": "1", **row})
            out_csv = root / "summary.csv"
            result = subprocess.run([
                sys.executable, str(ROOT / "compute_ratio_summary.py"),
                "--dir", str(root), "--metric", "metric_x", "--threshold", "1.0",
                "--exclude-images", "GUV_1", "--out-csv", str(out_csv),
                "--out-plot", str(root / "summary.png"),
            ], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            with out_csv.open(newline="") as handle:
                record = next(csv.DictReader(handle))
            # GUV_1 excluded by name, GUV_2 excluded by QC, GUV_10 must survive.
            self.assertEqual(record["n_excluded_by_image_list"], "1")
            self.assertEqual(record["n_excluded_by_qc"], "1")
            self.assertEqual(record["n_analysed"], "2")
            self.assertEqual(record["n_matching"], "1")

    def test_missing_metric_column_is_an_error(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with (root / "Cond_Initial.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["condition", "datapoint", "ratio"])
                writer.writeheader()
                writer.writerow({"condition": "C", "datapoint": "D", "ratio": 1.0})
            result = subprocess.run([
                sys.executable, str(ROOT / "compute_ratio_summary.py"),
                "--dir", str(root), "--metric", "membrane_enrichment_ratio",
            ], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)


class FlatFieldTests(unittest.TestCase):
    """A8: session-level correction, float output, NaN exclusion."""

    def test_session_field_recovers_a_known_gradient(self):
        import tifffile

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            session = root / "input" / "640"
            session.mkdir(parents=True)
            height, width = 128, 128
            yy, xx = np.mgrid[0:height, 0:width]
            true_field = 0.55 + 0.45 * np.exp(-(((xx - 64) ** 2 + (yy - 64) ** 2) / (2 * 70.0 ** 2)))
            rng = np.random.default_rng(0)
            refs = root / "fluorescein"
            refs.mkdir()
            for index in range(8):
                tifffile.imwrite(refs / f"ref{index}.tif", (2000*true_field + 100 + rng.normal(0, 2, true_field.shape)).astype(np.uint16))
                scene = np.full((height, width), 300.0)
                cy, cx = rng.integers(25, 103, size=2)
                yy2, xx2 = np.mgrid[0:height, 0:width]
                scene[((yy2 - cy) ** 2 + (xx2 - cx) ** 2) <= 12 ** 2] = 2000.0
                observed = scene * true_field + 100.0 + rng.normal(0, 4, (height, width))
                tifffile.imwrite(str(session / f"img_{index}.tif"), observed.astype(np.uint16))

            output = root / "corrected"
            result = subprocess.run([
                sys.executable, str(ROOT / "preprocess_flatfield.py"),
                "--input-dir", str(root / "input"), "--output-dir", str(output),
                "--micron-per-pixel", str(MPP), "--smoothing-um", "6",
                "--field-downsample", "2", "--reference-dir", str(refs),
                "--camera-offset", "100",
            ], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

            manifest = json.loads((output / "flatfield_manifest.json").read_text())
            self.assertEqual(manifest["flatfield_version"], 2)
            self.assertEqual(len(manifest["sessions"]), 1)
            self.assertEqual(manifest["sessions"][0]["n_reference_images"], 8)

            estimated = tifffile.imread(str(output / "_flatfield_reference" / "field_640.tif"))
            reference = true_field / np.median(true_field)
            error = np.abs(estimated - reference) / reference
            self.assertLess(float(np.percentile(error, 95)), 0.10,
                            "estimated illumination field is more than 10% off")

            corrected = tifffile.imread(str(output / "640" / "img_0.tif"))
            self.assertEqual(corrected.dtype, np.float32)
            # Corrected background must be flat across the field of view.
            background = corrected[corrected < np.percentile(corrected, 80)]
            self.assertLess(float(np.std(background)) / float(np.mean(background)), 0.05)

    def test_excluded_regions_are_nan_not_zero(self):
        import tifffile

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            session = root / "input" / "s1"
            session.mkdir(parents=True)
            height, width = 96, 96
            yy, xx = np.mgrid[0:height, 0:width]
            # A vignette that falls below the invertibility floor in one corner.
            field = np.clip(1.4 - 0.02 * np.sqrt((xx - 0) ** 2 + (yy - 0) ** 2), 0.02, None)
            field = field / np.median(field)
            refs = root / "fluorescein"
            refs.mkdir()
            tifffile.imwrite(refs / "ref.tif", (2000*field+50).astype(np.uint16))
            for index in range(6):
                tifffile.imwrite(str(session / f"i{index}.tif"),
                                 (500.0 * field + 50.0).astype(np.uint16))
            output = root / "corrected"
            result = subprocess.run([
                sys.executable, str(ROOT / "preprocess_flatfield.py"),
                "--input-dir", str(root / "input"), "--output-dir", str(output),
                "--micron-per-pixel", str(MPP), "--smoothing-um", "4",
                "--field-downsample", "1", "--reference-dir", str(refs), "--min-field", "0.6",
                "--camera-offset", "50",
            ], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            corrected = tifffile.imread(str(output / "s1" / "i0.tif"))
            self.assertTrue(np.isnan(corrected).any(), "no region was excluded in this test setup")
            self.assertFalse((corrected == 0).any(), "excluded pixels were written as zero, not NaN")

    def test_measurement_ignores_nan_pixels(self):
        signal, labels = guv_field()
        signal[100:110, 100:110] = np.nan
        row = measure_single(signal, labels)
        self.assertTrue(np.isfinite(row["lumen_mean_intensity"]))
        self.assertLess(row["lumen_valid_fraction"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
