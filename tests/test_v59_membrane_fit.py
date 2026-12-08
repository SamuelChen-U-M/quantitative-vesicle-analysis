"""Scientific null controls and release integration checks for v5.9."""

from pathlib import Path
import ast
import contextlib
import io
import math
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter, binary_erosion
from skimage.measure import perimeter_crofton

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import measure_vesicles as mv
import compute_ratio_summary as summary
import vesicle_membrane_fit as mf
import run_pipeline
import vesicle_timecourse as tc
from vesicle_regions import CompartmentGeometry


class _Fixture:
    def setUp(self):
        yy, xx = np.mgrid[:112, :112]
        self.mask = (yy - 56) ** 2 + (xx - 56) ** 2 <= 24 ** 2
        self.labels = self.mask.astype(int)
        self.geometry = CompartmentGeometry(.3, .3, .3, 1.2, .15)
        self.fwhm = .40
        self.sigma_px = self.fwhm / (2 * math.sqrt(2 * math.log(2))) / .15

    def fit(self, signal, **kwargs):
        width = kwargs.pop("fwhm_um", self.fwhm)
        return mf.fit_membrane(signal, self.mask, self.labels, self.geometry, width, **kwargs)

    def soluble_image(self, inside=140, outside=100):
        return outside + (inside - outside) * gaussian_filter(self.mask.astype(float), self.sigma_px)

class MembraneSeparationTests(_Fixture, unittest.TestCase):
    def test_soluble_only_does_not_become_membrane_signal(self):
        for lumen in (0, 40, 100, -40):
            result = self.fit(self.soluble_image(100 + lumen))
            self.assertEqual(result["status"], "ok")
            self.assertAlmostEqual(result["integral_mean"], 0, places=9)
            self.assertAlmostEqual(result["inside_mean_intensity"], 100 + lumen, places=9)
            self.assertAlmostEqual(result["outside_mean_intensity"], 100, places=9)

    def test_null_noise_is_signed_and_does_not_grow_with_extent(self):
        estimates = []
        for seed in range(32):
            image = 100 + np.random.default_rng(seed).normal(0, 4, self.mask.shape)
            estimates.append(self.fit(image)["integral_mean"])
        self.assertTrue(any(x < 0 for x in estimates))
        self.assertTrue(any(x > 0 for x in estimates))
        self.assertLess(abs(np.mean(estimates)), .15)
        for extent in (.8, 1.2, 2.4):
            result = self.fit(self.soluble_image(200), extent_um=extent)
            self.assertAlmostEqual(result["integral_mean"], 0, places=8)

    def test_independent_thin_shell_recovery_with_soluble_cargo(self):
        # Generate a finite thin fluorescent shell, normalize its total mass
        # by the geometric perimeter, then blur shell and solution equally.
        shell = self.mask & ~binary_erosion(self.mask)
        length_um = perimeter_crofton(self.mask) * .15
        truth = 6.0
        shell_signal = shell * (truth * length_um / (shell.sum() * .15 ** 2))
        blurred_shell = gaussian_filter(shell_signal, self.sigma_px)
        for inside in (100, 140, 200):
            result = self.fit(self.soluble_image(inside) + blurred_shell)
            self.assertEqual(result["status"], "ok")
            self.assertLess(abs(result["integral_mean"] / truth - 1), .10)
        values = [self.fit(self.soluble_image(v) + blurred_shell)["integral_mean"] for v in (100, 140, 200)]
        self.assertLess(np.ptp(values), 1e-8)

    def test_negative_component_and_offset_invariance(self):
        shell = self.mask & ~binary_erosion(self.mask)
        image = self.soluble_image() - gaussian_filter(shell.astype(float) * 20, self.sigma_px)
        fit = self.fit(image)
        shifted = self.fit(image + 500)
        self.assertLess(fit["integral_mean"], 0)
        self.assertAlmostEqual(fit["integral_mean"], shifted["integral_mean"], places=9)
        self.assertAlmostEqual(shifted["inside_mean_intensity"] - fit["inside_mean_intensity"], 500)
        self.assertTrue(np.isfinite(fit["integral_jackknife_se"]))
        self.assertLessEqual(fit["integral_ci_low"], fit["integral_mean"])
        self.assertGreaterEqual(fit["integral_ci_high"], fit["integral_mean"])

    def test_thin_shell_recovery_across_size_and_psf(self):
        yy, xx = np.mgrid[:112, :112]
        for radius in (16, 24, 40):
            mask = (yy - 56) ** 2 + (xx - 56) ** 2 <= radius ** 2
            shell = mask & ~binary_erosion(mask)
            length_um = perimeter_crofton(mask) * .15
            for width in (.40, .60):
                sigma = width / mf.FWHM_TO_SIGMA / .15
                image = 100 + gaussian_filter(50 * mask.astype(float)
                                              + shell * (6 * length_um / (shell.sum() * .15 ** 2)), sigma)
                result = mf.fit_membrane(image, mask, mask.astype(int), self.geometry, width)
                self.assertEqual(result["status"], "ok")
                self.assertLess(abs(result["integral_mean"] / 6 - 1), .10)

    def test_inner_pixel_ring_exposes_contour_alignment_limit(self):
        # This fluorophore source lies on inner boundary pixel centers rather
        # than the fixed subpixel mask edge. At a narrow PSF the displacement
        # itself creates >10% bias. Keep this limitation visible rather than
        # claiming that QC or a calibrated width repairs misplaced geometry.
        yy, xx = np.mgrid[:112, :112]
        mask = (yy - 56) ** 2 + (xx - 56) ** 2 <= 16 ** 2
        shell = mask & ~binary_erosion(mask)
        length = perimeter_crofton(mask) * .15
        sigma = .30 / mf.FWHM_TO_SIGMA / .15
        image = 100 + gaussian_filter(50 * mask.astype(float)
                                      + shell * (6 * length / (shell.sum() * .15 ** 2)), sigma)
        result = mf.fit_membrane(image, mask, mask.astype(int), self.geometry, .30)
        self.assertGreater(abs(result["integral_mean"] / 6 - 1), .10)
        self.assertGreater(result["residual_rmse"], 0)

    def test_saturated_guard_pixel_invalidates_fit(self):
        image = self.soluble_image()
        raw = image.copy()
        raw[56, 76] = 4095  # inside the old lumen/membrane guard
        result = self.fit(image, saturation_plane=raw, saturation_level=4095)
        self.assertEqual(result["status"], "saturated_support")
        self.assertEqual(result["saturated_pixels"], 1)
        self.assertFalse(result["qc_pass"])
        self.assertTrue(math.isnan(result["integral_mean"]))

    def test_obstruction_and_nonfinite_pixels_have_explicit_failure(self):
        image = self.soluble_image()
        image[:, 56:] = np.nan
        result = self.fit(image)
        self.assertEqual(result["status"], "obstructed_support")
        self.assertFalse(result["qc_pass"])

    def test_foreign_halo_is_excluded_without_label_intersection(self):
        labels = self.labels.copy()
        labels[45:67, 86:91] = 2
        result = mf.fit_membrane(self.soluble_image(), self.mask, labels, self.geometry, self.fwhm)
        self.assertLess(result["valid_fraction"], 1)

    def test_invalid_optical_settings_are_rejected(self):
        for width in (0, float("nan"), .1):
            with self.assertRaises(ValueError):
                self.fit(self.soluble_image(), fwhm_um=width)
        with self.assertRaises(ValueError):
            self.fit(self.soluble_image(), extent_um=.2)


class ReleaseIntegrationTests(_Fixture, unittest.TestCase):
    def options(self, *extra):
        options = mv.build_parser().parse_args([
            "--mask-dir", ".", "--signal-dir", ".", "--micron-per-pixel", ".15",
            "--membrane-method", "fit", "--membrane-psf-fwhm-um", str(self.fwhm), *extra])
        options.glcm_angles_rad = [0]
        return options

    def measure(self, image, options):
        return mv.measure_one_object(1, self.labels, image, image, self.geometry,
                                     {"median": 100, "mode": 100, "mad": 4, "n_px": 100},
                                     0, "user", 65535, options, (0, 300))

    def test_fit_qc_does_not_depend_on_lumen_snr(self):
        row = self.measure(self.soluble_image(100), self.options())
        self.assertIn("low_lumen_snr", row["qc_flags"])
        self.assertTrue(row["membrane_fit_qc_pass"])
        self.assertFalse(summary.qc_excluded(row, [], "membrane_fit_integral_mean"))
        self.assertTrue(summary.qc_excluded(row, [], "membrane_enrichment_ratio"))
        rows = [{**row, "condition": "A", "datapoint": "T", "image_file": "a.tif", "replicate": "1"}]
        records, _ = summary.summarise(rows, "membrane_fit_integral_mean", 0, "above", True, [], [], "")
        self.assertEqual(records[0]["n_analysed"], 1)
        long = {**row, "measured": True, "qc_excluded": True, "qc_require": True, "qc_allowed_flags": ""}
        self.assertTrue(math.isfinite(tc.usable_value(long, "membrane_fit_integral_mean")))

    def test_failed_fit_is_rejected_independently_of_legacy_qc(self):
        row = {"qc_pass": True, "qc_flags": "", "membrane_fit_qc_pass": False,
               "membrane_fit_qc_flags": "membrane_fit_saturated_support"}
        self.assertTrue(summary.qc_excluded(row, [], "membrane_fit_integral_mean"))
        self.assertFalse(summary.qc_excluded(row, [], "lumen_mean_intensity"))

    def test_super_has_core_diagnostics_and_no_lumen_ratios(self):
        row = self.measure(self.soluble_image(), self.options("--object-type", "super"))
        self.assertEqual(row["object_type"], "super")
        self.assertTrue(math.isfinite(row["core_mean_intensity"]))
        self.assertTrue(math.isnan(row["lumen_mean_intensity"]))
        self.assertTrue(math.isnan(row["lumen_to_outside_ratio"]))
        self.assertTrue(math.isnan(row["membrane_enrichment_ratio"]))
        self.assertNotIn("low_lumen_snr", row["qc_flags"])

    def test_psf_is_required_and_resolved_per_channel(self):
        options = self.options("--membrane-psf-channel", "405=.30", "--membrane-psf-channel", "561=.45")
        self.assertEqual(mv.psf_for_channel(options, "405nm"), .30)
        self.assertEqual(mv.psf_for_channel(options, "561"), .45)
        self.assertEqual(mv.psf_for_channel(options, "488"), self.fwhm)
        options.membrane_psf_fwhm_um = None
        with self.assertRaisesRegex(ValueError, "measured PSF"):
            mv.psf_for_channel(options, "488")

    def test_duplicate_masks_fail_before_any_csv_is_written(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            masks, signal, out = base / "Masks", base / "Signal", base / "Results"
            masks.mkdir(); signal.mkdir()
            np.save(masks / "a_cp_masks.npy", self.labels)
            (masks / "a_cp_masks.tif").write_bytes(b"duplicate placeholder")
            np.save(signal / "a.npy", self.soluble_image())
            with self.assertRaisesRegex(ValueError, "authoritative mask"):
                mv.process_channel(masks, signal, out, self.options())
            self.assertEqual(list(out.glob("*.csv")), [])

    def test_cli_outputs_new_fields_and_version(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            masks, signal, out = base / "Masks", base / "Signal", base / "Results"
            masks.mkdir(); signal.mkdir()
            np.save(masks / "a_cp_masks.npy", self.labels)
            np.save(signal / "a.npy", self.soluble_image(200))
            with contextlib.redirect_stdout(io.StringIO()):
                mv.main(["--mask-dir", str(masks), "--signal-dir", str(signal), "--out-dir", str(out),
                         "--micron-per-pixel", ".15", "--membrane-method", "fit",
                         "--membrane-psf-fwhm-um", str(self.fwhm)])
            rows, _ = summary.read_measurement_rows(out)
            from vesicle_version import __version__
            self.assertEqual(rows[0]["software_version"], __version__)
            self.assertEqual(rows[0]["schema_version"], "6.0")
            self.assertLess(abs(float(rows[0]["membrane_fit_integral_mean"])), 1e-8)
            self.assertGreater(float(rows[0]["membrane_profile_integral_mean"]), 50)

    def test_headless_driver_forwards_fit_calibration(self):
        import json
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            config = {"micron_per_pixel": .15, "mask_dir": "Masks", "signal_dir": "Signal",
                      "measure": {"membrane_method": "fit", "object_type": "super",
                                  "membrane_psf_channel": ["405=.30", "561=.45"]}}
            path.write_text(json.dumps(config))
            with patch.object(run_pipeline, "run") as run:
                run_pipeline.main(["--config", str(path), "--skip-summary"])
            command = run.call_args[0][0]
            self.assertEqual(command.count("--membrane-psf-channel"), 2)
            self.assertIn("super", command)
            self.assertIn("fit", command)

    def test_current_run_manifest_excludes_stale_csvs_and_detects_changes(self):
        import csv
        import hashlib
        import json
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            for name, value in (("current.csv", 1), ("stale.csv", 99)):
                with (directory / name).open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=["vesicle_id", "metric"])
                    writer.writeheader()
                    writer.writerow({"vesicle_id": 1, "metric": value})
            current = directory / "current.csv"
            manifest = {"manifest_version": 1, "files": [
                {"name": current.name, "sha256": hashlib.sha256(current.read_bytes()).hexdigest()}]}
            (directory / "current_measurements.json").write_text(json.dumps(manifest))
            rows, _ = summary.read_measurement_rows(directory)
            self.assertEqual([r["metric"] for r in rows], ["1"])
            current.write_text("vesicle_id,metric\n1,500\n")
            with self.assertRaisesRegex(ValueError, "missing or changed"):
                summary.read_measurement_rows(directory)

    def test_output_name_collision_fails_before_writing(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            masks, signal, out = base / "Masks", base / "Signal", base / "Results"
            masks.mkdir(); signal.mkdir()
            for stem in ("a", "b"):
                np.save(masks / (stem + "_cp_masks.npy"), self.labels)
                np.save(signal / (stem + ".npy"), self.soluble_image())
            options = self.options("--condition-map", "a=A_B", "--condition-map", "b=A",
                                   "--timepoint-map", "a=C", "--timepoint-map", "b=B_C")
            options.condition_map = {"a": "A_B", "b": "A"}
            options.timepoint_map = {"a": "C", "b": "B_C"}
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "collide"):
                mv.process_channel(masks, signal, out, options)
            self.assertEqual(list(out.glob("*.csv")), [])

    def test_gui_fit_controls_are_persisted_and_forwarded(self):
        source = (ROOT / "vesicle_analysis_gui.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
        measurement = next(c for c in classes.values() if any(isinstance(n, ast.FunctionDef) and n.name == "run_measurement" for n in c.body))
        body = ast.get_source_segment(source, measurement)
        for text in ("--membrane-psf-fwhm-um", "--membrane-psf-channel", "--object-type", "preferred_metric"):
            self.assertIn(text, body)
        for text in ("self.measurement_tab.membrane_psf_fwhm.value()",
                     "self.measurement_tab.membrane_psf_fwhm.setValue(",
                     "self.measurement_tab.object_type.currentData()",
                     "self.measurement_tab.object_type.findData("):
            self.assertIn(text, source)


if __name__ == "__main__":
    unittest.main()
