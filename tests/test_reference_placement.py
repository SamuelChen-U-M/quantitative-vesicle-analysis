"""Independent structural-geometry controls for membrane/lumen references."""
import ast
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vesicle_reference import locate_reference_contour
from vesicle_regions import CompartmentGeometry, derive_regions
from vesicle_reference_io import resolve_reference_options
import measure_vesicles as mv
import run_pipeline
from vesicle_io import load_mask


class ReferencePlacementTests(unittest.TestCase):
    def setUp(self):
        self.yy, self.xx = np.mgrid[:112, :112]
        self.radius = np.hypot(self.yy-56, self.xx-56)
        self.mask = self.radius <= 26
        self.labels = self.mask.astype(int)
        self.reference = 100 + 90*np.exp(-.5*((self.radius-23)/.8)**2)
        self.geometry = CompartmentGeometry(.47, .47, .47, 1.17, .23)

    def place(self, reference=None, **kwargs):
        return locate_reference_contour(self.reference if reference is None else reference,
                    self.mask, self.labels, .23, **kwargs)

    def test_outward_mask_edge_is_recentered_on_reference_ring(self):
        original = self.labels.copy()
        result = self.place()
        self.assertEqual(result["status"], "ok")
        self.assertAlmostEqual(result["shift_median_um"], -.69, delta=.06)
        contour = result["contour"]
        radius = np.hypot(contour[:, 0]-56, contour[:, 1]-56)
        self.assertLess(np.max(np.abs(radius-23)), .35)
        np.testing.assert_array_equal(self.labels, original)

    def test_centered_band_recovers_membrane_and_reduces_lumen_spillover(self):
        result = self.place()
        old = derive_regions(self.mask, self.labels, self.geometry)
        new = derive_regions(result["instance"], self.labels, self.geometry,
                             contour_points=result["contour"], label_id=1)
        self.assertGreater(self.reference[new["membrane"]].mean(),
                           self.reference[old["membrane"]].mean() + 20)
        old_spill = self.reference[old["lumen"]].mean() - 100
        new_spill = self.reference[new["lumen"]].mean() - 100
        self.assertLess(new_spill, .05*old_spill)
        self.assertFalse((new["membrane"] & new["lumen"]).any())
        self.assertFalse((new["membrane"] & new["outside"]).any())

    def test_lumen_reference_uses_edge_not_brightest_lumen_pixel(self):
        lumen = 80 + 120*ndtr((23-self.radius)/.9)
        lumen[50:53, 50:53] += 1000  # Interior hotspot must not locate the membrane.
        result = self.place(lumen, kind="lumen")
        self.assertEqual(result["status"], "ok")
        contour = result["contour"]
        radii = np.hypot(contour[:, 0]-56, contour[:, 1]-56)
        self.assertLess(np.max(np.abs(radii-23)), .4)

    def test_non_circular_geometry_follows_an_ellipse(self):
        rho = np.sqrt(((self.yy-56)/18)**2 + ((self.xx-56)/30)**2)
        reference = 100 + 90*np.exp(-.5*((rho-1)/.035)**2)
        instance = rho <= 1.12
        result = locate_reference_contour(reference, instance, instance.astype(int), .23)
        self.assertEqual(result["status"], "ok")
        contour = result["contour"]
        contour_rho = np.sqrt(((contour[:, 0]-56)/18)**2 + ((contour[:, 1]-56)/30)**2)
        self.assertLess(np.max(np.abs(contour_rho-1)), .03)

    def test_weak_and_ambiguous_references_do_not_claim_success(self):
        flat = self.place(np.full(self.labels.shape, 100.0))
        self.assertNotEqual(flat["status"], "ok")
        self.assertIsNone(flat["contour"])
        double_ring = self.reference + 90*np.exp(-.5*((self.radius-27)/.8)**2)
        ambiguous = self.place(double_ring)
        self.assertNotEqual(ambiguous["status"], "ok")
        outside_search = 100 + 90*np.exp(-.5*((self.radius-19)/.8)**2)
        self.assertNotEqual(self.place(outside_search)["status"], "ok")

    def test_missing_arcs_and_image_edges_are_flagged(self):
        reference = self.reference.copy()
        reference[:, 56:] = np.nan
        self.assertNotEqual(self.place(reference)["status"], "ok")
        mask = self.radius <= 80
        result = locate_reference_contour(self.reference, mask, mask.astype(int), .23)
        self.assertEqual(result["status"], "touches_image_edge")

    def test_reference_regions_exclude_neighbor_halo(self):
        result = self.place()
        labels = self.labels.copy()
        labels[(self.yy-56)**2 + (self.xx-87)**2 <= 5**2] = 2
        regions = derive_regions(result["instance"], labels, self.geometry,
                                 contour_points=result["contour"], label_id=1)
        from scipy.ndimage import distance_transform_edt
        near = distance_transform_edt(labels != 2) <= self.geometry.neighbour_margin_px
        self.assertFalse((regions["outside"] & near).any())
        self.assertFalse((regions["membrane"] & near).any())

    def run_dataset(self, folder, kind="membrane", object_type="guv", reference=None):
        base = Path(folder)
        masks, structural, signals, out = [base / x for x in ("Masks", "Reference", "Signal", "Results")]
        masks.mkdir(); structural.mkdir(); signals.mkdir()
        np.save(masks / "a_cp_masks.npy", self.labels)
        np.save(structural / "a.npy", self.reference if reference is None else reference)
        for channel, hotspot in (("405", 500), ("561", 0)):
            directory = signals / channel
            directory.mkdir()
            cargo = 50 + 50*ndtr((23-self.radius)/.8) + 40*np.exp(-.5*((self.radius-23)/.9)**2)
            cargo[52:57, 52:57] += hotspot
            np.save(directory / "a.npy", cargo)
        with contextlib.redirect_stdout(io.StringIO()):
            mv.main(["--mask-dir", str(masks), "--signal-dir", str(signals), "--out-dir", str(out),
                     "--micron-per-pixel", ".23", "--reference-kind", kind,
                     "--reference-dir", str(structural), "--object-type", object_type])
        import csv
        rows = []
        for path in sorted(out.glob("*.csv")):
            with path.open(encoding="utf-8") as handle:
                rows.append(next(csv.DictReader(handle)))
        return rows, out

    def test_multichannel_pipeline_uses_one_reference_and_saves_review_artifacts(self):
        with tempfile.TemporaryDirectory() as folder:
            from vesicle_reference_io import locate_reference_contour as locator
            with patch("vesicle_reference_io.locate_reference_contour", wraps=locator) as locate:
                rows, out = self.run_dataset(folder)
            self.assertEqual(locate.call_count, 1)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["reference_sha256"], rows[1]["reference_sha256"])
            self.assertEqual(rows[0]["geometry_mask_file"], rows[1]["geometry_mask_file"])
            self.assertEqual(rows[0]["membrane_mean_intensity"], rows[1]["membrane_mean_intensity"])
            for row in rows:
                self.assertEqual(row["reference_status"], "ok")
                self.assertEqual(row["membrane_method"], "band")
                self.assertEqual(row["membrane_to_outside_ratio"], row["membrane_to_outside_ratio_band"])
                for key in ("geometry_mask_file", "geometry_metadata_file", "geometry_overlay_file"):
                    self.assertTrue(Path(row[key]).is_file())
            corrected = load_mask(Path(rows[0]["geometry_mask_file"]))
            self.assertLess(np.count_nonzero(corrected), self.mask.sum())
            provenance = json.loads((out / "measurement_provenance.json").read_text())
            self.assertEqual(len(provenance["reference_geometry"]), 1)

    def test_super_has_core_semantics_with_reference_band(self):
        with tempfile.TemporaryDirectory() as folder:
            rows, _ = self.run_dataset(folder, object_type="super")
            for row in rows:
                self.assertTrue(np.isfinite(float(row["membrane_mean_intensity"])))
                self.assertTrue(np.isnan(float(row["lumen_mean_intensity"])))
                self.assertTrue(np.isfinite(float(row["core_mean_intensity"])))

    def test_failed_placement_is_flagged_in_measurement_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            rows, _ = self.run_dataset(folder, reference=np.full(self.labels.shape, 100.0))
            for row in rows:
                self.assertEqual(row["reference_status"], "weak_or_incomplete_reference")
                self.assertIn("reference_weak_or_incomplete_reference", row["qc_flags"])
                self.assertEqual(row["qc_pass"], "False")

    def test_manifest_reference_selection_and_old_manifest_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            (base / "Reference").mkdir()
            manifest = base / "experiment_manifest.json"
            manifest.write_text(json.dumps({"manifest_version": 4, "records": [],
                 "segmentation_reference_kind": "lumen", "segmentation_reference_dir": "Reference"}))
            options = mv.build_parser().parse_args(["--mask-dir", ".", "--signal-dir", ".",
                      "--micron-per-pixel", ".23", "--metadata-manifest", str(manifest)])
            resolve_reference_options(options)
            self.assertEqual(options.reference_kind, "lumen")
            self.assertEqual(options.reference_dir, str((base / "Reference").resolve()))
            self.assertEqual(options.membrane_method, "band")
            manifest.write_text(json.dumps({"manifest_version": 4, "records": []}))
            options.reference_kind = options.reference_dir = options.membrane_method = None
            resolve_reference_options(options)
            self.assertEqual(options.reference_kind, "mask")
            self.assertEqual(options.membrane_method, "profile")

    def test_missing_or_duplicate_reference_is_an_error(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            for name in ("Masks", "Reference", "Signal"):
                (base / name).mkdir()
            np.save(base / "Masks/a_cp_masks.npy", self.labels)
            np.save(base / "Signal/a.npy", self.reference)
            argv = ["--mask-dir", str(base / "Masks"), "--signal-dir", str(base / "Signal"),
                    "--out-dir", str(base / "Results"), "--micron-per-pixel", ".23",
                    "--reference-kind", "membrane", "--reference-dir", str(base / "Reference")]
            with self.assertRaises(Exception):
                mv.main(argv)
            np.save(base / "Reference/a.npy", self.reference)
            (base / "Reference/a.tif").write_bytes(b"ambiguous placeholder")
            with self.assertRaises(Exception):
                mv.main(argv)
            self.assertEqual(list((base / "Results").glob("*.csv")), [])

    def test_headless_driver_forwards_reference_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_text(json.dumps({"micron_per_pixel": .23, "mask_dir": "Masks",
                "signal_dir": "Signal", "measure": {"reference_kind": "lumen", "reference_dir": "Reference",
                "reference_search_um": 1.5}}))
            calls = []
            with patch.object(run_pipeline, "run", side_effect=lambda cmd, name: calls.append(cmd)):
                run_pipeline.main(["--config", str(path), "--skip-summary"])
            command = calls[0]
            self.assertEqual(command[command.index("--reference-kind")+1], "lumen")
            self.assertEqual(Path(command[command.index("--reference-dir")+1]).resolve(), (Path(folder) / "Reference").resolve())

    def test_gui_contains_reference_selection_and_persistence(self):
        tree = ast.parse((ROOT / "vesicle_analysis_gui.py").read_text(encoding="utf-8"))
        strings = {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        for key in ("segmentation_reference_kind", "reference_kind", "reference_dir", "reference_search_um", "--reference-kind"):
            self.assertIn(key, strings)

    def test_lumen_mode_warns_and_marks_synthetic_only_validation(self):
        from vesicle_reference import LUMEN_REFERENCE_WARNING
        self.assertIn("synthetic images only", LUMEN_REFERENCE_WARNING)
        with tempfile.TemporaryDirectory() as folder:
            rows, _ = self.run_dataset(folder, kind="lumen",
                    reference=80 + 120*ndtr((23-self.radius)/.9))
            self.assertTrue(all(row["reference_validation"] == "synthetic_only" for row in rows))
        tree = ast.parse((ROOT / "vesicle_analysis_gui.py").read_text(encoding="utf-8"))
        for class_name in ("FileOrganizationTab", "MeasurementTab"):
            cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
            method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_warn_lumen_reference")
            self.assertTrue(any(isinstance(node, ast.Attribute) and node.attr == "warning" for node in ast.walk(method)))

    def test_band_measurement_qc_does_not_require_fluorescent_lumen(self):
        from compute_ratio_summary import qc_excluded
        row = {"qc_flags": "low_lumen_snr;insufficient_lumen", "qc_pass": False}
        self.assertFalse(qc_excluded(row, [], "membrane_background_corrected_mean"))
        self.assertTrue(qc_excluded(row, [], "membrane_enrichment_ratio"))
        row["qc_flags"] += ";reference_weak_or_incomplete_reference"
        self.assertTrue(qc_excluded(row, [], "membrane_background_corrected_mean"))


if __name__ == "__main__":
    unittest.main()
