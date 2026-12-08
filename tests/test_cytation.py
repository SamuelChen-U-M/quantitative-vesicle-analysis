"""The Cytation 5 (Gen5) naming system and its plate map.

The last class runs a Cytation dataset through the *unmodified* measurement and
summary code. That is the evidence behind "no other step changes": if Steps 4-6
needed to know which naming system produced a record, that test would fail.
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import cytation_metadata as cm  # noqa: E402
import experiment_metadata as em  # noqa: E402

CHANNELS = cm.DEFAULT_CYTATION_CHANNELS


def _plate(entries, plate_format=384):
    """entries: {well: (condition, replicate) or (condition, condition_2, replicate)}"""
    plate = cm.PlateMap(plate_format=plate_format)
    for well, entry in entries.items():
        if len(entry) == 2:
            condition, replicate = entry
            condition_2 = ""
        else:
            condition, condition_2, replicate = entry
        plate.set_value("condition", well, condition)
        plate.set_value("condition_2", well, condition_2)
        plate.set_value("replicate", well, replicate)
    return plate


def _touch(folder: Path, names):
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b"")


class Gen5GrammarTests(unittest.TestCase):
    def test_the_users_example_parses_into_all_six_fields(self):
        name = cm.parse_gen5_name("B4_01_1_12_RFP_001", CHANNELS)
        self.assertEqual(name, cm.Gen5Name(
            well="B4", read_step=1, channel_number=1, image_number=12,
            channel="RFP", time_point=1))

    def test_case_and_zero_padding_are_normalised(self):
        name = cm.parse_gen5_name("b04_01_1_12_rfp_001", CHANNELS)
        self.assertEqual(name.well, "B4")
        self.assertEqual(name.channel, "RFP")

    def test_the_channel_takes_the_listed_spelling(self):
        """A file saying Cy5 must land in the CY5 folder, not a second one."""
        self.assertEqual(cm.parse_gen5_name("P24_01_2_3_Cy5_004", CHANNELS).channel, "CY5")

    def test_every_default_channel_is_recognised(self):
        for channel in ("DAPI", "GFP", "RFP", "CY5"):
            self.assertEqual(
                cm.parse_gen5_name(f"A1_01_1_1_{channel}_001", CHANNELS).channel, channel)

    def test_an_unlisted_channel_is_refused_with_the_fix(self):
        with self.assertRaises(em.HierarchyError) as caught:
            cm.parse_gen5_name("B4_01_1_12_TRITC_001", CHANNELS)
        self.assertIn("TRITC", str(caught.exception))
        self.assertIn("add it in Step 1", str(caught.exception))

    def test_an_added_channel_with_a_space_or_underscore_is_recognised(self):
        channels = list(CHANNELS) + ["Bright Field", "Texas Red"]
        self.assertEqual(
            cm.parse_gen5_name("A1_01_1_1_Bright Field_001", channels).channel, "Bright Field")
        self.assertEqual(
            cm.parse_gen5_name("A1_01_1_1_Texas_Red_001", channels).channel, "Texas Red")

    def test_a_channel_ending_in_digits_does_not_swallow_the_time_point(self):
        name = cm.parse_gen5_name("A1_01_1_1_CY5_007", CHANNELS)
        self.assertEqual((name.channel, name.time_point), ("CY5", 7))

    def test_wells_off_the_plate_are_refused(self):
        for stem in ("Q1_01_1_1_RFP_001", "A25_01_1_1_RFP_001"):
            with self.assertRaises(em.HierarchyError):
                cm.parse_gen5_name(stem, CHANNELS, 384)
        for stem in ("I1_01_1_1_RFP_001", "A13_01_1_1_RFP_001"):
            with self.assertRaises(em.HierarchyError):
                cm.parse_gen5_name(stem, CHANNELS, 96)
        self.assertEqual(cm.parse_gen5_name("P24_01_1_1_RFP_001", CHANNELS, 384).well, "P24")

    def test_a_confocal_name_is_not_mistaken_for_a_gen5_name(self):
        with self.assertRaises(em.HierarchyError) as caught:
            cm.parse_gen5_name("Initial_CAPS_4_2_w1488", CHANNELS)
        self.assertIn("not a Gen5 image name", str(caught.exception))


class PlateTests(unittest.TestCase):
    def test_plate_sizes_and_order(self):
        wells = cm.plate_wells(384)
        self.assertEqual(len(wells), 384)
        self.assertEqual(wells[:3], ["A1", "A2", "A3"])
        self.assertEqual(wells[-1], "P24")
        self.assertEqual(len(cm.plate_wells(96)), 96)
        self.assertEqual(cm.plate_wells(96)[-1], "H12")

    def test_replicate_cells_are_read_leniently_but_not_loosely(self):
        for text, expected in ((3, 3), (3.0, 3), ("3", 3), ("rep3", 3), ("Rep 3", 3),
                               ("", None), (None, None)):
            self.assertEqual(cm.parse_replicate(text), expected, text)
        for text in ("1.5", "0", "-1", "abc", "rep"):
            with self.assertRaises(em.HierarchyError, msg=text):
                cm.parse_replicate(text)

    def test_an_entry_names_what_is_missing(self):
        plate = cm.PlateMap()
        plate.set_value("condition", "B4", "CAPS")
        plate.set_value("replicate", "B5", 2)
        with self.assertRaisesRegex(em.HierarchyError, "no replicate"):
            plate.entry("B4")
        with self.assertRaisesRegex(em.HierarchyError, "no condition"):
            plate.entry("B5")
        with self.assertRaisesRegex(em.HierarchyError, "not in the plate map"):
            plate.entry("C1")

    def test_layer_mismatches_are_listed(self):
        plate = cm.PlateMap()
        plate.set_value("condition", "B4", "CAPS")
        plate.set_value("replicate", "B5", 2)
        problems = plate.problems()
        self.assertIn("B4: condition but no replicate", problems)
        self.assertIn("B5: replicate but no condition", problems)

    def test_blank_clears_a_cell(self):
        plate = _plate({"B4": ("CAPS", 1)})
        plate.set_value("condition", "B4", "   ")
        self.assertNotIn("B4", plate.condition)

    def test_the_plate_map_round_trips_through_a_dict(self):
        plate = _plate({"B4": ("CAPS", "10 uM", 1), "P24": ("WT", 3)})
        restored = cm.PlateMap.from_dict(json.loads(json.dumps(plate.to_dict())))
        self.assertEqual(restored.to_dict(), plate.to_dict())


class GridParsingTests(unittest.TestCase):
    def test_a_labelled_block_lands_where_its_labels_say(self):
        rows = [["Title typed by someone"], [],
                ["", 1, 2, 3], ["A", "x", "", ""], ["B", "", "y", ""], ["C", "", "", "z"]]
        values = cm.parse_grid_rows(rows, 384)
        self.assertEqual(values, {"A1": "x", "B2": "y", "C3": "z"})

    def test_an_unlabelled_block_lands_at_the_anchor(self):
        values = cm.parse_grid_rows([["a", "b"], ["c", "d"]], 384, anchor=(1, 3))
        self.assertEqual(values, {"B4": "a", "B5": "b", "C4": "c", "C5": "d"})

    def test_a_block_is_clipped_at_the_plate_edge(self):
        values = cm.parse_grid_rows([["a", "b"]], 96, anchor=(0, 11))
        self.assertEqual(values, {"A12": "a"})

    def test_excel_clipboard_text_is_read(self):
        text = "\t1\t2\r\nA\tCAPS\tWT\r\nB\tCAPS\tWT\r\n"
        self.assertEqual(cm.parse_clipboard_grid(text, 384),
                         {"A1": "CAPS", "A2": "WT", "B1": "CAPS", "B2": "WT"})

    def test_float_headers_from_excel_are_recognised(self):
        rows = [["", 1.0, 2.0], ["A", "x", "y"], ["B", "", ""]]
        self.assertEqual(cm.parse_grid_rows(rows, 384), {"A1": "x", "A2": "y"})


class TemplateTests(unittest.TestCase):
    def setUp(self):
        from plate_template import write_plate_template, GRID_TOP, GRID_LEFT
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "plate_map.xlsx"
        write_plate_template(self.path, 384)
        self.top, self.left = GRID_TOP, GRID_LEFT

    def tearDown(self):
        self._tmp.cleanup()

    def _put(self, book, sheet, well, value):
        book[sheet].cell(row=self.top + 1 + ord(well[0]) - ord("A"),
                         column=self.left + int(well[1:]), value=value)

    def test_the_sheets_the_importer_needs_are_named_exactly(self):
        from openpyxl import load_workbook
        names = load_workbook(self.path).sheetnames
        for required in ("Condition", "Condition 2", "Replicate"):
            self.assertIn(required, names)

    def test_the_replicate_grid_only_accepts_whole_numbers_of_one_or_more(self):
        from openpyxl import load_workbook
        rules = load_workbook(self.path)["Replicate"].data_validations.dataValidation
        self.assertEqual(len(rules), 1)
        self.assertEqual((rules[0].type, rules[0].operator, rules[0].formula1),
                         ("whole", "greaterThanOrEqual", "1"))
        self.assertEqual(str(rules[0].sqref), "B5:Y20")

    def test_the_check_sheet_has_a_formula_for_every_well(self):
        from openpyxl import load_workbook
        sheet = load_workbook(self.path)["Check"]
        formulas = [cell.value for row in sheet["B5:Y20"] for cell in row]
        self.assertEqual(len(formulas), 384)
        self.assertTrue(all(str(f).startswith("=IF(") for f in formulas))

    def test_a_filled_template_imports_exactly(self):
        from openpyxl import load_workbook
        book = load_workbook(self.path)
        expected = {}
        for replicate, column in enumerate((4, 5, 6), start=1):
            for row, condition, dose in (("B", "CAPS", ""), ("P", "WT", "50 uM")):
                well = f"{row}{column}"
                self._put(book, "Condition", well, condition)
                self._put(book, "Replicate", well, replicate)
                if dose:
                    self._put(book, "Condition 2", well, dose)
                expected[well] = (condition, dose, replicate)
        # The Example sheet is never read, however much is typed into it.
        book["Example"]["B6"] = "not a real condition"
        book.save(self.path)
        plate = cm.load_plate_map_xlsx(self.path)
        self.assertEqual({w: plate.entry(w) for w in plate.mapped_wells()}, expected)

    def test_every_bad_cell_is_reported_in_one_go(self):
        from openpyxl import load_workbook
        book = load_workbook(self.path)
        for well, value in (("B4", 1.5), ("B5", 0), ("B6", "abc")):
            self._put(book, "Condition", well, "CAPS")
            self._put(book, "Replicate", well, value)
        book.save(self.path)
        with self.assertRaises(em.HierarchyError) as caught:
            cm.load_plate_map_xlsx(self.path)
        message = str(caught.exception)
        self.assertIn("3 cell(s)", message)
        for well in ("B4", "B5", "B6"):
            self.assertIn(well, message)

    def test_a_workbook_without_a_condition_sheet_is_refused(self):
        from openpyxl import Workbook
        other = Path(self._tmp.name) / "other.xlsx"
        Workbook().save(other)
        with self.assertRaisesRegex(em.HierarchyError, "no 'Condition' sheet"):
            cm.load_plate_map_xlsx(other)

    def test_a_96_well_template_is_also_available(self):
        from openpyxl import load_workbook
        from plate_template import write_plate_template
        path = Path(self._tmp.name) / "plate_96.xlsx"
        write_plate_template(path, 96)
        sheet = load_workbook(path)["Condition"]
        self.assertEqual(sheet.cell(row=self.top, column=self.left + 12).value, 12)
        self.assertEqual(sheet.cell(row=self.top + 8, column=self.left).value, "H")


class CsvPlateMapTests(unittest.TestCase):
    def test_a_saved_plate_map_reimports_exactly(self):
        plate = _plate({"B4": ("CAPS", "10 uM", 1), "P24": ("WT", 3)})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plate.csv"
            cm.write_plate_map_csv(path, plate)
            restored = cm.load_plate_map_csv(path)
        self.assertEqual(restored.to_dict(), plate.to_dict())

    def test_common_header_spellings_are_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plate.csv"
            path.write_text("Well ID,Condition_1,Rep\nb04,CAPS,rep2\n", encoding="utf-8")
            plate = cm.load_plate_map_csv(path)
        self.assertEqual(plate.entry("B4"), ("CAPS", "", 2))

    def test_a_csv_without_the_needed_columns_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plate.csv"
            path.write_text("Sample,Value\nx,1\n", encoding="utf-8")
            with self.assertRaises(em.HierarchyError):
                cm.load_plate_map_csv(path)


class ScanTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_records_take_condition_and_replicate_from_the_plate_map(self):
        _touch(self.root, [f"{w}_01_1_{i}_RFP_001.tif" for w in ("B4", "B5") for i in (1, 12)])
        plate = _plate({"B4": ("CAPS", 1), "B5": ("CAPS", 2)})
        records, errors = cm.scan_cytation(self.root, plate)
        self.assertEqual(errors, [])
        by_name = {r.source_name: r for r in records}
        record = by_name["B4_01_1_12_RFP_001.tif"]
        self.assertEqual((record.condition, record.replicate, record.image_number,
                          record.wavelength, record.channel_index),
                         ("CAPS", 1, 12, "RFP", "1"))
        self.assertEqual(record.standardized_name, "CAPS_B4_rep1_12.tif")
        self.assertEqual(record.parse_source, "gen5")

    def test_the_well_is_always_in_the_saved_name(self):
        _touch(self.root, ["C7_01_1_3_RFP_001.tif"])
        records, _ = cm.scan_cytation(self.root, _plate({"C7": ("WT", 2)}))
        self.assertIn("_C7_", records[0].standardized_name)
        self.assertEqual(cm.well_of(records[0]), "C7")

    def test_technical_replicate_wells_do_not_collide(self):
        """Two wells sharing condition AND replicate must still get distinct names."""
        _touch(self.root, ["B4_01_1_1_RFP_001.tif", "B5_01_1_1_RFP_001.tif"])
        plate = _plate({"B4": ("CAPS", 1), "B5": ("CAPS", 1)})
        records, _ = cm.scan_cytation(self.root, plate)
        self.assertEqual(em.find_output_collisions(records), {})
        self.assertEqual(len({r.standardized_name for r in records}), 2)

    def test_constant_gen5_fields_add_no_level(self):
        _touch(self.root, [f"B4_01_1_{i}_RFP_001.tif" for i in (1, 2)])
        records, _ = cm.scan_cytation(self.root, _plate({"B4": ("CAPS", 1)}))
        for record in records:
            self.assertEqual(record.timepoint, em.NO_TIMEPOINT)
            self.assertIsNone(record.subsubcondition)
            self.assertIsNone(record.subsubsubcondition)

    def test_a_varying_time_point_becomes_the_time_point_level(self):
        _touch(self.root, ["B4_01_1_1_RFP_001.tif", "B4_01_1_1_RFP_002.tif"])
        records, _ = cm.scan_cytation(self.root, _plate({"B4": ("CAPS", 1)}))
        self.assertEqual(sorted(r.timepoint for r in records), ["T001", "T002"])
        self.assertEqual(em.find_output_collisions(records), {})

    def test_a_varying_read_step_becomes_a_level(self):
        _touch(self.root, ["B4_01_1_1_RFP_001.tif", "B4_02_1_1_RFP_001.tif"])
        records, _ = cm.scan_cytation(self.root, _plate({"B4": ("CAPS", 1)}))
        self.assertEqual(sorted(r.subsubcondition for r in records), ["R01", "R02"])
        self.assertEqual(em.find_output_collisions(records), {})

    def test_well_as_a_level_is_opt_in(self):
        _touch(self.root, ["B4_01_1_1_RFP_001.tif"])
        plate = _plate({"B4": ("CAPS", 1)})
        off, _ = cm.scan_cytation(self.root, plate, well_as_level=False)
        on, _ = cm.scan_cytation(self.root, plate, well_as_level=True)
        self.assertIsNone(off[0].subsubsubcondition)
        self.assertEqual(on[0].subsubsubcondition, "B4")
        # The saved name does not change: the well is already in it once.
        self.assertEqual(off[0].standardized_name, on[0].standardized_name)

    def test_unmapped_wells_and_unknown_channels_are_reported_not_dropped(self):
        _touch(self.root, ["B4_01_1_1_RFP_001.tif", "D1_01_1_1_RFP_001.tif",
                           "B4_01_1_1_TRITC_001.tif", "notes.tif"])
        records, errors = cm.scan_cytation(self.root, _plate({"B4": ("CAPS", 1)}))
        self.assertEqual(len(records), 1)
        reasons = " ".join(e["error"] for e in errors)
        self.assertIn("D1 has images but is not in the plate map", reasons)
        self.assertIn("TRITC", reasons)
        self.assertIn("not a Gen5 image name", reasons)
        self.assertEqual(len(errors), 3)

    def test_wells_with_images_includes_unmapped_ones(self):
        _touch(self.root, ["B4_01_1_1_RFP_001.tif", "D1_01_1_1_RFP_001.tif"])
        records, errors = cm.scan_cytation(self.root, _plate({"B4": ("CAPS", 1)}))
        self.assertEqual(cm.wells_with_images(records, errors, CHANNELS, 384), ["B4", "D1"])

    def test_thumbnails_are_skipped(self):
        _touch(self.root, ["B4_01_1_1_RFP_001.tif", "B4_01_1_1_RFP_001_thumb.tif"])
        records, errors = cm.scan_cytation(self.root, _plate({"B4": ("CAPS", 1)}))
        self.assertEqual((len(records), len(errors)), (1, 0))


class SeparationTests(unittest.TestCase):
    """The two naming systems must not reach into one another."""

    def test_the_confocal_module_never_imports_the_cytation_one(self):
        """Checked on imports, not text: its manifest docstring may name the system."""
        import ast
        tree = ast.parse((ROOT / "experiment_metadata.py").read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module or "")
        self.assertNotIn("cytation_metadata", imported)
        self.assertNotIn("plate_template", imported)

    def test_the_cytation_module_never_calls_the_confocal_grammar(self):
        source = (ROOT / "cytation_metadata.py").read_text(encoding="utf-8")
        for confocal in ("parse_experiment_file", "scan_experiment", "_parse_identifiers",
                         "folder_layer_values"):
            self.assertNotIn(confocal, source)

    def test_the_manifest_records_which_system_made_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            plate = _plate({"B4": ("CAPS", 1)})
            em.write_manifest(path, Path(tmp), ("Sub-condition", "Replicate"), [],
                              naming_system=cm.NAMING_CYTATION,
                              naming_settings={"plate_map": plate.to_dict(),
                                               "channels": list(CHANNELS)})
            payload = em.load_manifest(path)
        self.assertEqual(payload["naming_system"], "cytation5")
        self.assertEqual(cm.PlateMap.from_dict(payload["naming_settings"]["plate_map"]).entry("B4"),
                         ("CAPS", "", 1))

    def test_an_older_manifest_opens_as_confocal(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            em.write_manifest(path, Path(tmp), ("Sub-condition", "Replicate"), [])
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload.pop("naming_system")
            payload.pop("naming_settings")
            path.write_text(json.dumps(payload), encoding="utf-8")
            reloaded = em.load_manifest(path)
        self.assertEqual(reloaded["naming_system"], "confocal")

    def test_measurement_does_not_parse_raw_plate_filenames(self):
        """v6 dispatches by manifest mode; raw plate parsing stays in Step 1."""
        for name in ("measure_vesicles.py", "compute_ratio_summary.py"):
            self.assertNotIn("parse_cytation_filename", (ROOT / name).read_text(encoding="utf-8").casefold(),
                             name)


class EndToEndTests(unittest.TestCase):
    """A Cytation plate through the unmodified measurement and summary code.

    Two conditions. CAPS uses three independent replicate wells; WT uses two
    wells that share replicate 1 (technical wells of one preparation) plus a
    third well as replicate 2. The summary must therefore report 3 replicates
    for CAPS and 2 for WT - the plate map's meaning surviving Steps 4 and 6
    without either step knowing a plate map exists.
    """

    PLATE = {"B4": ("CAPS", 1), "B5": ("CAPS", 2), "B6": ("CAPS", 3),
             "C4": ("WT", 1), "C5": ("WT", 1), "C6": ("WT", 2)}

    def test_replicate_wells_reach_the_summary_as_replicates(self):
        import tifffile
        from synthetic import guv_field
        import measure_vesicles
        import compute_ratio_summary as crs

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            raw = tmp / "Raw"
            raw.mkdir()
            for index, well in enumerate(self.PLATE):
                for image in (1, 2):
                    signal, _labels = guv_field(noise=2.0, seed=index * 10 + image)
                    tifffile.imwrite(str(raw / f"{well}_01_1_{image}_RFP_001.tif"),
                                     signal.astype(np.float32))

            plate = _plate(self.PLATE)
            records, errors = cm.scan_cytation(raw, plate)
            self.assertEqual(errors, [])
            self.assertEqual(len(records), 12)

            # What Step 1's copy does: one file per record under its saved name,
            # the same name in the signal channel folder and for the mask.
            signal_dir = tmp / "Signal" / "RFP"
            mask_dir = tmp / "Masks"
            signal_dir.mkdir(parents=True)
            mask_dir.mkdir()
            for record in records:
                shutil.copy2(raw / record.source_relative, signal_dir / record.standardized_name)
                _signal, labels = guv_field()
                np.save(mask_dir / f"{record.standardized_stem}_cp_masks.npy",
                        labels.astype(np.int32))

            manifest = tmp / "experiment_manifest.json"
            em.write_manifest(manifest, raw, ("Sub-condition", "Replicate"), records,
                              "RFP", "RFP", signal_wavelengths=["RFP"],
                              folder_roles=[], level_names=cm.CYTATION_LEVEL_NAMES,
                              naming_system=cm.NAMING_CYTATION,
                              naming_settings={"plate_map": plate.to_dict()})

            # What Step 4 builds by default: one rule per branch, outputs copied.
            rules = []
            for key in em.branch_keys(records):
                condition, condition_2, timepoint, sub, sub2, sub3, replicate = key
                rules.append({
                    "condition": condition, "condition_2": condition_2,
                    "timepoint": timepoint, "subcondition": sub,
                    "subsubcondition": sub2, "subsubsubcondition": sub3,
                    "replicate": replicate, "include": True,
                    "output_condition": condition,
                    "output_condition_2": "" if condition_2 == em.NO_CONDITION_2 else condition_2,
                    "output_timepoint": "" if timepoint == em.NO_TIMEPOINT else timepoint,
                    "output_subcondition": "" if sub == em.NO_SUBCONDITION else sub,
                    "output_subsubcondition": sub2 or "",
                    "output_subsubsubcondition": sub3 or "",
                })
            plan = tmp / "analysis_plan.json"
            plan.write_text(json.dumps({
                "plan_version": measure_vesicles.PLAN_VERSION, "pool_replicates": True,
                "level_names": cm.CYTATION_LEVEL_NAMES, "rules": rules,
            }), encoding="utf-8")

            results = tmp / "Results"
            code = measure_vesicles.main(["--measurement-mode", "fluorescence", "--saturation-level", "65535",
                "--mask-dir", str(mask_dir), "--signal-dir", str(tmp / "Signal"),
                "--out-dir", str(results), "--micron-per-pixel", "0.233",
                "--metadata-manifest", str(manifest), "--analysis-plan", str(plan),
            ])
            self.assertEqual(code, 0)

            rows, _fields = crs.read_measurement_rows(results)
            self.assertEqual(len(rows), 12)          # one vesicle per image
            self.assertEqual({r["condition"] for r in rows}, {"CAPS", "WT"})
            self.assertEqual({r["signal_channel"] for r in rows}, {"RFP"})
            # Every row can be traced back to its well through the saved name.
            self.assertEqual({cm.well_of(em.ExperimentRecord(
                source_relative="", source_name="", condition="", condition_2="",
                timepoint="", subcondition="", subsubcondition=None,
                subsubsubcondition=None, replicate=1, image_number=1, wavelength="",
                channel_index="", standardized_stem=Path(r["image_file"]).stem,
                standardized_name="")) for r in rows}, set(self.PLATE))

            records_out, _per_image = crs.summarise(
                rows, "lumen_to_outside_ratio", 0.0, "above",
                False, [], [], "RFP")
            by_condition = {r["condition"]: r for r in records_out}
            self.assertEqual(by_condition["CAPS"]["n_replicates"], 3)
            self.assertEqual(by_condition["WT"]["n_replicates"], 2)
            self.assertEqual(by_condition["CAPS"]["n_analysed"], 6)
            self.assertEqual(by_condition["WT"]["n_analysed"], 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
