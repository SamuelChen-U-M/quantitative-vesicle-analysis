import tempfile
import unittest
from pathlib import Path

from experiment_metadata import (
    DEFAULT_LEVEL_NAMES,
    MANIFEST_VERSION,
    MAX_FOLDER_LAYERS,
    NO_CONDITION,
    NO_CONDITION_2,
    NO_SUBCONDITION,
    NO_TIMEPOINT,
    HierarchyError,
    branch_keys,
    describe_collisions,
    find_output_collisions,
    folder_depth,
    natural_key,
    natural_sorted,
    normalise_folder_roles,
    normalise_identifier_roles,
    normalise_level_names,
    normalise_shared_values,
    parse_experiment_file,
    safe_component,
    scan_experiment,
    load_manifest,
    write_manifest,
)


class NamingGrammarTests(unittest.TestCase):
    """The historical v4.3 grammar must be reproduced exactly."""

    def test_three_identifiers_with_period_and_hyphen(self):
        root = Path("data")
        record = parse_experiment_file(root / "EXP" / "3.3-5_w1561.tif", root)
        self.assertEqual(record.condition, "EXP")
        self.assertEqual(record.subcondition, NO_SUBCONDITION)
        self.assertEqual(record.subsubcondition, "3")
        self.assertIsNone(record.subsubsubcondition)
        self.assertEqual(record.replicate, 3)
        self.assertEqual(record.image_number, 5)
        self.assertEqual(record.wavelength, "561")
        self.assertEqual(record.standardized_name, "EXP_3_rep3_5.tif")

    def test_numbers_inside_subcondition_are_not_identifiers(self):
        root = Path("data")
        record = parse_experiment_file(root / "Cond2" / "Post.3.24hr_5_w2640.tif", root)
        self.assertEqual(record.condition, "Cond2")
        self.assertEqual(record.subcondition, "Post.3.24hr")
        self.assertIsNone(record.subsubcondition)
        self.assertEqual(record.replicate, 1)
        self.assertEqual(record.image_number, 5)
        self.assertEqual(record.standardized_name, "Cond2_Post.3.24hr_rep1_5.tif")

    def test_root_level_two_identifiers(self):
        root = Path("data")
        record = parse_experiment_file(root / "3-4_w2640.tif", root)
        self.assertEqual(record.condition, NO_CONDITION)
        self.assertEqual(record.subcondition, NO_SUBCONDITION)
        self.assertEqual(record.subsubcondition, "3")
        self.assertEqual(record.image_number, 4)

    def test_root_level_named_subcondition(self):
        root = Path("data")
        record = parse_experiment_file(root / "Initial_SUPER+CaCl2_4_w1640.tif", root)
        self.assertEqual(record.condition, NO_CONDITION)
        self.assertEqual(record.subcondition, "Initial_SUPER+CaCl2")
        self.assertEqual(record.wavelength, "640")
        self.assertEqual(
            record.standardized_name, "No condition_Initial_SUPER+CaCl2_rep1_4.tif"
        )

    def test_all_supported_wavelength_tokens(self):
        root = Path("data")
        for token, expected in (
            ("w1405", "405"), ("w2488", "488"), ("w1561", "561"),
            ("w2640", "640"), ("w3DIC", "DIC"),
        ):
            with self.subTest(token=token):
                record = parse_experiment_file(root / f"Sample_1_{token}.tif", root)
                self.assertEqual(record.wavelength, expected)

    def test_missing_wavelength_token_is_an_error(self):
        with self.assertRaises(HierarchyError):
            parse_experiment_file(Path("data/EXP/no_channel_1.tif"), Path("data"))

    def test_missing_identifiers_is_an_error(self):
        with self.assertRaises(HierarchyError):
            parse_experiment_file(Path("data/EXP/plain_w1488.tif"), Path("data"))


class IdentifierRoleTests(unittest.TestCase):
    def test_every_three_number_role_permutation(self):
        root = Path("data")
        name = root / "EXP" / "4-7-2_w1488.tif"
        cases = {
            ("sub_2", "Replicate"): ("4", None, 7),
            ("Replicate", "sub_2"): ("7", None, 4),
            ("sub_2", "sub_3"): ("4", "7", 1),
            ("sub_3", "sub_2"): ("7", "4", 1),
            ("Replicate", "sub_3"): (None, "7", 4),
            ("sub_3", "Replicate"): (None, "4", 7),
        }
        for roles, (sub_2, sub_3, replicate) in cases.items():
            with self.subTest(roles=roles):
                record = parse_experiment_file(name, root, roles)
                self.assertEqual(record.subsubcondition, sub_2)
                self.assertEqual(record.subsubsubcondition, sub_3)
                self.assertEqual(record.replicate, replicate)
                self.assertEqual(record.image_number, 2)

    def test_legacy_role_names_are_accepted(self):
        self.assertEqual(
            normalise_identifier_roles(("Sub-condition", "Replicate")),
            ("sub_2", "Replicate"),
        )

    def test_invalid_roles_fall_back_to_the_default(self):
        for roles in ((), ("Replicate",), ("Replicate", "Replicate"), ("x", "y")):
            with self.subTest(roles=roles):
                self.assertEqual(normalise_identifier_roles(roles), ("sub_2", "Replicate"))

    def test_unselected_replicate_defaults_to_one(self):
        record = parse_experiment_file(
            Path("data/EXP/4-7-2_w1488.tif"), Path("data"), ("sub_2", "sub_3")
        )
        self.assertEqual(record.replicate, 1)


class FolderRoleTests(unittest.TestCase):
    def test_subfolders_as_condition_use_the_shared_timepoint(self):
        record = parse_experiment_file(
            Path("data/EXP/3.3-5_w1561.tif"), Path("data"),
            folder_roles=["Condition 1"],
            shared_values={"Time-point": "Timepoint 1"},
        )
        self.assertEqual(record.condition, "EXP")
        self.assertEqual(record.timepoint, "Timepoint 1")
        # A constant time-point cannot disambiguate files, so it stays out of the name.
        self.assertEqual(record.standardized_name, "EXP_3_rep3_5.tif")

    def test_subfolders_as_timepoint_use_the_shared_condition(self):
        record = parse_experiment_file(
            Path("data/24hr/3.3-5_w1561.tif"), Path("data"),
            folder_roles=["Time-point"],
            shared_values={"Condition 1": "Heat shock"},
        )
        self.assertEqual(record.condition, "Heat shock")
        self.assertEqual(record.timepoint, "24hr")
        self.assertEqual(record.standardized_name, "Heat shock_24hr_3_rep3_5.tif")

    def test_missing_shared_value_falls_back_to_placeholders(self):
        record = parse_experiment_file(Path("data/1_w1488.tif"), Path("data"))
        self.assertEqual(record.condition, NO_CONDITION)
        self.assertEqual(record.condition_2, NO_CONDITION_2)
        self.assertEqual(record.timepoint, NO_TIMEPOINT)


class MultiLayerFolderTests(unittest.TestCase):
    """Two and three layers of subfolders, each carrying one hierarchy level."""

    ROOT = Path("Raw data")

    def _parse(self, relative, roles, shared=None):
        return parse_experiment_file(
            self.ROOT / relative, self.ROOT,
            folder_roles=roles, shared_values=shared,
        )

    def test_two_layers_split_condition_and_timepoint(self):
        record = self._parse(
            "CAPS_deltaCCS-SBP/2hr/3.3-5_w1561.tif",
            ["Condition 1", "Time-point"],
        )
        self.assertEqual(record.condition, "CAPS_deltaCCS-SBP")
        self.assertEqual(record.timepoint, "2hr")
        self.assertEqual(record.condition_2, NO_CONDITION_2)
        self.assertEqual(
            record.standardized_name, "CAPS_deltaCCS-SBP_2hr_3_rep3_5.tif"
        )

    def test_three_layers_fill_both_conditions_and_the_timepoint(self):
        record = self._parse(
            "CAPS/Batch2/2hr/3.3-5_w1561.tif",
            ["Condition 1", "Condition 2", "Time-point"],
        )
        self.assertEqual(record.condition, "CAPS")
        self.assertEqual(record.condition_2, "Batch2")
        self.assertEqual(record.timepoint, "2hr")
        self.assertEqual(record.standardized_name, "CAPS_Batch2_2hr_3_rep3_5.tif")

    def test_roles_are_assigned_outermost_first(self):
        """A layer order other than the default still reads the outer folder first."""
        record = self._parse(
            "2hr/CAPS/3.3-5_w1561.tif", ["Time-point", "Condition 1"],
        )
        self.assertEqual(record.timepoint, "2hr")
        self.assertEqual(record.condition, "CAPS")

    def test_a_shallower_file_leaves_the_deepest_role_unfilled(self):
        """Uneven depth must not shift every role one layer along."""
        record = self._parse(
            "CAPS/3.3-5_w1561.tif", ["Condition 1", "Time-point"],
        )
        self.assertEqual(record.condition, "CAPS")
        self.assertEqual(record.timepoint, NO_TIMEPOINT)

    def test_a_shared_value_fills_the_layer_a_file_is_missing(self):
        record = self._parse(
            "CAPS/3.3-5_w1561.tif", ["Condition 1", "Time-point"],
            {"Time-point": "0hr"},
        )
        self.assertEqual(record.condition, "CAPS")
        self.assertEqual(record.timepoint, "0hr")

    def test_folders_deeper_than_the_configured_layers_are_ignored(self):
        record = self._parse(
            "CAPS/2hr/extra/3.3-5_w1561.tif", ["Condition 1", "Time-point"],
        )
        self.assertEqual(record.condition, "CAPS")
        self.assertEqual(record.timepoint, "2hr")

    def test_roles_are_capped_at_three_distinct_layers(self):
        self.assertEqual(
            normalise_folder_roles(
                ["Condition 1", "Condition 1", "Time-point", "Condition 2"]
            ),
            ["Condition 1", "Time-point", "Condition 2"],
        )

    def test_an_explicit_empty_role_list_means_a_flat_folder(self):
        self.assertEqual(normalise_folder_roles([]), [])
        record = self._parse("3.3-5_w1561.tif", [], {"Condition 1": "CAPS"})
        self.assertEqual(record.condition, "CAPS")

    def test_a_legacy_shared_value_migrates_to_the_role_the_folders_left_open(self):
        self.assertEqual(
            normalise_shared_values(None, legacy_roles="Condition", legacy_value="2hr"),
            {"Time-point": "2hr"},
        )
        self.assertEqual(
            normalise_shared_values(
                None, legacy_roles="Time-point", legacy_value="Heat shock"
            ),
            {"Condition 1": "Heat shock"},
        )

    def test_folder_depth_reports_the_deepest_nesting_holding_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "CAPS" / "2hr").mkdir(parents=True)
            (root / "CAPS" / "2hr" / "1_w1488.tif").write_bytes(b"")
            (root / "CAPS" / "0_w1488.tif").write_bytes(b"")
            self.assertEqual(folder_depth(root), 2)

    def test_a_two_layer_tree_scans_and_round_trips_through_the_manifest(self):
        """The shape from the user's own data folder, end to end."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for condition in ("CAPS_deltaCCS-SBP", "CAPS_WT"):
                for timepoint in ("0hr", "2hr"):
                    folder = root / condition / timepoint
                    folder.mkdir(parents=True)
                    (folder / "3.3-5_w1561.tif").touch()

            self.assertEqual(folder_depth(root), 2)
            roles = ["Condition 1", "Time-point"]
            records, errors = scan_experiment(root, folder_roles=roles)
            self.assertEqual(errors, [])
            self.assertEqual(len(records), 4)
            self.assertEqual(
                {(r.condition, r.timepoint) for r in records},
                {("CAPS_deltaCCS-SBP", "0hr"), ("CAPS_deltaCCS-SBP", "2hr"),
                 ("CAPS_WT", "0hr"), ("CAPS_WT", "2hr")},
            )
            # Four distinct folders must not collide on one saved name.
            self.assertEqual(find_output_collisions(records), {})

            manifest = root / "experiment_manifest.json"
            write_manifest(manifest, root, ("sub_2", "Replicate"), records,
                           segmentation_wavelength="561", signal_wavelengths=["561"],
                           folder_roles=roles)
            payload = load_manifest(manifest)
            self.assertEqual(payload["folder_roles"], roles)
            self.assertEqual(
                {record["condition_2"] for record in payload["records"]},
                {NO_CONDITION_2},
            )
            # Step 4 keys on the full branch, so each folder is its own row.
            self.assertEqual(len(branch_keys(records)), 4)

    def test_folder_depth_is_capped_at_the_maximum(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            deep = root / "a" / "b" / "c" / "d"
            deep.mkdir(parents=True)
            (deep / "1_w1488.tif").write_bytes(b"")
            self.assertEqual(folder_depth(root), MAX_FOLDER_LAYERS)


class NaturalOrderTests(unittest.TestCase):
    def test_embedded_numbers_sort_numerically(self):
        self.assertEqual(
            natural_sorted(["10min", "5min", "45min", "2min"]),
            ["2min", "5min", "10min", "45min"],
        )

    def test_replicate_labels_sort_numerically(self):
        self.assertEqual(
            natural_sorted(["rep10", "rep2", "rep1"]), ["rep1", "rep2", "rep10"]
        )

    def test_alphabetical_values_are_case_insensitive(self):
        self.assertEqual(natural_sorted(["beta", "Alpha"]), ["Alpha", "beta"])

    def test_key_is_total_across_mixed_shapes(self):
        values = ["10", "a", "1b", "", "b2", "3"]
        self.assertEqual(len(natural_sorted(values)), len(values))

    def test_branch_keys_are_naturally_ordered(self):
        root = Path("data")
        records = [
            parse_experiment_file(root / f"{name}_w1488.tif", root)
            for name in ("t10_1", "t5_1", "t2_1")
        ]
        # branch_key() is (condition, condition_2, timepoint, subcondition, ...).
        ordered = [key[3] for key in branch_keys(records)]
        self.assertEqual(ordered, ["t2", "t5", "t10"])


class AlphanumericLevelTests(unittest.TestCase):
    def test_alphanumeric_sub_levels_are_opt_in(self):
        root = Path("data")
        path = root / "EXP" / "A-2_w1488.tif"

        # Strict grammar: only "2" is an identifier, so "A" is free text.
        strict = parse_experiment_file(path, root)
        self.assertEqual(strict.subcondition, "A")
        self.assertIsNone(strict.subsubcondition)
        self.assertEqual(strict.image_number, 2)

        # Opt-in grammar: "A" becomes a genuine sub_2 level value.
        relaxed = parse_experiment_file(path, root, allow_alphanumeric_levels=True)
        self.assertEqual(relaxed.subcondition, NO_SUBCONDITION)
        self.assertEqual(relaxed.subsubcondition, "A")
        self.assertEqual(relaxed.image_number, 2)

    def test_image_number_must_still_be_numeric(self):
        with self.assertRaises(HierarchyError):
            parse_experiment_file(
                Path("data/EXP/1-B_w1488.tif"), Path("data"),
                allow_alphanumeric_levels=True,
            )

    def test_strict_grammar_is_unchanged_by_default(self):
        record = parse_experiment_file(
            Path("data/Cond2/Post.3.24hr_5_w2640.tif"), Path("data")
        )
        self.assertEqual(record.subcondition, "Post.3.24hr")


class OverrideTests(unittest.TestCase):
    def test_override_relabels_a_parsed_file(self):
        record = parse_experiment_file(
            Path("data/EXP/3.3-5_w1561.tif"), Path("data"),
            overrides={"sub_2": "high salt", "condition": "Treated"},
        )
        self.assertEqual(record.condition, "Treated")
        self.assertEqual(record.subsubcondition, "high salt")
        self.assertEqual(record.parse_source, "filename+override")

    def test_override_rescues_an_unparseable_filename(self):
        record = parse_experiment_file(
            Path("data/EXP/hopeless name.tif"), Path("data"),
            overrides={"wavelength": "488", "image_number": 7, "replicate": 2},
        )
        self.assertEqual(record.wavelength, "488")
        self.assertEqual(record.image_number, 7)
        self.assertEqual(record.replicate, 2)
        self.assertEqual(record.parse_source, "override")
        self.assertEqual(record.standardized_name, "EXP_rep2_7.tif")

    def test_a_bad_file_no_longer_blocks_the_rest_of_the_scan(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            condition = root / "EXP"
            condition.mkdir()
            (condition / "1_w1488.tif").touch()
            (condition / "hopeless name.tif").touch()

            records, errors = scan_experiment(root)
            self.assertEqual(len(records), 1)
            self.assertEqual(len(errors), 1)

            rescued, errors = scan_experiment(
                root,
                overrides={"EXP/hopeless name.tif": {"wavelength": "488", "image_number": 2}},
            )
            self.assertEqual(len(rescued), 2)
            self.assertEqual(errors, [])


class CustomPatternTests(unittest.TestCase):
    def test_named_groups_drive_the_hierarchy(self):
        record = parse_experiment_file(
            Path("data/plate1/donorB-run3-img12_w1488.tif"), Path("data"),
            custom_pattern=r"donor(?P<sub_2>[A-Z])-run(?P<replicate>\d+)-img(?P<image_number>\d+)",
        )
        self.assertEqual(record.subsubcondition, "B")
        self.assertEqual(record.replicate, 3)
        self.assertEqual(record.image_number, 12)
        self.assertEqual(record.condition, "plate1")
        self.assertEqual(record.parse_source, "custom-pattern")

    def test_pattern_without_image_group_is_rejected(self):
        with self.assertRaises(HierarchyError):
            parse_experiment_file(
                Path("data/EXP/a1_w1488.tif"), Path("data"),
                custom_pattern=r"(?P<sub_2>[a-z])",
            )

    def test_invalid_regex_is_reported_not_raised_raw(self):
        with self.assertRaises(HierarchyError):
            parse_experiment_file(
                Path("data/EXP/a1_w1488.tif"), Path("data"), custom_pattern=r"(?P<image_number>\d+",
            )


class CollisionTests(unittest.TestCase):
    def test_scan_reports_invalid_files_and_collisions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            condition = root / "EXP"
            condition.mkdir()
            (condition / "1-2_w1488.tif").touch()
            (condition / "1.2_w1488.tif").touch()
            (condition / "bad_name.tif").touch()
            records, errors = scan_experiment(root)
            self.assertEqual(len(records), 2)
            self.assertEqual(len(errors), 1)
            collisions = find_output_collisions(records)
            self.assertTrue(collisions)

    def test_collision_message_names_the_offending_sources(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            condition = root / "EXP"
            condition.mkdir()
            (condition / "1-2_w1488.tif").touch()
            (condition / "1.2_w1488.tif").touch()
            records, _ = scan_experiment(root)
            description = describe_collisions(find_output_collisions(records))
            self.assertIn("1-2_w1488.tif", description)
            self.assertIn("1.2_w1488.tif", description)

    def test_same_name_in_different_wavelengths_is_not_a_collision(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            condition = root / "EXP"
            condition.mkdir()
            (condition / "1-2_w1488.tif").touch()
            (condition / "1-2_w2561.tif").touch()
            records, _ = scan_experiment(root)
            self.assertEqual(find_output_collisions(records), {})


class SafeComponentTests(unittest.TestCase):
    def test_windows_reserved_names_are_escaped(self):
        for name in ("CON", "com1", "LPT9", "NUL"):
            with self.subTest(name=name):
                self.assertTrue(safe_component(name).startswith("_"))

    def test_separators_are_replaced_and_whitespace_collapsed(self):
        self.assertEqual(safe_component("a/b\\c   d"), "a_b_c d")

    def test_empty_component_becomes_unknown(self):
        self.assertEqual(safe_component("  ..  "), "Unknown")


class LevelNameTests(unittest.TestCase):
    def test_defaults_fill_in_missing_entries(self):
        names = normalise_level_names({"sub_2": "Donor"})
        self.assertEqual(names["sub_2"], "Donor")
        self.assertEqual(names["condition"], DEFAULT_LEVEL_NAMES["condition"])

    def test_blank_and_unknown_keys_are_ignored(self):
        names = normalise_level_names({"sub_2": "   ", "nonsense": "x"})
        self.assertEqual(names["sub_2"], DEFAULT_LEVEL_NAMES["sub_2"])
        self.assertNotIn("nonsense", names)


class ManifestTests(unittest.TestCase):
    def test_manifest_round_trips_multiple_signal_channels(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest = root / "experiment_manifest.json"
            write_manifest(
                manifest, root, ("Sub-condition", "Replicate"), [],
                segmentation_wavelength="488",
                signal_wavelengths=["405", "488", "640"],
                folder_roles=["Time-point"],
                shared_values={"Condition 1": "Heat shock"},
                level_names={"sub_2": "Donor"},
            )
            payload = load_manifest(manifest)
            self.assertEqual(payload["manifest_version"], MANIFEST_VERSION)
            self.assertEqual(payload["signal_wavelength"], "405")
            self.assertEqual(payload["signal_wavelengths"], ["405", "488", "640"])
            self.assertEqual(payload["folder_roles"], ["Time-point"])
            self.assertEqual(payload["shared_values"], {"Condition 1": "Heat shock"})
            self.assertEqual(payload["level_names"]["sub_2"], "Donor")
            self.assertEqual(payload["identifier_roles"], ["sub_2", "Replicate"])

    def test_records_round_trip_through_the_manifest(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            condition = root / "EXP"
            condition.mkdir()
            (condition / "3.3-5_w1561.tif").touch()
            records, _ = scan_experiment(root)
            manifest = root / "experiment_manifest.json"
            write_manifest(manifest, root, ("sub_2", "Replicate"), records,
                           segmentation_wavelength="561", signal_wavelengths=["561"])
            payload = load_manifest(manifest)
            stored = payload["records"][0]
            self.assertEqual(stored["subsubcondition"], "3")
            self.assertEqual(stored["replicate"], 3)
            self.assertEqual(stored["timepoint"], NO_TIMEPOINT)

    def test_version_two_manifest_is_upgraded_in_memory(self):
        import json

        with tempfile.TemporaryDirectory() as temp_dir:
            manifest = Path(temp_dir) / "experiment_manifest.json"
            manifest.write_text(json.dumps({
                "manifest_version": 2,
                "source_root": temp_dir,
                "identifier_roles": ["Sub-condition", "Replicate"],
                "signal_wavelength": "561",
                "records": [{
                    "source_relative": "EXP/3.3-5_w1561.tif",
                    "source_name": "3.3-5_w1561.tif",
                    "condition": "EXP",
                    "subcondition": "No sub-condition",
                    "subsubcondition": 3,
                    "replicate": 3,
                    "image_number": 5,
                    "wavelength": "561",
                    "channel_index": "1",
                    "standardized_stem": "EXP_3_rep3_5",
                    "standardized_name": "EXP_3_rep3_5.tif",
                }],
            }), encoding="utf-8")
            payload = load_manifest(manifest)
            record = payload["records"][0]
            self.assertEqual(record["timepoint"], NO_TIMEPOINT)
            self.assertEqual(record["condition_2"], NO_CONDITION_2)
            self.assertIsNone(record["subsubsubcondition"])
            self.assertEqual(record["subsubcondition"], "3")
            self.assertEqual(payload["identifier_roles"], ["sub_2", "Replicate"])
            # The old scalar role becomes a one-layer list under the new names.
            self.assertEqual(payload["folder_roles"], ["Condition 1"])

    def test_unsupported_manifest_version_is_rejected(self):
        import json

        with tempfile.TemporaryDirectory() as temp_dir:
            manifest = Path(temp_dir) / "m.json"
            manifest.write_text(json.dumps({"manifest_version": 99, "records": []}))
            with self.assertRaises(ValueError):
                load_manifest(manifest)


if __name__ == "__main__":
    unittest.main()
