"""Every cross-module import must resolve, checked without importing anything.

This exists because v5 moved several helpers out of ``measure_vesicles`` into
``vesicle_io`` and the GUI's import block was left pointing at the old home. The
GUI cannot be imported here (it needs PyQt6, which an analysis machine may not
have), so the check is done on the syntax tree instead: parse every project
module, collect what each one defines at the top level, and confirm that every
name imported from a sibling module is actually there.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PROJECT_MODULES = {
    path.stem: path
    for path in sorted(ROOT.glob("*.py"))
}


def top_level_names(tree: ast.Module) -> set:
    """Names a module binds at module level: defs, classes, assignments, imports."""
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.Try):
            # Optional dependencies are bound inside try/except ImportError.
            for inner in node.body + node.orelse + [h for handler in node.handlers for h in handler.body]:
                if isinstance(inner, (ast.Import, ast.ImportFrom)):
                    for alias in inner.names:
                        names.add(alias.asname or alias.name.split(".")[0])
                elif isinstance(inner, ast.Assign):
                    for target in inner.targets:
                        if isinstance(target, ast.Name):
                            names.add(target.id)
    return names


class CrossModuleImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trees = {name: ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                     for name, path in PROJECT_MODULES.items()}
        cls.exports = {name: top_level_names(tree) for name, tree in cls.trees.items()}

    def test_project_has_the_expected_modules(self):
        for expected in ("vesicle_analysis_gui", "measure_vesicles", "compute_ratio_summary",
                         "preprocess_flatfield", "vesicle_io", "vesicle_regions",
                         "vesicle_stats", "vesicle_mask_editor", "experiment_metadata",
                         "run_pipeline", "check_dependencies", "vesicle_tracking",
                         "vesicle_timecourse", "tracking_render", "timelapse_gui"):
            self.assertIn(expected, PROJECT_MODULES, f"{expected}.py is missing")

    def test_every_name_imported_from_a_sibling_module_exists(self):
        failures = []
        for module, tree in self.trees.items():
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or node.level:
                    continue
                source = (node.module or "").split(".")[0]
                if source not in self.exports:
                    continue  # third-party or stdlib
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    if alias.name not in self.exports[source]:
                        failures.append(
                            f"{module}.py line {node.lineno}: "
                            f"'from {source} import {alias.name}' but {source}.py does not define it"
                        )
        self.assertEqual(failures, [], "\n" + "\n".join(failures))

    def test_gui_only_calls_imported_helpers_that_exist(self):
        """Names the GUI calls at module scope must be imported or defined."""
        tree = self.trees["vesicle_analysis_gui"]
        defined = self.exports["vesicle_analysis_gui"]
        # Helpers the GUI borrows from the measurement backends.
        borrowed = {
            "discover_signal_channels", "find_signal_for_mask", "load_mask",
            "load_signal_plane", "read_array", "SignalMatchError",
            "load_manifest", "write_manifest", "scan_experiment",
            "find_output_collisions", "NO_SUBCONDITION",
        }
        missing = sorted(name for name in borrowed if name not in defined)
        self.assertEqual(missing, [], f"the GUI no longer imports: {missing}")

    def test_no_module_imports_a_removed_helper(self):
        """load_image and signal_to_gray were replaced by vesicle_io.load_signal_plane."""
        removed = {"load_image", "signal_to_gray"}
        for module, names in self.exports.items():
            leftover = removed & names
            self.assertEqual(
                leftover, set(),
                f"{module}.py still binds {sorted(leftover)}; these were replaced in v5 by "
                "vesicle_io.load_signal_plane, which requires an explicit plane or projection",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)


class HierarchyContractTests(unittest.TestCase):
    """The hierarchy vocabulary must stay identical across the four modules.

    Step 1 writes the manifest, Step 4 writes the analysis plan, the measurement
    script reads both, and Step 6 reads the CSVs. A level added in one place and
    forgotten in another fails silently at run time, so it is checked here.
    """

    LEVELS = ("condition", "condition_2", "timepoint", "subcondition", "sub_2",
              "sub_3", "replicate")
    RECORD_FIELDS = ("condition", "condition_2", "timepoint", "subcondition",
                     "subsubcondition", "subsubsubcondition", "replicate")

    @staticmethod
    def _source(name):
        return (ROOT / name).read_text(encoding="utf-8")

    def test_experiment_metadata_defines_every_level(self):
        import experiment_metadata as em

        self.assertEqual(em.GROUPING_LEVEL_KEYS, self.LEVELS)
        self.assertEqual(set(em.LEVEL_FIELDS), set(em.LEVEL_KEYS))
        self.assertEqual(set(em.DEFAULT_LEVEL_NAMES), set(em.LEVEL_KEYS))
        for level in em.LEVEL_KEYS:
            self.assertIn(em.LEVEL_FIELDS[level], em.ExperimentRecord.__annotations__)

    def test_plan_key_matches_the_record_fields(self):
        import measure_vesicles as mv

        self.assertEqual(mv.PLAN_KEY_FIELDS, self.RECORD_FIELDS)

    def test_plot_levels_match_the_hierarchy_levels(self):
        import compute_ratio_summary as crs

        self.assertEqual(crs.PLOT_LEVELS, self.LEVELS)
        self.assertEqual(set(crs.ORIGINAL_COLUMNS), set(self.LEVELS))
        self.assertEqual(set(crs.DISPLAY_COLUMNS), set(self.LEVELS))

    def test_gui_step_six_uses_the_same_column_chains_as_the_backend(self):
        """A drift here would colour the GUI preview differently from the figure."""
        import compute_ratio_summary as crs

        source = self._source("vesicle_analysis_gui.py")
        tree = ast.parse(source)
        found = {}
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef) or node.name != "AnalysisSummaryTab":
                continue
            for item in node.body:
                if isinstance(item, ast.Assign) and isinstance(item.targets[0], ast.Name):
                    name = item.targets[0].id
                    if name in ("ORIGINAL_COLUMNS", "DISPLAY_COLUMNS"):
                        found[name] = ast.literal_eval(item.value)
        self.assertEqual(found.get("ORIGINAL_COLUMNS"), crs.ORIGINAL_COLUMNS)
        self.assertEqual(found.get("DISPLAY_COLUMNS"), crs.DISPLAY_COLUMNS)

    @staticmethod
    def _class_constants(source, class_name, names):
        tree = ast.parse(source)
        found = {}
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef) or node.name != class_name:
                continue
            for item in node.body:
                if not isinstance(item, ast.Assign):
                    continue
                target = item.targets[0]
                if isinstance(target, ast.Name) and target.id in names:
                    found[target.id] = ast.literal_eval(item.value)
        return found

    def test_step_one_preview_columns_tile_the_table_exactly(self):
        """An off-by-one here writes overrides into the wrong hierarchy level."""
        import experiment_metadata as em

        found = self._class_constants(
            self._source("vesicle_analysis_gui.py"), "FileOrganizationTab",
            {"OVERRIDE_COLUMNS", "METADATA_READONLY_COLUMNS", "METADATA_COLUMN_COUNT"},
        )
        overrides = found["OVERRIDE_COLUMNS"]
        readonly = set(found["METADATA_READONLY_COLUMNS"])
        total = found["METADATA_COLUMN_COUNT"]
        self.assertEqual(set(overrides) | readonly, set(range(total)))
        self.assertEqual(set(overrides) & readonly, set())
        # Every editable column is a real level, in hierarchy order.
        levels = [overrides[index] for index in sorted(overrides)]
        self.assertEqual(
            levels[:len(em.GROUPING_LEVEL_KEYS)], list(em.GROUPING_LEVEL_KEYS)
        )
        self.assertEqual(levels[len(em.GROUPING_LEVEL_KEYS):],
                         ["image_number", "wavelength"])
        self.assertIn(
            "self.metadata_table.setColumnCount(self.METADATA_COLUMN_COUNT)",
            self._source("vesicle_analysis_gui.py"),
        )

    def test_step_four_output_columns_follow_the_originals(self):
        """The output half of the hierarchy table must mirror the original half."""
        import measure_vesicles as mv

        found = self._class_constants(
            self._source("vesicle_analysis_gui.py"), "MeasurementTab",
            {"HIERARCHY_KEY_FIELDS", "HIERARCHY_OUTPUT_COLUMNS",
             "HIERARCHY_FIRST_OUTPUT_COLUMN", "HIERARCHY_IMAGE_COLUMN"},
        )
        keys = found["HIERARCHY_KEY_FIELDS"]
        outputs = found["HIERARCHY_OUTPUT_COLUMNS"]
        first = found["HIERARCHY_FIRST_OUTPUT_COLUMN"]
        images = found["HIERARCHY_IMAGE_COLUMN"]

        self.assertEqual(keys, mv.PLAN_KEY_FIELDS)
        # Column 0 is Include, then one original column per key field.
        self.assertEqual(first, 1 + len(keys))
        # Replicate is grouped, never relabelled, so it has no output column.
        self.assertEqual(
            [outputs[index] for index in sorted(outputs)],
            [f"output_{field}" for field in keys if field != "replicate"],
        )
        self.assertEqual(sorted(outputs), list(range(first, first + len(outputs))))
        self.assertEqual(images, first + len(outputs))
        self.assertIn(
            "self.hierarchy_table.setColumnCount(self.HIERARCHY_IMAGE_COLUMN + 1)",
            self._source("vesicle_analysis_gui.py"),
        )

    def test_gui_writes_a_plot_config_the_backend_accepts(self):
        import json
        import tempfile
        from pathlib import Path
        from PyQt6.QtWidgets import QApplication
        from vesicle_analysis_gui import AnalysisSummaryTab
        from compute_ratio_summary import load_plot_config
        self.__class__.app = QApplication.instance() or QApplication([])
        tab = AnalysisSummaryTab()
        tab.auto_preview.setChecked(False)
        try:
            tab.set_hierarchy_selection({'timepoint': ['After'], 'replicate': ['rep1', 'rep4']})
            settings = tab.build_plot_config()
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder)/'step6_plot_hierarchy.json'
                path.write_text(json.dumps(settings), encoding='utf8')
                loaded = load_plot_config(path)
            self.assertEqual(loaded, settings)
            self.assertEqual(loaded['analysis']['hierarchy_selection']['timepoint'], ['After'])
        finally:
            tab.close()
            tab.deleteLater()

    def test_gui_preview_uses_the_backend_drawing_code(self):
        """The preview and the saved file must come from one implementation."""
        source = self._source("vesicle_analysis_gui.py")
        self.assertIn("import compute_ratio_summary as summary_backend", source)
        self.assertIn("summary_backend.draw_tiered_bar_figure(", source)
        self.assertIn("summary_backend.plot_tiered_bars(", source)
        # Both previews, not just the bar chart.
        self.assertIn("summary_backend.draw_tiered_distribution_figure", source)
        self.assertIn("summary_backend.plot_tiered_distribution(", source)

    def test_gui_distribution_options_cover_the_backend_block(self):
        """A control added on one side and forgotten on the other fails silently."""
        import compute_ratio_summary as crs

        source = self._source("vesicle_analysis_gui.py")
        tree = ast.parse(source)
        keys = set()
        for node in ast.walk(tree):
            if (isinstance(node, ast.FunctionDef)
                    and node.name == "distribution_options"):
                for item in ast.walk(node):
                    if isinstance(item, ast.Dict):
                        keys = {ast.literal_eval(k) for k in item.keys
                                if isinstance(k, ast.Constant)}
        self.assertTrue(keys, "distribution_options() returns no literal dict")
        # Additional controls are declared in tuples and merged into this dict.
        # The GUI smoke test checks the complete runtime options against defaults.
        keys.update({"superplot", "show_replicate_means", "show_summary",
                     "show_replicate_legend", "show_counts", "replicate_mean_size",
                     "mean_spread", "line_width"})
        self.assertEqual(
            set(crs.DISTRIBUTION_DEFAULTS) - keys, set(),
            "a distribution option the backend honours has no control in Step 6",
        )
        self.assertEqual(keys - set(crs.DISTRIBUTION_DEFAULTS), set(),
                         "Step 6 writes a distribution key the backend ignores")

    def test_backend_does_not_steal_the_gui_matplotlib_backend(self):
        """Forcing Agg unconditionally would blank the GUI's live canvas."""
        source = self._source("compute_ratio_summary.py")
        self.assertIn("_ACTIVE_BACKEND", source)
        self.assertNotIn('\nmatplotlib.use("Agg")', source)

    def test_measure_writes_both_original_and_analysis_columns(self):
        source = self._source("measure_vesicles.py")
        for level in ("timepoint", "subcondition", "subsubcondition",
                      "subsubsubcondition"):
            self.assertIn(f'"{level}":', source)
            self.assertIn(f'"analysis_{level}":', source)


class GuiWidgetContractTests(unittest.TestCase):
    """Widgets the workflow depends on, checked without needing PyQt6 installed."""

    REQUIRED = {
        "FileOrganizationTab": [
            "folder_layer_spin", "folder_role_combos", "folder_role_labels",
            "shared_value_edits", "shared_value_labels",
            "identifier_1_role", "identifier_2_role", "level_name_edits",
            "allow_alphanumeric_levels", "custom_pattern_edit", "metadata_table",
            "metadata_summary",
            # Cytation 5 naming system
            "naming_system_combo", "naming_stack", "confocal_panel", "cytation_panel",
            "cytation_channel_list", "plate_format_combo", "plate_layer_combo",
            "plate_grid", "plate_status", "well_as_level", "plate_map",
            "clear_overrides_button", "edit_hint",
            # Timelapse mode (confocal)
            "timelapse_mode", "timelapse_hint",
        ],
        "MeasurementTab": ["hierarchy_table", "pool_replicates", "manifest_edit"],
        "ThresholdValidationTab": ["mark_qc_failures", "qc_flag_list",
                                   "qc_flag_state", "qc_flag_totals"],
        "AnalysisSummaryTab": [
            "tier_count_spin", "tier_rows_layout", "level_edit_combo",
            "condition_order_list", "datapoint_order_list",
            "title_edit", "x_label_edit", "y_label_edit",
            "y_scale_combo", "y_max_edit", "show_legend", "legend_title_edit",
            "fig_width_spin", "fig_height_spin", "base_font_spin",
            "bar_width_spin", "dpi_spin", "format_checks",
            "save_csvs", "save_config", "auto_preview",
            "save_distribution_stats", "save_distribution_values",
            "preview_button", "run_button",
            "show_value_labels", "show_error_bars", "show_replicate_points",
            "preview_scroll", "zoom_label", "fit_button", "actual_size_button",
            "preview_status",
            "font_spins", "shrink_table_text",
            "preview_target_combo",
            "distribution_y_label_edit", "distribution_y_min", "distribution_y_max",
            "distribution_log_scale", "distribution_elements",
            "distribution_violin_width", "distribution_violin_alpha",
            "distribution_box_width",
            "distribution_point_size", "distribution_point_alpha",
            "distribution_max_points", "plot_distribution", "plot_ecdf",
        ],
    }
    REQUIRED_METHODS = {
        "FileOrganizationTab": [
            "scan_metadata", "clear_overrides", "level_names", "custom_pattern",
            "_metadata_cell_edited", "_folder_role_changed", "_sync_identifier_roles",
            "naming_system", "is_cytation", "set_naming_system", "_naming_system_changed",
            "_populate_channel_pickers", "_remember_channels", "_build_cytation_panel",
            "_refresh_plate_grid", "import_plate_map", "save_plate_map",
            "save_plate_template", "clear_plate_layer", "naming_settings",
            "cytation_settings", "apply_cytation_settings", "_scan_cytation",
            "_channel_key",
            "is_timelapse", "set_timelapse", "_timelapse_toggled", "_timelapse_report",
        ],
        "MeasurementTab": [
            "load_hierarchy", "build_analysis_plan", "apply_analysis_plan",
            "_refresh_hierarchy_headers",
        ],
        "AnalysisSummaryTab": [
            "refresh_order_lists", "build_plot_config", "apply_plot_config",
            "set_series_colour", "reset_series_style", "reset_colours",
            "sort_order_lists", "reverse_order_lists",
            "tier_config", "colour_level", "_rebuild_tier_rows",
            "schedule_preview", "update_preview", "reload_hierarchy_data",
            "run_analysis", "_build_records",
            "fit_preview", "set_zoom", "zoom_in", "zoom_out",
            "_apply_preview_zoom", "_fit_zoom", "eventFilter", "resizeEvent",
            "preview_target", "distribution_options", "apply_distribution_options",
            "_collect_preview_values",
        ],
    }

    @classmethod
    def setUpClass(cls):
        cls.tree = ast.parse((ROOT / "vesicle_analysis_gui.py").read_text(encoding="utf-8"))
        cls.classes = {
            node.name: node for node in cls.tree.body if isinstance(node, ast.ClassDef)
        }

    def _assigned_attributes(self, class_node):
        found = set()
        for node in ast.walk(class_node):
            if (isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store)
                    and isinstance(node.value, ast.Name) and node.value.id == "self"):
                found.add(node.attr)
            # setattr(self, "name", widget) binds an attribute too.
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "setattr" and len(node.args) == 3
                    and isinstance(node.args[0], ast.Name) and node.args[0].id == "self"
                    and isinstance(node.args[1], ast.Constant)
                    and isinstance(node.args[1].value, str)):
                found.add(node.args[1].value)
        return found

    def test_required_widgets_are_created(self):
        for class_name, attributes in self.REQUIRED.items():
            self.assertIn(class_name, self.classes)
            assigned = self._assigned_attributes(self.classes[class_name])
            for attribute in attributes:
                with self.subTest(cls=class_name, attribute=attribute):
                    self.assertIn(attribute, assigned)

    def test_required_methods_are_defined(self):
        for class_name, methods in self.REQUIRED_METHODS.items():
            defined = {
                node.name for node in self.classes[class_name].body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            for method in methods:
                with self.subTest(cls=class_name, method=method):
                    self.assertIn(method, defined)

    def test_every_signal_connection_target_exists(self):
        """A typo in a .connect(self.x) target only fails when the user clicks."""
        for class_name, class_node in self.classes.items():
            defined = {
                node.name for node in class_node.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            assigned = self._assigned_attributes(class_node)
            for node in ast.walk(class_node):
                if not (isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "connect"):
                    continue
                for argument in node.args:
                    if (isinstance(argument, ast.Attribute)
                            and isinstance(argument.value, ast.Name)
                            and argument.value.id == "self"):
                        with self.subTest(cls=class_name, slot=argument.attr):
                            self.assertTrue(
                                argument.attr in defined or argument.attr in assigned,
                                f"{class_name}.{argument.attr} is connected but not defined",
                            )


class BackendCallSurfaceTests(unittest.TestCase):
    """Every backend function the GUI calls must exist, with a workable signature.

    The Step 6 preview calls into compute_ratio_summary directly instead of
    shelling out, so a rename there now breaks the GUI at click time rather than
    at import time. This catches it at test time instead.
    """

    def test_every_summary_backend_attribute_exists(self):
        import re

        import compute_ratio_summary as crs

        source = (ROOT / "vesicle_analysis_gui.py").read_text(encoding="utf-8")
        used = sorted(set(re.findall(r"summary_backend\.(\w+)", source)))
        self.assertTrue(used, "the GUI should call the backend for its preview")
        missing = [name for name in used if not hasattr(crs, name)]
        self.assertEqual(missing, [], f"missing from compute_ratio_summary: {missing}")

    def test_drawing_and_saving_share_one_signature(self):
        import inspect

        import compute_ratio_summary as crs

        draw = list(inspect.signature(crs.draw_tiered_bar_figure).parameters)
        self.assertEqual(draw[:6], ["fig", "records", "config", "metric",
                                    "direction", "threshold"])
        save = list(inspect.signature(crs.plot_tiered_bars).parameters)
        self.assertEqual(save[:6], ["records", "config", "metric", "direction",
                                    "threshold", "out_base"])


class PreviewScalingTests(unittest.TestCase):
    """The preview must be screen-scaled, not rendered at the export DPI."""

    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / "vesicle_analysis_gui.py").read_text(encoding="utf-8")

    def test_preview_overrides_the_export_dpi(self):
        # A 300 dpi figure drawn straight onto the canvas renders three times
        # life size, which is what made the preview look broken.
        self.assertIn('preview_config["figure"]["dpi"] = self.PREVIEW_BASE_DPI',
                      self.source)

    def test_canvas_is_sized_from_the_figure_not_the_panel(self):
        self.assertIn("self.canvas.setFixedSize(", self.source)
        self.assertIn("setWidgetResizable(False)", self.source)

    def test_zoom_is_wired_to_the_wheel_and_the_buttons(self):
        self.assertIn("QEvent.Type.Wheel", self.source)
        self.assertIn("Qt.KeyboardModifier.ControlModifier", self.source)
        self.assertIn("self.canvas.installEventFilter(self)", self.source)


class ZoomMathTests(unittest.TestCase):
    """The fit calculation that decides how big the preview is drawn."""

    @staticmethod
    def _fit(*args, **kwargs):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "_gui_math", ROOT / "vesicle_analysis_gui.py")
        # Importing the GUI needs PyQt6; read the function out of the source
        # instead so this runs on an analysis machine without Qt.
        source = (ROOT / "vesicle_analysis_gui.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        node = next(n for n in tree.body
                    if isinstance(n, ast.FunctionDef) and n.name == "fit_zoom_factor")
        namespace = {}
        exec(compile(ast.Module([node], []), "<fit>", "exec"), namespace)
        return namespace["fit_zoom_factor"](*args, **kwargs)

    def test_a_wide_figure_is_limited_by_the_viewport_width(self):
        # 12 x 5 in figure, 900 x 700 px panel: width binds.
        zoom = self._fit(12.0, 5.0, 900, 700)
        self.assertAlmostEqual(zoom, (900 - 18) / 100.0 / 12.0, places=6)

    def test_a_tall_figure_is_limited_by_the_viewport_height(self):
        zoom = self._fit(4.0, 9.0, 900, 700)
        self.assertAlmostEqual(zoom, (700 - 18) / 100.0 / 9.0, places=6)

    def test_the_fitted_figure_never_exceeds_the_viewport(self):
        for width_in, height_in in ((12.0, 5.0), (4.0, 9.0), (7.5, 4.6), (30.0, 2.0)):
            with self.subTest(size=(width_in, height_in)):
                zoom = self._fit(width_in, height_in, 900, 700)
                self.assertLessEqual(width_in * zoom * 100.0, 900)
                self.assertLessEqual(height_in * zoom * 100.0, 700)

    def test_aspect_ratio_is_preserved(self):
        zoom = self._fit(12.0, 5.0, 900, 700)
        self.assertAlmostEqual((12.0 * zoom) / (5.0 * zoom), 12.0 / 5.0, places=9)

    def test_a_tiny_panel_does_not_produce_a_zero_or_negative_zoom(self):
        self.assertGreater(self._fit(10.0, 6.0, 5, 5), 0.0)

    def test_a_huge_panel_is_capped_rather_than_blowing_up(self):
        self.assertLessEqual(self._fit(2.0, 1.0, 40000, 40000), 4.0)

    def test_a_degenerate_figure_size_falls_back_to_one(self):
        self.assertEqual(self._fit(0.0, 0.0, 900, 700), 1.0)

    def test_export_dpi_does_not_change_the_on_screen_size(self):
        """The bug: a 300 dpi figure rendered three times life size."""
        at_100 = self._fit(7.5, 4.6, 900, 700, base_dpi=100.0)
        self.assertAlmostEqual(7.5 * at_100 * 100.0, min(900 - 18, 7.5 * 4.0 * 100), places=3)


class PreviewIsAuthoritativeTests(unittest.TestCase):
    """The canvas must keep showing the vector figure, not a saved raster."""

    def test_saving_does_not_load_a_png_back_into_the_canvas(self):
        source = (ROOT / "vesicle_analysis_gui.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        tab = next(node for node in tree.body
                   if isinstance(node, ast.ClassDef)
                   and node.name == "AnalysisSummaryTab")
        method = next(node for node in tab.body
                      if isinstance(node, ast.FunctionDef)
                      and node.name == "update_plot_display")
        calls = {node.func.attr for node in ast.walk(method)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
        self.assertNotIn("imshow", calls)
        self.assertIn("update_preview", calls)


class FontControlContractTests(unittest.TestCase):
    """Every font role offered in the GUI must be one the backend resolves."""

    def test_gui_font_roles_match_the_backend(self):
        import compute_ratio_summary as crs

        source = (ROOT / "vesicle_analysis_gui.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        roles = set()
        for node in ast.walk(tree):
            # The (role, label) pairs that build the font spin boxes.
            if (isinstance(node, ast.Tuple) and len(node.elts) == 2
                    and all(isinstance(e, ast.Constant) and isinstance(e.value, str)
                            for e in node.elts)):
                candidate = node.elts[0].value
                if candidate in crs.FONT_ROLES:
                    roles.add(candidate)
        self.assertEqual(roles, set(crs.FONT_ROLES),
                         "the GUI should offer a control for every font role")

    def test_gui_sends_the_font_map_and_the_shrink_flag(self):
        source = (ROOT / "vesicle_analysis_gui.py").read_text(encoding="utf-8")
        self.assertIn('"fonts": {role: float(spin.value())', source)
        self.assertIn('"shrink_table_text": self.shrink_table_text.isChecked()', source)


class ThresholdValidationQcTests(unittest.TestCase):
    """Step 5 must distinguish QC failures from ordinary pass/fail."""

    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / "vesicle_analysis_gui.py").read_text(encoding="utf-8")
        tree = ast.parse(cls.source)
        cls.tab = next(node for node in tree.body
                       if isinstance(node, ast.ClassDef)
                       and node.name == "ThresholdValidationTab")

    def test_a_fourth_outline_colour_exists(self):
        method = next(node for node in self.tab.body
                      if isinstance(node, ast.FunctionDef)
                      and node.name == "update_display")
        colours = set()
        for node in ast.walk(method):
            if (isinstance(node, ast.Tuple) and len(node.elts) == 3
                    and all(isinstance(e, ast.Constant) and isinstance(e.value, int)
                            for e in node.elts)):
                colours.add(tuple(e.value for e in node.elts))
        # green, red, gold, and the new QC colour.
        self.assertGreaterEqual(len(colours), 4, f"only found {colours}")
        self.assertIn((0, 255, 0), colours)
        self.assertIn((255, 0, 0), colours)
        self.assertIn((255, 215, 0), colours)

    def test_qc_failure_is_checked_before_pass_or_fail(self):
        """A flagged vesicle must not be counted green just for clearing the cut."""
        method = next(node for node in self.tab.body
                      if isinstance(node, ast.FunctionDef)
                      and node.name == "update_display")
        source = ast.unparse(method)
        qc_branch = source.index("qc_failed += 1")
        pass_branch = source.index("passed += int(is_pass)")
        self.assertLess(qc_branch, pass_branch)

    def test_flags_are_read_from_the_csv(self):
        names = {node.name for node in self.tab.body
                 if isinstance(node, ast.FunctionDef)}
        self.assertIn("_qc_flags", names)
        self.assertIn('row.get("qc_flags"', self.source)

    def test_qc_columns_are_not_offered_as_metrics(self):
        node = next(n for n in self.tab.body
                    if isinstance(n, ast.Assign)
                    and getattr(n.targets[0], "id", "") == "NON_METRIC_COLUMNS")
        columns = ast.literal_eval(node.value)
        for name in ("qc_flags", "qc_pass", "timepoint", "subsubsubcondition"):
            with self.subTest(column=name):
                self.assertIn(name, columns)


class DistributionColumnContractTests(unittest.TestCase):
    """The distribution figure must be driven by the whole label table."""

    def test_gui_calls_the_tiered_distribution(self):
        source = (ROOT / "vesicle_analysis_gui.py").read_text(encoding="utf-8")
        self.assertIn("summary_backend.plot_tiered_distribution(", source)
        # The old flattening collapsed the table onto condition/datapoint.
        self.assertNotIn("summary_backend.plot_metric_distribution(", source)

    def test_both_figures_share_the_column_resolver(self):
        import inspect

        import compute_ratio_summary as crs

        for name in ("draw_tiered_bar_figure", "draw_tiered_distribution_figure"):
            with self.subTest(function=name):
                body = inspect.getsource(getattr(crs, name))
                self.assertIn("resolve_tier_columns(", body)
                self.assertIn("_tiered_frame(", body)
                self.assertIn("_finish_tiered_frame(", body)


class QcFlagSelectionTests(unittest.TestCase):
    """Step 5's flag tolerance, tested without Qt via the module-level helpers."""

    @staticmethod
    def _load():
        source = (ROOT / "vesicle_analysis_gui.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        wanted = {"parse_qc_flags", "enforced_qc_flags"}
        nodes = [n for n in tree.body
                 if isinstance(n, ast.FunctionDef) and n.name in wanted]
        namespace = {}
        exec(compile(ast.Module(nodes, []), "<qc>", "exec"), namespace)
        return namespace["parse_qc_flags"], namespace["enforced_qc_flags"]

    def test_flags_are_split_on_semicolons(self):
        parse, _ = self._load()
        self.assertEqual(
            parse({"qc_flags": "touches_image_edge;low_circularity"}),
            ["touches_image_edge", "low_circularity"],
        )

    def test_a_clean_row_has_no_flags(self):
        parse, _ = self._load()
        self.assertEqual(parse({"qc_flags": "", "qc_pass": "True"}), [])

    def test_a_legacy_row_with_only_the_boolean_still_fails(self):
        parse, _ = self._load()
        self.assertEqual(parse({"qc_pass": "False"}), ["qc_pass=False"])

    def test_a_missing_row_is_not_an_error(self):
        parse, _ = self._load()
        self.assertEqual(parse(None), [])

    def test_tolerating_a_flag_clears_a_vesicle_carrying_only_it(self):
        _, enforced = self._load()
        row = {"qc_flags": "high_aspect_ratio"}
        self.assertTrue(enforced(row, []))
        self.assertEqual(enforced(row, ["high_aspect_ratio"]), [])

    def test_a_second_flag_still_fails_the_vesicle(self):
        _, enforced = self._load()
        row = {"qc_flags": "high_aspect_ratio;low_circularity"}
        self.assertEqual(enforced(row, ["high_aspect_ratio"]), ["low_circularity"])

    def test_tolerating_everything_clears_every_vesicle(self):
        _, enforced = self._load()
        row = {"qc_flags": "high_aspect_ratio;low_circularity;fragmented_mask"}
        self.assertEqual(enforced(row, parse_all := row["qc_flags"].split(";")), [])
        self.assertEqual(len(parse_all), 3)

    def test_it_matches_step_six_exclusion_exactly(self):
        """Step 5 and Step 6 must keep or drop the same vesicles."""
        import compute_ratio_summary as crs

        _, enforced = self._load()
        rows = [
            {"qc_flags": ""},
            {"qc_flags": "touches_image_edge"},
            {"qc_flags": "low_circularity"},
            {"qc_flags": "touches_image_edge;low_circularity"},
        ]
        for tolerated in ([], ["touches_image_edge"],
                          ["touches_image_edge", "low_circularity"]):
            for row in rows:
                with self.subTest(tolerated=tolerated, flags=row["qc_flags"]):
                    step5_fails = bool(enforced(row, tolerated))
                    step6_fails = crs.qc_excluded(row, tolerated)
                    self.assertEqual(step5_fails, step6_fails)


class QcFlagHandoffTests(unittest.TestCase):
    """What Step 5 tolerates must reach Step 6."""

    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / "vesicle_analysis_gui.py").read_text(encoding="utf-8")

    def test_step_five_emits_the_tolerated_flags(self):
        self.assertIn('"allow_qc_flags": self.tolerated_qc_flags()', self.source)

    def test_step_six_consumes_them(self):
        self.assertIn('if "allow_qc_flags" in data:', self.source)
        self.assertIn('self.allow_qc_flags.setText(" ".join(data["allow_qc_flags"]))',
                      self.source)

    def test_every_documented_flag_is_one_the_backend_can_raise(self):
        import re

        tree = ast.parse(self.source)
        node = next(n for n in tree.body
                    if isinstance(n, ast.Assign)
                    and getattr(n.targets[0], "id", "") == "QC_FLAG_HELP")
        documented = set(ast.literal_eval(node.value)) - {"qc_pass=False"}
        measure = (ROOT / "measure_vesicles.py").read_text(encoding="utf-8")
        raised = set(re.findall(r'qc_flags\.append\("([a-z_]+)"\)', measure))
        corrections = (ROOT / "vesicle_corrections.py").read_text(encoding="utf-8")
        raised.update(re.findall(r"flags\.add\('([a-z_]+)'\)", corrections))
        beads = (ROOT / "vesicle_beads.py").read_text(encoding="utf-8")
        raised.update(re.findall(r"flags\.add\('([a-z_]+)'\)", beads))
        from vesicle_reference import REFERENCE_QC_FLAGS
        raised.update(REFERENCE_QC_FLAGS.values())
        from vesicle_review_session import apply_policy
        for row in ({'review_decisions':'invalid json'},
                    {'review_decisions':{'*':{'action':'exclude'}}},
                    {'_review_pending':True}):
            raised.update(apply_policy(row,'surface_background_corrected_mean',[]))
        self.assertEqual(documented, raised)


class MaskPairingTests(unittest.TestCase):
    """Every image/mask pairing in the project must be an exact stem match.

    A prefix match silently pairs image 1 with image 10's mask, because "10"
    sorts before "1_". In Step 3 that means editing one vesicle's mask while
    looking at a different image; in Step 4 it means quantifying the wrong
    image. The measurement path was fixed for this in v5 (audit finding C1);
    the mask editor kept a `rglob(f"{stem}*cp_masks*")` prefix glob until v5.5.
    """

    @staticmethod
    def _source(name):
        return (ROOT / name).read_text(encoding="utf-8")

    def test_the_sort_order_that_makes_a_prefix_match_dangerous(self):
        """Documents why a prefix match picks the wrong file, not the right one."""
        names = ["X_1_cp_masks.tif", "X_10_cp_masks.tif", "X_11_cp_masks.tif"]
        prefix_matched = sorted(n for n in names if n.startswith("X_1"))
        self.assertEqual(prefix_matched[0], "X_10_cp_masks.tif")

    def test_no_module_pairs_files_by_a_stem_prefix_glob(self):
        import re

        offenders = []
        for path in sorted(ROOT.glob("*.py")):
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if re.search(r"r?glob\(\s*f[\"'].*\{[a-z_]*stem[a-z_]*\}\*", line):
                    offenders.append(f"{path.name}:{number}: {line.strip()}")
        self.assertEqual(
            offenders, [],
            "\npair files on an exact stem via standardized_stem_from_mask, "
            "not a prefix glob:\n" + "\n".join(offenders),
        )

    def test_the_mask_editor_pairs_on_the_exact_stem(self):
        source = self._source("vesicle_analysis_gui.py")
        self.assertIn("standardized_stem_from_mask", source)
        self.assertNotIn('rglob(f"{img_file.stem}*cp_masks*")', source)

    def test_the_mask_editor_matches_step_four(self):
        """Both steps must strip mask suffixes with the same helper."""
        import vesicle_io

        for name in ("GUV_1_cp_masks.tif", "GUV_1_cp_mask.tif",
                     "GUV_1_masks.tif", "GUV_1.tif"):
            self.assertEqual(vesicle_io.standardized_stem_from_mask(name), "GUV_1")
        # The stem that matters: 1 must not resolve to 10.
        self.assertNotEqual(
            vesicle_io.standardized_stem_from_mask("GUV_10_cp_masks.tif"),
            vesicle_io.standardized_stem_from_mask("GUV_1_cp_masks.tif"),
        )

    def test_the_mask_editor_lists_files_in_natural_order(self):
        """Lexicographic order puts image 10 between 1 and 2."""
        source = self._source("vesicle_analysis_gui.py")
        block = source.split("def load_file_list", 1)[1].split("def ", 1)[0]
        self.assertIn("natural_key", block)


class CytationStepOneContractTests(unittest.TestCase):
    """Step 1 wiring for the second naming system, checked without PyQt6."""

    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / "vesicle_analysis_gui.py").read_text(encoding="utf-8")
        cls.tree = ast.parse(cls.source)

    def _method(self, class_name, method):
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == method:
                        return ast.get_source_segment(self.source, item)
        self.fail(f"{class_name}.{method} not found")

    def test_the_plate_grid_accepts_a_paste(self):
        body = self._method("PlateGrid", "keyPressEvent")
        self.assertIn("QKeySequence.StandardKey.Paste", body)
        self.assertIn("parse_clipboard_grid", body)

    def test_scanning_is_routed_by_naming_system(self):
        body = self._method("FileOrganizationTab", "scan_metadata")
        self.assertIn("self.is_cytation()", body)
        self.assertIn("self._scan_cytation(", body)

    def test_each_system_names_its_own_levels(self):
        body = self._method("FileOrganizationTab", "level_names")
        self.assertIn("CYTATION_LEVEL_NAMES", body)

    def test_the_cytation_preview_is_read_only(self):
        body = self._method("FileOrganizationTab", "_metadata_cell_edited")
        self.assertIn("self.is_cytation()", body)

    def test_the_manifest_records_the_naming_system(self):
        body = self._method("FileOrganizationTab", "run_organization")
        self.assertIn("naming_system=self.naming_system()", body)
        self.assertIn("naming_settings=self.naming_settings()", body)

    def test_a_cytation_manifest_carries_no_confocal_settings(self):
        body = self._method("FileOrganizationTab", "run_organization")
        self.assertIn("folder_roles=[] if self.is_cytation()", body)
        self.assertIn("overrides={} if self.is_cytation()", body)

    def test_nm_is_only_stripped_for_confocal_channels(self):
        body = self._method("FileOrganizationTab", "_channel_key")
        self.assertIn("self.is_cytation()", body)

    def test_subfolder_layers_stay_with_the_confocal_system(self):
        body = self._method("FileOrganizationTab", "browse_input_dir")
        # v5.8: timelapse mode fixes the layout to one time-point layer, so the
        # layer count is not auto-detected there either.
        self.assertIn("if not self.is_cytation() and not self.is_timelapse():", body)

    def test_the_session_file_restores_the_system_before_the_channels(self):
        """Each system has different channel names, so order matters on load."""
        load = self._method("VesicleAnalysisGUI", "load_configuration")
        system = load.index("set_naming_system(")
        channels = load.index("set_selected_signal_channels(")
        self.assertLess(system, channels)
