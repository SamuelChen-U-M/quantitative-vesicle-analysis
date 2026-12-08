"""GUI construction smoke tests.

Skipped automatically where PyQt6 is not installed, so the measurement test
suite still runs on a headless analysis machine. Run with
``QT_QPA_PLATFORM=offscreen python -m unittest tests.test_gui_smoke``.
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    from PyQt6.QtWidgets import QApplication
    import vesicle_analysis_gui as gui

    PYQT_AVAILABLE = True
except Exception:  # pragma: no cover - depends on the environment
    PYQT_AVAILABLE = False


@unittest.skipUnless(PYQT_AVAILABLE, "PyQt6 is not installed")
class GuiSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_six_step_workflow_constructs(self):
        window = gui.VesicleAnalysisGUI()
        # Eight tabs exist since v5.8, but the two timelapse steps start hidden,
        # so the workflow on screen is still the six steps.
        self.assertEqual(window.tabs.count(), 8)
        visible = [window.tabs.tabText(i) for i in range(window.tabs.count())
                   if window.tabs.isTabVisible(i)]
        self.assertEqual(len(visible), 6)
        self.assertIn("Review Measurements", visible[4])
        self.assertIn("Review Measurements",
                      window.tabs.tabText(window.tabs.indexOf(window.tabs.step_page(4))))
        self.assertTrue(window.mask_editor_tab.circle_btn.isCheckable())
        self.assertFalse(hasattr(window.mask_editor_tab, "ellipse_mode_btn"))

    def test_timelapse_mode_shows_its_two_steps_and_restores_the_layers(self):
        window = gui.VesicleAnalysisGUI()
        step_one = window.file_org_tab
        step_one.folder_layer_spin.setValue(2)
        step_one.timelapse_mode.setChecked(True)
        self.assertEqual(sum(window.tabs.isTabVisible(i) for i in range(window.tabs.count())), 8)
        self.assertEqual(step_one.folder_roles(), ["Time-point"])
        self.assertFalse(step_one.folder_layer_spin.isEnabled())
        self.assertEqual(step_one.naming_settings(), {"timelapse": True})
        step_one.timelapse_mode.setChecked(False)
        self.assertEqual(step_one.folder_layer_spin.value(), 2)
        self.assertEqual(step_one.naming_settings(), {})
        self.assertEqual(sum(window.tabs.isTabVisible(i) for i in range(window.tabs.count())), 6)

    def test_step_four_next_visits_tracking_only_in_timelapse_mode(self):
        window = gui.VesicleAnalysisGUI()
        window.measurement_tab.go_to_next_step()
        self.assertIs(window.tabs.currentWidget(), window.tabs.step_page(4))
        window.file_org_tab.timelapse_mode.setChecked(True)
        window.measurement_tab.go_to_next_step()
        self.assertIs(window.tabs.currentWidget(), window.tabs.timelapse_page("tracking"))
        window.tracking_tab.go_to_next_step()
        self.assertIs(window.tabs.currentWidget(), window.tabs.step_page(4))

    def test_subprocesses_use_utf8_without_mutating_parent_environment(self):
        import os

        original = os.environ.get("PYTHONIOENCODING")
        environment = gui.subprocess_environment()
        self.assertEqual(environment["PYTHONIOENCODING"].lower(), "utf-8")
        self.assertEqual(environment["PYTHONUTF8"], "1")
        self.assertEqual(os.environ.get("PYTHONIOENCODING"), original)

    def test_v5_measurement_controls_exist_with_physical_units(self):
        window = gui.VesicleAnalysisGUI()
        tab = window.measurement_tab
        self.assertEqual(tab.membrane_method.currentData(), "profile")
        for widget in (tab.membrane_half_width, tab.lumen_gap, tab.outside_gap,
                       tab.outside_width, tab.neighbour_margin, tab.profile_extent):
            self.assertIn("µm", widget.suffix())
        # The lumen guard band must default to something non-zero: v3 had none.
        self.assertGreater(tab.lumen_gap.value(), 0.0)
        self.assertFalse(tab.camera_offset_known.isChecked())
        self.assertTrue(tab.use_raw_for_saturation.isChecked())
        self.assertFalse(hasattr(tab, "emit_legacy_columns"))

    def test_folder_layer_pickers_stay_on_distinct_roles(self):
        window = gui.VesicleAnalysisGUI()
        tab = window.file_org_tab

        tab.folder_layer_spin.setValue(2)
        self.assertEqual(len(tab.folder_roles()), 2)
        self.assertEqual(len(set(tab.folder_roles())), 2)

        # Asking layer 2 for the role layer 1 already holds must move layer 1,
        # not leave two layers fighting over one level.
        tab.folder_role_combos[1].setCurrentText(tab.folder_role_combos[0].currentText())
        self.assertEqual(len(set(tab.folder_roles())), 2)

        tab.folder_layer_spin.setValue(3)
        self.assertEqual(sorted(tab.folder_roles()), sorted(gui.FOLDER_ROLES))
        # Every role is covered, so no shared-value field is left showing.
        self.assertEqual(tab.shared_values(), {})

    def test_uncovered_roles_keep_their_shared_value(self):
        window = gui.VesicleAnalysisGUI()
        tab = window.file_org_tab
        tab.folder_layer_spin.setValue(1)
        tab.folder_role_combos[0].setCurrentText("Condition 1")
        tab.shared_value_edits["Time-point"].setText("2hr")
        self.assertEqual(tab.shared_values().get("Time-point"), "2hr")
        # A role a folder layer supplies must not also take a shared value.
        tab.shared_value_edits["Condition 1"].setText("ignored")
        self.assertNotIn("Condition 1", tab.shared_values())

    def test_folder_layers_survive_a_round_trip(self):
        window = gui.VesicleAnalysisGUI()
        tab = window.file_org_tab
        tab.set_folder_layers(["Time-point", "Condition 1"],
                              {"Condition 2": "Batch2"})
        self.assertEqual(tab.folder_layer_spin.value(), 2)
        self.assertEqual(tab.folder_roles(), ["Time-point", "Condition 1"])
        self.assertEqual(tab.shared_values(), {"Condition 2": "Batch2"})

    def test_analysis_tab_enforces_qc_by_default(self):
        window = gui.VesicleAnalysisGUI()
        self.assertTrue(window.analysis_tab.require_qc_pass.isChecked())
        self.assertTrue(window.analysis_tab.plot_distribution.isChecked())
        self.assertTrue(
            window.analysis_tab.metric_combo.currentText().startswith("membrane_enrichment_ratio"))

    def test_analysis_tab_has_reorderable_order_lists(self):
        window = gui.VesicleAnalysisGUI()
        tab = window.analysis_tab
        # The second list is now the colour picker, not an ordering control.
        self.assertEqual(tab.condition_order_list.dragDropMode(),
                         gui.QListWidget.DragDropMode.InternalMove)
        level = tab._current_edit_level()
        tab.level_settings[level] = {"aliases": {}, "order": ["B", "A", "C"]}
        tab._populate_level_list()
        self.assertEqual(tab._list_items(tab.condition_order_list), ["B", "A", "C"])
        tab.sort_order_lists()
        self.assertEqual(tab._list_items(tab.condition_order_list), ["A", "B", "C"])
        tab.reverse_order_lists()
        self.assertEqual(tab._list_items(tab.condition_order_list), ["C", "B", "A"])

    def test_distribution_plot_is_on_by_default(self):
        window = gui.VesicleAnalysisGUI()
        self.assertTrue(window.analysis_tab.plot_distribution.isChecked())
        self.assertFalse(window.analysis_tab.plot_ecdf.isChecked())

    def test_the_superplot_preview_can_be_switched_to_bars(self):
        window = gui.VesicleAnalysisGUI()
        tab = window.analysis_tab
        self.assertEqual(tab.preview_target(), "distribution")
        index = tab.preview_target_combo.findData("bars")
        self.assertGreaterEqual(index, 0)
        tab.preview_target_combo.setCurrentIndex(index)
        self.assertEqual(tab.preview_target(), "bars")
        tab.preview_target_combo.setCurrentIndex(tab.preview_target_combo.findData("experiment_bars"))
        self.assertEqual(tab.preview_target(), "experiment_bars")

    def test_distribution_defaults_match_the_backend(self):
        """The controls must start where the backend's defaults are."""
        import compute_ratio_summary as crs

        window = gui.VesicleAnalysisGUI()
        options = window.analysis_tab.distribution_options()
        for key, value in options.items():
            expected = crs.DISTRIBUTION_DEFAULTS[key]
            if isinstance(expected, float):
                self.assertAlmostEqual(float(value), expected, places=6, msg=key)
            else:
                self.assertEqual(value, expected, msg=key)

    def test_distribution_options_round_trip_through_a_config(self):
        window = gui.VesicleAnalysisGUI()
        tab = window.analysis_tab
        saved = {
            "log_scale": True, "y_min": 0.8, "y_max": 4.25,
            "show_violin": False, "show_box": True, "show_points": False,
            "show_threshold": False, "violin_width": 1.4, "violin_alpha": 0.5,
            "box_width": 0.6, "point_size": 15.0, "point_alpha": 0.7,
            "max_points": 0,
        }
        tab.apply_distribution_options(saved)
        restored = tab.distribution_options()
        for key, value in saved.items():
            if isinstance(value, float):
                self.assertAlmostEqual(restored[key], value, places=6, msg=key)
            else:
                self.assertEqual(restored[key], value, msg=key)

    def test_a_config_without_a_distribution_block_restores_the_defaults(self):
        import compute_ratio_summary as crs

        window = gui.VesicleAnalysisGUI()
        tab = window.analysis_tab
        tab.apply_distribution_options({"y_max": 9.0, "show_box": False})
        tab.apply_distribution_options(None)
        options = tab.distribution_options()
        self.assertIsNone(options["y_max"])
        self.assertEqual(options["show_box"],
                         crs.DISTRIBUTION_DEFAULTS["show_box"])

    def test_a_blank_or_unparseable_y_limit_reads_as_auto(self):
        window = gui.VesicleAnalysisGUI()
        tab = window.analysis_tab
        for text in ("", "   ", "abc", "1.2.3"):
            tab.distribution_y_min.setText(text)
            self.assertIsNone(tab.distribution_options()["y_min"], text)
        tab.distribution_y_min.setText("0.75")
        self.assertAlmostEqual(tab.distribution_options()["y_min"], 0.75)

    def test_the_distribution_block_rides_in_the_plot_config(self):
        """So the saved file is the figure the preview was showing."""
        window = gui.VesicleAnalysisGUI()
        tab = window.analysis_tab
        tab.distribution_y_max.setText("3.5")
        config = tab.build_plot_config()
        self.assertAlmostEqual(config["distribution"]["y_max"], 3.5)
        self.assertFalse(window.analysis_tab.distribution_log_scale.isChecked())

    def test_superplot_controls_round_trip_comparisons_exports_and_styles(self):
        window = gui.VesicleAnalysisGUI()
        tab = window.analysis_tab
        self.assertEqual([tab.plot_controls_tabs.tabText(i) for i in range(5)],
                         ["Data", "Hierarchy", "Figure", "Compare", "Export"])
        config = tab.build_plot_config()
        config["statistics"].update(enabled=True, method="welch", annotation="pvalue",
                                    comparisons=[dict(a=["A"], b=["B"], levels=["condition"], show=False)])
        config["experiment_styles"] = {"rep1": {"colour": "#123456", "marker": "s"}}
        config["export"] = dict(formats=["svg"], distribution=True, ecdf=False, experiment_bars=True)
        tab.signal_channel_combo.addItem("561", "561")  # available in this fixture
        config["analysis"].update(signal_channel="561", exclude_images=["bad_image"])
        tab.apply_plot_config(config)
        restored = tab.build_plot_config()
        for key in ("statistics", "experiment_styles", "export"):
            self.assertEqual(restored[key], config[key])
        self.assertEqual(restored["analysis"]["signal_channel"], "561")
        self.assertEqual(restored["analysis"]["exclude_images"], ["bad_image"])
        self.assertFalse(tab.comparison_pairs[0]["show"])

    def test_unchecking_a_comparison_hides_only_its_bracket(self):
        window = gui.VesicleAnalysisGUI()
        tab = window.analysis_tab
        tab.auto_preview.setChecked(False)
        tab._set_comparison_columns([dict(values=["A"], display=["A"]), dict(values=["B"], display=["B"])])
        tab.add_comparison()
        self.assertEqual(len(tab.comparison_pairs), 1)
        tab.comparison_list.item(0).setCheckState(gui.Qt.CheckState.Unchecked)
        self.assertEqual(len(tab.statistics_config()["comparisons"]), 1)
        self.assertFalse(tab.comparison_pairs[0]["show"])
        tab.comparison_list.setCurrentRow(0); tab.remove_comparison()
        self.assertEqual(tab.comparison_pairs, [])

    def test_flatfield_is_optional_and_off_by_default(self):
        window = gui.VesicleAnalysisGUI()
        self.assertFalse(window.file_org_tab.apply_flatfield.isChecked())
        self.assertFalse(window.file_org_tab.flatfield_reference.isEnabled())
        window.file_org_tab.apply_flatfield.setChecked(True)
        self.assertTrue(window.file_org_tab.flatfield_reference.isEnabled())

    def test_signal_source_offers_both_folders_when_corrected_data_exists(self):
        window = gui.VesicleAnalysisGUI()
        tab = window.measurement_tab
        tab.set_signal_sources({
            "sig_output_raw": "/data/Signal",
            "sig_output_flatfield": "/data/Signal_flatfield",
            "flatfield_manifest": "/data/Signal_flatfield/flatfield_manifest.json",
        })
        labels = [tab.signal_source_combo.itemText(i) for i in range(tab.signal_source_combo.count())]
        self.assertEqual(labels, ["Original images", "Flat-field corrected images"])
        self.assertEqual(tab.signal_dir_edit.text(), "/data/Signal_flatfield")
        tab.signal_source_combo.setCurrentIndex(0)
        self.assertEqual(tab.signal_dir_edit.text(), "/data/Signal")


class BackendContractTests(unittest.TestCase):
    """Every command-line flag the GUI builds must exist in the target parser."""

    def _flags(self, script):
        import re

        out = subprocess.run([sys.executable, str(ROOT / script), "--help"],
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        return set(re.findall(r"(--[a-z0-9][a-z0-9-]+)", out.stdout))

    def test_gui_flags_resolve(self):
        import re

        source = (ROOT / "vesicle_analysis_gui.py").read_text(encoding="utf-8")
        known = set()
        for script in ("measure_vesicles.py", "compute_ratio_summary.py", "preprocess_flatfield.py"):
            known |= self._flags(script)
        cellpose_flags = {
            "--dir", "--savedir", "--use_gpu", "--save_png", "--save_tif", "--pretrained_model",
            "--flow_threshold", "--cellprob_threshold", "--diameter", "--verbose", "--niter",
            "--no_npy", "--save_flows",
        }
        used = set(re.findall(r'"(--[a-z0-9][a-z0-9-]+)"', source))
        self.assertEqual(sorted(used - known - cellpose_flags), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
