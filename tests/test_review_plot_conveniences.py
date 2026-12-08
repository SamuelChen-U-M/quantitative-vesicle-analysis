import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PyQt6.QtWidgets import QApplication
import compute_ratio_summary as crs
from test_review_session import minimal_run, METRIC
from test_superplots import fixture
from vesicle_analysis_gui import AnalysisSummaryTab
from vesicle_review_session import ReviewSession, records, included, excluded, finite


class ReviewAndPlotTests(unittest.TestCase):
    def test_batch_override_failed_values_and_preserve_decisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Results"
            rows = minimal_run(folder)
            session = ReviewSession(folder, rows)
            session.decide([rows[2]], METRIC, "exclude")
            session.decide([rows[0]], METRIC, "include")
            prior = copy.deepcopy(session.data["decisions"])
            session.decide(rows, METRIC, "validate_remaining")
            resumed = ReviewSession(folder, rows)
            self.assertTrue(excluded(resumed.effective(rows[2])))
            for idx in (0, 1, 3, 4):
                self.assertTrue(included(resumed.effective(rows[idx])))
            self.assertFalse(finite(resumed.effective(rows[1]), METRIC))
            self.assertEqual(records(session.effective(rows[0])), records(resumed.effective(rows[0])))
            resumed.undo()
            self.assertEqual(resumed.data["decisions"], prior)
            resumed.decide(rows, METRIC, "image")
            self.assertTrue(excluded(resumed.effective(rows[1])))

    def test_manual_axis_preview_export_and_statistics(self):
        values, config = fixture()
        def draw(cfg):
            fig = Figure(); FigureCanvasAgg(fig)
            result = crs.draw_experiment_bar_figure(fig, values, cfg, "ratio", "above", 1.4)
            fig.canvas.draw()
            return result
        before = draw(config)
        config.update(plot_config_version=7, experiment_bars=dict(y_min=1.2, y_max=2.4, tick_step=.3,
            y_label="Bead signal", width=.72, show_means=False, show_errors=False))
        after = draw(config)
        np.testing.assert_allclose(after["axes"].get_ylim(), (1.2, 2.4))
        np.testing.assert_allclose(np.diff(after["axes"].get_yticks()), .3)
        self.assertEqual(after["bars"][0].get_width(), .72)
        self.assertEqual(after["means"], [])
        for key, field in (("bar_statistics", "mean"), ("comparisons", "p_adjusted")):
            np.testing.assert_allclose([r[field] for r in before[key]], [r[field] for r in after[key]])
        with tempfile.TemporaryDirectory() as tmp:
            crs.plot_experiment_bars(values, config, "ratio", "above", 1.4, Path(tmp)/"chart", ("svg",))
            svg = (Path(tmp)/"chart.svg").read_text(encoding="utf-8")
            self.assertIn("Bead signal", svg)
            self.assertIn("Displayed Y range omits the zero baseline", svg)
        config["experiment_bars"].update(log_scale=True, y_min=.5)
        self.assertEqual(draw(config)["axes"].get_yscale(), "log")
        config["experiment_bars"]["y_min"] = 0
        with self.assertRaisesRegex(ValueError, "positive"):
            draw(config)

    def test_figure_editors_sync_and_migrate_legacy_shared_controls(self):
        app = QApplication.instance() or QApplication([])
        tab = AnalysisSummaryTab()
        tab.auto_preview.setChecked(False)
        tab.figure_edit_tabs.setCurrentIndex(2)
        self.assertEqual(tab.preview_target(), "experiment_bars")
        tab.preview_target_combo.setCurrentIndex(tab.preview_target_combo.findData("bars"))
        self.assertEqual(tab.figure_edit_tabs.currentIndex(), 0)
        old = tab.build_plot_config()
        old.update(plot_config_version=6, experiment_bars={}, distribution_y_label="Old Y")
        old["distribution"].update(y_min=1.5, log_scale=True, replicate_mean_size=62.)
        tab.apply_plot_config(old)
        self.assertEqual(tab.bar_display.texts["y_min"].text(), "")
        self.assertEqual(tab.bar_display.texts["y_label"].text(), "Old Y")
        self.assertFalse(tab.bar_display.checks["log_scale"].isChecked())
        self.assertEqual(tab.bar_display.spins["replicate_mean_size"].value(), 62.)
        tab.bar_display.texts["y_min"].setText("0.75")
        tab.bar_display.spins["fill_alpha"].setValue(.6)
        saved = tab.build_plot_config()
        self.assertEqual(saved["distribution"]["y_min"], 1.5)
        tab.apply_plot_config(saved)
        self.assertEqual(tab.build_plot_config()["experiment_bars"], saved["experiment_bars"])
        tab.close()
