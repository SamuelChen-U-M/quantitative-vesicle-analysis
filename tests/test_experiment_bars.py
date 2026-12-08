"""Contracts for experiment-level bars, independent colour palettes and exports."""
import copy
import csv
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

import compute_ratio_summary as crs
import vesicle_experiment_bars as bars
from test_superplots import fixture


class ExperimentBarsTests(unittest.TestCase):
    def draw(self, values, config):
        crs.apply_chart_style()
        fig = Figure()
        FigureCanvasAgg(fig)
        layout = crs.draw_experiment_bar_figure(fig, values, config, "ratio", "above", 1.4)
        fig.canvas.draw()
        return fig, layout

    def test_equal_weight_mean_sd_and_separated_experiments_with_unequal_counts(self):
        values, config = fixture()
        _, layout = self.draw(values, config)
        expected = [1.4875, 2.15, 1.5375, 3.2875]
        np.testing.assert_allclose([a.get_height() for a in layout["bars"]], expected)
        np.testing.assert_allclose([r["sd"] for r in layout["bar_statistics"]],
                                   [.1652018966799918, .2645751311064589, .1314977819838291, .43277207241995985])
        self.assertEqual(len(layout["means"]), 16)
        self.assertEqual(len({float(a.get_offsets()[0, 0]) for a in layout["means"][:4]}), 4)
        self.assertEqual(layout["axes"].get_ylim()[0], 0)
        self.assertEqual(layout["bar_options"]["error"], "sd")
        self.assertNotAlmostEqual(expected[0], np.mean([r["value"] for r in values[:42]]))

    def test_visual_choices_do_not_change_statistics_or_hide_experiment_means(self):
        values, config = fixture()
        means, comparisons = crs.distribution_experiment_analysis(values, config, "ratio")
        config["distribution"] = dict(log_scale=True, y_min=2, y_max=3, max_points=1,
                                       show_replicate_means=False, show_summary=False)
        config["experiment_bars"] = dict(error="sem", color_level="timepoint", colors={"timepoint": {"0": "#112233", "30": "#AABBCC"}})
        _, layout = self.draw(values, config)
        self.assertEqual(len(layout["means"]), 16)
        self.assertEqual(layout["axes"].get_yscale(), "linear")
        self.assertEqual(layout["axes"].get_ylim()[0], 0)
        self.assertGreater(layout["axes"].get_ylim()[1], 3.7)
        np.testing.assert_allclose([r["mean"] for r in layout["replicate_means"]], [r["mean"] for r in means])
        np.testing.assert_allclose([r["p_adjusted"] for r in layout["comparisons"]], [r["p_adjusted"] for r in comparisons])
        self.assertEqual([r["stars"] for r in layout["comparisons"]], ["**", "**"])
        self.assertEqual(len(layout["brackets"]), 2)
        for row in layout["bar_statistics"]:
            self.assertAlmostEqual(row["sem"], row["sd"] / 2)

    def test_original_label_colours_across_timepoints_and_alias_changes(self):
        values, config = fixture()
        config["experiment_bars"] = dict(color_level="condition", colors={"condition": {"Control": "#778899", "CAPS": "#336655"}})
        _, first = self.draw(values, config)
        config["levels"]["condition"]["aliases"] = {"CAPS": "Treatment"}
        config["levels"]["condition"]["order"] = ["CAPS", "Control"]
        _, renamed = self.draw(values, config)
        for layout in (first, renamed):
            for column, artist in zip(layout["columns"], layout["bars"]):
                self.assertEqual(artist.get_facecolor(), bars.to_rgba(config["experiment_bars"]["colors"]["condition"][column["values"][0]], .28))
        self.assertEqual(first["replicate_styles"], renamed["replicate_styles"])

    def test_no_invented_replicates_and_single_experiment_has_no_error_interval(self):
        values, config = fixture()
        values = [r for r in values if r["replicate"] == "rep1"]
        config["statistics"]["enabled"] = False
        _, single = self.draw(values, config)
        self.assertEqual(len(single["bars"]), 4)
        self.assertTrue(all(np.isnan(r["sd"]) for r in single["bar_statistics"]))
        self.assertEqual(len(single["axes"].containers), 4)  # bars only, no error containers
        for row in values:
            row["replicate_assigned"] = False
        _, missing = self.draw(values, config)
        self.assertEqual(missing["bars"], [])
        self.assertEqual(missing["means"], [])
        self.assertEqual(len(missing["notes"]), 4)

    def test_auto_spacing_and_explicit_width_across_hierarchy_groups(self):
        values, config = fixture()
        config["figure"]["width_in"] = 0
        _, auto = self.draw(values, config)
        bars = auto["bars"]
        centers = [b.get_x() + b.get_width() / 2 for b in bars]
        self.assertAlmostEqual(bars[0].get_width() / (centers[1] - centers[0]), .55, delta=.015)
        self.assertGreater(centers[2] - centers[1], centers[1] - centers[0])
        config["figure"]["width_in"] = 6
        _, manual = self.draw(values, config)
        def axis_inches(layout):
            ax = layout["axes"]
            return ax.get_position().width * ax.figure.get_figwidth()
        self.assertAlmostEqual(axis_inches(manual), 6)
        self.assertLess(axis_inches(auto), axis_inches(manual))
        self.assertEqual(auto["bar_statistics"], manual["bar_statistics"])

    def test_negative_measurements_visible_on_zero_based_axis(self):
        values, config = fixture()
        for row in values:
            row["value"] -= 3
        _, layout = self.draw(values, config)
        low, high = layout["axes"].get_ylim()
        self.assertLess(low, -1.7)
        self.assertGreater(high, .7)

    def test_presets_keep_hidden_labels_and_roundtrip_without_data_or_tests(self):
        colours = bars.assign_colours({}, "condition", ["Control", "CAPS"])
        subset = bars.assign_colours(colours, "condition", ["CAPS", "New"])
        self.assertEqual(subset["condition"]["Control"], colours["condition"]["Control"])
        self.assertEqual(len(set(subset["condition"].values())), 3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "colours.json"
            bars.save_palette(path, "My conditions", subset, "condition")
            payload = bars.load_palette(path)
            self.assertEqual(payload["colors"], subset)
            self.assertEqual(set(payload), {"name", "kind", "version", "colors", "color_level"})
            payload["colors"]["condition"]["New"] = "bad colour"
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "hex"):
                bars.load_palette(path)

    def test_unrepresented_colour_level_fails_with_actionable_message(self):
        values, config = fixture()
        config["experiment_bars"] = dict(color_level="subcondition")
        with self.assertRaisesRegex(ValueError, "x-axis hierarchy row"):
            self.draw(values, config)

    def test_vector_exports_and_auditable_sd_summary(self):
        values, config = fixture()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = crs.plot_experiment_bars(values, config, "ratio", "above", 1.4, root / "figure", ["svg", "pdf", "png"])
            self.assertEqual(len(paths), 4)
            svg = (root / "figure.svg").read_text()
            self.assertIn("<text", svg)
            self.assertIn("comparison-label", svg)
            self.assertIn("experiment-bar-mean", svg)
            self.assertNotIn("<image", svg)
            document = ET.fromstring(svg)
            ns = {"s": "http://www.w3.org/2000/svg"}
            for axis in ("x", "y"):
                paths = document.findall(f".//s:g[@id='mean-bars-{axis}-axis']/s:path", ns)
                self.assertEqual(len(paths), 1)
                self.assertIn("stroke: #000000", paths[0].get("style"))
                self.assertNotIn("clip-path", paths[0].attrib)
            ticks = [g for g in document.findall(".//s:g", ns) if g.get("id", "").startswith("ytick_")]
            self.assertTrue(ticks)
            for tick in ticks:
                mark = tick.find(".//s:use", ns)
                self.assertIn("stroke: #000000", mark.get("style"))
                number = tick.find(".//s:text", ns)
                self.assertTrue(number.text.strip())
                # With no explicit fill the SVG default for text is black.
                style = number.get("style", "")
                self.assertTrue("fill:" not in style or "fill: #000000" in style)
            pdf = (root / "figure.pdf").read_bytes()
            self.assertNotIn(b"/Subtype /Image", pdf)
            self.assertNotIn(b"/Subtype /Type3", pdf)
            with (root / "figure_summary.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([r["n_experiments"] for r in rows], ["4"] * 4)
            self.assertEqual(rows[0]["error_type"], "sd")
            self.assertAlmostEqual(float(rows[0]["error"]), .1652018966799918)

    def test_cli_replays_saved_bar_palette_metric_comparisons_and_export(self):
        values, config = fixture()
        config.update(plot_config_version=5, save_bar_figure=False,
                      analysis=dict(metric="test_ratio", signal_channel="561", require_qc=False),
                      export=dict(formats=["svg"], distribution=False, experiment_bars=True),
                      experiment_bars=dict(error="sd", color_level="condition", colors={"condition": {"CAPS": "#123456"}}))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for entry in values:
                condition, time = entry["condition"].split(crs.TIER_SEPARATOR)
                rows.append(dict(original_condition=condition, condition=condition, timepoint=time,
                                 replicate=entry["replicate"], image_file=entry["image"] + ".tif",
                                 signal_channel="561", test_ratio=entry["value"]))
            with redirect_stdout(io.StringIO()):
                crs.write_csv(root / "measurements.csv", rows)
                path = root / "plot.json"
                path.write_text(json.dumps(config))
                self.assertEqual(crs.main(["--dir", str(root), "--plot-config", str(path)]), 0)
            self.assertEqual(len(list(root.glob("*_experiment_bars.svg"))), 1)
            self.assertEqual(len(list(root.glob("*_distribution.svg"))), 0)
            audit = json.loads(next(root.glob("*_statistics.json")).read_text())
            np.testing.assert_allclose([r["p_adjusted"] for r in audit["comparisons"]], [.003587902076026258] * 2)


if __name__ == "__main__":
    unittest.main()
