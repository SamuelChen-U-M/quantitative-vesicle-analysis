"""Scientific and export contracts for experiment-level SuperPlots."""
import copy
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout

import numpy as np
from scipy import stats
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection

import compute_ratio_summary as crs
from vesicle_comparisons import compare_experiments, holm_adjust, significance_stars
from vesicle_superplot import COLOURS, MARKERS


def fixture():
    config = dict(plot_config_version=4, tiers=[{"level": "condition"}, {"level": "timepoint"}],
                  levels={"condition": {"order": ["Control", "CAPS"]},
                          "timepoint": {"order": ["0", "30"]}},
                  figure={"base_font": 9, "height_in": 3.0, "width_in": 4.0},
                  distribution_y_label="Membrane / outside", title="Synthetic validation",
                  statistics=dict(enabled=True, comparisons=[
                      dict(a=["Control", t], b=["CAPS", t], levels=["condition", "timepoint"])
                      for t in ("0", "30")]))
    target = {("Control", "0"): [1.3, 1.5, 1.7, 1.45],
              ("CAPS", "0"): [1.8, 2.3, 2.4, 2.1],
              ("Control", "30"): [1.35, 1.55, 1.65, 1.6],
              ("CAPS", "30"): [2.7, 3.7, 3.5, 3.25]}
    values = []
    for (condition, time), means in target.items():
        for index, (mean, count) in enumerate(zip(means, (5, 11, 17, 9))):
            for obj, value in enumerate(mean + np.linspace(-.4, .4, count)):
                values.append(dict(condition=crs.TIER_SEPARATOR.join([condition, time]), datapoint=condition,
                                   replicate=f"rep{index+1}", replicate_assigned=True, timepoint=time,
                                   image=f"{condition}_{time}_{index}", track_id=f"{condition}_{index}_{obj}",
                                   field_id="1", vesicle_id=str(obj), value=float(value)))
    return values, config


def analyse(values, config):
    cols, groups = crs._distribution_groups(values, config)
    return compare_experiments(cols, groups, config, crs.TIER_SEPARATOR)


class SuperPlotStatisticsTests(unittest.TestCase):
    def test_paired_tests_match_approved_mockup_despite_unequal_object_counts(self):
        values, config = fixture()
        means, results = analyse(values, config)
        self.assertEqual(len(means), 16)
        self.assertEqual([r["n_pairs"] for r in results], [4, 4])
        np.testing.assert_allclose([r["p_raw"] for r in results], [.001793951038013129, .0018989973994241144])
        np.testing.assert_allclose([r["p_adjusted"] for r in results], [.003587902076026258]*2)
        self.assertEqual([r["stars"] for r in results], ["**", "**"])
        self.assertAlmostEqual(results[0]["effect_b_minus_a"], .6625)
        self.assertEqual(results[0]["df"], 3)

    def test_holm_hidden_and_absent_comparisons_remain_in_family(self):
        values, config = fixture()
        config["statistics"]["comparisons"][0]["show"] = False
        results = analyse(values, config)[1]
        self.assertAlmostEqual(results[1]["p_adjusted"], .003587902076026258)
        config["statistics"]["comparisons"].append(dict(a=["Control", "60"], b=["CAPS", "60"]))
        results = analyse(values, config)[1]
        self.assertEqual(results[-1]["status"], "not_testable")
        self.assertEqual(results[0]["family_size"], 3)
        self.assertAlmostEqual(results[0]["p_adjusted"], results[0]["p_raw"] * 3)
        np.testing.assert_allclose(holm_adjust([.03, .01, .04]), [.06, .03, .06])

    def test_missing_ids_are_not_promoted_to_image_replicates(self):
        values, config = fixture()
        for row in values:
            row["replicate"] = ""
        means, results = analyse(values, config)
        self.assertEqual(means, [])
        self.assertEqual(results[0]["n_pairs"], 0)
        self.assertGreater(results[0]["unassigned_objects_a"], 0)
        self.assertEqual(results[0]["status"], "not_testable")
        raw = [{"image_file": "one.tif", "value": "1"}, {"image_file": "two.tif", "value": "2"}]
        kept = crs.collect_values(raw, "value", False, [], [], "")
        self.assertEqual([r["replicate"] for r in kept], ["", ""])

    def test_matching_uses_ids_not_row_order_and_records_unmatched(self):
        values, config = fixture()
        values = [r for r in values if not (r["datapoint"] == "CAPS" and r["replicate"] == "rep4")]
        _, results = analyse(list(reversed(values)), config)
        self.assertEqual(results[0]["n_pairs"], 3)
        self.assertEqual(json.loads(results[0]["unmatched_a"]), ["rep4"])
        expected = stats.ttest_rel([1.8, 2.3, 2.4], [1.3, 1.5, 1.7]).pvalue
        self.assertAlmostEqual(results[0]["p_raw"], expected)

    def test_welch_uses_independent_experiment_means(self):
        values, config = fixture()
        config["statistics"].update(method="welch", correction="none")
        results = analyse(values, config)[1]
        expected = stats.ttest_ind([1.8, 2.3, 2.4, 2.1], [1.3, 1.5, 1.7, 1.45], equal_var=False)
        self.assertAlmostEqual(results[0]["p_raw"], expected.pvalue)
        self.assertAlmostEqual(results[0]["df"], expected.df)
        self.assertAlmostEqual(results[0]["ci95_low"], expected.confidence_interval().low)

    def test_log2_test_uses_logs_of_arithmetic_experiment_means(self):
        values, config = fixture()
        config["statistics"]["scale"] = "log2_means"
        results = analyse(values, config)[1]
        x, y = np.log2([1.3, 1.5, 1.7, 1.45]), np.log2([1.8, 2.3, 2.4, 2.1])
        self.assertAlmostEqual(results[0]["p_raw"], stats.ttest_rel(y, x).pvalue)
        self.assertAlmostEqual(results[0]["fold_change"], 2**(y.mean()-x.mean()))
        for row in values:
            if row["datapoint"] == "Control" and row["replicate"] == "rep1":
                row["value"] = -1
        self.assertIn("positive experiment means", analyse(values, config)[1][0]["reason"])

    def test_reordering_hierarchy_preserves_pairs_and_aliases_do_not_change_tests(self):
        values, config = fixture()
        original = analyse(values, config)[1]
        config["tiers"].reverse()
        for row in values:
            row["condition"] = crs.TIER_SEPARATOR.join(reversed(row["condition"].split(crs.TIER_SEPARATOR)))
        config["levels"]["condition"]["aliases"] = {"CAPS": "Treatment", "Control": "Untreated"}
        results = analyse(values, config)[1]
        self.assertEqual(json.loads(results[0]["key_b"]), ["0", "CAPS"])
        self.assertIn("Treatment", results[0]["column_b"])
        np.testing.assert_allclose([r["p_raw"] for r in original], [r["p_raw"] for r in results])
        config["statistics"]["comparisons"][0]["levels"] = ["condition", "subcondition"]
        result = analyse(values, config)[1][0]
        self.assertIn("Hierarchy levels changed", result["reason"])
        self.assertEqual(result["key_a"], "[]")

    def test_tracked_timepoints_cannot_be_pooled_for_inference(self):
        values, config = fixture()
        config["tiers"] = [{"level": "condition"}]
        config["statistics"]["comparisons"] = [dict(a=["Control"], b=["CAPS"])]
        for row in values:
            row["condition"] = row["datapoint"]
        self.assertIn("Multiple time points pooled", analyse(values, config)[1][0]["reason"])

    def test_single_pair_or_zero_difference_variance_is_not_testable(self):
        values, config = fixture()
        one = [r for r in values if r["replicate"] == "rep1"]
        self.assertIn("at least two", analyse(one, config)[1][0]["reason"])
        for row in values:
            row["value"] = float(row["replicate"][-1]) + (row["datapoint"] == "CAPS")
        self.assertIn("variance", analyse(values, config)[1][0]["reason"])

    def test_duplicate_reverse_pair_is_rejected(self):
        values, config = fixture()
        config["statistics"]["comparisons"].append(dict(a=["CAPS", "0"], b=["Control", "0"]))
        with self.assertRaisesRegex(ValueError, "more than once"):
            analyse(values, config)

    def test_star_boundaries(self):
        self.assertEqual([significance_stars(p) for p in [.05, .049, .01, .009, .001, .0009, .00001]],
                         ["ns", "*", "*", "**", "**", "***", "****"])

    def test_empty_export_replaces_previous_comparisons_and_json_is_strict(self):
        values, config = fixture()
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "nested" / "figure"
            crs.write_experiment_outputs(values, config, "ratio", base)
            config["statistics"]["enabled"] = False
            paths = crs.write_experiment_outputs(values, config, "ratio", base)
            self.assertEqual(len(paths), 4)
            with base.with_name("figure_comparisons.csv").open() as handle:
                self.assertEqual(list(csv.DictReader(handle)), [])
            audit = json.loads(base.with_name("figure_statistics.json").read_text())
            self.assertEqual(audit["comparisons"], [])
            self.assertEqual(audit["eligible_object_observations"], len(values))


class SuperPlotRenderingTests(unittest.TestCase):
    def draw(self, values, config):
        crs.apply_chart_style()
        figure = Figure()
        FigureCanvasAgg(figure)
        layout = crs.draw_tiered_distribution_figure(figure, values, config, "ratio", "above", 1.4)
        figure.canvas.draw()
        return figure, layout

    def test_interleaved_points_distinct_offset_means_and_equal_weight_summary(self):
        values, config = fixture()
        fig, layout = self.draw(values, config)
        self.assertEqual(len(layout["object_artists"]), 4)
        self.assertEqual(len(layout["mean_artists"]), 16)
        self.assertEqual(list(layout["replicate_styles"].values()), list(zip(COLOURS, MARKERS)))
        first_points = layout["object_artists"][0]
        self.assertEqual(len(first_points.get_offsets()), 42)
        self.assertEqual(len(np.unique(first_points.get_facecolors(), axis=0)), 4)
        offsets = [float(a.get_offsets()[0, 0]) for a in layout["mean_artists"][:4]]
        self.assertEqual(len(set(offsets)), 4)
        horizontal = [c for c in layout["axes"].collections if isinstance(c, LineCollection)][0]
        self.assertAlmostEqual(horizontal.get_segments()[0][0, 1], np.mean([1.3, 1.5, 1.7, 1.45]))
        self.assertNotAlmostEqual(horizontal.get_segments()[0][0, 1], np.mean([r["value"] for r in values[:42]]))

    def test_display_options_leave_means_and_tests_unchanged(self):
        values, config = fixture()
        _, base = self.draw(values, config)
        config["distribution"] = dict(log_scale=True, max_points=3, show_violin=False, y_min=.5, y_max=10)
        _, capped = self.draw(values, config)
        self.assertEqual(base["replicate_means"], capped["replicate_means"])
        self.assertEqual([r["p_raw"] for r in base["comparisons"]], [r["p_raw"] for r in capped["comparisons"]])
        self.assertTrue(all(len(a.get_offsets()) == 3 for a in capped["object_artists"]))
        config["distribution"]["show_points"] = False
        _, hidden = self.draw(values, config)
        self.assertEqual(hidden["object_artists"], [])
        self.assertEqual(len(hidden["mean_artists"]), 16)

    def test_brackets_remain_in_figure_with_log_axis_and_fixed_limits(self):
        values, config = fixture()
        config["distribution"] = dict(log_scale=True, y_max=8)
        config["statistics"]["comparisons"].append(dict(a=["Control", "0"], b=["CAPS", "30"]))
        for annotation in ("stars", "pvalue"):
            config["statistics"]["annotation"] = annotation
            fig, layout = self.draw(values, config)
            self.assertEqual(layout["axes"].get_ylim()[1], 8)
            renderer = fig.canvas.get_renderer()
            labels = [t for t in layout["axes"].texts if str(t.get_gid()).startswith("comparison-label")]
            self.assertEqual(len(labels), 3)
            for text in labels + fig.texts + [layout["axes"].title]:
                bounds = text.get_window_extent(renderer)
                self.assertGreaterEqual(bounds.x0, -1, text.get_text())
                self.assertGreaterEqual(bounds.y0, -1, text.get_text())
                self.assertLessEqual(bounds.x1, fig.bbox.width + 1, text.get_text())
                self.assertLessEqual(bounds.y1, fig.bbox.height + 1, text.get_text())

    def test_vector_export_contains_editable_text_and_no_raster_images(self):
        values, config = fixture()
        with tempfile.TemporaryDirectory() as directory:
            files = crs.plot_tiered_distribution(values, config, "ratio", "above", 1.4,
                                                Path(directory) / "figure", ["svg", "pdf", "png"])
            self.assertEqual(len(files), 3)
            svg = (Path(directory) / "figure.svg").read_text()
            self.assertIn("<text", svg)
            self.assertIn("comparison-label", svg)
            self.assertNotIn("<image", svg)
            pdf = (Path(directory) / "figure.pdf").read_bytes()
            self.assertNotIn(b"/Subtype /Image", pdf)
            self.assertNotIn(b"/Subtype /Type3", pdf)

    def test_cli_replays_saved_metric_channel_filters_formats_and_statistics(self):
        values, config = fixture()
        config.update(save_bar_figure=False, analysis=dict(metric="test_ratio", signal_channel="561", require_qc=False),
                      export=dict(formats=["svg"], distribution=True))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for entry in values:
                condition, time = entry["condition"].split(crs.TIER_SEPARATOR)
                rows.append(dict(original_condition=condition, condition=condition, timepoint=time,
                                 replicate=entry["replicate"], image_file=entry["image"] + ".tif",
                                 signal_channel="561", test_ratio=entry["value"], track_id=entry["track_id"]))
            with redirect_stdout(io.StringIO()):
                crs.write_csv(root / "measurements.csv", rows)
                path = root / "plot.json"; path.write_text(json.dumps(config))
                self.assertEqual(crs.main(["--dir", str(root), "--plot-config", str(path)]), 0)
            self.assertEqual(len(list(root.glob("*_distribution.svg"))), 1)
            self.assertEqual(len(list(root.glob("*.png"))), 0)
            audit = json.loads(next(root.glob("*_statistics.json")).read_text())
            self.assertEqual(audit["metric"], "test_ratio")
            self.assertEqual(audit["signal_channel"], "561")
            np.testing.assert_allclose([r["p_adjusted"] for r in audit["comparisons"]], [.003587902076026258]*2)


if __name__ == "__main__":
    unittest.main()
