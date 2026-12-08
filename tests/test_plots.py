"""Figure generation, ordering and palette rules."""

from __future__ import annotations

import copy
import csv
import math
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.collections as mcollections  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import compute_ratio_summary as summary  # noqa: E402

crs = summary

FIELDS = ["condition", "datapoint", "signal_channel", "membrane_enrichment_ratio",
          "image_file", "qc_flags", "replicate", "enrichment_censored"]


def write_dataset(directory: Path, conditions=("Blank", "TRAP", "CAPS-mCherry"),
                  datapoints=("Initial", "Overnight"), replicates=(1, 2, 3), per_group=20):
    rng = random.Random(11)
    for index, condition in enumerate(conditions):
        for datapoint in datapoints:
            path = directory / f"{condition.replace(' ', '_')}_{datapoint}.csv"
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=FIELDS)
                writer.writeheader()
                for replicate in replicates:
                    for i in range(per_group):
                        writer.writerow({
                            "condition": condition, "datapoint": datapoint,
                            "signal_channel": "640",
                            "membrane_enrichment_ratio": max(0.05, rng.gauss(1.0 + index, 0.4)),
                            "image_file": f"{condition}_{datapoint}_r{replicate}_{i // 5}.tif",
                            "qc_flags": "", "replicate": str(replicate),
                            "enrichment_censored": "False",
                        })


class OrderingTests(unittest.TestCase):
    def test_explicit_order_comes_first_then_alphabetical(self):
        result = summary.ordered_categories(
            {"TRAP", "Blank", "CAPS", "Zeta"}, ["Blank", "TRAP"])
        self.assertEqual(result, ["Blank", "TRAP", "CAPS", "Zeta"])

    def test_order_matching_ignores_case_and_padding(self):
        result = summary.ordered_categories({"TRAP-no CPP", "Blank"}, ["  blank ", "trap-NO cpp"])
        self.assertEqual(result, ["Blank", "TRAP-no CPP"])

    def test_names_absent_from_the_data_are_skipped(self):
        result = summary.ordered_categories({"Blank"}, ["Missing", "Blank"])
        self.assertEqual(result, ["Blank"])

    def test_new_categories_are_never_dropped(self):
        # A saved order predating a new condition must not hide it.
        result = summary.ordered_categories({"Blank", "TRAP", "NewCondition"}, ["TRAP", "Blank"])
        self.assertEqual(result, ["TRAP", "Blank", "NewCondition"])

    def test_no_explicit_order_is_alphabetical(self):
        self.assertEqual(summary.ordered_categories({"b", "C", "a"}, None), ["a", "b", "C"])


class PaletteTests(unittest.TestCase):
    def test_series_palette_has_no_repeats(self):
        # A repeated hue means two series share an identity.
        self.assertEqual(len(summary.SERIES_COLOURS), len(set(summary.SERIES_COLOURS)))
        self.assertGreaterEqual(len(summary.SERIES_COLOURS), 8)

    def test_point_palette_is_drawn_from_the_series_palette(self):
        for colour in summary.POINT_COLOURS:
            self.assertIn(colour, summary.SERIES_COLOURS)

    def test_every_point_colour_has_its_own_marker(self):
        # Colour alone must not carry identity in an overlapping scatter.
        self.assertEqual(len(summary.POINT_MARKERS), len(summary.POINT_COLOURS))
        self.assertEqual(len(set(summary.POINT_MARKERS)), len(summary.POINT_MARKERS))

    def test_overflow_colour_is_distinct_from_the_palette(self):
        self.assertNotIn(summary.OTHER_COLOUR, summary.SERIES_COLOURS)


class FigureTests(unittest.TestCase):
    def _run(self, directory, *extra):
        return subprocess.run(
            [sys.executable, str(ROOT / "compute_ratio_summary.py"),
             "--dir", str(directory), "--metric", "membrane_enrichment_ratio",
             "--threshold", "2.0", "--signal-channel", "640", *extra],
            capture_output=True, text=True)

    def test_bar_and_distribution_figures_are_written(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            write_dataset(directory)
            result = self._run(directory)
            self.assertEqual(result.returncode, 0, result.stderr)
            bars = list(directory.glob("analysis_summary_*[!f].png"))
            distribution = list(directory.glob("*_distribution.png"))
            self.assertTrue(bars, "no bar figure written")
            self.assertTrue(distribution, "no distribution figure written")
            for path in bars + distribution:
                self.assertGreater(path.stat().st_size, 20_000, f"{path.name} looks empty")

    def test_ecdf_is_opt_in(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            write_dataset(directory)
            self.assertEqual(self._run(directory).returncode, 0)
            self.assertFalse(list(directory.glob("*_ecdf.png")))
            self.assertEqual(self._run(directory, "--plot-ecdf").returncode, 0)
            self.assertTrue(list(directory.glob("*_ecdf.png")))

    def test_distribution_can_be_turned_off(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            write_dataset(directory)
            result = self._run(directory, "--no-plot-distribution")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(list(directory.glob("*_distribution.png")))

    def test_explicit_order_is_accepted_and_log_scale_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            write_dataset(directory)
            result = self._run(
                directory,
                "--condition-order", "CAPS-mCherry", "Blank", "TRAP",
                "--datapoint-order", "Overnight", "Initial",
                "--distribution-log-scale")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(list(directory.glob("*_distribution.png")))

    def test_single_datapoint_still_produces_both_figures(self):
        # One series means no legend box; the figures must still render.
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            write_dataset(directory, datapoints=("All",))
            result = self._run(directory)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(list(directory.glob("*_distribution.png")))

    def test_more_replicates_than_colours_folds_into_other(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            write_dataset(directory, replicates=(1, 2, 3, 4, 5, 6), per_group=8)
            result = self._run(directory)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("share one neutral 'other' entry", result.stdout)


class LayoutTests(unittest.TestCase):
    """Long names must widen the figure, never shrink the plotting area."""

    def test_condition_named_only_where_it_changes(self):
        pairs = [("A", "one"), ("B", "two"), ("B", "three"), ("C", "four")]
        labels, shown = summary.condition_prefixed_labels(pairs)
        self.assertTrue(shown)
        self.assertEqual(labels, ["A:\none", "B:\ntwo", "three", "C:\nfour"])

    def test_single_condition_needs_no_prefix(self):
        labels, shown = summary.condition_prefixed_labels([("A", "one"), ("A", "two")])
        self.assertFalse(shown)
        self.assertEqual(labels, ["one", "two"])

    def test_legend_estimate_grows_with_label_length(self):
        narrow, _ = summary.legend_size_inches(["short"], "T")
        wide, _ = summary.legend_size_inches(["a" * 60], "T")
        self.assertGreater(wide, narrow)
        self.assertGreater(wide, 3.0)

    def test_axes_keeps_its_size_when_the_legend_is_huge(self):
        import matplotlib.pyplot as plt

        widths = []
        for legend_w in (0.0, 6.0):
            fig, ax = plt.subplots()
            summary.place_axes(fig, ax, 8.0, 5.0, legend_w)
            box = ax.get_position()
            widths.append(box.width * fig.get_size_inches()[0])
            plt.close(fig)
        self.assertAlmostEqual(widths[0], widths[1], places=6)
        self.assertAlmostEqual(widths[0], 8.0, places=6)

    def test_long_labels_rotate_instead_of_stacking(self):
        _, rotation, _ = summary.tick_labels_for(["short", "also short"], 1.4)
        self.assertEqual(rotation, 0)
        _, rotation, alignment = summary.tick_labels_for(
            ["No condition / 30 min_CAPS-GUV+CPN-1 only 2+CaCl2+ionophore outside"], 0.9)
        self.assertEqual(rotation, 30)
        self.assertEqual(alignment, "right")

    def test_wrap_breaks_words_too_long_for_the_slot(self):
        wrapped = summary.wrap_to_width("Intitial_CAPS-GUV+CPN-1", 10)
        self.assertTrue(all(len(line) <= 10 for line in wrapped.split("\n")))


class BarLayoutTests(unittest.TestCase):
    def _sparse(self, directory):
        # 2 conditions x 8 datapoints, but only 8 combinations with data.
        combos = [("CondA", "arm1")] + [("No condition", f"arm{i}") for i in range(2, 9)]
        for index, (condition, datapoint) in enumerate(combos):
            with (directory / f"g{index}.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=FIELDS)
                writer.writeheader()
                for k in range(12):
                    writer.writerow({
                        "condition": condition, "datapoint": datapoint, "signal_channel": "640",
                        "membrane_enrichment_ratio": "2.5", "image_file": f"g{index}_{k // 4}.tif",
                        "qc_flags": "", "replicate": str(k % 3 + 1), "enrichment_censored": "False"})

    def _run(self, directory, *extra):
        return subprocess.run(
            [sys.executable, str(ROOT / "compute_ratio_summary.py"), "--dir", str(directory),
             "--metric", "membrane_enrichment_ratio", "--threshold", "2.0",
             "--signal-channel", "640", "--no-plot-distribution", *extra],
            capture_output=True, text=True)

    def test_sparse_grid_switches_to_a_flat_layout(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            self._sparse(directory)
            result = self._run(directory)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("using a flat bar layout", result.stdout)

    def test_grouped_layout_can_be_forced(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            self._sparse(directory)
            result = self._run(directory, "--bar-layout", "grouped")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("using a flat bar layout", result.stdout)
            self.assertTrue(list(directory.glob("analysis_summary_*.png")))

    def test_full_grid_stays_grouped(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            write_dataset(directory)  # every condition has every datapoint
            result = self._run(directory)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("using a flat bar layout", result.stdout)


class QCReportingTests(unittest.TestCase):
    """A large exclusion count must be attributable to a named rule."""

    def _dataset(self, directory, flag_rows):
        with (directory / "Cond_Initial.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            for index, flags in enumerate(flag_rows):
                writer.writerow({
                    "condition": "Cond", "datapoint": "Initial", "signal_channel": "640",
                    "membrane_enrichment_ratio": "2.5", "image_file": f"i{index % 4}.tif",
                    "qc_flags": flags, "replicate": str(index % 3 + 1),
                    "enrichment_censored": "False",
                })

    def _run(self, directory, *extra):
        return subprocess.run(
            [sys.executable, str(ROOT / "compute_ratio_summary.py"), "--dir", str(directory),
             "--metric", "membrane_enrichment_ratio", "--threshold", "2.0",
             "--signal-channel", "640", "--no-plot-distribution", *extra],
            capture_output=True, text=True)

    def test_flag_breakdown_is_printed_and_counted(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            self._dataset(directory, ["touches_image_edge"] * 30 + ["low_circularity"] * 8
                          + ["touches_image_edge;low_lumen_snr"] * 5 + [""] * 57)
            result = self._run(directory)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("QC flags raised", result.stdout)
            self.assertIn("touches_image_edge", result.stdout)
            # 30 alone plus 5 shared with another flag.
            self.assertRegex(result.stdout, r"touches_image_edge\s+35")
            self.assertRegex(result.stdout, r"low_circularity\s+8")

    def test_flag_counts_reach_the_summary_csv(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            self._dataset(directory, ["touches_image_edge"] * 10 + [""] * 20)
            out_csv = directory / "summary.csv"
            result = self._run(directory, "--out-csv", str(out_csv),
                               "--out-plot", str(directory / "summary.png"))
            self.assertEqual(result.returncode, 0, result.stderr)
            with out_csv.open(newline="") as handle:
                record = next(csv.DictReader(handle))
            self.assertIn("touches_image_edge=10", record["qc_flag_counts"])
            self.assertEqual(record["n_excluded_by_qc"], "10")

    def test_tolerating_a_flag_restores_those_vesicles(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            self._dataset(directory, ["high_aspect_ratio"] * 10 + ["low_circularity"] * 5 + [""] * 20)
            strict = self._run(directory)
            tolerant = self._run(directory, "--allow-qc-flags", "high_aspect_ratio")
            self.assertIn("Analysed 20 vesicles", strict.stdout)
            self.assertIn("Analysed 30 vesicles", tolerant.stdout)


class CollectedValuesTests(unittest.TestCase):
    def test_distribution_uses_the_same_rows_as_the_percentage(self):
        rows = [
            {"condition": "A", "datapoint": "D", "signal_channel": "640", "replicate": "1",
             "metric_x": "2.0", "image_file": "keep.tif", "qc_flags": ""},
            {"condition": "A", "datapoint": "D", "signal_channel": "640", "replicate": "1",
             "metric_x": "9.0", "image_file": "drop.tif", "qc_flags": "touches_image_edge"},
            {"condition": "A", "datapoint": "D", "signal_channel": "640", "replicate": "2",
             "metric_x": "3.0", "image_file": "excluded.tif", "qc_flags": ""},
        ]
        values = summary.collect_values(rows, "metric_x", True, [], ["excluded"], "640")
        self.assertEqual([v["value"] for v in values], [2.0])
        self.assertEqual(values[0]["replicate"], "rep1")


if __name__ == "__main__":
    unittest.main(verbosity=2)


class PlotConfigTests(unittest.TestCase):
    """The Step 6 figure hierarchy: x-axis choice, labels, colours, order."""

    CONFIG = {
        "plot_config_version": 2,
        "x_axis_level": "condition",
        "level_names": {"timepoint": "Shock duration"},
        "levels": {
            "condition": {"aliases": {"Heat": "Heat shock"}, "order": ["Heat", "Cold"]},
            "timepoint": {"aliases": {}, "order": ["5min", "10min", "45min"]},
        },
        "legend_entries": [
            {"values": {"timepoint": t, "subcondition": "MscL", "sub_2": "", "sub_3": ""},
             "label": label, "color": colour}
            for t, label, colour in (
                ("5min", "5 min", "#eb6834"),
                ("10min", "10 min", "#1baf7a"),
                ("45min", "45 min", "#4a3aa7"),
            )
        ],
    }

    @staticmethod
    def _rows(subcondition_output="MscL"):
        rows = []
        for condition in ("Heat", "Cold"):
            for timepoint in ("45min", "5min", "10min"):
                rows.append({
                    "original_condition": condition, "condition": condition,
                    "timepoint": timepoint, "analysis_timepoint": timepoint,
                    "subcondition": "MscL", "analysis_subcondition": subcondition_output,
                    "subsubcondition": "", "subsubsubcondition": "",
                    "datapoint": timepoint, "replicate": "1",
                })
        return rows

    def _apply(self, rows):
        return crs.apply_plot_config(rows, copy.deepcopy(self.CONFIG))

    def test_x_axis_values_are_relabelled_and_ordered(self):
        x_order, _series, _colours = self._apply(self._rows())
        self.assertEqual(x_order, ["Heat shock", "Cold"])

    def test_series_follow_the_configured_order_not_the_file_order(self):
        _x, series, _colours = self._apply(self._rows())
        self.assertEqual(series, ["5 min", "10 min", "45 min"])

    def test_explicit_colours_are_returned_per_series(self):
        _x, _series, colours = self._apply(self._rows())
        self.assertEqual(colours["45 min"], "#4a3aa7")

    def test_step_four_relabel_does_not_lose_labels_or_colours(self):
        """The whole point of keying on original values rather than output ones."""
        before = self._apply(self._rows("MscL"))
        after = self._apply(self._rows("MscL-SUV renamed downstream"))
        self.assertEqual(before, after)

    def test_x_axis_level_can_be_any_grouping_level(self):
        config = copy.deepcopy(self.CONFIG)
        config["x_axis_level"] = "timepoint"
        config["legend_entries"] = []
        rows = self._rows()
        x_order, series, _colours = crs.apply_plot_config(rows, config)
        self.assertEqual(x_order, ["5min", "10min", "45min"])
        self.assertEqual(set(series), {"Heat shock · MscL", "Cold · MscL"})

    def test_rows_are_rewritten_so_downstream_grouping_follows(self):
        rows = self._rows()
        self._apply(rows)
        self.assertEqual(
            {(row["condition"], row["datapoint"]) for row in rows},
            {(c, d) for c in ("Heat shock", "Cold") for d in ("5 min", "10 min", "45 min")},
        )

    def test_default_label_falls_back_to_the_joined_level_values(self):
        config = copy.deepcopy(self.CONFIG)
        config["legend_entries"] = []
        _x, series, _colours = crs.apply_plot_config(self._rows(), config)
        self.assertTrue(all("·" in label for label in series))

    def test_series_colour_prefers_an_explicit_override(self):
        crs.SERIES_COLOUR_OVERRIDES.clear()
        self.assertEqual(crs.series_colour(0, "x"), crs.SERIES_COLOURS[0])
        crs.SERIES_COLOUR_OVERRIDES["x"] = "#123456"
        try:
            self.assertEqual(crs.series_colour(0, "x"), "#123456")
        finally:
            crs.SERIES_COLOUR_OVERRIDES.clear()

    def test_unknown_x_axis_level_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.json"
            path.write_text(json.dumps(
                {"plot_config_version": 2, "x_axis_level": "nonsense"}))
            with self.assertRaises(ValueError):
                crs.load_plot_config(path)

    def test_unsupported_config_version_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.json"
            path.write_text(json.dumps({"plot_config_version": 99}))
            with self.assertRaises(ValueError):
                crs.load_plot_config(path)


class TieredBarTests(unittest.TestCase):
    """The x-axis label table: ordering, merging, colour, labels and export."""

    @staticmethod
    def _rows(design):
        rows = []
        for condition, inner in design.items():
            for shock, rate in inner.items():
                for replicate in (1, 2, 3):
                    for index in range(10):
                        value = 2.0 if index < rate * 10 else 1.0
                        rows.append({
                            "image_file": f"{condition}_{shock}_r{replicate}_{index}.tif",
                            "signal_channel": "640",
                            "original_condition": condition, "condition": condition,
                            "timepoint": "", "analysis_timepoint": "",
                            "subcondition": "S", "analysis_subcondition": "S",
                            "subsubcondition": shock, "analysis_subsubcondition": shock,
                            "subsubsubcondition": "",
                            "datapoint": shock, "replicate": str(replicate),
                            "qc_pass": "True", "qc_flags": "",
                            "enrichment_censored": "False",
                            "membrane_enrichment_ratio": f"{value:.2f}",
                        })
        return rows

    DESIGN = {"Control": {"Initial": 0.2, "None": 0.3, "Low": 0.3, "High": 0.2},
              "MscL": {"Initial": 0.1, "Low": 0.4, "High": 0.7}}

    CONFIG = {
        "plot_config_version": 3,
        "tiers": [{"level": "sub_2", "display_name": "Shock level"},
                  {"level": "condition", "display_name": "Condition"}],
        "levels": {
            "sub_2": {"aliases": {}, "order": ["Initial", "None", "Low", "High"]},
            "condition": {"aliases": {"MscL": "MscL cells"},
                          "order": ["Control", "MscL"]},
        },
        "title": "Test", "y_label": "", "x_label": "",
        "show_legend": False,
        "figure": {"base_font": 10, "height_in": 3.5, "dpi": 100},
    }

    def _records(self, config=None, design=None):
        rows = self._rows(design or self.DESIGN)
        crs.apply_tier_config(rows, copy.deepcopy(config or self.CONFIG))
        records, _per_image = crs.summarise(
            rows, "membrane_enrichment_ratio", 1.4, "above", True, [], [], "640")
        return records

    def test_one_bar_per_combination_present_in_the_data(self):
        records = self._records()
        columns = crs.resolve_tier_columns(records, copy.deepcopy(self.CONFIG))
        self.assertEqual(len(columns), 7)

    def test_columns_are_grouped_by_the_outer_row_then_ordered_by_the_inner(self):
        records = self._records()
        columns = crs.resolve_tier_columns(records, copy.deepcopy(self.CONFIG))
        self.assertEqual(
            [(c["values"][1], c["values"][0]) for c in columns],
            [("Control", "Initial"), ("Control", "None"), ("Control", "Low"),
             ("Control", "High"), ("MscL", "Initial"), ("MscL", "Low"), ("MscL", "High")],
        )

    def test_a_gap_is_inserted_where_the_outer_row_changes(self):
        records = self._records()
        columns = crs.resolve_tier_columns(records, copy.deepcopy(self.CONFIG))
        steps = [round(b["x"] - a["x"], 3) for a, b in zip(columns, columns[1:])]
        self.assertEqual(steps.count(1.0), 5)
        self.assertEqual(len([s for s in steps if s > 1.0]), 1)

    def test_outer_row_merges_into_one_cell_per_group(self):
        records = self._records()
        columns = crs.resolve_tier_columns(records, copy.deepcopy(self.CONFIG))
        rows = crs._tier_cells(columns, 2)
        self.assertEqual(len(rows[0]), 7)          # inner row: one cell per bar
        self.assertEqual(len(rows[1]), 2)          # outer row: Control, MscL
        self.assertEqual([c["text"] for c in rows[1]], ["Control", "MscL cells"])

    def test_identical_inner_labels_in_different_groups_do_not_merge(self):
        """'High' appears under both conditions and must stay two cells."""
        records = self._records()
        columns = crs.resolve_tier_columns(records, copy.deepcopy(self.CONFIG))
        inner = crs._tier_cells(columns, 2)[0]
        self.assertEqual(sum(1 for cell in inner if cell["text"] == "High"), 2)

    def test_colour_comes_from_the_first_table_row(self):
        records = self._records()
        config = copy.deepcopy(self.CONFIG)
        fig = plt.figure()
        try:
            layout = crs.draw_tiered_bar_figure(
                fig, records, config, "membrane_enrichment_ratio", "above", 1.4)
        finally:
            plt.close(fig)
        by_label = {c["colour_label"]: c for c in layout["columns"]}
        self.assertEqual(set(by_label), {"Initial", "None", "Low", "High"})
        # The same shock level is the same colour under both conditions.
        highs = [c for c in layout["columns"] if c["colour_label"] == "High"]
        self.assertEqual(len(highs), 2)
        self.assertEqual(len({layout["palette"][c["colour_label"]] for c in highs}), 1)

    def test_display_names_replace_the_raw_values(self):
        config = copy.deepcopy(self.CONFIG)
        config["levels"]["sub_2"]["aliases"] = {"None": "No shock"}
        records = self._records(config)
        columns = crs.resolve_tier_columns(records, config)
        self.assertIn("No shock", [c["display"][0] for c in columns])

    def test_a_single_row_table_is_allowed(self):
        config = copy.deepcopy(self.CONFIG)
        config["tiers"] = [{"level": "condition", "display_name": "Condition"}]
        records = self._records(config)
        columns = crs.resolve_tier_columns(records, config)
        self.assertEqual(len(columns), 2)

    def test_three_row_table_orders_outermost_first(self):
        config = copy.deepcopy(self.CONFIG)
        config["tiers"] = [
            {"level": "sub_2", "display_name": "Shock"},
            {"level": "subcondition", "display_name": "Prep"},
            {"level": "condition", "display_name": "Condition"},
        ]
        config["levels"]["subcondition"] = {"aliases": {}, "order": ["S"]}
        records = self._records(config)
        columns = crs.resolve_tier_columns(records, config)
        self.assertEqual(len(columns), 7)
        rows = crs._tier_cells(columns, 3)
        self.assertEqual(len(rows), 3)
        self.assertEqual(len(rows[2]), 2)

    def test_missing_tiers_is_an_error_not_an_empty_figure(self):
        config = copy.deepcopy(self.CONFIG)
        config["tiers"] = []
        with self.assertRaises(ValueError):
            crs.apply_tier_config(self._rows(self.DESIGN), config)

    def test_fraction_scale_puts_the_axis_on_zero_to_one(self):
        config = copy.deepcopy(self.CONFIG)
        config["figure"]["y_scale"] = "fraction"
        records = self._records(config)
        fig = plt.figure()
        try:
            layout = crs.draw_tiered_bar_figure(
                fig, records, config, "membrane_enrichment_ratio", "above", 1.4)
            self.assertLessEqual(layout["axes"].get_ylim()[1], 1.0)
        finally:
            plt.close(fig)

    def test_axis_headroom_is_not_locked_to_one_hundred_percent(self):
        design = {"Control": {"Initial": 0.1, "Low": 0.2}}
        records = self._records(design=design)
        fig = plt.figure()
        try:
            layout = crs.draw_tiered_bar_figure(
                fig, records, copy.deepcopy(self.CONFIG),
                "membrane_enrichment_ratio", "above", 1.4)
            self.assertLess(layout["axes"].get_ylim()[1], 100.0)
        finally:
            plt.close(fig)

    def test_explicit_y_max_is_respected(self):
        config = copy.deepcopy(self.CONFIG)
        config["figure"]["y_max"] = 75.0
        records = self._records(config)
        fig = plt.figure()
        try:
            layout = crs.draw_tiered_bar_figure(
                fig, records, config, "membrane_enrichment_ratio", "above", 1.4)
            self.assertEqual(layout["axes"].get_ylim()[1], 75.0)
        finally:
            plt.close(fig)

    def test_every_requested_format_is_written(self):
        records = self._records()
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir) / "figure_above_1.4_640"
            written = crs.plot_tiered_bars(
                records, copy.deepcopy(self.CONFIG), "membrane_enrichment_ratio",
                "above", 1.4, base, ["png", "pdf", "svg"])
            self.assertEqual([p.name for p in written], [
                "figure_above_1.4_640.png",
                "figure_above_1.4_640.pdf",
                "figure_above_1.4_640.svg",
            ])
            for path in written:
                self.assertTrue(path.exists() and path.stat().st_size > 0)

    def test_a_dotted_threshold_survives_the_filename(self):
        """with_suffix() would turn '..._1.4_640' into '..._1.png'."""
        records = self._records()
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir) / "summary_above_1.4_640"
            written = crs.plot_tiered_bars(
                records, copy.deepcopy(self.CONFIG), "membrane_enrichment_ratio",
                "above", 1.4, base, ["png"])
            self.assertEqual(written[0].name, "summary_above_1.4_640.png")

    def test_v3_config_loads_and_rejects_an_unknown_level(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            good = Path(temp_dir) / "good.json"
            good.write_text(json.dumps(self.CONFIG))
            self.assertTrue(crs.load_plot_config(good)["tiers"])
            bad = Path(temp_dir) / "bad.json"
            bad.write_text(json.dumps(
                {"plot_config_version": 3, "tiers": [{"level": "nonsense"}]}))
            with self.assertRaises(ValueError):
                crs.load_plot_config(bad)


class FontControlTests(unittest.TestCase):
    """Per-element font sizes, and keeping table text inside its cell."""

    def test_auto_roles_scale_off_the_base_size(self):
        fonts = crs.resolve_fonts({"base_font": 10.0})
        self.assertEqual(fonts["tick"], 10.0)
        self.assertAlmostEqual(fonts["title"], 14.5)
        self.assertAlmostEqual(fonts["value"], 9.0)

    def test_moving_the_base_size_moves_every_auto_role(self):
        small = crs.resolve_fonts({"base_font": 8.0})
        large = crs.resolve_fonts({"base_font": 16.0})
        for role in crs.FONT_ROLES:
            with self.subTest(role=role):
                self.assertAlmostEqual(large[role], small[role] * 2.0)

    def test_an_explicit_size_overrides_only_that_role(self):
        fonts = crs.resolve_fonts({"base_font": 10.0, "fonts": {"title": 24.0}})
        self.assertEqual(fonts["title"], 24.0)
        self.assertEqual(fonts["tick"], 10.0)

    def test_zero_and_junk_mean_auto(self):
        for value in (0, 0.0, "", None, "nonsense"):
            with self.subTest(value=value):
                fonts = crs.resolve_fonts({"base_font": 10.0, "fonts": {"tick": value}})
                self.assertEqual(fonts["tick"], 10.0)

    def test_every_role_is_resolved(self):
        fonts = crs.resolve_fonts({})
        self.assertEqual(set(fonts), set(crs.FONT_ROLES))
        self.assertTrue(all(size > 0 for size in fonts.values()))

    def test_cell_text_breaks_at_hyphens_not_through_words(self):
        # The reported bug: "Unbound CAPS-deltaCPP" came out as
        # "Unbound CAP" / "S-deltaCPP", splitting the middle of a token.
        wrapped = crs.wrap_cell_text("Unbound CAPS-deltaCPP", 11)
        self.assertIn("CAPS-", wrapped)
        self.assertNotIn("CAP\nS", wrapped)

    def test_shrink_stops_at_the_floor_instead_of_vanishing(self):
        fig = plt.figure(figsize=(4, 3))
        try:
            text = fig.text(0.5, 0.5, "a very long label indeed", fontsize=12)
            renderer = crs._measurement_renderer(fig)
            size = crs.shrink_text_to_fit(text, renderer, 1.0, 1.0, min_size=5.0)
            self.assertGreaterEqual(size, 5.0)
        finally:
            plt.close(fig)

    def test_shrink_leaves_text_that_already_fits_alone(self):
        fig = plt.figure(figsize=(6, 4))
        try:
            text = fig.text(0.5, 0.5, "ok", fontsize=10)
            renderer = crs._measurement_renderer(fig)
            size = crs.shrink_text_to_fit(text, renderer, 500.0, 500.0)
            self.assertEqual(size, 10.0)
        finally:
            plt.close(fig)

    def test_table_text_is_shrunk_to_fit_a_narrow_cell(self):
        config = copy.deepcopy(TieredBarTests.CONFIG)
        config["levels"]["sub_2"]["aliases"] = {
            "Initial": "An extremely long construct name that cannot fit"}
        config["figure"]["base_font"] = 12
        records = TieredBarTests()._records(config)
        fig = plt.figure()
        try:
            crs.draw_tiered_bar_figure(fig, records, config,
                                       "membrane_enrichment_ratio", "above", 1.4)
            table_ax = fig.axes[-1]
            sizes = {round(t.get_fontsize(), 3) for t in table_ax.texts}
            self.assertEqual(len(sizes), 1, "the table should use one uniform size")
            self.assertLess(sizes.pop(), 12.0)
        finally:
            plt.close(fig)

    def test_shrinking_can_be_switched_off(self):
        config = copy.deepcopy(TieredBarTests.CONFIG)
        config["levels"]["sub_2"]["aliases"] = {
            "Initial": "An extremely long construct name that cannot fit"}
        config["figure"]["base_font"] = 12
        config["figure"]["shrink_table_text"] = False
        records = TieredBarTests()._records(config)
        fig = plt.figure()
        try:
            crs.draw_tiered_bar_figure(fig, records, config,
                                       "membrane_enrichment_ratio", "above", 1.4)
            table_ax = fig.axes[-1]
            self.assertEqual({round(t.get_fontsize(), 3) for t in table_ax.texts}, {12.0})
        finally:
            plt.close(fig)


class ReplicateLevelTests(unittest.TestCase):
    """Replicate is selectable as a hierarchy level like any other."""

    def test_replicate_is_a_grouping_level_everywhere(self):
        import experiment_metadata as em

        self.assertIn("replicate", em.GROUPING_LEVEL_KEYS)
        self.assertIn("replicate", crs.PLOT_LEVELS)
        self.assertIn("replicate", crs.ORIGINAL_COLUMNS)
        self.assertIn("replicate", crs.DISPLAY_COLUMNS)

    def test_replicate_can_be_a_table_row(self):
        config = copy.deepcopy(TieredBarTests.CONFIG)
        config["tiers"] = [
            {"level": "replicate", "display_name": "Replicate"},
            {"level": "sub_2", "display_name": "Shock level"},
            {"level": "condition", "display_name": "Condition"},
        ]
        config["levels"]["replicate"] = {"aliases": {"1": "rep1", "2": "rep2",
                                                     "3": "rep3"},
                                         "order": ["1", "2", "3"]}
        records = TieredBarTests()._records(config)
        columns = crs.resolve_tier_columns(records, config)
        # 7 combinations x 3 replicates.
        self.assertEqual(len(columns), 21)
        self.assertEqual(crs._tier_cells(columns, 3)[2].__len__(), 2)

    def test_replicate_can_drive_the_colours(self):
        config = copy.deepcopy(TieredBarTests.CONFIG)
        config["tiers"] = [
            {"level": "replicate", "display_name": "Replicate"},
            {"level": "condition", "display_name": "Condition"},
        ]
        config["levels"]["replicate"] = {"aliases": {"1": "rep1", "2": "rep2",
                                                     "3": "rep3"},
                                         "order": ["1", "2", "3"]}
        records = TieredBarTests()._records(config)
        fig = plt.figure()
        try:
            layout = crs.draw_tiered_bar_figure(
                fig, records, config, "membrane_enrichment_ratio", "above", 1.4)
            self.assertEqual(set(layout["palette"]), {"rep1", "rep2", "rep3"})
        finally:
            plt.close(fig)

    def test_a_v2_config_is_unaffected_by_the_new_level(self):
        """Legend keys saved before replicate existed must still match."""
        rows = PlotConfigTests._rows()
        x_order, series, colours = crs.apply_plot_config(
            rows, copy.deepcopy(PlotConfigTests.CONFIG))
        self.assertEqual(series, ["5 min", "10 min", "45 min"])
        self.assertEqual(colours["45 min"], "#4a3aa7")


class TieredDistributionTests(unittest.TestCase):
    """The distribution figure must use the bar chart's columns exactly."""

    def _values_and_records(self, config):
        rows = TieredBarTests._rows(TieredBarTests.DESIGN)
        crs.apply_tier_config(rows, config)
        records, _per_image = crs.summarise(
            rows, "membrane_enrichment_ratio", 1.4, "above", True, [], [], "640")
        values = crs.collect_values(
            rows, "membrane_enrichment_ratio", True, [], [], "640")
        return values, records

    def test_it_has_the_same_columns_as_the_bar_chart(self):
        config = copy.deepcopy(TieredBarTests.CONFIG)
        values, records = self._values_and_records(config)
        bars = plt.figure()
        dist = plt.figure()
        try:
            bar_layout = crs.draw_tiered_bar_figure(
                bars, records, config, "membrane_enrichment_ratio", "above", 1.4)
            dist_layout = crs.draw_tiered_distribution_figure(
                dist, values, config, "membrane_enrichment_ratio", "above", 1.4)
            self.assertEqual(
                [tuple(c["values"]) for c in bar_layout["columns"]],
                [tuple(c["values"]) for c in dist_layout["columns"]],
            )
            self.assertEqual(bar_layout["palette"], dist_layout["palette"])
            # SuperPlots reserve additional space for the experiment legend and caption.
            self.assertGreaterEqual(dist_layout["size_inches"][1], bar_layout["size_inches"][1])
        finally:
            plt.close(bars)
            plt.close(dist)

    def test_all_table_rows_are_honoured_not_just_the_first(self):
        # The old behaviour pooled everything the outer rows distinguished,
        # collapsing 7 columns into 4.
        config = copy.deepcopy(TieredBarTests.CONFIG)
        values, _records = self._values_and_records(config)
        fig = plt.figure()
        try:
            layout = crs.draw_tiered_distribution_figure(
                fig, values, config, "membrane_enrichment_ratio", "above", 1.4)
            self.assertEqual(len(layout["columns"]), 7)
        finally:
            plt.close(fig)

    def test_it_draws_the_same_label_table(self):
        config = copy.deepcopy(TieredBarTests.CONFIG)
        values, _records = self._values_and_records(config)
        fig = plt.figure()
        try:
            crs.draw_tiered_distribution_figure(
                fig, values, config, "membrane_enrichment_ratio", "above", 1.4)
            table_ax = fig.axes[-1]
            texts = {t.get_text().replace("\n", " ") for t in table_ax.texts}
            self.assertIn("Control", texts)
            self.assertIn("MscL cells", texts)
        finally:
            plt.close(fig)

    def test_a_three_row_table_carries_through(self):
        config = copy.deepcopy(TieredBarTests.CONFIG)
        config["tiers"] = [
            {"level": "replicate", "display_name": "Replicate"},
            {"level": "sub_2", "display_name": "Shock"},
            {"level": "condition", "display_name": "Condition"},
        ]
        config["levels"]["replicate"] = {"aliases": {"1": "rep1", "2": "rep2",
                                                     "3": "rep3"},
                                         "order": ["1", "2", "3"]}
        values, _records = self._values_and_records(config)
        fig = plt.figure()
        try:
            layout = crs.draw_tiered_distribution_figure(
                fig, values, config, "membrane_enrichment_ratio", "above", 1.4)
            self.assertEqual(len(layout["columns"]), 21)
        finally:
            plt.close(fig)

    def test_the_distribution_gets_its_own_y_label(self):
        config = copy.deepcopy(TieredBarTests.CONFIG)
        config["y_label"] = "Percent crossing threshold"
        config["distribution_y_label"] = "Enrichment ratio"
        values, _records = self._values_and_records(config)
        fig = plt.figure()
        try:
            layout = crs.draw_tiered_distribution_figure(
                fig, values, config, "membrane_enrichment_ratio", "above", 1.4)
            self.assertEqual(layout["axes"].get_ylabel(), "Enrichment ratio")
        finally:
            plt.close(fig)

    def test_the_y_label_falls_back_to_the_metric_name(self):
        config = copy.deepcopy(TieredBarTests.CONFIG)
        config["y_label"] = "Percent crossing threshold"
        values, _records = self._values_and_records(config)
        fig = plt.figure()
        try:
            layout = crs.draw_tiered_distribution_figure(
                fig, values, config, "membrane_enrichment_ratio", "above", 1.4)
            self.assertEqual(layout["axes"].get_ylabel(), "membrane_enrichment_ratio")
        finally:
            plt.close(fig)

    def test_empty_values_raise_rather_than_drawing_an_empty_panel(self):
        fig = plt.figure()
        try:
            with self.assertRaises(ValueError):
                crs.draw_tiered_distribution_figure(
                    fig, [], copy.deepcopy(TieredBarTests.CONFIG),
                    "membrane_enrichment_ratio", "above", 1.4)
        finally:
            plt.close(fig)

    def test_every_requested_format_is_written(self):
        config = copy.deepcopy(TieredBarTests.CONFIG)
        values, _records = self._values_and_records(config)
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir) / "dist_above_1.4_640"
            written = crs.plot_tiered_distribution(
                values, config, "membrane_enrichment_ratio", "above", 1.4,
                base, ["png", "pdf"])
            self.assertEqual([p.name for p in written],
                             ["dist_above_1.4_640.png", "dist_above_1.4_640.pdf"])


class DistributionOptionTests(unittest.TestCase):
    """The distribution figure's own controls: y range, elements, point style.

    The y range matters most: without it a single long-tailed column decides the
    scale for every other one, and the differences worth presenting compress into
    a sliver at the bottom of the axis.
    """

    METRIC = "membrane_enrichment_ratio"

    def _values(self, config):
        rows = TieredBarTests._rows(TieredBarTests.DESIGN)
        crs.apply_tier_config(rows, config)
        return crs.collect_values(rows, self.METRIC, True, [], [], "640")

    def _draw(self, distribution=None, **config_overrides):
        config = copy.deepcopy(TieredBarTests.CONFIG)
        config.update(config_overrides)
        config["distribution"] = dict(superplot=False, show_box=True, show_threshold=True)
        config["distribution"].update(distribution or {})
        values = self._values(config)
        fig = plt.figure()
        try:
            return crs.draw_tiered_distribution_figure(
                fig, values, config, self.METRIC, "above", 1.4), fig
        except Exception:
            plt.close(fig)
            raise

    # ---- defaults ----------------------------------------------------

    def test_classic_mode_retains_its_element_settings(self):
        layout, fig = self._draw()
        try:
            self.assertFalse(layout["options"]["superplot"])
            self.assertTrue(layout["options"]["show_box"])
        finally:
            plt.close(fig)

    def test_unknown_keys_in_the_block_are_ignored(self):
        layout, fig = self._draw({"nonsense": 1, "y_max": 3.0})
        try:
            self.assertNotIn("nonsense", layout["options"])
            self.assertEqual(layout["options"]["y_max"], 3.0)
        finally:
            plt.close(fig)

    # ---- the y range -------------------------------------------------

    def test_an_explicit_y_range_is_honoured_exactly(self):
        layout, fig = self._draw({"y_min": 0.5, "y_max": 3.0})
        try:
            self.assertEqual(layout["axes"].get_ylim(), (0.5, 3.0))
        finally:
            plt.close(fig)

    def test_one_end_may_be_left_on_auto(self):
        fixed, fig = self._draw({"y_max": 2.5})
        try:
            bottom, top = fixed["axes"].get_ylim()
            self.assertEqual(top, 2.5)
        finally:
            plt.close(fig)
        auto, fig = self._draw()
        try:
            # The untouched end still follows the data, not the fixed end.
            self.assertAlmostEqual(bottom, auto["axes"].get_ylim()[0], places=6)
        finally:
            plt.close(fig)

    def test_the_range_survives_the_margins(self):
        """margins() runs first, so an explicit limit must be applied after it."""
        layout, fig = self._draw({"y_min": 1.0, "y_max": 1.2})
        try:
            self.assertEqual(layout["axes"].get_ylim(), (1.0, 1.2))
        finally:
            plt.close(fig)

    def test_an_inverted_range_is_ignored_rather_than_flipping_the_axis(self):
        layout, fig = self._draw({"y_min": 4.0, "y_max": 1.0})
        try:
            bottom, top = layout["axes"].get_ylim()
            self.assertLess(bottom, top)
        finally:
            plt.close(fig)

    def test_blank_and_unparseable_limits_read_as_auto(self):
        for value in ("", None, "abc", float("nan"), float("inf")):
            self.assertIsNone(crs._finite_limit(value))

    def test_a_non_positive_limit_is_dropped_on_a_log_axis(self):
        layout, fig = self._draw({"log_scale": True, "y_min": 0.0, "y_max": 5.0})
        try:
            self.assertEqual(layout["axes"].get_yscale(), "log")
            self.assertGreater(layout["axes"].get_ylim()[0], 0.0)
            self.assertEqual(layout["axes"].get_ylim()[1], 5.0)
        finally:
            plt.close(fig)

    def test_the_log_flag_argument_still_works_without_a_config_block(self):
        """The command-line route passes log_scale positionally."""
        config = copy.deepcopy(TieredBarTests.CONFIG)
        values = self._values(config)
        fig = plt.figure()
        try:
            layout = crs.draw_tiered_distribution_figure(
                fig, values, config, self.METRIC, "above", 1.4, True)
            self.assertEqual(layout["axes"].get_yscale(), "log")
        finally:
            plt.close(fig)

    def test_the_config_block_wins_over_the_log_argument(self):
        config = copy.deepcopy(TieredBarTests.CONFIG)
        config["distribution"] = {"log_scale": False}
        values = self._values(config)
        fig = plt.figure()
        try:
            layout = crs.draw_tiered_distribution_figure(
                fig, values, config, self.METRIC, "above", 1.4, True)
            self.assertEqual(layout["axes"].get_yscale(), "linear")
        finally:
            plt.close(fig)

    # ---- which elements are drawn ------------------------------------

    @staticmethod
    def _violins(ax):
        """Violin bodies. matplotlib 3.10 renamed the class to
        FillBetweenPolyCollection, so match the base class, not the name."""
        return [c for c in ax.collections
                if isinstance(c, mcollections.PolyCollection)]

    @staticmethod
    def _scatters(ax):
        return [c for c in ax.collections
                if isinstance(c, mcollections.PathCollection)]

    def _collection_counts(self, fig, layout):
        ax = layout["axes"]
        return {
            "polys": len(self._violins(ax)),
            "scatters": len(self._scatters(ax)),
            "lines": len(ax.lines),
            "patches": len(ax.patches),
        }

    def test_turning_off_the_violin_removes_it_and_leaves_the_rest(self):
        with_violin, fig_a = self._draw()
        counts_a = self._collection_counts(fig_a, with_violin)
        plt.close(fig_a)
        without, fig_b = self._draw({"show_violin": False})
        counts_b = self._collection_counts(fig_b, without)
        plt.close(fig_b)
        self.assertGreater(counts_a["polys"], counts_b["polys"])
        self.assertEqual(counts_a["scatters"], counts_b["scatters"])

    def test_turning_off_the_points_removes_every_scatter(self):
        layout, fig = self._draw({"show_points": False})
        try:
            self.assertEqual(self._collection_counts(fig, layout)["scatters"], 0)
        finally:
            plt.close(fig)

    def test_turning_off_the_box_removes_its_patches(self):
        with_box, fig_a = self._draw()
        boxes = self._collection_counts(fig_a, with_box)["patches"]
        plt.close(fig_a)
        without, fig_b = self._draw({"show_box": False})
        try:
            self.assertGreater(boxes, 0)
            self.assertEqual(self._collection_counts(fig_b, without)["patches"], 0)
        finally:
            plt.close(fig_b)

    def test_the_threshold_line_can_be_turned_off(self):
        shown, fig_a = self._draw()
        with_line = len(shown["axes"].lines)
        plt.close(fig_a)
        hidden, fig_b = self._draw({"show_threshold": False})
        try:
            self.assertGreater(with_line, len(hidden["axes"].lines))
            self.assertNotIn(
                "threshold",
                " ".join(t.get_text() for t in hidden["axes"].texts),
            )
        finally:
            plt.close(fig_b)

    def test_the_distribution_points_no_longer_follow_the_bar_chart_toggle(self):
        """They shared show_replicate_points, so hiding one hid the other."""
        config = copy.deepcopy(TieredBarTests.CONFIG)
        config.setdefault("figure", {})["show_replicate_points"] = False
        values = self._values(config)
        fig = plt.figure()
        try:
            layout = crs.draw_tiered_distribution_figure(
                fig, values, config, self.METRIC, "above", 1.4)
            self.assertGreater(len(self._scatters(layout["axes"])), 0)
        finally:
            plt.close(fig)

    # ---- point style -------------------------------------------------

    def test_point_size_and_opacity_reach_the_scatter(self):
        layout, fig = self._draw({"point_size": 21.0, "point_alpha": 0.8})
        try:
            scatters = self._scatters(layout["axes"])
            self.assertTrue(scatters)
            self.assertAlmostEqual(float(scatters[0].get_sizes()[0]), 21.0)
            self.assertAlmostEqual(float(scatters[0].get_alpha()), 0.8)
        finally:
            plt.close(fig)

    def test_max_points_subsamples_a_populous_column(self):
        capped, fig_a = self._draw({"max_points": 3})
        sizes_capped = [len(c.get_offsets())
                        for c in self._scatters(capped["axes"])]
        plt.close(fig_a)
        full, fig_b = self._draw({"max_points": 0})
        sizes_full = [len(c.get_offsets())
                      for c in self._scatters(full["axes"])]
        plt.close(fig_b)
        self.assertTrue(all(n <= 3 for n in sizes_capped))
        self.assertGreater(max(sizes_full), 3)

    def test_the_jitter_is_identical_between_two_draws(self):
        """The preview and the saved file must not scatter the points differently."""
        first, fig_a = self._draw()
        offsets_a = [c.get_offsets().tolist()
                     for c in self._scatters(first["axes"])]
        plt.close(fig_a)
        second, fig_b = self._draw()
        offsets_b = [c.get_offsets().tolist()
                     for c in self._scatters(second["axes"])]
        plt.close(fig_b)
        self.assertEqual(offsets_a, offsets_b)

    def test_violin_and_box_widths_scale_the_drawn_shapes(self):
        narrow, fig_a = self._draw({"violin_width": 0.4, "show_points": False})
        narrow_polys = [np.ptp(c.get_paths()[0].vertices[:, 0])
                        for c in self._violins(narrow["axes"])]
        plt.close(fig_a)
        wide, fig_b = self._draw({"violin_width": 1.6, "show_points": False})
        wide_polys = [np.ptp(c.get_paths()[0].vertices[:, 0])
                      for c in self._violins(wide["axes"])]
        plt.close(fig_b)
        self.assertTrue(narrow_polys and wide_polys)
        self.assertLess(max(narrow_polys), max(wide_polys))

    # ---- the columns still match the bar chart ------------------------

    def test_the_options_do_not_disturb_the_shared_columns(self):
        """Whatever is switched on, the columns must stay the bar chart's."""
        config = copy.deepcopy(TieredBarTests.CONFIG)
        rows = TieredBarTests._rows(TieredBarTests.DESIGN)
        crs.apply_tier_config(rows, config)
        records, _ = crs.summarise(rows, self.METRIC, 1.4, "above", True, [], [], "640")
        bars = plt.figure()
        try:
            bar_layout = crs.draw_tiered_bar_figure(
                bars, records, config, self.METRIC, "above", 1.4)
            expected = [tuple(c["values"]) for c in bar_layout["columns"]]
        finally:
            plt.close(bars)

        for block in ({"show_violin": False}, {"show_box": False, "y_max": 2.0},
                      {"log_scale": True}, {"max_points": 2, "point_size": 30.0}):
            layout, fig = self._draw(block)
            try:
                self.assertEqual(
                    [tuple(c["values"]) for c in layout["columns"]], expected,
                    f"columns drifted with {block}")
            finally:
                plt.close(fig)


class DistributionStatisticsTests(unittest.TestCase):
    """The exported table must describe the figure it accompanies.

    Every number here is reconstructable from the CSV alone, which is the point:
    a reader should be able to redraw the box without the source data.
    """

    METRIC = "membrane_enrichment_ratio"

    def _values(self, config):
        rows = TieredBarTests._rows(TieredBarTests.DESIGN)
        crs.apply_tier_config(rows, config)
        return crs.collect_values(rows, self.METRIC, True, [], [], "640")

    def _table(self, config=None, log_scale=False):
        config = config if config is not None else copy.deepcopy(TieredBarTests.CONFIG)
        values = self._values(config)
        return crs.distribution_statistics(values, config, self.METRIC, log_scale, "640")

    # ---- it describes the figure -------------------------------------

    def test_one_row_per_drawn_column_in_the_same_order(self):
        config = copy.deepcopy(TieredBarTests.CONFIG)
        values = self._values(config)
        table = crs.distribution_statistics(values, config, self.METRIC)
        fig = plt.figure()
        try:
            layout = crs.draw_tiered_distribution_figure(
                fig, values, config, self.METRIC, "above", 1.4)
        finally:
            plt.close(fig)
        self.assertEqual([r["column"] for r in table],
                         [" | ".join(c["display"]) for c in layout["columns"]])

    def test_every_vesicle_is_counted_exactly_once(self):
        config = copy.deepcopy(TieredBarTests.CONFIG)
        values = self._values(config)
        table = crs.distribution_statistics(values, config, self.METRIC)
        self.assertEqual(sum(r["n_vesicles"] for r in table), len(values))

    def test_a_three_row_table_produces_a_row_per_combination(self):
        config = copy.deepcopy(TieredBarTests.CONFIG)
        config["tiers"] = [
            {"level": "replicate", "display_name": "Replicate"},
            {"level": "sub_2", "display_name": "Shock"},
            {"level": "condition", "display_name": "Condition"},
        ]
        config["levels"]["replicate"] = {
            "aliases": {"1": "rep1", "2": "rep2", "3": "rep3"},
            "order": ["1", "2", "3"]}
        self.assertEqual(len(self._table(config)), 21)

    # ---- the statistics themselves -----------------------------------

    def test_the_whiskers_match_matplotlib_exactly(self):
        """The CSV must reconstruct the box that was drawn, not an approximation."""
        from matplotlib.cbook import boxplot_stats

        rng = np.random.default_rng(11)
        cases = [
            rng.lognormal(0.3, 0.5, 400),
            np.concatenate([rng.normal(10, 1, 200), [40.0, 41.0, -12.0]]),
            np.array([1.0, 2.0, 9.0]),
            np.full(50, 2.5),
            np.array([7.0]),
        ]
        for data in cases:
            low, high, outliers = crs._whiskers(np.sort(data))
            expected = boxplot_stats(data)[0]
            self.assertAlmostEqual(low, expected["whislo"], places=12)
            self.assertAlmostEqual(high, expected["whishi"], places=12)
            self.assertEqual(outliers, len(expected["fliers"]))

    def test_quartiles_and_iqr_agree_with_each_other(self):
        for row in self._table():
            self.assertAlmostEqual(row["iqr"], row["q3"] - row["q1"], places=12)
            self.assertLessEqual(row["min"], row["q1"])
            self.assertLessEqual(row["q1"], row["median"])
            self.assertLessEqual(row["median"], row["q3"])
            self.assertLessEqual(row["q3"], row["max"])

    def test_percentiles_are_ordered(self):
        for row in self._table():
            ordered = [row["min"], row["p5"], row["p10"], row["q1"], row["median"],
                       row["q3"], row["p90"], row["p95"], row["max"]]
            self.assertEqual(ordered, sorted(ordered), row["column"])

    def test_whiskers_lie_inside_the_data_range(self):
        for row in self._table():
            self.assertGreaterEqual(row["whisker_low"], row["min"])
            self.assertLessEqual(row["whisker_high"], row["max"])

    def test_the_geometric_mean_is_correct_and_below_the_arithmetic_mean(self):
        gm, gsd = crs._geometric_statistics(np.array([1.0, 2.0, 4.0, 8.0]))
        self.assertAlmostEqual(gm, 8.0 ** 0.5, places=12)   # 2.8284...
        self.assertTrue(math.isfinite(gsd))
        for row in self._table():
            if math.isfinite(row["geometric_mean"]):
                self.assertLessEqual(row["geometric_mean"], row["mean"] + 1e-9)

    def test_geometric_statistics_are_blank_rather_than_computed_on_a_subset(self):
        """A geometric mean over 'only the positive ones' is a different quantity."""
        gm, gsd = crs._geometric_statistics(np.array([0.0, 1.0, 2.0]))
        self.assertTrue(math.isnan(gm))
        self.assertTrue(math.isnan(gsd))
        gm, gsd = crs._geometric_statistics(np.array([-1.0, 1.0, 2.0]))
        self.assertTrue(math.isnan(gm))

    def test_sd_and_sem_use_the_sample_convention(self):
        """ddof=1, and the SEM is the pooled-vesicle one its name advertises."""
        config = copy.deepcopy(TieredBarTests.CONFIG)
        values = self._values(config)
        table = crs.distribution_statistics(values, config, self.METRIC)
        # The long table is the authoritative per-column membership.
        by_column = {}
        for row in crs.distribution_values_long(values, config, self.METRIC):
            by_column.setdefault(row["column"], []).append(row["value"])

        for row in table:
            array = np.asarray(by_column[row["column"]], dtype=float)
            expected_sd = float(np.std(array, ddof=1))
            self.assertAlmostEqual(row["sd"], expected_sd, places=9, msg=row["column"])
            self.assertAlmostEqual(row["sem_vesicles"],
                                   expected_sd / math.sqrt(array.size),
                                   places=9, msg=row["column"])

    def test_a_single_vesicle_column_reports_no_spread_rather_than_zero(self):
        summary = crs._geometric_statistics(np.array([3.0]))
        self.assertAlmostEqual(summary[0], 3.0, places=12)
        self.assertTrue(math.isnan(summary[1]))

    # ---- the log axis ------------------------------------------------

    def test_non_positive_values_are_excluded_on_a_log_axis_and_counted(self):
        config = copy.deepcopy(TieredBarTests.CONFIG)
        values = self._values(config)
        values.append({**values[0], "value": -1.0})
        values.append({**values[0], "value": 0.0})
        linear = crs.distribution_statistics(values, config, self.METRIC, False)
        logged = crs.distribution_statistics(values, config, self.METRIC, True)
        self.assertEqual(sum(r["n_excluded_non_positive"] for r in linear), 0)
        self.assertEqual(sum(r["n_excluded_non_positive"] for r in logged), 2)
        self.assertEqual(sum(r["n_vesicles"] for r in logged),
                         sum(r["n_vesicles"] for r in linear) - 2)

    def test_the_log_flag_is_recorded_in_the_table(self):
        self.assertTrue(all(r["log_scale"] for r in self._table(log_scale=True)))
        self.assertFalse(any(r["log_scale"] for r in self._table(log_scale=False)))

    # ---- header safety -----------------------------------------------

    def test_a_level_named_like_a_statistic_does_not_overwrite_it(self):
        config = copy.deepcopy(TieredBarTests.CONFIG)
        config["tiers"] = [
            {"level": "sub_2", "display_name": "median"},
            {"level": "condition", "display_name": "mean"},
        ]
        table = crs.distribution_statistics(self._values(config), config, self.METRIC)
        row = table[0]
        self.assertIsInstance(row["median"], float)
        self.assertIsInstance(row["mean"], float)
        self.assertIn("median_level", row)
        self.assertIn("mean_level", row)

    def test_every_row_has_the_same_keys_so_the_csv_is_rectangular(self):
        table = self._table()
        first = set(table[0])
        for row in table:
            self.assertEqual(set(row), first)

    def test_the_documented_field_list_matches_what_is_written(self):
        row = self._table()[0]
        missing = [f for f in crs.DISTRIBUTION_STAT_FIELDS if f not in row]
        self.assertEqual(missing, [])

    # ---- the per-vesicle table ---------------------------------------

    def test_the_long_table_has_one_row_per_plotted_vesicle(self):
        config = copy.deepcopy(TieredBarTests.CONFIG)
        values = self._values(config)
        table = crs.distribution_statistics(values, config, self.METRIC)
        long_rows = crs.distribution_values_long(values, config, self.METRIC)
        self.assertEqual(len(long_rows), sum(r["n_vesicles"] for r in table))

    def test_the_long_table_joins_the_statistics_table_on_column(self):
        config = copy.deepcopy(TieredBarTests.CONFIG)
        values = self._values(config)
        table = crs.distribution_statistics(values, config, self.METRIC)
        long_rows = crs.distribution_values_long(values, config, self.METRIC)
        self.assertEqual({r["column"] for r in long_rows},
                         {r["column"] for r in table})

    def test_the_long_table_carries_the_replicate_and_image(self):
        config = copy.deepcopy(TieredBarTests.CONFIG)
        row = crs.distribution_values_long(self._values(config), config, self.METRIC)[0]
        for field in crs.DISTRIBUTION_VALUE_FIELDS:
            self.assertIn(field, row)
        self.assertTrue(row["image"])
        self.assertTrue(row["replicate"])

    def test_recomputing_from_the_long_table_reproduces_the_statistics(self):
        """The end-to-end promise: the two exports are consistent."""
        config = copy.deepcopy(TieredBarTests.CONFIG)
        values = self._values(config)
        table = crs.distribution_statistics(values, config, self.METRIC)
        long_rows = crs.distribution_values_long(values, config, self.METRIC)
        by_column = {}
        for row in long_rows:
            by_column.setdefault(row["column"], []).append(row["value"])
        for row in table:
            array = np.asarray(sorted(by_column[row["column"]]), dtype=float)
            self.assertEqual(int(array.size), row["n_vesicles"])
            self.assertAlmostEqual(float(np.mean(array)), row["mean"], places=9)
            self.assertAlmostEqual(float(np.median(array)), row["median"], places=9)
            self.assertAlmostEqual(float(np.percentile(array, 75)), row["q3"], places=9)

    # ---- writing ------------------------------------------------------

    def test_both_tables_write_as_csv(self):
        config = copy.deepcopy(TieredBarTests.CONFIG)
        values = self._values(config)
        with tempfile.TemporaryDirectory() as tmp:
            stats_path = Path(tmp) / "figure_above_1.4_distribution_stats.csv"
            crs.write_csv(stats_path,
                          crs.distribution_statistics(values, config, self.METRIC))
            values_path = Path(tmp) / "figure_above_1.4_distribution_values.csv"
            crs.write_csv(values_path,
                          crs.distribution_values_long(values, config, self.METRIC))
            with stats_path.open(newline="", encoding="utf-8") as handle:
                written = list(csv.DictReader(handle))
            self.assertEqual(len(written), 7)
            self.assertIn("whisker_low", written[0])
            self.assertTrue(values_path.stat().st_size > 1000)
