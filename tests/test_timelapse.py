"""Timelapse mode: Step 1 layout, vesicle matching, corrections, and time courses.

The synthetic experiment plants vesicles whose identity is known at every time
point, moves the whole field between time points (stage drift), lets one
vesicle vanish for a time point, and raises each vesicle's lumen signal by a
known amount per time point. A correct track therefore shows exactly that rise,
and a swapped identity shows up as a jump.
"""

from __future__ import annotations

import ast
import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import experiment_metadata as em  # noqa: E402
import tracking_render as render  # noqa: E402
import vesicle_timecourse as tc  # noqa: E402
import vesicle_tracking as vt  # noqa: E402
from synthetic_timelapse import TIMEPOINTS, plan_field, truth_vesicle, write_timelapse  # noqa: E402


def build_experiment(tmp: Path, fields: dict, vanish: dict = None, shape=(200, 200),
                     permute_labels: bool = False, timepoints=TIMEPOINTS):
    """What Steps 1-3 leave behind: manifest, segmentation images, masks."""
    raw = tmp / "Raw"
    labels = write_timelapse(raw, fields, vanish, shape, timepoints)
    records, errors = em.scan_experiment(raw, folder_roles=["Time-point"],
                                         shared_values={"Condition 1": "CAPS"})
    assert not errors, errors
    segmentation, signal, masks = tmp / "Segmentation", tmp / "Signal" / "561", tmp / "Masks"
    for folder in (segmentation, signal, masks):
        folder.mkdir(parents=True)
    rng = np.random.default_rng(5)
    relabel = {}
    for record in records:
        name = Path(record.source_name).stem.rsplit("_w", 1)[0]
        if record.wavelength == "488":
            shutil.copy2(raw / record.source_relative, segmentation / record.standardized_name)
            mask = labels[(name, record.timepoint)].astype(np.int32)
            if permute_labels:
                # Cellpose numbers objects in no particular order; tracking must
                # never depend on two time points numbering them alike.
                ids = np.unique(mask)[1:]
                new = rng.permutation(ids) + 10
                lut = np.zeros(mask.max() + 1, dtype=np.int32)
                lut[ids] = new
                relabel[(name, record.timepoint)] = dict(zip(new.tolist(), ids.tolist()))
                mask = lut[mask]
            np.save(masks / f"{record.standardized_stem}_cp_masks.npy", mask)
        else:
            shutil.copy2(raw / record.source_relative, signal / record.standardized_name)
    manifest = tmp / "experiment_manifest.json"
    em.write_manifest(manifest, raw, em.DEFAULT_IDENTIFIER_ROLES, records, "488", "561",
                      signal_wavelengths=["561"], folder_roles=["Time-point"],
                      shared_values={"Condition 1": "CAPS"},
                      naming_settings={"timelapse": True})
    return manifest, masks, segmentation, records, relabel


def track_truth(trackset, fields, vanish, relabel=None):
    """Map each track to the set of planted vesicles it contains."""
    names = {}
    for name in fields:
        sub, image = name.split("_")
        names[(sub, int(image))] = name
    result = {}
    for track_id, keys in trackset.tracks().items():
        info = trackset.fields[keys[0][0]]
        values = info.level_values()
        name = names[(values["subcondition"], int(values["image_number"]))]
        planted = set()
        for key in keys:
            label = key[2]
            timepoint = trackset.timepoints[key[1]]
            if relabel:
                label = relabel[(name, timepoint)][label]
            planted.add((name, truth_vesicle(fields[name], vanish, name, key[1], label)))
        result[track_id] = planted
    return result


class TimeLabelTests(unittest.TestCase):
    def test_units_are_read_as_minutes(self):
        self.assertEqual(vt.parse_time_value("5min"), 5.0)
        self.assertEqual(vt.parse_time_value("1.5 hr"), 90.0)
        self.assertEqual(vt.parse_time_value("30s"), 0.5)
        self.assertEqual(vt.parse_time_value("T2_2h"), 120.0)
        self.assertEqual(vt.parse_time_value("2d"), 2880.0)
        self.assertIsNone(vt.parse_time_value("Initial"))
        self.assertIsNone(vt.parse_time_value("T1"))

    def test_axis_uses_real_times_only_when_every_label_parses(self):
        self.assertEqual(vt.time_axis(["0min", "5min", "10min"]), ([0.0, 5.0, 10.0], "Time (min)", True))
        values, label, actual = vt.time_axis(["0h", "2h", "4h"])
        self.assertEqual((values, label, actual), ([0.0, 2.0, 4.0], "Time (h)", True))
        self.assertEqual(vt.time_axis(["0min", "late"]), ([0.0, 1.0], "Time point", False))

    def test_natural_order_puts_5min_before_10min(self):
        self.assertEqual(sorted(["10min", "5min", "0min"], key=em.natural_key),
                         ["0min", "5min", "10min"])


class StepOneTimelapseTests(unittest.TestCase):
    def test_time_point_folders_become_the_time_point_level(self):
        with tempfile.TemporaryDirectory() as tmp:
            fields = {"SubA_1": plan_field(1), "SubB_2": plan_field(2)}
            write_timelapse(Path(tmp) / "Raw", fields)
            records, errors = em.scan_experiment(Path(tmp) / "Raw", folder_roles=["Time-point"],
                                                 shared_values={"Condition 1": "CAPS"})
            self.assertEqual(errors, [])
            self.assertEqual({r.timepoint for r in records}, set(TIMEPOINTS))
            self.assertEqual({r.condition for r in records}, {"CAPS"})
            self.assertEqual(em.find_output_collisions(records), {})
            # The same file name in every time-point folder is one field of view.
            keys = {vt.field_key(r) for r in records if r.wavelength == "488"}
            self.assertEqual(len(keys), 2)

    def test_coverage_reports_missing_fields_and_loose_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "Raw"
            write_timelapse(raw, {"SubA_1": plan_field(1), "SubA_2": plan_field(2)})
            (raw / "10min" / "SubA_2_w1488.tif").unlink()
            shutil.copy2(raw / "0min" / "SubA_1_w1488.tif", raw / "SubA_9_w1488.tif")
            records, _errors = em.scan_experiment(raw, folder_roles=["Time-point"],
                                                  shared_values={"Condition 1": "CAPS"})
            report = vt.timelapse_coverage(records, "488")
            self.assertEqual(report["timepoints"], list(TIMEPOINTS))
            self.assertEqual(report["n_fields"], 2)
            self.assertEqual(len(report["incomplete"]), 1)
            self.assertIn("image 2", report["incomplete"][0][0])
            self.assertEqual(report["incomplete"][0][1], ["10min"])
            self.assertEqual(report["loose"], ["SubA_9_w1488.tif"])


class DriftTests(unittest.TestCase):
    def test_phase_correlation_reports_the_content_displacement(self):
        from synthetic import guv_field
        before, _ = guv_field((160, 160), [(60, 70), (110, 100)], [15, 12], noise=1.0)
        after, _ = guv_field((160, 160), [(67, 61), (117, 91)], [15, 12], noise=1.0, seed=2)
        dy, dx = vt.shift_from_images(before, after)
        self.assertAlmostEqual(dy, 7.0, delta=0.3)
        self.assertAlmostEqual(dx, -9.0, delta=0.3)

    def test_vesicle_positions_give_the_same_answer_without_images(self):
        previous = np.array([[50.0, 50.0], [100.0, 80.0], [140.0, 30.0]])
        current = previous + [5.0, -3.0]
        self.assertEqual(tuple(round(v, 3) for v in vt.shift_from_points(previous, current)),
                         (5.0, -3.0))

    def test_a_still_field_is_not_given_a_drift(self):
        dets = [vt.Detection(1, 0, i + 1, y, x, 500, 12.6, (0, 0, 1, 1))
                for i, (y, x) in enumerate([(50, 50), (100, 80)])]
        moved = [vt.Detection(1, 1, i + 1, d.y + 0.1, d.x, 500, 12.6, (0, 0, 1, 1))
                 for i, d in enumerate(dets)]
        dy, dx, method = vt.estimate_drift(dets, moved)
        self.assertEqual(method, "none")
        self.assertEqual((dy, dx), (0.0, 0.0))


class TrackingAccuracyTests(unittest.TestCase):
    VANISH = {"SubA_1": (2, 2)}

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.fields = {"SubA_1": plan_field(1), "SubA_2": plan_field(2),
                      "SubB_1": plan_field(3, drift_per_step=(-8, 10))}
        cls.manifest, cls.masks, cls.images, _records, cls.relabel = build_experiment(
            cls.tmp, cls.fields, cls.VANISH, permute_labels=True)
        cls.trackset = vt.track_experiment(cls.manifest, cls.masks, cls.images)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_every_track_follows_one_planted_vesicle(self):
        truth = track_truth(self.trackset, self.fields, self.VANISH, self.relabel)
        for track_id, planted in truth.items():
            with self.subTest(track=track_id):
                self.assertEqual(len(planted), 1, planted)
        # 12 planted vesicles, 12 tracks: nothing split, nothing merged.
        self.assertEqual(len(truth), 12)
        self.assertEqual(len({next(iter(p)) for p in truth.values()}), 12)

    def test_a_vesicle_missing_once_is_picked_up_again(self):
        flagged = [r for r in self.trackset.track_summaries() if "gap" in r["flags"]]
        self.assertEqual(len(flagged), 1)
        self.assertEqual(flagged[0]["n_present"], 3)
        self.assertIn("incomplete", flagged[0]["flags"])

    def test_drift_is_measured_per_field(self):
        for info in self.trackset.fields.values():
            frame = info.frames[1]
            expected = (-8, 10) if "SubB" in info.label else (6, -4)
            with self.subTest(field=info.label):
                self.assertAlmostEqual(frame.drift_dy, expected[0], delta=2.0)
                self.assertAlmostEqual(frame.drift_dx, expected[1], delta=2.0)

    def test_the_review_round_trips_through_its_file(self):
        out = self.tmp / "Tracking"
        self.trackset.save(out)
        loaded = vt.load_tracks(out)
        self.assertEqual(loaded.track_of, self.trackset.track_of)
        self.assertEqual(loaded.timepoints, list(TIMEPOINTS))
        self.assertEqual(loaded.counts(), self.trackset.counts())
        import csv
        with (out / vt.TRACKS_CSV).open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), len(self.trackset.detections))
        self.assertTrue((out / vt.DRIFT_CSV).is_file())

    def test_without_gap_closing_the_vanished_vesicle_splits(self):
        params = vt.TrackingParams(max_gap=0)
        trackset = vt.track_experiment(self.manifest, self.masks, self.images, params)
        self.assertEqual(trackset.counts()["tracks"], 13)


class LargeDriftTests(unittest.TestCase):
    def test_drift_larger_than_the_move_limit_is_still_tracked(self):
        # 20 px x 0.233 um = 4.7 um per axis, 6.3 um diagonally: beyond the
        # 5 um limit, so only drift correction can link these.
        fields = {"SubA_1": plan_field(7, shape=(360, 360), n_timepoints=3,
                                       drift_per_step=(20, -18), margin=90)}
        with tempfile.TemporaryDirectory() as tmp:
            manifest, masks, images, _r, _l = build_experiment(
                Path(tmp), fields, shape=(360, 360), timepoints=TIMEPOINTS[:3])
            corrected = vt.track_experiment(manifest, masks, images)
            self.assertEqual(corrected.counts()["complete"], 4)
            self.assertEqual(corrected.counts()["tracks"], 4)
            uncorrected = vt.track_experiment(manifest, masks, images,
                                              vt.TrackingParams(correct_drift=False))
            self.assertGreater(uncorrected.counts()["tracks"], 4)
            # Without images the vesicle positions alone recover the drift.
            positions_only = vt.track_experiment(manifest, masks, None)
            self.assertEqual(positions_only.counts()["complete"], 4)


def _hand_built(points_by_t, labels_by_t=None):
    """A one-field TrackSet from explicit positions, linked by the real linker."""
    info = vt.FieldInfo(1, ("C", "No condition 2", "S", None, None, 1, 1), "C | S | rep1 | image 1")
    timepoints = [f"{t * 5}min" for t in range(len(points_by_t))]
    for t, tp in enumerate(timepoints):
        info.frames[t] = vt.Frame(t, tp, f"C_{tp}_S_rep1_1", f"C_{tp}_S_rep1_1_cp_masks.npy")
    trackset = vt.TrackSet([info], timepoints, vt.TrackingParams())
    by_t = {}
    for t, points in enumerate(points_by_t):
        by_t[t] = []
        for index, (y, x) in enumerate(points):
            label = labels_by_t[t][index] if labels_by_t else index + 1
            det = vt.Detection(1, t, label, float(y), float(x), 500.0, 12.6, (0, 0, 1, 1))
            trackset.detections[det.key] = det
            by_t[t].append(det)
    vt.link_field(trackset, info, by_t)
    for track_id in set(trackset.track_of.values()):
        trackset.status.setdefault(track_id, vt.STATUS_UNREVIEWED)
    trackset.touch()
    return trackset


class AmbiguityTests(unittest.TestCase):
    def test_a_near_tie_is_flagged_for_review(self):
        trackset = _hand_built([[(100, 100), (100, 112)], [(100, 106), (100, 118)]])
        flags = {tid: trackset.track_flags(tid) for tid in trackset.tracks()}
        self.assertTrue(any("ambiguous" in f for f in flags.values()), flags)

    def test_well_separated_vesicles_are_not(self):
        trackset = _hand_built([[(50, 50), (150, 150)], [(51, 50), (151, 150)]])
        for track_id in trackset.tracks():
            self.assertEqual(trackset.track_flags(track_id), [])


class CorrectionTests(unittest.TestCase):
    def setUp(self):
        # Two vesicles far apart over three time points: tracks A and B.
        self.ts = _hand_built([[(50, 50), (150, 150)]] * 3)
        self.a, self.b = sorted(self.ts.tracks())
        self.assertEqual([k[2] for k in self.ts.track_keys(self.a)], [1, 1, 1])

    def labels(self, track_id):
        return [(k[1], k[2]) for k in self.ts.track_keys(track_id)]

    def test_follow_from_here_swaps_the_two_futures(self):
        self.ts.relink(self.a, 1, 2)
        self.assertEqual(self.labels(self.a), [(0, 1), (1, 2), (2, 2)])
        self.assertEqual(self.labels(self.b), [(0, 2), (1, 1), (2, 1)])
        self.assertIn("edited", self.ts.track_flags(self.a))
        self.assertTrue(self.ts.undo())
        self.assertEqual(self.labels(self.a), [(0, 1), (1, 1), (2, 1)])
        self.assertFalse(self.ts.can_undo())

    def test_this_time_point_only_moves_one_vesicle(self):
        self.ts.assign(self.a, 1, 2)
        self.assertEqual(self.labels(self.a), [(0, 1), (1, 2), (2, 1)])
        self.assertEqual(self.labels(self.b), [(0, 2), (2, 2)])
        orphan = self.ts.track_of[(1, 1, 1)]
        self.assertNotIn(orphan, (self.a, self.b))
        self.assertEqual(self.ts.status[orphan], vt.STATUS_UNREVIEWED)

    def test_no_match_leaves_a_gap(self):
        self.ts.assign(self.a, 1, None)
        self.assertEqual(self.labels(self.a), [(0, 1), (2, 1)])
        self.assertIn("gap", self.ts.track_flags(self.a))
        self.assertEqual(self.ts.counts()["tracks"], 3)

    def test_breaking_and_rejoining_a_track(self):
        self.ts.relink(self.a, 1, None)
        self.assertEqual(self.labels(self.a), [(0, 1)])
        piece = self.ts.track_of[(1, 1, 1)]
        self.assertEqual(self.labels(piece), [(1, 1), (2, 1)])
        self.ts.relink(self.a, 1, 1)
        self.assertEqual(self.labels(self.a), [(0, 1), (1, 1), (2, 1)])
        self.assertNotIn(piece, self.ts.status)  # the empty piece is gone

    def test_status_changes_and_accepting_unflagged(self):
        self.ts.assign(self.a, 1, None)  # flags A (gap) and makes an orphan
        accepted = self.ts.accept_unflagged()
        self.assertEqual(accepted, 1)  # only B is clean
        self.assertEqual(self.ts.status[self.b], vt.STATUS_ACCEPTED)
        self.ts.set_status([self.a], vt.STATUS_EXCLUDED)
        self.assertEqual(self.ts.counts()["excluded"], 1)
        self.ts.undo()
        self.assertEqual(self.ts.status[self.a], vt.STATUS_UNREVIEWED)

    def test_edits_survive_saving(self):
        self.ts.relink(self.a, 2, 2)
        self.ts.set_status([self.b], vt.STATUS_ACCEPTED)
        with tempfile.TemporaryDirectory() as tmp:
            self.ts.save(Path(tmp))
            loaded = vt.load_tracks(Path(tmp))
        self.assertEqual(loaded.track_of, self.ts.track_of)
        self.assertEqual(loaded.status, self.ts.status)
        self.assertEqual(loaded.manual, self.ts.manual)
        self.assertEqual([e["action"] for e in loaded.edit_log], ["relink", "status"])

    def test_a_label_that_does_not_exist_is_refused(self):
        with self.assertRaises(KeyError):
            self.ts.assign(self.a, 1, 99)
        self.assertFalse(self.ts.can_undo())

    def test_flagged_and_unreviewed_tracks_are_listed_first(self):
        self.ts.assign(self.a, 1, None)
        self.ts.set_status([self.b], vt.STATUS_ACCEPTED)
        order = [r["track_id"] for r in self.ts.track_summaries()]
        self.assertEqual(order[0], self.a)
        self.assertEqual(order[-1], self.b)


class RenderTests(unittest.TestCase):
    def test_a_crop_at_the_edge_is_padded_not_shifted(self):
        image = np.arange(100, dtype=np.uint8).reshape(10, 10)
        piece = render.crop(image, 0, 0, 2)
        self.assertEqual(piece.shape, (5, 5))
        self.assertEqual(piece[2, 2], image[0, 0])
        self.assertEqual(piece[0, 0], 0)

    def test_outlines_take_the_track_colour_and_the_highlight_sits_outside(self):
        labels = np.zeros((40, 40), dtype=np.int32)
        yy, xx = np.mgrid[0:40, 0:40]
        labels[(yy - 20) ** 2 + (xx - 20) ** 2 <= 64] = 3
        gray = np.full((40, 40), 50, dtype=np.uint8)
        rgb = render.render_frame(gray, labels, {3: (255, 0, 0)}, highlight=3)
        edge = render.label_boundaries(labels, 2)
        self.assertTrue(np.all(rgb[edge] == (255, 0, 0)))
        self.assertTrue(np.any(np.all(rgb[labels == 0] == render.HIGHLIGHT, axis=1)))
        self.assertFalse(np.any(np.all(rgb[labels == 3] == render.HIGHLIGHT, axis=1)))
        self.assertTrue(np.all(rgb[20, 20] == 50))  # the lumen is untouched

    def test_display_scaling_handles_a_blank_plane(self):
        self.assertEqual(render.normalise_for_display(None, (8, 9)).shape, (8, 9))
        flat = render.normalise_for_display(np.ones((4, 4)))
        self.assertEqual(flat.dtype, np.uint8)


class TimeCourseTests(unittest.TestCase):
    """Tracks joined to real Step 4 output from the unmodified measurement code."""

    VANISH = {"SubA_1": (2, 2)}

    @classmethod
    def setUpClass(cls):
        import measure_vesicles
        import compute_ratio_summary as crs

        cls.tmp = Path(tempfile.mkdtemp())
        cls.fields = {"SubA_1": plan_field(1), "SubA_2": plan_field(2),
                      "SubB_1": plan_field(3, drift_per_step=(-8, 10))}
        cls.manifest, masks, images, records, _relabel = build_experiment(
            cls.tmp, cls.fields, cls.VANISH)
        rules = []
        for key in em.branch_keys(records):
            condition, condition_2, timepoint, sub, sub2, sub3, replicate = key
            rules.append({
                "condition": condition, "condition_2": condition_2, "timepoint": timepoint,
                "subcondition": sub, "subsubcondition": sub2, "subsubsubcondition": sub3,
                "replicate": replicate, "include": True, "output_condition": condition,
                "output_condition_2": "", "output_timepoint": timepoint,
                "output_subcondition": sub, "output_subsubcondition": "",
                "output_subsubsubcondition": "",
            })
        plan = cls.tmp / "analysis_plan.json"
        plan.write_text(json.dumps({"plan_version": measure_vesicles.PLAN_VERSION,
                                    "pool_replicates": True, "rules": rules}), encoding="utf-8")
        code = measure_vesicles.main([
            "--mask-dir", str(masks), "--signal-dir", str(cls.tmp / "Signal"),
            "--out-dir", str(cls.tmp / "Results"), "--micron-per-pixel", "0.233",
            "--metadata-manifest", str(cls.manifest), "--analysis-plan", str(plan),
        ])
        assert code == 0
        cls.rows, cls.fieldnames = crs.read_measurement_rows(cls.tmp / "Results")
        cls.trackset = vt.track_experiment(cls.manifest, masks, images)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def long(self, **kwargs):
        options = dict(channel="561", include=tc.INCLUDE_ALL, require_qc=False)
        options.update(kwargs)
        return tc.build_long_table(self.trackset, self.rows, **options)

    def test_every_detection_finds_its_step_four_row(self):
        rows = self.long()
        self.assertEqual(len(rows), len(self.trackset.detections))
        self.assertTrue(all(r["measured"] for r in rows))

    def test_each_track_shows_the_planted_rise_and_keeps_its_identity(self):
        metric = "lumen_background_corrected_mean"
        wide = tc.wide_table(self.long(), metric, self.trackset.timepoints)
        self.assertEqual(len(wide), 12)
        for row in wide:
            values = [row[tp] for tp in self.trackset.timepoints]
            present = [(t, v) for t, v in enumerate(values) if v != ""]
            # lumen = 40 + 5 * vesicle + 10 * t: the same vesicle at every time point
            # gives one whole-number vesicle index.
            indices = {round((v - 40 - 10 * t) / 5) for t, v in present}
            with self.subTest(track=row["track_id"]):
                self.assertEqual(len(indices), 1, values)
                for (t0, v0), (t1, v1) in zip(present, present[1:]):
                    self.assertAlmostEqual((v1 - v0) / (t1 - t0), 10.0, delta=1.0)

    def test_only_accepted_tracks_by_default(self):
        self.assertEqual(tc.build_long_table(self.trackset, self.rows, "561"), [])
        self.trackset.set_status([1, 2], vt.STATUS_ACCEPTED)
        try:
            rows = tc.build_long_table(self.trackset, self.rows, "561", require_qc=False)
            self.assertEqual({r["track_id"] for r in rows}, {1, 2})
        finally:
            self.trackset.undo()

    def test_excluded_tracks_never_appear(self):
        self.trackset.set_status([1], vt.STATUS_EXCLUDED)
        try:
            self.assertNotIn(1, {r["track_id"] for r in self.long()})
        finally:
            self.trackset.undo()

    def test_a_minimum_number_of_time_points(self):
        complete = self.long(min_timepoints=len(TIMEPOINTS))
        self.assertEqual(len({r["track_id"] for r in complete}), 11)

    def test_qc_failures_become_gaps_not_values(self):
        rows = self.long(require_qc=True)
        failed = [r for r in rows if r["qc_excluded"]]
        for row in failed:
            self.assertTrue(math.isnan(tc.usable_value(row, "lumen_to_membrane_ratio")))
        self.assertEqual(len(failed), sum(
            1 for r in self.rows if str(r.get("qc_flags", "")).strip()))

    def test_groups_follow_the_sub_condition(self):
        summary = tc.summary_table(self.long(), "lumen_to_membrane_ratio", self.trackset.timepoints)
        groups = {r["group"] for r in summary}
        self.assertEqual(groups, {"SubA", "SubB"})
        first = [r for r in summary if r["group"] == "SubA" and r["timepoint"] == "0min"][0]
        self.assertEqual(first["n_vesicles"], 8)
        gap = [r for r in summary if r["group"] == "SubA" and r["timepoint"] == "10min"][0]
        self.assertEqual(gap["n_vesicles"], 7)

    def test_metric_list_starts_with_the_publication_readouts(self):
        metrics = tc.metric_columns(self.rows, self.fieldnames)
        self.assertEqual(metrics[:2], ["lumen_to_membrane_ratio", "lumen_to_outside_ratio"])
        self.assertNotIn("vesicle_id", metrics)
        self.assertNotIn("qc_pass", metrics)

    def test_export_writes_tables_and_editable_vector_figures(self):
        with tempfile.TemporaryDirectory() as out:
            written = tc.export_time_course(
                self.trackset, self.rows, Path(out), "lumen_to_membrane_ratio", "561",
                include=tc.INCLUDE_ALL)
            self.assertEqual(written["n_tracks"], 12)
            names = sorted(p.name for p in Path(out).iterdir())
            self.assertEqual(len(names), 9)
            svg = next(Path(out).glob("*traces*.svg")).read_text(encoding="utf-8")
            self.assertIn("<text", svg)  # text stays text for Illustrator
            wide = (Path(out) / "time_course__wide__561__lumen_to_membrane_ratio.csv").read_text()
            self.assertIn("0min,5min,10min,15min", wide.splitlines()[0])

    def test_step_four_tables_are_left_alone(self):
        before = sorted(p.name for p in (self.tmp / "Results").iterdir())
        with tempfile.TemporaryDirectory() as out:
            tc.export_time_course(self.trackset, self.rows, Path(out), "lumen_to_membrane_ratio",
                                  "561", include=tc.INCLUDE_ALL)
        self.assertEqual(sorted(p.name for p in (self.tmp / "Results").iterdir()), before)

    def test_the_command_line_tools(self):
        out = self.tmp / "cli"
        self.assertEqual(vt.main(["--manifest", str(self.manifest), "--mask-dir",
                                  str(self.tmp / "Masks"), "--out-dir", str(out)]), 0)
        # A second run must not silently throw away a review.
        self.assertEqual(vt.main(["--manifest", str(self.manifest), "--mask-dir",
                                  str(self.tmp / "Masks"), "--out-dir", str(out)]), 2)
        self.assertEqual(tc.main(["--tracking-dir", str(out), "--results-dir",
                                  str(self.tmp / "Results"), "--out-dir", str(out / "tc"),
                                  "--include", "all"]), 0)
        self.assertTrue(any((out / "tc").glob("*heatmap*.png")))


class TimelapseGuiContractTests(unittest.TestCase):
    """The timelapse tabs' wiring, checked without PyQt6."""

    @classmethod
    def setUpClass(cls):
        cls.gui_source = (ROOT / "vesicle_analysis_gui.py").read_text(encoding="utf-8")
        cls.gui_tree = ast.parse(cls.gui_source)
        cls.tl_source = (ROOT / "timelapse_gui.py").read_text(encoding="utf-8")
        cls.tl_tree = ast.parse(cls.tl_source)

    def _method(self, tree, source, class_name, method):
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == method:
                        return ast.get_source_segment(source, item)
        self.fail(f"{class_name}.{method} not found")

    #: Slots inherited from Qt itself.
    QT_SLOTS = {"accept", "reject", "close", "update", "show", "hide"}

    def test_every_connected_slot_exists(self):
        for class_node in [n for n in self.tl_tree.body if isinstance(n, ast.ClassDef)]:
            defined = {n.name for n in class_node.body if isinstance(n, ast.FunctionDef)}
            assigned = {n.attr for n in ast.walk(class_node)
                        if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)
                        and isinstance(n.value, ast.Name) and n.value.id == "self"}
            for node in ast.walk(class_node):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                        and node.func.attr == "connect":
                    for argument in node.args:
                        if isinstance(argument, ast.Attribute) and isinstance(argument.value, ast.Name) \
                                and argument.value.id == "self":
                            with self.subTest(cls=class_node.name, slot=argument.attr):
                                self.assertTrue(argument.attr in defined | assigned | self.QT_SLOTS)

    def test_the_timelapse_tabs_start_hidden(self):
        body = self._method(self.gui_tree, self.gui_source, "VesicleAnalysisGUI", "init_ui")
        self.assertIn("self.tabs.set_timelapse_visible(False)", body)
        self.assertIn("PipelineTabWidget()", body)
        self.assertLess(body.index("register_steps("), body.index("TrackingTab()"))

    def test_step_one_drives_the_tab_visibility(self):
        body = self._method(self.gui_tree, self.gui_source, "VesicleAnalysisGUI",
                            "setup_sequential_workflow")
        self.assertIn("timelapse_changed.connect(self.tabs.set_timelapse_visible)", body)

    def test_timelapse_lives_inside_the_confocal_system(self):
        body = self._method(self.gui_tree, self.gui_source, "FileOrganizationTab", "is_timelapse")
        self.assertIn("not self.is_cytation()", body)

    def test_a_normal_manifest_is_unchanged(self):
        body = self._method(self.gui_tree, self.gui_source, "FileOrganizationTab", "naming_settings")
        self.assertIn('{"timelapse": True} if self.is_timelapse() else {}', body)

    def test_step_numbers_map_to_pages_not_positions(self):
        body = self._method(self.tl_tree, self.tl_source, "PipelineTabWidget", "setCurrentIndex")
        self.assertIn("self.show_step(index)", body)

    def test_tracking_output_may_not_sit_in_the_step_four_results(self):
        body = self._method(self.tl_tree, self.tl_source, "TrackingTab", "_check_inputs")
        self.assertIn("results in target.parents", body)

    def test_matching_again_never_silently_discards_a_review(self):
        body = self._method(self.tl_tree, self.tl_source, "TrackingTab", "run_tracking")
        self.assertIn("tracking_review.backup.json", body)
        self.assertIn("QMessageBox.question", body)


if __name__ == "__main__":
    unittest.main()
