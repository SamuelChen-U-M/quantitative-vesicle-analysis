"""Regression checks for interrupted drafts, inconsistent geometry and Step 6 cutoffs."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PyQt6.QtWidgets import QApplication, QMessageBox
import compute_ratio_summary as summary
from test_review_session import METRIC, minimal_run, full_run
from vesicle_analysis_gui import AnalysisSummaryTab, ThresholdValidationTab
from vesicle_review import ReviewGeometry, GeometryUnavailable
from vesicle_review_session import ReviewSession, COLUMN, excluded


class ReviewStability(unittest.TestCase):
    def test_failed_decision_and_undo_keep_disk_and_memory_in_sync(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / 'Results'
            rows = minimal_run(root)
            session = ReviewSession(root, rows)
            session.decide([rows[0]], METRIC, 'exclude')
            for action in (lambda: session.decide(rows[1:], METRIC, 'validate_remaining'), session.undo):
                original = copy.deepcopy(session.data)
                with patch.object(Path, 'replace', side_effect=PermissionError('draft locked')):
                    with self.assertRaises(PermissionError):
                        action()
                self.assertEqual(original, session.data)
                self.assertEqual(original, ReviewSession(root, rows).data)
                self.assertFalse(list(session.path.glob('session-*.tmp')))
            session.undo()
            self.assertFalse(excluded(ReviewSession(root, rows).effective(rows[0])))

    def test_incomplete_or_duplicate_preview_is_rejected_before_use(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / 'Results'
            rows = minimal_run(root)
            s = ReviewSession(root, rows)
            field = [r for r in rows if r['correction_artifact']=='a.json']
            bundle = '123456789abc'
            cache = s.bundle_path(bundle)
            cache.mkdir(parents=True)
            s.data['pending']['a.json'] = {'bundle':bundle}
            s.save()
            before = (s.path/'session.json').read_bytes()
            for bad in (field[:-1], [field[0]]*len(field)):
                (cache/'rows.json').write_text(json.dumps(bad))
                with self.assertRaisesRegex(ValueError, 'preview rows'):
                    ReviewSession(root, rows)
                self.assertEqual((s.path/'session.json').read_bytes(), before)
            (cache/'rows.json').write_text(json.dumps(field))
            self.assertTrue(ReviewSession(root, rows).previews)

    def test_bad_overlay_disables_field_and_next_field_can_be_reviewed(self):
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            full_run(base, 2)
            t = ThresholdValidationTab()
            try:
                for edit, name in ((t.csv_dir_edit,'Results'),(t.mask_dir_edit,'Masks'),(t.signal_dir_edit,'Signal')):
                    edit.setText(str(base/name))
                t.load_validation_data()
                v = t.image_review
                v.filter.setCurrentIndex(1)
                with patch.object(ReviewGeometry,'layers',side_effect=GeometryUnavailable('regions do not match')):
                    v.show_field()
                self.assertIn('regions do not match', v.message.text())
                self.assertIsNone(v.canvas.image)
                self.assertFalse(v.accept.isEnabled() or v.align.isEnabled())
                v.navigate(1)
                self.assertIsNotNone(v.canvas.image)
                self.assertTrue(v.accept.isEnabled())
                self.assertNotIn('regions do not match', v.message.text())
            finally:
                t.close()


class PlotCutoffs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_control_cutoff_preview_export_restore_and_explicit_errors(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = []
            for i,(condition,value) in enumerate([('Blank',2),('Blank',4),('Blank',90),('Blank',100),('Other',8)]):
                rows.append(dict(condition=condition,original_condition=condition,timepoint='t0',
                    ratio=value,signal_channel='561',replicate='rep1',image_file=f'i{i}.tif',
                    **{COLUMN:json.dumps({'*':{'action':'exclude'}}) if i==3 else '{}'}))
            summary.write_csv(root/'data.csv',rows)
            t = AnalysisSummaryTab()
            try:
                t.csv_dir_edit.setText(str(root));t.refresh_signal_channels('561');t.reload_hierarchy_data()
                t.apply_plot_config(dict(tiers=[{'level':'timepoint'},{'level':'condition'}],
                    levels={'condition':{'aliases':{'Blank':'Control display name'}}},
                    analysis={'metric':'ratio','signal_channel':'561','require_qc':False}, preview_target='bars'))
                t.threshold_edit.setText('123');t.use_control_threshold.setChecked(True)
                t.control_condition.setText('Blank');t.control_percentile.setValue(75)
                t.exclude_text.setPlainText('i2')
                t.update_preview()
                self.assertTrue(t.preview_ready,t.preview_status.text())
                self.assertIn('Cutoff: 3.5', t.preview_status.text())
                t.threshold_direction.setCurrentText('Below threshold')
                self.assertAlmostEqual(t._build_records()[4], 2.5)
                t.save_config.setChecked(True);t.save_csvs.setChecked(True)
                t.plot_distribution.setChecked(False);t.save_bar_figure.setChecked(False)
                with patch.object(QMessageBox,'information'),patch.object(QMessageBox,'warning',side_effect=AssertionError):
                    t.run_analysis()
                saved=json.loads((root/'step6_plot_hierarchy.json').read_text(encoding='utf-8'))
                self.assertEqual(saved['analysis']['threshold'],2.5)
                self.assertTrue((root/'analysis_summary_ratio_below_2.5_561.csv').is_file())
                t.use_control_threshold.setChecked(False);t.threshold_edit.setText('999')
                t.apply_plot_config(saved)
                self.assertTrue(t.use_control_threshold.isChecked())
                self.assertEqual(t.threshold_edit.text(),'123')
                self.assertAlmostEqual(t._build_records()[4], 2.5)
                t.control_condition.setText('missing');t.update_preview()
                self.assertFalse(t.preview_ready)
                self.assertIn('No usable rows',t.preview_status.text())
                t.use_control_threshold.setChecked(False)
                for bad in ('', 'typo, 7', 'nan', 'inf'):
                    t.threshold_edit.setText(bad);t.update_preview()
                    self.assertFalse(t.preview_ready)
                    self.assertIn('finite',t.preview_status.text())
                t.threshold_edit.setText('3, 4')
                self.assertEqual(t._build_records()[4],3)
            finally:
                t.close()

    def test_cli_recomputes_saved_control_before_regrouping_and_allows_manual_override(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = [dict(condition='Blank',original_condition='Blank',timepoint='0',replicate='1',
                         image_file=f'i{i}.tif',signal_channel='561',ratio=v)
                    for i,v in enumerate((2,4,100))]
            summary.write_csv(root/'data.csv',rows)
            config = dict(plot_config_version=7,tiers=[{'level':'condition'},{'level':'timepoint'}],
                          levels={},analysis=dict(metric='ratio',signal_channel='561',
                          threshold=123,use_control_threshold=True,control_condition='Blank',
                          control_percentile=50.,exclude_images=['i2'],require_qc=False))
            f = root/'step6_plot_hierarchy.json'
            f.write_text(json.dumps(config))
            for flags, cutoff in (([],3), (['--threshold','7'],7)):
                summary.main(['--dir',str(root),'--plot-config',str(f),*flags])
                self.assertTrue((root/f'analysis_summary_ratio_above_{cutoff}_561.csv').is_file())
