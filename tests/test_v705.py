"""Hierarchy plot filters must never remove eligible hidden references/controls."""
import copy
import csv
import hashlib
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QPushButton, QDialog
import compute_ratio_summary as stats
from vesicle_analysis_gui import AnalysisSummaryTab
from vesicle_data_selection import (LEVELS, available_values, filter_rows, split_rows,
                                    validate_selection, selection_from_analysis)
from vesicle_data_selection_gui import DataSelectionDialog
from vesicle_review_session import COLUMN as REVIEW_COLUMN

METRIC = 'outer_to_outside_ratio'
COLUMNS = dict(condition='condition', condition_2='condition_2', timepoint='timepoint',
               subcondition='subcondition', sub_2='subsubcondition', sub_3='subsubsubcondition', replicate='replicate')


def synthetic_rows():
    rows = []
    for condition, secondary, time, sub, sub2, sub3, rep in itertools.product(
            ['CAPS', 'Control'], ['-TEV', '+TEV'], ['Initial', '30 min', '60 min'],
            ['FLAG', 'DELTA'], ['1', '2'], ['1', '2'], range(1, 5)):
        base = 10*rep + 100*(int(sub2)-1) + 20*(int(sub3)-1) + (5 if sub == 'DELTA' else 0)
        fold = {'Initial': 1, '30 min': 2+.1*rep, '60 min': 3+.2*rep}[time]
        mean = base*fold if condition == 'CAPS' else rep*2
        image = '_'.join(map(str, [condition, secondary, time, sub, sub2, sub3, rep]))+'.tif'
        for obj, delta in enumerate([-.25, .25], 1):
            rows.append(dict(condition=condition, original_condition=condition, condition_2=secondary,
                timepoint=time, subcondition=sub, subsubcondition=sub2, subsubsubcondition=sub3,
                replicate=str(rep), image_file=image, vesicle_id=str(obj), signal_channel='561',
                qc_flags='', qc_pass='True', **{METRIC: str(mean+delta)}))
    return rows


def config():
    return dict(plot_config_version=8,
        tiers=[dict(level='timepoint', display_name='Time-point'), dict(level='condition', display_name='Condition')],
        levels={}, figure={'dpi':72}, distribution={'superplot':True}, save_bar_figure=True,
        experiment_bars={'normalization':dict(enabled=True, level='timepoint', reference='Initial')},
        analysis=dict(metric=METRIC, signal_channel='561', threshold=1., direction='above', require_qc=True,
            allow_qc_flags=[], exclude_images=[], use_control_threshold=True, control_condition='Control', control_percentile=50,
            hierarchy_selection=dict(condition=['CAPS'], condition_2=['+TEV'], timepoint=['30 min','60 min'],
                subcondition=['FLAG'], sub_2=['1'], sub_3=['1'], replicate=['rep1','rep2','rep4'])),
        statistics=dict(enabled=True, method='paired', correction='holm', comparisons=[
            dict(a=['30 min','CAPS'], b=['60 min','CAPS'], levels=['timepoint','condition']),
            dict(a=['Initial','CAPS'], b=['30 min','CAPS'], levels=['timepoint','condition']),
            dict(a=['30 min','Control'], b=['30 min','CAPS'], levels=['timepoint','condition'])]),
        export=dict(formats=['svg'],distribution=True,experiment_bars=True,ecdf=False))


def prepare(rows, cfg):
    plotted, reference, controls = split_rows(rows, cfg)
    analysis = cfg['analysis']
    threshold = stats.derive_control_threshold(controls, METRIC, 'Control', 50, 'above', True, [], '561')
    for group in (plotted, reference):
        stats.apply_tier_config(group, cfg)
    return (plotted, stats.collect_values(plotted, METRIC, True, [], [], '561'),
            stats.collect_values(reference, METRIC, True, [], [], '561'), threshold)


class HierarchySelectionTests(unittest.TestCase):
    def test_each_level_or_within_and_across_levels_without_mutation(self):
        rows = synthetic_rows(); before = copy.deepcopy(rows)
        choices = dict(condition=['CAPS'], condition_2=['+TEV'], timepoint=['30 min','60 min'],
                       subcondition=['FLAG'], sub_2=['1'], sub_3=['2'], replicate=['1','4'])
        for level, values in choices.items():
            expected = [r for r in rows if r[COLUMNS[level]] in values]
            self.assertEqual(filter_rows(rows, {level: values}), expected)
        selected = filter_rows(rows, choices)
        self.assertEqual(len(selected), 8)
        self.assertTrue(all(r['condition']=='CAPS' and r['replicate'] in ['1','4'] and
                            r['subsubsubcondition']=='2' for r in selected))
        self.assertEqual(rows, before)

    def test_invalid_empty_unknown_and_numeric_zero(self):
        for selection in ({'timepoint':[]}, {'bad':['x']}, {'sub_2':[1]}, [], {'replicate':None}):
            with self.assertRaises(ValueError):
                validate_selection(selection)
        rows = [dict(condition='CAPS', subsubcondition=0, subsubsubcondition=2)]
        self.assertEqual(len(filter_rows(rows, {'sub_2':['0']})), 1)
        self.assertEqual(available_values(rows)['condition_2'], [''])
        self.assertEqual(stats.row_hierarchy(rows[0], levels=['sub_2']), ('0',))

    def test_hidden_timepoint_and_unplotted_cohort_do_not_change_denominators(self):
        rows = synthetic_rows(); cfg = config(); original = copy.deepcopy(rows)
        plotted, values, refs, threshold = prepare(rows, cfg)
        self.assertEqual(threshold, 5.)  # All four control reps, not just selected 1,2,4.
        result = stats.experiment_bar_analysis(values, cfg, refs)
        self.assertEqual(len(result['means']), 6)
        for row in result['means']:
            rep = int(row['replicate'][3:]); time = json.loads(row['column_key'])[0]
            expected = (2+.1*rep) if time=='30 min' else (3+.2*rep)
            self.assertAlmostEqual(row['mean'], expected)
            self.assertAlmostEqual(row['reference_mean'], rep*10)
        self.assertTrue(all(r['reference_hidden'] and r['reference_n_objects']==2 for r in result['audit']))
        self.assertEqual(len(result['comparisons']), 1)
        self.assertEqual(result['comparisons'][0]['n_pairs'], 3)
        self.assertEqual(result['comparisons'][0]['family_size'], 1)
        self.assertEqual(len(cfg['statistics']['comparisons']), 3)  # Dormant plans retained.
        self.assertEqual(rows, original)

    def test_all_six_reference_levels_can_be_hidden(self):
        rows = synthetic_rows()
        for level in LEVELS[:-1]:
            with self.subTest(level=level):
                choices = {key: [vals[0]] for key, vals in available_values(rows).items()}
                choices['replicate']=['rep1','rep2','rep4']
                vals = available_values(rows)[level]
                # Timepoint uses a named initial baseline, not sorted order.
                reference = 'Initial' if level=='timepoint' else vals[0]
                displayed = next(v for v in vals if v != reference)
                choices[level] = [displayed]
                cfg = config(); cfg['analysis']['hierarchy_selection'] = choices
                cfg['tiers']=[{'level':level, 'display_name':level}]
                cfg['experiment_bars']['normalization']=dict(enabled=True, level=level, reference=reference)
                cfg['statistics']['enabled']=False
                _, values, refs, _ = prepare(rows, cfg)
                result = stats.experiment_bar_analysis(values, cfg, refs)
                self.assertEqual(len(result['means']), 3)
                for record in result['means']:
                    rep = record['replicate'][3:]
                    def cohort(wanted):
                        return [float(r[METRIC]) for r in rows if r['replicate']==rep and
                            all(r[COLUMNS[key]] == (wanted if key==level else chosen[0])
                                for key, chosen in choices.items() if key!='replicate')]
                    self.assertAlmostEqual(record['mean'], np.mean(cohort(displayed))/np.mean(cohort(reference)))

    def test_missing_failed_and_review_excluded_baselines_are_not_borrowed(self):
        rows=synthetic_rows(); cfg=config()
        for row in rows:
            if row['condition']=='CAPS' and row['timepoint']=='Initial' and row['replicate']=='4':
                row[REVIEW_COLUMN]=json.dumps({'*':{'action':'exclude','source':'reviewer'}})
        _, values, refs, _=prepare(rows,cfg)
        result=stats.experiment_bar_analysis(values,cfg,refs)
        self.assertEqual({r['replicate'] for r in result['means']},{'rep1','rep2'})
        missing=[r for r in result['audit'] if r['replicate']=='rep4']
        self.assertEqual(len(missing),2)
        self.assertTrue(all('Missing reference' in r['reason'] for r in missing))
        self.assertEqual(result['comparisons'][0]['n_pairs'],2)

    def test_independent_combined_repeats_cannot_supply_each_others_reference(self):
        rows=filter_rows(synthetic_rows(), {'condition':['CAPS'], 'replicate':['rep1']})
        for row in rows:
            row['_combined_replicate_id']='rep6@S1' if row['timepoint']!='Initial' else 'rep6@S2'
            row['replicate']='6'
        # Controls need not belong to the plotting cohort.
        rows += filter_rows(synthetic_rows(), {'condition':['Control']})
        cfg=config();cfg['analysis']['hierarchy_selection']['replicate']=['rep6']
        _,values,refs,_=prepare(rows,cfg)
        result=stats.experiment_bar_analysis(values,cfg,refs)
        self.assertEqual(result['means'],[])
        self.assertTrue(all('Missing reference' in r['reason'] for r in result['audit']))

    def test_control_pool_respects_channel_qc_review_and_explicit_image_exclusions(self):
        rows=synthetic_rows()
        prototype=next(r for r in rows if r['condition']=='Control')
        extras=[dict(prototype, **{METRIC:'999', REVIEW_COLUMN:json.dumps({'*':{'action':'exclude','source':'reviewer'}})}),
                dict(prototype, **{METRIC:'999', 'qc_flags':'edge_touching', 'qc_pass':'False'}),
                dict(prototype, **{METRIC:'999', 'signal_channel':'488'}),
                dict(prototype, **{METRIC:'999', 'image_file':'omit.tif'})]
        _,_,controls=split_rows(rows+extras,config())
        threshold=stats.derive_control_threshold(controls,METRIC,'Control',50,'above',True,[],'561',['omit'])
        self.assertEqual(threshold,5.)

    def test_legacy_cli_scope_is_preserved_but_new_scope_keeps_references(self):
        cfg=config();cfg['plot_config_version']=7
        cfg['analysis'].pop('hierarchy_selection');cfg['analysis']['selected_replicates']=['rep1','rep2','rep4']
        _,_,old_controls=split_rows(synthetic_rows(),cfg)
        self.assertEqual(stats.derive_control_threshold(old_controls,METRIC,'Control',50,'above',True,[],'561'),4.)
        cfg['plot_config_version']=8
        _,_,new_controls=split_rows(synthetic_rows(),cfg)
        self.assertEqual(stats.derive_control_threshold(new_controls,METRIC,'Control',50,'above',True,[],'561'),5.)

    def test_three_figures_and_normalization_exports_have_only_selected_groups(self):
        cfg=config();plotted,values,refs,threshold=prepare(synthetic_rows(),cfg)
        records,_=stats.summarise(plotted,METRIC,threshold,'above',True,[],[],'561')
        self.assertEqual(sum(r['n_analysed'] for r in records),12)
        fig=Figure()
        for draw,args in [(stats.draw_tiered_bar_figure,(records,)),(stats.draw_tiered_distribution_figure,(values,))]:
            layout=draw(fig,*args,cfg,METRIC,'above',threshold)
            self.assertEqual({tuple(c['values']) for c in layout['columns']},{('30 min','CAPS'),('60 min','CAPS')})
        layout=stats.draw_experiment_bar_figure(fig,values,cfg,METRIC,'above',threshold,reference_values=refs)
        self.assertEqual(len(layout['columns']),2)
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder)/'selected'
            stats.write_experiment_outputs(values,cfg,METRIC,base,'561')
            stats.plot_experiment_bars(values,cfg,METRIC,'above',threshold,base,['svg'],reference_values=refs)
            audit=json.loads(base.with_name('selected_statistics.json').read_text(encoding='utf8'))
            self.assertEqual(len(audit['experiment_means']),6)
            self.assertTrue(all('Initial' not in r['column'] and 'Control' not in r['column'] for r in audit['experiment_means']))
            self.assertTrue(all(r['reference_hidden'] for r in audit['normalization_audit']))
            self.assertEqual(len(audit['comparisons']),1)
            self.assertEqual(audit['configuration']['analysis']['hierarchy_selection'],cfg['analysis']['hierarchy_selection'])


class SelectionGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])

    def test_dialog_has_no_none_and_requires_values_at_each_level(self):
        dlg=DataSelectionDialog(synthetic_rows(),config()['analysis']['hierarchy_selection'])
        self.assertFalse(any(b.text().strip().casefold()=='none' for b in dlg.findChildren(QPushButton)))
        listing=dlg.listings['condition']
        checked=next(listing.item(i) for i in range(listing.count()) if listing.item(i).checkState()==Qt.CheckState.Checked)
        checked.setCheckState(Qt.CheckState.Unchecked)
        self.assertEqual(checked.checkState(),Qt.CheckState.Checked)
        self.assertIn('at least one',dlg.status.text())
        dlg.apply()
        self.assertEqual(dlg.result(),QDialog.DialogCode.Accepted)
        self.assertEqual(dlg.result_selection,config()['analysis']['hierarchy_selection'])
        dlg.close()

    def test_dialog_cancel_select_all_missing_and_impossible_combinations(self):
        original=config()['analysis']['hierarchy_selection'];before=copy.deepcopy(original)
        dlg=DataSelectionDialog(synthetic_rows(),original)
        dlg.select_all();dlg.reject()
        self.assertIsNone(dlg.result_selection);self.assertEqual(original,before)
        rows=[dict(condition='A',timepoint='Initial'),dict(condition='B',timepoint='After')]
        dlg=DataSelectionDialog(rows,{'condition':['A'],'timepoint':['After']})
        self.assertFalse(dlg.apply_button.isEnabled())
        dlg.apply();self.assertEqual(dlg.result(),QDialog.DialogCode.Rejected)
        dlg.select_all();self.assertTrue(dlg.apply_button.isEnabled());dlg.apply()
        self.assertEqual(dlg.result_selection,{})
        dlg=DataSelectionDialog(rows,{'timepoint':['Unavailable']})
        self.assertFalse(dlg.apply_button.isEnabled());dlg.reject()

    def test_gui_roundtrip_preview_and_export_preserve_measurements_and_draft(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);results=root/'Results';results.mkdir()
            rows=synthetic_rows();source=results/'measurements.csv'
            with source.open('w',newline='',encoding='utf8') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            draft=root/'.Results.review_draft';draft.mkdir();(draft/'decisions.json').write_text('{"keep":"unchanged"}')
            original=source.read_bytes();draft_bytes=(draft/'decisions.json').read_bytes()
            tab=AnalysisSummaryTab();tab.auto_preview.setChecked(False);tab.csv_dir_edit.setText(str(results))
            tab.refresh_signal_channels('561');tab.reload_hierarchy_data();tab.apply_plot_config(config())
            built,records,_,metric,threshold,_=tab._build_records()
            self.assertEqual(threshold,5.);self.assertEqual(sum(r['n_analysed'] for r in records),12)
            for target in ('distribution','experiment_bars','bars'):
                index=tab.preview_target_combo.findData(target)
                if index>=0:
                    tab.preview_target_combo.setCurrentIndex(index);tab.update_preview();self.assertTrue(tab.preview_ready,tab._preview_error)
            with patch('vesicle_analysis_gui.QMessageBox.information'),patch('vesicle_analysis_gui.QMessageBox.critical') as error:
                tab.run_analysis();self.assertFalse(error.called,tab.log_text.toPlainText())
            self.assertEqual(source.read_bytes(),original)
            self.assertEqual((draft/'decisions.json').read_bytes(),draft_bytes)
            self.assertTrue(list(results.glob('*experiment_bars_normalization.csv')))
            saved=tab.build_plot_config();tab.set_hierarchy_selection({});tab.apply_plot_config(saved)
            self.assertEqual(tab.hierarchy_selection,config()['analysis']['hierarchy_selection'])
            legacy=copy.deepcopy(saved);legacy['plot_config_version']=7
            legacy['analysis'].pop('hierarchy_selection');legacy['analysis']['selected_replicates']=['rep2']
            tab.apply_plot_config(legacy)
            self.assertEqual(tab.hierarchy_selection,{'replicate':['rep2']})
            tab.close()

    def test_cli_replays_new_selection_with_hidden_references(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);rows=synthetic_rows();path=root/'measurements.csv'
            with path.open('w',newline='',encoding='utf8') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            before=path.read_bytes();cfg=config();cfg['export']['distribution']=False
            settings=root/'plot.json';settings.write_text(json.dumps(cfg))
            stats.main(['--dir',str(root),'--plot-config',str(settings),'--formats','svg'])
            audits=list(root.glob('*experiment_bars_statistics.json'));self.assertEqual(len(audits),1)
            audit=json.loads(audits[0].read_text(encoding='utf8'))
            self.assertEqual(audit['configuration']['analysis']['threshold'],5.)
            self.assertEqual(len(audit['experiment_means']),6)
            self.assertTrue(all(r['reference_hidden'] for r in audit['normalization_audit']))
            self.assertEqual(path.read_bytes(),before)
