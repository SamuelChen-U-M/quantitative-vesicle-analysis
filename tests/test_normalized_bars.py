"""Within-replicate reference normalization, independent audits and native controls."""
import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PyQt6.QtWidgets import QApplication

import compute_ratio_summary as crs
import vesicle_experiment_bars as bars
from vesicle_analysis_gui import AnalysisSummaryTab
from vesicle_comparisons import holm_adjust
from test_superplots import fixture


def normalized_fixture():
    values, config = fixture()
    config['experiment_bars'] = dict(normalization=dict(enabled=True, level='condition', reference='Control'))
    return values, config


def analyze(values, config):
    columns, grouped = crs._distribution_groups(values, config)
    return bars.analyze(columns, grouped, config, crs.TIER_SEPARATOR)


class NormalizedBarsTests(unittest.TestCase):
    def test_matched_timepoints_arithmetic_equal_weights_and_paired_tests(self):
        values, config = normalized_fixture()
        original = copy.deepcopy(config)
        result = analyze(values, config)
        expected = [np.array([1.8,2.3,2.4,2.1]) / [1.3,1.5,1.7,1.45],
                    np.array([2.7,3.7,3.5,3.25]) / [1.35,1.55,1.65,1.6]]
        for time, folds in zip(('0', '30'), expected):
            control = [r['mean'] for r in result['means'] if json.loads(r['column_key']) == ['Control',time]]
            treated = [r['mean'] for r in result['means'] if json.loads(r['column_key']) == ['CAPS',time]]
            np.testing.assert_array_equal(control, np.ones(4))
            np.testing.assert_allclose(treated, folds)
        p = [ttest_rel(x, np.ones(4)).pvalue for x in expected]
        np.testing.assert_allclose([r['p_raw'] for r in result['comparisons']], p)
        np.testing.assert_allclose([r['p_adjusted'] for r in result['comparisons']], holm_adjust(p))
        self.assertEqual(config, original)
        columns, _ = crs._distribution_groups(values, config)
        summary = bars.summarize(columns, result['means'])
        self.assertEqual(summary[0]['sd'], 0.)
        self.assertAlmostEqual(summary[1]['mean'], expected[0].mean())
        self.assertNotAlmostEqual(summary[1]['mean'], 2.15 / 1.4875)

    def test_missing_zero_negative_references_never_borrowed(self):
        values, config = normalized_fixture()
        values = [r for r in values if not (r['condition'].startswith('Control') and r['timepoint']=='0' and r['replicate']=='rep1')]
        for row in values:
            if row['condition'].startswith('Control') and row['timepoint']=='0':
                if row['replicate']=='rep2': row['value']=0.
                if row['replicate']=='rep3': row['value']=-1.
        result = analyze(values, config)
        zero_means = [r for r in result['means'] if json.loads(r['column_key'])[1]=='0']
        self.assertEqual(len(zero_means),2)
        self.assertEqual({r['replicate'] for r in zero_means},{'rep4'})
        self.assertEqual(len([r for r in result['audit'] if r['status']=='excluded']),5)
        self.assertEqual(len([r for r in result['means'] if json.loads(r['column_key'])[1]=='30']),8)
        self.assertEqual(result['comparisons'][0]['status'],'not_testable')
        self.assertEqual(result['comparisons'][1]['family_size'],2)

    def test_alias_and_hierarchy_reorder_do_not_change_reference(self):
        values, config = normalized_fixture()
        expected = analyze(values,config)
        config['levels']['condition']['aliases']={'Control':'No perturbation'}
        config['tiers'].reverse()
        for row in values: row['condition']=crs.TIER_SEPARATOR.join(reversed(row['condition'].split(crs.TIER_SEPARATOR)))
        result=analyze(values,config)
        def mapping(rows,reverse=False):
            return {(tuple(reversed(json.loads(r['column_key']))) if reverse else tuple(json.loads(r['column_key'])),r['replicate']):r['mean'] for r in rows}
        self.assertEqual(mapping(expected['means']),mapping(result['means'],True))
        np.testing.assert_allclose([r['p_raw'] for r in expected['comparisons']],[r['p_raw'] for r in result['comparisons']])

    def test_other_hierarchy_levels_and_replicate_ids_must_match(self):
        values, config = normalized_fixture()
        config['tiers'].append(dict(level='subcondition',display_name='Sample'))
        config['levels']['subcondition']=dict(order=['A','B'],aliases={})
        config['statistics']['enabled']=False
        second=copy.deepcopy(values)
        for row in values: row['condition']+=crs.TIER_SEPARATOR+'A'
        for row in second:
            row['condition']+=crs.TIER_SEPARATOR+'B'
            if row['condition'].startswith('Control'): row['value']*=2
        first=analyze(values+second,config)['means']
        for rep in ('rep1','rep2','rep3','rep4'):
            a=next(r for r in first if json.loads(r['column_key'])==['CAPS','0','A'] and r['replicate']==rep)
            b=next(r for r in first if json.loads(r['column_key'])==['CAPS','0','B'] and r['replicate']==rep)
            self.assertAlmostEqual(a['mean'], b['mean']*2)

    def test_log2_uses_normalized_means_and_nonpositive_numerators_not_dropped(self):
        values, config=normalized_fixture()
        config['statistics'].update(scale='log2_means',method='welch')
        result=analyze(values,config)
        x=[r['mean'] for r in result['means'] if json.loads(r['column_key'])==['CAPS','0']]
        self.assertAlmostEqual(result['comparisons'][0]['p_raw'],ttest_rel(np.log2(x),np.zeros(4)).pvalue)
        self.assertEqual(result['comparisons'][0]['method'],'paired')
        self.assertEqual(config['statistics']['method'],'welch')
        for row in values:
            if row['condition'].startswith('CAPS') and row['replicate']=='rep1':row['value']=-1
        result=analyze(values,config)
        self.assertEqual(len(result['means']),16)
        self.assertTrue(all(r['status']=='not_testable' for r in result['comparisons']))

    def test_absent_reference_and_pooled_time_have_explicit_outcomes(self):
        values, config=normalized_fixture()
        config['experiment_bars']['normalization']['reference']='unknown'
        with self.assertRaisesRegex(ValueError,'reference is absent'):analyze(values,config)
        config['experiment_bars']['normalization']['reference']='Control'
        config['tiers']=config['tiers'][:1]
        config['statistics']['enabled']=False
        for row in values:row['condition']=row['condition'].split(crs.TIER_SEPARATOR)[0]
        result=analyze(values,config)
        self.assertEqual(result['means'],[])
        self.assertTrue(all('Multiple time points' in r['reason'] for r in result['audit']))

    def test_bar_vector_export_audits_and_superplot_unchanged(self):
        values, config=normalized_fixture()
        config['analysis']=dict(signal_channel='561')
        expected=analyze(values,config)
        plain=copy.deepcopy(config);plain.pop('experiment_bars')
        a=crs.distribution_experiment_analysis(values,config,'ratio')
        b=crs.distribution_experiment_analysis(values,plain,'ratio')
        np.testing.assert_allclose([r['p_raw'] for r in a[1]],[r['p_raw'] for r in b[1]])
        fig=Figure();FigureCanvasAgg(fig)
        layout=crs.draw_superplot_figure(fig,values,config,'ratio','above',1.4)
        np.testing.assert_allclose([r['mean'] for r in layout['replicate_means']],[r['mean'] for r in a[0]])
        with tempfile.TemporaryDirectory() as d:
            paths=crs.plot_experiment_bars(values,config,'ratio','above',1.4,Path(d)/'bars',('svg','pdf'))
            self.assertEqual(len(paths),7)
            svg=(Path(d)/'bars.svg').read_text()
            self.assertIn('fold of Control',svg);self.assertNotIn('<image',svg)
            audit=json.loads((Path(d)/'bars_statistics.json').read_text())
            self.assertEqual(len(audit['normalization_audit']),16)
            self.assertEqual(audit['signal_channel'],'561')
            np.testing.assert_allclose([r['p_raw'] for r in audit['comparisons']],[r['p_raw'] for r in expected['comparisons']])
            with (Path(d)/'bars_experiment_means.csv').open() as f: rows=list(csv.DictReader(f))
            self.assertTrue(all('original_mean' in r and 'reference_mean' in r for r in rows))

    def test_cli_replays_normalization_and_keeps_original_statistics_separate(self):
        values, config = normalized_fixture()
        expected = analyze(values, config)
        config.update(plot_config_version=6, save_bar_figure=False,
                      analysis=dict(metric="test_ratio", signal_channel="561", require_qc=False),
                      export=dict(formats=["svg"], distribution=True, experiment_bars=True))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            rows=[]
            for entry in values:
                condition,time=entry['condition'].split(crs.TIER_SEPARATOR)
                rows.append(dict(original_condition=condition,condition=condition,timepoint=time,
                                 replicate=entry['replicate'],image_file=entry['image']+'.tif',
                                 signal_channel='561',test_ratio=entry['value']))
            crs.write_csv(root/'measurements.csv',rows)
            path=root/'plot.json';path.write_text(json.dumps(config))
            self.assertEqual(crs.main(['--dir',str(root),'--plot-config',str(path)]),0)
            files=list(root.glob('*_statistics.json'))
            self.assertEqual(len(files),2)
            normalized=json.loads(next(p for p in files if '_experiment_bars_' in p.name).read_text())
            original=json.loads(next(p for p in files if '_experiment_bars_' not in p.name).read_text())
            np.testing.assert_allclose([r['p_raw'] for r in normalized['comparisons']], [r['p_raw'] for r in expected['comparisons']])
            np.testing.assert_allclose([r['p_raw'] for r in original['comparisons']], [.001793951038013129,.0018989973994241144])

    def test_time_reference_normalizes_each_condition_and_replicate_to_its_own_zero(self):
        values, config = normalized_fixture()
        config['experiment_bars']['normalization'].update(level='timepoint', reference=0)
        config['statistics']['comparisons'] = [dict(a=['CAPS','0'], b=['CAPS','30'],
                                                     levels=['condition','timepoint'])]
        result = analyze(values, config)
        folds = {(tuple(json.loads(r['column_key'])), r['replicate']): r['mean'] for r in result['means']}
        expected = np.array([2.7, 3.7, 3.5, 3.25]) / [1.8, 2.3, 2.4, 2.1]
        np.testing.assert_allclose([folds[('CAPS','30'), f'rep{i}'] for i in range(1,5)], expected)
        self.assertEqual(folds[('CAPS','0'),'rep4'], 1)
        self.assertAlmostEqual(folds[('Control','30'),'rep1'], 1.35/1.3)
        self.assertEqual(result['comparisons'][0]['n_pairs'], 4)
        self.assertAlmostEqual(result['comparisons'][0]['p_raw'], ttest_rel(expected, np.ones(4)).pvalue)
        # A reference from another condition, time or replicate cannot fill the gap.
        values = [v for v in values if not (v['condition'].startswith('CAPS') and
                  v['timepoint']=='0' and v['replicate']=='rep1')]
        for v in values:
            if v['condition'].startswith('CAPS') and v['timepoint']=='0' and v['replicate']=='rep2':
                v['value'] = 0.
        result = analyze(values, config)
        after = {r['replicate']: r for r in result['audit'] if json.loads(r['column_key'])==['CAPS','30']}
        self.assertIn('Missing reference', after['rep1']['reason'])
        self.assertIn('greater than zero', after['rep2']['reason'])
        self.assertEqual(result['comparisons'][0]['n_pairs'], 2)

    def test_all_six_hierarchy_levels_are_valid_and_replicate_is_not(self):
        from experiment_metadata import GROUPING_LEVEL_KEYS
        for level in GROUPING_LEVEL_KEYS:
            with self.subTest(level=level):
                values, config = normalized_fixture()
                config['tiers'] = [dict(level=level)]
                config['experiment_bars']['color_level'] = level
                config['experiment_bars']['normalization'].update(level=level, reference='0')
                config['statistics']['enabled'] = False
                signal = [dict(condition=key, replicate='rep1', timepoint=key if level=='timepoint' else 'T',
                               value=value) for key,value in [('0',2.),('1',7.)]]
                if level=='replicate':
                    with self.assertRaisesRegex(ValueError, 'other than Replicate'):
                        analyze(signal, config)
                else:
                    self.assertEqual([r['mean'] for r in analyze(signal, config)['means']], [1.,3.5])

    def test_cli_subset_time_reference_exports_same_folds_as_preview(self):
        values, config = normalized_fixture()
        config.update(plot_config_version=7, save_bar_figure=False,
                      analysis=dict(metric='test_ratio', signal_channel='561', require_qc=False,
                                    selected_replicates=['rep1','rep2','rep4']),
                      export=dict(formats=['svg'], distribution=False, experiment_bars=True))
        config['experiment_bars']['normalization'].update(level='timepoint', reference='0')
        config['levels']['timepoint']['aliases'] = {'0':'Before','30':'After'}
        config['statistics']['comparisons'] = [dict(a=['CAPS','0'], b=['CAPS','30'],
                                                     levels=['condition','timepoint'])]
        fig=Figure();FigureCanvasAgg(fig)
        preview=crs.draw_experiment_bar_figure(fig,[e for e in values if e['replicate']!='rep3'],
                                               config,'test_ratio','above',1.4)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            rows = []
            for entry in values:
                condition, time = entry['condition'].split(crs.TIER_SEPARATOR)
                rows.append(dict(original_condition=condition, condition=condition,timepoint=time,
                                 replicate=entry['replicate'],image_file=entry['image']+'.tif',
                                 signal_channel='561',test_ratio=entry['value']))
            crs.write_csv(root/'measurements.csv', rows)
            path=root/'plot.json';path.write_text(json.dumps(config))
            self.assertEqual(crs.main(['--dir',str(root),'--plot-config',str(path)]),0)
            exported=json.loads(next(root.glob('*_experiment_bars_statistics.json')).read_text())
            self.assertEqual(exported['normalization']['reference'],'0')
            self.assertEqual(exported['comparisons'][0]['n_pairs'],3)
            self.assertAlmostEqual(exported['comparisons'][0]['p_raw'],preview['comparisons'][0]['p_raw'])
            with next(root.glob('*_experiment_bars_normalization.csv')).open(newline='') as f:
                table=list(csv.DictReader(f))
            self.assertEqual({r['replicate'] for r in table},{'rep1','rep2','rep4'})
            for r in table:
                self.assertEqual(json.loads(r['reference_column_key']), [json.loads(r['column_key'])[0],'0'])
                self.assertAlmostEqual(float(r['normalized_mean']),float(r['original_mean'])/float(r['reference_mean']))
            self.assertIn('fold of Before',next(root.glob('*_experiment_bars.svg')).read_text(encoding='utf-8'))

    def test_gui_can_add_unplotted_time_without_replacing_existing_rows(self):
        from experiment_metadata import GROUPING_LEVEL_KEYS
        app=QApplication.instance() or QApplication([])
        tab=AnalysisSummaryTab()
        try:
            previous=tab._tier_levels()
            self.assertNotIn('timepoint',previous)
            tab.bar_normalize_check.setChecked(True)
            combo=tab.bar_norm_level_combo
            self.assertEqual({combo.itemData(i) for i in range(combo.count())},set(GROUPING_LEVEL_KEYS)-{'replicate'})
            combo.setCurrentIndex(combo.findData('timepoint'))
            self.assertFalse(tab.add_norm_level_button.isHidden())
            tab.add_norm_level_button.click()
            self.assertTrue(tab.add_norm_level_button.isHidden())
            self.assertEqual(tab._tier_levels(),previous+['timepoint'])
            tab.level_settings['timepoint'] = dict(order=['0','30'],aliases={'0':'Before'})
            tab._refresh_bar_normalization_controls()
            tab.bar_norm_reference_combo.setCurrentIndex(tab.bar_norm_reference_combo.findText('Before'))
            saved=tab.build_plot_config()
            self.assertEqual(saved['experiment_bars']['normalization']['reference'], '0')
            # A numeric zero from a hand-written config is the same hierarchy code.
            saved['experiment_bars']['normalization']['reference']=0
            tab.apply_plot_config(saved)
            self.assertEqual(tab.build_plot_config()['experiment_bars']['normalization'],
                             dict(enabled=True,level='timepoint',reference='0'))
        finally:tab.close()

    def test_gui_roundtrip_and_unavailable_reference_preserved(self):
        app=QApplication.instance() or QApplication([])
        tab=AnalysisSummaryTab()
        try:
            _,config=normalized_fixture()
            config['experiment_bars']['normalization']['reference']='Not in this dataset'
            tab.apply_plot_config(config)
            tab._refresh_bar_normalization_controls()
            result=tab.build_plot_config()
            self.assertEqual(result['experiment_bars']['normalization'],config['experiment_bars']['normalization'])
            self.assertIn('unavailable',tab.bar_norm_reference_combo.currentText())
            tab.bar_normalize_check.setChecked(False)
            self.assertFalse(tab.bar_norm_reference_combo.isEnabled())
            self.assertFalse(tab.build_plot_config()['experiment_bars']['normalization']['enabled'])
        finally:tab.close()


if __name__=='__main__':unittest.main()
