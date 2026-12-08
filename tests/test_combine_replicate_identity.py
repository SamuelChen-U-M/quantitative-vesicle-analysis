"""Project numbers are not evidence that cross-source repeats are paired."""
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PyQt6.QtWidgets import QApplication, QMessageBox
import compute_ratio_summary as stats
import vesicle_combine as mesh
import vesicle_experiment_bars as bars
from vesicle_combine_gui import CombineDialog
from vesicle_comparisons import compare_experiments

METRIC = 'surface_to_outside_ratio'


def source(number, groups, condition='FLAG-beads'):
    """Synthetic source-local repeats, with two objects per image."""
    rows, images = [], {}
    values = {k:set() for k in mesh.LEVELS}
    for index, (group, rep, mean) in enumerate(groups):
        raw = dict(condition=condition, condition_2='No condition 2', timepoint='Initial',
                   subcondition=group, sub_2='1', sub_3='1', replicate=str(rep), image=str(index+1))
        token = (f'field{index}', '561')
        images[token] = dict(stem=token[0], channel='561', original=raw, acquisition_files=[f'{number}/{index}.tif'])
        for k in mesh.LEVELS:
            values[k].add(raw[k])
        for obj, val in enumerate((mean-.1, mean+.1), 1):
            row = {mesh.RAW[k]:v for k,v in raw.items() if k in mesh.RAW}
            row.update(condition=condition, datapoint=group, analysis_condition=condition,
                       analysis_subcondition=group, signal_channel='561', mask_file=token[0]+'_cp_masks.tif',
                       image_file=token[0]+'.tif', vesicle_id=str(obj), qc_flags='', qc_pass='True',
                       review_decisions='', object_type='bead', _mesh_key=token)
            row[METRIC] = str(val)
            rows.append(row)
    info = dict(level_names={k:k for k in mesh.LEVELS}, identifier_roles=['sub_2','Replicate'],
                measurement_settings={'object_type':'bead'}, explicitly_excluded_rows=0)
    return mesh.Source(Path(f'/synthetic/source{number}/Results'), rows,
                       [k for k in rows[0] if k!='_mesh_key'], images, values, info,
                       {f'acquisition{number}'}, {f'publication{number}'})


def case():
    small = source(1, [('FLAG',1,1.8)], 'Overnight-beads')
    large = source(2, [('FLAG',r,1.1+r*.1) for r in range(1,6)] +
                      [('DELTA',r,1+r*.05) for r in range(1,7)])
    correction = {'values':{'condition':{'Overnight-beads':'FLAG-beads'}, 'replicate':{'1':'6'}}}
    return [small, large], [correction, {}]


def plot_inputs(rows, method='paired'):
    projected = [dict(r, condition=r['subcondition']) for r in rows]
    values = stats.collect_values(projected,METRIC,True,[],[],'561')
    config = dict(tiers=[{'level':'subcondition'}], levels={'subcondition':{'order':['FLAG','DELTA']}},
                  statistics=dict(enabled=True, method=method,
                                  comparisons=[dict(a=['FLAG'],b=['DELTA'],levels=['subcondition'])]))
    columns, grouped = stats._distribution_groups(values,config)
    return values, config, columns, grouped


class CombinedReplicateIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qt = QApplication.instance() or QApplication([])

    def test_first_source_correction_preserves_others_and_independent_sixes(self):
        sources, rules = case()
        before = copy.deepcopy([s.rows for s in sources])
        rows,audit = mesh.build(sources,rules)
        self.assertEqual(len(rows),24)
        self.assertEqual({r['original_condition'] for r in rows},{'FLAG-beads'})
        for group in ('FLAG','DELTA'):
            self.assertEqual({r['replicate'] for r in rows if r['subcondition']==group},set(map(str,range(1,7))))
        sixes = {r['subcondition']:r['_combined_replicate_id'] for r in rows if r['replicate']=='6'}
        self.assertNotEqual(sixes['FLAG'],sixes['DELTA'])
        self.assertEqual(audit['biological_matches'],[])
        self.assertEqual(audit['schema_version'],2)
        self.assertEqual([s.rows for s in sources],before)
        self.assertEqual({r['replicate'] for r in rows if r['_combined_source']=='S1'},{'6'})
        self.assertEqual([r['replicate'] for r in rows if r['_combined_source']=='S2'],
                         [r['replicate'] for r in sources[1].rows])

    def test_paired_comparison_does_not_match_independent_sixes(self):
        rows,_ = mesh.build(*case())
        _,cfg,columns,grouped = plot_inputs(rows)
        means,results = compare_experiments(columns,grouped,cfg,stats.TIER_SEPARATOR)
        self.assertEqual(len(means),12)
        self.assertEqual(results[0]['n_pairs'],5)
        self.assertEqual(json.loads(results[0]['experiments_a']),[f'rep{i}' for i in range(1,6)])
        self.assertEqual(json.loads(results[0]['unmatched_a']),['rep6 (S1)'])
        self.assertEqual(json.loads(results[0]['unmatched_b']),['rep6 (S2)'])
        cfg['statistics']['method']='welch'
        _,results = compare_experiments(columns,grouped,cfg,stats.TIER_SEPARATOR)
        self.assertEqual((results[0]['n_a'],results[0]['n_b']),(6,6))

    def test_normalization_does_not_borrow_other_sources_reference(self):
        rows,_ = mesh.build(*case())
        _,cfg,columns,grouped = plot_inputs(rows)
        cfg['experiment_bars']={'normalization':dict(enabled=True,level='subcondition',reference='DELTA')}
        result = bars.analyze(columns,grouped,cfg,stats.TIER_SEPARATOR)
        extra = next(r for r in result['audit'] if r['replicate']=='rep6 (S1)')
        self.assertEqual(extra['status'],'excluded')
        self.assertIn('Missing reference',extra['reason'])
        self.assertEqual(result['comparisons'][0]['n_pairs'],5)

    def test_explicit_biological_match_enables_pairing_and_normalization(self):
        sources,rules = case()
        rules[1]['match_replicates']={'6':'S1:1'}
        rows,audit = mesh.build(sources,rules)
        self.assertEqual({r['_combined_replicate_id'] for r in rows if r['replicate']=='6'},{'rep6'})
        self.assertEqual(len(audit['biological_matches']),1)
        _,cfg,columns,grouped = plot_inputs(rows)
        _,results = compare_experiments(columns,grouped,cfg,stats.TIER_SEPARATOR)
        self.assertEqual(results[0]['n_pairs'],6)
        cfg['experiment_bars']={'normalization':dict(enabled=True,level='subcondition',reference='DELTA')}
        result = bars.analyze(columns,grouped,cfg,stats.TIER_SEPARATOR)
        self.assertTrue(all(r['status']=='used' for r in result['audit']))

    def test_pooling_groups_and_numeric_selection_do_not_collapse_independent_units(self):
        rows,_ = mesh.build(*case())
        selected = stats.select_replicates(rows,['6'])
        self.assertEqual(len(selected),4)
        self.assertEqual(len({stats.replicate_key(r) for r in selected}),2)
        pooled = [dict(r,condition='All',datapoint='All') for r in rows]
        summary = stats.summarise(pooled,METRIC,1.3,'above',True,[],[],'561')
        self.assertEqual(summary[0][0]['n_replicates'],7)

    def test_source_order_changes_only_identity_suffixes(self):
        sources,rules = case()
        results = []
        for s,r in ((sources,rules),(sources[::-1],rules[::-1])):
            rows,_ = mesh.build(s,r)
            _,cfg,columns,grouped = plot_inputs(rows)
            means,tests = compare_experiments(columns,grouped,cfg,stats.TIER_SEPARATOR)
            results.append((sorted((m['column'],m['mean']) for m in means),tests[0]['p_raw']))
        self.assertEqual(results[0],results[1])

    def test_same_group_reuse_requires_resolution_and_unambiguous_matching(self):
        sources = [source(i,[(g,6,1+i*.1)]) for i,g in enumerate(('A','B','C','D','E'),1)]
        rows,audit = mesh.build(sources,[{} for _ in sources])
        self.assertEqual(len({r['_combined_replicate_id'] for r in rows}),5)
        rules = [{},{},{'match_replicates':{'6':'S2:6'}},{},{}]
        rows,audit = mesh.build(sources,rules)
        self.assertEqual(len({r['_combined_replicate_id'] for r in rows}),4)
        self.assertEqual({r['_combined_replicate_id'] for r in rows if r['_combined_source'] in ('S2','S3')},
                         {'rep6 (S2+S3)'})
        with self.assertRaisesRegex(ValueError,'ambiguous'):
            mesh.build(sources,[{},{},{'shared_replicates':['6']},{},{}])
        duplicate = source(6,[('A',6,1.5)])
        with self.assertRaisesRegex(ValueError,'same hierarchy group'):
            mesh.build([sources[0],duplicate],[{},{}])
        rows,_ = mesh.build([sources[0],duplicate],[{}, {'match_replicates':{'6':'S1:6'}}])
        self.assertEqual({r['_combined_replicate_id'] for r in rows},{'rep6'})

    def test_invalid_matching_and_same_source_replicate_collapse_are_rejected(self):
        sources,rules = case()
        for target in ('S2:6','S0:1','S1:7','invalid','S1:1'):
            invalid = copy.deepcopy(rules)
            invalid[1]['match_replicates']={'5':target}
            with self.subTest(target=target),self.assertRaises(ValueError):
                mesh.build(sources,invalid)
        rules[1]['values']={'replicate':{'5':'6'}}
        with self.assertRaisesRegex(ValueError,'collapsed'):
            mesh.build(sources,rules)

    def test_gui_all_sources_editable_default_independent_and_coverage_visible(self):
        sources,_ = case()
        wizard = CombineDialog(metrics=[METRIC],preferred=METRIC,channel='561')
        for s in sources:wizard.add_source(s)
        with patch.object(QMessageBox,'warning',side_effect=AssertionError):
            wizard.advance()
            self.assertEqual(wizard.tabs.count(),2)
            first=wizard.editors[0][1]
            first['replicate','1'][0].setText('6')
            first['condition','Overnight-beads'][0].setCurrentText('FLAG-beads')
            match=wizard.editors[1][1]['replicate','6'][1]
            self.assertEqual(match.currentData(),'')
            self.assertGreaterEqual(match.findData('S1:1'),0)
            wizard.advance()
            self.assertEqual(wizard.stack.currentIndex(),2)
            self.assertEqual(wizard.coverage.rowCount(),12)
            self.assertEqual([wizard.numbers.item(i,2).text() for i in range(2)],['6','6'])
            # A deliberate match must be re-reviewed if one number changes.
            wizard.show_step(1)
            match.setCurrentIndex(match.findData('S1:1'))
            first['replicate','1'][0].setText('7')
            self.assertEqual(match.currentData(),'S1:1')
            with self.assertRaisesRegex(ValueError,'same project number'):
                mesh.build(wizard.sources,wizard.rules())
        wizard.close()

    def test_snapshot_v2_requires_identity_and_v1_remains_readable(self):
        rows,audit = mesh.build(*case())
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            def write(version):
                with (root/mesh.SNAPSHOT).open('w',newline='',encoding='utf8') as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
                audit['schema_version']=version
                audit['snapshot']=dict(file=mesh.SNAPSHOT,sha256=mesh.digest(root/mesh.SNAPSHOT),measurement_rows=len(rows))
                (root/mesh.PROJECT).write_text(json.dumps(audit),encoding='utf8')
            write(2)
            self.assertEqual(len(stats.read_measurement_rows(root)[0]),24)
            rows[0]['_combined_replicate_id']=''
            write(2)
            with self.assertRaisesRegex(ValueError,'biological replicate identities'):
                stats.read_measurement_rows(root)
            for r in rows:r.pop('_combined_replicate_id')
            write(1)
            self.assertEqual(len(stats.read_measurement_rows(root)[0]),24)
