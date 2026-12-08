"""v7 end-to-end boundaries: calibrated input, segmentation save, review and plotting."""
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog
import compute_ratio_summary as stats
import preprocess_flatfield as flat
from vesicle_analysis_gui import MaskEditorTab, AnalysisSummaryTab
from vesicle_field_review import status
from vesicle_mask_editor import ShapeDialog, circle_points, overlay_image
from vesicle_outline import extract_outline
from vesicle_review_session import ReviewSession, records, publish_session
from test_review_session import minimal_run, METRIC
from validation.v6_3_7.synthetic_runs import make_source, corrections
import vesicle_combine as mesh


class V7Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_shared_calibration_never_uses_specimens_or_alters_dic(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            refs = p/'reference'
            refs.mkdir()
            field = np.tile(np.linspace(.6,1.4,96),(64,1))
            for n in range(3):
                tifffile.imwrite(refs/f"ref{n}.tif", (100 + (900+n)*field).astype('uint16'))
            for ch, amplitude in (('488',300),('561',700),('DIC',50)):
                folder = p/'samples'/ch
                folder.mkdir(parents=True)
                tifffile.imwrite(folder/'field.tif', (100+amplitude*field).astype('uint16'))
            def args(out):
                return ['--input-dir',str(p/'samples'),'--output-dir',str(p/out),'--reference-dir',str(refs),
                        '--micron-per-pixel','1','--smoothing-um','1','--field-downsample','1','--camera-offset','100']
            flat.main(args('out'))
            first = tifffile.imread(p/'out/_flatfield_reference/field_488.tif')
            np.testing.assert_array_equal(first,tifffile.imread(p/'out/_flatfield_reference/field_561.tif'))
            self.assertEqual((p/'samples/DIC/field.tif').read_bytes(),(p/'out/DIC/field.tif').read_bytes())
            for ch, expected in [('488',400),('561',800)]:
                actual = tifffile.imread(p/f'out/{ch}/field.tif')[:,2:-2]
                self.assertLess(float(np.abs(actual-expected).max()),3)
            tifffile.imwrite(p/'samples/488/field.tif',np.full(field.shape,2000,'uint16'))
            flat.main(args('out2'))
            np.testing.assert_array_equal(first,tifffile.imread(p/'out2/_flatfield_reference/field_488.tif'))
            tifffile.imwrite(refs/'bad.tif',np.full(field.shape,65535,'uint16'))
            with self.assertRaisesRegex(ValueError,'Clipped'):
                flat.main(args('bad'))
            self.assertFalse((p/'bad').exists())
            with self.assertRaises(SystemExit):
                flat.main(args('bad')[:4]+args('bad')[6:])

    def test_add_bend_move_cancel_enter_and_mask_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'labels.tif'
            yy,xx=np.indices((120,120))
            labels=np.zeros(yy.shape,'uint16')
            for i,(x,y) in enumerate(((25,25),(60,28),(91,30),(29,75),(87,80)),1):
                labels[(xx-x)**2+(yy-y)**2<=9**2]=i
            tab=MaskEditorTab()
            tab.current_image=(np.cos(xx/7)*50+120+yy/2)
            tab.current_mask=labels.astype(int)
            tab.mask_path=p
            tifffile.imwrite(p,labels)
            points=circle_points((56,76),(63,76))
            self.assertEqual(tab.mask_fill.value(),12)
            outline=overlay_image(tab.display_gray(),labels,0,tab.get_color_for_label)
            self.assertEqual(outline[25,25,0],tab.display_gray()[25,25])
            def drag(d, a, b):
                c=d.canvas; scale,l,t=c.geometry_map()
                pt=lambda x,y:QPoint(round(l+x*scale),round(t+y*scale))
                QTest.mousePress(c,Qt.MouseButton.LeftButton,pos=pt(*a))
                QTest.mouseMove(c,pt(*b))
                QTest.mouseRelease(c,Qt.MouseButton.LeftButton,pos=pt(*b))
            dlg=ShapeDialog(tab,6,points)
            dlg.show(); self.app.processEvents()
            drag(dlg,(63,76),(67,75))
            self.assertFalse(np.array_equal(dlg.canvas.points,points))
            dlg.canvas.undo_drag()
            np.testing.assert_array_equal(dlg.canvas.points,points)
            drag(dlg,(56,76),(59,78))
            self.assertGreater(dlg.canvas.points[:,1].mean(),points[:,1].mean()+1)
            QTest.keyClick(dlg.canvas,Qt.Key.Key_Return)
            self.assertEqual(dlg.result(),QDialog.DialogCode.Accepted)
            saved=tifffile.imread(p)
            self.assertTrue(np.any(saved==6))
            np.testing.assert_array_equal(saved[labels>0],labels[labels>0])
            tab.current_mask=saved
            old=extract_outline(saved==2)
            dlg=ShapeDialog(tab,2,old)
            dlg.canvas.points=old+[0,31]
            dlg.save()
            self.assertIn('Overlaps mask',dlg.note.text())
            dlg.reject()
            np.testing.assert_array_equal(saved,tifffile.imread(p))
            dlg=ShapeDialog(tab,2,old)
            dlg.canvas.points=old+[2,-2]
            dlg.save()
            changed=tifffile.imread(p)
            np.testing.assert_array_equal(changed==2,np.roll(saved==2,(2,-2),axis=(0,1)))
            np.testing.assert_array_equal(changed[saved==6],saved[saved==6])
            tab.close()

    def test_folder_entry_selects_fluorescence_and_preserves_morphology_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp); tab=AnalysisSummaryTab()
            tab.auto_preview.setChecked(False)
            def load(name, rows):
                folder=base/name; folder.mkdir()
                with (folder/'objects.csv').open('w',newline='') as handle:
                    writer=csv.DictWriter(handle,fieldnames=rows[0])
                    writer.writeheader();writer.writerows(rows)
                tab.csv_dir_edit.setText(str(folder)); tab.csv_dir_edit.editingFinished.emit()
            fields=dict(image_file='a.tif',mask_file='a_cp_masks.tif',condition='A',datapoint='B',
                        equivalent_diameter_um='5',replicate='1',vesicle_id='1')
            load('signals',[dict(fields,signal_channel=ch) for ch in ('561','DIC','488','')])
            self.assertEqual([tab.signal_channel_combo.itemData(i) for i in range(tab.signal_channel_combo.count())],['488','561'])
            self.assertEqual(tab.signal_channel_combo.currentData(),'488')
            tab.set_replicate_selection(['rep1'])
            load('counts',[dict(fields,measurement_mode='segmentation')])
            self.assertEqual(tab.signal_channel_combo.currentText(),'Segmentation morphology')
            self.assertIsNone(tab.selected_replicates)
            self.assertEqual(len(tab._build_records()[-1]),1)
            load('untagged',[fields])
            with self.assertRaisesRegex(ValueError,'fluorescence channel'):
                tab._build_records()
            tab.close()

    def test_edge_default_published_bulk_and_individual_override(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp); source=p/'Results'; minimal_run(source)
            with (source/'data.csv').open(newline='') as f:
                rows=list(csv.DictReader(f))
            for i,r in enumerate(rows):
                r.update(object_type='guv',qc_flags=['touches_image_edge','alignment_touches_image_edge',
                    'alignment_touches_image_edge','background_insufficient',''][i],
                    alignment_status='alignment_off',touches_image_edge=(i==0))
            with (source/'data.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
            mf=source/'current_measurements.json';m=json.loads(mf.read_text())
            m['files'][0]['sha256']=hashlib.sha256((source/'data.csv').read_bytes()).hexdigest()
            mf.write_text(json.dumps(m))
            rows,_=stats.read_measurement_rows(source)
            s=ReviewSession(source,rows)
            self.assertFalse(s.path.exists())
            self.assertEqual([status(s.effective(r),METRIC) for r in rows[:3]],['excluded']*3)
            self.assertEqual(status(s.effective(rows[3]),METRIC),'failed')
            s.decide(rows,METRIC,'validate_remaining')
            s.decide(rows[1:2],METRIC,'include')
            s=ReviewSession(source,rows)
            self.assertEqual(status(s.effective(rows[1]),METRIC),'included')
            publish_session(s,None,None,p/'Reviewed')
            revised,_=stats.read_measurement_rows(p/'Reviewed')
            self.assertEqual(records(revised[0])['*']['source'],'edge_default')
            self.assertEqual(status(revised[1],METRIC),'included')
            self.assertFalse(np.isfinite(float(revised[1][METRIC])))
            self.assertEqual(status(revised[2],METRIC),'excluded')
            self.assertFalse(ReviewSession(p/'Reviewed',revised).dirty)
            self.assertEqual(len(stats.collect_values(revised,METRIC,False,[],[],'561')),1)
            self.assertEqual(len(json.loads((p/'Reviewed/review_audit.json').read_text())['automatic_edge_exclusions']),2)

    def test_selected_reps_filter_plots_while_all_controls_remain_available(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)
            project=mesh.save_project(p/'Combined',[mesh.inspect_source(make_source(p,i)) for i in range(1,6)],
                                      corrections(5))
            tab=AnalysisSummaryTab()
            tab.auto_preview.setChecked(False)
            tab.open_combined_project(project,axis='condition',metric=METRIC)
            self.assertEqual([tab.signal_channel_combo.itemText(i) for i in range(tab.signal_channel_combo.count())],['561'])
            tab.set_replicate_selection(['rep1','rep2','rep4'])
            cfg=tab.build_plot_config()
            cfg['tiers']=[dict(level='condition',display_name='Condition')]
            cfg['analysis'].update(use_control_threshold=True,control_condition='Mix A',control_percentile=50)
            cfg['statistics'].update(enabled=True,method='paired',comparisons=[dict(a=['Mix A'],b=['Mix B'],levels=['condition'],show=True)])
            tab.apply_plot_config(cfg)
            cfg,records,images,metric,threshold,rows=tab._build_records()
            values=tab._collect_preview_values(rows,metric)
            self.assertEqual({r['replicate'] for r in values},{'rep1','rep2','rep4'})
            raw=stats.read_measurement_rows(project.parent)[0]
            control=[v['value'] for v in stats.collect_values([r for r in raw if r['condition']=='Mix A'],metric,True,[],[],'561')]
            self.assertEqual(threshold,float(np.median(control)))
            means,pairs=stats.distribution_experiment_analysis(values,cfg,metric)
            self.assertEqual({r['replicate'] for r in means},{'rep1','rep2','rep4'})
            self.assertEqual(pairs[0]['n_pairs'],3)
            # One condition loses rep4: the paired test uses the two shared IDs only.
            fewer=[v for v in values if not(v['replicate']=='rep4' and v['condition']=='Mix B')]
            self.assertEqual(stats.distribution_experiment_analysis(fewer,cfg,metric)[1][0]['n_pairs'],2)
            import vesicle_experiment_bars as bars
            cfg['experiment_bars']['normalization'] = dict(enabled=True, level='condition', reference='Mix A')
            columns, grouped = stats._distribution_groups(values, cfg, False)
            normalized = bars.analyze(columns, grouped, cfg, stats.TIER_SEPARATOR)
            self.assertEqual({r['replicate'] for r in normalized['means']}, {'rep1','rep2','rep4'})
            self.assertEqual(normalized['comparisons'][0]['n_pairs'], 3)
            cfg['export'].update(formats=['png'],distribution=True,ecdf=True,experiment_bars=True)
            config=p/'plot.json';config.write_text(json.dumps(cfg))
            code=stats.main(['--dir',str(project.parent),'--plot-config',str(config),'--distribution-values'])
            self.assertIn(code,(0,None))
            for suffix in ('distribution_values','experiment_means','source_values'):
                f=next(project.parent.glob('*_'+suffix+'.csv'))
                with f.open(newline='') as h:
                    self.assertEqual({r['replicate'] for r in csv.DictReader(h)},{'rep1','rep2','rep4'})
            with next(project.parent.glob('*_comparisons.csv')).open(newline='') as h:
                self.assertEqual(next(csv.DictReader(h))['n_pairs'],'3')
            tab.close()
