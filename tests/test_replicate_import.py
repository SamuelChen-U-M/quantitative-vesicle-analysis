"""Replicate import must preserve pairing, missingness and the shared renderer."""
import csv
from itertools import combinations
import json
import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from scipy.stats import ttest_rel
from matplotlib.figure import Figure
from vesicle_replicate_import import parse_rows, read_table, plot_config, export_bundle
import compute_ratio_summary as plotting


ROWS = [['Replicate', 'Control', 'Treatment A', 'Treatment B'],
        [1, 1.05, 1.32, 1.48], [2, .92, 1.20, 1.52], [3, 1.13, 1.30, 1.65],
        [4, 1.0, 1.24, 1.45], [5, .96, 1.38, 1.40], [6, 1.08, 1.29, 1.72],
        [7, .89, 1.16, 1.37]]


class ReplicateImportTests(unittest.TestCase):
    def test_paired_statistics_and_export(self):
        table = parse_rows(ROWS)
        config = plot_config(table)
        config['statistics']['comparisons'] = [dict(a=[a], b=[b], levels=['condition'])
            for a, b in combinations(table['conditions'], 2)]
        plotting.apply_chart_style()
        figure = Figure()
        layout = plotting.draw_experiment_bar_figure(figure, table['values'], config, 'Signal', 'above', float('nan'))
        data = np.asarray([row[1:] for row in ROWS[1:]])
        for i, row in enumerate(layout['bar_statistics']):
            self.assertEqual(row['n_experiments'], 7)
            self.assertEqual(row['n_objects'], 0)
            self.assertAlmostEqual(row['mean'], data[:, i].mean())
            self.assertAlmostEqual(row['sd'], data[:, i].std(ddof=1))
            self.assertAlmostEqual(row['sem'], data[:, i].std(ddof=1) / np.sqrt(7))
        raw = np.array([ttest_rel(data[:, b], data[:, a]).pvalue for a, b in combinations(range(3), 2)])
        order = np.argsort(raw)
        expected = np.empty(3)
        expected[order] = np.minimum(1, np.maximum.accumulate(raw[order] * [3, 2, 1]))
        np.testing.assert_allclose([r['p_raw'] for r in layout['comparisons']], raw)
        np.testing.assert_allclose([r['p_adjusted'] for r in layout['comparisons']], expected)
        self.assertTrue(all(r['n_pairs'] == 7 for r in layout['comparisons']))
        self.assertTrue(any('7 independent replicate' in t.get_text() for t in figure.texts))
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / 'export'
            export_bundle(folder, table, config, figure, layout)
            self.assertIn('<svg', (folder / 'mean_bars.svg').read_text(encoding='utf-8'))
            self.assertEqual(json.loads((folder / 'analysis.json').read_text())['input']['values'], table['values'])
            self.assertNotIn('n_objects', (folder / 'bar_statistics.csv').read_text())
            with self.assertRaises(FileExistsError):
                export_bundle(folder, table, config, figure, layout)

    def test_missing_and_input_validation(self):
        rows = [r[:] for r in ROWS]
        rows[2][2] = ''
        table = parse_rows(rows)
        config = plot_config(table)
        config['statistics']['comparisons'] = [dict(a=['Control'], b=['Treatment A'])]
        analysis = plotting.experiment_bar_analysis(table['values'], config)
        self.assertEqual(analysis['comparisons'][0]['n_pairs'], 6)
        self.assertEqual(len(table['values']), 20)
        for replacement in ('=A1*2', 'nan', 'inf', True, 'not a number'):
            bad = [r[:] for r in ROWS]
            bad[1][1] = replacement
            with self.assertRaises(ValueError):
                parse_rows(bad)
        with self.assertRaises(ValueError):
            parse_rows(ROWS + [ROWS[1]])
        with self.assertRaises(ValueError):
            parse_rows([['Replicate', 'A', 'A'], [1, 2, 3]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'test.csv'
            with path.open('w', newline='') as stream:
                csv.writer(stream).writerows(ROWS)
            self.assertEqual(read_table(path)['values'], parse_rows(ROWS)['values'])

    def test_dialog_and_no_image_filters(self):
        from PyQt6.QtCore import Qt
        from PyQt6.QtWidgets import QApplication
        from vesicle_replicate_import_gui import ReplicateImportDialog
        app = QApplication.instance() or QApplication([])
        dialog = ReplicateImportDialog(style={'hierarchy_selection': {'condition': ['unrelated']},
            'experiment_bars': {'normalization': {'enabled': True, 'level': 'condition', 'reference': 'old'}}})
        dialog.load_table(parse_rows(ROWS))
        self.assertIsNotNone(dialog.layout_result, dialog.status.text())
        self.assertFalse(dialog.config['experiment_bars']['normalization']['enabled'])
        dialog.pairs.item(0).setCheckState(Qt.CheckState.Checked)
        dialog.refresh()
        self.assertEqual(dialog.layout_result['comparisons'][0]['n_pairs'], 7)
        dialog.controls.texts['y_min'].setText('invalid')
        dialog.refresh()
        self.assertFalse(dialog.export_button.isEnabled())
        dialog.controls.texts['y_min'].clear()
        dialog.refresh()
        self.assertTrue(dialog.export_button.isEnabled())
        dialog.timer.stop()
        dialog.close()
        dialog.deleteLater()
        app.processEvents()

    def test_excel_sheet_selection_and_formulas(self):
        # Tiny in-memory OOXML fixture exercises the real Excel reader without
        # requiring Excel or relying on formula caches from an external workbook.
        from zipfile import ZipFile
        from xml.sax.saxutils import escape
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input.xlsx'
            def workbook(formula=False):
                with ZipFile(path, 'w') as archive:
                    archive.writestr('[Content_Types].xml', '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/></Types>')
                    archive.writestr('xl/workbook.xml', '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Data" sheetId="1" r:id="rId1"/></sheets></workbook>')
                    archive.writestr('xl/_rels/workbook.xml.rels', '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>')
                    cells = []
                    for r, row in enumerate(ROWS, 1):
                        line = []
                        for c, value in enumerate(row):
                            coordinate = f'{chr(65+c)}{r}'
                            if formula and coordinate == 'B2':
                                line.append(f'<c r="{coordinate}"><f>1+1</f><v>2</v></c>')
                            elif isinstance(value, str):
                                line.append(f'<c r="{coordinate}" t="inlineStr"><is><t>{escape(value)}</t></is></c>')
                            else:
                                line.append(f'<c r="{coordinate}"><v>{value}</v></c>')
                        cells.append(f'<row r="{r}">{"".join(line)}</row>')
                    archive.writestr('xl/worksheets/sheet1.xml', '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>' + ''.join(cells) + '</sheetData></worksheet>')
            workbook()
            self.assertEqual(read_table(path, 'Data')['values'], parse_rows(ROWS)['values'])
            workbook(formula=True)
            with self.assertRaisesRegex(ValueError, 'paste calculated values'):
                read_table(path, 'Data')


if __name__ == '__main__':
    unittest.main()
