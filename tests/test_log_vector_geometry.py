"""Vector editors must receive finite, viewport-sized log-bar geometry."""
import copy
import io
import re
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import compute_ratio_summary as plotting
from vesicle_replicate_import import parse_rows, plot_config


class LogVectorGeometryTests(unittest.TestCase):
    def render(self, rows, limits):
        table = parse_rows(rows)
        config = plot_config(table)
        config['experiment_bars'].update(log_scale=True, **limits)
        config['statistics']['comparisons'] = [dict(a=[table['conditions'][0]], b=[table['conditions'][1]])]
        figure = Figure()
        FigureCanvasAgg(figure)
        plotting.apply_chart_style()
        result = plotting.draw_experiment_bar_figure(figure, table['values'], config, 'Measurement', 'above', float('nan'))
        figure.canvas.draw()
        return figure, result, table, config

    def test_svg_bar_paths_are_bounded_and_statistics_unchanged(self):
        rows = [['Replicate', 'Control', 'Sample'], [1, 1700, 60000], [2, 1850, 75000],
                [3, 1810, 50000], [4, 2100, 63000]]
        for limits in ({}, {'y_min': 100, 'y_max': 100000}, {'y_min': 1800, 'y_max': 55000}):
            with self.subTest(limits=limits):
                fig, result, table, config = self.render(rows, limits)
                low, high = result['axes'].get_ylim()
                for bar in result['bars']:
                    if bar.get_visible():
                        self.assertAlmostEqual(bar.get_y(), low)
                        self.assertLessEqual(bar.get_y() + bar.get_height(), high * (1 + 1e-12))
                linear = copy.deepcopy(config)
                linear['experiment_bars']['log_scale'] = False
                analysis = plotting.experiment_bar_analysis(table['values'], linear)
                np.testing.assert_allclose([r['mean'] for r in result['replicate_means']],
                                           [r['mean'] for r in analysis['means']])
                self.assertEqual(result['comparisons'][0]['p_raw'], analysis['comparisons'][0]['p_raw'])
                out = io.StringIO()
                fig.savefig(out, format='svg')
                root = ET.fromstring(out.getvalue())
                width, height = map(float, root.attrib['viewBox'].split()[2:])
                for group in root.iter():
                    if re.fullmatch(r'experiment-bar-\d+', group.attrib.get('id', '')):
                        for path in group.iter('{http://www.w3.org/2000/svg}path'):
                            numbers = [float(v) for v in re.findall(r'-?\d+(?:\.\d+)?(?:e[+-]?\d+)?', path.attrib['d'])]
                            self.assertTrue(all(0 <= x <= width for x in numbers[0::2]), numbers)
                            self.assertTrue(all(0 <= y <= height for y in numbers[1::2]), numbers)
                self.assertNotIn('<image', out.getvalue())
                pdf = io.BytesIO()
                fig.savefig(pdf, format='pdf')
                self.assertTrue(pdf.getvalue().startswith(b'%PDF'))

    def test_cross_zero_errors_and_nonpositive_means_do_not_export_huge_geometry(self):
        rows = [['Replicate', 'Wide', 'Negative'], [1, -100, -4], [2, 200, -2], [3, 5, -3]]
        fig, result, _, _ = self.render(rows, {'y_min': 1, 'y_max': 100})
        self.assertFalse(result['bars'][1].get_visible())
        for error in result['errors']:
            for cap in error.lines[1]:
                y = np.asarray(cap.get_ydata())
                self.assertTrue(np.all(~np.isfinite(y) | ((y >= 1) & (y <= 100))))
            for collection in error.lines[2]:
                for segment in collection.get_segments():
                    self.assertTrue(np.all((segment[:, 1] >= 1) & (segment[:, 1] <= 100)))
        for mean in result['means']:
            offsets = mean.get_offsets()
            y = np.ma.asarray(offsets[:, 1]).compressed()
            self.assertTrue(np.all((y >= 1) & (y <= 100)))


if __name__ == '__main__':
    unittest.main()
