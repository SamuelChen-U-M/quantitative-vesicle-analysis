"""Step 6 entry point for paired, already summarized plate-reader measurements."""
from copy import deepcopy
from datetime import datetime
from itertools import combinations
from pathlib import Path

from matplotlib.figure import Figure
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QFileDialog,
    QHBoxLayout, QInputDialog, QLabel, QListWidget, QListWidgetItem, QMessageBox,
    QPushButton, QScrollArea, QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

import compute_ratio_summary as plotting
from vesicle_bar_display_gui import BarDisplayControls
from vesicle_plot_preview import PlotPreviewCanvas
from vesicle_replicate_import import read_table, plot_config, write_template, export_bundle


class FittedPreview(QWidget):
    """Preserve publication figure proportions when the dialog is resized."""
    def __init__(self, canvas):
        super().__init__()
        self.canvas = canvas
        canvas.setParent(self)

    def fit(self):
        w, h = self.canvas.figure.get_size_inches()
        scale = min(max(1, self.width()) / w, max(1, self.height()) / h)
        width, height = max(1, int(w * scale)), max(1, int(h * scale))
        self.canvas.setGeometry((self.width() - width) // 2, (self.height() - height) // 2, width, height)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit()


class ReplicateImportDialog(QDialog):
    def __init__(self, parent=None, style=None):
        super().__init__(parent)
        self.setWindowTitle('Import replicate data · mean bars')
        self.resize(1180, 850)
        self.style, self.table, self.config, self.layout_result = deepcopy(style or {}), None, {}, None
        self.figure = Figure()
        root = QVBoxLayout(self)
        hint = QLabel('One value per independent replicate and condition. Rows identify matched biological '
                      'replicates across conditions. Blank cells remain missing. Image measurements and Step 5 drafts are untouched.')
        hint.setWordWrap(True)
        root.addWidget(hint)
        buttons = QHBoxLayout()
        for title, callback in [('Open Excel / CSV…', self.browse), ('Save CSV template…', self.template)]:
            button = QPushButton(title)
            button.clicked.connect(callback)
            buttons.addWidget(button)
        self.export_button = QPushButton('Export figure and data…')
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export)
        buttons.addWidget(self.export_button)
        root.addLayout(buttons)
        body = QHBoxLayout()
        tabs = QTabWidget()
        tabs.setMaximumWidth(460)
        self.data_grid = QTableWidget()
        self.data_grid.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        tabs.addTab(self.data_grid, 'Imported data')
        settings = QWidget()
        settings_layout = QVBoxLayout(settings)
        self.controls = BarDisplayControls(self.schedule)
        self.controls.checks['show_threshold'].hide()
        self.controls.checks['show_means'].setText('Individual replicate values')
        settings_layout.addWidget(self.controls)
        self.errors = QComboBox()
        self.errors.addItems(['SD', 'SEM'])
        self.errors.currentTextChanged.connect(self.schedule)
        settings_layout.addWidget(QLabel('Error bars across independent replicates'))
        settings_layout.addWidget(self.errors)
        settings_layout.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(settings)
        tabs.addTab(scroll, 'Appearance')
        comparisons = QWidget()
        comparison_layout = QVBoxLayout(comparisons)
        label = QLabel('Select the comparisons to test. Two-sided paired t-tests match replicate IDs. '
                       'Holm correction applies across the selected comparisons. '
                       'Bars use all available values; each test uses only complete pairs.')
        label.setWordWrap(True)
        comparison_layout.addWidget(label)
        self.pairs = QListWidget()
        self.pairs.itemChanged.connect(self.schedule)
        comparison_layout.addWidget(self.pairs)
        tabs.addTab(comparisons, 'Paired comparisons')
        body.addWidget(tabs)
        self.canvas = PlotPreviewCanvas(self.figure)
        self.preview_panel = FittedPreview(self.canvas)
        body.addWidget(self.preview_panel, 1)
        root.addLayout(body, 1)
        self.status = QLabel('Open a table or save a blank template to fill in Excel.')
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.refresh)
        self.canvas.renderFailed.connect(self.render_error)

    def schedule(self, *args):
        if hasattr(self, 'timer'):
            self.export_button.setEnabled(False)
            self.timer.start(250)

    def render_error(self, message):
        self.export_button.setEnabled(False)
        self.status.setText(message)

    def template(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Save blank template', 'replicate_template.csv', 'CSV (*.csv)')
        if path:
            try:
                write_template(path)
                self.status.setText('Template saved. Rename the condition headers and enter your measurements; then open the table here.')
            except Exception as exc:
                QMessageBox.warning(self, 'Cannot save template', str(exc))

    def browse(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Import replicate measurements', '', 'Tables (*.xlsx *.csv)')
        if not path:
            return
        try:
            sheet = None
            if Path(path).suffix.lower() == '.xlsx':
                from openpyxl import load_workbook
                wb = load_workbook(path, read_only=True)
                names = wb.sheetnames
                wb.close()
                sheet, ok = QInputDialog.getItem(self, 'Worksheet', 'Choose the data worksheet', names, 0, False)
                if not ok:
                    return
            self.load_table(read_table(path, sheet))
        except Exception as exc:
            QMessageBox.warning(self, 'Cannot import table', str(exc))

    def load_table(self, table):
        self.table = table
        self.config = plot_config(table, self.style)
        self.controls.restore(self.config)
        self.errors.setCurrentText(self.config['experiment_bars'].get('error', 'sd').upper())
        names, ids = table['conditions'], table['replicates']
        self.data_grid.setRowCount(len(ids))
        self.data_grid.setColumnCount(len(names) + 1)
        self.data_grid.setHorizontalHeaderLabels(['Replicate'] + names)
        values = {(e['replicate'], e['condition']): e['value'] for e in table['values']}
        for row, identity in enumerate(ids):
            self.data_grid.setItem(row, 0, QTableWidgetItem(identity))
            for column, name in enumerate(names, 1):
                value = values.get((identity, name))
                self.data_grid.setItem(row, column, QTableWidgetItem('missing' if value is None else f'{value:g}'))
        self.data_grid.resizeColumnsToContents()
        self.pairs.clear()
        for a, b in combinations(names, 2):
            item = QListWidgetItem(f'{a} vs {b}')
            item.setData(Qt.ItemDataRole.UserRole, dict(a=[a], b=[b], levels=['condition'], show=True))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            # Do not silently assume all possible comparisons form the intended family.
            item.setCheckState(Qt.CheckState.Unchecked)
            self.pairs.addItem(item)
        self.refresh()

    def refresh(self):
        self.timer.stop()
        self.export_button.setEnabled(False)
        if not self.table:
            return
        try:
            self.config['experiment_bars'].update(self.controls.settings(), error=self.errors.currentText().lower())
            self.config['statistics']['comparisons'] = [self.pairs.item(i).data(Qt.ItemDataRole.UserRole)
                for i in range(self.pairs.count()) if self.pairs.item(i).checkState() == Qt.CheckState.Checked]
            plotting.apply_chart_style()
            self.layout_result = plotting.draw_experiment_bar_figure(
                self.figure, self.table['values'], self.config, 'Measurement', 'above', float('nan'))
            self.preview_panel.fit()
            self.canvas.content_changed()
            counts = [f"{row['column']}: n={row['n_experiments']}" for row in self.layout_result['bar_statistics']]
            tests = [f"{r['column_a']} vs {r['column_b']}: {r['n_pairs']} pairs" +
                     (f" ({r['reason']})" if r.get('reason') else '') for r in self.layout_result['comparisons']]
            self.status.setText(' | '.join(counts + tests) + f". Missing cells: {len(self.table['missing'])}.")
            self.export_button.setEnabled(True)
        except Exception as exc:
            self.layout_result = None
            self.canvas.show_message(str(exc))
            self.status.setText(str(exc))

    def export(self):
        self.refresh()
        if not self.layout_result:
            return
        parent = QFileDialog.getExistingDirectory(self, 'Choose parent folder for a new export bundle')
        if not parent:
            return
        folder = Path(parent) / datetime.now().strftime('Replicate_mean_bars_%Y%m%d_%H%M%S_%f')
        try:
            export_bundle(folder, self.table, self.config, self.figure, self.layout_result)
            self.status.setText(f'Saved SVG, PDF, PNG, data, statistics and analysis.json in {folder}')
        except Exception as exc:
            QMessageBox.warning(self, 'Export failed', str(exc))
