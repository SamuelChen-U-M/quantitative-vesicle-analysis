"""Figure-specific controls for the experiment-means bar chart."""
import math
from PyQt6.QtWidgets import (QCheckBox, QDoubleSpinBox, QGridLayout, QGroupBox,
                             QLabel, QLineEdit)
from vesicle_experiment_bars import display_options


class BarDisplayControls(QGroupBox):
    def __init__(self, changed):
        super().__init__("Axes and marks · mean bars only")
        grid = QGridLayout(self)
        self.texts, self.spins, self.checks = {}, {}, {}
        for row, (key, label, hint) in enumerate((
            ("title", "Title", "Use shared title"), ("x_label", "X label", "Use shared X label"),
            ("y_label", "Y label", "Use metric name"), ("y_min", "Y minimum", "Auto"),
            ("y_max", "Y maximum", "Auto"), ("tick_step", "Linear tick interval", "Auto"),
        )):
            edit = QLineEdit()
            edit.setPlaceholderText(hint)
            edit.textChanged.connect(changed)
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(edit, row, 1)
            self.texts[key] = edit
        for row, (key, label, low, high, step, default) in enumerate((
            ("width", "Bar width (fraction of column)", 0., 1., .05, 0.),
            ("fill_alpha", "Bar fill opacity", 0., 1., .05, .28),
            ("replicate_mean_size", "Mean symbol size", 5., 200., 1., 36.),
            ("mean_spread", "Mean symbol spacing", 0., .8, .02, .24),
            ("line_width", "Symbol outline width", .2, 3., .1, .8),
        ), 6):
            spin = QDoubleSpinBox()
            spin.setRange(low, high)
            spin.setSingleStep(step)
            if key == "width":
                spin.setSpecialValueText("Shared bar width")
            spin.setValue(default)
            spin.valueChanged.connect(changed)
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(spin, row, 1)
            self.spins[key] = spin
        for i, (key, label, default) in enumerate((
            ("log_scale", "Log Y axis", False), ("show_threshold", "Threshold line (raw units)", False),
            ("show_means", "Experiment means", True), ("show_errors", "Error bars", True),
            ("show_replicate_legend", "Experiment legend", True), ("show_counts", "Sample counts", True)
        )):
            check = QCheckBox(label)
            check.setChecked(default)
            check.toggled.connect(changed)
            grid.addWidget(check, 11 + i // 2, i % 2)
            self.checks[key] = check
        self.checks["log_scale"].toggled.connect(self.texts["tick_step"].setDisabled)

    def settings(self):
        values = {k: edit.text().strip() for k, edit in self.texts.items()}
        for k in ("y_min", "y_max", "tick_step"):
            # Retain an invalid entry so the renderer can explain the error
            # instead of silently exporting an automatic axis.
            try:
                number = float(values[k]) if values[k] else None
                if number is None or math.isfinite(number):
                    values[k] = number
            except ValueError:
                pass
        values.update({k: widget.value() for k, widget in self.spins.items()})
        values.update({k: widget.isChecked() for k, widget in self.checks.items()})
        return values

    def restore(self, config):
        display = display_options(config)
        display["fill_alpha"] = (config.get("experiment_bars") or {}).get("fill_alpha", .28)
        for k, edit in self.texts.items():
            edit.setText("" if display[k] is None else str(display[k]))
        for k, spin in self.spins.items():
            spin.setValue(float(display[k]))
        for k, check in self.checks.items():
            check.setChecked(bool(display[k]))
