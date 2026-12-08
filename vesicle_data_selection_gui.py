"""Native Step 6 selection dialog. Changes are local until Apply is pressed."""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QStackedWidget, QWidget, QPushButton, QDialogButtonBox)
from experiment_metadata import DEFAULT_LEVEL_NAMES
from vesicle_data_selection import LEVELS, available_values, filter_rows, validate_selection


class DataSelectionDialog(QDialog):
    def __init__(self, rows, selection, level_names=None, normalization=None, control="", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Data selection for plots · Step 6")
        self.resize(760, 640)
        self.setSizeGripEnabled(True)
        self.rows = rows
        self.names = dict(DEFAULT_LEVEL_NAMES, **(level_names or {}))
        self.values = available_values(rows)
        selected = validate_selection(selection)
        self.result_selection = None
        self.listings = {}
        self._updating = False
        layout = QVBoxLayout(self)
        title = QLabel("Choose values to display")
        layout.addWidget(title)
        picker = QHBoxLayout()
        self.navigation = QListWidget()
        self.navigation.setFixedWidth(210)
        picker.addWidget(self.navigation)
        self.pages = QStackedWidget()
        picker.addWidget(self.pages, 1)
        layout.addLayout(picker, 1)
        norm = normalization or {}
        for level in LEVELS:
            self.navigation.addItem(self.names.get(level, level))
            page = QWidget()
            page_layout = QVBoxLayout(page)
            header = QHBoxLayout()
            header.addWidget(QLabel(self.names.get(level, level)), 1)
            all_button = QPushButton("Select all")
            all_button.setAutoDefault(False)
            all_button.clicked.connect(lambda unused=False, key=level: self.select_all(key))
            header.addWidget(all_button)
            page_layout.addLayout(header)
            listing = QListWidget()
            self.listings[level] = listing
            wanted = selected.get(level, self.values[level])
            for value in self.values[level]:
                text = value or "Not recorded"
                if norm.get("enabled") and norm.get("level") == level and str(norm.get("reference", "")) == value:
                    text += "   · Normalization reference"
                if level == "condition" and control and value.casefold() == control.strip().casefold():
                    text += "   · Cutoff reference"
                item = QListWidgetItem(text, listing)
                item.setData(Qt.ItemDataRole.UserRole, value)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if value in wanted else Qt.CheckState.Unchecked)
            listing.itemChanged.connect(lambda item, key=level: self.item_changed(key, item))
            page_layout.addWidget(listing)
            self.pages.addWidget(page)
        self.navigation.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.navigation.setCurrentRow(LEVELS.index("timepoint"))
        for text in (
            "Match any checked value within a level, and every selected level. Keep at least one value per level.",
            "Applies to plots, statistics comparing displayed groups, and their data exports.",
            "Unselected reference data stays available. Normalization uses the same biological replicate and matching hierarchy cohort. Control cutoffs use all eligible control data. QC and image exclusions still apply."
        ):
            label = QLabel(text)
            label.setWordWrap(True)
            layout.addWidget(label)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.count = QLabel()
        layout.addWidget(self.count)
        footer = QHBoxLayout()
        reset = QPushButton("Select all levels")
        reset.setAutoDefault(False)
        reset.clicked.connect(lambda: self.select_all())
        footer.addWidget(reset)
        footer.addStretch()
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.apply_button = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.apply_button.setText("Apply to plots")
        self.apply_button.setDefault(True)
        self.buttons.accepted.connect(self.apply)
        self.buttons.rejected.connect(self.reject)
        footer.addWidget(self.buttons)
        layout.addLayout(footer)
        self.refresh()

    def chosen(self, level):
        listing = self.listings[level]
        return [listing.item(i).data(Qt.ItemDataRole.UserRole) for i in range(listing.count())
                if listing.item(i).checkState() == Qt.CheckState.Checked]

    def selection(self):
        return {level: self.chosen(level) for level in LEVELS if self.chosen(level) != self.values[level]}

    def item_changed(self, level, item):
        if self._updating:
            return
        if not self.chosen(level):
            self._updating = True
            item.setCheckState(Qt.CheckState.Checked)
            self._updating = False
            self.refresh()
            self.status.setText(f"Keep at least one value for {self.names.get(level, level)}.")
        else:
            self.refresh()

    def select_all(self, level=None):
        self._updating = True
        for key in ([level] if level else LEVELS):
            listing = self.listings[key]
            for i in range(listing.count()):
                listing.item(i).setCheckState(Qt.CheckState.Checked)
        self._updating = False
        self.refresh()

    def refresh(self):
        missing = []
        for index, level in enumerate(LEVELS):
            n = len(self.chosen(level))
            self.navigation.item(index).setText(f"{self.names.get(level, level)}   {n}/{len(self.values[level])}")
            if not n:
                missing.append(self.names.get(level, level))
        count = len(filter_rows(self.rows, self.selection())) if not missing else 0
        self.apply_button.setEnabled(count > 0)
        self.count.setText(f"{count:,} of {len(self.rows):,} measurement rows selected, before metric QC.")
        self.status.setText("Choose values for: " + ", ".join(missing) if missing else
                            ("" if count else "No rows match this combination. Choose different values."))

    def apply(self):
        self.refresh()
        if self.apply_button.isEnabled():
            self.result_selection = validate_selection(self.selection())
            self.accept()
