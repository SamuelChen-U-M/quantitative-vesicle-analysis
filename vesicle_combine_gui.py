"""Step 6 wizard for combining reviewed runs; the only write is Create project."""
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QPushButton, QStackedWidget,
    QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)
from vesicle_plot_preview import PlotPreviewCanvas
from matplotlib.figure import Figure

import compute_ratio_summary as stats
import vesicle_combine as mesh
from experiment_metadata import natural_key


def table(headers):
    view = QTableWidget(0, len(headers))
    view.setHorizontalHeaderLabels(headers)
    view.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    view.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    view.verticalHeader().hide()
    view.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    view.horizontalHeader().setStretchLastSection(True)
    return view


def add_row(view, *cells):
    n = view.rowCount()
    view.insertRow(n)
    for j, cell in enumerate(cells):
        if isinstance(cell, QWidget):
            view.setCellWidget(n, j, cell)
        else:
            item = QTableWidgetItem(str(cell))
            item.setToolTip(str(cell))
            view.setItem(n, j, item)
    return n


def note(text):
    label = QLabel(text)
    label.setWordWrap(True)
    return label


class CombineDialog(QDialog):
    def __init__(self, parent=None, initial="", metrics=(), preferred="", channel="", qc=True, allowed=()):
        super().__init__(parent)
        self.setWindowTitle("Combine reviewed runs")
        self.resize(920, 660)
        self.sources, self.editors, self.reviewed_paths = [], [], None
        self.project = None
        self.metrics = list(metrics)
        self.preferred, self.channel, self.qc, self.allowed = preferred, channel, qc, list(allowed)
        outer = QVBoxLayout(self)
        self.heading = QLabel()
        outer.addWidget(self.heading)
        self.stack = QStackedWidget()
        outer.addWidget(self.stack)
        self.pages = []
        for _ in range(3):
            page = QWidget()
            self.stack.addWidget(page)
            self.pages.append(QVBoxLayout(page))
        page = self.pages[0]
        page.addWidget(note("Add two to five reviewed Results folders in any order. You can correct names and replicate numbers in every source. "
                            "Only published measurements are read. The combined project has its own folder."))
        self.source_view = table(["Source", "Replicates", "Not excluded¹", "Excluded¹", "Reviewed Results folder"])
        page.addWidget(self.source_view)
        page.addWidget(note("¹ Object/channel rows before metric-specific QC. Missing measurements remain missing."))
        buttons = QHBoxLayout()
        self.add_button = QPushButton("Add reviewed Results…")
        self.add_button.clicked.connect(self.choose_source)
        buttons.addWidget(self.add_button)
        remove = QPushButton("Remove selected")
        remove.clicked.connect(self.remove_source)
        buttons.addWidget(remove)
        buttons.addStretch()
        page.addLayout(buttons)
        self.pages[1].addWidget(note("Edit any source below. Recorded value → Project value changes only matching rows in that source. "
                    "For example, change a newly analyzed FLAG run from replicate 1 to 6 without renumbering the other source. "
                    "Equal numbers in different groups do not establish biological pairing."))
        self.tabs = QTabWidget()
        self.pages[1].addWidget(self.tabs)
        preview = self.pages[2]
        preview.addWidget(note("Bars give each biological replicate equal weight. Each dot is one replicate mean. "
                    "Other hierarchy levels are pooled for this preview. Step 6 provides the full figure controls."))
        controls = QHBoxLayout()
        self.axis, self.metric, self.ch = QComboBox(), QComboBox(), QComboBox()
        for title, box in (("Group by",self.axis),("Measure",self.metric),("Channel",self.ch)):
            controls.addWidget(QLabel(title))
            controls.addWidget(box)
            box.currentIndexChanged.connect(self.redraw)
        preview.addLayout(controls)
        self.fig = Figure(figsize=(6, 2.8), tight_layout=True)
        self.canvas = PlotPreviewCanvas(self.fig, fluid=True)
        preview.addWidget(self.canvas, 2)
        self.numbers = table(["Group", "Scored object/channel rows", "Replicates", "Mean of replicate means"])
        details = QTabWidget()
        details.addTab(self.numbers,"Counts and means")
        self.changes = table(["Source", "Hierarchy level", "Recorded", "Project", "Scope"])
        details.addTab(self.changes,"Mapping decisions")
        self.coverage = table(["Condition", "Sub-condition", "Replicate", "Analysis identity", "Source", "Rows", "Excluded"])
        details.addTab(self.coverage,"Replicate coverage")
        preview.addWidget(details, 1)
        self.preview_note = note("")
        preview.addWidget(self.preview_note)
        footer = QHBoxLayout()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        self.back, self.next = QPushButton("Back"), QPushButton()
        self.back.clicked.connect(lambda: self.show_step(self.stack.currentIndex()-1))
        self.next.clicked.connect(self.advance)
        footer.addWidget(cancel)
        footer.addStretch()
        footer.addWidget(self.back)
        footer.addWidget(self.next)
        outer.addLayout(footer)
        self.initial = initial
        self.show_step(0)

    def show_step(self, n):
        self.stack.setCurrentIndex(n)
        self.heading.setText("<b>"+("1. Sources", "2. Review values", "3. Preview")[n]+"</b> &nbsp; · &nbsp; Combine reviewed runs")
        self.back.setEnabled(n > 0)
        self.next.setText(("Review values →", "Preview →", "Create plotting project…")[n])

    def choose_source(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose a reviewed Results folder", self.initial)
        if not folder:
            return
        try:
            try:
                src = mesh.inspect_source(folder)
            except mesh.UnrecordedReview as exc:
                if QMessageBox.question(self,"Review without changes",str(exc)+"\n\nDid you complete Step 5 for this run?",
                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                    return
                src = mesh.inspect_source(folder, True)
            self.add_source(src)
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(self, "Cannot add source", str(exc))

    def add_source(self, src):
        mesh.check_sources(self.sources+[src], minimum=1)
        self.sources.append(src)
        self.initial = str(src.path.parent)
        self.refresh_sources()

    def remove_source(self):
        i = self.source_view.currentRow()
        if i >= 0:
            self.sources.pop(i)
            self.refresh_sources()

    def refresh_sources(self):
        self.reviewed_paths = None
        self.add_button.setEnabled(len(self.sources)<5)
        self.source_view.setRowCount(0)
        for i, src in enumerate(self.sources,1):
            ex = src.info["explicitly_excluded_rows"]
            add_row(self.source_view, f"S{i}",
                    ", ".join(sorted(src.values["replicate"],key=natural_key)), len(src.rows)-ex, ex, str(src.path))

    def prepare_editors(self):
        paths = tuple(s.path for s in self.sources)
        if self.reviewed_paths == paths:
            return
        self.reviewed_paths = paths
        while self.tabs.count():
            widget = self.tabs.widget(0)
            self.tabs.removeTab(0)
            widget.deleteLater()
        self.editors = []
        available = {k:set().union(*(s.values[k] for s in self.sources)) for k in mesh.LEVELS}
        for i, src in enumerate(self.sources,1):
            page = QWidget()
            layout = QVBoxLayout(page)
            self.tabs.addTab(page, f"S{i} · {src.path.parent.name}/{src.path.name}")
            roles = ", ".join(src.info["identifier_roles"])
            layout.addWidget(note(f"S{i}: {src.path}   |   Recorded identifier roles: {roles}. "
                                  "Edits on this tab apply only to this source."))
            codes = QCheckBox("Check numeric sub_2 and sub_3 value meanings for this source")
            layout.addWidget(codes)
            view = table(["Hierarchy level", "Recorded value", "Project value",
                          "Affected groups / images", "Biological matching"])
            layout.addWidget(view)
            editors, code_rows = {}, []
            for k in mesh.LEVELS:
                for old in sorted(src.values[k],key=natural_key):
                    match = None
                    if k == "replicate" or k in mesh.CODES:
                        edit = QLineEdit(old)
                        if k == "replicate" and i > 1:
                            match = QComboBox()
                            match.setToolTip("A matching number alone is not a biological match. "
                                             "Select an earlier source only for a known matched experimental repeat.")
                    else:
                        edit = QComboBox()
                        edit.setEditable(True)
                        edit.addItems([old]+sorted(available[k]-{old},key=natural_key))
                    name = src.info["level_names"].get(k,k)
                    label = name if name==k else f"{name} ({k})"
                    tokens = {token for token,item in src.images.items() if item["original"].get(k)==old}
                    groups = ", ".join(sorted({src.images[t]["original"]["subcondition"] for t in tokens},key=natural_key))
                    images = len({src.images[t]["stem"] for t in tokens})
                    count = sum(r["_mesh_key"] in tokens for r in src.rows)
                    scope = f"{groups or '(unset)'} · {images} images · {count} rows"
                    r = add_row(view, label, old, edit, scope, match or "")
                    if k in mesh.CODES:
                        code_rows.append(r)
                        view.setRowHidden(r,True)
                    editors[k,old] = (edit,match)
                # Numeric-code rows are revealed only when explicitly requested.
            codes.toggled.connect(lambda state,v=view,rs=code_rows:[v.setRowHidden(r,not state) for r in rs])
            self.editors.append((codes,editors))
            layout.addWidget(note("Numeric codes are assumed consistent unless checked above. "
                                  "An independent FLAG replicate 6 may coexist with DELTA replicate 6. "
                                  "Use biological matching only for known matched repeats across sources; choose the match on the later source's tab. "
                                  "Within-source matching is retained. Reusing a number in the exact same hierarchy group requires a new number or an explicit match."))
        for _,edits in self.editors:
            for (level,_),(edit,_) in edits.items():
                if level=="replicate":
                    edit.textChanged.connect(self.refresh_matching)
        self.refresh_matching()

    def refresh_matching(self,*args):
        for i,(_,edits) in enumerate(self.editors):
            for (level,old),(edit,match) in edits.items():
                if level!="replicate" or match is None:
                    continue
                selected = match.currentData() or ""
                match.blockSignals(True)
                match.clear()
                match.addItem("Independent of earlier sources", "")
                number = edit.text().strip()
                for j,(_,previous) in enumerate(self.editors[:i]):
                    for (k,earlier),(other,_) in previous.items():
                        if k=="replicate" and number and other.text().strip()==number:
                            match.addItem(f"Same repeat as S{j+1}: recorded {earlier} → {number}", f"S{j+1}:{earlier}")
                index=match.findData(selected)
                if selected and index<0:
                    match.addItem("Review previous match: "+selected+" (numbers now differ)",selected)
                    index=match.count()-1
                match.setCurrentIndex(max(0,index))
                match.blockSignals(False)

    def rules(self):
        rules = []
        for i,(codes,editors) in enumerate(self.editors,1):
            maps, matches = defaultdict(dict), {}
            for (k,old),(edit,match) in editors.items():
                new = edit.currentText().strip() if isinstance(edit,QComboBox) else edit.text().strip()
                if k in mesh.CODES and not codes.isChecked():
                    new = old
                if not new:
                    self.tabs.setCurrentIndex(i-1)
                    raise ValueError(f"S{i}: choose a project value for {k} = {old!r}, or keep its original spelling.")
                maps[k][old] = new
                if match is not None and match.currentData():
                    matches[old] = match.currentData()
            rules.append(dict(values=dict(maps), match_replicates=matches, review_codes=codes.isChecked()))
        return rules

    def prepare_preview(self):
        self.settings = self.rules()
        self.project_rows, self.audit = mesh.build(self.sources, self.settings)
        self.changes.setRowCount(0)
        self.coverage.setRowCount(0)
        counts = defaultdict(lambda:[0,0])
        for row in self.project_rows:
            key = (row["original_condition"],row["subcondition"],row["replicate"],
                   row["_combined_replicate_id"],row["_combined_source"])
            counts[key][0] += 1
            counts[key][1] += bool(mesh.excluded(row))
        for key,(total,excluded) in sorted(counts.items(),key=lambda item:natural_key(" | ".join(item[0]))):
            add_row(self.coverage,*key,total,excluded)
        for src in self.audit["sources"]:
            add_row(self.changes,src["id"],"Numeric code meanings","",src["code_meanings"],"sub_2 and sub_3")
            for assignment in src["replicate_assignments"]:
                add_row(self.changes,src["id"],"Biological identity",assignment["recorded"],
                        assignment["analysis_id"],"Used for means, normalization and comparisons")
            for level, mappings in src["value_mappings"].items():
                for item in mappings:
                    original, target = item["original"], item["project"]
                    outcome = target if original != target else target+" (kept)"
                    if level=="replicate" and target in src["confirmed_same_biological_replicates"]:
                        outcome += " · shared biological replicate"
                    add_row(self.changes,src["id"],level,original,outcome,f"{item['affected_images']} images · {item['affected_measurement_rows']} rows")
        for box in (self.axis,self.metric,self.ch):
            box.blockSignals(True)
            box.clear()
        for k in mesh.LEVELS:
            if any(s.values[k] for s in self.sources):
                self.axis.addItem(self.audit["level_names"][k],k)
        self.axis.setCurrentIndex(max(0,self.axis.findData("subcondition")))
        fields = {k for s in self.sources for k in s.fields}
        for metric in self.metrics:
            if metric in fields and self.metric.findText(metric)<0:
                self.metric.addItem(metric)
        if self.metric.findText(self.preferred)>=0:
            self.metric.setCurrentText(self.preferred)
        for ch in stats.fluorescence_channels(self.project_rows):
            self.ch.addItem(ch or "(unlabeled)",ch)
        if self.ch.findData(self.channel)>=0:
            self.ch.setCurrentIndex(self.ch.findData(self.channel))
        for box in (self.axis,self.metric,self.ch):
            box.blockSignals(False)
        self.redraw()

    def redraw(self,*args):
        try:
            self._draw_preview()
        except Exception as exc:
            self.numbers.setRowCount(0)
            self.canvas.show_message(str(exc))
            self.preview_note.setText("Preview unavailable. Check the measure, channel and grouping.")

    def _draw_preview(self):
        if not hasattr(self,"project_rows"):
            return
        level,metric,ch = self.axis.currentData(),self.metric.currentText(),self.ch.currentData()
        if not level:
            return
        rows = [dict(r, condition=r[mesh.RAW[level]] or "(unset)") for r in self.project_rows if r.get("signal_channel","")==ch]
        kept = stats.collect_values(rows,metric,self.qc,self.allowed,[],ch or "")
        groups = defaultdict(lambda:defaultdict(list))
        for r in kept:
            groups[r["condition"]][r["replicate"]].append(r["value"])
        self.fig.clear()
        ax = self.fig.subplots()
        self.numbers.setRowCount(0)
        labels = sorted({r["condition"] for r in rows})
        for i,label in enumerate(labels):
            reps = groups[label]
            means = [mean(v) for v in reps.values()]
            if means:
                ax.bar(i,mean(means),yerr=stdev(means) if len(means)>1 else None,capsize=3,color="#a5cbd2")
                ax.scatter([i+(j-(len(means)-1)/2)*min(.08,.5/len(means)) for j in range(len(means))],means,color="#224957",zorder=3)
            add_row(self.numbers,label,sum(map(len,reps.values())),len(means),f"{mean(means):.5g}" if means else "—")
        ax.set_xticks(range(len(labels)),labels,rotation=15 if len(labels)>2 else 0)
        ax.set_ylabel(metric.replace("_"," "))
        self.canvas.content_changed()
        n = sum(s.info["explicitly_excluded_rows"] for s in self.sources)
        represented = {r["image"].partition(":")[0] for r in kept}
        missing = [f"S{i}" for i in range(1,len(self.sources)+1) if f"S{i}" not in represented]
        coverage = (" No scored values for this measure/channel in: "+", ".join(missing)+".") if missing else ""
        self.preview_note.setText(f"{len(self.sources)} sources · {len(self.project_rows)} measurement rows · {n} explicitly excluded across all channels. "
                f"Preview QC filter {'on' if self.qc else 'off'}; error bars: sample SD across replicate means.{coverage} "
                "Independent repeats with the same number have source suffixes in plots and statistics. "
                "All source choices and value mappings will be recorded in combined_project.json.")

    def advance(self):
        try:
            step = self.stack.currentIndex()
            if step==0:
                mesh.check_sources(self.sources)
                self.prepare_editors()
                self.show_step(1)
            elif step==1:
                self.prepare_preview()
                self.show_step(2)
            else:
                parent = QFileDialog.getExistingDirectory(self,"Choose a parent folder for the NEW project",self.initial)
                if not parent:
                    return
                from PyQt6.QtWidgets import QInputDialog
                name,ok = QInputDialog.getText(self,"New plotting project","New folder name:",text="Combined reviewed runs")
                if not ok:
                    return
                if not name.strip() or Path(name).name!=name or name in (".",".."):
                    raise ValueError("Enter one new folder name.")
                preview = dict(group_by=self.axis.currentData(), metric=self.metric.currentText(), signal_channel=self.ch.currentData(),
                               require_qc=self.qc, allow_qc_flags=self.allowed)
                self.project = mesh.save_project(Path(parent)/name,self.sources,self.settings,preview)
                self.accept()
        except (OSError,ValueError,KeyError) as exc:
            QMessageBox.warning(self,"Review project settings",str(exc))

