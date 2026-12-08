"""Assisted Step 5 queue; publication stays separate from draft decisions."""
from pathlib import Path
from datetime import datetime
from collections import Counter
import json
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,
    QPushButton,QLineEdit,QListWidget,QListWidgetItem,QMessageBox,QCheckBox,QProgressBar)
from PyQt6.QtGui import QColor
from vesicle_review_session import ReviewSession, queue_items, finite, unreviewed_flags, SOFT_FLAGS

REASONS={
    'aggregate_contact':'Bright material is near the surface; decide whether it belongs in this measurement.',
    'alignment_unverified':'The automatic field shift could not be verified.',
    'background_insufficient':'Background support or surface capture needs correction.',
    'local_background_unavailable':'A usable local background value was not established.',
    'outside_obstructed':'Too much of the background annulus is obstructed.',
    'membrane_obstructed':'Part of the surface band is obstructed by another object.',
    'bead_surface_outside_band':'The detected rim may extend outside the measurement band.',
    'bead_merged_or_irregular':'Check whether this mask is one irregular bead or a merged object.',
    'high_aspect_ratio':'The object is more elongated than the current shape limit.',
    'low_circularity':'The outline is less circular than the current shape limit.',
    'alignment_touches_image_edge':'The aligned object reaches an image edge.',
    'touches_image_edge':'The segmentation mask touches the image border.',
    'review_excluded':'This object is excluded from analysis.',
    'review_recalculation_pending':'Saved edits are waiting for batch recalculation.'}

METRICS={'surface_background_corrected_mean':'Surface intensity minus background',
         'surface_mean_intensity':'Mean surface intensity',
         'surface_integral_per_length':'Surface excess per contour length',
         'surface_integrated_corrected':'Integrated surface excess',
         'surface_to_outside_ratio':'Surface / background ratio',
         'membrane_background_corrected_mean':'Membrane intensity minus background',
         'membrane_to_outside_ratio':'Membrane / outside ratio',
         'lumen_to_membrane_ratio':'Lumen / membrane ratio',
         'lumen_to_outside_ratio':'Lumen / outside ratio'}


class ReviewList(QListWidget):
    action = pyqtSignal(str)
    def keyPressEvent(self,event):
        keys={Qt.Key.Key_A:'accept',Qt.Key.Key_X:'exclude',Qt.Key.Key_L:'defer',
              Qt.Key.Key_N:'next',Qt.Key.Key_Z:'undo'}
        if event.modifiers()==Qt.KeyboardModifier.NoModifier and event.key() in keys:
            self.action.emit(keys[event.key()]);event.accept()
        else:super().keyPressEvent(event)


class PublishWorker(QThread):
    message=pyqtSignal(str);result=pyqtSignal(bool,str)
    def __init__(self,session,masks,signal,destination,parent=None):
        super().__init__(parent);self.args=(session,masks,signal,destination)
    def run(self):
        from vesicle_review_session import publish_session
        try:self.result.emit(True,publish_session(*self.args,progress=self.message.emit))
        except Exception as exc:self.result.emit(False,str(exc))


class ReviewQueuePanel(QWidget):
    def __init__(self,tab):
        super().__init__(tab);self.tab=tab;self.session=None;self.rows=[];self.worker=None
        self.items=[];self.loading=False
        layout=QVBoxLayout(self);layout.setContentsMargins(0,0,0,0)
        title=QLabel('Assisted review');title.setStyleSheet('font-weight:bold;font-size:16px;');layout.addWidget(title)
        self.summary=QLabel('Open a completed Results folder to start.');self.summary.setWordWrap(True);layout.addWidget(self.summary)
        metric_row=QHBoxLayout();metric_row.addWidget(QLabel('Review metric:'))
        self.metric=QComboBox();metric_row.addWidget(self.metric,1);layout.addLayout(metric_row)
        self.metric.currentIndexChanged.connect(self.change_metric)
        self.filter=QComboBox()
        for label,value in [('Needs attention (assisted)','attention'),('Alignment — once per field','alignment'),
            ('Warnings I can approve','warning'),('Geometry / background corrections','correction'),
            ('Deferred','deferred'),('Queued edits','pending'),('Already usable','ready'),
            ('Reviewed decisions','reviewed'),('All objects / fields','all')]:self.filter.addItem(label,value)
        self.filter.currentIndexChanged.connect(self.refresh);layout.addWidget(self.filter)
        self.list=ReviewList();self.list.setMinimumHeight(155);self.list.setMaximumHeight(245)
        self.list.currentItemChanged.connect(self.select);self.list.action.connect(self.act)
        layout.addWidget(self.list)
        self.detail=QLabel('');self.detail.setWordWrap(True);layout.addWidget(self.detail)
        view=QHBoxLayout();self.focus=QCheckBox('Zoom to selected object');self.focus.setChecked(True)
        self.focus.toggled.connect(tab.update_display);view.addWidget(self.focus)
        self.raw=QCheckBox('Raw view');self.raw.toggled.connect(tab.update_display);view.addWidget(self.raw)
        layout.addLayout(view)
        self.note=QLineEdit();self.note.setPlaceholderText('Optional review note');layout.addWidget(self.note)
        row=QHBoxLayout();self.accept=QPushButton('Accept [A]');self.exclude=QPushButton('Exclude [X]');self.defer=QPushButton('Later [L]')
        for button,action in [(self.accept,'accept'),(self.exclude,'exclude'),(self.defer,'defer')]:
            button.clicked.connect(lambda checked=False,a=action:self.act(a));row.addWidget(button)
        layout.addLayout(row)
        row=QHBoxLayout()
        for label,action in [('Next [N]','next'),('Undo decision [Z]','undo'),('Clear decision','clear')]:
            button=QPushButton(label);button.clicked.connect(lambda checked=False,a=action:self.act(a));row.addWidget(button)
        layout.addLayout(row)
        self.edit=QPushButton('Adjust alignment / background…');self.edit.clicked.connect(tab.review_corrections);layout.addWidget(self.edit)
        self.discard=QPushButton('Discard queued edits for this field');self.discard.clicked.connect(self.discard_edits);self.discard.hide();layout.addWidget(self.discard)
        self.publish=QPushButton('Publish reviewed run');self.publish.clicked.connect(self.publish_run);layout.addWidget(self.publish)
        self.publish.setStyleSheet('font-weight:bold;padding:7px;background:#d9eaf8;')
        continue_button=QPushButton('Continue to plotting →');continue_button.clicked.connect(tab.complete_validation);layout.addWidget(continue_button)
        hint=QLabel('Accept approves a warning for this metric. Explicit Validate and Exclude apply to all metrics in the channel. Publish to remeasure approved placements and save results. Keys work while the queue is focused.')
        hint.setWordWrap(True);hint.setStyleSheet('color:#666;font-size:11px;');layout.addWidget(hint)
        self.progress=QProgressBar();self.progress.setRange(0,0);self.progress.hide();layout.addWidget(self.progress)
        self.refresh()

    def bind(self,rows):
        self.rows=rows
        try:self.session=ReviewSession(self.tab.csv_dir_edit.text().strip(),rows)
        except (OSError,ValueError) as exc:
            self.session=None;self.summary.setText(str(exc));self.refresh();return
        self.loading=True;self.metric.clear()
        for i in range(self.tab.metric_combo.count()):
            key=self.tab.metric_combo.itemData(i)
            self.metric.addItem(METRICS.get(key,self.tab.metric_combo.itemText(i).replace('_',' ')),key)
            self.metric.setItemData(i,key,Qt.ItemDataRole.ToolTipRole)
        self.metric.setCurrentIndex(self.tab.metric_combo.currentIndex());self.loading=False
        if rows and rows[0].get('object_type')=='bead':self.tab.geometry_elements['lumen'].setChecked(False)
        self.refresh()

    def change_metric(self):
        if self.loading:return
        i=self.tab.metric_combo.findData(self.metric.currentData())
        if i>=0:self.tab.metric_combo.setCurrentIndex(i)
        self.refresh()

    def current(self):
        item=self.list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def refresh(self,*args):
        if self.loading:return
        old=self.current();old_key=old['key'] if old else None;index=max(0,self.list.currentRow())
        self.loading=True;self.list.clear()
        if not self.session:
            for b in (self.accept,self.exclude,self.defer,self.edit,self.publish):b.setEnabled(False)
            self.loading=False;return
        metric=str(self.tab.metric_combo.currentData() or '')
        self.metric.blockSignals(True);self.metric.setCurrentIndex(self.metric.findData(metric));self.metric.blockSignals(False)
        self.items=queue_items(self.rows,metric,self.session)
        count=Counter()
        for item in self.items:count[item['kind']]+=len(item['rows'])
        attention=sum(count[k] for k in ('alignment','warning','correction'))
        attention_items=sum(i['kind'] in ('alignment','warning','correction') for i in self.items)
        alignment_fields=sum(i['kind']=='alignment' for i in self.items)
        usable_included=sum(i['kind']=='included' and finite(self.session.effective(i['rows'][0]),metric) for i in self.items)
        self.summary.setText(f"{len(self.rows)} objects · {count['ready']+count['accepted']+usable_included} usable\n"
            f"{attention_items} review items ({alignment_fields} fields + {count['warning']+count['correction']} objects)\n"
            f"{count['deferred']} deferred · {count['excluded']} excluded · {count['pending']} await recalculation")
        mode=self.filter.currentData();visible=[]
        for item in self.items:
            kind=item['kind']
            if (mode=='all' or mode==kind or (mode=='attention' and kind in ('alignment','warning','correction'))
                or (mode=='reviewed' and kind in ('accepted','included','excluded'))
                or (mode=='ready' and (kind in ('ready','accepted') or
                    (kind=='included' and finite(self.session.effective(item['rows'][0]),metric))))):visible.append(item)
        labels={'alignment':'Review field alignment','warning':'Review warning','correction':'Correction needed',
                'ready':'Already passes QC','accepted':'Accepted for this metric','included':'Validated in all metrics','excluded':'Excluded',
                'deferred':'Deferred','pending':'Edits queued for recalculation'}
        selected=None
        for item in visible:
            row=item['rows'][0];name=Path(row.get('image_file') or row['mask_file']).stem
            suffix=f"field · {len(item['rows'])} objects" if item.get('field') else f"object {row['vesicle_id']}"
            widget=QListWidgetItem(f"{labels[item['kind']]} — {suffix}\n{name}")
            widget.setToolTip(f"{name}\nChannel {row.get('signal_channel','')}\n"+'; '.join(item['flags']))
            widget.setData(Qt.ItemDataRole.UserRole,item)
            if item['kind'] in ('accepted','included'):widget.setForeground(QColor('#217549'))
            if item['kind'] in ('ready','excluded'):
                from vesicle_review_canvas import COLORS
                widget.setBackground(QColor(COLORS[item['kind']]))
                widget.setForeground(QColor('#172a3b' if item['kind']=='ready' else 'white'))
            self.list.addItem(widget)
            if item['key']==old_key:selected=self.list.count()-1
        self.loading=False
        self.publish.setEnabled(self.session.dirty)
        self.list.setCurrentRow(selected if selected is not None else min(index,self.list.count()-1))
        if not self.list.count():self.select()

    def select(self,*args):
        if self.loading:return
        item=self.current()
        if not item:
            self.detail.setText('No items in this view. Check Deferred or publish your saved decisions.')
            for b in (self.accept,self.exclude,self.defer,self.edit):b.setEnabled(False)
            self.discard.hide();return
        row=item['rows'][0];tab=self.tab;metric=str(tab.metric_combo.currentData() or '')
        self.exclude.setText(f"Exclude field ({len(item['rows'])}) [X]" if item.get('field') else 'Exclude [X]')
        can_accept=(not item.get('field') and not row.get('correction_artifact') in self.session.data['pending']
                    and finite(row,metric) and set(unreviewed_flags(row,metric))<=SOFT_FLAGS)
        self.accept.setEnabled(can_accept);self.exclude.setEnabled(True);self.defer.setEnabled(True)
        self.edit.setEnabled(bool(row.get('correction_artifact')))
        self.discard.setVisible(item['kind']=='pending')
        reason='\n'.join(dict.fromkeys(REASONS.get(f,f.replace('_',' ')) for f in item['flags'])) or 'All metric-specific checks pass'
        messages={'alignment':'Confirm one field-wide shift before reviewing individual beads.',
                  'warning':'The value exists. Decide whether this warning is acceptable for your measurement.',
                  'correction':'This needs a geometry/background correction or exclusion; acceptance cannot supply a missing value.',
                  'pending':'The original measurement is shown until queued edits are recalculated.'}
        measured=self.session.effective(row)
        value=(f"{METRICS.get(metric,metric.replace('_',' '))}: {float(measured[metric]):.4g}" if finite(measured,metric) else 'Selected measurement is unavailable') if not item.get('field') else f"Review affects {len(item['rows'])} objects in this field"
        self.detail.setText(value+'\n'+messages.get(item['kind'],'')+'\n'+reason)
        tab.channel_combo.blockSignals(True)
        channel=str(row.get('signal_channel','')).casefold()
        for j in range(tab.channel_combo.count()):
            if str(tab.channel_combo.itemData(j) or '').casefold()==channel:tab.channel_combo.setCurrentIndex(j);break
        tab.channel_combo.blockSignals(False);tab.file_list.blockSignals(True)
        mask=str(row['mask_file']).replace('\\','/').split('/')[-1].casefold()
        for j in range(tab.file_list.count()):
            if tab.file_list.item(j).text().casefold()==mask:tab.file_list.setCurrentRow(j);break
        tab.file_list.blockSignals(False);tab.load_current_image()
        tab.review_mode_combo.setCurrentIndex(tab.review_mode_combo.findData('geometry'))
        label=None if item.get('field') else int(float(row['vesicle_id']))
        index=tab.geometry_object_combo.findData(label)
        if index>=0:tab.geometry_object_combo.setCurrentIndex(index)
        tab.update_display()

    def act(self,action):
        if not self.session:return
        if action=='undo':
            try:self.session.undo()
            except (OSError,ValueError) as exc:
                QMessageBox.warning(self,'Undo was not saved',str(exc));return
            self.refresh();return
        if action=='next':
            if self.list.count():self.list.setCurrentRow((self.list.currentRow()+1)%self.list.count())
            return
        item=self.current()
        if not item:return
        try:
            self.session.decide(item['rows'],str(self.tab.metric_combo.currentData()),action,self.note.text().strip())
            self.note.clear();self.refresh();self.list.setFocus()
        except (ValueError,OSError) as exc:QMessageBox.warning(self,'Review decision',str(exc))

    def discard_edits(self):
        item=self.current()
        if item and self.session:
            self.session.discard_pending(item['rows'][0]['correction_artifact']);self.refresh()

    def publish_run(self):
        if not self.session or not self.session.dirty:return
        from vesicle_review_session import next_revision
        destination=next_revision(self.session.directory)
        self.tab.setEnabled(False);self.progress.show()
        self.worker=PublishWorker(self.session,self.tab.mask_dir_edit.text().strip(),self.tab.signal_dir_edit.text().strip(),destination,self)
        self.worker.message.connect(self.summary.setText);self.worker.result.connect(self.finished);self.worker.start()

    def finished(self,ok,result):
        self.worker.wait();self.tab.setEnabled(True);self.progress.hide()
        if ok:
            self.tab.csv_dir_edit.setText(result);self.tab.load_validation_data()
            self.summary.setText(self.summary.text()+'\nPublished reviewed run. Previous results are preserved.')
        else:QMessageBox.warning(self,'Review publication failed; draft retained',result)


def collapsible(title,content,expanded=False):
    outer=QWidget();layout=QVBoxLayout(outer);layout.setContentsMargins(0,0,0,0)
    button=QPushButton(('▾ ' if expanded else '▸ ')+title);button.setCheckable(True);button.setChecked(expanded)
    button.toggled.connect(content.setVisible)
    button.toggled.connect(lambda yes:button.setText(('▾ ' if yes else '▸ ')+title))
    layout.addWidget(button);layout.addWidget(content);content.setVisible(expanded)
    return outer
